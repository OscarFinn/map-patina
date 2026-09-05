//! Style rows: each distinct set of fills composited once, bottom to top, into
//! one row of `SHAPE_ROW_TEXELS` colours over normalised depth, which the
//! shape shader samples. Rows are keyed on the fills alone, so many shapes
//! with one look cost one row. Strokes stay live records the shader walks.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use half::f16;
use wgpu::{
    Device, Extent3d, Origin3d, Queue, Sampler, TexelCopyBufferLayout, TexelCopyTextureInfo,
    Texture, TextureAspect, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
    TextureView,
};

use crate::oklab::{linear_channel_to_srgb, srgb_channel_to_linear};

use super::ramp::HullRamp;
use super::shapes::{Fill, Length, Stroke, StrokeAlign, StyleStack};

/// Colours one style row holds over depth 0 (rim) to 1 (deepest).
pub(super) const SHAPE_ROW_TEXELS: u32 = 256;

/// Rows the style texture holds — the live style cap. A stack that arrives
/// with every row taken paints nothing and is counted.
pub(super) const SHAPE_STYLE_ROW_CAP: u32 = 64;

/// Strokes one stack may carry. Extras are dropped and counted.
pub(super) const SHAPE_STROKES_PER_STACK_CAP: usize = 8;

/// Fills one stack may carry. Extras are dropped and counted, and never
/// reach the row key, so a stack keeps its row whatever sits past the cap.
pub(super) const SHAPE_FILLS_PER_STACK_CAP: usize = 8;

/// Row texture format: half floats, so a gradient fading through the dark end
/// of linear light keeps its steps below what an eye can see.
pub(super) const SHAPE_ROW_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

/// Bytes one row texel occupies — four halves.
const ROW_TEXEL_BYTES: u32 = 8;

/// `StrokeRecord::unit`, mirrored in `shape_pass.wgsl`.
const STROKE_UNIT_PX: u32 = 0;
pub(super) const STROKE_UNIT_M: u32 = 1;

/// `StrokeRecord::align`, mirrored in `shape_pass.wgsl`: which way the band
/// is pushed off its centre line, deeper or shallower.
pub(super) const STROKE_ALIGN_INSIDE: i32 = -1;
const STROKE_ALIGN_CENTRE: i32 = 0;
pub(super) const STROKE_ALIGN_OUTSIDE: i32 = 1;

/// One stroke as the shader reads it: the depth fraction its centre line sits
/// at, its width in `unit`'s own lengths, which side of the line the band
/// falls, and a premultiplied colour in the target's encoding. Flat scalars,
/// matching `shape_pass.wgsl`'s `StrokeRecord` byte for byte.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct StrokeRecord {
    pub offset: f32,
    pub width: f32,
    pub unit: u32,
    pub align: i32,
    pub color: [f32; 4],
}

/// Bit-exact content key for one stack's fills — what a row is made of.
/// Strokes are absent by design: they never reach the row, so two stacks
/// differing only in their strokes still share one.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct FillKey(Vec<u8>);

impl FillKey {
    fn of(fills: &[Fill]) -> Self {
        let mut bytes = Vec::with_capacity(1 + fills.len() * 12);
        for fill in fills {
            match *fill {
                Fill::Solid { rgba } => {
                    bytes.push(0);
                    bytes.extend_from_slice(&rgba);
                }
                Fill::Gradient {
                    edge,
                    interior,
                    curve,
                    span,
                    hue,
                } => {
                    bytes.push(1);
                    bytes.extend_from_slice(&edge);
                    bytes.extend_from_slice(&interior);
                    bytes.push(curve as u8);
                    bytes.push(span);
                    bytes.push(hue as u8);
                }
            }
        }
        FillKey(bytes)
    }
}

/// What one `reconcile` settled: where every stack's colours live, the stroke
/// buffer to upload, and the rows still waiting to be written.
#[derive(Default)]
pub(super) struct StyleRowsPush {
    /// Row each stack paints from, `None` for one no shape references and one
    /// that arrived with the cap full.
    pub row_of: Vec<Option<u32>>,
    /// Each stack's `(base, count)` run in `strokes`.
    pub stroke_run: Vec<(u32, u32)>,
    pub strokes: Vec<StrokeRecord>,
    /// Rows baked this push, as `(row, texels)` ready for the texture.
    pub uploads: Vec<(u32, Vec<[f16; 4]>)>,
    pub rows_in_use: usize,
    pub bake: Duration,
    /// Stacks left unstyled because every row was taken.
    pub over_cap: usize,
    /// Strokes dropped past `SHAPE_STROKES_PER_STACK_CAP`.
    pub strokes_dropped: usize,
    /// Fills dropped past `SHAPE_FILLS_PER_STACK_CAP`.
    pub fills_dropped: usize,
}

/// Which row each distinct set of fills owns, retained across pushes. A row
/// goes back on the free list as soon as the push stops referencing it.
pub(super) struct StyleRows {
    rows: HashMap<FillKey, u32>,
    free: Vec<u32>,
    next: u32,
    srgb_target: bool,
}

impl StyleRows {
    /// `srgb_target` says the colour attachment re-encodes on write, so rows
    /// store linear light; otherwise they store sRGB.
    pub fn new(srgb_target: bool) -> Self {
        Self {
            rows: HashMap::new(),
            free: Vec::new(),
            next: 0,
            srgb_target,
        }
    }

    /// Places every stack `used` marks as referenced: a stack whose fills are
    /// already on a row reuses it, a new one bakes into a free row, and rows
    /// nothing references any more are handed back. Stacks nothing references
    /// keep no row at all.
    pub fn reconcile(&mut self, stacks: &[StyleStack], used: &[bool]) -> StyleRowsPush {
        let start = Instant::now();
        let mut push = StyleRowsPush {
            row_of: vec![None; stacks.len()],
            stroke_run: vec![(0, 0); stacks.len()],
            ..Default::default()
        };

        let keys: Vec<Option<FillKey>> = stacks
            .iter()
            .enumerate()
            .map(|(i, stack)| {
                (used.get(i).copied().unwrap_or(false))
                    .then(|| FillKey::of(kept_fills(&stack.fills)))
            })
            .collect();
        self.free_unreferenced(&keys);

        for (index, stack) in stacks.iter().enumerate() {
            let Some(key) = &keys[index] else { continue };
            let fills = kept_fills(&stack.fills);
            push.fills_dropped += stack.fills.len() - fills.len();
            let row = match self.rows.get(key) {
                Some(&row) => Some(row),
                None => match self.claim() {
                    Some(row) => {
                        self.rows.insert(key.clone(), row);
                        push.uploads
                            .push((row, bake_fill_row(fills, self.srgb_target)));
                        Some(row)
                    }
                    None => {
                        push.over_cap += 1;
                        None
                    }
                },
            };
            push.row_of[index] = row;

            let base = push.strokes.len() as u32;
            let kept = stack.strokes.len().min(SHAPE_STROKES_PER_STACK_CAP);
            push.strokes_dropped += stack.strokes.len() - kept;
            push.strokes.extend(
                stack.strokes[..kept]
                    .iter()
                    .map(|stroke| stroke_record(stroke, self.srgb_target)),
            );
            push.stroke_run[index] = (base, kept as u32);
        }

        push.rows_in_use = self.rows.len();
        push.bake = start.elapsed();
        push
    }

    /// Returns every row whose fills no stack in this push asks for.
    fn free_unreferenced(&mut self, keys: &[Option<FillKey>]) {
        let live: std::collections::HashSet<&FillKey> = keys.iter().flatten().collect();
        let departed: Vec<FillKey> = self
            .rows
            .keys()
            .filter(|key| !live.contains(key))
            .cloned()
            .collect();
        for key in departed {
            if let Some(row) = self.rows.remove(&key) {
                self.free.push(row);
            }
        }
    }

    /// A free row, or a fresh one while the texture has height left.
    fn claim(&mut self) -> Option<u32> {
        self.free.pop().or_else(|| {
            (self.next < SHAPE_STYLE_ROW_CAP).then(|| {
                self.next += 1;
                self.next - 1
            })
        })
    }
}

/// The style row texture and how the shader reads it: linear filtering along
/// depth, clamped at both ends so the rim and the deepest point hold.
pub(super) struct StyleRowTexture {
    // Held so the texture outlives the view bound each frame.
    #[allow(dead_code)]
    texture: Texture,
    pub view: TextureView,
    pub sampler: Sampler,
}

impl StyleRowTexture {
    pub fn new(device: &Device) -> Self {
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("Shape Style Rows"),
            size: Extent3d {
                width: SHAPE_ROW_TEXELS,
                height: SHAPE_STYLE_ROW_CAP,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: SHAPE_ROW_FORMAT,
            usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Shape Style Row Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        Self {
            texture,
            view,
            sampler,
        }
    }

    /// Writes one baked row into the texture.
    pub fn upload(&self, queue: &Queue, row: u32, texels: &[[f16; 4]]) {
        let bytes: Vec<u8> = texels
            .iter()
            .flat_map(|texel| texel.map(|channel| channel.to_bits().to_le_bytes()))
            .flatten()
            .collect();
        queue.write_texture(
            TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: Origin3d { x: 0, y: row, z: 0 },
                aspect: TextureAspect::All,
            },
            &bytes,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SHAPE_ROW_TEXELS * ROW_TEXEL_BYTES),
                rows_per_image: Some(1),
            },
            Extent3d {
                width: SHAPE_ROW_TEXELS,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
    }
}

/// The fills a stack actually paints with: the bottom `SHAPE_FILLS_PER_STACK_CAP`.
fn kept_fills(fills: &[Fill]) -> &[Fill] {
    &fills[..fills.len().min(SHAPE_FILLS_PER_STACK_CAP)]
}

/// One stroke on the wire: its width unpacked into a plain number plus the
/// unit that resolves it, and its colour premultiplied for the target.
fn stroke_record(stroke: &Stroke, srgb_target: bool) -> StrokeRecord {
    let (width, unit) = match stroke.width {
        Length::Px(px) => (px, STROKE_UNIT_PX),
        Length::M(m) => (m, STROKE_UNIT_M),
    };
    StrokeRecord {
        offset: stroke.offset,
        width,
        unit,
        align: match stroke.align {
            StrokeAlign::Inside => STROKE_ALIGN_INSIDE,
            StrokeAlign::Centre => STROKE_ALIGN_CENTRE,
            StrokeAlign::Outside => STROKE_ALIGN_OUTSIDE,
        },
        color: target_color(rgba_to_unit(stroke.rgba), srgb_target),
    }
}

/// `fills` composited bottom to top over nothing, sampled at every row texel:
/// `SHAPE_ROW_TEXELS` premultiplied colours from the rim inward.
fn bake_fill_row(fills: &[Fill], srgb_target: bool) -> Vec<[f16; 4]> {
    let ramps: Vec<Option<HullRamp>> = fills
        .iter()
        .map(|fill| match *fill {
            Fill::Gradient {
                edge,
                interior,
                curve,
                span,
                hue,
            } => Some(HullRamp::new(edge, interior, curve, span, hue)),
            Fill::Solid { .. } => None,
        })
        .collect();

    (0..SHAPE_ROW_TEXELS)
        .map(|i| {
            let t = i as f32 / (SHAPE_ROW_TEXELS - 1) as f32;
            let mut acc = [0.0f32; 4];
            for (fill, ramp) in fills.iter().zip(&ramps) {
                let straight = match *fill {
                    Fill::Solid { rgba } => rgba_to_unit(rgba),
                    Fill::Gradient { .. } => {
                        let (rgb, alpha) =
                            ramp.as_ref().expect("a gradient carries a ramp").sample(t);
                        [rgb[0], rgb[1], rgb[2], alpha / 255.0]
                    }
                };
                acc = over(premultiplied_linear(straight), acc);
            }
            encode(acc, srgb_target)
        })
        .collect()
}

/// Wire bytes as straight sRGB channels and alpha, all in 0-1.
fn rgba_to_unit(rgba: [u8; 4]) -> [f32; 4] {
    [
        rgba[0] as f32 / 255.0,
        rgba[1] as f32 / 255.0,
        rgba[2] as f32 / 255.0,
        rgba[3] as f32 / 255.0,
    ]
}

/// Straight sRGB as premultiplied linear light — where compositing happens.
fn premultiplied_linear(straight: [f32; 4]) -> [f32; 4] {
    let a = straight[3];
    [
        srgb_channel_to_linear(straight[0]) * a,
        srgb_channel_to_linear(straight[1]) * a,
        srgb_channel_to_linear(straight[2]) * a,
        a,
    ]
}

/// Source over destination, both premultiplied.
fn over(src: [f32; 4], dst: [f32; 4]) -> [f32; 4] {
    let keep = 1.0 - src[3];
    [
        src[0] + dst[0] * keep,
        src[1] + dst[1] * keep,
        src[2] + dst[2] * keep,
        src[3] + dst[3] * keep,
    ]
}

/// A straight sRGB colour as the premultiplied value the target blends with:
/// linear where the attachment re-encodes on write, sRGB where it does not.
fn target_color(straight: [f32; 4], srgb_target: bool) -> [f32; 4] {
    let a = straight[3];
    let channel = |c: f32| {
        a * (if srgb_target {
            srgb_channel_to_linear(c)
        } else {
            c
        })
    };
    [
        channel(straight[0]),
        channel(straight[1]),
        channel(straight[2]),
        a,
    ]
}

/// A composited premultiplied linear colour in the target's own encoding.
fn encode(premultiplied: [f32; 4], srgb_target: bool) -> [f16; 4] {
    let a = premultiplied[3];
    let out = if srgb_target || a <= 0.0 {
        [premultiplied[0], premultiplied[1], premultiplied[2]]
    } else {
        [0, 1, 2].map(|i| linear_channel_to_srgb(premultiplied[i] / a) * a)
    };
    [
        f16::from_f32(out[0]),
        f16::from_f32(out[1]),
        f16::from_f32(out[2]),
        f16::from_f32(a),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::ramp::{HullCurve, HullHueDirection};

    fn solid(rgba: [u8; 4]) -> Fill {
        Fill::Solid { rgba }
    }

    fn gradient() -> Fill {
        Fill::Gradient {
            edge: [200, 40, 60, 255],
            interior: [20, 160, 140, 0],
            curve: HullCurve::Smoothstep,
            span: 0,
            hue: HullHueDirection::Clockwise,
        }
    }

    fn stack(fills: Vec<Fill>) -> StyleStack {
        StyleStack {
            fills,
            strokes: Vec::new(),
        }
    }

    fn row_of(fills: &[Fill]) -> Vec<[f32; 4]> {
        bake_fill_row(fills, true)
            .into_iter()
            .map(|texel| texel.map(f16::to_f32))
            .collect()
    }

    #[test]
    fn a_solid_fill_bakes_one_constant_premultiplied_row() {
        let rgba = [180u8, 90, 40, 128];
        let row = row_of(&[solid(rgba)]);
        assert_eq!(row.len(), SHAPE_ROW_TEXELS as usize);

        let want = premultiplied_linear(rgba_to_unit(rgba));
        for (i, texel) in row.iter().enumerate() {
            for channel in 0..4 {
                assert!(
                    (texel[channel] - want[channel]).abs() < 1e-3,
                    "texel {i} channel {channel}: {} vs {}",
                    texel[channel],
                    want[channel]
                );
            }
        }
    }

    #[test]
    fn a_gradients_ends_match_the_ramp_for_the_same_endpoints() {
        let fill = gradient();
        let Fill::Gradient {
            edge,
            interior,
            curve,
            span,
            hue,
        } = fill
        else {
            unreachable!("the fixture is a gradient")
        };
        let ramp = HullRamp::new(edge, interior, curve, span, hue);
        let row = row_of(&[fill]);

        for (texel, t) in [(row[0], 0.0), (row[row.len() - 1], 1.0)] {
            let (rgb, alpha) = ramp.sample(t);
            let want = premultiplied_linear([rgb[0], rgb[1], rgb[2], alpha / 255.0]);
            for channel in 0..4 {
                assert!(
                    (texel[channel] - want[channel]).abs() < 1e-3,
                    "at t={t} channel {channel}: {} vs {}",
                    texel[channel],
                    want[channel]
                );
            }
        }
    }

    #[test]
    fn two_fills_composite_bottom_to_top() {
        let under = [200u8, 0, 0, 255];
        let over_opaque = [0u8, 0, 200, 255];
        let row = row_of(&[solid(under), solid(over_opaque)]);
        let want = premultiplied_linear(rgba_to_unit(over_opaque));
        assert!((row[0][2] - want[2]).abs() < 1e-3, "the top layer wins");
        assert!(row[0][0] < 1e-3, "and hides the one below it");

        // Half-transparent on top: both layers show, in that order.
        let half = [0u8, 0, 200, 128];
        let blended = row_of(&[solid(under), solid(half)]);
        assert!(blended[0][0] > 0.0 && blended[0][2] > 0.0);
    }

    #[test]
    fn identical_stacks_share_one_row_and_a_departed_stack_frees_its_own() {
        let mut rows = StyleRows::new(true);
        let stacks = vec![stack(vec![solid([1, 2, 3, 4])]), stack(vec![gradient()])];

        let push = rows.reconcile(&stacks, &[true, true]);
        assert_eq!(push.rows_in_use, 2);
        assert_eq!(push.uploads.len(), 2, "both stacks bake");
        let first = push.row_of[0].expect("placed");
        let second = push.row_of[1].expect("placed");
        assert_ne!(first, second);

        // The same fills again, with a stroke bolted on: the row is content
        // keyed on fills alone, so it comes straight back unbaked.
        let restroked = StyleStack {
            fills: stacks[0].fills.clone(),
            strokes: vec![Stroke {
                offset: 0.0,
                width: Length::Px(2.0),
                rgba: [9, 9, 9, 255],
                align: StrokeAlign::Centre,
            }],
        };
        let push = rows.reconcile(&[restroked, stacks[1].clone()], &[true, true]);
        assert!(push.uploads.is_empty(), "nothing rebaked");
        assert_eq!(push.row_of[0], Some(first));
        assert_eq!(push.row_of[1], Some(second));

        // The gradient stack departs; its row is the one the next arrival takes.
        let push = rows.reconcile(&[stacks[0].clone()], &[true]);
        assert_eq!(push.rows_in_use, 1);
        let push = rows.reconcile(
            &[stacks[0].clone(), stack(vec![solid([9, 8, 7, 6])])],
            &[true, true],
        );
        assert_eq!(push.row_of[1], Some(second), "the freed row came back");
    }

    #[test]
    fn a_stack_no_shape_references_keeps_no_row() {
        let mut rows = StyleRows::new(true);
        let stacks = vec![stack(vec![solid([1, 2, 3, 4])]), stack(vec![gradient()])];

        let push = rows.reconcile(&stacks, &[false, true]);
        assert_eq!(push.row_of[0], None, "unreferenced, so unbaked");
        assert!(push.row_of[1].is_some());
        assert_eq!(push.rows_in_use, 1);
    }

    #[test]
    fn stacks_past_the_row_cap_are_left_unstyled_and_counted() {
        let mut rows = StyleRows::new(true);
        let over = SHAPE_STYLE_ROW_CAP + 3;
        let stacks: Vec<StyleStack> = (0..over)
            .map(|i| stack(vec![solid([(i % 256) as u8, (i / 256) as u8, 0, 255])]))
            .collect();

        let push = rows.reconcile(&stacks, &vec![true; stacks.len()]);
        let placed = push.row_of.iter().filter(|row| row.is_some()).count();
        assert_eq!(placed, SHAPE_STYLE_ROW_CAP as usize);
        assert_eq!(push.over_cap, (over - SHAPE_STYLE_ROW_CAP) as usize);
        assert_eq!(push.rows_in_use, SHAPE_STYLE_ROW_CAP as usize);
    }

    #[test]
    fn stroke_runs_follow_stack_order_and_stop_at_the_cap() {
        let mut rows = StyleRows::new(true);
        let stroke = |offset: f32| Stroke {
            offset,
            width: Length::M(3.0),
            rgba: [10, 20, 30, 255],
            align: StrokeAlign::Outside,
        };
        let first = StyleStack {
            fills: vec![solid([1, 1, 1, 255])],
            strokes: vec![stroke(0.0), stroke(0.5)],
        };
        let overfull = StyleStack {
            fills: vec![solid([2, 2, 2, 255])],
            strokes: (0..SHAPE_STROKES_PER_STACK_CAP + 4)
                .map(|i| stroke(i as f32 / 100.0))
                .collect(),
        };

        let push = rows.reconcile(&[first.clone(), overfull.clone()], &[true, true]);
        assert_eq!(push.stroke_run[0], (0, 2));
        assert_eq!(
            push.stroke_run[1],
            (2, SHAPE_STROKES_PER_STACK_CAP as u32),
            "the run starts where the last one ended and stops at the cap"
        );
        assert_eq!(push.strokes_dropped, 4);
        assert_eq!(
            push.strokes.len(),
            2 + SHAPE_STROKES_PER_STACK_CAP,
            "the buffer holds exactly the kept runs"
        );
        assert_eq!(push.strokes[0].offset, first.strokes[0].offset);
        assert_eq!(push.strokes[1].offset, first.strokes[1].offset);
        assert_eq!(push.strokes[2].offset, overfull.strokes[0].offset);
    }

    #[test]
    fn fills_past_the_stack_cap_are_dropped_and_counted() {
        let mut rows = StyleRows::new(true);
        let over = 3;
        let overfull = stack(
            (0..SHAPE_FILLS_PER_STACK_CAP + over)
                .map(|i| solid([i as u8, 0, 0, 255]))
                .collect(),
        );
        let kept: Vec<Fill> = overfull.fills[..SHAPE_FILLS_PER_STACK_CAP].to_vec();

        let push = rows.reconcile(std::slice::from_ref(&overfull), &[true]);
        assert_eq!(push.fills_dropped, over);
        assert_eq!(
            push.uploads[0].1,
            bake_fill_row(&kept, true),
            "the row bakes the kept fills alone"
        );

        // A stack holding only the kept fills is the same row: nothing past
        // the cap ever reaches the key.
        let row = push.row_of[0].expect("placed");
        let push = rows.reconcile(&[overfull, stack(kept)], &[true, true]);
        assert!(push.uploads.is_empty(), "nothing rebaked");
        assert_eq!(push.row_of, vec![Some(row), Some(row)]);
    }

    #[test]
    fn stroke_records_carry_the_unit_and_alignment_the_style_asked_for() {
        let px = stroke_record(
            &Stroke {
                offset: 0.25,
                width: Length::Px(4.0),
                rgba: [255, 255, 255, 255],
                align: StrokeAlign::Inside,
            },
            true,
        );
        assert_eq!((px.unit, px.align), (STROKE_UNIT_PX, STROKE_ALIGN_INSIDE));
        assert_eq!(px.width, 4.0);

        let metres = stroke_record(
            &Stroke {
                offset: 0.0,
                width: Length::M(12.0),
                rgba: [0, 0, 0, 0],
                align: StrokeAlign::Outside,
            },
            true,
        );
        assert_eq!(
            (metres.unit, metres.align),
            (STROKE_UNIT_M, STROKE_ALIGN_OUTSIDE)
        );
        assert_eq!(metres.color, [0.0; 4], "a clear stroke premultiplies away");
    }

    /// A target that re-encodes on write gets linear light; one that does not
    /// gets sRGB, so the same colour lands the same way either way.
    #[test]
    fn colours_land_in_whichever_encoding_the_target_expects() {
        let rgba = [180u8, 90, 40, 255];
        let straight = rgba_to_unit(rgba);

        let linear = row_of(&[solid(rgba)])[0];
        assert!((linear[0] - srgb_channel_to_linear(straight[0])).abs() < 1e-3);

        let encoded = bake_fill_row(&[solid(rgba)], false)[0].map(f16::to_f32);
        assert!(
            (encoded[0] - straight[0]).abs() < 1e-3,
            "sRGB straight back"
        );
        assert!(
            encoded[0] > linear[0],
            "sRGB encoding lifts a mid-tone off its linear value"
        );

        let stroke = |srgb_target| {
            stroke_record(
                &Stroke {
                    offset: 0.0,
                    width: Length::Px(1.0),
                    rgba,
                    align: StrokeAlign::Centre,
                },
                srgb_target,
            )
            .color
        };
        assert!((stroke(true)[0] - linear[0]).abs() < 1e-3, "strokes agree");
        assert!((stroke(false)[0] - encoded[0]).abs() < 1e-3);
    }

    #[test]
    fn style_row_layouts_are_pinned() {
        assert_eq!(size_of::<StrokeRecord>(), 32, "four scalars then a vec4f");
        assert_eq!(std::mem::offset_of!(StrokeRecord, offset), 0);
        assert_eq!(std::mem::offset_of!(StrokeRecord, width), 4);
        assert_eq!(std::mem::offset_of!(StrokeRecord, unit), 8);
        assert_eq!(std::mem::offset_of!(StrokeRecord, align), 12);
        assert_eq!(std::mem::offset_of!(StrokeRecord, color), 16);

        assert_eq!(
            SHAPE_ROW_FORMAT.target_pixel_byte_cost(),
            Some(ROW_TEXEL_BYTES),
            "four f16 channels per row texel: premultiplied RGBA"
        );
    }
}
