//! Style rows: one shape's whole look composited into `SHAPE_ROW_TEXELS`
//! colours over signed distance, widest outward stroke to deepest point,
//! sampled once per pixel. Fills are functions of depth fraction and strokes
//! of screen pixels or metres, so a row belongs to one shape at one zoom.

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
use super::shape_field::SHAPE_FIELD_LAYERS;
use super::shapes::{Fill, Length, Stroke, StrokeAlign, StyleStack};

/// Colours one style row holds from the outward reach to the deepest point.
pub(super) const SHAPE_ROW_TEXELS: u32 = 256;

/// Rows the style texture holds: one per shape that holds a field layer.
pub(super) const SHAPE_STYLE_ROW_CAP: u32 = SHAPE_FIELD_LAYERS;

/// Strokes one stack may carry. Extras are dropped and counted.
pub(super) const SHAPE_STROKES_PER_STACK_CAP: usize = 8;

/// Fills one stack may carry. Extras are dropped and counted.
pub(super) const SHAPE_FILLS_PER_STACK_CAP: usize = 8;

/// How far either scale may move from the one a held row was baked at before
/// the row is baked again. A stroke drawn from a row inside this is off in
/// width by at most this fraction of itself.
pub(super) const SHAPE_ROW_REBAKE_TOLERANCE: f64 = 0.05;

/// Row texture format: half floats, so a gradient fading through the dark end
/// of linear light keeps its steps below what an eye can see.
pub(super) const SHAPE_ROW_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

/// Bytes one row texel occupies — four halves.
const ROW_TEXEL_BYTES: u32 = 8;

/// The scales one row was baked against: world units per screen pixel and
/// per ground metre. A row is only right for the scales it was baked at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct RowScales {
    pub world_per_px: f64,
    pub world_per_m: f64,
}

/// Whether either scale has moved from the pair a row was baked at by more
/// than `SHAPE_ROW_REBAKE_TOLERANCE` of itself.
pub(super) fn scales_drifted(baked: RowScales, now: RowScales) -> bool {
    let moved =
        |now: f64, baked: f64| (now - baked).abs() > SHAPE_ROW_REBAKE_TOLERANCE * baked.abs();
    moved(now.world_per_px, baked.world_per_px) || moved(now.world_per_m, baked.world_per_m)
}

/// One baked row and the range of signed distance it covers: `reach` world
/// units outside the rim to `depth` inside, so the shader maps a distance
/// `s` to `(s + reach) / (reach + depth)`.
pub(super) struct BakedRow {
    pub texels: Vec<[f16; 4]>,
    pub reach: f64,
    pub span: f64,
    pub bake: Duration,
}

/// The fills a stack actually paints with: the bottom `SHAPE_FILLS_PER_STACK_CAP`.
pub(super) fn kept_fills(fills: &[Fill]) -> &[Fill] {
    &fills[..fills.len().min(SHAPE_FILLS_PER_STACK_CAP)]
}

/// The strokes a stack actually paints with: the first `SHAPE_STROKES_PER_STACK_CAP`.
pub(super) fn kept_strokes(strokes: &[Stroke]) -> &[Stroke] {
    &strokes[..strokes.len().min(SHAPE_STROKES_PER_STACK_CAP)]
}

/// A bit-exact name for a set of fills. Two sets sharing a key paint the same
/// colours over depth, whatever shape or zoom they belong to.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct FillKey(Vec<u8>);

/// The key of the fills a stack actually paints with.
fn fill_key(fills: &[Fill]) -> FillKey {
    let mut key = Vec::with_capacity(fills.len() * 12);
    for fill in fills {
        match *fill {
            Fill::Solid { rgba } => {
                key.push(0);
                key.extend_from_slice(&rgba);
            }
            Fill::Gradient {
                edge,
                interior,
                curve,
                span,
                hue,
            } => {
                key.push(1);
                key.extend_from_slice(&edge);
                key.extend_from_slice(&interior);
                key.extend_from_slice(&[curve as u8, span, hue as u8]);
            }
        }
    }
    FillKey(key)
}

/// The ramp a gradient fill interpolates along; solid fills carry none.
fn ramps_of(fills: &[Fill]) -> Vec<Option<HullRamp>> {
    fills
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
        .collect()
}

/// The fills composited at depth fraction `t`, premultiplied linear: read off
/// `cached` between its two nearest texels where there is one, otherwise by
/// sampling every gradient's ramp.
fn fills_at(
    fills: &[Fill],
    ramps: &[Option<HullRamp>],
    cached: Option<&[[f32; 4]]>,
    t: f32,
) -> [f32; 4] {
    if let Some(row) = cached {
        let last = row.len() - 1;
        let u = t.clamp(0.0, 1.0) * last as f32;
        let lo = (u as usize).min(last);
        let hi = (lo + 1).min(last);
        let frac = u - lo as f32;
        return [0, 1, 2, 3].map(|c| row[lo][c] + (row[hi][c] - row[lo][c]) * frac);
    }
    let mut acc = [0.0f32; 4];
    for (fill, ramp) in fills.iter().zip(ramps) {
        let straight = match *fill {
            Fill::Solid { rgba } => rgba_to_unit(rgba),
            Fill::Gradient { .. } => {
                let (rgb, alpha) = ramp.as_ref().expect("a gradient carries a ramp").sample(t);
                [rgb[0], rgb[1], rgb[2], alpha / 255.0]
            }
        };
        acc = over(premultiplied_linear(straight), acc);
    }
    acc
}

/// One fill set composited over the whole of depth: `SHAPE_ROW_TEXELS`
/// premultiplied linear colours at `t` from 0 to 1, before fade, strokes or
/// encoding. This depends on the fills alone, not on the shape or the zoom.
fn fill_row(fills: &[Fill]) -> Vec<[f32; 4]> {
    let ramps = ramps_of(fills);
    (0..SHAPE_ROW_TEXELS)
        .map(|i| {
            let t = i as f32 / (SHAPE_ROW_TEXELS - 1) as f32;
            fills_at(fills, &ramps, None, t)
        })
        .collect()
}

/// The fill rows of the styles a push carries, kept so a bake reads a
/// composite instead of sampling every gradient again.
#[derive(Default)]
pub(super) struct FillCache {
    rows: HashMap<FillKey, Vec<[f32; 4]>>,
}

impl FillCache {
    /// Holds one row per distinct kept-fill set among `stacks` and drops the
    /// rows no stack carries any more.
    pub fn refresh(&mut self, stacks: &[StyleStack]) {
        let wanted: HashMap<FillKey, &[Fill]> = stacks
            .iter()
            .map(|stack| {
                let fills = kept_fills(&stack.fills);
                (fill_key(fills), fills)
            })
            .collect();
        self.rows.retain(|key, _| wanted.contains_key(key));
        for (key, fills) in wanted {
            self.rows.entry(key).or_insert_with(|| fill_row(fills));
        }
    }

    /// The held row for `fills`, absent when no push carried them.
    fn row(&self, fills: &[Fill]) -> Option<&[[f32; 4]]> {
        self.rows.get(&fill_key(fills)).map(Vec::as_slice)
    }
}

/// The signed distance band one stroke paints, as `(outermost, innermost)`
/// world units: the centre line at its depth fraction, then the width laid
/// deeper, straddling, or shallower per the alignment.
pub(super) fn stroke_band(stroke: &Stroke, depth: f64, scales: RowScales) -> (f64, f64) {
    let half_width = match stroke.width {
        Length::Px(px) => px as f64 * 0.5 * scales.world_per_px,
        Length::M(m) => m as f64 * 0.5 * scales.world_per_m,
    };
    let centre = stroke.offset as f64 * depth;
    match stroke.align {
        StrokeAlign::Inside => (centre, centre + 2.0 * half_width),
        StrokeAlign::Outside => (centre - 2.0 * half_width, centre),
        StrokeAlign::Centre => (centre - half_width, centre + half_width),
    }
}

/// How far past the rim one stack's ink can reach: one screen pixel for the
/// rim's own fade, plus the widest outward stroke among the kept ones.
pub(super) fn outward_reach(strokes: &[Stroke], depth: f64, scales: RowScales) -> f64 {
    kept_strokes(strokes)
        .iter()
        .fold(scales.world_per_px, |reach, stroke| {
            reach.max(scales.world_per_px - stroke_band(stroke, depth, scales).0)
        })
}

/// A smooth step from 0 at `lo` to 1 at `hi`, the shader's own.
fn smoothstep(lo: f64, hi: f64, x: f64) -> f64 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// One shape's row: the kept fills composited over depth, faded over the
/// last screen pixel outside the rim, then each kept stroke's band laid over
/// with a half-pixel edge, in the target's encoding: linear light where
/// `srgb_target` says the attachment re-encodes on write, sRGB otherwise.
pub(super) fn bake_row(
    stack: &StyleStack,
    depth: f64,
    scales: RowScales,
    srgb_target: bool,
    fills: &FillCache,
) -> BakedRow {
    let cached = fills.row(kept_fills(&stack.fills));
    bake_with(stack, depth, scales, srgb_target, cached)
}

/// `bake_row` against a fill row already composited over depth, or against
/// the ramps themselves where `cached` is absent.
fn bake_with(
    stack: &StyleStack,
    depth: f64,
    scales: RowScales,
    srgb_target: bool,
    cached: Option<&[[f32; 4]]>,
) -> BakedRow {
    let start = Instant::now();
    let fills = kept_fills(&stack.fills);
    let strokes = kept_strokes(&stack.strokes);
    let ramps = match cached {
        Some(_) => Vec::new(),
        None => ramps_of(fills),
    };
    let bands: Vec<((f64, f64), [f32; 4])> = strokes
        .iter()
        .map(|stroke| {
            (
                stroke_band(stroke, depth, scales),
                target_color(rgba_to_unit(stroke.rgba), srgb_target),
            )
        })
        .collect();

    let reach = outward_reach(&stack.strokes, depth, scales);
    let span = reach + depth;
    let px = scales.world_per_px;
    let edge = 0.5 * px;
    let texels = (0..SHAPE_ROW_TEXELS)
        .map(|i| {
            let s = -reach + span * i as f64 / (SHAPE_ROW_TEXELS - 1) as f64;
            let t = (s / depth).clamp(0.0, 1.0) as f32;
            let acc = fills_at(fills, &ramps, cached, t);
            let fade = smoothstep(-px, 0.0, s) as f32;
            let mut color = encode_f32(acc.map(|c| c * fade), srgb_target);
            for ((outer, inner), stroke) in &bands {
                let coverage = smoothstep(outer - edge, outer + edge, s)
                    * (1.0 - smoothstep(inner - edge, inner + edge, s));
                color = over(stroke.map(|c| c * coverage as f32), color);
            }
            color.map(f16::from_f32)
        })
        .collect();

    BakedRow {
        texels,
        reach,
        span,
        bake: start.elapsed(),
    }
}

/// Baked rows sorted by index and split into runs of consecutive rows, each
/// run as its first index and its rows in order, so a run is one write.
pub(super) fn row_runs(mut bakes: Vec<(u32, Vec<[f16; 4]>)>) -> Vec<(u32, Vec<Vec<[f16; 4]>>)> {
    bakes.sort_by_key(|(index, _)| *index);
    let mut runs: Vec<(u32, Vec<Vec<[f16; 4]>>)> = Vec::new();
    for (index, texels) in bakes {
        match runs.last_mut() {
            Some((first, rows)) if *first + rows.len() as u32 == index => rows.push(texels),
            _ => runs.push((index, vec![texels])),
        }
    }
    runs
}

/// What one push's stacks drop past the caps, for the push line.
pub(super) fn dropped(stacks: &[StyleStack]) -> (usize, usize) {
    stacks.iter().fold((0, 0), |(fills, strokes), stack| {
        (
            fills + stack.fills.len() - kept_fills(&stack.fills).len(),
            strokes + stack.strokes.len() - kept_strokes(&stack.strokes).len(),
        )
    })
}

/// The style row texture and how the shader reads it: linear filtering along
/// distance, clamped at both ends so the reach and the deepest point hold.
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

    /// Writes a run of baked rows into the texture, `first` upward, in one go.
    pub fn upload_rows(&self, queue: &Queue, first: u32, rows: &[Vec<[f16; 4]>]) {
        if rows.is_empty() {
            return;
        }
        let bytes: Vec<u8> = rows
            .iter()
            .flatten()
            .flat_map(|texel| texel.map(|channel| channel.to_bits().to_le_bytes()))
            .flatten()
            .collect();
        queue.write_texture(
            TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: Origin3d {
                    x: 0,
                    y: first,
                    z: 0,
                },
                aspect: TextureAspect::All,
            },
            &bytes,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SHAPE_ROW_TEXELS * ROW_TEXEL_BYTES),
                rows_per_image: Some(rows.len() as u32),
            },
            Extent3d {
                width: SHAPE_ROW_TEXELS,
                height: rows.len() as u32,
                depth_or_array_layers: 1,
            },
        );
    }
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

/// Straight sRGB as premultiplied linear light — where fills composite.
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
/// Strokes composite in this space, the one the pass itself blends in.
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
fn encode_f32(premultiplied: [f32; 4], srgb_target: bool) -> [f32; 4] {
    let a = premultiplied[3];
    let out = if srgb_target || a <= 0.0 {
        [premultiplied[0], premultiplied[1], premultiplied[2]]
    } else {
        [0, 1, 2].map(|i| linear_channel_to_srgb(premultiplied[i] / a) * a)
    };
    [out[0], out[1], out[2], a]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::ramp::{HullCurve, HullHueDirection};

    /// Scales where one screen pixel is one hundredth of a world unit and a
    /// metre is a tenth, so pixel and metre widths are told apart.
    const SCALES: RowScales = RowScales {
        world_per_px: 0.01,
        world_per_m: 0.1,
    };
    const DEPTH: f64 = 1.0;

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

    fn stack(fills: Vec<Fill>, strokes: Vec<Stroke>) -> StyleStack {
        StyleStack { fills, strokes }
    }

    fn stroke(offset: f32, width: Length, rgba: [u8; 4], align: StrokeAlign) -> Stroke {
        Stroke {
            offset,
            width,
            rgba,
            align,
        }
    }

    /// A cache holding just this stack's fills, as a push of it leaves.
    fn cache_of(stack: &StyleStack) -> FillCache {
        let mut cache = FillCache::default();
        cache.refresh(std::slice::from_ref(stack));
        cache
    }

    fn row_of(stack: &StyleStack) -> (Vec<[f32; 4]>, BakedRow) {
        let baked = bake_row(stack, DEPTH, SCALES, true, &cache_of(stack));
        let texels = baked
            .texels
            .iter()
            .map(|texel| texel.map(f16::to_f32))
            .collect();
        (texels, baked)
    }

    /// The signed distance texel `i` of `baked` sits at.
    fn s_at(baked: &BakedRow, i: usize) -> f64 {
        -baked.reach + baked.span * i as f64 / (SHAPE_ROW_TEXELS - 1) as f64
    }

    fn close(a: [f32; 4], b: [f32; 4], what: &str) {
        for channel in 0..4 {
            assert!(
                (a[channel] - b[channel]).abs() < 1e-3,
                "{what} channel {channel}: {} vs {}",
                a[channel],
                b[channel]
            );
        }
    }

    #[test]
    fn a_solid_fill_is_constant_inside_and_gone_past_the_fade() {
        let rgba = [180u8, 90, 40, 128];
        let (row, baked) = row_of(&stack(vec![solid(rgba)], Vec::new()));
        assert_eq!(row.len(), SHAPE_ROW_TEXELS as usize);
        assert_eq!(
            baked.reach, SCALES.world_per_px,
            "no strokes: the fade alone"
        );

        let want = premultiplied_linear(rgba_to_unit(rgba));
        for (i, texel) in row.iter().enumerate() {
            let s = s_at(&baked, i);
            if s >= 0.0 {
                close(*texel, want, &format!("inside texel {i}"));
            } else if s <= -SCALES.world_per_px {
                close(*texel, [0.0; 4], &format!("outside texel {i}"));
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
        let (row, baked) = row_of(&stack(vec![fill], Vec::new()));

        // The first texel at or past the rim, and the last one.
        let rim = (0..row.len()).find(|&i| s_at(&baked, i) >= 0.0).unwrap();
        let t_rim = (s_at(&baked, rim) / DEPTH) as f32;
        for (texel, t) in [(row[rim], t_rim), (row[row.len() - 1], 1.0)] {
            let (rgb, alpha) = ramp.sample(t);
            let want = premultiplied_linear([rgb[0], rgb[1], rgb[2], alpha / 255.0]);
            close(texel, want, &format!("at t={t}"));
        }
    }

    #[test]
    fn two_fills_composite_bottom_to_top() {
        let under = [200u8, 0, 0, 255];
        let over_opaque = [0u8, 0, 200, 255];
        let (row, _) = row_of(&stack(vec![solid(under), solid(over_opaque)], Vec::new()));
        let last = row[row.len() - 1];
        let want = premultiplied_linear(rgba_to_unit(over_opaque));
        assert!((last[2] - want[2]).abs() < 1e-3, "the top layer wins");
        assert!(last[0] < 1e-3, "and hides the one below it");

        let half = [0u8, 0, 200, 128];
        let (blended, _) = row_of(&stack(vec![solid(under), solid(half)], Vec::new()));
        let last = blended[blended.len() - 1];
        assert!(last[0] > 0.0 && last[2] > 0.0, "both layers show");
    }

    #[test]
    fn an_outside_stroke_paints_its_band_and_sets_the_reach() {
        let white = stroke(
            0.0,
            Length::Px(6.0),
            [255, 255, 255, 255],
            StrokeAlign::Outside,
        );
        let (row, baked) = row_of(&stack(Vec::new(), vec![white]));
        let (outer, inner) = stroke_band(&white, DEPTH, SCALES);
        assert_eq!((outer, inner), (-6.0 * SCALES.world_per_px, 0.0));
        assert_eq!(
            baked.reach,
            SCALES.world_per_px - outer,
            "one pixel past the band"
        );

        let edge = 0.5 * SCALES.world_per_px;
        for (i, texel) in row.iter().enumerate() {
            let s = s_at(&baked, i);
            if s > outer + edge && s < inner - edge {
                close(*texel, [1.0; 4], &format!("band texel {i}"));
            } else if s < outer - edge || s > inner + edge {
                close(*texel, [0.0; 4], &format!("clear texel {i}"));
            }
        }
    }

    #[test]
    fn strokes_composite_in_stack_order_over_the_fill() {
        let red = stroke(0.5, Length::Px(8.0), [255, 0, 0, 255], StrokeAlign::Centre);
        let blue = stroke(0.5, Length::Px(4.0), [0, 0, 255, 255], StrokeAlign::Centre);
        let (row, baked) = row_of(&stack(vec![solid([0, 255, 0, 255])], vec![red, blue]));
        let centre = (0..row.len())
            .min_by(|&a, &b| {
                (s_at(&baked, a) - 0.5 * DEPTH)
                    .abs()
                    .total_cmp(&(s_at(&baked, b) - 0.5 * DEPTH).abs())
            })
            .unwrap();
        close(
            row[centre],
            [0.0, 0.0, 1.0, 1.0],
            "the later stroke is on top",
        );
        let in_red_only = (0..row.len())
            .find(|&i| {
                let s = s_at(&baked, i);
                s > 0.5 * DEPTH + 2.5 * SCALES.world_per_px
                    && s < 0.5 * DEPTH + 3.5 * SCALES.world_per_px
            })
            .unwrap();
        close(
            row[in_red_only],
            [1.0, 0.0, 0.0, 1.0],
            "red past blue's edge",
        );
        close(
            row[row.len() - 1],
            [0.0, 1.0, 0.0, 1.0],
            "the fill deeper than both",
        );
    }

    #[test]
    fn a_metre_width_follows_the_metre_scale() {
        let metres = stroke(0.0, Length::M(2.0), [0, 0, 0, 255], StrokeAlign::Inside);
        let pixels = stroke(0.0, Length::Px(2.0), [0, 0, 0, 255], StrokeAlign::Inside);
        assert_eq!(
            stroke_band(&metres, DEPTH, SCALES),
            (0.0, 2.0 * SCALES.world_per_m)
        );
        assert_eq!(
            stroke_band(&pixels, DEPTH, SCALES),
            (0.0, 2.0 * SCALES.world_per_px)
        );
    }

    #[test]
    fn strokes_and_fills_past_the_caps_are_dropped_and_counted() {
        let extra = 3;
        let overfull = stack(
            (0..SHAPE_FILLS_PER_STACK_CAP + extra)
                .map(|i| solid([i as u8, 0, 0, 255]))
                .collect(),
            (0..SHAPE_STROKES_PER_STACK_CAP + extra)
                .map(|i| {
                    stroke(
                        i as f32 / 100.0,
                        Length::Px(1.0),
                        [0; 4],
                        StrokeAlign::Centre,
                    )
                })
                .collect(),
        );
        assert_eq!(dropped(std::slice::from_ref(&overfull)), (extra, extra));
        assert_eq!(kept_fills(&overfull.fills).len(), SHAPE_FILLS_PER_STACK_CAP);
        assert_eq!(
            kept_strokes(&overfull.strokes).len(),
            SHAPE_STROKES_PER_STACK_CAP
        );

        // A stroke past the cap never widens the reach.
        let far = stroke(0.0, Length::Px(50.0), [0; 4], StrokeAlign::Outside);
        let mut strokes = vec![
            stroke(0.0, Length::Px(1.0), [0; 4], StrokeAlign::Inside);
            SHAPE_STROKES_PER_STACK_CAP
        ];
        strokes.push(far);
        assert_eq!(
            outward_reach(&strokes, DEPTH, SCALES),
            SCALES.world_per_px,
            "reach ignores what is dropped"
        );
    }

    /// A target that re-encodes on write gets linear light; one that does not
    /// gets sRGB, so the same colour lands the same way either way.
    #[test]
    fn colours_land_in_whichever_encoding_the_target_expects() {
        let rgba = [180u8, 90, 40, 255];
        let straight = rgba_to_unit(rgba);
        let filled = stack(vec![solid(rgba)], Vec::new());
        let last = SHAPE_ROW_TEXELS as usize - 1;

        let fills = cache_of(&filled);
        let linear = bake_row(&filled, DEPTH, SCALES, true, &fills).texels[last].map(f16::to_f32);
        assert!((linear[0] - srgb_channel_to_linear(straight[0])).abs() < 1e-3);

        let encoded = bake_row(&filled, DEPTH, SCALES, false, &fills).texels[last].map(f16::to_f32);
        assert!(
            (encoded[0] - straight[0]).abs() < 1e-3,
            "sRGB straight back"
        );
        assert!(
            encoded[0] > linear[0],
            "sRGB encoding lifts a mid-tone off its linear value"
        );

        let stroked = stack(
            Vec::new(),
            vec![stroke(1.0, Length::Px(4.0), rgba, StrokeAlign::Centre)],
        );
        let strokes = cache_of(&stroked);
        let stroke_linear =
            bake_row(&stroked, DEPTH, SCALES, true, &strokes).texels[last].map(f16::to_f32);
        let stroke_srgb =
            bake_row(&stroked, DEPTH, SCALES, false, &strokes).texels[last].map(f16::to_f32);
        assert!((stroke_linear[0] - linear[0]).abs() < 1e-3, "strokes agree");
        assert!((stroke_srgb[0] - encoded[0]).abs() < 1e-3);
    }

    /// The cache stands in for the ramps: a row baked through it is the row
    /// baked by sampling every gradient, to within what half floats keep.
    #[test]
    fn a_row_baked_through_the_fill_cache_matches_one_baked_from_the_ramps() {
        let cases = [
            ("solid", stack(vec![solid([180, 90, 40, 200])], Vec::new())),
            ("gradient", stack(vec![gradient()], Vec::new())),
            (
                "two fills",
                stack(vec![solid([200, 0, 0, 255]), gradient()], Vec::new()),
            ),
        ];
        for (what, stack) in cases {
            let cache = cache_of(&stack);
            for depth in [DEPTH, 0.05] {
                for scales in [
                    SCALES,
                    RowScales {
                        world_per_px: 0.003,
                        world_per_m: 0.02,
                    },
                ] {
                    let through = bake_row(&stack, depth, scales, true, &cache);
                    let direct = bake_with(&stack, depth, scales, true, None);
                    assert_eq!((through.reach, through.span), (direct.reach, direct.span));
                    for (i, (a, b)) in through.texels.iter().zip(&direct.texels).enumerate() {
                        close(
                            a.map(f16::to_f32),
                            b.map(f16::to_f32),
                            &format!("{what} texel {i} at depth {depth}"),
                        );
                    }
                }
            }
        }
    }

    /// A fill set no stack carries any more is dropped, so a bake of it falls
    /// back to the ramps and still lands on the same row.
    #[test]
    fn the_fill_cache_holds_what_the_last_push_carried_and_nothing_else() {
        let kept = stack(vec![gradient()], Vec::new());
        let gone = stack(vec![solid([1, 2, 3, 4])], Vec::new());
        let mut cache = FillCache::default();
        cache.refresh(&[kept.clone(), gone.clone()]);
        assert_eq!(cache.rows.len(), 2);

        cache.refresh(std::slice::from_ref(&kept));
        assert!(cache.row(kept_fills(&kept.fills)).is_some());
        assert!(cache.row(kept_fills(&gone.fills)).is_none());

        let missed = bake_row(&gone, DEPTH, SCALES, true, &cache);
        let direct = bake_with(&gone, DEPTH, SCALES, true, None);
        assert_eq!(missed.texels, direct.texels);
    }

    /// Two stacks whose fills agree bit for bit share one cached row; a
    /// changed byte anywhere in a fill names a different one.
    #[test]
    fn a_fill_set_is_named_by_its_bytes() {
        let one = vec![solid([10, 20, 30, 255]), gradient()];
        let same = vec![solid([10, 20, 30, 255]), gradient()];
        let shifted = vec![solid([10, 20, 31, 255]), gradient()];
        assert_eq!(fill_key(&one), fill_key(&same));
        assert_ne!(fill_key(&one), fill_key(&shifted));
        assert_ne!(fill_key(&one), fill_key(&one[..1]));

        let mut cache = FillCache::default();
        cache.refresh(&[
            stack(one, Vec::new()),
            stack(same, Vec::new()),
            stack(shifted, Vec::new()),
        ]);
        assert_eq!(cache.rows.len(), 2, "the matching pair shares a row");
    }

    /// Rebaked rows go up in consecutive runs, so a full rebake is one write.
    #[test]
    fn baked_rows_group_into_runs_of_consecutive_rows() {
        let texels = || vec![[f16::ZERO; 4]; SHAPE_ROW_TEXELS as usize];
        let bakes = [9u32, 4, 10, 3, 5]
            .into_iter()
            .map(|index| (index, texels()))
            .collect();
        let runs: Vec<(u32, usize)> = row_runs(bakes)
            .into_iter()
            .map(|(first, rows)| (first, rows.len()))
            .collect();
        assert_eq!(runs, vec![(3, 3), (9, 2)]);
        assert!(row_runs(Vec::new()).is_empty());
    }

    /// The tolerance is a fraction of each scale, and either scale alone
    /// crossing it is enough.
    #[test]
    fn a_scale_past_the_tolerance_counts_as_drifted() {
        let inside = 1.0 + SHAPE_ROW_REBAKE_TOLERANCE * 0.5;
        let outside = 1.0 + SHAPE_ROW_REBAKE_TOLERANCE * 2.0;
        let scaled = |px: f64, m: f64| RowScales {
            world_per_px: SCALES.world_per_px * px,
            world_per_m: SCALES.world_per_m * m,
        };
        assert!(!scales_drifted(SCALES, SCALES));
        assert!(!scales_drifted(SCALES, scaled(inside, inside)));
        assert!(scales_drifted(SCALES, scaled(outside, 1.0)));
        assert!(scales_drifted(SCALES, scaled(1.0, outside)));
        assert!(scales_drifted(SCALES, scaled(1.0 / outside, 1.0)));
    }

    #[test]
    fn style_row_layouts_are_pinned() {
        assert_eq!(
            SHAPE_ROW_FORMAT.target_pixel_byte_cost(),
            Some(ROW_TEXEL_BYTES),
            "four f16 channels per row texel: premultiplied RGBA"
        );
        assert_eq!(SHAPE_STYLE_ROW_CAP, SHAPE_FIELD_LAYERS);
    }
}
