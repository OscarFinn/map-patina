//! Per-shape distance fields and style rows: the bake read's output cached
//! as a plain texture, one layer per on-screen shape, beside the row its look
//! bakes to at the current scales. This module owns the layer array, which
//! shape holds which layer and row, and the records the shader reads.

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use glam::DVec2;
use half::f16;
use wgpu::{
    Device, Extent3d, Texture, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
    TextureView,
};

use super::on_screen;
use super::shape_cache::ShapeKey;
use super::shapes::StyleStack;
use super::style_rows::{self, FillCache, RowScales, SHAPE_STYLE_ROW_CAP};

/// Screen pixels one field texel covers at the zoom the field is built at.
pub(super) const SHAPE_FIELD_PX_PER_TEXEL: f64 = 2.0;

/// Texels of field beyond the oriented box on every side. A sample within
/// half a texel of the region edge discards, so a shape's ink may reach at
/// most `PAD - 0.5` texels past its box: inside-aligned strokes and the
/// one-pixel rim fade do.
pub(super) const SHAPE_FIELD_PAD_TEXELS: u32 = 8;

/// Texels per side of one layer, and so the largest field either side can be.
pub(super) const SHAPE_FIELD_LAYER_TEXELS: u32 = 128;

/// Layers in the array — how many shapes can hold a field at once.
pub(super) const SHAPE_FIELD_LAYERS: u32 = 256;

/// Layer texel format: one half float, the read's value over depth.
pub(super) const FIELD_FORMAT: TextureFormat = TextureFormat::R16Float;

/// World units one field texel covers at `scale` pixels per world unit.
pub(super) fn texel_for(scale: f64) -> f64 {
    SHAPE_FIELD_PX_PER_TEXEL / scale
}

/// A field's texel grid: the two side counts and the world size of one texel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct FieldFrame {
    pub w: u32,
    pub h: u32,
    pub texel: f64,
}

/// Texels across a half-extent at `texel`, the pad on both sides included.
fn side(half: f64, texel: f64) -> u32 {
    let content = (2.0 * half / texel).ceil().clamp(0.0, u32::MAX as f64) as u32;
    content.saturating_add(2 * SHAPE_FIELD_PAD_TEXELS)
}

/// The grid a box gets at `texel`, coarsened until both sides fit a layer.
pub(super) fn frame_for(half: DVec2, texel: f64) -> FieldFrame {
    let mut texel = texel;
    loop {
        let frame = FieldFrame {
            w: side(half.x, texel),
            h: side(half.y, texel),
            texel,
        };
        let over = (frame.w.max(frame.h) as f64) / SHAPE_FIELD_LAYER_TEXELS as f64;
        if over <= 1.0 {
            return frame;
        }
        texel *= over;
    }
}

/// Texel `(i, j)`'s world centre. This is the field's whole coordinate
/// system: the field pass places its texels by it and the sampler inverts it,
/// and neither uses anything else. The shader owns both halves, so this pair
/// exists to hold them to it.
#[cfg(test)]
pub(super) fn texel_centre(
    centre: DVec2,
    axis: DVec2,
    frame: &FieldFrame,
    i: f64,
    j: f64,
) -> DVec2 {
    let across = DVec2::new(-axis.y, axis.x);
    centre
        + (i + 0.5 - frame.w as f64 * 0.5) * frame.texel * axis
        + (j + 0.5 - frame.h as f64 * 0.5) * frame.texel * across
}

/// `texel_centre` inverted: where `p` falls in the field, in texels, with
/// texel `i`'s centre at `i + 0.5`.
#[cfg(test)]
pub(super) fn texel_at(centre: DVec2, axis: DVec2, frame: &FieldFrame, p: DVec2) -> DVec2 {
    let across = DVec2::new(-axis.y, axis.x);
    let q = p - centre;
    DVec2::new(q.dot(axis), q.dot(across)) / frame.texel
        + DVec2::new(frame.w as f64, frame.h as f64) * 0.5
}

/// Which layer one shape's field sits in and how to read it, and which style
/// row covers its signed distance `-reach` to `span - reach`. A zeroed
/// record names no field: its empty grid discards every sample. Flat
/// scalars matching `shape_pass.wgsl`'s `FieldRecord` byte for byte.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct FieldRecord {
    pub layer: u32,
    pub w: u32,
    pub h: u32,
    pub texel: f32,
    pub row: u32,
    pub reach: f32,
    pub span: f32,
    pub pad: u32,
}

/// A drawn shape as the field cache sees it: the key its field is held
/// under, the style its row bakes from, its depth, the oriented box
/// half-extents the field has to cover, and the axis-aligned box the view is
/// tested against.
#[derive(Clone, Debug)]
pub(super) struct FieldShape {
    pub key: ShapeKey,
    pub style: u32,
    pub depth: f64,
    pub half: DVec2,
    pub bounds: (DVec2, DVec2),
}

/// One field to draw this frame: whose record describes it, and the layer it
/// is drawn into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FieldJob {
    pub instance: u32,
    pub layer: u32,
}

/// One shape's held layer.
struct Field {
    layer: u32,
    frame: FieldFrame,
}

/// One shape's held style row and the distance range it was baked over.
#[derive(Clone, Copy)]
struct Row {
    index: u32,
    reach: f64,
    span: f64,
}

impl Field {
    fn record(&self, row: Row) -> FieldRecord {
        FieldRecord {
            layer: self.layer,
            w: self.frame.w,
            h: self.frame.h,
            texel: self.frame.texel as f32,
            row: row.index,
            reach: row.reach as f32,
            span: row.span as f32,
            pad: 0,
        }
    }
}

/// One reconcile's output: a record per drawn instance, the fields still to
/// be drawn, the rows baked this frame ready for the texture with the time
/// they took, and whether anything moved.
pub(super) struct FieldReconcile {
    pub records: Vec<FieldRecord>,
    pub jobs: Vec<FieldJob>,
    pub row_bakes: Vec<(u32, Vec<[f16; 4]>)>,
    pub row_bake: Duration,
    pub changed: bool,
}

/// The layer array the fields live in: one `D2Array` view the shape pass
/// samples, and one single-layer view per layer for the field pass to draw
/// into.
pub(super) struct FieldLayers {
    // Held so the texture outlives the views bound each frame.
    #[allow(dead_code)]
    texture: Texture,
    pub view: TextureView,
    pub layers: Vec<TextureView>,
}

impl FieldLayers {
    pub fn new(device: &Device) -> Self {
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("Shape Field Layers"),
            size: Extent3d {
                width: SHAPE_FIELD_LAYER_TEXELS,
                height: SHAPE_FIELD_LAYER_TEXELS,
                depth_or_array_layers: SHAPE_FIELD_LAYERS,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: FIELD_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("Shape Field Layers View"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let layers = (0..SHAPE_FIELD_LAYERS)
            .map(|layer| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("Shape Field Layer"),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        Self {
            texture,
            view,
            layers,
        }
    }
}

/// Which shape holds which layer and which row, held per shape and style
/// while the shape is drawn and on screen. Every held row is rebaked on the
/// first frame whose scales have drifted past `SHAPE_ROW_REBAKE_TOLERANCE`
/// from the ones they were baked at.
pub(super) struct ShapeFields {
    free: Vec<u32>,
    fields: HashMap<ShapeKey, Field>,
    /// Keys whose layer is claimed but not yet drawn by the field pass.
    pending: Vec<ShapeKey>,
    row_free: Vec<u32>,
    rows: HashMap<(ShapeKey, u32), Row>,
    baked_at: Option<RowScales>,
    fills: FillCache,
    srgb_target: bool,
}

impl ShapeFields {
    /// `srgb_target` says the colour attachment re-encodes on write, so rows
    /// bake linear light; otherwise they bake sRGB.
    pub fn new(srgb_target: bool) -> Self {
        Self {
            free: (0..SHAPE_FIELD_LAYERS).rev().collect(),
            fields: HashMap::new(),
            pending: Vec::new(),
            row_free: (0..SHAPE_STYLE_ROW_CAP).rev().collect(),
            rows: HashMap::new(),
            baked_at: None,
            fills: FillCache::default(),
            srgb_target,
        }
    }

    /// Brings the fill cache in line with a push's stacks; rows bake off it
    /// from here on.
    pub fn refresh_fills(&mut self, stacks: &[StyleStack]) {
        self.fills.refresh(stacks);
    }

    /// Frees the layer and row of every shape that left the drawn set or the
    /// view, claims both for every on-screen shape without them at this
    /// frame's `scales`, and rebakes every held row when the scales moved. A
    /// shape that finds no free layer or row keeps a zeroed record.
    pub fn reconcile(
        &mut self,
        shapes: &[FieldShape],
        view: Option<(DVec2, DVec2)>,
        scales: RowScales,
        stacks: &[StyleStack],
    ) -> FieldReconcile {
        let mut changed = false;
        let live: HashSet<&ShapeKey> = shapes
            .iter()
            .filter(|shape| on_screen(view, shape.bounds))
            .map(|shape| &shape.key)
            .collect();
        let live_rows: HashSet<(&ShapeKey, u32)> = shapes
            .iter()
            .filter(|shape| live.contains(&shape.key))
            .map(|shape| (&shape.key, shape.style))
            .collect();
        let stale: Vec<ShapeKey> = self
            .fields
            .keys()
            .filter(|key| !live.contains(key))
            .cloned()
            .collect();
        for key in stale {
            if let Some(field) = self.fields.remove(&key) {
                self.free.push(field.layer);
            }
            self.pending.retain(|held| held != &key);
            changed = true;
        }
        let stale_rows: Vec<(ShapeKey, u32)> = self
            .rows
            .keys()
            .filter(|(key, style)| !live_rows.contains(&(key, *style)))
            .cloned()
            .collect();
        for pair in stale_rows {
            if let Some(row) = self.rows.remove(&pair) {
                self.row_free.push(row.index);
            }
            changed = true;
        }

        // Held rows stay as baked until either scale has drifted past the
        // tolerance; a row claimed this frame bakes at this frame's scales.
        let rebake_all = self
            .baked_at
            .is_none_or(|baked| style_rows::scales_drifted(baked, scales));
        if rebake_all {
            self.baked_at = Some(scales);
        }
        let texel = texel_for(1.0 / scales.world_per_px);
        let mut row_bakes = Vec::new();
        let mut row_bake = Duration::ZERO;
        let mut baked: HashSet<(ShapeKey, u32)> = HashSet::new();
        let empty = StyleStack::default();
        for shape in shapes {
            if !live.contains(&shape.key) {
                continue;
            }
            if !self.fields.contains_key(&shape.key)
                && let Some(layer) = self.free.pop()
            {
                let frame = frame_for(shape.half, texel);
                self.fields
                    .insert(shape.key.clone(), Field { layer, frame });
                self.pending.push(shape.key.clone());
                changed = true;
            }

            let pair = (shape.key.clone(), shape.style);
            let held = self.rows.get(&pair).copied();
            let index = match held {
                Some(_) if !rebake_all => continue,
                Some(row) => row.index,
                None => match self.row_free.pop() {
                    Some(index) => index,
                    None => continue,
                },
            };
            if !baked.insert(pair.clone()) {
                continue;
            }
            let stack = stacks.get(shape.style as usize).unwrap_or(&empty);
            let row =
                style_rows::bake_row(stack, shape.depth, scales, self.srgb_target, &self.fills);
            row_bake += row.bake;
            row_bakes.push((index, row.texels));
            self.rows.insert(
                pair,
                Row {
                    index,
                    reach: row.reach,
                    span: row.span,
                },
            );
            changed = true;
        }

        let mut first: HashMap<&ShapeKey, u32> = HashMap::new();
        let records = shapes
            .iter()
            .enumerate()
            .map(|(index, shape)| {
                first.entry(&shape.key).or_insert(index as u32);
                let field = self.fields.get(&shape.key);
                let row = self.rows.get(&(shape.key.clone(), shape.style));
                match (field, row) {
                    (Some(field), Some(row)) => field.record(*row),
                    _ => FieldRecord::default(),
                }
            })
            .collect();
        let jobs = self
            .pending
            .iter()
            .filter_map(|key| {
                Some(FieldJob {
                    instance: *first.get(key)?,
                    layer: self.fields.get(key)?.layer,
                })
            })
            .collect();

        FieldReconcile {
            records,
            jobs,
            row_bakes,
            row_bake,
            changed,
        }
    }

    /// Rows held right now.
    pub fn rows_in_use(&self) -> usize {
        self.rows.len()
    }

    /// Marks every pending field as drawn — called once the field passes that
    /// cover them are encoded.
    pub fn mark_built(&mut self) {
        self.pending.clear();
    }

    /// Whether `key` holds a layer right now.
    #[cfg(test)]
    pub fn holds_layer(&self, key: &ShapeKey) -> bool {
        self.fields.contains_key(key)
    }

    /// The grid `key`'s field fills, absent while the shape holds no layer.
    #[cfg(test)]
    pub fn frame_of(&self, key: &ShapeKey) -> Option<FieldFrame> {
        self.fields.get(key).map(|field| field.frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{Camera, Pose, Viewport};
    use crate::render::shape_outline::HullFit;
    use crate::render::shapes::{HullAlign, ShapeGeometry};

    fn camera_at(zoom: f64) -> Camera {
        Camera::new(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom,
                bearing: 0.0,
                pitch: 0.0,
            },
            Viewport::new(256.0, 256.0),
        )
    }

    /// A geometry distinct per `seed`, so its `ShapeKey` is too.
    fn shape_key(seed: u32) -> ShapeKey {
        ShapeKey::from(&ShapeGeometry {
            ring: vec![[0.0, 0.0], [1.0, 0.0], [1.0, seed as f64 + 1.0]],
            brush: 0.1,
            align: HullAlign::Inside,
            fit: HullFit::Adjusting,
            spread: 1.0,
        })
    }

    /// Shape `seed`, a unit box at `x` on the x axis — one per integer step,
    /// so a view of a given width holds a known number of them. Every shape
    /// paints with style 0.
    fn at(seed: u32, x: f64) -> FieldShape {
        FieldShape {
            key: shape_key(seed),
            style: 0,
            depth: 0.2,
            half: DVec2::new(0.2, 0.2),
            bounds: (DVec2::new(x - 0.25, -0.25), DVec2::new(x + 0.25, 0.25)),
        }
    }

    /// A view spanning `[min, max]` on the x axis, tall enough to hold every
    /// shape `at` places.
    fn view(min: f64, max: f64) -> Option<(DVec2, DVec2)> {
        Some((DVec2::new(min, -1.0), DVec2::new(max, 1.0)))
    }

    /// A row of shapes one unit apart, seeded in order.
    fn row(count: u32) -> Vec<FieldShape> {
        (0..count).map(|seed| at(seed, seed as f64)).collect()
    }

    /// The scales at `scale` pixels per world unit, a metre a fixed tenth of
    /// a pixel.
    fn scales(scale: f64) -> RowScales {
        RowScales {
            world_per_px: 1.0 / scale,
            world_per_m: 0.1 / scale,
        }
    }

    /// The one style every test shape paints with: a solid fill, no strokes.
    fn stacks() -> Vec<StyleStack> {
        vec![StyleStack {
            fills: vec![crate::render::shapes::Fill::Solid {
                rgba: [10, 20, 30, 255],
            }],
            strokes: Vec::new(),
        }]
    }

    fn reconcile(
        fields: &mut ShapeFields,
        shapes: &[FieldShape],
        view: Option<(DVec2, DVec2)>,
        scale: f64,
    ) -> FieldReconcile {
        let stacks = stacks();
        fields.refresh_fills(&stacks);
        fields.reconcile(shapes, view, scales(scale), &stacks)
    }

    #[test]
    fn a_field_texel_is_a_fixed_number_of_screen_pixels() {
        for zoom in [4.0, 10.75, 17.0] {
            let camera = camera_at(zoom);
            let texel = texel_for(camera.scale());
            assert!(
                (texel * camera.scale() - SHAPE_FIELD_PX_PER_TEXEL).abs()
                    < 1e-12 * SHAPE_FIELD_PX_PER_TEXEL,
                "a texel is {} pixels wide at zoom {zoom}",
                texel * camera.scale()
            );
        }
        // One zoom level in halves the world size of a texel.
        let coarse = texel_for(camera_at(10.0).scale());
        let fine = texel_for(camera_at(11.0).scale());
        assert!((coarse - 2.0 * fine).abs() < 1e-18 * coarse);
    }

    #[test]
    fn a_frame_covers_the_box_plus_the_pad_on_every_side() {
        let texel = 1e-6;
        // Half-extents chosen so the content count is exact, leaving the pad
        // as the whole of the difference.
        let half = DVec2::new(20.5 * texel, 12.0 * texel);
        let frame = frame_for(half, texel);
        assert_eq!(frame.texel, texel, "nothing forces a coarsening here");
        assert_eq!(frame.w, 41 + 2 * SHAPE_FIELD_PAD_TEXELS);
        assert_eq!(frame.h, 24 + 2 * SHAPE_FIELD_PAD_TEXELS);

        let pad = SHAPE_FIELD_PAD_TEXELS as f64 * frame.texel;
        let reach = texel_centre(DVec2::ZERO, DVec2::X, &frame, frame.w as f64 - 1.0, 0.0);
        assert!(reach.x >= half.x + pad - frame.texel);
    }

    #[test]
    fn a_box_too_big_for_a_layer_coarsens_until_it_fits() {
        let texel = 1e-6;
        let cases = [
            DVec2::splat(4.0 * SHAPE_FIELD_LAYER_TEXELS as f64 * texel),
            DVec2::new(9.0 * SHAPE_FIELD_LAYER_TEXELS as f64 * texel, texel),
        ];
        for half in cases {
            let frame = frame_for(half, texel);
            assert!(
                frame.w <= SHAPE_FIELD_LAYER_TEXELS && frame.h <= SHAPE_FIELD_LAYER_TEXELS,
                "{half} still needs {} x {} texels",
                frame.w,
                frame.h
            );
            assert!(frame.texel > texel, "{half} had to coarsen");
            // Still the box plus the pad, at the coarser texel.
            let content = DVec2::new(
                (frame.w - 2 * SHAPE_FIELD_PAD_TEXELS) as f64,
                (frame.h - 2 * SHAPE_FIELD_PAD_TEXELS) as f64,
            ) * frame.texel;
            assert!(content.x >= 2.0 * half.x && content.y >= 2.0 * half.y);
        }
    }

    #[test]
    fn the_frame_formula_round_trips_on_a_turned_box() {
        let axis = DVec2::new(3.0, 1.0).normalize();
        let centre = DVec2::new(0.37, 0.62);
        let frame = frame_for(DVec2::new(7e-5, 3e-5), 1e-6);
        for step in 0..64u32 {
            let i = ((step * 37) % frame.w) as f64;
            let j = ((step * 53) % frame.h) as f64;
            let p = texel_centre(centre, axis, &frame, i, j);
            let back = texel_at(centre, axis, &frame, p);
            assert!(
                (back - DVec2::new(i + 0.5, j + 0.5)).length() < 1e-9,
                "texel ({i}, {j}) came back as {back}"
            );
        }
    }

    #[test]
    fn only_the_shapes_the_view_reaches_hold_a_layer() {
        let mut fields = ShapeFields::new(true);
        let shapes = row(8);
        let outcome = reconcile(&mut fields, &shapes, view(1.5, 3.5), 1e6);

        // Shapes 2 and 3 straddle the view; nothing else comes near it.
        assert_eq!(
            outcome
                .jobs
                .iter()
                .map(|job| job.instance)
                .collect::<Vec<_>>(),
            vec![2, 3]
        );
        for (index, record) in outcome.records.iter().enumerate() {
            let wanted = index == 2 || index == 3;
            assert_eq!(
                record.w > 0,
                wanted,
                "shape {index} holds a field: {wanted}"
            );
        }
    }

    #[test]
    fn a_pan_builds_only_what_entered_and_frees_only_what_left() {
        let mut fields = ShapeFields::new(true);
        let shapes = row(8);
        let before = reconcile(&mut fields, &shapes, view(1.5, 4.5), 1e6);
        fields.mark_built();
        assert_eq!(before.jobs.len(), 3, "shapes 2, 3 and 4");

        let after = reconcile(&mut fields, &shapes, view(2.5, 5.5), 1e6);
        assert_eq!(
            after
                .jobs
                .iter()
                .map(|job| job.instance)
                .collect::<Vec<_>>(),
            vec![5],
            "only the shape that entered is built"
        );
        assert!(!fields.holds_layer(&shapes[2].key), "2 left the view");
        for index in [3, 4] {
            assert_eq!(
                after.records[index], before.records[index],
                "shape {index} stayed, so it kept its layer and grid"
            );
        }
        // The layer shape 2 gave back is the one shape 5 was handed.
        assert_eq!(after.records[5].layer, before.records[2].layer);
    }

    #[test]
    fn a_shape_that_finds_no_free_layer_waits_for_one() {
        let mut fields = ShapeFields::new(true);
        let count = SHAPE_FIELD_LAYERS + 1;
        let shapes = row(count);
        let full = reconcile(&mut fields, &shapes, view(-1.0, count as f64), 1e6);
        fields.mark_built();
        assert_eq!(full.jobs.len(), SHAPE_FIELD_LAYERS as usize);
        let held: HashSet<u32> = full
            .records
            .iter()
            .filter(|record| record.w > 0)
            .map(|record| record.layer)
            .collect();
        assert_eq!(held.len(), SHAPE_FIELD_LAYERS as usize, "every layer once");
        assert_eq!(
            full.records[count as usize - 1],
            FieldRecord::default(),
            "the shape past the last layer draws nothing"
        );

        // Drop the first shape out of the view: its layer is what the waiting
        // one is handed.
        let freed = full.records[0].layer;
        let again = reconcile(&mut fields, &shapes, view(0.5, count as f64), 1e6);
        assert_eq!(
            again.jobs,
            vec![FieldJob {
                instance: count - 1,
                layer: freed
            }]
        );
    }

    /// A zoom change rebuilds no field and rebakes every held row; the same
    /// zoom again bakes nothing.
    #[test]
    fn a_settled_view_rebakes_its_rows_on_a_zoom_change_and_builds_no_field() {
        let mut fields = ShapeFields::new(true);
        let shapes = row(6);
        let built = reconcile(&mut fields, &shapes, view(-1.0, 6.0), 1e6);
        fields.mark_built();
        assert_eq!(built.row_bakes.len(), 6, "one row per shape");

        let same = reconcile(&mut fields, &shapes, view(-1.0, 6.0), 1e6);
        assert!(!same.changed, "the same scales again move nothing");
        assert!(same.jobs.is_empty() && same.row_bakes.is_empty());
        assert_eq!(same.records, built.records);

        for scale in [4e6, 2.5e5] {
            let again = reconcile(&mut fields, &shapes, view(-1.0, 6.0), scale);
            assert!(again.jobs.is_empty(), "no field builds at scale {scale}");
            assert_eq!(again.row_bakes.len(), 6, "every row rebakes");
            assert!(again.changed);
            for (index, (before, after)) in built.records.iter().zip(&again.records).enumerate() {
                assert_eq!(
                    (before.layer, before.w, before.h, before.texel, before.row),
                    (after.layer, after.w, after.h, after.texel, after.row),
                    "shape {index} keeps its layer, grid and row"
                );
                assert_ne!(
                    before.reach, after.reach,
                    "shape {index}'s row spans a new reach"
                );
            }
        }
    }

    /// A scale that has barely moved leaves every row and record as baked;
    /// one past the tolerance rebakes the lot.
    #[test]
    fn a_scale_inside_the_tolerance_keeps_its_rows_and_past_it_rebakes_them() {
        let mut fields = ShapeFields::new(true);
        let shapes = row(6);
        let scale = 1e6;
        let seen = view(-1.0, 6.0);
        let built = reconcile(&mut fields, &shapes, seen, scale);
        fields.mark_built();
        assert_eq!(built.row_bakes.len(), 6, "one row per shape");

        // A scale divided by `1 + f` moves each world-per-unit scale by `f`.
        let moved = |f: f64| scale / (1.0 + f);
        let inside = reconcile(
            &mut fields,
            &shapes,
            seen,
            moved(style_rows::SHAPE_ROW_REBAKE_TOLERANCE / 2.0),
        );
        assert!(inside.row_bakes.is_empty(), "inside the tolerance: no bake");
        assert!(!inside.changed && inside.jobs.is_empty());
        assert_eq!(inside.records, built.records, "every record as baked");

        let outside = reconcile(
            &mut fields,
            &shapes,
            seen,
            moved(2.0 * style_rows::SHAPE_ROW_REBAKE_TOLERANCE),
        );
        assert_eq!(outside.row_bakes.len(), 6, "past it: every row rebakes");
        assert!(outside.changed && outside.jobs.is_empty());
    }

    /// The field is the geometry's, the row is the geometry's and the
    /// style's: two looks on one shape share a layer and hold a row each.
    #[test]
    fn two_styles_on_one_geometry_hold_two_rows_and_one_layer() {
        let mut fields = ShapeFields::new(true);
        let mut second = at(0, 0.0);
        second.style = 1;
        let shapes = vec![at(0, 0.0), second];
        let mut stacks = stacks();
        stacks.push(StyleStack::default());
        fields.refresh_fills(&stacks);
        let outcome = fields.reconcile(&shapes, view(-1.0, 1.0), scales(1e6), &stacks);
        assert_eq!(outcome.jobs.len(), 1, "one field for the pair");
        assert_eq!(outcome.row_bakes.len(), 2, "a row each");
        assert_eq!(outcome.records[0].layer, outcome.records[1].layer);
        assert_ne!(outcome.records[0].row, outcome.records[1].row);
        assert_eq!(fields.rows_in_use(), 2);
    }

    #[test]
    fn two_instances_of_one_shape_share_a_single_layer() {
        let mut fields = ShapeFields::new(true);
        let shapes = vec![at(0, 0.0), at(0, 0.0)];
        let outcome = reconcile(&mut fields, &shapes, view(-1.0, 1.0), 1e6);
        assert_eq!(
            outcome.jobs,
            vec![FieldJob {
                instance: 0,
                layer: outcome.records[0].layer
            }],
            "one build for the pair"
        );
        assert_eq!(outcome.records[0], outcome.records[1]);
    }
}
