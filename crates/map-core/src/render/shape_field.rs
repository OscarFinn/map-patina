//! Per-shape distance fields: the bake read's output cached as a plain
//! texture, one layer per on-screen shape, rendered once and sampled once per
//! pixel afterwards. This module owns the layer array, which shape holds
//! which layer, and the records the shader reads them through.

use std::collections::{HashMap, HashSet};

use glam::DVec2;
use wgpu::{
    Device, Extent3d, Texture, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
    TextureView,
};

use super::on_screen;
use super::shape_cache::ShapeKey;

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

/// Which layer one shape's field sits in and how to read it. A zeroed record
/// names no field: its empty grid discards every sample. Flat scalars
/// matching `shape_pass.wgsl`'s `FieldRecord` byte for byte.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct FieldRecord {
    pub layer: u32,
    pub w: u32,
    pub h: u32,
    pub texel: f32,
    pub pad: [u32; 4],
}

impl FieldRecord {
    /// The grid this record names, as the shader reconstructs it.
    #[cfg(test)]
    pub fn frame(&self) -> FieldFrame {
        FieldFrame {
            w: self.w,
            h: self.h,
            texel: self.texel as f64,
        }
    }
}

/// A drawn shape as the field cache sees it: the key its field is held
/// under, the oriented box half-extents the field has to cover, and the
/// axis-aligned box the view is tested against.
#[derive(Clone, Debug)]
pub(super) struct FieldShape {
    pub key: ShapeKey,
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

impl Field {
    fn record(&self) -> FieldRecord {
        FieldRecord {
            layer: self.layer,
            w: self.frame.w,
            h: self.frame.h,
            texel: self.frame.texel as f32,
            pad: [0; 4],
        }
    }
}

/// One reconcile's output: a record per drawn instance, the fields still to
/// be drawn, and whether anything moved.
pub(super) struct FieldReconcile {
    pub records: Vec<FieldRecord>,
    pub jobs: Vec<FieldJob>,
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

/// Which shape holds which layer. A field lives while its shape is drawn and
/// on screen, and its layer returns to the free list the frame either stops
/// being true.
pub(super) struct ShapeFields {
    free: Vec<u32>,
    fields: HashMap<ShapeKey, Field>,
    /// Keys whose layer is claimed but not yet drawn by the field pass.
    pending: Vec<ShapeKey>,
}

impl Default for ShapeFields {
    fn default() -> Self {
        Self::new()
    }
}

impl ShapeFields {
    pub fn new() -> Self {
        Self {
            free: (0..SHAPE_FIELD_LAYERS).rev().collect(),
            fields: HashMap::new(),
            pending: Vec::new(),
        }
    }

    /// Frees the layer of every shape that left the drawn set or the view,
    /// and claims one for every on-screen drawn shape without one, sized from
    /// this frame's `scale`. A shape that finds no free layer keeps a zeroed
    /// record and draws nothing.
    pub fn reconcile(
        &mut self,
        shapes: &[FieldShape],
        view: Option<(DVec2, DVec2)>,
        scale: f64,
    ) -> FieldReconcile {
        let mut changed = false;
        let live: HashSet<&ShapeKey> = shapes
            .iter()
            .filter(|shape| on_screen(view, shape.bounds))
            .map(|shape| &shape.key)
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

        let texel = texel_for(scale);
        for shape in shapes {
            if !live.contains(&shape.key) || self.fields.contains_key(&shape.key) {
                continue;
            }
            let Some(layer) = self.free.pop() else {
                continue;
            };
            let frame = frame_for(shape.half, texel);
            self.fields
                .insert(shape.key.clone(), Field { layer, frame });
            self.pending.push(shape.key.clone());
            changed = true;
        }

        let mut first: HashMap<&ShapeKey, u32> = HashMap::new();
        let records = shapes
            .iter()
            .enumerate()
            .map(|(index, shape)| {
                first.entry(&shape.key).or_insert(index as u32);
                self.fields
                    .get(&shape.key)
                    .map_or_else(FieldRecord::default, Field::record)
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
            changed,
        }
    }

    /// Marks every pending field as drawn — called once the field passes that
    /// cover them are encoded.
    pub fn mark_built(&mut self) {
        self.pending.clear();
    }

    /// `key`'s record, absent while the shape holds no layer.
    #[cfg(test)]
    pub fn record_of(&self, key: &ShapeKey) -> Option<FieldRecord> {
        self.fields.get(key).map(Field::record)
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
    /// so a view of a given width holds a known number of them.
    fn at(seed: u32, x: f64) -> FieldShape {
        FieldShape {
            key: shape_key(seed),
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
        let mut fields = ShapeFields::new();
        let shapes = row(8);
        let outcome = fields.reconcile(&shapes, view(1.5, 3.5), 1e6);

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
        let mut fields = ShapeFields::new();
        let shapes = row(8);
        let before = fields.reconcile(&shapes, view(1.5, 4.5), 1e6);
        fields.mark_built();
        assert_eq!(before.jobs.len(), 3, "shapes 2, 3 and 4");

        let after = fields.reconcile(&shapes, view(2.5, 5.5), 1e6);
        assert_eq!(
            after
                .jobs
                .iter()
                .map(|job| job.instance)
                .collect::<Vec<_>>(),
            vec![5],
            "only the shape that entered is built"
        );
        assert!(
            fields.record_of(&shapes[2].key).is_none(),
            "2 left the view"
        );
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
        let mut fields = ShapeFields::new();
        let count = SHAPE_FIELD_LAYERS + 1;
        let shapes = row(count);
        let full = fields.reconcile(&shapes, view(-1.0, count as f64), 1e6);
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
        let again = fields.reconcile(&shapes, view(0.5, count as f64), 1e6);
        assert_eq!(
            again.jobs,
            vec![FieldJob {
                instance: count - 1,
                layer: freed
            }]
        );
    }

    #[test]
    fn a_settled_view_produces_no_jobs_however_the_zoom_moves() {
        let mut fields = ShapeFields::new();
        let shapes = row(6);
        let built = fields.reconcile(&shapes, view(-1.0, 6.0), 1e6);
        fields.mark_built();

        for scale in [1e6, 4e6, 2.5e5] {
            let again = fields.reconcile(&shapes, view(-1.0, 6.0), scale);
            assert!(!again.changed, "nothing moves at scale {scale}");
            assert!(again.jobs.is_empty());
            assert_eq!(again.records, built.records, "the same layers and grids");
        }
    }

    #[test]
    fn two_instances_of_one_shape_share_a_single_layer() {
        let mut fields = ShapeFields::new();
        let shapes = vec![at(0, 0.0), at(0, 0.0)];
        let outcome = fields.reconcile(&shapes, view(-1.0, 1.0), 1e6);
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
