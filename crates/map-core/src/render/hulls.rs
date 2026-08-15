//! Hull type and dials (`Hull`, `HullAlign`), plus what the piece fill
//! (`hull_fill`) and the debug pass share: the world anchor
//! (`centroid`/`hull_transform`), the rings quantisation, and the default
//! style table.

use glam::{DMat4, DVec2, Mat4, dvec3};

use super::hull_outline::HullFit;
use super::hull_ramp::HullStyleEntry;
use crate::camera::Camera;

/// One hull: a convex boundary ring (normalized-mercator world coords) plus
/// a brush radius, where its line runs against the ring, a spread
/// multiplier, a fractional ring count, and a style-table index.
/// `ring.len()` (K) selects the primitive: K = 1 a circle, K = 2 a capsule,
/// K >= 3 a rounded convex polygon (FFI-validated convex). List order is
/// z-order (see `hull_fill::build_pipeline`).
#[derive(Clone, Debug, PartialEq)]
pub struct Hull {
    pub ring: Vec<[f64; 2]>,
    pub rings: f32,
    pub style: u8,
    /// The brush's own radius, world units.
    pub brush: f64,
    /// Where the brush's line runs against the ring.
    pub align: HullAlign,
    /// How the brush sizes itself along the line.
    pub fit: HullFit,
    /// Multiplier on the brush: excess rides flat, under 1.0 eats in.
    pub spread: f64,
}

/// Where a hull's line runs against its data ring. The offset is always the
/// brush's own radius — there is no separate trace length on this dial:
/// `Inside` puts the ink's outer edge on the ring (the default look),
/// `Centre` straddles it, `Outside` puts the ink's inner edge on it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HullAlign {
    #[default]
    Inside,
    Centre,
    Outside,
}

/// `Hull::rings` quantisation step: bakes to 1/32-ring increments (~8 rings
/// max before `rings_q` saturates at 255/255).
const RINGS_QUANT: f32 = 32.0;

/// Bakes `Hull::rings` into the wire-quantised 0..1 value carried per hull
/// (`hull_fill`'s `FillRecord::rings_q`).
pub(super) fn bake_rings_q(rings: f32) -> f32 {
    (rings * RINGS_QUANT).round().clamp(0.0, 255.0) / 255.0
}

/// Centroid of every ring point across `hulls` — the shared f64 anchor a
/// hull set's GPU resources are built relative to. `DVec2::ZERO` for an
/// empty set (meaningless there: nothing is built). Mirrors
/// `strength_field`'s cell-set centroid.
pub(super) fn centroid(hulls: &[Hull]) -> DVec2 {
    let mut sum = DVec2::ZERO;
    let mut count = 0usize;
    for hull in hulls {
        for &[x, y] in &hull.ring {
            sum += DVec2::new(x, y);
            count += 1;
        }
    }
    if count == 0 {
        DVec2::ZERO
    } else {
        sum / count as f64
    }
}

/// Placement transform for the hull pass: camera matrix x anchor
/// translation — `strength_field::patina_transform`'s pattern, one shared
/// anchor for the whole hull set instead of one per hull.
pub(super) fn hull_transform(camera: &Camera, anchor: DVec2) -> Mat4 {
    let translation = DMat4::from_translation(dvec3(anchor.x, anchor.y, 0.0));
    (camera.matrix() * translation).as_mat4()
}

/// Default hull style table: entry 0 a themed placeholder, entry 1 ghost
/// grey, both linear (curve 0) with the interior at the same RGB, alpha 0.
/// `Engine::set_hull_styles`'s reset target for an empty replacement — exact
/// values are provisional, settled by eye at the banding point.
pub(super) const DEFAULT_HULL_STYLES: [HullStyleEntry; 2] = [
    HullStyleEntry::new([64, 160, 128, 200], [64, 160, 128, 0], 0),
    HullStyleEntry::new([128, 128, 128, 140], [128, 128, 128, 0], 0),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rings_quantisation_round_trips_two_point_five_rings() {
        let q = (2.5f32 * RINGS_QUANT).round().clamp(0.0, 255.0) / 255.0;
        assert_eq!(q, 80.0 / 255.0);
    }
}
