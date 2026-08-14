//! Hull type and dials (`Hull`, `TraceSide`, `HullAlign`), plus what the
//! piece fill (`hull_fill`) and the debug pass share: the world anchor
//! (`centroid`/`hull_transform`), the rings quantisation, and the default
//! style table.

use glam::{DMat4, DVec2, Mat4, dvec3};

use super::hull_outline::StrokeFit;
use super::hull_ramp::HullStyleEntry;
use crate::camera::Camera;

/// One hull: a convex boundary ring (normalized-mercator world coords) plus
/// trace/draw radii, a trace side, a fractional ring count, and a
/// style-table index. `ring.len()` (K) selects the primitive:
/// K = 1 a circle, K = 2 a capsule, K >= 3 a rounded convex polygon
/// (FFI-validated convex). List order is z-order (see `hull_fill::build_pipeline`).
#[derive(Clone, Debug, PartialEq)]
pub struct Hull {
    pub ring: Vec<[f64; 2]>,
    pub rings: f32,
    pub style: u8,
    /// Offset of the hull's line from its ring, world units.
    pub trace_radius: f64,
    /// Which side of the ring the line runs.
    pub trace_side: TraceSide,
    /// The pen's own radius — half the brush width, world units.
    pub draw_radius: f64,
    /// How the pen sizes itself along the line.
    pub fit: StrokeFit,
    /// Multiplier on the pen: excess rides flat, under 1.0 eats in.
    pub draw: f64,
}

/// Which line a hull's trace circle generates its core from, relative to the
/// data ring. `Inside` is the sharp inner line (erosion — corners recede by
/// `r / sin(halfAngle)`, parts thinner than `2r` pinch). `Outside` is the
/// rounded outer line, implemented as extra draw dilation (dilation radii
/// compose additively) rather than erosion. Meaningless for K < 3.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TraceSide {
    #[default]
    Inside,
    Outside,
}

/// Where a hull's line runs against its data ring. The offset is always the
/// pen's own radius — there is no separate trace length on this dial:
/// `Inside` puts the ink's outer edge on the ring (the default look),
/// `Centre` straddles it, `Outside` puts the ink's inner edge on it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HullAlign {
    #[default]
    Inside,
    Centre,
    Outside,
}

impl Hull {
    /// Sets `draw_radius`/`trace_radius`/`trace_side` from a pen WIDTH
    /// (world units) and where its line runs against the ring: the pen's
    /// radius is half the width, and `align` turns that radius into a trace
    /// offset rather than a length of its own. The one derivation both the
    /// desktop harness and the FFI drive their dials through.
    pub fn set_pen_align(&mut self, pen_width: f64, align: HullAlign) {
        self.draw_radius = 0.5 * pen_width;
        self.trace_radius = match align {
            HullAlign::Centre => 0.0,
            HullAlign::Inside | HullAlign::Outside => self.draw_radius,
        };
        self.trace_side = match align {
            HullAlign::Outside => TraceSide::Outside,
            HullAlign::Inside | HullAlign::Centre => TraceSide::Inside,
        };
    }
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

    fn axis_square(min_x: f64) -> Vec<[f64; 2]> {
        vec![
            [min_x, 0.0],
            [min_x + 2.0, 0.0],
            [min_x + 2.0, 2.0],
            [min_x, 2.0],
        ]
    }

    fn plain_hull(ring: Vec<[f64; 2]>, draw_radius: f64) -> Hull {
        Hull {
            ring,
            rings: 1.0,
            style: 0,
            trace_radius: 0.0,
            trace_side: TraceSide::Inside,
            draw_radius,
            fit: StrokeFit::Adjusting,
            draw: 1.0,
        }
    }

    #[test]
    fn set_pen_align_produces_the_documented_field_triples() {
        // Pen 0 included: the degenerate case where inside/centre/outside
        // all collapse to the same zero radii, side still tracks align.
        for &pen_width in &[0.0, 20.0] {
            let draw_radius = 0.5 * pen_width;
            let mut hull = plain_hull(axis_square(0.0), 0.0);

            hull.set_pen_align(pen_width, HullAlign::Inside);
            assert_eq!(
                (hull.draw_radius, hull.trace_radius, hull.trace_side),
                (draw_radius, draw_radius, TraceSide::Inside),
                "inside, pen {pen_width}"
            );

            hull.set_pen_align(pen_width, HullAlign::Centre);
            assert_eq!(
                (hull.draw_radius, hull.trace_radius, hull.trace_side),
                (draw_radius, 0.0, TraceSide::Inside),
                "centre, pen {pen_width}"
            );

            hull.set_pen_align(pen_width, HullAlign::Outside);
            assert_eq!(
                (hull.draw_radius, hull.trace_radius, hull.trace_side),
                (draw_radius, draw_radius, TraceSide::Outside),
                "outside, pen {pen_width}"
            );
        }
    }
}
