//! Ring families the shape tests sweep over, plus the dialled
//! `ShapeGeometry` they are fed through.

use super::shape_outline::HullFit;
use super::shapes::{HullAlign, ShapeGeometry};

pub(super) fn square_ring(half_side: f64) -> Vec<[f64; 2]> {
    vec![
        [-half_side, -half_side],
        [half_side, -half_side],
        [half_side, half_side],
        [-half_side, half_side],
    ]
}

/// A convex kite with an apex angle of `apex_deg` at the origin:
/// `arm_len`-long edges out to the wing vertices, `base_bulge` further out to
/// the opposite vertex on the +y axis of symmetry.
pub(super) fn kite_ring(apex_deg: f64, arm_len: f64, base_bulge: f64) -> Vec<[f64; 2]> {
    let half = (apex_deg / 2.0).to_radians();
    let wing_y = arm_len * half.cos();
    let wing_x = arm_len * half.sin();
    vec![
        [0.0, 0.0],
        [wing_x, wing_y],
        [0.0, wing_y + base_bulge],
        [-wing_x, wing_y],
    ]
}

pub(super) fn regular_ring(k: usize, radius: f64) -> Vec<[f64; 2]> {
    (0..k)
        .map(|i| {
            let angle = std::f64::consts::TAU * (i as f64 / k as f64);
            [radius * angle.cos(), radius * angle.sin()]
        })
        .collect()
}

/// The convex hull of a `body` circle and a tip `reach` out along +y — a fat
/// body with one thin protruding lobe.
pub(super) fn lobe_ring(body: f64, reach: f64, body_points: usize) -> Vec<[f64; 2]> {
    let spike = std::f64::consts::FRAC_PI_2;
    let half_gap = (body / reach).acos();
    let (t1, t2) = (spike - half_gap, spike + half_gap);
    let span = (t1 + std::f64::consts::TAU) - t2;

    let mut ring = vec![[body * t2.cos(), body * t2.sin()]];
    for i in 1..body_points {
        let angle = t2 + span * (i as f64) / (body_points as f64);
        ring.push([body * angle.cos(), body * angle.sin()]);
    }
    ring.push([body * t1.cos(), body * t1.sin()]);
    ring.push([reach * spike.cos(), reach * spike.sin()]);
    ring
}

/// A square, a long rectangle, kites from blunt to sharp, and two regular
/// polygons — the varied convex sweep family.
pub(super) fn sweep_rings() -> Vec<Vec<[f64; 2]>> {
    vec![
        square_ring(5.0),
        vec![[0.0, 0.0], [30.0, 0.0], [30.0, 4.0], [0.0, 4.0]],
        kite_ring(20.0, 10.0, 2.0),
        kite_ring(120.0, 6.0, 9.0),
        regular_ring(6, 5.0),
        regular_ring(24, 5.0),
    ]
}

/// The fit families at their own ground scale: MIXED (a spike and a blunt
/// corner on one ring), LOBE (a fat body with one thin lobe), HEXAGON
/// (nothing pinches), SLIVER (a long thin kite).
pub(super) fn fits_rings() -> Vec<(&'static str, Vec<[f64; 2]>)> {
    vec![
        ("mixed", kite_ring(10.0, 150.0, 2.3)),
        ("lobe", lobe_ring(60.0, 250.0, 6)),
        ("hexagon", regular_ring(6, 80.0)),
        ("sliver", kite_ring(8.0, 100.0, 15.0)),
    ]
}

/// Brush radii the readback and box tests sweep, as fractions of a ring's
/// widest axis: a hairline and a heavy edge.
pub(super) const BRUSH_FRACTIONS: [f64; 2] = [0.02, 0.08];

/// Turn the box tests apply to a ring so its own long axis leaves the map
/// axes, in degrees.
pub(super) const OFF_AXIS_DEGREES: f64 = 27.0;

/// The widest of `ring`'s two axis extents.
pub(super) fn ring_span(ring: &[[f64; 2]]) -> f64 {
    let extent = |axis: usize| {
        let values = ring.iter().map(|p| p[axis]);
        values.clone().fold(f64::MIN, f64::max) - values.fold(f64::MAX, f64::min)
    };
    extent(0).max(extent(1))
}

/// `ring` turned by `degrees` about its own centroid.
pub(super) fn rotated_ring(ring: &[[f64; 2]], degrees: f64) -> Vec<[f64; 2]> {
    let n = ring.len() as f64;
    let cx = ring.iter().map(|p| p[0]).sum::<f64>() / n;
    let cy = ring.iter().map(|p| p[1]).sum::<f64>() / n;
    let (sin, cos) = degrees.to_radians().sin_cos();
    ring.iter()
        .map(|&[x, y]| {
            let (dx, dy) = (x - cx, y - cy);
            [cx + dx * cos - dy * sin, cy + dx * sin + dy * cos]
        })
        .collect()
}

/// A hull at inside alignment with a brush of radius `half` (so its trace
/// offset is `half` too), at the adjusting fit and the plain spread.
pub(super) fn hull_with(ring: Vec<[f64; 2]>, half: f64) -> ShapeGeometry {
    ShapeGeometry {
        ring,
        brush: half,
        align: HullAlign::Inside,
        fit: HullFit::Adjusting,
        spread: 1.0,
    }
}

/// A small axis-aligned square centred at `(cx, cy)` — its own centroid
/// lands exactly on that centre, so a test can place content precisely.
pub(super) fn square_at(cx: f64, cy: f64, half: f64, brush: f64) -> ShapeGeometry {
    hull_with(
        vec![
            [cx - half, cy - half],
            [cx + half, cy - half],
            [cx + half, cy + half],
            [cx - half, cy + half],
        ],
        brush,
    )
}
