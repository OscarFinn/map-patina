//! Ring families the shape tests sweep over, plus the dialled `Hull` they
//! are fed through — the same shapes `hull_fill`'s own test module builds.

use super::hull_outline::HullFit;
use super::hulls::{Hull, HullAlign};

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

/// A hull at inside alignment with a brush of radius `half` (so its trace
/// offset is `half` too), at the adjusting fit and the plain spread.
pub(super) fn hull_with(ring: Vec<[f64; 2]>, half: f64) -> Hull {
    Hull {
        ring,
        rings: 1.0,
        style: 1,
        brush: half,
        align: HullAlign::Inside,
        fit: HullFit::Adjusting,
        spread: 1.0,
    }
}

/// A small axis-aligned square centred at `(cx, cy)` — its own centroid
/// lands exactly on that centre, so a test can place content precisely.
pub(super) fn square_at(cx: f64, cy: f64, half: f64, brush: f64) -> Hull {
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
