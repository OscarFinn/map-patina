//! Trace-path construction: the data ring's own points moved inward along
//! their bisectors, each carrying the size that fits where it landed.

use glam::DVec2;

/// Relative tolerance for this module's degeneracy tests. Applied directly to
/// unit-vector quantities, scaled by the ring's bbox diagonal for lengths.
const EPS_REL: f64 = 1e-9;

/// One moved ring point: where it landed, and the radius of the circle that
/// fits there — its distance to the nearest ring edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PathPoint {
    pub pos: [f64; 2],
    pub fitted: f64,
}

/// The line a hull's pen strokes: the data ring with every point moved
/// inward, in ring order, wound counter-clockwise.
pub(super) type TracePath = Vec<PathPoint>;

/// Trace path of convex `ring` (any winding, K >= 1) at radius `trace`: each
/// ring point slid along its inward bisector by `trace`, stopping early where
/// it reaches the middle of the shape or where its edge would fold.
/// `trace` clamps at 0. A ring with no interior to slide into (K < 3, or
/// K >= 3 with vanishing area) is its own path, every point fitting 0 —
/// the engine's existing K < 3 rule: a point or a segment has no inside.
/// Two passes: every point's slide is chosen on its own, then any point that
/// dived past its neighbours is pulled back onto their chord. `fitted` is
/// read off the final position, so the circle a point carries is the one that
/// fits where it actually ended up.
pub(super) fn trace_path(ring: &[[f64; 2]], trace: f64) -> TracePath {
    build_path(ring, trace).0
}

/// `trace_path`'s own build, plus the chord-repair passes it took — the count
/// the tests hold to its cap.
fn build_path(ring: &[[f64; 2]], trace: f64) -> (TracePath, usize) {
    let trace = trace.max(0.0);
    let raw: Vec<DVec2> = ring.iter().map(|&[x, y]| DVec2::new(x, y)).collect();
    let eps = EPS_REL * extent(&raw);
    let pts = prepare_ring(raw, eps);

    if pts.len() < 3 || polygon_area(&pts).abs() <= eps * extent(&pts) {
        let path = pts
            .into_iter()
            .map(|p| PathPoint {
                pos: to_arr(p),
                fitted: 0.0,
            })
            .collect();
        return (path, 0);
    }

    let edges = edge_lines(&pts);
    let mut slides: Vec<Slide> = (0..pts.len())
        .map(|i| desired_slide(&pts, &edges, i, trace))
        .collect();
    let passes = repair_chords(&pts, &mut slides, eps);

    let path = (0..pts.len())
        .map(|i| {
            let pos = slides[i].landing(pts[i]);
            PathPoint {
                pos: to_arr(pos),
                fitted: fitted_size(&edges, pos),
            }
        })
        .collect();
    (path, passes)
}

/// How far a ring point travels, and which way.
#[derive(Clone, Copy)]
struct Slide {
    dir: DVec2,
    distance: f64,
}

impl Slide {
    /// Where this slide puts ring point `p`.
    fn landing(&self, p: DVec2) -> DVec2 {
        p + self.dir * self.distance
    }
}

/// One ring edge as an inward half-plane: `n . p >= c` holds inside the ring,
/// and `n . p - c` is the euclidean distance to that edge's line.
#[derive(Clone, Copy)]
struct EdgeLine {
    n: DVec2,
    c: f64,
}

/// Each edge of counter-clockwise `pts` as its inward half-plane: rotating an
/// edge direction 90 degrees left points into the polygon at that winding.
fn edge_lines(pts: &[DVec2]) -> Vec<EdgeLine> {
    let k = pts.len();
    (0..k)
        .map(|i| {
            let (a, b) = (pts[i], pts[(i + 1) % k]);
            let dir = (b - a).normalize();
            let n = DVec2::new(-dir.y, dir.x);
            EdgeLine { n, c: n.dot(a) }
        })
        .collect()
}

/// Ring point `i`'s own slide: along the bisector of its two edges, by
/// `trace` or to the middle, whichever comes first.
/// The middle is where a wall other than its own two becomes as near: its own
/// walls fall behind at `sin_half` per unit travelled and edge `l` at
/// `n_l . bisector`, so the two meet after `gap_l / (sin_half - n_l .
/// bisector)`, and only ever ahead of the point where that closing rate is
/// positive.
/// A zero-width spike (its two edges facing exactly opposite) has no bisector
/// to travel: the point stays put.
fn desired_slide(pts: &[DVec2], edges: &[EdgeLine], i: usize, trace: f64) -> Slide {
    let k = pts.len();
    let prev = (i + k - 1) % k;
    let p = pts[i];
    let bisector = (edges[prev].n + edges[i].n).normalize_or_zero();
    let sin_half = edges[i].n.dot(bisector);

    let mut distance = trace;
    for (l, edge) in edges.iter().enumerate() {
        if l == i || l == prev {
            continue;
        }
        let closing = sin_half - edge.n.dot(bisector);
        if closing > EPS_REL {
            distance = distance.min((edge.n.dot(p) - edge.c) / closing);
        }
    }

    Slide {
        dir: bisector,
        distance: distance.max(0.0),
    }
}

/// Pulls back every point that landed inside the chord through its two
/// neighbours, until none does; returns the passes that changed something.
/// A point past that chord has turned its own corner inside out — the notch
/// this repairs — so it slides back along its own bisector to sit exactly on
/// the chord, the nearest position on its own line that its neighbours agree
/// with.
/// The loop settles: a pull only ever moves a point back outward, it only
/// touches the chords its two neighbours read, and the ring's own points
/// satisfy every chord (the ring is convex), so the slides descend
/// monotonically to the deepest configuration every chord agrees on.
fn repair_chords(pts: &[DVec2], slides: &mut [Slide], eps: f64) -> usize {
    let k = pts.len();
    for pass in 0..k {
        let mut pulled = false;
        for i in 0..k {
            let (prev, next) = ((i + k - 1) % k, (i + 1) % k);
            let (a, c) = (
                slides[prev].landing(pts[prev]),
                slides[next].landing(pts[next]),
            );
            let chord = c - a;
            let length = chord.length();
            if length <= 0.0 {
                continue;
            }
            // Inward normal of the chord at this winding, so a positive
            // reading is a point sunk past its own neighbours.
            let inward = DVec2::new(-chord.y, chord.x) / length;
            let sunk = inward.dot(slides[i].landing(pts[i]) - a);
            let rate = inward.dot(slides[i].dir);
            if sunk <= eps || rate <= EPS_REL {
                continue;
            }
            slides[i].distance = (slides[i].distance - sunk / rate).max(0.0);
            pulled = true;
        }
        if !pulled {
            return pass;
        }
    }
    debug_assert!(false, "chord repair ran past its {k}-pass cap");
    k
}

/// Distance from `p` to the nearest ring edge — the radius of the circle that
/// fits there. Clamps at 0: a point on the ring, or a hair outside it through
/// rounding, fits nothing.
fn fitted_size(edges: &[EdgeLine], p: DVec2) -> f64 {
    edges
        .iter()
        .map(|e| e.n.dot(p) - e.c)
        .fold(f64::INFINITY, f64::min)
        .max(0.0)
}

/// `pts` with consecutive duplicates dropped and wound counter-clockwise —
/// the winding `edge_lines`' inward normals assume.
fn prepare_ring(mut pts: Vec<DVec2>, eps: f64) -> Vec<DVec2> {
    dedup_ring(&mut pts, eps);
    if polygon_area(&pts) < 0.0 {
        pts.reverse();
    }
    pts
}

/// Drops `pts`' consecutive duplicates, wrap-around pair included.
fn dedup_ring(pts: &mut Vec<DVec2>, eps: f64) {
    pts.dedup_by(|a, b| a.distance(*b) <= eps);
    while pts.len() > 1 && pts[0].distance(pts[pts.len() - 1]) <= eps {
        pts.pop();
    }
}

/// Signed area of the closed polygon `pts` (shoelace); 0 below 3 points.
fn polygon_area(pts: &[DVec2]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        sum += a.x * b.y - b.x * a.y;
    }
    sum * 0.5
}

/// Bounding-box diagonal of `pts` — the length scale `EPS_REL` is taken
/// relative to. 0 for an empty or single-point set.
fn extent(pts: &[DVec2]) -> f64 {
    let mut min = DVec2::splat(f64::INFINITY);
    let mut max = DVec2::splat(f64::NEG_INFINITY);
    for &p in pts {
        min = min.min(p);
        max = max.max(p);
    }
    if pts.is_empty() {
        0.0
    } else {
        (max - min).length()
    }
}

fn to_arr(p: DVec2) -> [f64; 2] {
    [p.x, p.y]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A convex kite with an apex angle of `apex_deg` at the origin:
    /// `arm_len`-long edges out to the wing vertices, `base_bulge` further
    /// out to the opposite vertex on the +y axis of symmetry. Always convex
    /// for `apex_deg` in `(0, 180)` and positive lengths.
    fn kite_ring(apex_deg: f64, arm_len: f64, base_bulge: f64) -> Vec<[f64; 2]> {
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

    /// A regular `k`-gon of circumradius `radius`, centred on the origin.
    fn regular_ring(k: usize, radius: f64) -> Vec<[f64; 2]> {
        (0..k)
            .map(|i| {
                let angle = std::f64::consts::TAU * (i as f64 / k as f64);
                [radius * angle.cos(), radius * angle.sin()]
            })
            .collect()
    }

    fn square_ring(half_side: f64) -> Vec<[f64; 2]> {
        vec![
            [-half_side, -half_side],
            [half_side, -half_side],
            [half_side, half_side],
            [-half_side, half_side],
        ]
    }

    fn rectangle_ring(width: f64, height: f64) -> Vec<[f64; 2]> {
        vec![[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]]
    }

    fn pt(p: [f64; 2]) -> DVec2 {
        DVec2::new(p[0], p[1])
    }

    /// The path point nearest `p`, if any lands within `tol`.
    fn point_at(path: &TracePath, p: DVec2, tol: f64) -> Option<PathPoint> {
        path.iter().copied().find(|q| pt(q.pos).distance(p) <= tol)
    }

    /// `ring`'s edges as `(start, end, unit inward normal)`, wound
    /// counter-clockwise — the test's own geometry, so nothing here leans on
    /// the module's normals.
    fn ccw_edges(ring: &[[f64; 2]]) -> Vec<(DVec2, DVec2, DVec2)> {
        let mut pts: Vec<DVec2> = ring.iter().copied().map(pt).collect();
        let n = pts.len();
        let area: f64 = (0..n)
            .map(|i| {
                let (a, b) = (pts[i], pts[(i + 1) % n]);
                a.x * b.y - b.x * a.y
            })
            .sum();
        if area < 0.0 {
            pts.reverse();
        }
        (0..n)
            .map(|i| {
                let (a, b) = (pts[i], pts[(i + 1) % n]);
                let dir = (b - a).normalize();
                (a, b, DVec2::new(-dir.y, dir.x))
            })
            .collect()
    }

    /// How far `p` sits outside convex `ring`; 0 or less inside it. The
    /// test's own geometry, so nothing here leans on the module's normals.
    fn outside_ring(p: DVec2, ring: &[[f64; 2]]) -> f64 {
        let mut pts: Vec<DVec2> = ring.iter().copied().map(pt).collect();
        let n = pts.len();
        let area: f64 = (0..n)
            .map(|i| {
                let (a, b) = (pts[i], pts[(i + 1) % n]);
                a.x * b.y - b.x * a.y
            })
            .sum();
        if area < 0.0 {
            pts.reverse();
        }
        (0..n)
            .map(|i| {
                let (a, b) = (pts[i], pts[(i + 1) % n]);
                let dir = (b - a).normalize();
                DVec2::new(dir.y, -dir.x).dot(p - a)
            })
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// The module's sweep shapes: convex, K >= 3, spanning a triangle, a
    /// square, a long rectangle and kites from blunt to needle-sharp.
    fn sweep_rings() -> Vec<Vec<[f64; 2]>> {
        vec![
            vec![[0.0, 0.0], [6.0, 0.0], [2.0, 4.0]],
            square_ring(5.0),
            rectangle_ring(30.0, 4.0),
            kite_ring(20.0, 10.0, 2.0),
            kite_ring(120.0, 6.0, 9.0),
            kite_ring(8.0, 40.0, 1.0),
            regular_ring(6, 10.0),
            regular_ring(24, 5.0),
            // Reversed winding of the same kite: the path must not care.
            kite_ring(20.0, 10.0, 2.0).into_iter().rev().collect(),
        ]
    }

    #[test]
    fn zero_trace_leaves_the_ring_where_it_is_fitting_nothing() {
        let ring = square_ring(5.0);
        let path = trace_path(&ring, 0.0);

        assert_eq!(path.len(), 4);
        for &v in &ring {
            let point = point_at(&path, pt(v), 1e-12).expect("ring point moved");
            assert_eq!(point.fitted, 0.0, "a point on the wall fits nothing");
        }
    }

    #[test]
    fn a_square_travels_the_full_trace_along_each_bisector() {
        // 10x10 square, trace 2: the middle sits 5*sqrt(2) ~ 7.07 along every
        // corner's bisector, so each point takes the full 2 and lands at
        // (5 - 2*sin(45deg), ...) = 5 - sqrt(2) on both axes, fitting
        // 2 * sin(45deg) = sqrt(2) — its own two walls' distance there.
        let trace = 2.0;
        let path = trace_path(&square_ring(5.0), trace);
        let want_pos = 5.0 - std::f64::consts::SQRT_2;
        let want_fit = trace * (std::f64::consts::PI / 4.0).sin();

        assert_eq!(path.len(), 4);
        for point in &path {
            let [x, y] = point.pos;
            assert!(
                (x.abs() - want_pos).abs() < 1e-12 && (y.abs() - want_pos).abs() < 1e-12,
                "moved point {:?}, want +/-{want_pos} on both axes",
                point.pos
            );
            assert!(
                (point.fitted - want_fit).abs() < 1e-12,
                "fitted {}, want {want_fit}",
                point.fitted
            );
        }
    }

    #[test]
    fn a_long_rectangles_points_stop_on_the_middle() {
        // 30x4 rectangle, trace 3: each corner's bisector meets the long
        // edges' own ridge after 2*sqrt(2) ~ 2.83, short of the trace, so
        // every point stops there — at (2, 2) from its corner, fitting the
        // rectangle's half-height 2. Both ends collapse to one point each,
        // flattening the polygon onto the ridge.
        let path = trace_path(&rectangle_ring(30.0, 4.0), 3.0);

        assert_eq!(path.len(), 4);
        for point in &path {
            assert!(
                (point.fitted - 2.0).abs() < 1e-12,
                "fitted {}, want the half-height 2",
                point.fitted
            );
            assert!(
                (point.pos[1] - 2.0).abs() < 1e-12,
                "off the ridge: {point:?}"
            );
        }
        for x in [2.0, 28.0] {
            assert_eq!(
                path.iter().filter(|p| (p.pos[0] - x).abs() < 1e-12).count(),
                2,
                "both points of the {x} end land together"
            );
        }
    }

    #[test]
    fn a_regular_hexagon_stays_a_hexagon_inside_itself() {
        // Circumradius 10, trace 2: every bisector runs at the centre, well
        // short of the middle, so the moved polygon is the concentric
        // hexagon of circumradius 8, fitting 2 * sin(60deg) = sqrt(3).
        let path = trace_path(&regular_ring(6, 10.0), 2.0);
        let want_fit = 2.0 * (std::f64::consts::PI / 3.0).sin();

        assert_eq!(path.len(), 6);
        for point in &path {
            assert!(
                (pt(point.pos).length() - 8.0).abs() < 1e-12,
                "moved point {:?} off the circumradius 8",
                point.pos
            );
            assert!((point.fitted - want_fit).abs() < 1e-12, "{point:?}");
        }
    }

    #[test]
    fn a_thin_kite_squashes_onto_its_axis_in_order() {
        // 20-degree kite, trace 4 past its ~1.63 inradius: the wings and the
        // base run out of shape first and stop on the axis of symmetry, while
        // the apex spends its whole trace running up the axis it already sits
        // on. The polygon flattens to a spine, still in ring order — apex
        // end, out, base end, back.
        let trace = 4.0;
        let ring = kite_ring(20.0, 10.0, 2.0);
        let path = trace_path(&ring, trace);

        assert_eq!(path.len(), 4);
        for point in &path {
            assert!(point.pos[0].abs() < 1e-9, "off the axis: {point:?}");
            assert!(point.fitted > 0.0, "a squashed point still fits: {point:?}");
        }
        assert!(
            (path[0].fitted - trace * (10f64).to_radians().sin()).abs() < 1e-12,
            "the apex fits what a full trace up a 20-degree wedge affords"
        );
        let ys: Vec<f64> = path.iter().map(|p| p.pos[1]).collect();
        assert!(ys[0] < ys[1] && ys[1] <= ys[2], "out of order: {ys:?}");
        assert!(ys[2] >= ys[3] && ys[3] > ys[0], "out of order: {ys:?}");
        // Ring order kept: the two wings, symmetric about the axis, are the
        // pair that meet in the middle rather than crossing over each other.
        assert!((ys[1] - ys[3]).abs() < 1e-9, "the wings must meet: {ys:?}");
    }

    #[test]
    fn every_moved_point_fits_inside_the_ring_by_no_more_than_the_trace() {
        // The separation guarantee's own ground: a point's fitted size is
        // the circle that fits at it, so the ink around it (at or below that
        // size) can never leave the ring. It never exceeds the trace either,
        // since a point travels at most `trace` and never gains more distance
        // from its own walls than it travels.
        for ring in sweep_rings() {
            for &trace in &[0.0, 0.25, 1.0, 3.0, 7.5, 25.0] {
                let path = trace_path(&ring, trace);
                assert!(!path.is_empty(), "ring {ring:?} traced to nothing");
                for point in &path {
                    let p = pt(point.pos);
                    assert!(
                        outside_ring(p, &ring) <= 1e-9,
                        "moved point {point:?} left ring {ring:?}"
                    );
                    assert!(
                        point.fitted <= trace + 1e-9,
                        "fitted {} past the trace {trace}, ring {ring:?}",
                        point.fitted
                    );
                    assert!(
                        outside_ring(p, &ring) + point.fitted <= 1e-9,
                        "the fitted circle at {point:?} leaves ring {ring:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_point_or_segment_ring_is_its_own_path() {
        let point = trace_path(&[[2.0, 3.0]], 4.0);
        assert_eq!(
            point,
            vec![PathPoint {
                pos: [2.0, 3.0],
                fitted: 0.0,
            }]
        );

        let segment = trace_path(&[[0.0, 0.0], [8.0, 6.0]], 100.0);
        assert_eq!(segment.len(), 2);
        assert!(segment.iter().all(|p| p.fitted == 0.0), "no inside to fit");
        assert!((pt(segment[0].pos).distance(pt(segment[1].pos)) - 10.0).abs() < 1e-9);
    }

    /// The demo's MIXED shape: a long 10-degree kite whose base bulges by
    /// almost nothing, so its top corner is blunt and its two base edges are
    /// short — the corner a generous pen sinks past its own neighbours.
    fn mixed_ring() -> Vec<[f64; 2]> {
        kite_ring(10.0, 150.0, 2.3)
    }

    /// The demo's LOBE shape: the convex hull of a body circle and a tip well
    /// outside it.
    fn lobe_ring(body: f64, reach: f64, body_points: usize) -> Vec<[f64; 2]> {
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

    /// The demo's Fits row: MIXED, LOBE, HEXAGON, SLIVER.
    fn fits_rings() -> Vec<Vec<[f64; 2]>> {
        vec![
            mixed_ring(),
            lobe_ring(60.0, 250.0, 6),
            regular_ring(6, 80.0),
            kite_ring(8.0, 100.0, 15.0),
        ]
    }

    /// How far the point `i` of `path` sits inside the chord through its two
    /// neighbours — positive is sunk past them, the notch the repair loop
    /// exists to undo. Scaled to a length, so the tolerance is one too.
    fn sunk_past_neighbours(path: &TracePath, i: usize) -> f64 {
        let n = path.len();
        let (a, q, c) = (
            pt(path[(i + n - 1) % n].pos),
            pt(path[i].pos),
            pt(path[(i + 1) % n].pos),
        );
        let chord = c - a;
        let length = chord.length();
        if length <= 0.0 {
            return 0.0;
        }
        DVec2::new(-chord.y, chord.x).dot(q - a) / length
    }

    /// How far `q` lies to the left of the directed line `a`-`b`; negative to
    /// its right.
    fn left_of(a: DVec2, b: DVec2, q: DVec2) -> f64 {
        (b - a).perp_dot(q - a)
    }

    /// Fixed-seed pseudo-random convex rings: a scatter of points from a
    /// linear congruential generator, reduced to its convex hull (monotone
    /// chain), written out here rather than borrowed from the module.
    fn random_convex_ring(seed: u64, count: usize, span: f64) -> Vec<[f64; 2]> {
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f64 / (1u64 << 31) as f64) * span - 0.5 * span
        };
        let mut pts: Vec<DVec2> = (0..count).map(|_| DVec2::new(next(), next())).collect();
        pts.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));

        let mut hull: Vec<DVec2> = Vec::new();
        for pass in 0..2 {
            let start = hull.len();
            let ordered: Vec<DVec2> = if pass == 0 {
                pts.clone()
            } else {
                pts.iter().rev().copied().collect()
            };
            for p in ordered {
                while hull.len() >= start + 2
                    && left_of(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0
                {
                    hull.pop();
                }
                hull.push(p);
            }
            hull.pop();
        }
        hull.into_iter().map(to_arr).collect()
    }

    #[test]
    fn the_blunt_top_corner_lands_on_its_neighbours_chord() {
        // MIXED at a 13 trace: the top corner is blunt and its two base edges
        // short, so its own slide sinks it 2.12 past the line between its
        // neighbours — the on-screen notch. The repair pulls it back up its
        // bisector until it sits on that line, in one pass.
        let ring = mixed_ring();
        let (path, passes) = build_path(&ring, 13.0);
        assert_eq!(path.len(), 4);
        assert_eq!(passes, 1, "one pull settles this shape");

        let sunk = sunk_past_neighbours(&path, 2);
        assert!(
            sunk.abs() < 1e-9,
            "the top corner sits {sunk} off the chord"
        );
        let wings = (pt(path[1].pos), pt(path[3].pos));
        assert!(
            (pt(path[2].pos).y - wings.0.y).abs() < 1e-9,
            "the chord here is level, so the corner lands level with it"
        );
        assert!((wings.0.y - wings.1.y).abs() < 1e-9, "the wings stay level");
    }

    #[test]
    fn no_point_ever_sinks_past_its_neighbours() {
        // The repair's own invariant, over the demo's own shapes and a spread
        // of random convex rings: no point of a finished path sits inside the
        // chord through its two neighbours, and the loop always settles well
        // inside its pass cap.
        const SPAN: f64 = 100.0;
        let mut rings = fits_rings();
        rings.extend([1u64, 7, 42, 1234, 99999].map(|seed| random_convex_ring(seed, 24, SPAN)));

        for ring in &rings {
            for &trace in &[0.0, 0.5, 3.0, 13.0, 40.0, 200.0] {
                let (path, passes) = build_path(ring, trace);
                let cap = path.len();
                assert!(
                    passes < cap,
                    "ring {ring:?} trace {trace}: {passes} passes, cap {cap}"
                );
                let eps = 1e-9 * extent(&ring.iter().copied().map(pt).collect::<Vec<_>>());
                for i in 0..path.len() {
                    let sunk = sunk_past_neighbours(&path, i);
                    assert!(
                        sunk <= eps,
                        "ring {ring:?} trace {trace}: point {i} sits {sunk} inside its chord"
                    );
                }
            }
        }
    }

    #[test]
    fn a_repaired_point_fits_the_circle_at_where_it_actually_landed() {
        // The repair moves the point, so the circle it carries has to be
        // measured after the move: recompute the wall distance here from the
        // ring's own edges and the final position.
        let ring = mixed_ring();
        let path = trace_path(&ring, 13.0);
        let edges = ccw_edges(&ring);

        for point in &path {
            let p = pt(point.pos);
            let want = edges
                .iter()
                .map(|&(a, _, inward)| inward.dot(p - a))
                .fold(f64::INFINITY, f64::min);
            assert!(
                (point.fitted - want).abs() < 1e-9,
                "{point:?} fits {} at where it landed",
                want
            );
        }
    }

    #[test]
    fn near_degenerate_rings_return_a_finite_path() {
        let rings: Vec<Vec<[f64; 2]>> = vec![
            Vec::new(),
            // Collinear to within f64 noise: no interior at all.
            vec![[0.0, 0.0], [10.0, 1e-15], [20.0, 0.0]],
            // Duplicated points around a real triangle.
            vec![
                [0.0, 0.0],
                [0.0, 0.0],
                [6.0, 0.0],
                [6.0, 0.0],
                [3.0, 5.0],
                [0.0, 0.0],
            ],
            // A sliver still thick enough to keep an interior.
            vec![[0.0, 0.0], [10.0, 0.0], [10.0, 1e-4], [0.0, 1e-4]],
            // A spike doubling back on itself: no bisector to travel along.
            vec![[0.0, 0.0], [10.0, 0.0], [0.0, 0.0], [-10.0, 0.0]],
        ];

        for ring in &rings {
            for &trace in &[0.0, 1e-6, 0.5, 4.0] {
                for point in trace_path(ring, trace) {
                    assert!(
                        point.pos[0].is_finite()
                            && point.pos[1].is_finite()
                            && point.fitted.is_finite()
                            && point.fitted >= 0.0,
                        "ring {ring:?} trace {trace}: {point:?}"
                    );
                }
            }
        }
    }
}
