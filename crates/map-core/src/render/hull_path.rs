//! Trace-path construction: a convex ring plus a trace radius reduced to the
//! line the pen strokes — the inward offset region, plus the middle-line
//! spines that stand in for it where the shape is thinner than 2x trace.

// Pure geometry; the outline pass is what will consume it.
#![allow(dead_code)]

use glam::DVec2;

/// Relative tolerance for this module's degeneracy tests. Applied directly to
/// unit-vector quantities, scaled by the ring's bbox diagonal for lengths.
const EPS_REL: f64 = 1e-9;

/// The line a hull's pen strokes for a given trace radius.
pub(super) struct TracePath {
    /// Convex offset-region polygon; empty when the whole shape is thinner
    /// than 2x trace.
    pub region: Vec<[f64; 2]>,
    /// Collapsed middle-line pieces: straight segments (a, b).
    pub spines: Vec<([f64; 2], [f64; 2])>,
}

/// Trace path of convex `ring` (any winding, K >= 1) at radius `trace`.
/// `trace` clamps at 0; a ring with no interior to offset into (K < 3, or
/// K >= 3 with vanishing area) is its own path — region empty, spines the
/// ring's skeleton, `trace` ignored. Mirrors the engine's existing K < 3
/// rule: a point/segment has no inside to trace.
pub(super) fn trace_path(ring: &[[f64; 2]], trace: f64) -> TracePath {
    let trace = trace.max(0.0);
    let raw: Vec<DVec2> = ring.iter().map(|&[x, y]| DVec2::new(x, y)).collect();
    let eps = EPS_REL * extent(&raw);
    let pts = prepare_ring(raw, eps);

    if pts.len() < 3 || polygon_area(&pts).abs() <= eps * extent(&pts) {
        return skeleton_path(&pts);
    }

    let edges = edge_lines(&pts);
    TracePath {
        region: offset_region(&pts, &edges, trace, eps),
        spines: spines(&pts, &edges, trace, eps),
    }
}

/// One ring edge as an inward half-plane: `n . p >= c` holds inside the ring,
/// and `n . p - c` is the euclidean distance to that edge's line.
#[derive(Clone, Copy)]
struct EdgeLine {
    n: DVec2,
    c: f64,
}

/// One medial-axis edge: the stretch of edges `i` and `j`'s bisector where
/// both are the ring's nearest edge. `leaf` marks an adjacent pair, whose
/// stretch ends at their shared ring vertex — oriented so `a` is that vertex.
struct MedialEdge {
    a: DVec2,
    b: DVec2,
    clearance_a: f64,
    clearance_b: f64,
    leaf: bool,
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

/// Points at clearance >= `trace` from every edge line: the ring successively
/// clipped by each inward half-plane pushed in by `trace`. Empty once the
/// shape is thinner than 2x trace anywhere — a collapsed region degenerates
/// to a sliver or a point, and neither is returned as a polygon.
fn offset_region(pts: &[DVec2], edges: &[EdgeLine], trace: f64, eps: f64) -> Vec<[f64; 2]> {
    if trace <= 0.0 {
        return pts.iter().copied().map(to_arr).collect();
    }
    let mut poly = pts.to_vec();
    for edge in edges {
        if poly.is_empty() {
            break;
        }
        poly = clip_half_plane(&poly, edge.n, edge.c + trace);
    }
    dedup_ring(&mut poly, eps);
    if poly.len() < 3 || polygon_area(&poly).abs() <= eps * extent(&poly) {
        return Vec::new();
    }
    poly.into_iter().map(to_arr).collect()
}

/// One offset step: Sutherland-Hodgman clip of convex `poly` against the
/// half-plane `{p : n . p >= c}`. Keeps in-half vertices, inserting an
/// intersection point at each in/out crossing.
fn clip_half_plane(poly: &[DVec2], n: DVec2, c: f64) -> Vec<DVec2> {
    let len = poly.len();
    let mut out = Vec::with_capacity(len + 1);
    for i in 0..len {
        let curr = poly[i];
        let prev = poly[(i + len - 1) % len];
        let (curr_side, prev_side) = (n.dot(curr) - c, n.dot(prev) - c);
        if (prev_side >= 0.0) != (curr_side >= 0.0) {
            out.push(prev + (curr - prev) * (prev_side / (prev_side - curr_side)));
        }
        if curr_side >= 0.0 {
            out.push(curr);
        }
    }
    out
}

/// The medial edges' stretches at clearance below `trace`, with every leaf
/// branch started `trace` along itself from its ring vertex — the point a
/// `trace`-wide pen still reaches that vertex from.
/// Floor: a leaf shorter than `trace` collapses onto its junction rather than
/// past it, so the crown around the deepest interior locus always survives
/// and the spine list is never empty for K >= 3 and `trace > 0`.
fn spines(pts: &[DVec2], edges: &[EdgeLine], trace: f64, eps: f64) -> Vec<([f64; 2], [f64; 2])> {
    if trace <= 0.0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for edge in medial_edges(pts, edges, eps) {
        let (ca, cb) = (edge.clearance_a, edge.clearance_b);
        if ca >= trace && cb >= trace {
            continue;
        }
        // Clearance runs linearly along a medial edge (one ring edge stays
        // nearest all along it), so the below-trace stretch is one interval.
        let (t0, t1) = if cb >= trace {
            (0.0, (trace - ca) / (cb - ca))
        } else if ca >= trace {
            ((trace - ca) / (cb - ca), 1.0)
        } else {
            (0.0, 1.0)
        };

        let full = edge.b - edge.a;
        let len = full.length();
        let t0 = if edge.leaf && len > 0.0 {
            (trace / len).min(t1)
        } else {
            t0
        };

        let (start, end) = (edge.a + full * t0, edge.a + full * t1);
        if !edge.leaf && start.distance(end) <= eps {
            continue;
        }
        out.push((to_arr(start), to_arr(end)));
    }
    out
}

/// The convex ring's medial axis as one straight edge per pair of ring edges
/// that share a stretch of it — for a convex polygon the medial axis is the
/// angular-bisector tree, so no split events and no skeleton machinery are
/// needed. Pair `(i, j)` contributes the piece of their bisector line cut
/// down by `clearance_l >= clearance_i` for every other edge `l`, plus
/// `clearance_i >= 0`, which is what stops an adjacent pair's leaf branch at
/// their shared ring vertex. A pair sharing no stretch drops out as an empty
/// interval.
fn medial_edges(pts: &[DVec2], edges: &[EdgeLine], eps: f64) -> Vec<MedialEdge> {
    let k = edges.len();
    let centre = pts.iter().fold(DVec2::ZERO, |acc, &p| acc + p) / k as f64;
    let mut out = Vec::new();

    for i in 0..k {
        for j in (i + 1)..k {
            let (ni, ci) = (edges[i].n, edges[i].c);
            // Bisector line { m . p = ci - cj }; parallel same-facing edges
            // (collinear ring points) have no such line.
            let m = ni - edges[j].n;
            let m_len_sq = m.length_squared();
            if m_len_sq <= EPS_REL * EPS_REL {
                continue;
            }
            // Anchored at the line's point nearest the ring centre, which
            // keeps a near-parallel pair's arithmetic conditioned.
            let p0 = centre + m * ((ci - edges[j].c - m.dot(centre)) / m_len_sq);
            let dir = DVec2::new(-m.y, m.x) / m_len_sq.sqrt();

            // Each constraint as `slope * s >= rhs` along p0 + s * dir.
            let mut cons: Vec<(f64, f64)> = Vec::with_capacity(k);
            cons.push((ni.dot(dir), ci - ni.dot(p0)));
            for (l, edge) in edges.iter().enumerate() {
                if l == i || l == j {
                    continue;
                }
                let d = edge.n - ni;
                cons.push((d.dot(dir), (edge.c - ci) - d.dot(p0)));
            }

            let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
            let mut feasible = true;
            for (slope, rhs) in cons {
                if slope > EPS_REL {
                    lo = lo.max(rhs / slope);
                } else if slope < -EPS_REL {
                    hi = hi.min(rhs / slope);
                } else if rhs > eps {
                    feasible = false;
                    break;
                }
            }
            if !feasible || !lo.is_finite() || !hi.is_finite() {
                continue;
            }
            if lo > hi {
                // Within tolerance the stretch is a single point (three or
                // more edges concurrent there); beyond it there is none.
                if lo - hi > eps {
                    continue;
                }
                let mid = 0.5 * (lo + hi);
                lo = mid;
                hi = mid;
            }

            let (mut a, mut b) = (p0 + dir * lo, p0 + dir * hi);
            let (mut ca, mut cb) = (ni.dot(a) - ci, ni.dot(b) - ci);
            let leaf = j == i + 1 || (i == 0 && j == k - 1);
            if leaf && ca > cb {
                std::mem::swap(&mut a, &mut b);
                std::mem::swap(&mut ca, &mut cb);
            }
            out.push(MedialEdge {
                a,
                b,
                clearance_a: ca,
                clearance_b: cb,
                leaf,
            });
        }
    }
    out
}

/// The path for a ring with no interior to offset into: its own skeleton —
/// a zero-length segment at a single point, else the segment between its two
/// furthest-apart points.
fn skeleton_path(pts: &[DVec2]) -> TracePath {
    let spines = match pts.len() {
        0 => Vec::new(),
        1 => vec![(to_arr(pts[0]), to_arr(pts[0]))],
        _ => {
            let (a, b) = furthest_pair(pts);
            vec![(to_arr(a), to_arr(b))]
        }
    };
    TracePath {
        region: Vec::new(),
        spines,
    }
}

/// The two points of `pts` furthest apart. `pts` must be non-empty.
fn furthest_pair(pts: &[DVec2]) -> (DVec2, DVec2) {
    let mut best = (pts[0], pts[0]);
    let mut best_dist = 0.0;
    for (i, &p) in pts.iter().enumerate() {
        for &q in &pts[i + 1..] {
            let dist = p.distance(q);
            if dist > best_dist {
                best_dist = dist;
                best = (p, q);
            }
        }
    }
    best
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
    /// for `apex_deg` in `(0, 180)` and positive lengths; the sharp end is
    /// where a leaf branch runs longest relative to the shape.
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

    fn square_ring(half_side: f64) -> Vec<[f64; 2]> {
        vec![
            [-half_side, -half_side],
            [half_side, -half_side],
            [half_side, half_side],
            [-half_side, half_side],
        ]
    }

    fn pt(p: [f64; 2]) -> DVec2 {
        DVec2::new(p[0], p[1])
    }

    /// Distance from `p` to segment `a`-`b`, written out here rather than
    /// borrowed from the module under test.
    fn point_segment_distance(p: DVec2, a: DVec2, b: DVec2) -> f64 {
        let ab = b - a;
        let len_sq = ab.dot(ab);
        if len_sq <= 0.0 {
            return p.distance(a);
        }
        let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
        p.distance(a + ab * t)
    }

    /// Distance from `p` to the nearest path element: any spine segment or
    /// any region-polygon edge.
    fn distance_to_path(p: DVec2, path: &TracePath) -> f64 {
        let mut best = f64::INFINITY;
        for &(a, b) in &path.spines {
            best = best.min(point_segment_distance(p, pt(a), pt(b)));
        }
        let n = path.region.len();
        for i in 0..n {
            let a = pt(path.region[i]);
            let b = pt(path.region[(i + 1) % n]);
            best = best.min(point_segment_distance(p, a, b));
        }
        best
    }

    /// `ring`'s edges as `(start, end, unit inward normal)`, wound
    /// counter-clockwise — the test's own geometry, so the round-trip
    /// properties never lean on the module's normals.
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

    /// Local half-thickness of the ring on edge `i` at `p`: how far the
    /// inward normal ray from `p` keeps edge `i` as its nearest before
    /// another edge undercuts it — the radius of the inscribed circle
    /// touching edge `i` there. Affine in `p` per rival edge, so it is
    /// concave along the edge.
    fn half_thickness(edges: &[(DVec2, DVec2, DVec2)], i: usize, p: DVec2) -> f64 {
        let n = edges[i].2;
        edges
            .iter()
            .enumerate()
            .filter(|&(l, _)| l != i)
            .filter_map(|(_, &(a, _, rival))| {
                let closing = 1.0 - rival.dot(n);
                (closing > 1e-12).then(|| rival.dot(p - a) / closing)
            })
            .fold(f64::INFINITY, f64::min)
    }

    /// Whether `poly` contains a vertex within `tol` of `p`.
    fn has_vertex(poly: &[[f64; 2]], p: DVec2, tol: f64) -> bool {
        poly.iter().any(|&q| pt(q).distance(p) <= tol)
    }

    /// The spine whose start or end lands within `tol` of `p`, if any.
    fn spine_touching(path: &TracePath, p: DVec2, tol: f64) -> Option<(DVec2, DVec2)> {
        path.spines.iter().find_map(|&(a, b)| {
            if pt(a).distance(p) <= tol {
                Some((pt(a), pt(b)))
            } else if pt(b).distance(p) <= tol {
                Some((pt(b), pt(a)))
            } else {
                None
            }
        })
    }

    #[test]
    fn zero_trace_keeps_the_ring_as_the_region_with_no_spines() {
        let ring = square_ring(5.0);
        let path = trace_path(&ring, 0.0);

        assert!(path.spines.is_empty(), "trace 0 collapses nothing");
        assert_eq!(path.region.len(), 4);
        for &v in &ring {
            assert!(has_vertex(&path.region, pt(v), 1e-12), "missing {v:?}");
        }
    }

    #[test]
    fn square_inside_the_pen_insets_the_region_and_spurs_each_corner() {
        // 10x10 square, inradius 5, pen 2: the region is the 6x6 inset
        // square and each corner keeps one diagonal spine.
        let ring = square_ring(5.0);
        let trace = 2.0;
        let path = trace_path(&ring, trace);

        assert_eq!(path.region.len(), 4);
        for &[sx, sy] in &[[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]] {
            assert!(
                has_vertex(&path.region, DVec2::new(3.0 * sx, 3.0 * sy), 1e-9),
                "inset corner {sx},{sy} missing"
            );
        }

        assert_eq!(path.spines.len(), 4, "one spine per corner");
        for &v in &ring {
            // Independent geometry: the corner's inward diagonal points at
            // the centre (the origin), the region corner sits at 3/5 of the
            // way out, and the pen reaches exactly `trace` along it.
            let corner = pt(v);
            let inward = (-corner).normalize();
            let outer = corner + inward * trace;
            let (start, end) = spine_touching(&path, outer, 1e-9)
                .unwrap_or_else(|| panic!("no spine starting {trace} from {v:?}"));
            assert!((start.distance(corner) - trace).abs() < 1e-9);
            assert!(
                end.distance(corner * 0.6) < 1e-9,
                "inner end must be the region corner, got {end:?}"
            );
        }
    }

    #[test]
    fn square_thinner_than_the_pen_drops_the_region_and_keeps_the_crown() {
        // Pen 6 past the inradius 5 but inside the 5*sqrt(2) half-diagonal:
        // no region survives, every leaf still starts `trace` from its
        // corner and runs to the centre.
        let ring = square_ring(5.0);
        let trace = 6.0;
        let path = trace_path(&ring, trace);

        assert!(
            path.region.is_empty(),
            "trace past the inradius has no region"
        );
        assert_eq!(path.spines.len(), 4);
        for &v in &ring {
            let corner = pt(v);
            let outer = corner + (-corner).normalize() * trace;
            let (start, end) = spine_touching(&path, outer, 1e-9)
                .unwrap_or_else(|| panic!("no spine starting {trace} from {v:?}"));
            assert!((start.distance(corner) - trace).abs() < 1e-9);
            assert!(end.length() < 1e-9, "inner end must be the centre: {end:?}");
        }
    }

    #[test]
    fn square_pen_past_the_half_diagonal_floors_the_spines_at_the_junction() {
        // Pen 20 exceeds the 5*sqrt(2) corner-to-centre branch length: every
        // leaf floors on the junction instead of clipping past it, so the
        // path degrades to a blob at the centre rather than to nothing.
        let path = trace_path(&square_ring(5.0), 20.0);

        assert!(path.region.is_empty());
        assert!(!path.spines.is_empty(), "the medial core must survive");
        for &(a, b) in &path.spines {
            assert!(
                pt(a).length() < 1e-9 && pt(b).length() < 1e-9,
                "{a:?} {b:?}"
            );
        }
    }

    #[test]
    fn sharp_kite_apex_spine_starts_exactly_trace_along_the_axis() {
        const APEX_DEG: f64 = 20.0;
        const ARM: f64 = 10.0;
        const BULGE: f64 = 2.0;
        let ring = kite_ring(APEX_DEG, ARM, BULGE);
        let trace = 1.0;

        // Independent geometry on the axis of symmetry (x = 0): the arm
        // edges lie at `half` to it, so clearance there grows at sin(half);
        // the base edges' clearance falls off from the base vertex at
        // wing_x / base-edge length. The apex branch runs until they meet.
        let half = (APEX_DEG / 2.0).to_radians();
        let wing = DVec2::new(ARM * half.sin(), ARM * half.cos());
        let base_y = wing.y + BULGE;
        let base_rate = wing.x / DVec2::new(-wing.x, BULGE).length();
        let junction_y = base_rate * base_y / (half.sin() + base_rate);
        let inradius = junction_y * half.sin();
        assert!(trace < inradius, "the pen must fit: inradius {inradius}");

        let path = trace_path(&ring, trace);
        assert!(
            !path.region.is_empty(),
            "the pen fits, so a region survives"
        );

        let apex = DVec2::ZERO;
        let pull_point = apex + DVec2::Y * trace;
        let (start, end) = spine_touching(&path, pull_point, 1e-9)
            .expect("the apex must keep a spine clipped `trace` along the axis");
        assert!((start.distance(apex) - trace).abs() < 1e-9);
        assert!(
            start.x.abs() < 1e-9 && end.x.abs() < 1e-9,
            "spine off the axis"
        );
        // Its far end is where clearance first reaches `trace`.
        assert!((end.y - trace / half.sin()).abs() < 1e-9, "far end {end:?}");
    }

    #[test]
    fn thin_kite_wider_than_the_pen_keeps_the_axis_spine_clipped_at_both_ends() {
        const APEX_DEG: f64 = 20.0;
        const ARM: f64 = 10.0;
        const BULGE: f64 = 2.0;
        let ring = kite_ring(APEX_DEG, ARM, BULGE);
        let trace = 2.0;

        let half = (APEX_DEG / 2.0).to_radians();
        let wing = DVec2::new(ARM * half.sin(), ARM * half.cos());
        let base_y = wing.y + BULGE;
        let base_rate = wing.x / DVec2::new(-wing.x, BULGE).length();
        let junction_y = base_rate * base_y / (half.sin() + base_rate);
        let inradius = junction_y * half.sin();
        assert!(
            trace > inradius,
            "the pen must not fit: inradius {inradius}"
        );

        let path = trace_path(&ring, trace);
        assert!(path.region.is_empty());
        assert!(!path.spines.is_empty());

        // Both axis leaves survive, each starting `trace` from its own
        // vertex and running to the shared junction.
        let junction = DVec2::new(0.0, junction_y);
        for vertex in [DVec2::ZERO, DVec2::new(0.0, base_y)] {
            let toward = (junction - vertex).normalize();
            let (start, end) = spine_touching(&path, vertex + toward * trace, 1e-9)
                .unwrap_or_else(|| panic!("no axis spine off {vertex:?}"));
            assert!((start.distance(vertex) - trace).abs() < 1e-9);
            assert!(start.x.abs() < 1e-9 && end.x.abs() < 1e-9);
            assert!(end.distance(junction) < 1e-9, "far end {end:?}");
        }
    }

    #[test]
    fn every_ring_vertex_lands_within_the_pen_of_the_path() {
        let rings: Vec<Vec<[f64; 2]>> = vec![
            vec![[3.0, -1.0]],
            vec![[0.0, 0.0], [7.0, 2.0]],
            vec![[0.0, 0.0], [6.0, 0.0], [2.0, 4.0]],
            square_ring(5.0),
            vec![[0.0, 0.0], [30.0, 0.0], [30.0, 4.0], [0.0, 4.0]],
            kite_ring(20.0, 10.0, 2.0),
            kite_ring(120.0, 6.0, 9.0),
            kite_ring(8.0, 40.0, 1.0),
            // Reversed winding of the same kite: the path must not care.
            kite_ring(20.0, 10.0, 2.0).into_iter().rev().collect(),
        ];

        for ring in &rings {
            for &trace in &[0.0, 0.25, 1.0, 3.0, 7.5, 25.0] {
                let path = trace_path(ring, trace);
                for &v in ring {
                    let dist = distance_to_path(pt(v), &path);
                    assert!(
                        dist <= trace + 1e-9,
                        "vertex {v:?} at {dist} from the path, pen {trace}, ring {ring:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn point_and_segment_rings_are_their_own_path_whatever_the_pen() {
        let point = trace_path(&[[2.0, 3.0]], 4.0);
        assert!(point.region.is_empty());
        assert_eq!(point.spines, vec![([2.0, 3.0], [2.0, 3.0])]);

        let segment = trace_path(&[[0.0, 0.0], [8.0, 6.0]], 100.0);
        assert!(segment.region.is_empty());
        assert_eq!(segment.spines.len(), 1);
        let (a, b) = segment.spines[0];
        assert!((pt(a).distance(pt(b)) - 10.0).abs() < 1e-9);
    }

    #[test]
    fn tracing_the_path_back_outward_recreates_the_wall_where_the_shape_affords_it() {
        // An edge sample sits exactly `trace` from the path once the shape
        // affords the full depth all along the stretch that could reach it:
        // any path point nearer than `trace` has its foot on this edge's
        // line within `trace` of the sample, at a half-thickness below
        // `trace`. Half-thickness is concave along an edge, so testing the
        // stretch's two ends and the sample bounds the whole of it.
        const TOL: f64 = 1e-9;
        const FRACTIONS: [f64; 3] = [0.25, 0.5, 0.75];
        let rings: Vec<Vec<[f64; 2]>> = vec![
            vec![[0.0, 0.0], [6.0, 0.0], [2.0, 4.0]],
            square_ring(5.0),
            vec![[0.0, 0.0], [30.0, 0.0], [30.0, 4.0], [0.0, 4.0]],
            kite_ring(20.0, 10.0, 2.0),
            kite_ring(120.0, 6.0, 9.0),
        ];

        let mut checked = 0usize;
        for ring in &rings {
            let edges = ccw_edges(ring);
            for &trace in &[0.5, 1.5, 3.0] {
                let path = trace_path(ring, trace);
                for (i, &(a, b, _)) in edges.iter().enumerate() {
                    let along = (b - a).normalize();
                    for &f in &FRACTIONS {
                        let p = a + (b - a) * f;
                        let affords = [-trace, 0.0, trace]
                            .iter()
                            .all(|&s| half_thickness(&edges, i, p + along * s) >= trace - TOL);
                        if !affords {
                            continue;
                        }
                        let dist = distance_to_path(p, &path);
                        assert!(
                            (dist - trace).abs() <= TOL,
                            "edge {i} at {f} of ring {ring:?}, pen {trace}: {dist} from the path"
                        );
                        checked += 1;
                    }
                }
            }
        }
        // 61 of the sweep's 171 samples afford the full depth; the rest sit
        // in a collapsed or corner-clipped stretch.
        assert!(checked >= 40, "only {checked} afforded samples reached");
    }

    #[test]
    fn collapsed_stretches_land_inside_the_wall_at_the_local_half_thickness() {
        const TOL: f64 = 1e-9;
        const FRACTIONS: [f64; 3] = [0.25, 0.5, 0.75];

        // 30x4 rectangle under pens past its half-height: no region survives,
        // so a long-edge sample's nearest path element is the middle-line
        // ridge, exactly its own half-height away — inside the wall, not on
        // it. The short edges are left out: their samples sit inside the
        // corners' clipped leaves, which is the other test's exclusion.
        let rect = vec![[0.0, 0.0], [30.0, 0.0], [30.0, 4.0], [0.0, 4.0]];
        let long_edges = [
            (DVec2::new(0.0, 0.0), DVec2::new(30.0, 0.0)),
            (DVec2::new(30.0, 4.0), DVec2::new(0.0, 4.0)),
        ];
        for &trace in &[3.0, 5.0] {
            let path = trace_path(&rect, trace);
            assert!(
                path.region.is_empty(),
                "pen {trace} is past the half-height"
            );
            for &(a, b) in &long_edges {
                for &f in &FRACTIONS {
                    let p = a + (b - a) * f;
                    let dist = distance_to_path(p, &path);
                    assert!(
                        (dist - 2.0).abs() <= TOL,
                        "long edge at {f}, pen {trace}: {dist} from the path"
                    );
                    assert!(dist < trace - TOL, "the return trip must fall short");
                }
            }
        }

        // Thin kite under a pen past its ~1.63 inradius: every edge sample
        // lands short of the pen too, so the stroked outline sits inside the
        // data ring's wall all the way round.
        let kite = kite_ring(20.0, 10.0, 2.0);
        let trace = 2.0;
        let path = trace_path(&kite, trace);
        assert!(path.region.is_empty());
        for &(a, b, _) in &ccw_edges(&kite) {
            for &f in &FRACTIONS {
                let p = a + (b - a) * f;
                let dist = distance_to_path(p, &path);
                assert!(
                    dist < trace - TOL,
                    "kite sample {p:?} at {dist}, pen {trace}"
                );
            }
        }
    }

    #[test]
    fn near_degenerate_rings_return_a_finite_path() {
        let rings: Vec<Vec<[f64; 2]>> = vec![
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
        ];

        for ring in &rings {
            for &trace in &[0.0, 1e-6, 0.5, 4.0] {
                let path = trace_path(ring, trace);
                for &[x, y] in &path.region {
                    assert!(x.is_finite() && y.is_finite(), "region {ring:?}");
                }
                for &(a, b) in &path.spines {
                    assert!(
                        a.iter().chain(b.iter()).all(|v| v.is_finite()),
                        "spine {ring:?}"
                    );
                }
                for &v in ring {
                    assert!(distance_to_path(pt(v), &path) <= trace + 1e-6, "{ring:?}");
                }
            }
        }
    }
}
