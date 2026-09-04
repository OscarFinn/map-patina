//! Natural-outline construction: the moved polygon stroked by the brush —
//! the ink as convex pieces, and the ordered loop that bounds them.

use std::f64::consts::{PI, TAU};

use glam::DVec2;

use super::shape_path::TracePath;
use super::shapes::{HullAlign, ShapeGeometry};

/// Relative tolerance for this module's degeneracy tests. Scaled by the
/// path's bbox diagonal plus the brush radius, so a path with no extent of
/// its own still carries a length scale.
const EPS_REL: f64 = 1e-9;

/// Radians a measured corner turn may sweep before it reads as a wrong-way
/// wrap rather than a genuine join. A genuine join at an uneven-brush corner
/// can run well past a half turn, but a join this close to a full circle is
/// a tiny wrong-way turn wrapped round, so it is straightened instead.
pub(super) const CORNER_WRAP_LIMIT: f64 = 330.0 * PI / 180.0;

/// How the brush sizes itself along the path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HullFit {
    /// One radius everywhere: the brush's own.
    Consistent,
    /// The brush shrinks to what fits at each point, never past its own size.
    Adjusting,
}

/// The brush a path strokes with, world units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Brush {
    /// The brush's own radius; what the adjusting fit shrinks to what fits.
    half: f64,
    /// The spread dial's excess over the brush, riding flat on top of the fit.
    margin: f64,
    /// An outside alignment's dilation, added after both.
    outward: f64,
}

impl Brush {
    /// A brush of radius `half` run at spread multiplier `spread`, its ink
    /// pushed `outward` out from the ring. All three clamp at 0; `spread`
    /// under 1 gives a negative margin, which eats into the fitted circle.
    pub(super) fn new(half: f64, spread: f64, outward: f64) -> Brush {
        let half = half.max(0.0);
        Brush {
            half,
            margin: (spread.max(0.0) - 1.0) * half,
            outward: outward.max(0.0),
        }
    }

    /// The radius the brush strokes at a point that fits `fitted`, the fit
    /// having already decided whether the brush may shrink there.
    fn radius(&self, fitted: f64, shrinks: bool) -> f64 {
        let own = if shrinks {
            self.half.min(fitted)
        } else {
            self.half
        };
        (own + self.margin).max(0.0) + self.outward
    }
}

/// The trace offset a shape's path is built at and the brush that strokes it,
/// read off its own dials: `brush` is the brush's own radius, `spread` its
/// multiplier, `align` where the line runs. `Inside` offsets the trace by
/// the brush and dilates nothing; `Centre` moves no point and dilates
/// nothing; `Outside` moves no point and turns the brush into outward
/// dilation instead.
pub(super) fn trace_and_brush(geometry: &ShapeGeometry) -> (f64, Brush) {
    let half = geometry.brush.max(0.0);
    match geometry.align {
        HullAlign::Inside => (half, Brush::new(half, geometry.spread, 0.0)),
        HullAlign::Centre => (0.0, Brush::new(half, geometry.spread, 0.0)),
        HullAlign::Outside => (0.0, Brush::new(half, geometry.spread, half)),
    }
}

/// One stretch of a shape's outline, oriented counter-clockwise around it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum OutlineElement {
    /// Straight stretch, a -> b.
    Seg { a: [f64; 2], b: [f64; 2] },
    /// Circular stretch: centre, radius, start/end angles (radians),
    /// counter-clockwise sweep in world coords.
    Arc {
        centre: [f64; 2],
        radius: f64,
        start: f64,
        end: f64,
    },
}

/// A shape's natural outline: elements in order, each starting where the
/// previous ended, the last closing back onto the first.
pub(super) struct OutlineLoop {
    pub elements: Vec<OutlineElement>,
}

/// One convex piece of a shape's ink: the moved polygon's interior, its points
/// carrying the radius the brush strokes each at, or one stroked edge as an
/// uneven capsule (`a == b` is a disc).
pub(super) enum Piece {
    Poly {
        pts: Vec<DVec2>,
        radii: Vec<f64>,
    },
    Seg {
        a: DVec2,
        b: DVec2,
        ra: f64,
        rb: f64,
    },
}

/// `path` stroked by `brush` under `fit` as convex pieces — the ink itself,
/// handed over whole for the GPU fill to flatten.
pub(super) fn stroke_pieces(path: &TracePath, brush: Brush, fit: HullFit) -> Vec<Piece> {
    Stroke::build(path, brush, fit).cores()
}

/// The boundary of `path` stroked by `brush` under `fit`: one closed loop,
/// oriented counter-clockwise. Same fit resolution as `stroke_pieces`, so the
/// loop always bounds the pieces it was built beside.
pub(super) fn outline(path: &TracePath, brush: Brush, fit: HullFit) -> OutlineLoop {
    OutlineLoop {
        elements: Stroke::build(path, brush, fit).outline(),
    }
}

/// The moved polygon with the brush resolved onto it: one radius per point.
/// Both the piece set and the outline walk read this, so the two can never
/// disagree about the fit.
struct Stroke {
    pts: Vec<DVec2>,
    radii: Vec<f64>,
    /// Edges to walk, each running `pts[i]` -> `pts[i + 1]`. A two-point path
    /// runs its one edge both ways; anything longer has one edge per point.
    edges: usize,
    eps: f64,
}

impl Stroke {
    /// `path` with `brush` resolved onto it. The adjusting fit shrinks the
    /// brush to what fits at each point; a path with nothing fitted anywhere
    /// (no trace, or a ring with no inside) strokes whole under either fit.
    fn build(path: &TracePath, brush: Brush, fit: HullFit) -> Stroke {
        let deepest_fit = path.iter().map(|p| p.fitted).fold(0.0, f64::max);
        let shrinks = matches!(fit, HullFit::Adjusting) && deepest_fit > 0.0;

        let pts: Vec<DVec2> = path.iter().map(|p| to_vec(p.pos)).collect();
        let radii: Vec<f64> = path
            .iter()
            .map(|p| brush.radius(p.fitted, shrinks))
            .collect();
        let edges = match pts.len() {
            0 | 1 => 0,
            2 => 2,
            n => n,
        };

        Stroke {
            eps: EPS_REL * (extent(&pts) + brush.half + brush.outward),
            pts,
            radii,
            edges,
        }
    }

    /// The ink: the moved polygon's interior, plus one uneven capsule per
    /// stroked edge. An edge stroked at nothing either end draws no ink, and
    /// a flattened polygon has no interior to fill.
    fn cores(&self) -> Vec<Piece> {
        let n = self.pts.len();
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            // A lone point has no edge to stroke: its own disc is the ink.
            return self.disc(0);
        }
        let mut out = Vec::with_capacity(n + 1);
        if n >= 3 && signed_area(&self.pts).abs() > self.eps * extent(&self.pts) {
            out.push(Piece::Poly {
                pts: self.pts.clone(),
                radii: self.radii.clone(),
            });
        }
        // The two-point path's edge is one piece of ink, however many ways
        // the walk runs it.
        let edges = if n == 2 { 1 } else { self.edges };
        for i in 0..edges {
            let j = (i + 1) % n;
            if self.radii[i].max(self.radii[j]) <= 0.0 {
                continue;
            }
            out.push(Piece::Seg {
                a: self.pts[i],
                b: self.pts[j],
                ra: self.radii[i],
                rb: self.radii[j],
            });
        }
        out
    }

    /// Point `i`'s own disc as the whole ink; empty where the brush has no
    /// width there.
    fn disc(&self, i: usize) -> Vec<Piece> {
        if self.radii[i] <= 0.0 {
            return Vec::new();
        }
        vec![Piece::Seg {
            a: self.pts[i],
            b: self.pts[i],
            ra: self.radii[i],
            rb: self.radii[i],
        }]
    }

    /// The ink's boundary: each stroked edge's outer tangent line, joined at
    /// the shared vertex by an arc of that vertex's own radius. Exact for the
    /// convex and squashed-flat polygons the moved points make. Where two
    /// spans share no disc, a straight connector crosses the gap instead.
    fn outline(&self) -> Vec<OutlineElement> {
        if self.pts.is_empty() {
            return Vec::new();
        }
        let spans = self.tangent_spans();
        if spans.is_empty() {
            return self.circle(widest(&self.radii));
        }

        let mut out = Vec::with_capacity(2 * spans.len());
        for (k, span) in spans.iter().enumerate() {
            let next = &spans[(k + 1) % spans.len()];
            out.push(OutlineElement::Seg {
                a: to_arr(span.start),
                b: to_arr(span.end),
            });
            let shared = span.hub.distance(next.head) <= self.eps
                && (span.hub_r - next.head_r).abs() <= self.eps;
            let sweep = (angle(next.n) - angle(span.n)).rem_euclid(TAU);
            let wrong_way = sweep > CORNER_WRAP_LIMIT;
            if shared && !wrong_way && sweep * span.hub_r > self.eps {
                let start = angle(span.n).rem_euclid(TAU);
                out.push(OutlineElement::Arc {
                    centre: to_arr(span.hub),
                    radius: span.hub_r,
                    start,
                    end: start + sweep,
                });
            } else if span.end.distance(next.start) > self.eps {
                out.push(OutlineElement::Seg {
                    a: to_arr(span.end),
                    b: to_arr(next.start),
                });
            }
        }
        out
    }

    /// The stroked edges' own tangent lines, in edge order. An edge with no
    /// tangent line of its own — no length, or one end disc holding the
    /// other whole — contributes none.
    fn tangent_spans(&self) -> Vec<TangentSpan> {
        let n = self.pts.len();
        (0..self.edges)
            .filter_map(|i| {
                let j = (i + 1) % n;
                let (a, b) = (self.pts[i], self.pts[j]);
                let (ra, rb) = (self.radii[i], self.radii[j]);
                let n = outer_tangent(a, b, ra, rb, self.eps)?;
                Some(TangentSpan {
                    head: a,
                    hub: b,
                    head_r: ra,
                    hub_r: rb,
                    start: a + n * ra,
                    end: b + n * rb,
                    n,
                })
            })
            .collect()
    }

    /// Point `i`'s own disc as a whole loop.
    fn circle(&self, i: usize) -> Vec<OutlineElement> {
        if self.radii[i] <= self.eps {
            return Vec::new();
        }
        vec![OutlineElement::Arc {
            centre: to_arr(self.pts[i]),
            radius: self.radii[i],
            start: 0.0,
            end: TAU,
        }]
    }
}

/// One stroked edge's outer tangent line: where it runs, and the discs it
/// runs between, which the walk joins to its neighbours' at.
struct TangentSpan {
    head: DVec2,
    hub: DVec2,
    head_r: f64,
    hub_r: f64,
    start: DVec2,
    end: DVec2,
    /// Unit contact normal, on the polygon's outward (right) side.
    n: DVec2,
}

/// Outward contact normal of the tangent line on the right of `a`-`b`,
/// touching both end discs of the uneven capsule with radii `ra`/`rb`. It
/// leans towards the narrower end rather than running square to the segment.
/// `None` if the wider disc holds the narrower whole and no tangent exists.
fn outer_tangent(a: DVec2, b: DVec2, ra: f64, rb: f64, eps: f64) -> Option<DVec2> {
    let d = b - a;
    let len = d.length();
    let drop = ra - rb;
    if len <= eps || len <= drop.abs() {
        return None;
    }
    let along = d / len;
    let right = DVec2::new(along.y, -along.x);
    let lean = drop / len;
    Some(along * lean + right * (1.0 - lean * lean).sqrt())
}

/// The index of `radii`'s largest entry; 0 for an empty list.
fn widest(radii: &[f64]) -> usize {
    (0..radii.len())
        .max_by(|&a, &b| radii[a].total_cmp(&radii[b]))
        .unwrap_or(0)
}

fn angle(v: DVec2) -> f64 {
    v.y.atan2(v.x)
}

/// Signed area of the closed polygon `pts` (shoelace); 0 below 3 points.
fn signed_area(pts: &[DVec2]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    (0..n)
        .map(|i| {
            let (a, b) = (pts[i], pts[(i + 1) % n]);
            a.x * b.y - b.x * a.y
        })
        .sum::<f64>()
        * 0.5
}

/// Bounding-box diagonal of `pts`. 0 for an empty set.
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

fn to_vec(p: [f64; 2]) -> DVec2 {
    DVec2::new(p[0], p[1])
}

fn to_arr(p: DVec2) -> [f64; 2] {
    [p.x, p.y]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::shape_path::trace_path;

    const TOL: f64 = 1e-7;

    /// A convex kite with an apex angle of `apex_deg` at the origin:
    /// `arm_len`-long edges out to the wing vertices, `base_bulge` further
    /// out to the opposite vertex on the +y axis of symmetry.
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
                let angle = TAU * (i as f64 / k as f64);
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

    fn pt(p: [f64; 2]) -> DVec2 {
        DVec2::new(p[0], p[1])
    }

    /// The element's own start and end points, written out here from its
    /// published fields rather than borrowed from the module under test.
    fn ends(e: &OutlineElement) -> (DVec2, DVec2) {
        match *e {
            OutlineElement::Seg { a, b } => (pt(a), pt(b)),
            OutlineElement::Arc {
                centre,
                radius,
                start,
                end,
            } => {
                let on = |a: f64| pt(centre) + DVec2::new(a.cos(), a.sin()) * radius;
                (on(start), on(end))
            }
        }
    }

    fn tangents(e: &OutlineElement) -> (DVec2, DVec2) {
        match *e {
            OutlineElement::Seg { a, b } => {
                let dir = (pt(b) - pt(a)).normalize();
                (dir, dir)
            }
            OutlineElement::Arc { start, end, .. } => {
                let tangent = |a: f64| DVec2::new(-a.sin(), a.cos());
                (tangent(start), tangent(end))
            }
        }
    }

    /// The loop as a dense polyline, arcs sampled every degree.
    fn polyline(outline: &OutlineLoop) -> Vec<DVec2> {
        let mut pts = Vec::new();
        for e in &outline.elements {
            match *e {
                OutlineElement::Seg { a, .. } => pts.push(pt(a)),
                OutlineElement::Arc {
                    centre,
                    radius,
                    start,
                    end,
                } => {
                    let steps = (((end - start) / 1f64.to_radians()).ceil() as usize).max(1);
                    for k in 0..steps {
                        let a = start + (end - start) * (k as f64 / steps as f64);
                        pts.push(pt(centre) + DVec2::new(a.cos(), a.sin()) * radius);
                    }
                }
            }
        }
        pts
    }

    /// Even-odd crossing count of a ray from `p` against the loop's dense
    /// polyline.
    fn inside_loop(p: DVec2, outline: &OutlineLoop) -> bool {
        let pts = polyline(outline);
        let n = pts.len();
        if n < 3 {
            return false;
        }
        let mut inside = false;
        for i in 0..n {
            let (a, b) = (pts[i], pts[(i + 1) % n]);
            if (a.y > p.y) != (b.y > p.y) {
                let x = a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x);
                if x > p.x {
                    inside = !inside;
                }
            }
        }
        inside
    }

    /// How far `p` sits outside convex `ring`; 0 or less inside it.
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

    /// Every structural property a finished loop must hold: elements meet
    /// end-to-start, the last closes onto the first, and arcs sweep forward.
    /// A corner arc — any arc except a lone point's own full-circle loop —
    /// never sweeps past `CORNER_WRAP_LIMIT`.
    fn assert_valid_loop(outline: &OutlineLoop, what: &str) {
        let n = outline.elements.len();
        assert!(n > 0, "{what}: empty loop");
        let lone_circle = n == 1
            && matches!(outline.elements[0],
                OutlineElement::Arc { start, end, .. } if end - start >= TAU - TOL);
        for i in 0..n {
            let e = &outline.elements[i];
            if let OutlineElement::Arc { start, end, .. } = *e {
                assert!(end > start, "{what}: element {i} sweeps {}", end - start);
                let cap = if lone_circle {
                    TAU + TOL
                } else {
                    CORNER_WRAP_LIMIT
                };
                assert!(
                    end - start <= cap,
                    "{what}: element {i} over-sweeps at {}",
                    end - start
                );
            }
            let gap = ends(e).1.distance(ends(&outline.elements[(i + 1) % n]).0);
            assert!(gap <= TOL, "{what}: element {i} leaves a {gap} gap");
        }
    }

    /// The loop's junctions never kink outward: a stroked polygon's boundary
    /// turns smoothly from a tangent line onto the disc it touches.
    fn assert_smooth_loop(outline: &OutlineLoop, what: &str) {
        let n = outline.elements.len();
        for i in 0..n {
            let (out_dir, in_dir) = (
                tangents(&outline.elements[i]).1,
                tangents(&outline.elements[(i + 1) % n]).0,
            );
            let turn = out_dir.perp_dot(in_dir).atan2(out_dir.dot(in_dir));
            assert!(turn <= TOL, "{what}: element {i} kinks outward by {turn}");
        }
    }

    /// Every shape the loop sweeps run over.
    fn shapes() -> Vec<Vec<[f64; 2]>> {
        vec![
            vec![[3.0, -1.0]],
            vec![[0.0, 0.0], [7.0, 2.0]],
            vec![[0.0, 0.0], [6.0, 0.0], [2.0, 4.0]],
            square_ring(5.0),
            vec![[0.0, 0.0], [30.0, 0.0], [30.0, 4.0], [0.0, 4.0]],
            kite_ring(20.0, 10.0, 2.0),
            kite_ring(120.0, 6.0, 9.0),
            kite_ring(8.0, 40.0, 1.0),
            regular_ring(6, 5.0),
            regular_ring(24, 5.0),
            // Reversed winding of the same kite: the outline must not care.
            kite_ring(20.0, 10.0, 2.0).into_iter().rev().collect(),
        ]
    }

    #[test]
    fn a_shapes_own_dials_resolve_to_its_trace_and_brush() {
        // Inside alignment offsets the line by the brush and leaves it its
        // own radius; centre and outside move no point; outside turns the
        // brush into dilation instead. The spread dial only ever shows up as
        // the margin. A negative brush clamps away.
        let ring = square_ring(5.0);
        let shape = |align, brush: f64, spread: f64| ShapeGeometry {
            ring: ring.clone(),
            brush,
            align,
            fit: HullFit::Adjusting,
            spread,
        };

        let (trace, brush) = trace_and_brush(&shape(HullAlign::Inside, 3.0, 1.0));
        assert_eq!((trace, brush), (3.0, Brush::new(3.0, 1.0, 0.0)));

        let (trace, brush) = trace_and_brush(&shape(HullAlign::Centre, 3.0, 1.0));
        assert_eq!((trace, brush), (0.0, Brush::new(3.0, 1.0, 0.0)));

        let (trace, brush) = trace_and_brush(&shape(HullAlign::Outside, 3.0, 1.0));
        assert_eq!(trace, 0.0, "an outside alignment moves no point");
        assert_eq!(
            brush,
            Brush::new(3.0, 1.0, 3.0),
            "the brush dilates instead"
        );

        let (_, brush) = trace_and_brush(&shape(HullAlign::Inside, 3.0, 1.5));
        assert_eq!(
            brush,
            Brush::new(3.0, 1.5, 0.0),
            "spread rides as the margin"
        );

        let (trace, brush) = trace_and_brush(&shape(HullAlign::Inside, -2.0, 1.0));
        assert_eq!((trace, brush), (0.0, Brush::new(0.0, 1.0, 0.0)));
    }

    #[test]
    fn every_shape_and_dial_pair_builds_one_closed_loop_around_its_path() {
        for ring in shapes() {
            for &trace in &[0.0, 0.25, 1.0, 3.0, 7.5, 25.0] {
                for &half in &[0.1, 0.5, 2.0, 6.0] {
                    for fit in [HullFit::Consistent, HullFit::Adjusting, HullFit::Adjusting] {
                        let path = trace_path(&ring, trace);
                        let brush = Brush::new(half, 1.0, 0.0);
                        let outline = outline(&path, brush, fit);
                        let what = format!("ring {ring:?} trace {trace} brush {half} fit {fit:?}");
                        assert_valid_loop(&outline, &what);
                        assert!(
                            path.iter().any(|p| inside_loop(pt(p.pos), &outline)),
                            "{what}: the loop holds none of its own path"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_stroked_polygon_turns_smoothly_all_the_way_round() {
        // No swallowed end disc anywhere here: every junction is a tangent
        // line meeting the disc it touches.
        for ring in shapes() {
            for &trace in &[0.25, 1.0, 3.0] {
                for &half in &[0.5, 2.0] {
                    let path = trace_path(&ring, trace);
                    let brush = Brush::new(half, 1.0, 0.0);
                    let outline = outline(&path, brush, HullFit::Consistent);
                    assert_smooth_loop(&outline, &format!("ring {ring:?} trace {trace}"));
                }
            }
        }
    }

    #[test]
    fn a_single_point_strokes_a_full_circle() {
        let outline = outline(
            &trace_path(&[[2.0, 3.0]], 4.0),
            Brush::new(1.5, 1.0, 0.0),
            HullFit::Consistent,
        );
        assert_eq!(outline.elements.len(), 1);
        let OutlineElement::Arc {
            centre,
            radius,
            start,
            end,
        } = outline.elements[0]
        else {
            panic!("a point must stroke one arc");
        };
        assert_eq!(centre, [2.0, 3.0]);
        assert!((radius - 1.5).abs() < TOL);
        assert!((end - start - TAU).abs() < TOL);
    }

    #[test]
    fn a_segment_strokes_a_capsule() {
        let path = trace_path(&[[0.0, 0.0], [4.0, 0.0]], 1.0);
        let outline = outline(&path, Brush::new(1.0, 1.0, 0.0), HullFit::Consistent);
        assert_valid_loop(&outline, "capsule");
        assert_smooth_loop(&outline, "capsule");
        assert_eq!(outline.elements.len(), 4, "two sides, two caps");

        for e in &outline.elements {
            if let OutlineElement::Arc { start, end, .. } = *e {
                assert!(
                    (end - start - std::f64::consts::PI).abs() < TOL,
                    "cap sweeps {}",
                    end - start
                );
            }
        }
        for f in [0.0, 0.5, 1.0] {
            assert!(inside_loop(DVec2::new(4.0 * f, 0.0), &outline));
        }
    }

    #[test]
    fn a_hairline_concave_vertex_does_not_loop() {
        // B sits a hair inside the line A to C, under eps, so the corner's
        // measured turn runs the wrong way. A uniform brush keeps the vertex
        // shared, so the arc branch handles it and must straighten the join.
        let r = 2.0;
        let pts = vec![
            DVec2::new(0.0, 0.0),
            DVec2::new(10.0, 1e-10),
            DVec2::new(20.0, 0.0),
        ];
        let eps = EPS_REL * (extent(&pts) + r);
        assert!(
            1e-10 < eps,
            "the nudge must sit under the geometry's own eps"
        );
        let stroke = Stroke {
            pts,
            radii: vec![r, r, r],
            edges: 3,
            eps,
        };
        let outline = OutlineLoop {
            elements: stroke.outline(),
        };
        assert_valid_loop(&outline, "hairline concave vertex");
    }

    #[test]
    fn an_exactly_collinear_vertex_does_not_loop() {
        // B sits exactly on the line A to C, so the polygon has no area.
        // Rounding in the two edges' tangent directions alone is enough to
        // turn the corner the wrong way.
        let a = [-7.0, -7.0];
        let b = [-6.5, -6.0];
        let d = [b[0] - a[0], b[1] - a[1]];
        let c = [a[0] + 1.3 * d[0], a[1] + 1.3 * d[1]];
        let ring = vec![a, b, c];

        let path = trace_path(&ring, 0.0);
        let outline = outline(&path, Brush::new(1.0, 1.0, 0.0), HullFit::Consistent);
        assert_valid_loop(&outline, "collinear vertex");
    }

    #[test]
    fn an_uneven_brush_leans_its_tangent_lines_towards_the_narrow_end() {
        // A two-point path stroked wide at one end and narrow at the other:
        // the sides are the two outer tangent lines of the end discs, square
        // to their own contact normals, not to the segment.
        let (a, b, ra, rb) = (DVec2::ZERO, DVec2::new(4.0, 0.0), 2.0, 1.0);
        let stroke = Stroke {
            pts: vec![a, b],
            radii: vec![ra, rb],
            edges: 2,
            eps: 1e-9,
        };
        let outline = OutlineLoop {
            elements: stroke.outline(),
        };
        assert_valid_loop(&outline, "uneven capsule");
        assert_smooth_loop(&outline, "uneven capsule");

        for e in &outline.elements {
            match *e {
                OutlineElement::Arc { centre, radius, .. } => {
                    let centre = pt(centre);
                    assert!(
                        (centre.distance(a) <= TOL && (radius - ra).abs() <= TOL)
                            || (centre.distance(b) <= TOL && (radius - rb).abs() <= TOL),
                        "cap at {centre:?} radius {radius}"
                    );
                }
                OutlineElement::Seg { a: s, b: t } => {
                    let (s, t) = (pt(s), pt(t));
                    let dir = (t - s).normalize();
                    assert!(
                        dir.perp_dot((b - a).normalize()).abs() > TOL,
                        "a tangent line must lean, not run parallel"
                    );
                    for end in [s, t] {
                        let on_wide = (end.distance(a) - ra).abs() <= TOL;
                        let centre = if on_wide { a } else { b };
                        assert!(
                            on_wide || (end.distance(b) - rb).abs() <= TOL,
                            "{end:?} sits on neither circle"
                        );
                        assert!((end - centre).dot(dir).abs() <= TOL, "not tangent");
                    }
                }
            }
        }
    }

    #[test]
    fn an_uneven_brush_keeps_a_genuine_over_half_turn_cap() {
        // Same uneven two-point path as the leaning-tangent-lines test: the
        // narrow end pulls both tangent lines toward it, so the wide end's
        // own cap covers more than half its circle. That's a real join, not
        // a wrong-way wrap, so it keeps its arc.
        let (a, b, ra, rb) = (DVec2::ZERO, DVec2::new(4.0, 0.0), 2.0, 1.0);
        let stroke = Stroke {
            pts: vec![a, b],
            radii: vec![ra, rb],
            edges: 2,
            eps: 1e-9,
        };
        let outline = OutlineLoop {
            elements: stroke.outline(),
        };
        assert!(
            outline.elements.iter().any(|e| matches!(
                *e,
                OutlineElement::Arc { start, end, .. }
                    if end - start > PI && end - start <= CORNER_WRAP_LIMIT
            )),
            "expected a genuine over-half-turn cap arc among {:?}",
            outline.elements
        );
    }

    #[test]
    fn a_zero_brush_leaves_the_moved_polygon_as_the_outline() {
        // 10x10 square, trace 2: the points travel the full 2 along their
        // bisectors to 5 - sqrt(2) on both axes, and a brush with no width
        // strokes nothing around them.
        let trace = 2.0;
        let outline = outline(
            &trace_path(&square_ring(5.0), trace),
            Brush::new(0.0, 1.0, 0.0),
            HullFit::Consistent,
        );
        let want = 5.0 - std::f64::consts::SQRT_2;

        assert_eq!(outline.elements.len(), 4);
        assert_valid_loop(&outline, "zero brush");
        for e in &outline.elements {
            let (s, t) = ends(e);
            assert!(
                (s.x.abs() - want).abs() < TOL && (s.y.abs() - want).abs() < TOL,
                "{s:?}"
            );
            assert!(
                (t.x.abs() - want).abs() < TOL && (t.y.abs() - want).abs() < TOL,
                "{t:?}"
            );
        }
    }

    #[test]
    fn a_level_consistent_brush_holds_the_hexagons_loop_just_off_its_ring() {
        // Regular hexagon, level brush (its radius is the trace): each point
        // sits trace * sin(60deg) from its own two walls, so the loop's
        // straight sides land trace * (1 - sin(60deg)) outside the ring —
        // the consistent fit's own accepted overrun.
        const R: f64 = 80.0;
        let trace = 10.0;
        let ring = regular_ring(6, R);
        let overrun = trace * (1.0 - (std::f64::consts::PI / 3.0).sin());

        let path = trace_path(&ring, trace);
        let outline = outline(&path, Brush::new(trace, 1.0, 0.0), HullFit::Consistent);
        assert_valid_loop(&outline, "hexagon");

        let worst = polyline(&outline)
            .into_iter()
            .map(|p| outside_ring(p, &ring))
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (worst - overrun).abs() <= TOL,
            "loop runs {worst} outside the ring, want {overrun}"
        );
    }

    #[test]
    fn an_adjusting_brush_keeps_the_loop_inside_the_ring() {
        // The separation story, read off the walk: at spread 1 or less every
        // point strokes at no more than what fits there, so no part of the
        // loop can leave the data ring.
        for ring in shapes().into_iter().filter(|r| r.len() >= 3) {
            for &half in &[1.0, 3.0, 7.5] {
                for &spread in &[0.5, 0.95, 1.0] {
                    let path = trace_path(&ring, half);
                    let brush = Brush::new(half, spread, 0.0);
                    let outline = outline(&path, brush, HullFit::Adjusting);
                    for p in polyline(&outline) {
                        assert!(
                            outside_ring(p, &ring) <= TOL,
                            "ring {ring:?} brush {half} spread {spread}: {p:?} left the ring"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn degenerate_paths_return_a_finite_outline() {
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
            square_ring(5.0),
        ];

        for ring in &rings {
            for &trace in &[0.0, 1e-6, 0.5, 4.0] {
                for &half in &[0.0, 1e-9, 0.25, 3.0] {
                    for fit in [HullFit::Consistent, HullFit::Adjusting] {
                        let brush = Brush::new(half, 1.0, 0.0);
                        let outline = outline(&trace_path(ring, trace), brush, fit);
                        for e in &outline.elements {
                            let (s, t) = ends(e);
                            assert!(
                                s.is_finite() && t.is_finite(),
                                "ring {ring:?} trace {trace} brush {half}"
                            );
                        }
                    }
                }
            }
        }
    }
}
