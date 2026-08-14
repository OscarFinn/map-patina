//! Hull field: the SDF pass (per-hull convex-polygon distance field),
//! pipeline, and the hull draw — same strength-field target as
//! `strength_field`, written through a disjoint colour-channel write mask
//! (G/B/A vs cells' R) so the two pipelines' draws never race.

use glam::{DMat4, DVec2, Mat4, dvec3};
use wgpu::util::DeviceExt;
use wgpu::{
    Buffer, BufferUsages, ColorTargetState, Device, FragmentState, PipelineLayoutDescriptor,
    RenderPipeline, RenderPipelineDescriptor, ShaderModuleDescriptor, ShaderSource, VertexState,
};

use super::hull_ramp::HullStyleEntry;
use super::strength_field::STRENGTH_FORMAT;
use crate::camera::Camera;

/// One hull: a convex boundary ring (normalized-mercator world coords) plus
/// trace/draw radii, a trace side, an ensure-capture flag, a fractional
/// ring count, and a style-table index. `ring.len()` (K) selects the
/// primitive: K = 1 is a circle (`draw_radius` is its true radius), K = 2 a
/// capsule (its skeleton segment), K >= 3 a rounded convex polygon —
/// FFI-validated convex, both radii `>= 0`. List order is z-order: with a
/// replace blend and one instanced draw call, appending in list order gives
/// painter's semantics for overlaps (see `build_pipeline`).
#[derive(Clone, Debug, PartialEq)]
pub struct Hull {
    pub ring: Vec<[f64; 2]>,
    pub rings: f32,
    pub style: u8,
    /// Trace-circle radius, world units (metres converted at the FFI
    /// boundary, at the hull's own centroid latitude). Clamps to the ring's
    /// inradius for K >= 3 inside trace, to 0 for K < 3 (no interior to
    /// trace); never clamps for outside trace.
    pub trace_radius: f64,
    /// Which line the trace circle generates the hull's core from. Ignored
    /// for K < 3 (a point/segment has no interior to trace).
    pub trace_side: TraceSide,
    /// Outward dilation radius, world units, drawn around the traced core.
    /// The primitive's rounding radius for K >= 3; the shape's own radius
    /// for K = 1/2.
    pub draw_radius: f64,
    /// Guarantees every ring vertex lands within `draw_radius` of the drawn
    /// core (inside trace only — outside trace is already guaranteed, since
    /// its dilated ring always contains its own vertices) by pulling the
    /// eroded core back out toward any vertex it missed. Ignored for
    /// `TraceSide::Outside`.
    pub ensure_capture: bool,
}

/// Which line a hull's trace circle generates its core from, relative to
/// the data ring: `Inside` is the sharp inner line (erosion — corners stay
/// sharp, recede by `r / sin(halfAngle)`, parts thinner than `2r` pinch).
/// `Outside` is the rounded outer line (an arc of the trace radius at every
/// corner); dilation radii compose additively outward, so this is
/// implemented as extra draw dilation, never erosion. Meaningless for K < 3
/// — `Hull::trace_side` is ignored there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TraceSide {
    #[default]
    Inside,
    Outside,
}

/// Per-hull capture outcome, a build-time diagnostic — world units,
/// index-aligned with the hull list `build_records` was given. The FFI
/// layer converts to metres for its own dev-only getter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HullCapture {
    /// Every original ring vertex within `draw_radius` of the final core —
    /// post pull points when `ensure_capture` is on.
    pub captured: bool,
    /// Trace radius actually eroded at: the clamped request, unaffected by
    /// `ensure_capture` (which reshapes the core, not the trace amount).
    pub effective_trace: f64,
    /// Worst vertex overshoot past `draw_radius`, measured BEFORE any
    /// `ensure_capture` pull points — 0 when nothing missed. With
    /// `ensure_capture` on, this reads as how much the worst corner
    /// relaxed.
    pub worst_miss: f64,
    /// Pull points `ensure_capture` added, 0 when off or none were needed.
    pub relaxed_count: usize,
}

/// Set-level capture counts: how many of `total` hulls came out `captured`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HullCaptureSummary {
    pub captured: usize,
    pub total: usize,
}

impl HullCaptureSummary {
    pub(super) fn from_captures(captures: &[HullCapture]) -> Self {
        HullCaptureSummary {
            captured: captures.iter().filter(|c| c.captured).count(),
            total: captures.len(),
        }
    }
}

/// `Hull::rings` quantisation step: bakes to 1/32-ring increments (~8 rings
/// max before `rings_q` saturates at 255/255).
const RINGS_QUANT: f32 = 32.0;

/// Bakes `Hull::rings` into the wire-quantised 0..1 value the SDF path
/// carries per hull.
pub(super) fn bake_rings_q(rings: f32) -> f32 {
    (rings * RINGS_QUANT).round().clamp(0.0, 255.0) / 255.0
}

/// Centroid of every ring point across `hulls` — the shared f64 anchor a
/// hull set's SDF resources are built relative to. `DVec2::ZERO` for an
/// empty set (meaningless there: nothing is built). Mirrors
/// `strength_field`'s cell-set centroid.
fn centroid(hulls: &[Hull]) -> DVec2 {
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

/// Signed area of `ring` (shoelace formula). Sign flips with winding;
/// magnitude unused here.
fn shoelace_area(ring: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    let mut sum = 0.0;
    for i in 0..n {
        let [x0, y0] = ring[i];
        let [x1, y1] = ring[(i + 1) % n];
        sum += x0 * y1 - x1 * y0;
    }
    sum * 0.5
}

/// Reverses `ring` in place if its winding gives a negative signed area —
/// the canonical winding `edge_inward_normals` assumes. Leaves the first
/// vertex in place either way (`reverse` only flips traversal direction).
fn normalize_winding(ring: &mut [[f64; 2]]) {
    if shoelace_area(ring) < 0.0 {
        ring.reverse();
    }
}

/// Centroid of `ring`'s vertices (simple average, not area-weighted) — good
/// enough as the inradius/latitude reference point for a roughly-convex,
/// roughly-regular hull.
fn ring_centroid(ring: &[[f64; 2]]) -> DVec2 {
    let mut sum = DVec2::ZERO;
    for &[x, y] in ring {
        sum += DVec2::new(x, y);
    }
    sum / ring.len() as f64
}

/// Unit inward normal per edge of `ring` (already winding-normalized):
/// rotating an edge's direction 90 degrees left lands inside the polygon
/// exactly when the signed area is positive — the winding
/// `normalize_winding` picks.
fn edge_inward_normals(ring: &[[f64; 2]]) -> Vec<DVec2> {
    let n = ring.len();
    (0..n)
        .map(|i| {
            let a = DVec2::new(ring[i][0], ring[i][1]);
            let b = DVec2::new(ring[(i + 1) % n][0], ring[(i + 1) % n][1]);
            let dir = (b - a).normalize();
            DVec2::new(-dir.y, dir.x)
        })
        .collect()
}

/// Min distance from `centroid` to any of `ring`'s edge lines — an
/// approximate inradius (exact for a regular polygon, an underestimate
/// otherwise). `strip_depth_from`'s geometry backstop.
fn approx_inradius(ring: &[[f64; 2]], normals: &[DVec2], centroid: DVec2) -> f64 {
    ring.iter()
        .zip(normals)
        .map(|(&[x, y], &n)| n.dot(centroid - DVec2::new(x, y)))
        .fold(f64::INFINITY, f64::min)
}

/// Longest pairwise vertex distance in `ring` — the hull's visual size (its
/// long dimension), unlike inradius which measures the thin one. `0.0` for
/// a single-point ring (no pairs) — exactly a circle's own extent
/// contribution (its radius already supplies the size).
fn max_extent(ring: &[[f64; 2]]) -> f64 {
    let mut max = 0.0f64;
    for i in 0..ring.len() {
        let a = DVec2::new(ring[i][0], ring[i][1]);
        for &[x, y] in &ring[i + 1..] {
            max = max.max(a.distance(DVec2::new(x, y)));
        }
    }
    max
}

/// Fraction of a hull's longest extent its edge strip occupies at rest — by
/// eye; extent ~= 2x inradius on roundish hulls, so this starts near the
/// old 0.25x-inradius look there.
const STRIP_EXTENT_FRAC: f64 = 0.20;

/// Minimum edge-strip depth, world units — world units are mercator-scaled
/// metres (exact only at the equator, acceptable across this app's
/// latitudes; this module has no per-hull latitude to convert exactly
/// with). Keeps a tiny hull's edge gradient from thinning to an invisible
/// hairline as `STRIP_EXTENT_FRAC * extent` shrinks toward 0. Starting
/// value only — picked by eye against the harness's tiny-hull demo, needs
/// sign-off before it's load-bearing.
const FLOOR: f64 = 5.0e-8;

/// Edge-strip depth from an already-measured `extent`/`inradius` pair:
/// proportional to extent (so a long thin sliver gets a strip sized off its
/// visible length, not its thin cross-section), floored at `FLOOR` so a
/// tiny hull still shows a real gradient, clamped to the full inradius so
/// `d` never needs more than the incentre to saturate. Shared by every hull
/// shape (K = 1/2/3+) — callers measure extent/inradius on whichever ring
/// the shape's final, rounded footprint has (plan D5: the FINAL shape, not
/// the bare data ring).
fn strip_depth_from(extent: f64, inradius: f64) -> f64 {
    (STRIP_EXTENT_FRAC * extent).max(FLOOR).min(inradius)
}

/// Erodes convex `ring` (winding-normalized, with `normals` its inward edge
/// normals) inward by `amount`: intersects the `amount`-offset half-plane of
/// every edge, in edge order — convex-polygon erosion via successive
/// half-plane clipping. Vertices whose edges vanish under the offset drop
/// naturally (Sutherland-Hodgman); falls back to a single point at `ring`'s
/// own centroid if `amount` erodes the polygon away entirely (callers clamp
/// `amount` to the ring's inradius first, so this is a numerical-robustness
/// backstop, not the common case).
fn erode_ring(ring: &[[f64; 2]], normals: &[DVec2], amount: f64) -> Vec<[f64; 2]> {
    if amount <= 0.0 {
        return ring.to_vec();
    }
    let mut poly: Vec<DVec2> = ring.iter().map(|&[x, y]| DVec2::new(x, y)).collect();
    for (i, &[x, y]) in ring.iter().enumerate() {
        if poly.is_empty() {
            break;
        }
        let edge_point = DVec2::new(x, y) + normals[i] * amount;
        poly = clip_half_plane(&poly, edge_point, normals[i]);
    }
    if poly.is_empty() {
        let centre = ring_centroid(ring);
        return vec![[centre.x, centre.y]];
    }
    poly.into_iter().map(|p| [p.x, p.y]).collect()
}

/// One erosion step: Sutherland-Hodgman clip of convex `poly` against the
/// half-plane `{p : n . (p - edge_point) >= 0}`. Keeps in-half vertices,
/// inserts an intersection point at each in/out edge crossing.
fn clip_half_plane(poly: &[DVec2], edge_point: DVec2, n: DVec2) -> Vec<DVec2> {
    let side = |p: DVec2| n.dot(p - edge_point);
    let len = poly.len();
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let curr = poly[i];
        let prev = poly[(i + len - 1) % len];
        let (curr_side, prev_side) = (side(curr), side(prev));
        if (prev_side >= 0.0) != (curr_side >= 0.0) {
            let t = prev_side / (prev_side - curr_side);
            out.push(prev + (curr - prev) * t);
        }
        if curr_side >= 0.0 {
            out.push(curr);
        }
    }
    out
}

/// Nearest point on segment `a`-`b` to `p`; `a` itself for a degenerate
/// (`a == b`) segment.
fn nearest_point_on_segment(p: DVec2, a: DVec2, b: DVec2) -> DVec2 {
    let ab = b - a;
    let len_sq = ab.dot(ab);
    if len_sq <= 0.0 {
        return a;
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    a + ab * t
}

/// Nearest point on `ring`'s boundary to `p`: `ring`'s own point if it has
/// one vertex (the erosion fallback for a fully-collapsed core), else the
/// closest point among the closed polygon's edge segments.
fn nearest_point_on_ring(p: DVec2, ring: &[DVec2]) -> DVec2 {
    if ring.len() <= 1 {
        return ring.first().copied().unwrap_or(p);
    }
    let n = ring.len();
    (0..n)
        .map(|i| nearest_point_on_segment(p, ring[i], ring[(i + 1) % n]))
        .min_by(|a, b| p.distance(*a).total_cmp(&p.distance(*b)))
        .expect("n >= 2, so the segment range is non-empty")
}

/// Min distance from `p` to `ring`'s boundary.
fn distance_to_ring(p: DVec2, ring: &[DVec2]) -> f64 {
    p.distance(nearest_point_on_ring(p, ring))
}

/// Min distance between segments `a1`-`a2` and `b1`-`b2`.
/// `0.0` if they properly intersect (strict transversal crossing, both
/// segments' endpoints on opposite sides of the other's line — via `cross`).
/// Otherwise the minimum for two non-crossing segments always lands on an
/// endpoint of one of them, so checking both directions covers it.
/// Degenerate (`a1 == a2` and/or `b1 == b2`) segments fall out for free:
/// `nearest_point_on_segment` already guards its zero-length division,
/// collapsing this to point-vs-segment or point-vs-point.
fn segment_segment_distance(a1: DVec2, a2: DVec2, b1: DVec2, b2: DVec2) -> f64 {
    let straddles = |p: DVec2, q: DVec2, r: DVec2, s: DVec2| {
        let d1 = cross(p, q, r);
        let d2 = cross(p, q, s);
        d1 != 0.0 && d2 != 0.0 && (d1 > 0.0) != (d2 > 0.0)
    };
    if straddles(a1, a2, b1, b2) && straddles(b1, b2, a1, a2) {
        return 0.0;
    }
    [
        b1.distance(nearest_point_on_segment(b1, a1, a2)),
        b2.distance(nearest_point_on_segment(b2, a1, a2)),
        a1.distance(nearest_point_on_segment(a1, b1, b2)),
        a2.distance(nearest_point_on_segment(a2, b1, b2)),
    ]
    .into_iter()
    .fold(f64::INFINITY, f64::min)
}

/// Min distance between rings `a` and `b`: min over every pair of their
/// edges of `segment_segment_distance`.
/// A `< 3`-point ring is its own skeleton — 1 point a degenerate segment
/// (both endpoints equal), 2 points a single segment; either way one "edge"
/// stands in for the whole ring. Assumes disjoint convex input (this
/// module's rings are Voronoi-separated at the data layer), but stays
/// honest rather than trusting that blindly: touching or overlapping rings
/// still measure `0.0`.
fn ring_ring_distance(a: &[[f64; 2]], b: &[[f64; 2]]) -> f64 {
    fn edges(ring: &[[f64; 2]]) -> Vec<(DVec2, DVec2)> {
        let n = ring.len();
        let pt = |i: usize| DVec2::new(ring[i][0], ring[i][1]);
        match n {
            0 => Vec::new(),
            1 => vec![(pt(0), pt(0))],
            2 => vec![(pt(0), pt(1))],
            _ => (0..n).map(|i| (pt(i), pt((i + 1) % n))).collect(),
        }
    }
    let mut min = f64::INFINITY;
    for &(a1, a2) in &edges(a) {
        for &(b1, b2) in &edges(b) {
            min = min.min(segment_segment_distance(a1, a2, b1, b2));
        }
    }
    min
}

/// Per-hull nearest-neighbour clearance, index-aligned with `hulls`: for
/// each hull, the min gap to any other hull in the set.
/// A `K >= 3` neighbour's gap is `ring_ring_distance` to its own ring; a
/// `K < 3` neighbour's silhouette is its skeleton dilated by its own
/// `draw_radius`, so its gap is `ring_ring_distance` to that skeleton minus
/// `draw_radius.max(0.0)`, floored at `0.0`. The hull's own `K` never
/// matters — every hull in the set gets a clearance regardless of its own
/// shape. `f64::INFINITY` for a hull with no neighbours (a single-hull or
/// empty set) — nothing to be near.
fn nearest_clearances(hulls: &[Hull]) -> Vec<f64> {
    (0..hulls.len())
        .map(|i| {
            let mut min = f64::INFINITY;
            for (j, other) in hulls.iter().enumerate() {
                if j == i {
                    continue;
                }
                let gap = ring_ring_distance(&hulls[i].ring, &other.ring);
                let gap = if other.ring.len() < 3 {
                    (gap - other.draw_radius.max(0.0)).max(0.0)
                } else {
                    gap
                };
                min = min.min(gap);
            }
            min
        })
        .collect()
}

/// Worst-case overshoot of `ring`'s own vertices past `draw_radius` from the
/// core eroded by `trace`: `<= 0.0` means every vertex is captured.
fn capture_worst_miss(ring: &[[f64; 2]], normals: &[DVec2], trace: f64, draw_radius: f64) -> f64 {
    let core: Vec<DVec2> = erode_ring(ring, normals, trace)
        .into_iter()
        .map(|[x, y]| DVec2::new(x, y))
        .collect();
    ring.iter()
        .map(|&[x, y]| distance_to_ring(DVec2::new(x, y), &core) - draw_radius)
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Cross product z-component of `o->a` and `o->b`: positive for a left
/// turn, used by `convex_hull` to drop collinear/backtracking points.
fn cross(o: DVec2, a: DVec2, b: DVec2) -> f64 {
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
}

/// Convex hull of `points` (Andrew's monotone chain): sorts by `(x, y)`,
/// drops exact duplicates, then builds the lower/upper chains dropping any
/// point that fails to make a strict left turn. Robust to duplicate and
/// collinear input; `< 3` distinct points pass straight through (nothing to
/// hull — a point or a segment). Winding is whatever the sort produces —
/// callers that need the project's canonical winding still run
/// `normalize_winding` on the result.
fn convex_hull(mut points: Vec<DVec2>) -> Vec<DVec2> {
    points.sort_by(|p, q| p.x.total_cmp(&q.x).then(p.y.total_cmp(&q.y)));
    points.dedup();
    if points.len() < 3 {
        return points;
    }

    let mut hull: Vec<DVec2> = Vec::with_capacity(points.len() + 1);
    for &p in &points {
        while hull.len() >= 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0 {
            hull.pop();
        }
        hull.push(p);
    }
    let lower_len = hull.len() + 1;
    for &p in points.iter().rev() {
        while hull.len() >= lower_len && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0
        {
            hull.pop();
        }
        hull.push(p);
    }
    hull.pop(); // duplicates the lower chain's first point
    hull
}

/// `ensure_capture`'s local relaxation: for every original `ring` vertex
/// the plain eroded `core` misses (further than `draw_radius` away), adds a
/// pull point on the segment from that vertex toward its nearest core
/// point, exactly `draw_radius` from the vertex (`draw_radius` 0 puts the
/// pull point on the vertex itself) — then re-hulls `core`'s own vertices
/// plus every pull point. Already-captured vertices contribute no pull
/// point, so an already-fully-captured core comes back unchanged (same
/// `Vec`, not just an equal one). Returns the (possibly widened) core and
/// how many pull points it took.
fn ensure_captured_core(
    ring: &[[f64; 2]],
    core: &[[f64; 2]],
    draw_radius: f64,
) -> (Vec<[f64; 2]>, usize) {
    let core_pts: Vec<DVec2> = core.iter().map(|&[x, y]| DVec2::new(x, y)).collect();
    let mut hull_points = core_pts.clone();
    let mut relaxed_count = 0usize;

    for &[x, y] in ring {
        let v = DVec2::new(x, y);
        let nearest = nearest_point_on_ring(v, &core_pts);
        let dist = v.distance(nearest);
        if dist <= draw_radius {
            continue;
        }
        relaxed_count += 1;
        hull_points.push(v + (nearest - v) * (draw_radius / dist));
    }

    if relaxed_count == 0 {
        return (core.to_vec(), 0);
    }

    let mut relaxed: Vec<[f64; 2]> = convex_hull(hull_points)
        .into_iter()
        .map(|p| [p.x, p.y])
        .collect();
    normalize_winding(&mut relaxed);
    (relaxed, relaxed_count)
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

// Hull pass: draws one instance per hull over the engine's shared unit-quad
// buffer (`render::mod`'s band-overlay/mask-pass one),
// `@builtin(instance_index)` indexing straight into the record storage
// buffer below — see `build_pipeline`'s doc for why that beats a per-vertex
// hull-index attribute here.

/// Per-hull SDF record: `offset`/`count` index this hull's traced core ring
/// within the flat vertex storage buffer; `bbox_min`/`bbox_max`
/// (anchor-relative) place the instanced unit quad, already inflated by
/// `radius` (the draw radius plus any outside trace — `ring_bbox`'s job);
/// `strip_depth`/`rings_q`/`style`/`radius` bake the per-hull curve/wire/
/// shape values `hull_sdf.wgsl`'s fragment reads. `fence_offset`/
/// `fence_count` index the optional fence ring (the data ring, dilated by
/// `fence_radius`) the same way, right after this hull's core points;
/// `fence_count == 0` means no fence, and the shader skips the clip. Flat
/// scalars only (no `[f32;2]`/vec members) so this matches `hull_sdf.wgsl`'s
/// `HullRecord` byte-for-byte with no host/device alignment padding to
/// reason about.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct HullRecord {
    offset: u32,
    count: u32,
    strip_depth: f32,
    rings_q: f32,
    style: f32,
    radius: f32,
    bbox_min_x: f32,
    bbox_min_y: f32,
    bbox_max_x: f32,
    bbox_max_y: f32,
    fence_offset: u32,
    fence_count: u32,
    fence_radius: f32,
}

/// One hull set's GPU-resident SDF resources: a flat anchor-relative ring-
/// point buffer plus one `HullRecord` per hull, bound as
/// `bind_group_layout` expects.
pub(super) struct HullSet {
    // Held only so the wgpu resources outlive `bind_group`'s use each frame
    // — never read directly (`render::mod`'s offscreen-target
    // texture/view pairing follows the same belt-and-braces convention).
    #[allow(dead_code)]
    vertex_buffer: Buffer,
    #[allow(dead_code)]
    record_buffer: Buffer,
    pub bind_group: wgpu::BindGroup,
    pub hull_count: u32,
}

/// Anchor-relative bounding box of `ring`, inflated by `r` — the caller
/// passes the hull's traced core ring and its total dilation radius, so
/// this always returns the finished shape's bbox: exact, since a convex
/// ring's bbox grows by exactly `r` on every side under a Minkowski sum
/// with a disk of radius `r`.
fn ring_bbox(ring: &[[f64; 2]], anchor: DVec2, r: f64) -> ([f32; 2], [f32; 2]) {
    let mut min = DVec2::splat(f64::INFINITY);
    let mut max = DVec2::splat(f64::NEG_INFINITY);
    for &[x, y] in ring {
        let p = DVec2::new(x, y);
        min = min.min(p);
        max = max.max(p);
    }
    min -= DVec2::splat(r);
    max += DVec2::splat(r);
    (
        [(min.x - anchor.x) as f32, (min.y - anchor.y) as f32],
        [(max.x - anchor.x) as f32, (max.y - anchor.y) as f32],
    )
}

/// Bind group layout for the hull pass's two storage buffers: the flat
/// ring-point list (fragment-only — only the per-edge distance loop reads
/// it) and the per-hull record list (vertex needs it for bbox placement,
/// fragment for the rest). Both read-only: this pass never writes them.
pub(super) fn bind_group_layout(device: &Device) -> wgpu::BindGroupLayout {
    let read_only_storage = wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: true },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Hull Bind Group Layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: read_only_storage,
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: read_only_storage,
                count: None,
            },
        ],
    })
}

/// Per-hull core computation `build_records` bakes into the SDF record:
/// the traced/captured core ring, the `(extent, inradius)` pair
/// `strip_depth_from` needs, this hull's outward dilation radius, and its
/// capture diagnostic. `ring` must already be winding-normalized
/// (`normalize_winding`). Shared with `debug_paths` so its core outline
/// always matches what actually gets drawn.
fn compute_core(ring: &[[f64; 2]], hull: &Hull) -> (Vec<[f64; 2]>, f64, f64, f64, HullCapture) {
    let draw_radius = hull.draw_radius.max(0.0);

    // K < 3 (circle/capsule): no interior to trace, side meaningless —
    // the ring is the shape's skeleton, draw_radius alone defines the
    // silhouette. Trace always clamps to 0 here (no interior exists),
    // so the vertex (the shape's own skeleton) is trivially captured.
    if ring.len() < 3 {
        let skeleton_extent = max_extent(ring);
        return (
            ring.to_vec(),
            skeleton_extent + 2.0 * draw_radius,
            draw_radius,
            draw_radius,
            HullCapture {
                captured: true,
                effective_trace: 0.0,
                worst_miss: 0.0,
                relaxed_count: 0,
            },
        );
    }

    let normals = edge_inward_normals(ring);
    let ring_centre = ring_centroid(ring);
    let ring_inradius = approx_inradius(ring, &normals, ring_centre);

    let requested_trace = hull.trace_radius.max(0.0);
    let effective_trace = match hull.trace_side {
        // Inside trace clamps to the ring's own inradius: past that
        // the inner line stops existing (the eroded core would
        // invert), so this is where it degenerates instead
        // (`erode_ring` falls back to a point if it does).
        TraceSide::Inside => requested_trace.min(ring_inradius.max(0.0)),
        // Outside trace never clamps: the outer line exists at any
        // radius, so the request feeds the dilation untouched.
        TraceSide::Outside => requested_trace,
    };

    // Inside trace erodes the core; outside trace leaves it
    // untouched and instead adds to the outward dilation (dilation
    // radii compose additively, so no erosion is needed there).
    let erosion = match hull.trace_side {
        TraceSide::Inside => effective_trace,
        TraceSide::Outside => 0.0,
    };
    let core = erode_ring(ring, &normals, erosion);

    // Worst miss, measured BEFORE any ensure_capture relaxation:
    // how far the plain eroded core misses each original vertex by.
    let worst_miss = capture_worst_miss(ring, &normals, erosion, draw_radius);

    // ensure_capture only ever widens inside trace's core — outside
    // trace's dilated ring already contains every one of its own
    // vertices, so relaxing it would be a no-op anyway.
    let (core, relaxed_count) = if hull.ensure_capture && hull.trace_side == TraceSide::Inside {
        ensure_captured_core(ring, &core, draw_radius)
    } else {
        (core, 0)
    };
    let core_extent = max_extent(&core);
    let dilation = draw_radius
        + match hull.trace_side {
            TraceSide::Inside => 0.0,
            TraceSide::Outside => effective_trace,
        };

    // Captured, measured on the FINAL core (post pull points, when
    // ensure_capture relaxed it).
    let core_pts: Vec<DVec2> = core.iter().map(|&[x, y]| DVec2::new(x, y)).collect();
    let captured = ring
        .iter()
        .all(|&[x, y]| distance_to_ring(DVec2::new(x, y), &core_pts) <= draw_radius);

    let capture = HullCapture {
        captured,
        effective_trace,
        worst_miss: worst_miss.max(0.0),
        relaxed_count,
    };

    // The core's own inradius, recomputed directly on its actual
    // (possibly pull-point-widened) geometry rather than derived
    // from a uniform-erosion identity, which only holds when
    // ensure_capture left the core untouched. `< 3` points (a fully
    // collapsed core) has no interior of its own — `dilation` alone
    // supplies it, same as the K < 3 branch above.
    let core_inradius = if core.len() >= 3 {
        let core_normals = edge_inward_normals(&core);
        let core_centre = ring_centroid(&core);
        approx_inradius(&core, &core_normals, core_centre)
    } else {
        0.0
    };

    (
        core,
        core_extent + 2.0 * dilation,
        core_inradius + dilation,
        dilation,
        capture,
    )
}

/// Whether a hull's fence cuts anything: a `>= 3`-vertex ring's fence
/// needs `budget < dilation` — the core (pull points included) always
/// lies inside the data ring, so `core ⊕ dilation ⊆ ring ⊕ dilation`, and
/// a fence at or past `dilation` could never cut it.
fn ring_gets_fence(ring_len: usize, dilation: f64, budget: f64) -> bool {
    ring_len >= 3 && budget.is_finite() && budget < dilation
}

/// One hull's debug boundary data: the raw data ring plus `compute_core`'s
/// actual core/dilation/fence output, kept in full f64 precision (not
/// baked into `HullRecord`'s f32 wire format) — `hull_debug`'s dev outline
/// pass draws these four paths without ever touching `hull_sdf.wgsl` or
/// its CPU mirror.
pub(super) struct DebugHullPaths {
    pub ring: Vec<[f64; 2]>,
    pub core: Vec<[f64; 2]>,
    pub draw_radius: f64,
    pub fence: Option<(Vec<[f64; 2]>, f64)>,
}

/// Builds `hulls`' debug boundary data: reuses `compute_core`/
/// `nearest_clearances` exactly as `build_records` does, so the core
/// path always matches what `build_records` actually draws — only the
/// outward offset paths built from this data (`hull_debug`'s job) are
/// independent of this crate's SDF path.
pub(super) fn debug_paths(hulls: &[Hull]) -> (DVec2, Vec<DebugHullPaths>) {
    let anchor = centroid(hulls);
    let clearances = nearest_clearances(hulls);

    let paths = hulls
        .iter()
        .enumerate()
        .map(|(i, hull)| {
            let mut ring = hull.ring.clone();
            normalize_winding(&mut ring);
            let budget = clearances[i] / 2.0;
            let (core, _extent, _inradius, dilation, _capture) = compute_core(&ring, hull);

            let fence =
                ring_gets_fence(ring.len(), dilation, budget).then(|| (ring.clone(), budget));

            DebugHullPaths {
                ring,
                core,
                draw_radius: dilation,
                fence,
            }
        })
        .collect();

    (anchor, paths)
}

/// Pure CPU-side hull-set build: per-hull trace (erosion or added dilation)
/// and draw (inflation) radii, producing the flat vertex/record arrays
/// `build_hull_set` uploads verbatim, plus the per-hull capture diagnostics
/// the same pass already has the shapes to compute. Split out from
/// GPU-resource creation so this step's CPU logic unit-tests without a
/// device — mirrors `empty_hull_set_builds_no_sdf_resources`'s no-device
/// pattern.
fn build_records(hulls: &[Hull]) -> (DVec2, Vec<[f32; 2]>, Vec<HullRecord>, Vec<HullCapture>) {
    let anchor = centroid(hulls);
    let clearances = nearest_clearances(hulls);
    let mut points: Vec<[f32; 2]> = Vec::new();
    let mut records: Vec<HullRecord> = Vec::with_capacity(hulls.len());
    let mut captures: Vec<HullCapture> = Vec::with_capacity(hulls.len());

    for (i, hull) in hulls.iter().enumerate() {
        let mut ring = hull.ring.clone();
        normalize_winding(&mut ring);
        // Per-hull fence budget (half the gap to the nearest neighbour) —
        // `nearest_clearances` is set-level, computed once above.
        let budget = clearances[i] / 2.0;

        let (core, extent, inradius, dilation, capture) = compute_core(&ring, hull);

        let depth = strip_depth_from(extent, inradius);
        let (bbox_min, bbox_max) = ring_bbox(&core, anchor, dilation);

        let offset = points.len() as u32;
        for &[x, y] in &core {
            points.push([(x - anchor.x) as f32, (y - anchor.y) as f32]);
        }

        let (fence_offset, fence_count, fence_radius) =
            if ring_gets_fence(ring.len(), dilation, budget) {
                let fence_offset = points.len() as u32;
                for &[x, y] in &ring {
                    points.push([(x - anchor.x) as f32, (y - anchor.y) as f32]);
                }
                (fence_offset, ring.len() as u32, budget as f32)
            } else {
                (0, 0, 0.0f32)
            };

        records.push(HullRecord {
            offset,
            count: core.len() as u32,
            strip_depth: depth as f32,
            rings_q: bake_rings_q(hull.rings),
            style: hull.style as f32 / 255.0,
            radius: dilation as f32,
            bbox_min_x: bbox_min[0],
            bbox_min_y: bbox_min[1],
            bbox_max_x: bbox_max[0],
            bbox_max_y: bbox_max[1],
            fence_offset,
            fence_count,
            fence_radius,
        });
        captures.push(capture);
    }

    (anchor, points, records, captures)
}

/// Builds `hulls`' hull-field GPU resources plus the anchor they're
/// relative to and the per-hull capture diagnostics. `None` HullSet for an
/// empty set (storage buffers can't be zero-sized, and there's nothing to
/// draw anyway); captures are still returned (empty).
pub(super) fn build_hull_set(
    device: &Device,
    hulls: &[Hull],
    bind_group_layout: &wgpu::BindGroupLayout,
) -> (Option<HullSet>, DVec2, Vec<HullCapture>) {
    let (anchor, points, records, captures) = build_records(hulls);
    if hulls.is_empty() {
        return (None, anchor, captures);
    }

    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Hull Vertex Storage Buffer"),
        contents: bytemuck::cast_slice(&points),
        usage: BufferUsages::STORAGE,
    });
    let record_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Hull Record Storage Buffer"),
        contents: bytemuck::cast_slice(&records),
        usage: BufferUsages::STORAGE,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Hull Bind Group"),
        layout: bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: vertex_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: record_buffer.as_entire_binding(),
            },
        ],
    });

    (
        Some(HullSet {
            vertex_buffer,
            record_buffer,
            bind_group,
            hull_count: hulls.len() as u32,
        }),
        anchor,
        captures,
    )
}

/// Builds the hull pass's own render pipeline: transforms + writes G (edge
/// distance), B (quantised rings), A (style index) — R untouched (write
/// mask; `strength_field`'s pipeline owns it). No depth/stencil, replace
/// blend (each hull's texel is this frame's only write; list order gives
/// painter's semantics — see `Hull`'s doc). Instances a caller-owned
/// unit-quad vertex/index buffer pair once per hull instead of drawing a
/// bespoke mesh: `@builtin(instance_index)` gives `hull_sdf.wgsl` its record
/// index for free, so no per-vertex hull-index attribute (and no bespoke
/// per-hull quad buffer) is needed — the same unit quad `render::mod`
/// already builds for the band overlay/mask pre-pass is reused as this
/// pipeline's vertex buffer at draw time.
pub(super) fn build_pipeline(
    device: &Device,
    bind_group_layout: &wgpu::BindGroupLayout,
) -> RenderPipeline {
    let shader = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("Hull Shader"),
        source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!("hull_sdf.wgsl"))),
    });

    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Hull Pipeline"),
        layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Hull Pipeline Layout"),
            bind_group_layouts: &[Some(bind_group_layout)],
            immediate_size: super::TILE_TRANSFORM_IMMEDIATE_BYTES,
        })),
        vertex: VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<[f32; 2]>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 0,
                    shader_location: 0,
                }],
            })],
            compilation_options: Default::default(),
        },
        fragment: Some(FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(ColorTargetState {
                format: STRENGTH_FORMAT,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::GREEN
                    | wgpu::ColorWrites::BLUE
                    | wgpu::ColorWrites::ALPHA,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        multisample: wgpu::MultisampleState::default(),
        depth_stencil: None,
        cache: None,
        multiview_mask: None,
    })
}

/// CPU mirror of `hull_sdf.wgsl`'s `poly_eval`: unsigned min edge distance
/// plus the half-plane inside test for convex `ring`. `ring.len() == 1` is
/// the circle branch (`inside` false, no half-plane test — matches the
/// shader's explicit branch); `>= 2` runs the same edge loop the shader
/// does, with `== 2` (capsule) falling through exactly as `poly_eval`'s doc
/// explains. Shared by both `mod tests`' CPU-only wiring/sweep tests and
/// `offscreen_tests`' GPU-vs-CPU parity tests.
#[cfg(test)]
fn cpu_poly_eval(p: DVec2, ring: &[[f64; 2]]) -> (f64, bool) {
    let n = ring.len();
    if n == 1 {
        return (p.distance(DVec2::new(ring[0][0], ring[0][1])), false);
    }
    let mut edge_dist = f64::INFINITY;
    let mut inside = true;
    for i in 0..n {
        let a = DVec2::new(ring[i][0], ring[i][1]);
        let b = DVec2::new(ring[(i + 1) % n][0], ring[(i + 1) % n][1]);
        let ab = b - a;
        let t = ((p - a).dot(ab) / ab.dot(ab)).clamp(0.0, 1.0);
        edge_dist = edge_dist.min(p.distance(a + ab * t));
        let cross = ab.x * (p.y - a.y) - ab.y * (p.x - a.x);
        if cross < 0.0 {
            inside = false;
        }
    }
    (edge_dist, inside)
}

/// CPU mirror of `fs_main`'s per-polygon rounding: `edge_dist + r` inside,
/// `r - edge_dist` in the inflation ring, `None` past `r` — where the
/// shader discards.
#[cfg(test)]
fn cpu_poly_depth(p: DVec2, ring: &[[f64; 2]], r: f64) -> Option<f64> {
    let (edge_dist, inside) = cpu_poly_eval(p, ring);
    if inside {
        Some(edge_dist + r)
    } else if edge_dist < r {
        Some(r - edge_dist)
    } else {
        None
    }
}

/// CPU mirror of `fs_main`'s full depth: the draw polygon's rounded depth,
/// `min`-clipped against the fence polygon's when `fence` is `Some` — takes
/// the same `(core, radius)`/`(fence ring, fence_radius)` data
/// `build_records` actually produced. `None` if either side would discard.
#[cfg(test)]
fn cpu_final_depth(
    p: DVec2,
    core: &[[f64; 2]],
    radius: f64,
    fence: Option<(&[[f64; 2]], f64)>,
) -> Option<f64> {
    let draw_depth = cpu_poly_depth(p, core, radius)?;
    match fence {
        None => Some(draw_depth),
        Some((fence_ring, fence_radius)) => {
            let fence_depth = cpu_poly_depth(p, fence_ring, fence_radius)?;
            Some(draw_depth.min(fence_depth))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rings_quantisation_round_trips_two_point_five_rings() {
        let q = (2.5f32 * RINGS_QUANT).round().clamp(0.0, 255.0) / 255.0;
        assert_eq!(q, 80.0 / 255.0);
    }

    #[test]
    fn strip_depth_is_extent_frac_of_extent_when_clamp_idle() {
        // 10x10 square: diagonal extent 10*sqrt(2) (~14.14) keeps
        // 0.125*extent (~1.77) well under the 5.0 inradius, so the extent
        // term governs and the clamp stays idle.
        let ring = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let centroid = ring_centroid(&ring);
        let normals = edge_inward_normals(&ring);
        let extent = max_extent(&ring);
        let inradius = approx_inradius(&ring, &normals, centroid);

        let d = strip_depth_from(extent, inradius);

        let expected_extent = 10.0 * std::f64::consts::SQRT_2;
        assert!((extent - expected_extent).abs() < 1e-9);
        assert!((d - STRIP_EXTENT_FRAC * expected_extent).abs() < 1e-9);
        assert!(d < inradius, "clamp stays idle: d={d}");
    }

    #[test]
    fn sliver_hull_clamps_strip_depth_to_the_inradius() {
        // 700 x 60 sliver: extent-based depth (0.125 * ~702.57 =~ 87.8)
        // overshoots the ring's own cross-section, so the clamp at the full
        // inradius (30, the centroid's distance to the long edges) engages
        // — the strip fills the hull rim-to-rim.
        let ring = vec![[0.0, 0.0], [700.0, 0.0], [700.0, 60.0], [0.0, 60.0]];
        let centroid = ring_centroid(&ring);
        let normals = edge_inward_normals(&ring);
        let extent = max_extent(&ring);
        let inradius = approx_inradius(&ring, &normals, centroid);

        let d = strip_depth_from(extent, inradius);

        assert!((d - inradius).abs() < 1e-9, "clamp engages: d={d}");
        assert!((d - 30.0).abs() < 1e-9);
    }

    #[test]
    fn strip_depth_floor_applies_when_the_extent_term_is_too_small() {
        // extent term (2e-8) sits under FLOOR (5e-8), inradius (1e-6) sits
        // well above it: the floor sets the depth, not the extent term.
        let d = strip_depth_from(1e-7, 1e-6);
        assert_eq!(d, FLOOR);
    }

    #[test]
    fn strip_depth_floor_never_exceeds_the_inradius() {
        // inradius itself (2e-8) sits under FLOOR (5e-8): the inradius
        // clamp still wins, same as it would without a floor at all.
        let d = strip_depth_from(1e-7, 2e-8);
        assert_eq!(d, 2e-8);
    }

    #[test]
    fn strip_depth_floor_is_negligible_for_realistically_sized_hulls() {
        // World-unit-scale extent/inradius (order 1e-5, hundreds of metres
        // at the equator): FLOOR is many orders of magnitude smaller, so
        // the extent-proportional term governs exactly as before it existed.
        let extent = 1.0e-5;
        let inradius = 5.0e-6;
        let d = strip_depth_from(extent, inradius);
        assert!((d - STRIP_EXTENT_FRAC * extent).abs() < 1e-12);
    }

    // Ring-to-ring distance / per-set clearance tests — see build_records's
    // fence-wiring tests below for the wired-in behaviour.

    #[test]
    fn segment_segment_distance_between_parallel_segments_is_the_perpendicular_gap() {
        // Vertical segments, same y-range: the gap is pure horizontal
        // separation, no endpoint gymnastics.
        let d = segment_segment_distance(
            DVec2::new(0.0, 0.0),
            DVec2::new(0.0, 3.0),
            DVec2::new(4.0, 0.0),
            DVec2::new(4.0, 3.0),
        );
        assert!((d - 4.0).abs() < 1e-9);
    }

    #[test]
    fn segment_segment_distance_nearest_case_is_endpoint_to_endpoint() {
        // A: (0,0)-(2,0) along the x-axis. B: (5,3)-(5,6) vertical, entirely
        // past A's x-range and above A's y-range: neither segment's
        // perpendicular foot lands on the other, so the minimum is realized
        // at A's (2,0) and B's (5,3).
        let d = segment_segment_distance(
            DVec2::new(0.0, 0.0),
            DVec2::new(2.0, 0.0),
            DVec2::new(5.0, 3.0),
            DVec2::new(5.0, 6.0),
        );
        let expected = (3.0f64 * 3.0 + 3.0 * 3.0).sqrt();
        assert!((d - expected).abs() < 1e-9);
    }

    #[test]
    fn segment_segment_distance_handles_a_degenerate_point_segment() {
        // a1 == a2: a K=1 point skeleton against a real segment.
        let d = segment_segment_distance(
            DVec2::new(1.0, 1.0),
            DVec2::new(1.0, 1.0),
            DVec2::new(0.0, 0.0),
            DVec2::new(4.0, 0.0),
        );
        assert!(!d.is_nan());
        assert!((d - 1.0).abs() < 1e-9);
    }

    #[test]
    fn segment_segment_distance_between_two_points_is_their_distance() {
        // Both segments degenerate: two K=1 point skeletons.
        let d = segment_segment_distance(
            DVec2::new(0.0, 0.0),
            DVec2::new(0.0, 0.0),
            DVec2::new(3.0, 4.0),
            DVec2::new(3.0, 4.0),
        );
        assert!(!d.is_nan());
        assert!((d - 5.0).abs() < 1e-9);
    }

    #[test]
    fn segment_segment_distance_is_zero_when_segments_properly_intersect() {
        // Classic X crossing at (1,1).
        let d = segment_segment_distance(
            DVec2::new(0.0, 0.0),
            DVec2::new(2.0, 2.0),
            DVec2::new(0.0, 2.0),
            DVec2::new(2.0, 0.0),
        );
        assert_eq!(d, 0.0);
    }

    /// Triangle with a vertical base edge at `x = base_x` (from y=0 to y=2)
    /// and an apex `apex_x` further along x — the facing edge the ring-
    /// distance tests measure to/from.
    fn facing_triangle(base_x: f64, apex_x: f64) -> Vec<[f64; 2]> {
        vec![[base_x, 0.0], [base_x, 2.0], [apex_x, 1.0]]
    }

    #[test]
    fn ring_ring_distance_between_two_triangles_with_facing_edges() {
        // Base edges at x=2 and x=7, apexes pointing away from each other:
        // the closest approach is exactly the facing-edge gap, 5.
        let a = facing_triangle(2.0, 0.0);
        let b = facing_triangle(7.0, 9.0);
        let d = ring_ring_distance(&a, &b);
        assert!((d - 5.0).abs() < 1e-9);
    }

    #[test]
    fn ring_ring_distance_triangle_to_two_point_segment_ring() {
        // Same facing-edge geometry, but b is a bare 2-point segment ring
        // (a K=2 capsule skeleton) instead of a full triangle.
        let a = facing_triangle(2.0, 0.0);
        let b = vec![[7.0, 0.0], [7.0, 2.0]];
        let d = ring_ring_distance(&a, &b);
        assert!((d - 5.0).abs() < 1e-9);
    }

    #[test]
    fn ring_ring_distance_triangle_to_one_point_ring() {
        // Point (9,1) sits due right of a's base edge (x=2, y in [0,2]):
        // nearest point on that edge is (2,1), 7 away. The other two edges
        // (running back to the apex at x=0) are further still.
        let a = facing_triangle(2.0, 0.0);
        let b = vec![[9.0, 1.0]];
        let d = ring_ring_distance(&a, &b);
        assert!((d - 7.0).abs() < 1e-9);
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
            ensure_capture: false,
        }
    }

    #[test]
    fn nearest_clearances_three_hulls_in_a_row_middle_uses_nearer_side() {
        // Squares at x in [0,2], [5,7], [11,13]: gaps are 3 (left-middle)
        // and 4 (middle-right), so the middle hull's clearance is the
        // nearer 3, and the two end hulls each see their one real neighbour
        // plus the far one (which loses).
        let left = plain_hull(axis_square(0.0), 0.0);
        let middle = plain_hull(axis_square(5.0), 0.0);
        let right = plain_hull(axis_square(11.0), 0.0);

        let clearances = nearest_clearances(&[left, middle, right]);
        assert_eq!(clearances.len(), 3);
        assert!(
            (clearances[0] - 3.0).abs() < 1e-9,
            "left: {}",
            clearances[0]
        );
        assert!(
            (clearances[1] - 3.0).abs() < 1e-9,
            "middle: nearer side wins: {}",
            clearances[1]
        );
        assert!(
            (clearances[2] - 4.0).abs() < 1e-9,
            "right: {}",
            clearances[2]
        );
    }

    #[test]
    fn nearest_clearances_k_below_3_neighbour_subtracts_draw_radius_and_floors_at_zero() {
        // Square at x in [0,2], a K=1 circle at (5,1): raw ring gap is 3
        // (square's x=2 edge to the point).
        let square = plain_hull(axis_square(0.0), 0.0);
        let circle = plain_hull(vec![[5.0, 1.0]], 1.5);

        let clearances = nearest_clearances(&[square.clone(), circle.clone()]);
        assert!(
            (clearances[0] - 1.5).abs() < 1e-9,
            "3.0 gap minus the circle's 1.5 draw_radius: {}",
            clearances[0]
        );
        assert!(
            (clearances[1] - 3.0).abs() < 1e-9,
            "square neighbour isn't K<3, so its own draw_radius (0) doesn't matter \
             and the circle's clearance is the plain gap: {}",
            clearances[1]
        );

        // Same gap, but a draw_radius (10) larger than it: floors at 0
        // instead of going negative.
        let big_circle = plain_hull(vec![[5.0, 1.0]], 10.0);
        let floored = nearest_clearances(&[square, big_circle]);
        assert_eq!(floored[0], 0.0);
    }

    #[test]
    fn nearest_clearances_single_hull_is_infinity() {
        let hull = plain_hull(axis_square(0.0), 0.0);
        let clearances = nearest_clearances(&[hull]);
        assert_eq!(clearances, vec![f64::INFINITY]);
    }

    #[test]
    fn nearest_clearances_empty_set_is_empty() {
        assert_eq!(nearest_clearances(&[]), Vec::<f64>::new());
    }

    // Hull pass CPU-side tests — see the `offscreen_tests` module below for
    // the GPU-side d-sampling tests (D4 bar).

    #[test]
    fn hull_record_layout_is_pinned() {
        assert_eq!(
            size_of::<HullRecord>(),
            52,
            "offset+count (8B) + strip_depth+rings_q+style+radius (16B) + \
             bbox_min/max (16B) + fence_offset+fence_count+fence_radius (12B)"
        );
        assert_eq!(std::mem::offset_of!(HullRecord, offset), 0);
        assert_eq!(std::mem::offset_of!(HullRecord, count), 4);
        assert_eq!(std::mem::offset_of!(HullRecord, strip_depth), 8);
        assert_eq!(std::mem::offset_of!(HullRecord, rings_q), 12);
        assert_eq!(std::mem::offset_of!(HullRecord, style), 16);
        assert_eq!(std::mem::offset_of!(HullRecord, radius), 20);
        assert_eq!(std::mem::offset_of!(HullRecord, bbox_min_x), 24);
        assert_eq!(std::mem::offset_of!(HullRecord, bbox_min_y), 28);
        assert_eq!(std::mem::offset_of!(HullRecord, bbox_max_x), 32);
        assert_eq!(std::mem::offset_of!(HullRecord, bbox_max_y), 36);
        assert_eq!(std::mem::offset_of!(HullRecord, fence_offset), 40);
        assert_eq!(std::mem::offset_of!(HullRecord, fence_count), 44);
        assert_eq!(std::mem::offset_of!(HullRecord, fence_radius), 48);
    }

    // Fence-clip wiring tests — build_records's use of nearest_clearances.

    #[test]
    fn build_records_close_neighbour_gets_a_fence_matching_the_normalized_ring() {
        // Squares at x in [0,2] and [5,7]: gap 3.0, budget 1.5 each — both
        // well under the draw_radius (5.0) dilation, so both fence.
        let a = plain_hull(axis_square(0.0), 5.0);
        let b = plain_hull(axis_square(5.0), 5.0);
        let hulls = vec![a.clone(), b.clone()];
        let anchor = centroid(&hulls);
        let (built_anchor, points, records, _) = build_records(&hulls);
        assert_eq!(built_anchor, anchor);

        for (i, hull) in hulls.iter().enumerate() {
            let record = records[i];
            assert_eq!(record.fence_count, hull.ring.len() as u32, "hull {i}");
            assert_eq!(record.fence_radius, 1.5, "hull {i}: budget = gap(3.0)/2");

            let mut expected = hull.ring.clone();
            normalize_winding(&mut expected);
            let fence_pts = &points
                [record.fence_offset as usize..(record.fence_offset + record.fence_count) as usize];
            for (v, want) in fence_pts.iter().zip(&expected) {
                assert!(
                    (v[0] as f64 - (want[0] - anchor.x)).abs() < 1e-6
                        && (v[1] as f64 - (want[1] - anchor.y)).abs() < 1e-6,
                    "hull {i}: fence vertex {v:?} != expected anchor-relative {want:?}"
                );
            }
        }
    }

    #[test]
    fn build_records_single_hull_gets_no_fence() {
        let hull = plain_hull(axis_square(0.0), 5.0);
        let (_, _, records, _) = build_records(&[hull]);
        assert_eq!(records[0].fence_count, 0);
        assert_eq!(records[0].fence_offset, 0);
        assert_eq!(records[0].fence_radius, 0.0);
    }

    #[test]
    fn build_records_k_below_3_hull_gets_no_fence_even_with_a_close_neighbour() {
        let circle = plain_hull(vec![[0.0, 0.0]], 5.0);
        let neighbour = plain_hull(axis_square(2.0), 5.0);
        let (_, _, records, _) = build_records(&[circle, neighbour]);
        assert_eq!(records[0].fence_count, 0, "K < 3 never fences");
    }

    #[test]
    fn build_records_hull_with_budget_at_or_above_dilation_gets_no_fence() {
        // Gap 3.0 (budget 1.5) is >= this hull's dilation (0.5 draw
        // radius, inside trace): the fence could never cut anything.
        let a = plain_hull(axis_square(0.0), 0.5);
        let b = plain_hull(axis_square(5.0), 0.5);
        let (_, _, records, _) = build_records(&[a, b]);
        assert_eq!(records[0].fence_count, 0);
        assert_eq!(records[1].fence_count, 0);
    }

    #[test]
    fn capture_survives_the_fence_clip_for_a_sharp_kite_with_a_finite_budget() {
        // trace/draw from ensure_capture_is_a_no_op_and_bit_identical_when_everything_already_captures's
        // matrix: draw_radius (20) is generous enough that plain erosion
        // already captures every vertex with margin — no vertex sits
        // exactly on the draw radius's own boundary, so this isolates the
        // fence's effect on an already-comfortably-captured draw shape,
        // rather than ensure_capture's own pull-point boundary case.
        let ring = kite_ring(20.0, 10.0, 2.0);
        let kite = Hull {
            ring: ring.clone(),
            rings: 1.0,
            style: 0,
            trace_radius: 1.0,
            trace_side: TraceSide::Inside,
            draw_radius: 20.0,
            ensure_capture: true,
        };
        // A K=1 neighbour straight above the kite's far tip: a small,
        // finite budget well under the 20.0 draw radius, so the fence
        // actually binds.
        let half = (20.0f64 / 2.0).to_radians();
        let far_tip_y = 10.0 * half.cos() + 2.0;
        let neighbour = plain_hull(vec![[0.0, far_tip_y + 2.0]], 0.0);

        let (anchor, points, records, captures) = build_records(&[kite, neighbour]);
        assert!(
            captures[0].captured,
            "ensure_capture must capture the plain core"
        );
        let record = records[0];
        assert!(record.fence_count > 0, "a close neighbour must fence");
        assert!(
            record.fence_radius < record.radius,
            "the fence must actually bind (budget < dilation)"
        );

        let core: Vec<[f64; 2]> = points
            [record.offset as usize..(record.offset + record.count) as usize]
            .iter()
            .map(|&[x, y]| [x as f64 + anchor.x, y as f64 + anchor.y])
            .collect();
        let fence: Vec<[f64; 2]> = points
            [record.fence_offset as usize..(record.fence_offset + record.fence_count) as usize]
            .iter()
            .map(|&[x, y]| [x as f64 + anchor.x, y as f64 + anchor.y])
            .collect();

        const EPS: f64 = 1e-9;
        for &[x, y] in &ring {
            let p = DVec2::new(x, y);
            let depth = cpu_final_depth(
                p,
                &core,
                record.radius as f64,
                Some((&fence, record.fence_radius as f64)),
            );
            assert!(
                depth.is_some_and(|d| d >= -EPS),
                "vertex ({x},{y}) did not survive the clip: {depth:?}"
            );
        }
    }

    #[test]
    fn outside_trace_is_fenced_too_and_the_clip_binds() {
        let a = Hull {
            ring: axis_square(0.0),
            rings: 1.0,
            style: 0,
            trace_radius: 10.0,
            trace_side: TraceSide::Outside,
            draw_radius: 1.0,
            ensure_capture: false,
        };
        let b = Hull {
            ring: axis_square(4.0),
            rings: 1.0,
            style: 0,
            trace_radius: 0.0,
            trace_side: TraceSide::Inside,
            draw_radius: 0.5,
            ensure_capture: false,
        };
        let hulls = vec![a, b];
        let anchor = centroid(&hulls);
        let (_, points, records, _) = build_records(&hulls);
        let record_a = records[0];
        assert!(record_a.fence_count > 0, "outside trace hulls fence too");
        assert!(
            (record_a.fence_radius as f64) < (record_a.radius as f64),
            "the fence must actually bind"
        );

        let extract = |record: &HullRecord| -> (Vec<[f64; 2]>, Option<Vec<[f64; 2]>>) {
            let core = points[record.offset as usize..(record.offset + record.count) as usize]
                .iter()
                .map(|&[x, y]| [x as f64 + anchor.x, y as f64 + anchor.y])
                .collect();
            let fence = if record.fence_count > 0 {
                Some(
                    points[record.fence_offset as usize
                        ..(record.fence_offset + record.fence_count) as usize]
                        .iter()
                        .map(|&[x, y]| [x as f64 + anchor.x, y as f64 + anchor.y])
                        .collect(),
                )
            } else {
                None
            };
            (core, fence)
        };
        let (core_a, fence_a) = extract(&record_a);
        let record_b = records[1];
        let (core_b, fence_b) = extract(&record_b);

        // Dense grid over well past the unfenced (10 + 1 = 11) reach, fine
        // enough to actually land on a point the clip removes.
        const BOUND: f64 = 12.0;
        const STEPS: i32 = 120;
        const EPS: f64 = 1e-9;
        let mut clip_binds = false;
        let mut overlap = false;
        for xi in 0..=STEPS {
            for yi in 0..=STEPS {
                let x = -BOUND + 2.0 * BOUND * xi as f64 / STEPS as f64;
                let y = -BOUND + 2.0 * BOUND * yi as f64 / STEPS as f64;
                let p = DVec2::new(x, y);

                let unfenced_a = cpu_poly_depth(p, &core_a, record_a.radius as f64);
                let final_a = cpu_final_depth(
                    p,
                    &core_a,
                    record_a.radius as f64,
                    fence_a
                        .as_ref()
                        .map(|f| (f.as_slice(), record_a.fence_radius as f64)),
                );
                if unfenced_a.is_some_and(|d| d > EPS) && !final_a.is_some_and(|d| d > EPS) {
                    clip_binds = true;
                }

                let final_b = cpu_final_depth(
                    p,
                    &core_b,
                    record_b.radius as f64,
                    fence_b
                        .as_ref()
                        .map(|f| (f.as_slice(), record_b.fence_radius as f64)),
                );
                if final_a.is_some_and(|d| d > EPS) && final_b.is_some_and(|d| d > EPS) {
                    overlap = true;
                }
            }
        }
        assert!(
            clip_binds,
            "the fence must remove coverage the unfenced draw shape had"
        );
        assert!(!overlap, "no-overlap must hold across the grid");
    }

    #[test]
    fn two_hull_acceptance_sweep_never_overlaps() {
        // Two kites, apexes facing each other along the y-axis: each
        // kite's apex is its own ring's unique minimum-y vertex (every
        // other vertex sits at wing_y or higher, both strictly positive
        // for any apex_deg in (0, 180)), so reflecting one kite's ring
        // through y -> -y - GAP makes the two apexes provably the nearest
        // pair — ring_ring_distance is exactly GAP, no numeric fuzz.
        const GAP: f64 = 4.0;
        const ARM: f64 = 10.0;
        const BULGE: f64 = 3.0;
        // 8.0 is well past the sharper apexes' inradius (forces the trace
        // self-clamp); 0.5 stays comfortably under every budget below.
        const PEN_SIZES: [f64; 3] = [0.5, 2.0, 8.0];
        const APEX_DEGS: [f64; 4] = [8.0, 30.0, 90.0, 150.0];
        const EPS: f64 = 1e-9;
        const GRID_STEPS: i32 = 60;

        for &apex_deg in &APEX_DEGS {
            let ring_a = kite_ring(apex_deg, ARM, BULGE);
            let ring_b: Vec<[f64; 2]> = ring_a.iter().map(|&[x, y]| [x, -y - GAP]).collect();

            for &pen in &PEN_SIZES {
                for ensure_capture in [false, true] {
                    let hull_a = Hull {
                        ring: ring_a.clone(),
                        rings: 1.0,
                        style: 0,
                        trace_radius: pen,
                        trace_side: TraceSide::Inside,
                        draw_radius: pen,
                        ensure_capture,
                    };
                    let hull_b = Hull {
                        ring: ring_b.clone(),
                        ..hull_a.clone()
                    };
                    let hulls = vec![hull_a, hull_b];
                    let anchor = centroid(&hulls);
                    let (_, points, records, _) = build_records(&hulls);

                    let extract = |record: &HullRecord| {
                        let core: Vec<[f64; 2]> = points
                            [record.offset as usize..(record.offset + record.count) as usize]
                            .iter()
                            .map(|&[x, y]| [x as f64 + anchor.x, y as f64 + anchor.y])
                            .collect();
                        let fence = if record.fence_count > 0 {
                            Some((
                                points[record.fence_offset as usize
                                    ..(record.fence_offset + record.fence_count) as usize]
                                    .iter()
                                    .map(|&[x, y]| [x as f64 + anchor.x, y as f64 + anchor.y])
                                    .collect::<Vec<_>>(),
                                record.fence_radius as f64,
                            ))
                        } else {
                            None
                        };
                        (core, record.radius as f64, fence)
                    };
                    let (core_a, r_a, fence_a) = extract(&records[0]);
                    let (core_b, r_b, fence_b) = extract(&records[1]);

                    let bbox_min_x =
                        records[0].bbox_min_x.min(records[1].bbox_min_x) as f64 + anchor.x;
                    let bbox_max_x =
                        records[0].bbox_max_x.max(records[1].bbox_max_x) as f64 + anchor.x;
                    let bbox_min_y =
                        records[0].bbox_min_y.min(records[1].bbox_min_y) as f64 + anchor.y;
                    let bbox_max_y =
                        records[0].bbox_max_y.max(records[1].bbox_max_y) as f64 + anchor.y;

                    for xi in 0..=GRID_STEPS {
                        for yi in 0..=GRID_STEPS {
                            let x = bbox_min_x
                                + (bbox_max_x - bbox_min_x) * xi as f64 / GRID_STEPS as f64;
                            let y = bbox_min_y
                                + (bbox_max_y - bbox_min_y) * yi as f64 / GRID_STEPS as f64;
                            let p = DVec2::new(x, y);

                            let depth_a = cpu_final_depth(
                                p,
                                &core_a,
                                r_a,
                                fence_a.as_ref().map(|(f, r)| (f.as_slice(), *r)),
                            );
                            let depth_b = cpu_final_depth(
                                p,
                                &core_b,
                                r_b,
                                fence_b.as_ref().map(|(f, r)| (f.as_slice(), *r)),
                            );
                            assert!(
                                !(depth_a.is_some_and(|d| d > EPS)
                                    && depth_b.is_some_and(|d| d > EPS)),
                                "apex {apex_deg} pen {pen} capture {ensure_capture}: \
                                 overlap at ({x},{y}) depth_a={depth_a:?} depth_b={depth_b:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ring_bbox_is_anchor_relative_and_inflates_by_r() {
        let ring = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let anchor = DVec2::new(2.0, 2.0);

        let (min, max) = ring_bbox(&ring, anchor, 0.0);
        assert_eq!(min, [-2.0, -2.0]);
        assert_eq!(max, [8.0, 8.0]);

        let (min_r, max_r) = ring_bbox(&ring, anchor, 1.5);
        assert_eq!(min_r, [-3.5, -3.5]);
        assert_eq!(max_r, [9.5, 9.5]);
    }

    #[test]
    fn empty_hull_set_builds_no_sdf_resources() {
        // No device needed: the empty-set check short-circuits before any
        // GPU resource is touched.
        let anchor = centroid(&[]);
        assert_eq!(anchor, DVec2::ZERO);
    }

    /// A convex kite with an apex angle of `apex_deg` at the origin:
    /// `arm_len`-long edges out to the wing vertices, `base_bulge` further
    /// out to the opposite vertex. Always convex — two triangles glued
    /// along the axis of symmetry — for any `apex_deg` in `(0, 180)` and
    /// positive `arm_len`/`base_bulge`. The sharp end (small `apex_deg`)
    /// is where inside-trace erosion recedes hardest (miter recession
    /// `r / sin(halfAngle)`), stressing capture.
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

    #[test]
    fn dial_equivalence_reproduces_the_old_inside_centre_outside_shapes() {
        // 10x10 square centred at the origin (so the single hull's anchor
        // lands there too) — inradius 5, draw radius 2: the brief's
        // geometry model says (trace r inside, draw r) / (trace r/2
        // inside, draw r) / (trace 0, draw r) are exactly the old inside/
        // centre/outside shapes, so they must erode by the same amount and
        // carry the same record radius.
        let ring = vec![[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]];
        let draw_radius = 2.0;

        for (label, trace_radius, erosion) in [
            ("old inside", draw_radius, draw_radius),
            ("old centre", draw_radius * 0.5, draw_radius * 0.5),
            ("old outside", 0.0, 0.0),
        ] {
            let hull = Hull {
                ring: ring.clone(),
                rings: 1.0,
                style: 3,
                trace_radius,
                trace_side: TraceSide::Inside,
                draw_radius,
                ensure_capture: false,
            };
            let (anchor, points, records, _) = build_records(&[hull]);
            assert_eq!(
                anchor,
                DVec2::ZERO,
                "a single centred hull anchors at itself"
            );
            assert_eq!(records.len(), 1);
            let record = records[0];

            assert_eq!(
                record.radius, draw_radius as f32,
                "{label}: inside trace never adds to the record radius"
            );
            assert_eq!(record.rings_q, bake_rings_q(1.0));
            assert_eq!(record.style, 3.0 / 255.0);

            let hull_points =
                &points[record.offset as usize..(record.offset + record.count) as usize];
            let min_x = hull_points
                .iter()
                .map(|p| p[0])
                .fold(f32::INFINITY, f32::min);
            let expected_min_x = -(5.0 - erosion) as f32;
            assert!(
                (min_x - expected_min_x).abs() < 1e-4,
                "{label}: eroded core min x, got {min_x} want {expected_min_x}"
            );

            let expected_inradius = 5.0 - erosion + draw_radius;
            let expected_extent =
                (min_x.abs() as f64) * 2.0 * std::f64::consts::SQRT_2 + 2.0 * draw_radius;
            let expected_depth = strip_depth_from(expected_extent, expected_inradius);
            assert!(
                (record.strip_depth as f64 - expected_depth).abs() < 1e-3,
                "{label}: strip_depth, got {} want {expected_depth}",
                record.strip_depth
            );
        }
    }

    #[test]
    fn outside_trace_leaves_the_core_untouched_and_adds_to_the_record_radius() {
        let ring = vec![[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]];
        let hull = Hull {
            ring: ring.clone(),
            rings: 1.0,
            style: 0,
            trace_radius: 1.5,
            trace_side: TraceSide::Outside,
            draw_radius: 2.0,
            ensure_capture: false,
        };
        let (_, points, records, captures) = build_records(&[hull]);
        let record = records[0];

        assert_eq!(
            record.count, 4,
            "outside trace never erodes: the core is the ring untouched"
        );
        let hull_points = &points[record.offset as usize..(record.offset + record.count) as usize];
        let min_x = hull_points
            .iter()
            .map(|p| p[0])
            .fold(f32::INFINITY, f32::min);
        assert!(
            (min_x - (-5.0)).abs() < 1e-4,
            "core min x is the ring's own, unmoved"
        );

        assert_eq!(
            record.radius, 3.5,
            "record radius sums draw + outside trace"
        );
        assert!(captures[0].captured, "outside trace is trivially captured");
        assert_eq!(captures[0].effective_trace, 1.5);
    }

    #[test]
    fn outside_trace_never_clamps_even_above_the_inradius() {
        // 10x10 square, inradius 5: a 12.0 outside trace request is well
        // past it, but the outer line exists at any radius (unlike the
        // inner line inside trace erodes), so it must feed the dilation
        // untouched, not clamp.
        let ring = vec![[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]];
        let hull = Hull {
            ring: ring.clone(),
            rings: 1.0,
            style: 0,
            trace_radius: 12.0,
            trace_side: TraceSide::Outside,
            draw_radius: 1.0,
            ensure_capture: false,
        };
        let (_, points, records, captures) = build_records(&[hull]);
        let record = records[0];

        assert_eq!(
            record.radius, 13.0,
            "record radius sums draw + the full, unclamped outside trace"
        );
        assert_eq!(captures[0].effective_trace, 12.0, "unclamped");

        let hull_points = &points[record.offset as usize..(record.offset + record.count) as usize];
        let min_x = hull_points
            .iter()
            .map(|p| p[0])
            .fold(f32::INFINITY, f32::min);
        assert!(
            (min_x - (-5.0)).abs() < 1e-4,
            "core is the ring's own, unmoved — outside trace never erodes"
        );
    }

    #[test]
    fn k_below_3_clamps_trace_to_zero_and_draws_as_before() {
        let circle = Hull {
            ring: vec![[1.0, 1.0]],
            rings: 0.5,
            style: 0,
            trace_radius: 10.0, // no interior to trace: clamps to 0
            trace_side: TraceSide::Inside,
            draw_radius: 3.0,
            ensure_capture: true, // also ignored: nothing to relax
        };
        let capsule = Hull {
            ring: vec![[0.0, 0.0], [10.0, 0.0]],
            rings: 0.5,
            style: 0,
            trace_radius: 10.0,
            trace_side: TraceSide::Outside,
            draw_radius: 2.0,
            ensure_capture: false,
        };

        let (_, circle_points, circle_records, circle_captures) = build_records(&[circle]);
        assert_eq!(
            circle_records[0].count, 1,
            "circle ring passes through untouched"
        );
        assert_eq!(circle_records[0].radius, 3.0);
        assert_eq!(circle_points.len(), 1);
        assert_eq!(
            circle_captures[0],
            HullCapture {
                captured: true,
                effective_trace: 0.0,
                worst_miss: 0.0,
                relaxed_count: 0,
            }
        );

        let (_, capsule_points, capsule_records, capsule_captures) = build_records(&[capsule]);
        assert_eq!(
            capsule_records[0].count, 2,
            "capsule ring passes through untouched"
        );
        assert_eq!(capsule_records[0].radius, 2.0);
        assert_eq!(capsule_points.len(), 2);
        assert_eq!(
            capsule_captures[0],
            HullCapture {
                captured: true,
                effective_trace: 0.0,
                worst_miss: 0.0,
                relaxed_count: 0,
            }
        );
    }

    #[test]
    fn k_3_or_more_clamps_trace_at_the_ring_inradius() {
        // 10x10 square, inradius 5: a trace request of 9 clamps to 5.
        let ring = vec![[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]];
        let hull = Hull {
            ring,
            rings: 1.0,
            style: 0,
            trace_radius: 9.0,
            trace_side: TraceSide::Inside,
            draw_radius: 1.0,
            ensure_capture: false,
        };
        let (_, _, _, captures) = build_records(&[hull]);
        assert_eq!(
            captures[0].effective_trace, 5.0,
            "trace clamps at the inradius, not the 9.0 request"
        );
    }

    #[test]
    fn sharp_lobe_capture_ensure_capture_on_always_captures_the_final_core() {
        // The pull-point construction always succeeds (an uncaptured
        // vertex always gets its own pull point), for any apex sharpness /
        // trace / draw combination.
        for apex_deg in [10.0, 20.0, 35.0] {
            for trace_radius in [2.0, 4.0, 6.0] {
                for draw_radius in [1.0, 3.0, 5.0] {
                    let hull = Hull {
                        ring: kite_ring(apex_deg, 10.0, 2.0),
                        rings: 1.0,
                        style: 0,
                        trace_radius,
                        trace_side: TraceSide::Inside,
                        draw_radius,
                        ensure_capture: true,
                    };
                    let (_, _, _, captures) = build_records(&[hull]);
                    assert!(
                        captures[0].captured,
                        "apex {apex_deg} trace {trace_radius} draw {draw_radius}: \
                         ensure_capture must always capture the final core"
                    );
                }
            }
        }
    }

    #[test]
    fn sharp_lobe_capture_ensure_capture_off_can_miss_with_a_positive_worst_miss() {
        // A ~20deg apex, trace clamped to the full inradius, draw radius
        // far too small to reach back to the apex: without ensure_capture,
        // the plain eroded core misses it.
        let hull = Hull {
            ring: kite_ring(20.0, 10.0, 2.0),
            rings: 1.0,
            style: 0,
            trace_radius: 1000.0,
            trace_side: TraceSide::Inside,
            draw_radius: 0.01,
            ensure_capture: false,
        };
        let (_, _, _, captures) = build_records(&[hull]);
        assert!(
            !captures[0].captured,
            "sharp apex, no ensure_capture: must miss"
        );
        assert!(captures[0].worst_miss > 0.0);
        assert_eq!(captures[0].relaxed_count, 0, "no relaxation was requested");
    }

    /// Asserts `ring` is convex and wound the way `hull_sdf.wgsl`'s inside
    /// test (and `edge_inward_normals`) require: every vertex on the
    /// non-negative side of every edge's directed line.
    fn assert_convex_ccw(ring: &[[f64; 2]]) {
        let n = ring.len();
        if n < 3 {
            return; // a point/segment has nothing to wind
        }
        for i in 0..n {
            let a = DVec2::new(ring[i][0], ring[i][1]);
            let b = DVec2::new(ring[(i + 1) % n][0], ring[(i + 1) % n][1]);
            let edge = b - a;
            for &[x, y] in ring {
                let cross = edge.x * (y - a.y) - edge.y * (x - a.x);
                assert!(
                    cross >= -1e-6,
                    "not convex/CCW at edge {i}: cross {cross} for point ({x},{y})"
                );
            }
        }
    }

    /// Whether `x, y` lies inside or on convex `ring` — the same
    /// half-plane-conjunction test `assert_convex_ccw` and the shader use.
    fn point_inside_or_on_convex(ring: &[[f32; 2]], x: f64, y: f64) -> bool {
        let n = ring.len();
        if n < 3 {
            return false;
        }
        for i in 0..n {
            let a = DVec2::new(ring[i][0] as f64, ring[i][1] as f64);
            let b = DVec2::new(ring[(i + 1) % n][0] as f64, ring[(i + 1) % n][1] as f64);
            let edge = b - a;
            let cross = edge.x * (y - a.y) - edge.y * (x - a.x);
            if cross < -1e-6 {
                return false;
            }
        }
        true
    }

    #[test]
    fn ensure_capture_final_core_is_convex() {
        for apex_deg in [8.0, 20.0, 35.0] {
            for trace_radius in [1.0, 3.0, 6.0] {
                for draw_radius in [0.5, 2.0, 5.0] {
                    let hull = Hull {
                        ring: kite_ring(apex_deg, 10.0, 2.0),
                        rings: 1.0,
                        style: 0,
                        trace_radius,
                        trace_side: TraceSide::Inside,
                        draw_radius,
                        ensure_capture: true,
                    };
                    let (_, points, records, _) = build_records(&[hull]);
                    let record = records[0];
                    let core =
                        &points[record.offset as usize..(record.offset + record.count) as usize];
                    let core_f64: Vec<[f64; 2]> =
                        core.iter().map(|&[x, y]| [x as f64, y as f64]).collect();
                    assert_convex_ccw(&core_f64);
                }
            }
        }
    }

    #[test]
    fn ensure_capture_final_core_contains_the_plain_eroded_core() {
        let ring = kite_ring(20.0, 10.0, 2.0);
        let hull_off = Hull {
            ring: ring.clone(),
            rings: 1.0,
            style: 0,
            trace_radius: 2.0,
            trace_side: TraceSide::Inside,
            draw_radius: 4.0,
            ensure_capture: false,
        };
        let hull_on = Hull {
            ensure_capture: true,
            ..hull_off.clone()
        };

        let (_, points_off, records_off, _) = build_records(&[hull_off]);
        let (_, points_on, records_on, _) = build_records(&[hull_on]);

        let core_off = &points_off[records_off[0].offset as usize
            ..(records_off[0].offset + records_off[0].count) as usize];
        let core_on = &points_on
            [records_on[0].offset as usize..(records_on[0].offset + records_on[0].count) as usize];

        for &[x, y] in core_off {
            assert!(
                point_inside_or_on_convex(core_on, x as f64, y as f64),
                "eroded-core point ({x},{y}) must lie inside the relaxed core"
            );
        }
    }

    #[test]
    fn ensure_capture_is_a_no_op_and_bit_identical_when_everything_already_captures() {
        let ring = kite_ring(20.0, 10.0, 2.0);
        let hull_off = Hull {
            ring: ring.clone(),
            rings: 1.0,
            style: 0,
            trace_radius: 1.0,
            trace_side: TraceSide::Inside,
            draw_radius: 20.0,
            ensure_capture: false,
        };
        let hull_on = Hull {
            ensure_capture: true,
            ..hull_off.clone()
        };

        let (_, points_off, records_off, captures_off) = build_records(&[hull_off]);
        let (_, points_on, records_on, captures_on) = build_records(&[hull_on]);

        assert!(
            captures_off[0].captured,
            "generous draw radius already captures without ensure_capture"
        );
        assert_eq!(captures_on[0].relaxed_count, 0);
        assert_eq!(records_off[0], records_on[0], "bit-identical record");

        let core_off = &points_off[records_off[0].offset as usize
            ..(records_off[0].offset + records_off[0].count) as usize];
        let core_on = &points_on
            [records_on[0].offset as usize..(records_on[0].offset + records_on[0].count) as usize];
        assert_eq!(core_off, core_on, "bit-identical core vertices");
    }

    #[test]
    fn ensure_capture_relaxed_edges_keep_unrelaxed_ones_at_the_full_requested_inset() {
        let ring = kite_ring(20.0, 10.0, 2.0);
        let trace_radius = 2.0;
        let draw_radius = 4.0;

        let hull_off = Hull {
            ring: ring.clone(),
            rings: 1.0,
            style: 0,
            trace_radius,
            trace_side: TraceSide::Inside,
            draw_radius,
            ensure_capture: false,
        };
        let hull_on = Hull {
            ensure_capture: true,
            ..hull_off.clone()
        };

        let (_, points_off, records_off, captures_off) = build_records(&[hull_off]);
        let (_, points_on, records_on, captures_on) = build_records(&[hull_on]);

        assert!(
            !captures_off[0].captured,
            "sharp apex must miss without ensure_capture"
        );
        assert!(captures_on[0].captured);
        assert!(
            captures_on[0].relaxed_count >= 1 && captures_on[0].relaxed_count < ring.len(),
            "expected a partial relaxation (sharp apex only), got {}",
            captures_on[0].relaxed_count
        );

        let core_off = &points_off[records_off[0].offset as usize
            ..(records_off[0].offset + records_off[0].count) as usize];
        let core_on = &points_on
            [records_on[0].offset as usize..(records_on[0].offset + records_on[0].count) as usize];

        let unchanged = core_off
            .iter()
            .filter(|p| {
                core_on
                    .iter()
                    .any(|q| (p[0] - q[0]).abs() < 1e-4 && (p[1] - q[1]).abs() < 1e-4)
            })
            .count();
        assert!(
            unchanged > 0,
            "at least one un-relaxed vertex must survive into the relaxed core unchanged, \
             at the full requested inset"
        );
        assert_ne!(core_off, core_on, "relaxation must have changed something");
    }

    #[test]
    fn ensure_capture_relaxed_count_matches_the_uncaptured_vertex_count() {
        // Reconstructs the plain (unrelaxed) core directly, in the same
        // absolute frame as `ring`, to count uncaptured vertices
        // independently of `build_records`'s own bookkeeping.
        let ring = kite_ring(20.0, 10.0, 2.0);
        let trace_radius: f64 = 2.0;
        let draw_radius = 4.0;

        let mut normalized = ring.clone();
        normalize_winding(&mut normalized);
        let normals = edge_inward_normals(&normalized);
        let ring_centre = ring_centroid(&normalized);
        let ring_inradius = approx_inradius(&normalized, &normals, ring_centre);
        let clamped_trace = trace_radius.min(ring_inradius.max(0.0));
        let core_off: Vec<DVec2> = erode_ring(&normalized, &normals, clamped_trace)
            .into_iter()
            .map(|[x, y]| DVec2::new(x, y))
            .collect();
        let expected_uncaptured = normalized
            .iter()
            .filter(|&&[x, y]| distance_to_ring(DVec2::new(x, y), &core_off) > draw_radius)
            .count();

        let hull = Hull {
            ring,
            rings: 1.0,
            style: 0,
            trace_radius,
            trace_side: TraceSide::Inside,
            draw_radius,
            ensure_capture: true,
        };
        let (_, _, _, captures) = build_records(&[hull]);
        assert_eq!(captures[0].relaxed_count, expected_uncaptured);
    }

    #[test]
    fn ensure_capture_hulls_correctly_from_a_fully_collapsed_core() {
        // A sliver eroded well past what it supports: `erode_ring`'s own
        // robustness backstop (see its doc) collapses the core to a single
        // point — the pull points ensure_capture builds from that point
        // must still hull into a valid convex ring.
        let ring = vec![[0.0, 0.0], [100.0, 0.0], [100.0, 10.0], [0.0, 10.0]];
        let mut normalized = ring.clone();
        normalize_winding(&mut normalized);
        let normals = edge_inward_normals(&normalized);
        let core = erode_ring(&normalized, &normals, 1000.0); // forces the fallback
        assert_eq!(core.len(), 1, "erode_ring's fallback: a single point");

        let draw_radius = 2.0;
        let (relaxed, relaxed_count) = ensure_captured_core(&normalized, &core, draw_radius);

        assert!(relaxed_count > 0, "the collapsed core misses every vertex");
        assert!(relaxed.len() >= 3, "a valid ring, not degenerate");
        assert_convex_ccw(&relaxed);

        let relaxed_pts: Vec<DVec2> = relaxed.iter().map(|&[x, y]| DVec2::new(x, y)).collect();
        for &[x, y] in &normalized {
            let d = distance_to_ring(DVec2::new(x, y), &relaxed_pts);
            assert!(d <= draw_radius + 1e-9, "vertex ({x},{y}) missed by {d}");
        }
    }

    #[test]
    fn capture_recording_counts_and_per_hull_fields_on_a_mixed_set() {
        let captured_square = Hull {
            ring: vec![[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]],
            rings: 1.0,
            style: 0,
            trace_radius: 1.0,
            trace_side: TraceSide::Inside,
            draw_radius: 2.0,
            ensure_capture: false,
        };
        let outside_trivial = Hull {
            ring: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            rings: 1.0,
            style: 0,
            trace_radius: 5.0,
            trace_side: TraceSide::Outside,
            draw_radius: 1.0,
            ensure_capture: false,
        };
        let missed_kite = Hull {
            ring: kite_ring(20.0, 10.0, 2.0),
            rings: 1.0,
            style: 0,
            trace_radius: 1000.0,
            trace_side: TraceSide::Inside,
            draw_radius: 0.01,
            ensure_capture: false,
        };
        let circle = Hull {
            ring: vec![[2.0, 2.0]],
            rings: 1.0,
            style: 0,
            trace_radius: 5.0,
            trace_side: TraceSide::Inside,
            draw_radius: 1.0,
            ensure_capture: false,
        };

        let (_, _, _, captures) =
            build_records(&[captured_square, outside_trivial, missed_kite, circle]);
        assert_eq!(captures.len(), 4);
        assert!(
            captures[0].captured,
            "square: trace 1 well inside a 2-draw budget"
        );
        assert!(
            captures[1].captured,
            "outside trace is always trivially captured"
        );
        assert!(
            !captures[2].captured,
            "sharp kite, no ensure_capture: must miss"
        );
        assert!(captures[2].worst_miss > 0.0);
        assert_eq!(captures[2].relaxed_count, 0, "ensure_capture wasn't on");
        assert!(captures[3].captured, "K < 3 is always trivially captured");

        let summary = HullCaptureSummary::from_captures(&captures);
        assert_eq!(
            summary,
            HullCaptureSummary {
                captured: 3,
                total: 4,
            }
        );
    }

    // Predicted-path property tests: geometry built independently (plain
    // vector math), then checked against the CPU mirror at those points —
    // proving the drawn boundary really is the rolling-circle offset of
    // the core, not just internally self-consistent.

    /// Outward unit normal per edge of winding-normalized `ring` — the
    /// negation of `edge_inward_normals`.
    fn outward_normals(ring: &[[f64; 2]]) -> Vec<DVec2> {
        edge_inward_normals(ring).iter().map(|&n| -n).collect()
    }

    /// Interior points along each edge of `ring`, paired with that edge's
    /// outward unit normal — the anchors the parallel-edge offset predicts
    /// from.
    fn edge_sample_bases(ring: &[[f64; 2]]) -> Vec<(DVec2, DVec2)> {
        const FRACS: [f64; 3] = [0.25, 0.5, 0.75];
        let normals = outward_normals(ring);
        let n = ring.len();
        let mut bases = Vec::new();
        for i in 0..n {
            let a = DVec2::new(ring[i][0], ring[i][1]);
            let b = DVec2::new(ring[(i + 1) % n][0], ring[(i + 1) % n][1]);
            for &f in &FRACS {
                bases.push((a + (b - a) * f, normals[i]));
            }
        }
        bases
    }

    /// Sample directions across vertex `i`'s outward normal cone (between
    /// its two adjacent edges' outward normals) at the given `fracs` of
    /// the cone's span, paired with the vertex itself — the anchors the
    /// rounded-corner arc predicts from.
    fn vertex_sample_bases_at(ring: &[[f64; 2]], i: usize, fracs: &[f64]) -> Vec<(DVec2, DVec2)> {
        let normals = outward_normals(ring);
        let n = ring.len();
        let prev = normals[(i + n - 1) % n];
        let next = normals[i];
        let angle_prev = prev.y.atan2(prev.x);
        let mut angle_next = next.y.atan2(next.x);
        if angle_next < angle_prev {
            angle_next += std::f64::consts::TAU;
        }
        let vertex = DVec2::new(ring[i][0], ring[i][1]);
        fracs
            .iter()
            .map(|&f| {
                let angle = angle_prev + (angle_next - angle_prev) * f;
                (vertex, DVec2::new(angle.cos(), angle.sin()))
            })
            .collect()
    }

    /// `vertex_sample_bases_at` at five fracs spread across the whole cone
    /// — the default sweep for a single-primitive vertex arc (no other
    /// primitive's boundary to cross near the cone's tangent ends).
    fn vertex_sample_bases(ring: &[[f64; 2]], i: usize) -> Vec<(DVec2, DVec2)> {
        const FRACS: [f64; 5] = [0.1, 0.3, 0.5, 0.7, 0.9];
        vertex_sample_bases_at(ring, i, &FRACS)
    }

    /// Asserts `base + dir * r` sits on `ring`'s own rounded boundary (the
    /// mirror's raw edge distance equals `r`, strictly outside `ring`
    /// itself), and that scaling `r` in by `1e-3` reads inside while
    /// scaling it out reads outside.
    fn assert_predicted_boundary(base: DVec2, dir: DVec2, ring: &[[f64; 2]], r: f64) {
        let on_tol = 1e-6 * r;
        let p = base + dir * r;
        let (edge_dist, inside) = cpu_poly_eval(p, ring);
        assert!(!inside, "predicted boundary point {p:?} reads inside");
        assert!(
            (edge_dist - r).abs() < on_tol,
            "predicted boundary point {p:?}: edge_dist {edge_dist} != r {r}"
        );

        let inner = base + dir * (r * (1.0 - 1e-3));
        let outer = base + dir * (r * (1.0 + 1e-3));
        assert!(
            cpu_poly_depth(inner, ring, r).is_some_and(|d| d > 0.0),
            "inner probe {inner:?} not read as inside"
        );
        assert!(
            cpu_poly_depth(outer, ring, r).is_none(),
            "outer probe {outer:?} not read as outside"
        );
    }

    #[test]
    fn edge_offsets_lie_on_the_drawn_boundary() {
        // Square, uniform draw r, no trace: the core is the ring itself,
        // so the predicted parallel-edge offset is exactly r along each
        // edge's outward normal.
        let ring = vec![[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]];
        let r = 2.0;
        let hull = plain_hull(ring, r);
        let (anchor, points, records, _) = build_records(&[hull]);
        let record = records[0];
        let core: Vec<[f64; 2]> = points
            [record.offset as usize..(record.offset + record.count) as usize]
            .iter()
            .map(|&[x, y]| [x as f64 + anchor.x, y as f64 + anchor.y])
            .collect();

        for (base, normal) in edge_sample_bases(&core) {
            assert_predicted_boundary(base, normal, &core, r);
        }
    }

    #[test]
    fn vertex_arcs_lie_on_the_drawn_boundary() {
        let ring = vec![[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]];
        let r = 2.0;
        let hull = plain_hull(ring, r);
        let (anchor, points, records, _) = build_records(&[hull]);
        let record = records[0];
        let core: Vec<[f64; 2]> = points
            [record.offset as usize..(record.offset + record.count) as usize]
            .iter()
            .map(|&[x, y]| [x as f64 + anchor.x, y as f64 + anchor.y])
            .collect();

        for i in 0..core.len() {
            for (base, dir) in vertex_sample_bases(&core, i) {
                assert_predicted_boundary(base, dir, &core, r);
            }
        }
    }

    #[test]
    fn sharp_apex_recedes_from_the_boundary_without_ensure_capture() {
        // apex_deg 20 (half-angle 10deg): inradius ~1.37 comfortably
        // clears the level pen (1.0), so trace == draw hits no self-clamp
        // — the tip's own erode-then-dilate opening is what's on test.
        let ring = kite_ring(20.0, 10.0, 2.0);
        let pen = 1.0;
        let mut normalized = ring.clone();
        normalize_winding(&mut normalized);
        let normals = edge_inward_normals(&normalized);
        let centroid = ring_centroid(&normalized);
        let inradius = approx_inradius(&normalized, &normals, centroid);
        assert!(
            pen < inradius,
            "pen must clear the inradius self-clamp: inradius {inradius}"
        );

        let hull = Hull {
            ring: ring.clone(),
            rings: 1.0,
            style: 0,
            trace_radius: pen,
            trace_side: TraceSide::Inside,
            draw_radius: pen,
            ensure_capture: false,
        };
        let (anchor, points, records, captures) = build_records(&[hull]);
        assert!(
            !captures[0].captured,
            "sharp apex must miss without ensure_capture"
        );

        let record = records[0];
        let core: Vec<[f64; 2]> = points
            [record.offset as usize..(record.offset + record.count) as usize]
            .iter()
            .map(|&[x, y]| [x as f64 + anchor.x, y as f64 + anchor.y])
            .collect();

        // Independent miter-recession prediction: eroding the apex's
        // half-angle by `pen` pushes the sharp corner back to
        // pen / sin(half) along the bisector; dilating that corner by
        // `pen` (not restoring it — dilation rounds rather than un-erodes)
        // leaves the boundary short of the original apex by the
        // difference.
        let apex = DVec2::new(0.0, 0.0); // kite_ring's fixed apex vertex
        let half = (20.0f64 / 2.0).to_radians();
        let eroded_y = pen / half.sin();
        let expected_miss = eroded_y - pen;
        assert!(
            expected_miss > 1e-3 * pen,
            "recession too small to be a meaningful test: {expected_miss}"
        );

        let (edge_dist, inside) = cpu_poly_eval(apex, &core);
        assert!(!inside, "apex must not read inside the core");
        let miss = edge_dist - pen;
        let on_tol = 1e-6 * pen;
        assert!(
            (miss - expected_miss).abs() < on_tol,
            "apex miss {miss} != predicted miter recession {expected_miss}"
        );
        assert!(miss > 0.0, "apex must recede strictly");
        assert!(
            cpu_poly_depth(apex, &core, pen).is_none(),
            "apex must not be on the drawn boundary"
        );
    }

    #[test]
    fn ensure_capture_pull_point_arc_and_apex_lie_on_the_drawn_boundary() {
        let ring = kite_ring(20.0, 10.0, 2.0);
        let pen = 1.0;
        let hull = Hull {
            ring: ring.clone(),
            rings: 1.0,
            style: 0,
            trace_radius: pen,
            trace_side: TraceSide::Inside,
            draw_radius: pen,
            ensure_capture: true,
        };
        let (anchor, points, records, captures) = build_records(&[hull]);
        assert!(captures[0].captured, "ensure_capture must capture the apex");

        let record = records[0];
        let core: Vec<[f64; 2]> = points
            [record.offset as usize..(record.offset + record.count) as usize]
            .iter()
            .map(|&[x, y]| [x as f64 + anchor.x, y as f64 + anchor.y])
            .collect();

        // Independent reconstruction of ensure_captured_core's own pull
        // point for the apex, recomputed here rather than trusted: the
        // plain eroded core, the apex's nearest point on it, and the
        // point exactly `pen` back along that line.
        let mut normalized = ring.clone();
        normalize_winding(&mut normalized);
        let normals = edge_inward_normals(&normalized);
        let plain_core: Vec<DVec2> = erode_ring(&normalized, &normals, pen)
            .into_iter()
            .map(|[x, y]| DVec2::new(x, y))
            .collect();
        let apex = DVec2::new(0.0, 0.0);
        let nearest = nearest_point_on_ring(apex, &plain_core);
        let dist = apex.distance(nearest);
        assert!(dist > pen, "apex must be uncaptured by the plain core");
        let pull_point = apex + (nearest - apex) * (pen / dist);

        // (a) the apex itself lies on the drawn boundary: it is exactly
        // `pen` from its own pull point by construction.
        let on_tol = 1e-6 * pen;
        let (apex_edge_dist, apex_inside) = cpu_poly_eval(apex, &core);
        assert!(!apex_inside);
        assert!(
            (apex_edge_dist - pen).abs() < on_tol,
            "apex not on the drawn boundary: edge_dist {apex_edge_dist} want {pen}"
        );

        // (b) the pull point must survive into the relaxed core unmoved —
        // find it, then sample its rounded arc.
        let pull_idx = core
            .iter()
            .position(|&[x, y]| (x - pull_point.x).abs() < 1e-6 && (y - pull_point.y).abs() < 1e-6)
            .expect("the pull point must survive into the relaxed core");
        for (base, dir) in vertex_sample_bases(&core, pull_idx) {
            assert_predicted_boundary(base, dir, &core, pen);
        }
    }

    #[test]
    fn fence_and_draw_offsets_predict_the_final_min_depth_boundary() {
        // Big square (inradius 5), trace 1.0, draw 3.0: net edge offset
        // (draw - trace = 2.0) and net corner offset (draw -
        // trace*sqrt(2) = 1.5858, the 90-degree miter factor) differ, so
        // a budget between them (1.8) makes the fence bind along edges
        // and draw bind at corners of the very same hull.
        let ring = vec![[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]];
        let trace = 1.0;
        let draw = 3.0;
        const BUDGET: f64 = 1.8;
        let hull = Hull {
            ring: ring.clone(),
            rings: 1.0,
            style: 0,
            trace_radius: trace,
            trace_side: TraceSide::Inside,
            draw_radius: draw,
            ensure_capture: false,
        };
        // Placed so ring_ring_distance is exactly 2*BUDGET (nearest point
        // on the right edge — y=0 is within its span).
        let neighbour = plain_hull(vec![[5.0 + 2.0 * BUDGET, 0.0]], 0.0);

        let (anchor, points, records, _) = build_records(&[hull, neighbour]);
        let record = records[0];
        assert!(record.fence_count > 0, "close neighbour must fence");
        assert!((record.fence_radius as f64 - BUDGET).abs() < 1e-6);
        assert!((record.radius as f64 - draw).abs() < 1e-6);

        let core: Vec<[f64; 2]> = points
            [record.offset as usize..(record.offset + record.count) as usize]
            .iter()
            .map(|&[x, y]| [x as f64 + anchor.x, y as f64 + anchor.y])
            .collect();
        let fence: Vec<[f64; 2]> = points
            [record.fence_offset as usize..(record.fence_offset + record.fence_count) as usize]
            .iter()
            .map(|&[x, y]| [x as f64 + anchor.x, y as f64 + anchor.y])
            .collect();

        let on_tol = 1e-6 * draw;

        // Edges: BUDGET (1.8) < draw - trace (2.0), so the fence's own
        // offset is the smaller, binding one.
        for (base, normal) in edge_sample_bases(&fence) {
            let on = base + normal * BUDGET;
            let (edge_dist, inside) = cpu_poly_eval(on, &fence);
            assert!(!inside);
            assert!((edge_dist - BUDGET).abs() < on_tol);

            let inner = base + normal * (BUDGET * (1.0 - 1e-3));
            let outer = base + normal * (BUDGET * (1.0 + 1e-3));
            assert!(
                cpu_final_depth(inner, &core, draw, Some((&fence, BUDGET)))
                    .is_some_and(|d| d > 0.0),
                "edge inner probe {inner:?} must read inside the final boundary"
            );
            assert!(
                cpu_final_depth(outer, &core, draw, Some((&fence, BUDGET))).is_none(),
                "edge outer probe {outer:?} must read outside the final boundary"
            );
            assert!(
                cpu_poly_depth(outer, &core, draw).is_some(),
                "edge outer probe {outer:?}: draw alone would still cover it — fence is the actor"
            );
        }

        // Corners: draw - trace*sqrt(2) (1.5858) < BUDGET (1.8), so draw's
        // own rounding is the smaller, binding one near the corner's own
        // bisector. That comparison inverts near the cone's tangent ends
        // (it smoothly rejoins the edge case, where fence binds), so only
        // the bisector-centred band is sampled here — the tangent ends are
        // a real, expected crossover, not this test's concern.
        const CORNER_FRACS: [f64; 3] = [0.4, 0.5, 0.6];
        for i in 0..core.len() {
            for (base, dir) in vertex_sample_bases_at(&core, i, &CORNER_FRACS) {
                let on = base + dir * draw;
                let (edge_dist, inside) = cpu_poly_eval(on, &core);
                assert!(!inside);
                assert!((edge_dist - draw).abs() < on_tol);

                let inner = base + dir * (draw * (1.0 - 1e-3));
                let outer = base + dir * (draw * (1.0 + 1e-3));
                assert!(
                    cpu_final_depth(inner, &core, draw, Some((&fence, BUDGET)))
                        .is_some_and(|d| d > 0.0),
                    "corner inner probe {inner:?} must read inside the final boundary"
                );
                assert!(
                    cpu_final_depth(outer, &core, draw, Some((&fence, BUDGET))).is_none(),
                    "corner outer probe {outer:?} must read outside the final boundary"
                );
                assert!(
                    cpu_poly_depth(outer, &fence, BUDGET).is_some(),
                    "corner outer probe {outer:?}: the fence alone would still cover it — draw is the actor"
                );
            }
        }
    }
}

// Hull pass GPU tests — offscreen d-sampling against CPU-computed truth at
// sampled points (polygon centre, edge midpoint, corner). Own headless
// device (not `Engine::new_offscreen`) so these run the hull pipeline
// directly, without going through `Engine` at all.
#[cfg(test)]
mod offscreen_tests {
    use super::*;

    async fn test_device() -> (Device, wgpu::Queue) {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
            .unwrap();
        adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: None,
                required_features: wgpu::Features::IMMEDIATES,
                required_limits: wgpu::Limits {
                    max_immediate_size: super::super::TILE_TRANSFORM_IMMEDIATE_BYTES,
                    ..Default::default()
                },
                ..Default::default()
            })
            .await
            .unwrap()
    }

    /// Test render target's side, physical px. Multiple of 64 so
    /// `bytes_per_row` (`SIZE * 4`) is already 256-byte aligned, as
    /// `copy_texture_to_buffer` requires.
    const SIZE: u32 = 256;
    const HALF_PX: f64 = SIZE as f64 / 2.0;
    /// World units per px: the hull below (half-extent 4) sits comfortably
    /// inside the target with margin either side.
    const SCALE: f64 = 16.0;

    /// World point landing exactly on pixel (`col`,`row`)'s centre under
    /// `test_transform` — derived from the pixel grid rather than picked by
    /// eye, so the GPU readback and `cpu_sdf_d` evaluate the identical
    /// point (no half-pixel fuzz to fold into the tolerance).
    fn test_world_point(col: u32, row: u32) -> DVec2 {
        DVec2::new(
            (col as f64 + 0.5 - HALF_PX) / SCALE,
            (row as f64 + 0.5 - HALF_PX) / SCALE,
        )
    }

    /// World -> clip transform for the tests: uniform `SCALE`, world (0,0)
    /// at the target's centre. Exact inverse of `test_world_point`.
    fn test_transform() -> Mat4 {
        let s = (SCALE / HALF_PX) as f32;
        Mat4::from_cols(
            glam::Vec4::new(s, 0.0, 0.0, 0.0),
            glam::Vec4::new(0.0, -s, 0.0, 0.0),
            glam::Vec4::new(0.0, 0.0, 1.0, 0.0),
            glam::Vec4::new(0.0, 0.0, 0.0, 1.0),
        )
    }

    /// Mirrors `hull_sdf.wgsl`'s per-fragment SDF exactly for the r = 0 test
    /// hull below: `None` where the shader would `discard`, else the same
    /// `clamp(depth / strip_depth, 0, 1)`. Built on `cpu_poly_eval`, the
    /// shared mirror also used for the fence-clip CPU tests.
    fn cpu_sdf_d(p: DVec2, ring: &[[f64; 2]], strip_depth: f64) -> Option<f64> {
        let (edge_dist, inside) = cpu_poly_eval(p, ring);
        if !inside {
            return None;
        }
        Some((edge_dist / strip_depth).clamp(0.0, 1.0))
    }

    fn read_texel(data: &[u8], bytes_per_row: u32, col: u32, row: u32) -> [u8; 4] {
        let i = (row * bytes_per_row + col * 4) as usize;
        [data[i], data[i + 1], data[i + 2], data[i + 3]]
    }

    /// Renders `hull` alone through the hull pipeline into a fresh `SIZE` x
    /// `SIZE` target (cleared to transparent black) and reads it back:
    /// `(rgba bytes, bytes_per_row)`.
    async fn render_hull_offscreen(hull: &Hull) -> (Vec<u8>, u32) {
        let (device, queue) = test_device().await;

        let bgl = bind_group_layout(&device);
        let pipeline = build_pipeline(&device, &bgl);
        let (set, _anchor, _captures) = build_hull_set(&device, std::slice::from_ref(hull), &bgl);
        let set = set.expect("a real hull builds GPU resources");

        let quad_vertices: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let quad_indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
        let quad_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hull test unit quad vertices"),
            contents: bytemuck::cast_slice(&quad_vertices),
            usage: BufferUsages::VERTEX,
        });
        let quad_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hull test unit quad indices"),
            contents: bytemuck::cast_slice(&quad_indices),
            usage: BufferUsages::INDEX,
        });

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hull test target"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: STRENGTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());

        let bytes_per_row = SIZE * 4;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hull test readback"),
            size: (bytes_per_row * SIZE) as u64,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hull test pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, Some(&set.bind_group), &[]);
            pass.set_immediates(0, bytemuck::bytes_of(&test_transform()));
            pass.set_vertex_buffer(0, quad_vb.slice(..));
            pass.set_index_buffer(quad_ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..quad_indices.len() as u32, 0, 0..set.hull_count);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(SIZE),
                },
            },
            wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
        );
        let submission = queue.submit([encoder.finish()]);

        let (tx, rx) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| tx.send(res).unwrap());
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(std::time::Duration::from_secs(5)),
            })
            .unwrap();
        rx.recv().unwrap().unwrap();

        let data = readback.slice(..).get_mapped_range().unwrap().to_vec();
        readback.unmap();
        (data, bytes_per_row)
    }

    /// 8x8-world-unit square centred at the origin — small enough to sit
    /// entirely inside `SIZE`x`SIZE` at `SCALE` with margin either side.
    /// Draw radius 0: the D4 parity bar this test predates the radius
    /// plumbing, unaffected by it.
    fn test_square() -> Hull {
        Hull {
            ring: vec![[-4.0, -4.0], [4.0, -4.0], [4.0, 4.0], [-4.0, 4.0]],
            rings: 1.0,
            style: 0,
            trace_radius: 0.0,
            trace_side: TraceSide::Inside,
            draw_radius: 0.0,
            ensure_capture: false,
        }
    }

    #[test]
    fn sdf_d_matches_cpu_truth_at_sampled_points() {
        let hull = test_square();
        let mut ring = hull.ring.clone();
        normalize_winding(&mut ring);
        let ring_centre = ring_centroid(&ring);
        let normals = edge_inward_normals(&ring);
        let depth = strip_depth_from(
            max_extent(&ring),
            approx_inradius(&ring, &normals, ring_centre),
        );

        let (data, bytes_per_row) = pollster::block_on(render_hull_offscreen(&hull));

        // 8-bit quantisation (+/- 1 step) plus f32 rounding slack.
        const TOLERANCE: f32 = 2.5 / 255.0;
        let assert_d_at = |label: &str, col: u32, row: u32| {
            let p = test_world_point(col, row);
            let expected = cpu_sdf_d(p, &ring, depth).unwrap_or_else(|| {
                panic!("{label}: CPU truth says outside, test point wasn't meant to be")
            });
            let texel = read_texel(&data, bytes_per_row, col, row);
            let got = texel[1] as f32 / 255.0;
            assert!(
                (got - expected as f32).abs() < TOLERANCE,
                "{label}: got G={got} ({}), want {expected}",
                texel[1]
            );
            expected
        };

        // Centroid: strip depth (~2.26) sits well under the inradius (4),
        // so d saturates at 1 exactly.
        let centroid_d = assert_d_at("centroid", 127, 127);
        assert!(
            (centroid_d - 1.0).abs() < 1e-9,
            "sanity: centroid saturates"
        );

        // Edge midpoint, just inside — a small, non-saturated d.
        let edge_d = assert_d_at("edge midpoint", 128, 183);
        assert!(
            edge_d > 0.0 && edge_d < 0.5,
            "sanity: {edge_d} reads as 'just inside'"
        );

        // Corner-adjacent, on the bisector: asserts the SDF path's true
        // segment distance, not an approximation.
        assert_d_at("corner-adjacent", 176, 176);

        // Outside: discarded, so the clear colour survives untouched.
        let outside = test_world_point(224, 128);
        assert!(
            cpu_sdf_d(outside, &ring, depth).is_none(),
            "sanity: sample point is actually outside the hull"
        );
        let texel = read_texel(&data, bytes_per_row, 224, 128);
        assert_eq!(
            texel,
            [0, 0, 0, 0],
            "outside fragment must be discarded, not written"
        );
    }

    #[test]
    fn build_hull_set_empty_is_none_multi_hull_count_matches() {
        let (device, _queue) = pollster::block_on(test_device());
        let bgl = bind_group_layout(&device);

        let (empty, anchor, empty_captures) = build_hull_set(&device, &[], &bgl);
        assert!(empty.is_none());
        assert_eq!(anchor, DVec2::ZERO);
        assert!(empty_captures.is_empty());

        let hulls = vec![
            Hull {
                ring: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                rings: 1.0,
                style: 0,
                trace_radius: 0.0,
                trace_side: TraceSide::Inside,
                draw_radius: 0.0,
                ensure_capture: false,
            },
            Hull {
                ring: vec![[5.0, 5.0], [6.0, 5.0], [6.0, 6.0], [5.0, 6.0]],
                rings: 2.0,
                style: 1,
                trace_radius: 0.0,
                trace_side: TraceSide::Inside,
                draw_radius: 0.0,
                ensure_capture: false,
            },
        ];
        let (set, _anchor, captures) = build_hull_set(&device, &hulls, &bgl);
        assert_eq!(set.unwrap().hull_count, 2);
        assert_eq!(captures.len(), 2);
    }
}
