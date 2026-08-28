//! Hull fill: each hull's trace path resolved to flat GPU stroke pieces,
//! plus the pass that fills them per pixel as the deepest piece.
//!
//! `RetainedHulls` keeps that per-hull work across pushes, keyed by a
//! hull's own content: an unchanged hull is never re-tessellated, and the
//! shared anchor-relative reference only moves by translating what's
//! already built.

use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;

use bytemuck::Zeroable;
use glam::DVec2;
use wgpu::util::DeviceExt;
use wgpu::{
    Buffer, BufferUsages, ColorTargetState, Device, FragmentState, PipelineLayoutDescriptor,
    RenderPipeline, RenderPipelineDescriptor, ShaderModuleDescriptor, ShaderSource, VertexState,
};

use crate::camera::{world_units_per_metre, world_y_to_lat};

use super::hull_outline::{
    HullFit, OutlineElement, Piece, outline, stroke_pieces, trace_and_brush,
};
use super::hull_path::trace_path;
use super::hulls::{Hull, HullAlign, bake_rings_q, centroid};
use super::strength_field::STRENGTH_FORMAT;

/// Piece kinds, mirroring `hull_fill.wgsl`'s own constants.
const PIECE_POLY: u32 = 0;
const PIECE_CAPSULE: u32 = 1;

/// Outline element kinds, mirroring `hull_fill.wgsl`'s own constants.
const ELEM_SEG: u32 = 0;
const ELEM_ARC: u32 = 1;

/// One point of a moved polygon as the shader reads it: anchor-relative
/// position plus the radius the brush strokes it at. Flat scalars, matching
/// `hull_fill.wgsl`'s `FillPoint` byte-for-byte.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct FillPoint {
    x: f32,
    y: f32,
    r: f32,
}

/// One convex stroke piece of a hull's ink: `PIECE_POLY` indexes `offset`/
/// `count` points in the shared buffer (each with its own radius);
/// `PIECE_CAPSULE` strokes segment `a`-`b` with a radius per end (`a == b`
/// is a disc). Flat scalars, matching `hull_fill.wgsl`'s `FillPiece` layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct FillPiece {
    kind: u32,
    offset: u32,
    count: u32,
    ra: f32,
    rb: f32,
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
}

/// One stretch of a hull's assembled outline: `ELEM_SEG` runs straight
/// `a`-`b`; `ELEM_ARC` sweeps `start`-`end` radians (CCW) around `centre` at
/// `radius` (`ax`/`ay` hold the centre, `bx`/`by` unused). Flat scalars,
/// matching `hull_fill.wgsl`'s `FillElement` layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct FillElement {
    kind: u32,
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
    radius: f32,
    start: f32,
    end: f32,
}

/// Per-hull fill record: `piece_offset`/`piece_count` index this hull's run
/// in the piece buffer; `outline_offset`/`outline_count` its run in the
/// outline element buffer; `bbox_min`/`bbox_max` (anchor-relative) place the
/// instanced quad; `strip_depth`/`rings_q`/`style` bake the curve/wire
/// values the fragment reads. Flat scalars, same reason as `FillPiece`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct FillRecord {
    piece_offset: u32,
    piece_count: u32,
    outline_offset: u32,
    outline_count: u32,
    strip_depth: f32,
    rings_q: f32,
    style: f32,
    bbox_min_x: f32,
    bbox_min_y: f32,
    bbox_max_x: f32,
    bbox_max_y: f32,
}

/// One hull set's GPU-resident fill resources: the flat anchor-relative
/// point buffer, the piece buffer, the outline element buffer and one
/// `FillRecord` per hull, bound as `bind_group_layout` expects.
pub(super) struct HullFillSet {
    // Held only so the wgpu resources outlive `bind_group`'s use each frame —
    // never read directly (`render::mod`'s offscreen-target texture/view
    // pairing follows the same belt-and-braces convention).
    #[allow(dead_code)]
    point_buffer: Buffer,
    #[allow(dead_code)]
    piece_buffer: Buffer,
    #[allow(dead_code)]
    element_buffer: Buffer,
    #[allow(dead_code)]
    record_buffer: Buffer,
    pub bind_group: wgpu::BindGroup,
    pub hull_count: u32,
}

/// CPU mirror of `hull_fill.wgsl`'s `poly_depth`: how deep `p` sits inside a
/// moved polygon's interior — nearest-edge distance plus the stroke radius
/// interpolated to that edge's nearest point; negative outside the run.
/// Even-odd crossings decide inside, so the run may be non-convex.
#[cfg(test)]
fn poly_depth(p: DVec2, run: &[FillPoint]) -> f64 {
    let n = run.len();
    let at = |i: usize| DVec2::new(run[i].x as f64, run[i].y as f64);
    let mut best = f64::INFINITY;
    let mut radius = 0.0;
    let mut inside = false;
    for i in 0..n {
        let j = (i + 1) % n;
        let (a, b) = (at(i), at(j));
        let ab = b - a;
        let len_sq = ab.dot(ab);
        let t = if len_sq > 0.0 {
            ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dist = p.distance(a + ab * t);
        if dist < best {
            best = dist;
            radius = run[i].r as f64 + (run[j].r as f64 - run[i].r as f64) * t;
        }
        if (a.y > p.y) != (b.y > p.y) {
            let x = a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x);
            if x > p.x {
                inside = !inside;
            }
        }
    }
    if inside { best + radius } else { -best }
}

/// Grows the box `min`/`max` to hold the disc of radius `r` at `p`.
fn grow(min: &mut DVec2, max: &mut DVec2, p: DVec2, r: f64) {
    *min = min.min(p - DVec2::splat(r));
    *max = max.max(p + DVec2::splat(r));
}

/// `elements` (world coordinates, from `hull_outline::OutlineLoop`) as
/// anchor-relative `FillElement`s — one hull's run in the outline buffer.
fn flatten_outline(elements: &[OutlineElement], anchor: DVec2) -> Vec<FillElement> {
    elements
        .iter()
        .map(|e| match *e {
            OutlineElement::Seg { a, b } => FillElement {
                kind: ELEM_SEG,
                ax: (a[0] - anchor.x) as f32,
                ay: (a[1] - anchor.y) as f32,
                bx: (b[0] - anchor.x) as f32,
                by: (b[1] - anchor.y) as f32,
                radius: 0.0,
                start: 0.0,
                end: 0.0,
            },
            OutlineElement::Arc {
                centre,
                radius,
                start,
                end,
            } => FillElement {
                kind: ELEM_ARC,
                ax: (centre[0] - anchor.x) as f32,
                ay: (centre[1] - anchor.y) as f32,
                bx: 0.0,
                by: 0.0,
                radius: radius as f32,
                start: start as f32,
                end: end as f32,
            },
        })
        .collect()
}

/// Unsigned distance from `p` to segment `a`-`b`; to `a` for a degenerate one.
/// CPU mirror of `hull_fill.wgsl`'s `segment_distance`.
fn segment_distance(p: DVec2, a: DVec2, b: DVec2) -> f64 {
    let ab = b - a;
    let len_sq = ab.dot(ab);
    let t = if len_sq > 0.0 {
        ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    p.distance(a + ab * t)
}

/// Unsigned distance from `p` to the arc `start`-`end` radians (CCW) of
/// `centre`/`radius`: on-ring distance to the sweep, or to the nearer
/// endpoint outside it.
fn arc_distance(p: DVec2, centre: DVec2, radius: f64, start: f64, end: f64) -> f64 {
    let from_centre = p - centre;
    let angle = from_centre.y.atan2(from_centre.x);
    if (angle - start).rem_euclid(TAU) <= end - start {
        (from_centre.length() - radius).abs()
    } else {
        let a = centre + DVec2::new(start.cos(), start.sin()) * radius;
        let b = centre + DVec2::new(end.cos(), end.sin()) * radius;
        p.distance(a).min(p.distance(b))
    }
}

/// Unsigned distance from `p` to one outline element.
fn element_distance(p: DVec2, element: &FillElement) -> f64 {
    if element.kind == ELEM_SEG {
        segment_distance(
            p,
            DVec2::new(element.ax as f64, element.ay as f64),
            DVec2::new(element.bx as f64, element.by as f64),
        )
    } else {
        arc_distance(
            p,
            DVec2::new(element.ax as f64, element.ay as f64),
            element.radius as f64,
            element.start as f64,
            element.end as f64,
        )
    }
}

/// Distance from `p` to a hull's assembled outline — the nearest element.
/// The fill's depth measure: 0 on the outline itself.
fn outline_distance(p: DVec2, elements: &[FillElement]) -> f64 {
    elements
        .iter()
        .map(|e| element_distance(p, e))
        .fold(f64::INFINITY, f64::min)
}

/// Pure CPU-side fill build: per-hull trace path, fit-resolved stroke pieces
/// (`hull_outline::stroke_pieces`) for coverage and the same path's assembled
/// outline (`hull_outline::outline`) for depth — one `Stroke::build`
/// resolution feeding both, so they cannot disagree. Returns the flat
/// point/piece/element/record arrays a caller uploads verbatim — one hull at
/// a time from `RetainedHulls`, or a whole set at once from `build_fill_set`.
/// `anchor` matches the hull pass's own so both fills place identically.
fn build_records(
    hulls: &[Hull],
    anchor: DVec2,
) -> (
    Vec<FillPoint>,
    Vec<FillPiece>,
    Vec<FillElement>,
    Vec<FillRecord>,
) {
    let mut points: Vec<FillPoint> = Vec::new();
    let mut pieces: Vec<FillPiece> = Vec::new();
    let mut elements: Vec<FillElement> = Vec::new();
    let mut records: Vec<FillRecord> = Vec::with_capacity(hulls.len());
    let local = |p: DVec2, r: f64| FillPoint {
        x: (p.x - anchor.x) as f32,
        y: (p.y - anchor.y) as f32,
        r: r as f32,
    };

    for hull in hulls {
        let (trace, brush) = trace_and_brush(hull);
        let path = trace_path(&hull.ring, trace);

        let piece_offset = pieces.len() as u32;
        let mut min = DVec2::splat(f64::INFINITY);
        let mut max = DVec2::splat(f64::NEG_INFINITY);

        for piece in stroke_pieces(&path, brush, hull.fit) {
            match piece {
                Piece::Poly { pts, radii } => {
                    let offset = points.len() as u32;
                    for (&p, &r) in pts.iter().zip(&radii) {
                        points.push(local(p, r));
                        grow(&mut min, &mut max, p, r);
                    }
                    pieces.push(FillPiece {
                        kind: PIECE_POLY,
                        offset,
                        count: pts.len() as u32,
                        ra: 0.0,
                        rb: 0.0,
                        ax: 0.0,
                        ay: 0.0,
                        bx: 0.0,
                        by: 0.0,
                    });
                }
                Piece::Seg { a, b, ra, rb } => {
                    let (pa, pb) = (local(a, ra), local(b, rb));
                    pieces.push(FillPiece {
                        kind: PIECE_CAPSULE,
                        offset: 0,
                        count: 0,
                        ra: ra as f32,
                        rb: rb as f32,
                        ax: pa.x,
                        ay: pa.y,
                        bx: pb.x,
                        by: pb.y,
                    });
                    grow(&mut min, &mut max, a, ra);
                    grow(&mut min, &mut max, b, rb);
                }
            }
        }

        // A hull with no pieces at all (an empty ring) gets a collapsed quad:
        // nothing to place, and an infinite box would interpolate to NaN.
        if min.x > max.x {
            min = anchor;
            max = anchor;
        }
        let (bbox_min, bbox_max) = (local(min, 0.0), local(max, 0.0));

        // Same path, brush and fit as the pieces above — the outline can
        // never disagree with the ink it bounds.
        let outline_offset = elements.len() as u32;
        elements.extend(flatten_outline(
            &outline(&path, brush, hull.fit).elements,
            anchor,
        ));
        let outline_count = elements.len() as u32 - outline_offset;
        let hull_elements = &elements[outline_offset as usize..elements.len()];

        // Lower bound on the ink's deepest point: outline distance sampled at
        // the moved polygon's own points and their centroid. Never the true
        // inradius, so the gradient can saturate a touch early. Samples must
        // be anchor-relative — the elements already are.
        let strip_depth = if path.is_empty() {
            0.0
        } else {
            let at = |p: [f64; 2]| DVec2::new(p[0] - anchor.x, p[1] - anchor.y);
            let sum = path.iter().fold(DVec2::ZERO, |acc, p| acc + at(p.pos));
            let centroid = sum / path.len() as f64;
            path.iter()
                .map(|p| outline_distance(at(p.pos), hull_elements))
                .fold(outline_distance(centroid, hull_elements), f64::max)
        };

        records.push(FillRecord {
            piece_offset,
            piece_count: pieces.len() as u32 - piece_offset,
            outline_offset,
            outline_count,
            strip_depth: strip_depth as f32,
            rings_q: bake_rings_q(hull.rings),
            style: hull.style as f32 / 255.0,
            bbox_min_x: bbox_min.x,
            bbox_min_y: bbox_min.y,
            bbox_max_x: bbox_max.x,
            bbox_max_y: bbox_max.y,
        });
    }

    (points, pieces, elements, records)
}

/// Bind group layout for the fill pass's four storage buffers: point list
/// and piece list (fragment-only, for the per-piece coverage loop), the
/// outline element list (fragment-only, for the depth loop) and the per-hull
/// record list (vertex needs it for bbox placement, fragment for the rest).
/// All read-only.
pub(super) fn bind_group_layout(device: &Device) -> wgpu::BindGroupLayout {
    let read_only_storage = wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: true },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let entry = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: read_only_storage,
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Hull Fill Bind Group Layout"),
        entries: &[
            entry(0, wgpu::ShaderStages::FRAGMENT),
            entry(1, wgpu::ShaderStages::FRAGMENT),
            entry(2, wgpu::ShaderStages::VERTEX_FRAGMENT),
            entry(3, wgpu::ShaderStages::FRAGMENT),
        ],
    })
}

/// Real ground distance (metres) the retained set's reference rebases past.
/// f32 keeps about 24 bits of mantissa, so its relative precision is
/// 2^-24 ≈ 6e-8: applied to a value representing this many metres, the
/// worst rounding error is 1000.0 * 6e-8 ≈ 0.06mm — invisible at any zoom
/// this engine draws, so nothing is gained by rebasing any sooner.
const HULL_REBASE_DISTANCE_M: f64 = 1_000.0;

/// `HULL_REBASE_DISTANCE_M` converted to world units at `reference`'s own
/// latitude — Web Mercator's scale isn't uniform, so the same ground
/// distance spans more world units near the poles than at the equator;
/// converting locally keeps the threshold meaning the same real distance
/// wherever the reference sits.
fn rebase_threshold(reference: DVec2) -> f64 {
    HULL_REBASE_DISTANCE_M * world_units_per_metre(world_y_to_lat(reference.y))
}

/// Bit-exact content key for one `Hull`: every field, floats compared by
/// bit pattern rather than numeric equality. Blind to how a hull's shape
/// gets built — only what's in `Hull` itself decides whether retained
/// geometry can be reused.
#[derive(Clone, PartialEq, Eq, Hash)]
struct HullKey {
    ring: Vec<(u64, u64)>,
    rings: u32,
    style: u8,
    brush: u64,
    align: u8,
    fit: u8,
    spread: u64,
}

impl From<&Hull> for HullKey {
    fn from(hull: &Hull) -> Self {
        HullKey {
            ring: hull
                .ring
                .iter()
                .map(|&[x, y]| (x.to_bits(), y.to_bits()))
                .collect(),
            rings: hull.rings.to_bits(),
            style: hull.style,
            brush: hull.brush.to_bits(),
            align: match hull.align {
                HullAlign::Inside => 0,
                HullAlign::Centre => 1,
                HullAlign::Outside => 2,
            },
            fit: match hull.fit {
                HullFit::Adjusting => 0,
                HullFit::Consistent => 1,
            },
            spread: hull.spread.to_bits(),
        }
    }
}

/// One retained hull's tessellated fill geometry, anchor-relative to
/// `RetainedHulls`'s current reference, built as if it were the set's only
/// hull (`build_records`'s own offsets already start at 0 for a one-hull
/// call) — `RetainedHulls::flatten` bumps them on the way into the shared
/// arrays. `build_id` only matters to tests: it steps whenever this entry
/// is tessellated, so reuse across a push is checkable directly.
#[derive(Clone)]
struct CachedHull {
    points: Vec<FillPoint>,
    pieces: Vec<FillPiece>,
    elements: Vec<FillElement>,
    record: FillRecord,
    #[cfg(test)]
    build_id: u64,
}

/// Shifts one cached hull's stored anchor-relative geometry by `delta` — a
/// rebase's own operation, recomputing nothing about the hull's actual
/// shape. `PIECE_POLY` carries no coordinates of its own (its ends live in
/// the shared point list, already shifted); only `PIECE_CAPSULE`'s explicit
/// ends move, and an arc's `start`/`end` angles are unaffected by a
/// translation of its centre.
fn translate(cached: &mut CachedHull, delta: DVec2) {
    let (dx, dy) = (delta.x as f32, delta.y as f32);
    for point in &mut cached.points {
        point.x += dx;
        point.y += dy;
    }
    for piece in &mut cached.pieces {
        if piece.kind == PIECE_CAPSULE {
            piece.ax += dx;
            piece.ay += dy;
            piece.bx += dx;
            piece.by += dy;
        }
    }
    for element in &mut cached.elements {
        element.ax += dx;
        element.ay += dy;
        if element.kind == ELEM_SEG {
            element.bx += dx;
            element.by += dy;
        }
    }
    cached.record.bbox_min_x += dx;
    cached.record.bbox_min_y += dy;
    cached.record.bbox_max_x += dx;
    cached.record.bbox_max_y += dy;
}

/// Per-hull fill geometry retained across `Engine::set_hulls` pushes, keyed
/// by `HullKey`: an unchanged hull's outline/stroke work is never redone,
/// and the shared reference only moves — by translating what's already
/// built, never by re-tessellating it — once incoming content has actually
/// travelled past `HULL_REBASE_DISTANCE_M`.
pub(super) struct RetainedHulls {
    reference: Option<DVec2>,
    cache: HashMap<HullKey, CachedHull>,
    #[cfg(test)]
    next_build_id: u64,
}

impl RetainedHulls {
    pub(super) fn new() -> Self {
        Self {
            reference: None,
            cache: HashMap::new(),
            #[cfg(test)]
            next_build_id: 0,
        }
    }

    /// The reference every retained hull's geometry sits relative to —
    /// `DVec2::ZERO` before the first non-empty push, matching the fill
    /// pass's own "meaningless while nothing is built" convention.
    pub(super) fn reference(&self) -> DVec2 {
        self.reference.unwrap_or(DVec2::ZERO)
    }

    /// Updates the retained set for `hulls` and returns this push's fill GPU
    /// resources — `None` for an empty set, which also drops every retained
    /// entry (the reference itself is left as-is; nothing costs anything by
    /// keeping it warm for whenever hulls return).
    pub(super) fn push(
        &mut self,
        device: &Device,
        hulls: &[Hull],
        bind_group_layout: &wgpu::BindGroupLayout,
    ) -> Option<HullFillSet> {
        if hulls.is_empty() {
            self.cache.clear();
            return None;
        }

        let keys = self.reconcile(hulls);
        let (points, pieces, elements, records) = self.flatten(&keys);
        Some(upload_fill_set(
            device,
            points,
            pieces,
            elements,
            records,
            bind_group_layout,
        ))
    }

    /// The cache-bookkeeping half of `push`, without the GPU upload: evicts
    /// departed content, rebases (and translates) if warranted, tessellates
    /// arrivals, and hands back this push's keys in `hulls`' own order —
    /// split out so tests can exercise retention/rebase without a `Device`.
    fn reconcile(&mut self, hulls: &[Hull]) -> Vec<HullKey> {
        let keys: Vec<HullKey> = hulls.iter().map(HullKey::from).collect();
        self.evict_departed(&keys);
        self.rebase_if_past_threshold(hulls);
        self.tessellate_arrivals(hulls, &keys);
        keys
    }

    /// Drops every cached entry whose key isn't in `keys` — a hull that left
    /// the set, or one whose content changed (a new key, so its old entry
    /// reads as departed even though it's "the same" hull to whatever
    /// assigned it; this cache only ever sees content, never identity).
    fn evict_departed(&mut self, keys: &[HullKey]) {
        let live: HashSet<&HullKey> = keys.iter().collect();
        self.cache.retain(|key, _| live.contains(key));
    }

    /// First non-empty push: adopts `hulls`' own centroid outright, nothing
    /// to translate yet. Afterwards: rebases — translating every retained
    /// entry by the delta — only once `hulls`' centroid has drifted past
    /// `rebase_threshold` from the current reference; otherwise the
    /// reference doesn't move at all.
    fn rebase_if_past_threshold(&mut self, hulls: &[Hull]) {
        let candidate = centroid(hulls);
        let Some(current) = self.reference else {
            self.reference = Some(candidate);
            return;
        };
        if candidate.distance(current) > rebase_threshold(current) {
            let delta = current - candidate;
            for cached in self.cache.values_mut() {
                translate(cached, delta);
            }
            self.reference = Some(candidate);
        }
    }

    /// Tessellates exactly the incoming hulls whose content key isn't
    /// already cached — one whose entry survived `evict_departed` is left
    /// untouched here, never rebuilt.
    fn tessellate_arrivals(&mut self, hulls: &[Hull], keys: &[HullKey]) {
        let reference = self.reference();
        for (hull, key) in hulls.iter().zip(keys) {
            if self.cache.contains_key(key) {
                continue;
            }
            let (points, pieces, elements, records) =
                build_records(std::slice::from_ref(hull), reference);
            #[cfg(test)]
            {
                self.next_build_id += 1;
            }
            self.cache.insert(
                key.clone(),
                CachedHull {
                    points,
                    pieces,
                    elements,
                    record: records[0],
                    #[cfg(test)]
                    build_id: self.next_build_id,
                },
            );
        }
    }

    /// Concatenates the live cache, in `keys`' order (the fill pass's own
    /// z-order), into one flat set ready for `upload_fill_set`. Every cached
    /// hull's arrays were built as if it were alone, so appending bumps its
    /// piece/outline offsets to where its run actually lands.
    fn flatten(
        &self,
        keys: &[HullKey],
    ) -> (
        Vec<FillPoint>,
        Vec<FillPiece>,
        Vec<FillElement>,
        Vec<FillRecord>,
    ) {
        let mut points = Vec::new();
        let mut pieces = Vec::new();
        let mut elements = Vec::new();
        let mut records = Vec::with_capacity(keys.len());

        for key in keys {
            let cached = &self.cache[key];
            let point_base = points.len() as u32;
            let piece_offset = pieces.len() as u32;
            let outline_offset = elements.len() as u32;

            points.extend_from_slice(&cached.points);
            pieces.extend(cached.pieces.iter().map(|&piece| {
                if piece.kind == PIECE_POLY {
                    FillPiece {
                        offset: piece.offset + point_base,
                        ..piece
                    }
                } else {
                    piece
                }
            }));
            elements.extend_from_slice(&cached.elements);

            let mut record = cached.record;
            record.piece_offset = piece_offset;
            record.outline_offset = outline_offset;
            records.push(record);
        }

        (points, pieces, elements, records)
    }
}

/// Uploads pre-assembled per-hull fill arrays to fresh GPU storage buffers
/// and builds the bind group — the shared tail both a from-scratch build
/// (`build_fill_set`, a GPU-test tool) and `RetainedHulls::push`'s own
/// per-push reassembly end in.
fn upload_fill_set(
    device: &Device,
    mut points: Vec<FillPoint>,
    mut pieces: Vec<FillPiece>,
    mut elements: Vec<FillElement>,
    records: Vec<FillRecord>,
    bind_group_layout: &wgpu::BindGroupLayout,
) -> HullFillSet {
    let hull_count = records.len() as u32;
    // A set of nothing but capsules has no polygon points, a set of empty
    // rings no pieces or outline elements — none can be a zero-sized buffer,
    // so pad with one element the records never index.
    if points.is_empty() {
        points.push(FillPoint::zeroed());
    }
    if pieces.is_empty() {
        pieces.push(FillPiece::zeroed());
    }
    if elements.is_empty() {
        elements.push(FillElement::zeroed());
    }

    let point_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Hull Fill Point Storage Buffer"),
        contents: bytemuck::cast_slice(&points),
        usage: BufferUsages::STORAGE,
    });
    let piece_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Hull Fill Piece Storage Buffer"),
        contents: bytemuck::cast_slice(&pieces),
        usage: BufferUsages::STORAGE,
    });
    let element_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Hull Fill Outline Element Storage Buffer"),
        contents: bytemuck::cast_slice(&elements),
        usage: BufferUsages::STORAGE,
    });
    let record_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Hull Fill Record Storage Buffer"),
        contents: bytemuck::cast_slice(&records),
        usage: BufferUsages::STORAGE,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Hull Fill Bind Group"),
        layout: bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: point_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: piece_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: record_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: element_buffer.as_entire_binding(),
            },
        ],
    });

    HullFillSet {
        point_buffer,
        piece_buffer,
        element_buffer,
        record_buffer,
        bind_group,
        hull_count,
    }
}

/// Builds `hulls`' fill GPU resources from scratch, anchor-relative to
/// `anchor` — a from-scratch reference build for the GPU-level tests below;
/// `RetainedHulls::push` is the production path, reassembling retained
/// per-hull geometry instead of rebuilding it every time. `None` for an
/// empty set.
#[cfg(test)]
pub(super) fn build_fill_set(
    device: &Device,
    hulls: &[Hull],
    anchor: DVec2,
    bind_group_layout: &wgpu::BindGroupLayout,
) -> Option<HullFillSet> {
    if hulls.is_empty() {
        return None;
    }
    let (points, pieces, elements, records) = build_records(hulls, anchor);
    Some(upload_fill_set(
        device,
        points,
        pieces,
        elements,
        records,
        bind_group_layout,
    ))
}

/// Builds the fill pass's render pipeline: draws into the strength field's
/// target with the same write mask, blend and instanced unit quad every hull
/// draw uses — everything downstream (ramp, rings, border) reads the same
/// channels.
pub(super) fn build_pipeline(
    device: &Device,
    bind_group_layout: &wgpu::BindGroupLayout,
) -> RenderPipeline {
    let shader = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("Hull Fill Shader"),
        source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!("hull_fill.wgsl"))),
    });

    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Hull Fill Pipeline"),
        layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Hull Fill Pipeline Layout"),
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

/// CPU mirror of `hull_fill.wgsl`'s per-piece depth, read straight off the
/// flattened pieces: positive inside that piece's stroke, 0 on its boundary.
/// The interior run's own `poly_depth`; the capsule's the uneven-capsule
/// form, which covers even radii and the degenerate disc alike.
#[cfg(test)]
fn piece_depth(p: DVec2, piece: &FillPiece, points: &[FillPoint]) -> f64 {
    let (ra, rb) = (piece.ra as f64, piece.rb as f64);
    if piece.kind == PIECE_POLY {
        let start = piece.offset as usize;
        return poly_depth(p, &points[start..start + piece.count as usize]);
    }

    let seg_dist = |p: DVec2, a: DVec2, b: DVec2| {
        let ab = b - a;
        let len_sq = ab.dot(ab);
        if len_sq <= 0.0 {
            return p.distance(a);
        }
        p.distance(a + ab * ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0))
    };
    let (a, b) = (
        DVec2::new(piece.ax as f64, piece.ay as f64),
        DVec2::new(piece.bx as f64, piece.by as f64),
    );
    let d = b - a;
    let len = d.length();
    let drop = ra - rb;
    if len <= drop.abs() {
        return if ra >= rb {
            ra - p.distance(a)
        } else {
            rb - p.distance(b)
        };
    }
    if drop == 0.0 {
        return ra - seg_dist(p, a, b);
    }
    let along = d / len;
    let lean = drop / len;
    let spread = (1.0 - lean * lean).sqrt();
    let from_a = p - a;
    let reach = from_a.dot(along);
    if reach <= ra * lean {
        return ra - from_a.length();
    }
    if reach >= len + rb * lean {
        return rb - p.distance(b);
    }
    ra - (reach * lean + from_a.perp_dot(along).abs() * spread)
}

/// CPU mirror of `fs_main`'s union: the deepest of `record`'s own pieces at
/// `p`. At or below 0 the hull does not cover `p`.
#[cfg(test)]
fn hull_depth(p: DVec2, record: &FillRecord, pieces: &[FillPiece], points: &[FillPoint]) -> f64 {
    let start = record.piece_offset as usize;
    pieces[start..start + record.piece_count as usize]
        .iter()
        .map(|piece| piece_depth(p, piece, points))
        .fold(f64::NEG_INFINITY, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::hull_outline::HullFit;
    use crate::render::hulls::HullAlign;

    fn square_ring(half_side: f64) -> Vec<[f64; 2]> {
        vec![
            [-half_side, -half_side],
            [half_side, -half_side],
            [half_side, half_side],
            [-half_side, half_side],
        ]
    }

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

    fn regular_ring(k: usize, radius: f64) -> Vec<[f64; 2]> {
        (0..k)
            .map(|i| {
                let angle = std::f64::consts::TAU * (i as f64 / k as f64);
                [radius * angle.cos(), radius * angle.sin()]
            })
            .collect()
    }

    /// The demo's LOBE shape: the convex hull of a `body` circle and a tip
    /// `reach` out along +y — a fat body with one thin protruding lobe.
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

    /// A regular `k`-gon squashed to `width` x `length` — a convex sliver
    /// whose every point is stopped by the middle, at the local half-width.
    fn sliver_ring(k: usize, width: f64, length: f64) -> Vec<[f64; 2]> {
        (0..k)
            .map(|i| {
                let angle = std::f64::consts::TAU * (i as f64 / k as f64);
                [0.5 * width * angle.cos(), 0.5 * length * angle.sin()]
            })
            .collect()
    }

    /// The shapes the piece-resolution sweep runs over: a square, a long
    /// rectangle, kites from blunt to sharp, and two regular polygons.
    fn sweep_rings() -> Vec<Vec<[f64; 2]>> {
        vec![
            square_ring(5.0),
            vec![[0.0, 0.0], [30.0, 0.0], [30.0, 4.0], [0.0, 4.0]],
            kite_ring(20.0, 10.0, 2.0),
            kite_ring(120.0, 6.0, 9.0),
            regular_ring(6, 5.0),
            regular_ring(24, 5.0),
        ]
    }

    /// The demo's Fits row, at its own ground scale: MIXED (a spike and a
    /// blunt corner on one ring), LOBE (a fat body with one thin lobe),
    /// HEXAGON (nothing pinches), SLIVER (a long thin kite, squashed flat at
    /// this brush).
    fn fits_rings() -> Vec<(&'static str, Vec<[f64; 2]>)> {
        vec![
            ("mixed", kite_ring(10.0, 150.0, 2.3)),
            ("lobe", lobe_ring(60.0, 250.0, 6)),
            ("hexagon", regular_ring(6, 80.0)),
            ("sliver", kite_ring(8.0, 100.0, 15.0)),
        ]
    }

    /// The Fits row's own dials: inside alignment at a brush whose radius is
    /// the offset, spread plain.
    const FITS_TRACE: f64 = 10.0;
    const FITS_HALF: f64 = 10.0;
    const FITS_DRAW: f64 = 1.0;

    /// `hull` with the dials the harness writes per hull.
    fn dialled(hull: &Hull, fit: HullFit, spread: f64) -> Hull {
        Hull {
            fit,
            spread,
            ..hull.clone()
        }
    }

    /// A hull at inside alignment with a brush of radius `half` (so its
    /// trace offset is `half` too), at the adjusting fit and the plain
    /// spread.
    fn hull_with(ring: Vec<[f64; 2]>, half: f64) -> Hull {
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

    fn pt(p: [f64; 2]) -> DVec2 {
        DVec2::new(p[0], p[1])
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

    /// The ink of a one-hull build, sampled on a `STEPS`-square grid over the
    /// hull's own bbox: how many cells it covers, how many separate runs
    /// those cells form (4-neighbour), and the furthest any covered cell sits
    /// outside `ring`.
    const STEPS: usize = 96;
    fn ink_survey(hull: &Hull, fit: HullFit, spread: f64) -> (usize, usize, f64) {
        let ring = &hull.ring;
        let (points, pieces, _elements, records) =
            build_records(&[dialled(hull, fit, spread)], DVec2::ZERO);
        let record = records[0];
        let (min, max) = (
            DVec2::new(record.bbox_min_x as f64, record.bbox_min_y as f64),
            DVec2::new(record.bbox_max_x as f64, record.bbox_max_y as f64),
        );

        let mut covered = vec![false; STEPS * STEPS];
        let mut worst = f64::NEG_INFINITY;
        let mut count = 0usize;
        for row in 0..STEPS {
            for col in 0..STEPS {
                let f = |k: usize| (k as f64 + 0.5) / STEPS as f64;
                let p = DVec2::new(
                    min.x + (max.x - min.x) * f(col),
                    min.y + (max.y - min.y) * f(row),
                );
                if hull_depth(p, &record, &pieces, &points) > 0.0 {
                    covered[row * STEPS + col] = true;
                    count += 1;
                    worst = worst.max(outside_ring(p, ring));
                }
            }
        }

        // Flood-fill the covered cells: one run means one connected shape.
        let mut seen = vec![false; STEPS * STEPS];
        let mut runs = 0usize;
        for start in 0..STEPS * STEPS {
            if !covered[start] || seen[start] {
                continue;
            }
            runs += 1;
            let mut stack = vec![start];
            seen[start] = true;
            while let Some(cell) = stack.pop() {
                let (row, col) = (cell / STEPS, cell % STEPS);
                let mut visit = |r: usize, c: usize| {
                    let next = r * STEPS + c;
                    if covered[next] && !seen[next] {
                        seen[next] = true;
                        stack.push(next);
                    }
                };
                if row > 0 {
                    visit(row - 1, col);
                }
                if row + 1 < STEPS {
                    visit(row + 1, col);
                }
                if col > 0 {
                    visit(row, col - 1);
                }
                if col + 1 < STEPS {
                    visit(row, col + 1);
                }
            }
        }
        (count, runs, worst)
    }

    #[test]
    fn fill_layouts_are_pinned() {
        assert_eq!(size_of::<FillPoint>(), 12, "x/y (8B) + r (4B)");
        assert_eq!(std::mem::offset_of!(FillPoint, x), 0);
        assert_eq!(std::mem::offset_of!(FillPoint, y), 4);
        assert_eq!(std::mem::offset_of!(FillPoint, r), 8);

        assert_eq!(
            size_of::<FillPiece>(),
            36,
            "kind+offset+count (12B) + ra/rb (8B) + a/b (16B)"
        );
        assert_eq!(std::mem::offset_of!(FillPiece, kind), 0);
        assert_eq!(std::mem::offset_of!(FillPiece, offset), 4);
        assert_eq!(std::mem::offset_of!(FillPiece, count), 8);
        assert_eq!(std::mem::offset_of!(FillPiece, ra), 12);
        assert_eq!(std::mem::offset_of!(FillPiece, rb), 16);
        assert_eq!(std::mem::offset_of!(FillPiece, ax), 20);
        assert_eq!(std::mem::offset_of!(FillPiece, by), 32);

        assert_eq!(
            size_of::<FillElement>(),
            32,
            "kind (4B) + a/b (16B) + radius+start+end (12B)"
        );
        assert_eq!(std::mem::offset_of!(FillElement, kind), 0);
        assert_eq!(std::mem::offset_of!(FillElement, ax), 4);
        assert_eq!(std::mem::offset_of!(FillElement, ay), 8);
        assert_eq!(std::mem::offset_of!(FillElement, bx), 12);
        assert_eq!(std::mem::offset_of!(FillElement, by), 16);
        assert_eq!(std::mem::offset_of!(FillElement, radius), 20);
        assert_eq!(std::mem::offset_of!(FillElement, start), 24);
        assert_eq!(std::mem::offset_of!(FillElement, end), 28);

        assert_eq!(
            size_of::<FillRecord>(),
            44,
            "piece+outline offset/count (16B) + strip_depth+rings_q+style (12B) + bbox (16B)"
        );
        assert_eq!(std::mem::offset_of!(FillRecord, piece_offset), 0);
        assert_eq!(std::mem::offset_of!(FillRecord, piece_count), 4);
        assert_eq!(std::mem::offset_of!(FillRecord, outline_offset), 8);
        assert_eq!(std::mem::offset_of!(FillRecord, outline_count), 12);
        assert_eq!(std::mem::offset_of!(FillRecord, strip_depth), 16);
        assert_eq!(std::mem::offset_of!(FillRecord, rings_q), 20);
        assert_eq!(std::mem::offset_of!(FillRecord, style), 24);
        assert_eq!(std::mem::offset_of!(FillRecord, bbox_min_x), 28);
        assert_eq!(std::mem::offset_of!(FillRecord, bbox_max_y), 40);
    }

    #[test]
    fn a_consistent_brush_strokes_its_own_radius_everywhere() {
        // One radius everywhere is the consistent fit's whole rule: every
        // polygon point and every capsule end carries the brush untouched.
        // The fit ignores what fits, so the trace offset (always the brush's
        // own radius, inside alignment) can't affect the outcome.
        for ring in sweep_rings() {
            for &half in &[2.0, 1.0, 0.5, 6.0] {
                let hull = hull_with(ring.clone(), half);
                let (points, pieces, _elements, records) =
                    build_records(&[dialled(&hull, HullFit::Consistent, 1.0)], DVec2::ZERO);
                let what = format!("ring {ring:?} brush {half}");
                assert!(records[0].piece_count > 0, "{what}: no pieces");
                for point in &points {
                    assert_eq!(point.r, half as f32, "{what}: {point:?}");
                }
                for piece in pieces.iter().filter(|p| p.kind == PIECE_CAPSULE) {
                    assert_eq!((piece.ra, piece.rb), (half as f32, half as f32), "{what}");
                }
            }
        }
    }

    #[test]
    fn an_adjusting_brush_shrinks_to_what_fits_and_no_further() {
        // The brush keeps its own radius wherever that much fits and shrinks
        // to the fitted circle where it does not — never the other way
        // round. Inside alignment ties the trace offset to the brush, so the
        // fitted circle can never exceed it.
        const TOL: f32 = 1e-4; // f32 round-trip slack at these magnitudes.
        for ring in sweep_rings() {
            for &half in &[1.0, 2.0, 3.0, 7.5] {
                let fit = HullFit::Adjusting;
                let hull = hull_with(ring.clone(), half);
                let (points, pieces, _elements, _) =
                    build_records(&[dialled(&hull, fit, 1.0)], DVec2::ZERO);
                let path = trace_path(&ring, half);
                let what = format!("ring {ring:?} brush {half}");

                for (point, at) in points.iter().zip(&path) {
                    let want = at.fitted.min(half) as f32;
                    assert!(
                        (point.r - want).abs() <= TOL,
                        "{what}: {point:?}, want {want}"
                    );
                }
                for piece in pieces.iter().filter(|p| p.kind == PIECE_CAPSULE) {
                    for (x, y, r) in [
                        (piece.ax, piece.ay, piece.ra),
                        (piece.bx, piece.by, piece.rb),
                    ] {
                        let at = path
                            .iter()
                            .find(|q| pt(q.pos).distance(DVec2::new(x as f64, y as f64)) <= 1e-4)
                            .unwrap_or_else(|| panic!("{what}: capsule end off the path"));
                        let want = at.fitted.min(half) as f32;
                        assert!(
                            (r - want).abs() <= TOL,
                            "{what}: end radius {r}, want {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_spread_margin_rides_flat_over_thick_and_thin_alike() {
        // Spread excess is a margin, not a scale: the rim it adds beyond the
        // fitted circle is the same at the lobe's fat body as at the tip of
        // its thin tail, where only a quarter of the brush fits.
        const SPREAD: f64 = 1.05;
        let ring = lobe_ring(60.0, 250.0, 6);
        let path = trace_path(&ring, FITS_TRACE);
        let hull = hull_with(ring, FITS_HALF);
        let fit = HullFit::Adjusting;
        let (points, _, _, _) = build_records(&[dialled(&hull, fit, SPREAD)], DVec2::ZERO);

        let margin = (SPREAD - 1.0) * FITS_HALF;
        let (mut fat, mut thin) = (0usize, 0usize);
        for (point, at) in points.iter().zip(&path) {
            let rim = point.r as f64 - at.fitted.min(FITS_HALF);
            assert!((rim - margin).abs() < 1e-4, "rim {rim}, want {margin}");
            if at.fitted > 0.5 * FITS_HALF {
                fat += 1;
            } else {
                thin += 1;
            }
        }
        assert!(
            fat > 0 && thin > 0,
            "both ends of the lobe must be measured"
        );
    }

    #[test]
    fn a_zero_dial_hull_fills_its_bare_ring() {
        // No trace and no brush leaves the ring's own points at radius 0 and
        // no ink around them — the depth is the ring's own inward distance,
        // saturating at the centre.
        let ring = square_ring(5.0);
        let bare = hull_with(ring, 0.0);
        let (points, pieces, _elements, records) =
            build_records(&[dialled(&bare, HullFit::Consistent, 1.0)], DVec2::ZERO);
        assert_eq!(pieces.len(), 1, "a brush with no width strokes no capsules");
        assert_eq!(pieces[0].kind, PIECE_POLY);
        assert_eq!(pieces[0].count, 4);
        assert_eq!(records[0].strip_depth, 5.0, "the inradius is the strip");

        let record = &records[0];
        assert!((hull_depth(DVec2::ZERO, record, &pieces, &points) - 5.0).abs() < 1e-6);
        assert!(hull_depth(DVec2::new(4.0, 0.0), record, &pieces, &points) > 0.0);
        assert!(hull_depth(DVec2::new(5.5, 0.0), record, &pieces, &points) < 0.0);
    }

    #[test]
    fn a_centred_brush_straddles_the_ring() {
        // Centre alignment leaves the path on the ring itself, with nothing
        // fitted inside it to shrink to: the brush straddles the wall, half
        // its width either side, and the spread margin pushes the outer edge
        // further out without moving the line.
        let ring = regular_ring(6, 80.0);
        let half = 10.0;
        for (spread, reach) in [(1.0, 10.0), (1.5, 15.0)] {
            for fit in [HullFit::Consistent, HullFit::Adjusting] {
                let hull = Hull {
                    align: HullAlign::Centre,
                    ..hull_with(ring.clone(), half)
                };
                let (points, pieces, _elements, records) =
                    build_records(&[dialled(&hull, fit, spread)], DVec2::ZERO);
                let record = records[0];
                let what = format!("spread {spread} fit {fit:?}");

                for &v in &ring {
                    let depth = hull_depth(pt(v), &record, &pieces, &points);
                    assert!(
                        (depth - reach).abs() < 1e-4,
                        "{what}: ring point {v:?} carries {depth} of ink, want {reach}"
                    );
                }
                for k in 0..6 {
                    let angle = std::f64::consts::TAU * (k as f64 + 0.5) / 6.0;
                    let dir = DVec2::new(angle.cos(), angle.sin());
                    let wall = dir * 80.0 * (std::f64::consts::PI / 6.0).cos();
                    let at = |out: f64| hull_depth(wall + dir * out, &record, &pieces, &points);
                    assert!(at(reach - 0.01) > 0.0, "{what}: short of its reach");
                    assert!(at(reach + 0.01) < 0.0, "{what}: past its reach");
                }
            }
        }
    }

    #[test]
    fn the_three_alignments_place_the_ink_against_the_ring() {
        // At spread 1.0 the ink lands against the ring three ways: inside
        // puts its outer edge on the wall, centre straddles it half a width
        // either side, outside reaches a full width past it.
        let ring = regular_ring(6, 80.0);
        let half = 10.0;
        let fit = HullFit::Adjusting;

        let cases = [
            ("inside", hull_with(ring.clone(), half), 0.0),
            (
                "centre",
                Hull {
                    align: HullAlign::Centre,
                    ..hull_with(ring.clone(), half)
                },
                half,
            ),
            (
                "outside",
                Hull {
                    align: HullAlign::Outside,
                    ..hull_with(ring.clone(), half)
                },
                2.0 * half,
            ),
        ];

        for (align, hull, reach) in cases {
            let (points, pieces, _elements, records) =
                build_records(&[dialled(&hull, fit, 1.0)], DVec2::ZERO);
            let record = records[0];
            for k in 0..6 {
                let angle = std::f64::consts::TAU * (k as f64 + 0.5) / 6.0;
                let dir = DVec2::new(angle.cos(), angle.sin());
                let wall = dir * 80.0 * (std::f64::consts::PI / 6.0).cos();
                let at = |out: f64| hull_depth(wall + dir * out, &record, &pieces, &points);
                assert!(
                    at(reach - 0.01) > 0.0,
                    "{align}: ink stops short of {reach}"
                );
                assert!(at(reach + 0.01) < 0.0, "{align}: ink runs past {reach}");
                assert!(at(-0.01) > 0.0, "{align}: the wall itself must be inked");
            }
        }
    }

    #[test]
    fn a_point_ring_fills_the_disc_its_dials_ask_for() {
        // K = 1: no inside to fit, so the brush alone defines the shape —
        // one degenerate capsule, depth `half` at the point itself, under
        // either fit.
        for fit in [HullFit::Consistent, HullFit::Adjusting] {
            let hull = hull_with(vec![[2.0, 3.0]], 1.5);
            let (points, pieces, _elements, records) =
                build_records(&[dialled(&hull, fit, 1.0)], DVec2::ZERO);
            assert_eq!(pieces.len(), 1);
            assert_eq!(pieces[0].kind, PIECE_CAPSULE);
            assert_eq!(records[0].strip_depth, 1.5);

            let centre = DVec2::new(2.0, 3.0);
            let record = &records[0];
            assert!((hull_depth(centre, record, &pieces, &points) - 1.5).abs() < 1e-6);
            assert!(hull_depth(centre + DVec2::new(1.6, 0.0), record, &pieces, &points) < 0.0);
        }
    }

    #[test]
    fn an_outside_alignment_dilates_the_ring_by_the_brush() {
        // Outside moves no points: the ring stays the path and the brush
        // pushes the ink out as dilation instead, both fits alike.
        let ring = square_ring(5.0);
        let half = 2.0;
        for fit in [HullFit::Consistent, HullFit::Adjusting] {
            let hull = Hull {
                align: HullAlign::Outside,
                ..hull_with(ring.clone(), half)
            };
            let (points, pieces, _elements, records) =
                build_records(&[dialled(&hull, fit, 1.0)], DVec2::ZERO);
            let record = records[0];
            let reach = 2.0 * half;
            let at = |out: f64| hull_depth(DVec2::new(5.0 + out, 0.0), &record, &pieces, &points);
            assert!(at(reach - 0.01) > 0.0, "{fit:?}: short of the dilation");
            assert!(at(reach + 0.01) < 0.0, "{fit:?}: past the dilation");
        }
    }

    #[test]
    fn the_bbox_holds_every_piece_of_the_stroke() {
        // The instanced quad only covers what the bbox says, so anything the
        // fill draws must sit inside it: sample the box's own border and
        // assert the hull reads as outside all the way round.
        for ring in sweep_rings() {
            for &half in &[1.0, 4.0, 2.5] {
                for &spread in &[1.0, 1.4] {
                    let hull = hull_with(ring.clone(), half);
                    let fit = HullFit::Adjusting;
                    let (points, pieces, _elements, records) =
                        build_records(&[dialled(&hull, fit, spread)], DVec2::ZERO);
                    let r = records[0];
                    let (min, max) = (
                        DVec2::new(r.bbox_min_x as f64, r.bbox_min_y as f64),
                        DVec2::new(r.bbox_max_x as f64, r.bbox_max_y as f64),
                    );
                    assert!(min.x < max.x && min.y < max.y, "ring {ring:?}: empty bbox");
                    for k in 0..=20 {
                        let f = k as f64 / 20.0;
                        for p in [
                            DVec2::new(min.x + (max.x - min.x) * f, min.y),
                            DVec2::new(min.x + (max.x - min.x) * f, max.y),
                            DVec2::new(min.x, min.y + (max.y - min.y) * f),
                            DVec2::new(max.x, min.y + (max.y - min.y) * f),
                        ] {
                            let depth = hull_depth(p, &r, &pieces, &points);
                            assert!(
                                depth <= 1e-6,
                                "ring {ring:?} brush {half} spread {spread}: {p:?} \
                                 reads {depth} deep on the bbox border"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn every_ring_carries_a_positive_strip_depth() {
        for ring in sweep_rings() {
            for &half in &[1.0, 1.5, 2.0] {
                for fit in [HullFit::Consistent, HullFit::Adjusting] {
                    let hull = hull_with(ring.clone(), half);
                    let (_, _, _elements, records) =
                        build_records(&[dialled(&hull, fit, 1.0)], DVec2::ZERO);
                    assert!(
                        records[0].strip_depth > 0.0,
                        "ring {ring:?} brush {half} fit {fit:?}: no strip depth"
                    );
                }
            }
        }
    }

    #[test]
    fn strip_depth_is_translation_invariant() {
        // The same shape far from the origin, anchored at itself as in
        // production, must bake the same strip depth: every baked quantity is
        // anchor-relative, so a world offset can never reach one. Guards the
        // frame mismatch where strip-depth samples were measured in world
        // coordinates against anchor-relative elements — invisible at the
        // origin (anchor ~ 0), orders of magnitude off anywhere real.
        let offset = [1000.0, 700.0];
        for ring in sweep_rings() {
            for fit in [HullFit::Consistent, HullFit::Adjusting] {
                let hull = dialled(&hull_with(ring.clone(), 2.0), fit, 1.0);
                let moved_ring: Vec<[f64; 2]> = ring
                    .iter()
                    .map(|p| [p[0] + offset[0], p[1] + offset[1]])
                    .collect();
                let moved = Hull {
                    ring: moved_ring,
                    ..hull.clone()
                };
                let (_, _, _, records) = build_records(&[hull], centroid_of(&ring));
                let (_, _, _, moved_records) =
                    build_records(&[moved], centroid_of_offset(&ring, offset));
                let (home, away) = (records[0].strip_depth, moved_records[0].strip_depth);
                assert!(
                    (home - away).abs() <= 1e-5 * home.max(away),
                    "ring {ring:?} fit {fit:?}: strip depth {home} at the origin, \
                     {away} translated"
                );
            }
        }
    }

    /// Ring centroid, the anchor `set_hulls` builds relative to.
    fn centroid_of(ring: &[[f64; 2]]) -> DVec2 {
        let sum = ring
            .iter()
            .fold(DVec2::ZERO, |acc, &[x, y]| acc + DVec2::new(x, y));
        sum / ring.len() as f64
    }

    /// `centroid_of` for a ring translated by `offset`.
    fn centroid_of_offset(ring: &[[f64; 2]], offset: [f64; 2]) -> DVec2 {
        centroid_of(ring) + DVec2::new(offset[0], offset[1])
    }

    #[test]
    fn a_second_hulls_pieces_and_points_follow_the_first() {
        let hulls: Vec<Hull> = [
            hull_with(square_ring(5.0), 2.0),
            hull_with(kite_ring(20.0, 10.0, 2.0), 2.0),
        ]
        .iter()
        .map(|h| dialled(h, HullFit::Consistent, 1.0))
        .collect();
        let (_, pieces, _elements, records) = build_records(&hulls, DVec2::ZERO);
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].piece_offset, 0);
        assert_eq!(
            records[1].piece_offset, records[0].piece_count,
            "the second hull's run starts where the first's ends"
        );
        assert_eq!(
            (records[1].piece_offset + records[1].piece_count) as usize,
            pieces.len()
        );
    }

    /// The radii one hull's stroked edges carry, in piece order.
    fn edge_radii(record: &FillRecord, pieces: &[FillPiece]) -> Vec<f32> {
        let start = record.piece_offset as usize;
        pieces[start..start + record.piece_count as usize]
            .iter()
            .filter(|p| p.kind == PIECE_CAPSULE)
            .flat_map(|p| [p.ra, p.rb])
            .collect()
    }

    #[test]
    fn each_hull_in_a_set_strokes_at_its_own_fit() {
        // One set, two fits: the consistent hull keeps the brush's own
        // radius all the way round, the adjusting one shrinks to what fits
        // at each of its corners — trace * sin(60deg) on this hexagon.
        let half = 10.0;
        let base = hull_with(regular_ring(6, 80.0), half);
        let hulls = vec![
            dialled(&base, HullFit::Consistent, 1.0),
            dialled(&base, HullFit::Adjusting, 1.0),
        ];
        let (_, pieces, _elements, records) = build_records(&hulls, DVec2::ZERO);

        let fitted = (half * (std::f64::consts::PI / 3.0).sin()) as f32;
        assert!(fitted < half as f32, "the fits must be distinguishable");
        for radius in edge_radii(&records[0], &pieces) {
            assert!((radius - half as f32).abs() < 1e-4, "consistent: {radius}");
        }
        for radius in edge_radii(&records[1], &pieces) {
            assert!((radius - fitted).abs() < 1e-4, "adjusting: {radius}");
        }
    }

    #[test]
    fn each_hull_in_a_set_strokes_at_its_own_spread() {
        // Same fit, two spreads: the second hull's ink carries the flat
        // margin the first has none of.
        let half = 10.0;
        let spread = 1.5;
        let base = hull_with(regular_ring(6, 80.0), half);
        let hulls = vec![
            dialled(&base, HullFit::Adjusting, 1.0),
            dialled(&base, HullFit::Adjusting, spread),
        ];
        let (_, pieces, _elements, records) = build_records(&hulls, DVec2::ZERO);

        let fitted = half * (std::f64::consts::PI / 3.0).sin();
        let margin = (spread - 1.0) * half;
        for radius in edge_radii(&records[0], &pieces) {
            assert!(
                (radius as f64 - fitted).abs() < 1e-4,
                "plain spread: {radius}"
            );
        }
        for radius in edge_radii(&records[1], &pieces) {
            assert!(
                (radius as f64 - (fitted + margin)).abs() < 1e-4,
                "margin spread: {radius}"
            );
        }
    }

    #[test]
    fn the_mixed_shape_inks_one_connected_body_inside_its_ring() {
        let (_, ring) = fits_rings().into_iter().next().unwrap();
        let hull = hull_with(ring.clone(), FITS_HALF);
        let fit = HullFit::Adjusting;
        let (covered, runs, worst) = ink_survey(&hull, fit, FITS_DRAW);

        assert!(covered > 200, "only {covered} cells inked");
        assert_eq!(runs, 1, "the ink must be one shape");
        assert!(worst <= 1e-9, "ink sits {worst} outside the ring");
    }

    #[test]
    fn the_lobes_tail_tapers_with_its_fit_instead_of_sticking_out() {
        // The tail's point slides down the lobe and strokes at what fits
        // there — the lobe's half angle is asin(60/250), so the tip fits
        // trace * sin(that) = 2.4, a quarter of the brush the body carries.
        // Guards against a full-width tail sausage.
        let ring = lobe_ring(60.0, 250.0, 6);
        let path = trace_path(&ring, FITS_TRACE);
        let tip = path
            .iter()
            .copied()
            .max_by(|a, b| a.pos[1].total_cmp(&b.pos[1]))
            .unwrap();
        let want_fit = FITS_TRACE * (60.0f64 / 250.0).asin().sin();
        assert!((tip.fitted - want_fit).abs() < 1e-9, "{tip:?}");

        let fit = HullFit::Adjusting;
        let hull = hull_with(ring.clone(), FITS_HALF);
        let (points, pieces, _elements, records) =
            build_records(&[dialled(&hull, fit, FITS_DRAW)], DVec2::ZERO);
        let record = records[0];

        // The ink stops short of the ring's own point, by the trace it slid
        // back less the brush it strokes there.
        let short = FITS_TRACE - want_fit;
        let depth_at_tip = hull_depth(DVec2::new(0.0, 250.0), &record, &pieces, &points);
        assert!(
            (depth_at_tip + short).abs() < 1e-4,
            "the ink ends {} short of the point, want {short}",
            -depth_at_tip
        );

        // Nothing on the tail strokes near the body's own brush: no stick.
        let tail_max = pieces
            .iter()
            .filter(|p| p.kind == PIECE_CAPSULE)
            .flat_map(|p| [(p.ay, p.ra), (p.by, p.rb)])
            .filter(|&(y, _)| y as f64 > 100.0)
            .map(|(_, r)| r as f64)
            .fold(0.0, f64::max);
        assert!(
            (tail_max - want_fit).abs() < 1e-4,
            "the tail strokes {tail_max}, want {want_fit}"
        );
        assert!(tail_max < 0.3 * FITS_HALF, "the tail still carries a stick");

        let (_, runs, worst) = ink_survey(&hull, fit, FITS_DRAW);
        assert_eq!(runs, 1, "the tail must stay joined to the body");
        assert!(worst <= 1e-9, "ink sits {worst} outside the ring");
    }

    #[test]
    fn the_hexagon_inks_a_clean_rounded_inset_of_itself() {
        // Nothing pinches: every point takes the full trace and fits
        // trace * sin(60deg), under the brush's own radius, so the adjusting
        // brush strokes each at exactly what fits — the flats land on the
        // ring and the corners round off inside it.
        let ring = regular_ring(6, 80.0);
        let path = trace_path(&ring, FITS_TRACE);
        let want_fit = FITS_TRACE * (std::f64::consts::PI / 3.0).sin();
        for point in &path {
            assert!((point.fitted - want_fit).abs() < 1e-9, "{point:?}");
        }

        let fit = HullFit::Adjusting;
        let hull = hull_with(ring.clone(), FITS_HALF);
        let (points, pieces, _elements, records) =
            build_records(&[dialled(&hull, fit, FITS_DRAW)], DVec2::ZERO);
        let record = records[0];
        assert_eq!(
            pieces.iter().filter(|p| p.kind == PIECE_CAPSULE).count(),
            6,
            "every edge strokes"
        );

        for k in 0..6 {
            let angle = std::f64::consts::TAU * (k as f64 + 0.5) / 6.0;
            let dir = DVec2::new(angle.cos(), angle.sin());
            let wall = dir * 80.0 * (std::f64::consts::PI / 6.0).cos();
            let at = |out: f64| hull_depth(wall + dir * out, &record, &pieces, &points);
            assert!(at(-0.01) > 0.0, "the ink must reach the wall");
            assert!(at(0.01) < 0.0, "the ink must not pass the wall");
        }
        // The corners keep their rounding: the ring's own vertex is missed.
        assert!(hull_depth(pt(ring[0]), &record, &pieces, &points) < 0.0);

        let (_, runs, worst) = ink_survey(&hull, fit, FITS_DRAW);
        assert_eq!(runs, 1);
        assert!(worst <= 1e-9, "ink sits {worst} outside the ring");
    }

    #[test]
    fn the_sliver_still_draws_something() {
        // A shape the brush barely fits anywhere: whatever it strokes, the
        // hull is never empty.
        let ring = kite_ring(8.0, 100.0, 15.0);
        let fit = HullFit::Adjusting;
        let hull = hull_with(ring.clone(), FITS_HALF);
        let (points, pieces, _elements, records) =
            build_records(&[dialled(&hull, fit, FITS_DRAW)], DVec2::ZERO);
        assert!(records[0].piece_count > 0, "the sliver built no pieces");
        assert!(records[0].strip_depth > 0.0, "the sliver has no depth");

        let path = trace_path(&ring, FITS_TRACE);
        let deepest = path
            .iter()
            .copied()
            .max_by(|a, b| a.fitted.total_cmp(&b.fitted))
            .unwrap();
        assert!(
            hull_depth(pt(deepest.pos), &records[0], &pieces, &points) > 0.0,
            "nothing inked at the deepest point"
        );

        let (covered, _, worst) = ink_survey(&hull, fit, FITS_DRAW);
        assert!(covered > 0, "the sliver drew nothing");
        assert!(worst <= 1e-9, "ink sits {worst} outside the ring");
    }

    #[test]
    fn a_level_consistent_brush_puts_the_hexagons_edges_on_its_ring() {
        // The consistent fit's own round trip: the brush keeps its radius,
        // so the ink's straight edges land on the ring give or take the
        // trace's own corner share (trace * (1 - sin(60deg))) — the overrun
        // this fit accepts.
        let ring = regular_ring(6, 80.0);
        let hull = hull_with(ring.clone(), FITS_HALF);
        let (points, pieces, _elements, records) =
            build_records(&[dialled(&hull, HullFit::Consistent, 1.0)], DVec2::ZERO);
        let record = records[0];
        let overrun = FITS_TRACE * (1.0 - (std::f64::consts::PI / 3.0).sin());

        for k in 0..6 {
            let angle = std::f64::consts::TAU * (k as f64 + 0.5) / 6.0;
            let dir = DVec2::new(angle.cos(), angle.sin());
            let wall = dir * 80.0 * (std::f64::consts::PI / 6.0).cos();
            assert!(
                hull_depth(wall, &record, &pieces, &points) > 0.0,
                "the ink must reach the ring"
            );
            assert!(
                hull_depth(wall + dir * (overrun + 1e-6), &record, &pieces, &points) < 0.0,
                "the ink runs further than the corner share {overrun}"
            );
        }
    }

    #[test]
    fn inside_fit_ink_never_leaves_the_data_ring() {
        // Inside alignment (offset by the brush's radius) at the adjusting
        // fit, spread at or under 1, on a ring with an inside: the brush is
        // never wider than the circle that fits where it strokes, and a
        // fitting circle inside a convex ring cannot poke out of it — so
        // disjoint rings can never grow crossing hulls.
        let mut rings: Vec<Vec<[f64; 2]>> = fits_rings().into_iter().map(|(_, r)| r).collect();
        rings.extend(sweep_rings());
        rings.push(sliver_ring(12, 12.0, 200.0));

        for ring in &rings {
            for &half in &[1.0, 5.0, 10.0, 40.0] {
                for &spread in &[0.5, 0.95, 1.0] {
                    // Inside alignment: the offset is the brush's own radius.
                    let hull = hull_with(ring.clone(), half);
                    let fit = HullFit::Adjusting;
                    let (covered, _, worst) = ink_survey(&hull, fit, spread);
                    let what = format!("ring {ring:?} brush {half} spread {spread}");
                    // Below spread 1 the margin is free to eat a brush that
                    // barely fits; at the plain spread there is always ink.
                    assert!(covered > 0 || spread < 1.0, "{what}: the hull drew nothing");
                    assert!(worst <= 1e-9, "{what}: ink sits {worst} outside the ring");
                }
            }
        }
    }

    /// A dense, deterministically wobbly convex ring: `k` points around a
    /// circle of `radius`, perturbed by a small low-frequency sum of sines —
    /// the in-app shape class that first exposed the piece-seam bug.
    fn jittery_ring(k: usize, radius: f64, amplitude: f64) -> Vec<[f64; 2]> {
        // Convexity of a polar curve needs r^2 + 2r'^2 - r*r'' >= 0; for
        // r = R(1 + a*sin(n*theta)) the tightest term is ~1 - a*n^2, so each
        // frequency's amplitude is kept well under 1/n^2.
        (0..k)
            .map(|i| {
                let theta = std::f64::consts::TAU * (i as f64 / k as f64);
                let wobble = 1.0
                    + amplitude * (3.0 * theta).sin()
                    + 0.5 * amplitude * (5.0 * theta + 0.7).sin();
                let r = radius * wobble;
                [r * theta.cos(), r * theta.sin()]
            })
            .collect()
    }

    /// `pts` is convex and wound consistently: every turn at a vertex has the
    /// same sign as its neighbours.
    fn assert_convex(pts: &[[f64; 2]], what: &str) {
        let n = pts.len();
        let turn = |i: usize| -> f64 {
            let (a, b, c) = (pt(pts[i]), pt(pts[(i + 1) % n]), pt(pts[(i + 2) % n]));
            (b - a).perp_dot(c - b)
        };
        let sign = turn(0).signum();
        for i in 0..n {
            assert_eq!(
                turn(i).signum(),
                sign,
                "{what}: vertex {i} turns the wrong way"
            );
        }
    }

    /// The shapes step 5's property tests sweep over: a sharp kite, a
    /// hexagon nothing pinches, and the dense jittery ring.
    fn nasty_shapes() -> Vec<(&'static str, Vec<[f64; 2]>)> {
        vec![
            ("kite", kite_ring(20.0, 10.0, 2.0)),
            ("hexagon", regular_ring(6, 80.0)),
            ("jittery64", jittery_ring(64, 50.0, 0.02)),
        ]
    }

    #[test]
    fn the_jittery_ring_fixture_is_actually_convex() {
        assert_convex(&jittery_ring(64, 50.0, 0.02), "jittery64");
    }

    /// `outline_distance` is 1-Lipschitz (it's a true distance field), so no
    /// two adjacent covered grid samples may disagree by more than the
    /// spacing between them — a seam would fail this instantly.
    #[test]
    fn depth_is_continuous_across_every_covered_sample() {
        const STEPS: usize = 80;
        const TOL: f64 = 1e-3; // f32 round-trip slack on top of the spacing bound.

        for (name, ring) in nasty_shapes() {
            for fit in [HullFit::Consistent, HullFit::Adjusting] {
                let hull = dialled(&hull_with(ring.clone(), 10.0), fit, 1.0);
                let (points, pieces, elements, records) = build_records(&[hull], DVec2::ZERO);
                let record = records[0];
                let hull_elements =
                    &elements[record.outline_offset as usize..][..record.outline_count as usize];
                let (min, max) = (
                    DVec2::new(record.bbox_min_x as f64, record.bbox_min_y as f64),
                    DVec2::new(record.bbox_max_x as f64, record.bbox_max_y as f64),
                );
                let step = DVec2::new(
                    (max.x - min.x) / STEPS as f64,
                    (max.y - min.y) / STEPS as f64,
                );
                let what = format!("{name} {fit:?}");

                let sample = |row: usize, col: usize| -> Option<f64> {
                    let p = DVec2::new(
                        min.x + step.x * (col as f64 + 0.5),
                        min.y + step.y * (row as f64 + 0.5),
                    );
                    (hull_depth(p, &record, &pieces, &points) > 0.0)
                        .then(|| outline_distance(p, hull_elements))
                };

                for row in 0..STEPS {
                    for col in 0..STEPS {
                        let Some(d0) = sample(row, col) else {
                            continue;
                        };
                        if col + 1 < STEPS
                            && let Some(d1) = sample(row, col + 1)
                        {
                            assert!(
                                (d0 - d1).abs() <= step.x + TOL,
                                "{what}: jump at row {row} col {col}->{}: {d0} vs {d1}",
                                col + 1
                            );
                        }
                        if row + 1 < STEPS
                            && let Some(d1) = sample(row + 1, col)
                        {
                            assert!(
                                (d0 - d1).abs() <= step.y + TOL,
                                "{what}: jump at col {col} row {row}->{}: {d0} vs {d1}",
                                row + 1
                            );
                        }
                    }
                }
            }
        }
    }

    /// A handful of points sampled on an outline element, for the border
    /// test below: both ends, plus mid-sweep points for an arc.
    fn sample_element(e: &OutlineElement) -> Vec<DVec2> {
        match *e {
            OutlineElement::Seg { a, b } => vec![pt(a), pt(b), (pt(a) + pt(b)) * 0.5],
            OutlineElement::Arc {
                centre,
                radius,
                start,
                end,
            } => (0..=4)
                .map(|k| {
                    let angle = start + (end - start) * (k as f64 / 4.0);
                    pt(centre) + DVec2::new(angle.cos(), angle.sin()) * radius
                })
                .collect(),
        }
    }

    /// Depth is 0 wherever it's sampled directly on the outline that defines
    /// it — the fill's own border.
    #[test]
    fn depth_is_zero_on_the_outline_itself() {
        const TOL: f64 = 1e-4; // f32 round-trip slack.

        for (name, ring) in nasty_shapes() {
            for fit in [HullFit::Consistent, HullFit::Adjusting] {
                let hull = dialled(&hull_with(ring.clone(), 10.0), fit, 1.0);
                let (trace, brush) = trace_and_brush(&hull);
                let path = trace_path(&hull.ring, trace);
                let loop_ = outline(&path, brush, hull.fit);
                let elements = flatten_outline(&loop_.elements, DVec2::ZERO);

                for element in &loop_.elements {
                    for p in sample_element(element) {
                        let d = outline_distance(p, &elements);
                        assert!(
                            d < TOL,
                            "{name} {fit:?}: {p:?} reads {d} off its own outline"
                        );
                    }
                }
            }
        }
    }

    /// K = 1: a circle hull's depth is a pure function of distance from its
    /// own centre, so every iso-depth level set is an exact circle.
    #[test]
    fn a_point_hulls_iso_depth_rings_are_exact_circles() {
        let centre = DVec2::new(3.0, -2.0);
        let hull = hull_with(vec![[centre.x, centre.y]], 12.0);
        for fit in [HullFit::Consistent, HullFit::Adjusting] {
            let (_, _, elements, records) = build_records(&[dialled(&hull, fit, 1.0)], DVec2::ZERO);
            let record = &records[0];
            let hull_elements =
                &elements[record.outline_offset as usize..][..record.outline_count as usize];

            for &radius in &[2.0, 6.0, 12.0, 15.0, 30.0] {
                let depths: Vec<f64> = (0..16)
                    .map(|k| {
                        let angle = std::f64::consts::TAU * k as f64 / 16.0;
                        let p = centre + DVec2::new(angle.cos(), angle.sin()) * radius;
                        outline_distance(p, hull_elements)
                    })
                    .collect();
                let (lo, hi) = depths
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &d| {
                        (lo.min(d), hi.max(d))
                    });
                assert!(
                    hi - lo < 1e-4,
                    "fit {fit:?} radius {radius}: depth varies {lo}..{hi} around the ring"
                );
            }
        }
    }
}

// `RetainedHulls`: content-keyed reuse/eviction, rebase-and-translate, and
// the translate primitive's own drift-freeness — all device-less (no GPU
// upload needed for any of this, see `RetainedHulls::reconcile`).
#[cfg(test)]
mod retained_tests {
    use super::*;
    use crate::render::hull_outline::HullFit;
    use crate::render::hulls::HullAlign;

    fn hull_at(ring: Vec<[f64; 2]>, brush: f64) -> Hull {
        Hull {
            ring,
            rings: 1.0,
            style: 0,
            brush,
            align: HullAlign::Inside,
            fit: HullFit::Adjusting,
            spread: 1.0,
        }
    }

    /// A small axis-aligned square centred at `(cx, cy)` — its own centroid
    /// (the average of its four corners) lands exactly on that centre, so
    /// tests can place a hull's content at a chosen point precisely.
    fn square_at(cx: f64, cy: f64, half: f64) -> Hull {
        hull_at(
            vec![
                [cx - half, cy - half],
                [cx + half, cy - half],
                [cx + half, cy + half],
                [cx - half, cy + half],
            ],
            0.0,
        )
    }

    fn build_id_of(retained: &RetainedHulls, hull: &Hull) -> u64 {
        retained.cache[&HullKey::from(hull)].build_id
    }

    #[test]
    fn arrival_tessellates_only_the_new_hull() {
        let a = square_at(0.0, 0.0, 1.0);
        let b = square_at(5.0, 0.0, 1.0);
        let mut retained = RetainedHulls::new();
        retained.reconcile(&[a.clone(), b.clone()]);
        let (a_build, b_build) = (build_id_of(&retained, &a), build_id_of(&retained, &b));
        assert_ne!(a_build, b_build, "each hull gets its own build");

        let c = square_at(-5.0, 0.0, 1.0);
        retained.reconcile(&[a.clone(), b.clone(), c.clone()]);
        assert_eq!(build_id_of(&retained, &a), a_build, "a reused, not rebuilt");
        assert_eq!(build_id_of(&retained, &b), b_build, "b reused, not rebuilt");
        assert!(
            retained.cache.contains_key(&HullKey::from(&c)),
            "c tessellated fresh"
        );
    }

    #[test]
    fn departure_frees_the_cache_entry() {
        let a = square_at(0.0, 0.0, 1.0);
        let b = square_at(5.0, 0.0, 1.0);
        let mut retained = RetainedHulls::new();
        retained.reconcile(&[a.clone(), b.clone()]);
        assert_eq!(retained.cache.len(), 2);

        retained.reconcile(std::slice::from_ref(&a));
        assert_eq!(retained.cache.len(), 1, "b's entry must be freed");
        assert!(!retained.cache.contains_key(&HullKey::from(&b)));
    }

    #[test]
    fn a_changed_hull_reads_as_departure_then_arrival() {
        let a = square_at(0.0, 0.0, 1.0);
        let mut retained = RetainedHulls::new();
        retained.reconcile(std::slice::from_ref(&a));
        let old_key = HullKey::from(&a);
        let old_build = build_id_of(&retained, &a);

        let changed = square_at(0.0, 0.0, 1.5); // same place, different brush
        retained.reconcile(std::slice::from_ref(&changed));
        assert!(
            !retained.cache.contains_key(&old_key),
            "old content departed"
        );
        assert_ne!(
            build_id_of(&retained, &changed),
            old_build,
            "changed content is a fresh build, not a reuse"
        );
    }

    #[test]
    fn rebase_fires_past_the_threshold_and_not_before() {
        let base_y = 0.5; // arbitrary; only the derived threshold matters
        let a = square_at(0.0, base_y, 1e-6);
        let mut retained = RetainedHulls::new();
        retained.reconcile(&[a]);
        let reference = retained.reference();
        let threshold = rebase_threshold(reference);

        let under = square_at(threshold * 0.9, base_y, 1e-6);
        retained.reconcile(&[under]);
        assert_eq!(
            retained.reference(),
            reference,
            "under threshold: no rebase"
        );

        let over = square_at(threshold * 2.0, base_y, 1e-6);
        retained.reconcile(&[over]);
        assert_ne!(
            retained.reference(),
            reference,
            "past threshold: rebase fires"
        );
    }

    #[test]
    fn rebase_translates_an_unchanged_hull_to_match_a_from_scratch_build() {
        // `background` never changes content across the push that rebases —
        // exactly the case retention exists for: its post-rebase geometry
        // must come from a translate, not a rebuild, and land where a fresh
        // build at the new reference would.
        let background = hull_at(
            vec![[0.5, 0.5], [0.503, 0.5], [0.503, 0.503], [0.5, 0.503]],
            0.0,
        );
        let mut retained = RetainedHulls::new();
        retained.reconcile(std::slice::from_ref(&background));
        let old_reference = retained.reference();
        let background_build = build_id_of(&retained, &background);

        let threshold = rebase_threshold(old_reference);
        // A second hull far enough out that the pair's combined centroid
        // (both hulls contribute four points, so it's the midpoint of the
        // two individual centroids) clears the threshold too.
        let moved = square_at(threshold * 3.0, 0.5, 1e-6);
        retained.reconcile(&[background.clone(), moved]);

        assert_ne!(retained.reference(), old_reference, "the push must rebase");
        assert_eq!(
            build_id_of(&retained, &background),
            background_build,
            "unchanged content: translated, not rebuilt"
        );

        let new_reference = retained.reference();
        let (fresh_points, _, _, fresh_records) =
            build_records(std::slice::from_ref(&background), new_reference);
        let got = &retained.cache[&HullKey::from(&background)];

        const TOL: f32 = 1e-6;
        for (a, b) in got.points.iter().zip(&fresh_points) {
            assert!(
                (a.x - b.x).abs() < TOL && (a.y - b.y).abs() < TOL,
                "translated point {a:?} vs from-scratch {b:?}"
            );
        }
        assert!((got.record.bbox_min_x - fresh_records[0].bbox_min_x).abs() < TOL);
        assert!((got.record.bbox_min_y - fresh_records[0].bbox_min_y).abs() < TOL);
        assert!((got.record.bbox_max_x - fresh_records[0].bbox_max_x).abs() < TOL);
        assert!((got.record.bbox_max_y - fresh_records[0].bbox_max_y).abs() < TOL);
    }

    /// Pure-translation sanity check (unrelated to whether a rebase's own
    /// trigger fires): translate is exercised directly, at an arbitrary
    /// delta, on hulls whose content never changes — every world-space
    /// position it reconstructs must match what the same hull's original
    /// build reconstructed, exactly the guarantee a rebase depends on.
    #[test]
    fn translate_never_moves_a_hulls_world_space_position() {
        let hulls = [
            square_at(0.2, 0.3, 0.004),
            hull_at(vec![[0.5, 0.5]], 0.002), // K=1: a circle
            hull_at(vec![[0.1, 0.1], [0.104, 0.098]], 0.001), // K=2: a capsule
        ];
        let old_reference = DVec2::new(0.2, 0.3);
        let new_reference = DVec2::new(0.204, 0.298);
        let delta = old_reference - new_reference;

        for hull in &hulls {
            let (points, pieces, elements, records) =
                build_records(std::slice::from_ref(hull), old_reference);
            let mut cached = CachedHull {
                points: points.clone(),
                pieces: pieces.clone(),
                elements: elements.clone(),
                record: records[0],
                build_id: 0,
            };
            translate(&mut cached, delta);

            let world = |local: DVec2, reference: DVec2| local + reference;
            for (before, after) in points.iter().zip(&cached.points) {
                let want = world(DVec2::new(before.x as f64, before.y as f64), old_reference);
                let got = world(DVec2::new(after.x as f64, after.y as f64), new_reference);
                assert!(
                    want.distance(got) < 1e-6,
                    "point drifted: {want:?} -> {got:?}"
                );
            }
            for (before, after) in pieces.iter().zip(&cached.pieces) {
                if before.kind != PIECE_CAPSULE {
                    continue;
                }
                for (bx, by, ax, ay) in [
                    (before.ax, before.ay, after.ax, after.ay),
                    (before.bx, before.by, after.bx, after.by),
                ] {
                    let want = world(DVec2::new(bx as f64, by as f64), old_reference);
                    let got = world(DVec2::new(ax as f64, ay as f64), new_reference);
                    assert!(want.distance(got) < 1e-6, "capsule end drifted");
                }
            }
            for (before, after) in elements.iter().zip(&cached.elements) {
                let want = world(
                    DVec2::new(before.ax as f64, before.ay as f64),
                    old_reference,
                );
                let got = world(DVec2::new(after.ax as f64, after.ay as f64), new_reference);
                assert!(want.distance(got) < 1e-6, "element anchor drifted");
                if before.kind == ELEM_SEG {
                    let want = world(
                        DVec2::new(before.bx as f64, before.by as f64),
                        old_reference,
                    );
                    let got = world(DVec2::new(after.bx as f64, after.by as f64), new_reference);
                    assert!(want.distance(got) < 1e-6, "segment end drifted");
                }
            }
            let want_min = world(
                DVec2::new(records[0].bbox_min_x as f64, records[0].bbox_min_y as f64),
                old_reference,
            );
            let got_min = world(
                DVec2::new(
                    cached.record.bbox_min_x as f64,
                    cached.record.bbox_min_y as f64,
                ),
                new_reference,
            );
            assert!(want_min.distance(got_min) < 1e-6, "bbox min drifted");
        }
    }
}

// `outline_distance` against shapes with a known closed-form answer: a
// circle (single-point hull), a capsule (two-point hull), and a square
// (zero-brush ring, so the outline is the moved polygon itself).
#[cfg(test)]
mod outline_distance_tests {
    use super::*;
    use crate::render::hull_outline::{Brush, HullFit, outline};

    const TOL: f64 = 1e-9;

    #[test]
    fn a_circles_distance_is_the_gap_to_its_radius() {
        let path = trace_path(&[[2.0, 3.0]], 0.0);
        let loop_ = outline(&path, Brush::new(4.0, 1.0, 0.0), HullFit::Consistent);
        let elements = flatten_outline(&loop_.elements, DVec2::ZERO);

        let centre = DVec2::new(2.0, 3.0);
        for &(offset, want) in &[(0.0, 4.0), (1.0, 3.0), (4.0, 0.0), (6.0, 2.0)] {
            let p = centre + DVec2::new(offset, 0.0);
            let got = outline_distance(p, &elements);
            assert!(
                (got - want).abs() < TOL,
                "offset {offset}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn a_capsules_distance_is_exact_on_its_sides_and_caps() {
        // Two-point path, brush 2, level fit: a stadium shape 10 long. Every
        // probe below is orientation-independent (on the axis of symmetry or
        // symmetric top/bottom), so the tangent line's winding can't matter.
        let path = trace_path(&[[0.0, 0.0], [10.0, 0.0]], 0.0);
        let loop_ = outline(&path, Brush::new(2.0, 1.0, 0.0), HullFit::Consistent);
        let elements = flatten_outline(&loop_.elements, DVec2::ZERO);

        for &(x, y, want) in &[
            (5.0, 2.0, 0.0),  // on the top side
            (5.0, -2.0, 0.0), // on the bottom side
            (5.0, 0.0, 2.0),  // centreline, equidistant from both sides
            (5.0, 10.0, 8.0), // straight above the middle
            (15.0, 0.0, 3.0), // beyond the right cap, on its axis
            (-5.0, 0.0, 3.0), // beyond the left cap, on its axis
            (0.0, 0.0, 2.0),  // left cap's own centre
            (10.0, 0.0, 2.0), // right cap's own centre
        ] {
            let got = outline_distance(DVec2::new(x, y), &elements);
            assert!(
                (got - want).abs() < TOL,
                "({x},{y}): got {got}, want {want}"
            );
        }
    }

    #[test]
    fn a_zero_brush_squares_distance_is_the_gap_to_its_moved_edge() {
        // 10x10 square, trace 2, brush 0: the moved polygon is itself the
        // outline, an axis-aligned square of half-side w = 5 - sqrt(2).
        // f32-cast anchor-relative coordinates, so slack is f32 round-trip,
        // not this module's own f64 tolerance.
        const F32_TOL: f64 = 1e-6;
        let ring = vec![[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]];
        let path = trace_path(&ring, 2.0);
        let loop_ = outline(&path, Brush::new(0.0, 1.0, 0.0), HullFit::Consistent);
        let elements = flatten_outline(&loop_.elements, DVec2::ZERO);

        let w = 5.0 - std::f64::consts::SQRT_2;
        for &(x, y, want) in &[
            (w, 0.0, 0.0),                                // on the right edge
            (0.0, 0.0, w),                                // centre: w from every edge
            (w + 3.0, 0.0, 3.0),                          // straight out from the right edge
            (w, w, 0.0),                                  // corner, on both adjacent edges
            (w + 1.0, w + 1.0, std::f64::consts::SQRT_2), // past the corner
        ] {
            let got = outline_distance(DVec2::new(x, y), &elements);
            assert!(
                (got - want).abs() < F32_TOL,
                "({x},{y}): got {got}, want {want}"
            );
        }
    }
}

// Hull fill GPU tests — offscreen coverage sampling against CPU truth
// computed directly from the pieces. Own headless device (not
// `Engine::new_offscreen`) so these run the fill pipeline directly, without
// going through `Engine` at all — `hulls::offscreen_tests`' pattern.
#[cfg(test)]
mod offscreen_tests {
    use super::*;
    use crate::render::hull_outline::HullFit;
    use crate::render::hulls::HullAlign;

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
    /// World units per px: the scene below sits inside the target with margin.
    const SCALE: f64 = 12.0;

    /// World point landing exactly on pixel (`col`,`row`)'s centre under
    /// `test_transform`, so the readback and the CPU truth evaluate the
    /// identical point.
    fn test_world_point(col: u32, row: u32) -> DVec2 {
        DVec2::new(
            (col as f64 + 0.5 - HALF_PX) / SCALE,
            (row as f64 + 0.5 - HALF_PX) / SCALE,
        )
    }

    /// World -> clip transform for the tests: uniform `SCALE`, world (0,0) at
    /// the target's centre. Exact inverse of `test_world_point`.
    fn test_transform() -> glam::Mat4 {
        let s = (SCALE / HALF_PX) as f32;
        glam::Mat4::from_cols(
            glam::Vec4::new(s, 0.0, 0.0, 0.0),
            glam::Vec4::new(0.0, -s, 0.0, 0.0),
            glam::Vec4::new(0.0, 0.0, 1.0, 0.0),
            glam::Vec4::new(0.0, 0.0, 0.0, 1.0),
        )
    }

    fn read_texel(data: &[u8], bytes_per_row: u32, col: u32, row: u32) -> [u8; 4] {
        let i = (row * bytes_per_row + col * 4) as usize;
        [data[i], data[i + 1], data[i + 2], data[i + 3]]
    }

    /// Renders `hulls` through the fill pipeline into a fresh `SIZE` x `SIZE`
    /// target (cleared to transparent black) and reads it back: `(rgba bytes,
    /// bytes_per_row)`.
    async fn render_fill_offscreen(hulls: &[Hull]) -> (Vec<u8>, u32) {
        let (device, queue) = test_device().await;

        let bgl = bind_group_layout(&device);
        let pipeline = build_pipeline(&device, &bgl);
        let set = build_fill_set(&device, hulls, DVec2::ZERO, &bgl)
            .expect("a real hull set builds GPU resources");

        let quad_vertices: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let quad_indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
        let quad_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hull fill test unit quad vertices"),
            contents: bytemuck::cast_slice(&quad_vertices),
            usage: BufferUsages::VERTEX,
        });
        let quad_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hull fill test unit quad indices"),
            contents: bytemuck::cast_slice(&quad_indices),
            usage: BufferUsages::INDEX,
        });

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hull fill test target"),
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
            label: Some("hull fill test readback"),
            size: (bytes_per_row * SIZE) as u64,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hull fill test pass"),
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

    /// The sampled scene: a squat hexagon whose brush fits and a thin kite
    /// that squashes flat, covering a polygon interior with tapering edges
    /// and a fully collapsed shape. Style 1 and one ring keep every covered
    /// texel non-zero in B/A — the channel coverage reads (`d` alone
    /// quantises to 0 near the boundary).
    fn scene() -> Vec<Hull> {
        let hull = |ring: Vec<[f64; 2]>, half| Hull {
            ring,
            rings: 1.0,
            style: 1,
            brush: half,
            align: HullAlign::Inside,
            fit: HullFit::Adjusting,
            spread: 1.0,
        };
        let hexagon: Vec<[f64; 2]> = (0..6)
            .map(|i| {
                let angle = std::f64::consts::TAU * (i as f64 / 6.0);
                [-5.0 + 4.0 * angle.cos(), 4.0 * angle.sin()]
            })
            .collect();
        let kite = vec![[5.0, -6.0], [8.0, 0.0], [5.0, 7.0], [4.0, 0.0]];
        vec![hull(hexagon, 1.5), hull(kite, 2.0)]
    }

    #[test]
    fn fill_coverage_matches_the_pieces_at_every_sampled_point() {
        let hulls = scene();
        let (points, pieces, _elements, records) = build_records(&hulls, DVec2::ZERO);
        let (data, bytes_per_row) = pollster::block_on(render_fill_offscreen(&hulls));

        // Boundary band: a pixel's own world size either side of 0 depth,
        // where the sample point and the rasterised texel centre can honestly
        // disagree.
        let band = 1.5 / SCALE;
        let (mut inside, mut outside, mut skipped) = (0usize, 0usize, 0usize);
        for row in (0..SIZE).step_by(4) {
            for col in (0..SIZE).step_by(4) {
                let p = test_world_point(col, row);
                let depth = records
                    .iter()
                    .map(|record| hull_depth(p, record, &pieces, &points))
                    .fold(f64::NEG_INFINITY, f64::max);
                if depth.abs() <= band {
                    skipped += 1;
                    continue;
                }
                let covered = read_texel(&data, bytes_per_row, col, row) != [0, 0, 0, 0];
                assert_eq!(
                    covered,
                    depth > 0.0,
                    "pixel ({col},{row}) at {p:?}: depth {depth}, GPU covered {covered}"
                );
                if depth > 0.0 {
                    inside += 1;
                } else {
                    outside += 1;
                }
            }
        }
        assert!(inside > 400, "only {inside} inside samples checked");
        assert!(outside > 300, "only {outside} outside samples checked");
        assert!(skipped < inside, "{skipped} boundary samples skipped");
    }

    #[test]
    fn the_gradient_matches_the_outline_distance_where_it_is_read() {
        // Coverage aside, the value written is what the ramp reads: distance
        // to the hull's own assembled outline over its strip depth, clamped.
        let hulls = scene();
        let (points, pieces, elements, records) = build_records(&hulls, DVec2::ZERO);
        let (data, bytes_per_row) = pollster::block_on(render_fill_offscreen(&hulls));

        // 8-bit quantisation (+/- 1 step) plus f32 rounding slack.
        const TOLERANCE: f64 = 2.5 / 255.0;
        let band = 1.5 / SCALE;
        let mut checked = 0usize;
        for row in (0..SIZE).step_by(8) {
            for col in (0..SIZE).step_by(8) {
                let p = test_world_point(col, row);
                // Coverage decides which hull (if any) unambiguously owns this
                // pixel; the outline distance sampled against that hull's own
                // run is what the gradient must match.
                let hits: Vec<(f64, f32)> = records
                    .iter()
                    .filter(|record| hull_depth(p, record, &pieces, &points) > band)
                    .map(|record| {
                        let start = record.outline_offset as usize;
                        let elems = &elements[start..start + record.outline_count as usize];
                        (outline_distance(p, elems), record.strip_depth)
                    })
                    .collect();
                // One writer only: hulls overdraw each other in list order,
                // so a shared texel carries the last one's value, not the
                // deepest.
                let [(dist, strip)] = hits[..] else { continue };
                let expected = (dist / strip as f64).clamp(0.0, 1.0);
                let got = read_texel(&data, bytes_per_row, col, row)[1] as f64 / 255.0;
                assert!(
                    (got - expected).abs() < TOLERANCE,
                    "pixel ({col},{row}): got d={got}, want {expected}"
                );
                checked += 1;
            }
        }
        assert!(checked > 100, "only {checked} interior samples checked");
    }

    #[test]
    fn an_empty_hull_set_builds_no_fill_resources() {
        let (device, _queue) = pollster::block_on(test_device());
        let bgl = bind_group_layout(&device);
        assert!(build_fill_set(&device, &[], DVec2::ZERO, &bgl).is_none());
    }
}
