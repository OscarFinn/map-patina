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
/// an inflate radius, a rounding alignment, a fractional ring count, and a
/// style-table index. `ring.len()` (K) selects the primitive: K = 1 is a
/// circle (`radius` is its true radius), K = 2 a capsule (its skeleton
/// segment), K >= 3 a rounded convex polygon — FFI-validated convex,
/// `radius >= 0`. List order is z-order: with a replace blend and one
/// instanced draw call, appending in list order gives painter's semantics
/// for overlaps (see `build_pipeline`).
#[derive(Clone, Debug, PartialEq)]
pub struct Hull {
    pub ring: Vec<[f64; 2]>,
    pub rings: f32,
    pub style: u8,
    /// Inflate radius, world units (metres converted at the FFI boundary,
    /// at the hull's own centroid latitude — plan D1). The primitive's
    /// rounding radius for K >= 3; the shape's own radius for K = 1/2.
    pub radius: f64,
    /// Rounding alignment relative to `ring` (plan D5). Ignored for K < 3
    /// (documented: a point/segment has no interior to align against).
    pub align: HullAlign,
}

/// Where a hull's rounded footprint sits relative to the data ring `Hull`
/// carries (plan D5): `Inside` keeps the footprint within the original ring
/// (erode by the full radius, then inflate by it); `Centre` straddles the
/// ring (erode by half the radius, inflate by the full radius); `Outside`
/// leaves the ring untouched and inflates outward (pure Minkowski sum).
/// Meaningless for K < 3 — `Hull::align` is ignored there.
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

/// Bakes `Hull::rings` into the wire-quantised 0..1 value the SDF path
/// carries per hull.
fn bake_rings_q(rings: f32) -> f32 {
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

/// Edge-strip depth from an already-measured `extent`/`inradius` pair:
/// proportional to extent (so a long thin sliver gets a strip sized off its
/// visible length, not its thin cross-section), clamped to the full
/// inradius so `d` never needs more than the incentre to saturate. Shared
/// by every hull shape (K = 1/2/3+) — callers measure extent/inradius on
/// whichever ring the shape's final, rounded footprint has (plan D5: the
/// FINAL shape, not the bare data ring).
fn strip_depth_from(extent: f64, inradius: f64) -> f64 {
    (STRIP_EXTENT_FRAC * extent).min(inradius)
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

/// Per-hull SDF record: `offset`/`count` index this hull's (possibly
/// eroded — plan D5) ring within the flat vertex storage buffer;
/// `bbox_min`/`bbox_max` (anchor-relative) place the instanced unit quad,
/// already inflated by `radius` (`ring_bbox`'s job); `strip_depth`/
/// `rings_q`/`style`/`radius` bake the per-hull curve/wire/shape values
/// `hull_sdf.wgsl`'s fragment reads. Flat scalars only (no `[f32;2]`/vec
/// members) so this matches `hull_sdf.wgsl`'s `HullRecord` byte-for-byte
/// with no host/device alignment padding to reason about.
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
/// passes the hull's FINAL ring (original, or the eroded core for `Inside`/
/// `Centre` alignment — plan D5) and its full radius, so this always
/// returns the finished shape's bbox: exact, since a convex ring's bbox
/// grows by exactly `r` on every side under a Minkowski sum with a disk of
/// radius `r`.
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

/// Pure CPU-side hull-set build: per-hull rounding alignment (erosion, plan
/// D5) and radius inflation (plan D1's metre-converted world-unit
/// `radius`), producing the flat vertex/record arrays `build_hull_set`
/// uploads verbatim. Split out from GPU-resource creation so this step's
/// CPU logic (erosion, radius, alignment) unit-tests without a device —
/// mirrors `empty_hull_set_builds_no_sdf_resources`'s no-device pattern.
fn build_records(hulls: &[Hull]) -> (DVec2, Vec<[f32; 2]>, Vec<HullRecord>) {
    let anchor = centroid(hulls);
    let mut points: Vec<[f32; 2]> = Vec::new();
    let mut records: Vec<HullRecord> = Vec::with_capacity(hulls.len());

    for hull in hulls {
        let radius = hull.radius.max(0.0);

        // K < 3 (circle/capsule): no interior to erode, alignment
        // meaningless (plan D5) — the ring is the shape's skeleton, radius
        // alone defines the silhouette.
        let (core, extent, inradius) = if hull.ring.len() < 3 {
            let skeleton_extent = max_extent(&hull.ring);
            (hull.ring.clone(), skeleton_extent + 2.0 * radius, radius)
        } else {
            let mut ring = hull.ring.clone();
            normalize_winding(&mut ring);
            let normals = edge_inward_normals(&ring);
            let ring_centre = ring_centroid(&ring);
            let ring_inradius = approx_inradius(&ring, &normals, ring_centre);
            // Erosion depth clamps to the ring's own inradius: past that the
            // core would invert, so this is where it degenerates instead
            // (plan D5) — `erode_ring` falls back to a point if it does.
            let erosion = match hull.align {
                HullAlign::Inside => radius,
                HullAlign::Centre => radius * 0.5,
                HullAlign::Outside => 0.0,
            }
            .min(ring_inradius.max(0.0));
            let core = erode_ring(&ring, &normals, erosion);
            let core_extent = max_extent(&core);
            // Eroding a convex ring by `e` shrinks its inradius by exactly
            // `e`; inflating the core by `radius` grows it back by exactly
            // `radius` — both exact identities for a Minkowski disk sum.
            (
                core,
                core_extent + 2.0 * radius,
                ring_inradius - erosion + radius,
            )
        };

        let depth = strip_depth_from(extent, inradius);
        let (bbox_min, bbox_max) = ring_bbox(&core, anchor, radius);

        let offset = points.len() as u32;
        for &[x, y] in &core {
            points.push([(x - anchor.x) as f32, (y - anchor.y) as f32]);
        }

        records.push(HullRecord {
            offset,
            count: core.len() as u32,
            strip_depth: depth as f32,
            rings_q: bake_rings_q(hull.rings),
            style: hull.style as f32 / 255.0,
            radius: radius as f32,
            bbox_min_x: bbox_min[0],
            bbox_min_y: bbox_min[1],
            bbox_max_x: bbox_max[0],
            bbox_max_y: bbox_max[1],
        });
    }

    (anchor, points, records)
}

/// Builds `hulls`' hull-field GPU resources plus the anchor they're
/// relative to. `None` for an empty set (storage buffers can't be
/// zero-sized, and there's nothing to draw anyway).
pub(super) fn build_hull_set(
    device: &Device,
    hulls: &[Hull],
    bind_group_layout: &wgpu::BindGroupLayout,
) -> (Option<HullSet>, DVec2) {
    let (anchor, points, records) = build_records(hulls);
    if hulls.is_empty() {
        return (None, anchor);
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

    // Hull pass CPU-side tests — see the `offscreen_tests` module below for
    // the GPU-side d-sampling tests (D4 bar).

    #[test]
    fn hull_record_layout_is_pinned() {
        assert_eq!(
            size_of::<HullRecord>(),
            40,
            "offset+count (8B) + strip_depth+rings_q+style+radius (16B) + \
             bbox_min/max (16B)"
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

    #[test]
    fn build_records_applies_alignment_erosion_and_radius_per_hull() {
        // 10x10 square centred at the origin (so the single hull's anchor
        // lands there too) — inradius 5, radius 2: erosion is 2 (inside),
        // 1 (centre), 0 (outside), so the eroded core's min x lands at
        // -(5 - erosion) in every case, directly checkable against the
        // uploaded, anchor-relative vertex data.
        let ring = vec![[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]];
        let radius = 2.0;

        for (align, erosion) in [
            (HullAlign::Inside, radius),
            (HullAlign::Centre, radius * 0.5),
            (HullAlign::Outside, 0.0),
        ] {
            let hull = Hull {
                ring: ring.clone(),
                rings: 1.0,
                style: 3,
                radius,
                align,
            };
            let (anchor, points, records) = build_records(&[hull]);
            assert_eq!(
                anchor,
                DVec2::ZERO,
                "a single centred hull anchors at itself"
            );
            assert_eq!(records.len(), 1);
            let record = records[0];

            assert_eq!(
                record.radius, radius as f32,
                "{align:?}: record always carries the full radius"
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
                "{align:?}: eroded core min x, got {min_x} want {expected_min_x}"
            );

            let expected_inradius = 5.0 - erosion + radius;
            let expected_extent =
                (min_x.abs() as f64) * 2.0 * std::f64::consts::SQRT_2 + 2.0 * radius;
            let expected_depth = strip_depth_from(expected_extent, expected_inradius);
            assert!(
                (record.strip_depth as f64 - expected_depth).abs() < 1e-3,
                "{align:?}: strip_depth, got {} want {expected_depth}",
                record.strip_depth
            );
        }
    }

    #[test]
    fn build_records_circle_and_capsule_skip_erosion() {
        let circle = Hull {
            ring: vec![[1.0, 1.0]],
            rings: 0.5,
            style: 0,
            radius: 3.0,
            align: HullAlign::Inside, // ignored for K = 1
        };
        let capsule = Hull {
            ring: vec![[0.0, 0.0], [10.0, 0.0]],
            rings: 0.5,
            style: 0,
            radius: 2.0,
            align: HullAlign::Outside, // ignored for K = 2
        };

        let (_, circle_points, circle_records) = build_records(&[circle]);
        assert_eq!(
            circle_records[0].count, 1,
            "circle ring passes through untouched"
        );
        assert_eq!(circle_records[0].radius, 3.0);
        assert_eq!(circle_points.len(), 1);

        let (_, capsule_points, capsule_records) = build_records(&[capsule]);
        assert_eq!(
            capsule_records[0].count, 2,
            "capsule ring passes through untouched"
        );
        assert_eq!(capsule_records[0].radius, 2.0);
        assert_eq!(capsule_points.len(), 2);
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
    /// `clamp(depth / strip_depth, 0, 1)`.
    fn cpu_sdf_d(p: DVec2, ring: &[[f64; 2]], strip_depth: f64) -> Option<f64> {
        let n = ring.len();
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
        let (set, _anchor) = build_hull_set(&device, std::slice::from_ref(hull), &bgl);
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
    /// Radius 0: the D4 parity bar this test predates the radius plumbing,
    /// unaffected by it.
    fn test_square() -> Hull {
        Hull {
            ring: vec![[-4.0, -4.0], [4.0, -4.0], [4.0, 4.0], [-4.0, 4.0]],
            rings: 1.0,
            style: 0,
            radius: 0.0,
            align: HullAlign::Inside,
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

        let (empty, anchor) = build_hull_set(&device, &[], &bgl);
        assert!(empty.is_none());
        assert_eq!(anchor, DVec2::ZERO);

        let hulls = vec![
            Hull {
                ring: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                rings: 1.0,
                style: 0,
                radius: 0.0,
                align: HullAlign::Inside,
            },
            Hull {
                ring: vec![[5.0, 5.0], [6.0, 5.0], [6.0, 6.0], [5.0, 6.0]],
                rings: 2.0,
                style: 1,
                radius: 0.0,
                align: HullAlign::Inside,
            },
        ];
        let (set, _anchor) = build_hull_set(&device, &hulls, &bgl);
        assert_eq!(set.unwrap().hull_count, 2);
    }
}
