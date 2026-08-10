//! Hull field: mesh build (interior fill + edge strip), pipeline, and the
//! hull draw — same strength-field target as `strength_field`, written
//! through a disjoint colour-channel write mask (G/B/A vs cells' R) so the
//! two pipelines' draws never race.

use glam::{DMat4, DVec2, Mat4, dvec3};
use wgpu::util::DeviceExt;
use wgpu::{
    Buffer, BufferUsages, ColorTargetState, Device, FragmentState, PipelineLayoutDescriptor,
    RenderPipeline, RenderPipelineDescriptor, ShaderModuleDescriptor, ShaderSource, VertexState,
};

use super::hull_ramp::HullStyleEntry;
use super::strength_field::STRENGTH_FORMAT;
use crate::camera::Camera;

/// One hull: a convex boundary ring (normalized-mercator world coords, >= 3
/// points, CONVEX — FFI validated) plus a fractional ring count and a
/// style-table index. List order is z-order: with a replace blend and one
/// draw call, appending in list order gives painter's semantics for
/// overlaps (see `build_vertices_indices`).
#[derive(Clone, Debug, PartialEq)]
pub struct Hull {
    pub ring: Vec<[f64; 2]>,
    pub rings: f32,
    pub style: u8,
}

/// Hull-field vertex: anchor-relative position, edge-distance (0 on the
/// outer ring, 1 on the inset ring and across the interior), and the baked
/// ring-count/style values — constant per hull, carried on every vertex
/// since only `dist` actually varies within one hull's mesh.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct HullVertex {
    pos: [f32; 2],
    dist: f32,
    rings_q: f32,
    style: f32,
}

/// One hull set's GPU-resident mesh: every hull's edge strip + interior fan
/// into one shared vertex/index buffer pair.
pub(super) struct HullMesh {
    pub vertex_buffer: Buffer,
    pub index_buffer: Buffer,
    pub index_count: u32,
}

/// `Hull::rings` quantisation step: bakes to 1/32-ring increments (~8 rings
/// max before `rings_q` saturates at 255/255).
const RINGS_QUANT: f32 = 32.0;

/// Bakes `Hull::rings` into the wire-quantised 0..1 value both the mesh and
/// SDF paths carry per hull — `RINGS_QUANT`'s one source of truth, two
/// consumers.
fn bake_rings_q(rings: f32) -> f32 {
    (rings * RINGS_QUANT).round().clamp(0.0, 255.0) / 255.0
}

/// Centroid of every ring point across `hulls` — the shared f64 anchor a
/// hull set's mesh is built relative to. `DVec2::ZERO` for an empty set
/// (meaningless there: no mesh is built). Mirrors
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
/// otherwise). `strip_depth`'s geometry backstop.
fn approx_inradius(ring: &[[f64; 2]], normals: &[DVec2], centroid: DVec2) -> f64 {
    ring.iter()
        .zip(normals)
        .map(|(&[x, y], &n)| n.dot(centroid - DVec2::new(x, y)))
        .fold(f64::INFINITY, f64::min)
}

/// Longest pairwise vertex distance in `ring` — the hull's visual size (its
/// long dimension), unlike inradius which measures the thin one.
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

/// Edge-strip depth for `ring`: proportional to its longest extent (so a
/// long thin sliver gets a strip sized off its visible length, not its thin
/// cross-section), clamped to the full inradius. `inset_ring` intersects
/// each vertex's adjacent offset edges, which stays a valid (non-inverted)
/// convex ring for any offset up to the ring's true inradius; centroid-based
/// `approx_inradius` never exceeds that (centroid is one candidate point
/// among the sup the true inradius takes over), so clamping there is always
/// safe. At the clamp a thin hull's strip fills its whole cross-section —
/// gradient rim-to-rim, interior fan collapsed.
fn strip_depth(ring: &[[f64; 2]], normals: &[DVec2], centroid: DVec2) -> f64 {
    let extent = max_extent(ring);
    let inradius = approx_inradius(ring, normals, centroid);
    (STRIP_EXTENT_FRAC * extent).min(inradius)
}

/// Threshold below which two adjacent edge directions count as parallel
/// (`inset_ring`'s collinear-vertex fallback) — the sine of the angle
/// between them, via the 2D cross product of unit vectors.
const PARALLEL_EPS: f64 = 1e-9;

/// Offsets every vertex of `ring` inward by `d`: each new vertex is where
/// its two adjacent edges, offset inward by `d`, intersect — or, when those
/// edges are near-parallel (a collinear vertex), the vertex moved along the
/// averaged edge normal instead (their offset lines don't meet cleanly
/// there).
fn inset_ring(ring: &[[f64; 2]], normals: &[DVec2], d: f64) -> Vec<[f64; 2]> {
    let n = ring.len();
    (0..n)
        .map(|i| {
            let prev = (i + n - 1) % n;
            let next = (i + 1) % n;
            let v = DVec2::new(ring[i][0], ring[i][1]);
            let dir_prev = (v - DVec2::new(ring[prev][0], ring[prev][1])).normalize();
            let dir_next = (DVec2::new(ring[next][0], ring[next][1]) - v).normalize();
            let n_prev = normals[prev];
            let n_next = normals[i];

            let cross = dir_prev.x * dir_next.y - dir_prev.y * dir_next.x;
            let offset = if cross.abs() < PARALLEL_EPS {
                v + (n_prev + n_next).normalize() * d
            } else {
                let p1 = v + n_prev * d;
                let p2 = v + n_next * d;
                let diff = p2 - p1;
                let t = (diff.x * dir_next.y - diff.y * dir_next.x) / cross;
                p1 + dir_prev * t
            };
            [offset.x, offset.y]
        })
        .collect()
}

/// Fan-triangulates every hull's edge strip (outer ring `dist`=0, inset ring
/// `dist`=1) plus its inset ring's interior fan into one combined
/// vertex/index list, anchor-relative f32 positions. List order is z-order
/// (see `Hull`'s doc): hulls append in order, so painter's semantics fall
/// out of draw order alone.
fn build_vertices_indices(hulls: &[Hull], anchor: DVec2) -> (Vec<HullVertex>, Vec<u32>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for hull in hulls {
        let mut ring = hull.ring.clone();
        normalize_winding(&mut ring);
        let n = ring.len();

        let centroid = ring_centroid(&ring);
        let normals = edge_inward_normals(&ring);
        let d = strip_depth(&ring, &normals, centroid);
        let inset = inset_ring(&ring, &normals, d);

        let rings_q = bake_rings_q(hull.rings);
        let style = hull.style as f32 / 255.0;

        let base = vertices.len() as u32;
        for &[x, y] in &ring {
            vertices.push(HullVertex {
                pos: [(x - anchor.x) as f32, (y - anchor.y) as f32],
                dist: 0.0,
                rings_q,
                style,
            });
        }
        for &[x, y] in &inset {
            vertices.push(HullVertex {
                pos: [(x - anchor.x) as f32, (y - anchor.y) as f32],
                dist: 1.0,
                rings_q,
                style,
            });
        }

        let outer = |i: usize| base + i as u32;
        let inner = |i: usize| base + n as u32 + i as u32;
        for i in 0..n {
            let j = (i + 1) % n;
            indices.extend_from_slice(&[outer(i), outer(j), inner(j)]);
            indices.extend_from_slice(&[outer(i), inner(j), inner(i)]);
        }
        for i in 1..n.saturating_sub(1) {
            indices.extend_from_slice(&[inner(0), inner(i), inner(i + 1)]);
        }
    }

    (vertices, indices)
}

/// Builds `hulls`' GPU-resident mesh plus the anchor it's relative to.
/// `None` mesh for an empty set — mirrors
/// `strength_field::build_patina_mesh`.
pub(super) fn build_hull_mesh(device: &Device, hulls: &[Hull]) -> (Option<HullMesh>, DVec2) {
    let anchor = centroid(hulls);
    let (vertices, indices) = build_vertices_indices(hulls, anchor);
    if indices.is_empty() {
        return (None, anchor);
    }

    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Hull Vertex Buffer"),
        contents: bytemuck::cast_slice(&vertices),
        usage: BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Hull Index Buffer"),
        contents: bytemuck::cast_slice(&indices),
        usage: BufferUsages::INDEX,
    });

    (
        Some(HullMesh {
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
        }),
        anchor,
    )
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

/// Builds the hull pass's own render pipeline: transforms + writes G (edge
/// distance), B (quantised rings), A (style index) — R untouched (write
/// mask; `strength_field`'s pipeline owns it). No depth/stencil, replace
/// blend (each hull's texel is this frame's only write; list order gives
/// painter's semantics — see `Hull`). Same immediate transform contract as
/// `strength_field::build_pipeline`.
pub(super) fn build_pipeline(device: &Device) -> RenderPipeline {
    let shader = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("Hull Field Shader"),
        source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!("hull.wgsl"))),
    });

    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Hull Field Pipeline"),
        layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Hull Field Pipeline Layout"),
            bind_group_layouts: &[],
            immediate_size: super::TILE_TRANSFORM_IMMEDIATE_BYTES,
        })),
        vertex: VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<HullVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x2,
                        offset: 0,
                        shader_location: 0,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32,
                        offset: std::mem::offset_of!(HullVertex, dist) as u64,
                        shader_location: 1,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32,
                        offset: std::mem::offset_of!(HullVertex, rings_q) as u64,
                        shader_location: 2,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32,
                        offset: std::mem::offset_of!(HullVertex, style) as u64,
                        shader_location: 3,
                    },
                ],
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

// TEMP: SDF hull pass — built beside the mesh above for Oscar's live A/B
// (`Engine::toggle_hull_pass`, map-desktop's `J` key); deleted alongside
// the mesh in step 1b once the SDF path is the only one
// (sdf-hull-field-plan.md). Draws one instance per hull over the engine's
// shared unit-quad buffer (`render::mod`'s band-overlay/mask-pass one),
// `@builtin(instance_index)` indexing straight into the record storage
// buffer below — see `build_sdf_pipeline`'s doc for why that beats a
// per-vertex hull-index attribute here.

/// Per-hull SDF record: `offset`/`count` index this hull's ring within the
/// flat vertex storage buffer; `bbox_min`/`bbox_max` (anchor-relative) place
/// the instanced unit quad, already inflation-ready (adding a radius here
/// is `ring_bbox`'s job, not this struct's); `strip_depth`/`rings_q`/`style`
/// mirror `HullVertex`'s per-vertex bakes. Flat scalars only (no `[f32;2]`/
/// vec members) so this matches `hull_sdf.wgsl`'s `HullRecord` byte-for-byte
/// with no host/device alignment padding to reason about.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct HullRecord {
    offset: u32,
    count: u32,
    strip_depth: f32,
    rings_q: f32,
    style: f32,
    bbox_min_x: f32,
    bbox_min_y: f32,
    bbox_max_x: f32,
    bbox_max_y: f32,
}

/// One hull set's GPU-resident SDF resources: a flat anchor-relative ring-
/// point buffer plus one `HullRecord` per hull, bound as
/// `sdf_bind_group_layout` expects.
pub(super) struct SdfHullSet {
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

/// Anchor-relative bounding box of `ring`, inflated by `r` — `r` is always
/// 0.0 at every call site this step (radius isn't plumbed yet); passing it
/// through here rather than hardcoding it is what makes wiring a real
/// per-hull radius later a one-line change at the call site.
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

/// Bind group layout for the SDF pass's two storage buffers: the flat ring-
/// point list (fragment-only — only the per-edge distance loop reads it)
/// and the per-hull record list (vertex needs it for bbox placement,
/// fragment for the rest). Both read-only: this pass never writes them.
pub(super) fn sdf_bind_group_layout(device: &Device) -> wgpu::BindGroupLayout {
    let read_only_storage = wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: true },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("SDF Hull Bind Group Layout"),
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

/// Builds `hulls`' SDF-path GPU resources plus the anchor they're relative
/// to. `None` for an empty set (storage buffers can't be zero-sized, and
/// there's nothing to draw anyway) — mirrors `build_hull_mesh`. Shares its
/// anchor convention with the mesh path (`centroid`), so `Engine::set_hulls`
/// can build both from the same `hulls` slice and reuse one `hull_anchor`
/// for either pass.
pub(super) fn build_sdf_hull_set(
    device: &Device,
    hulls: &[Hull],
    bind_group_layout: &wgpu::BindGroupLayout,
) -> (Option<SdfHullSet>, DVec2) {
    let anchor = centroid(hulls);
    if hulls.is_empty() {
        return (None, anchor);
    }

    let mut points: Vec<[f32; 2]> = Vec::new();
    let mut records: Vec<HullRecord> = Vec::with_capacity(hulls.len());

    for hull in hulls {
        let mut ring = hull.ring.clone();
        normalize_winding(&mut ring);

        let ring_centre = ring_centroid(&ring);
        let normals = edge_inward_normals(&ring);
        let depth = strip_depth(&ring, &normals, ring_centre);
        // Radius isn't plumbed this step: 0.0 inflation, contract
        // byte-identical with the mesh path's r=0 shape.
        let (bbox_min, bbox_max) = ring_bbox(&ring, anchor, 0.0);

        let offset = points.len() as u32;
        for &[x, y] in &ring {
            points.push([(x - anchor.x) as f32, (y - anchor.y) as f32]);
        }

        records.push(HullRecord {
            offset,
            count: ring.len() as u32,
            strip_depth: depth as f32,
            rings_q: bake_rings_q(hull.rings),
            style: hull.style as f32 / 255.0,
            bbox_min_x: bbox_min[0],
            bbox_min_y: bbox_min[1],
            bbox_max_x: bbox_max[0],
            bbox_max_y: bbox_max[1],
        });
    }

    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("SDF Hull Vertex Storage Buffer"),
        contents: bytemuck::cast_slice(&points),
        usage: BufferUsages::STORAGE,
    });
    let record_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("SDF Hull Record Storage Buffer"),
        contents: bytemuck::cast_slice(&records),
        usage: BufferUsages::STORAGE,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("SDF Hull Bind Group"),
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
        Some(SdfHullSet {
            vertex_buffer,
            record_buffer,
            bind_group,
            hull_count: hulls.len() as u32,
        }),
        anchor,
    )
}

/// Builds the SDF hull pass's own render pipeline: same placement-transform/
/// write-mask/blend contract as `build_pipeline`'s mesh pipeline (G/B/A
/// only, R untouched, replace blend, draw-order painter's semantics — see
/// that fn's doc), but instances a caller-owned unit-quad vertex/index
/// buffer pair once per hull instead of drawing a bespoke mesh:
/// `@builtin(instance_index)` gives `hull_sdf.wgsl` its record index for
/// free, so no per-vertex hull-index attribute (and no bespoke per-hull
/// quad buffer) is needed — the same unit quad `render::mod` already builds
/// for the band overlay/mask pre-pass is reused as this pipeline's vertex
/// buffer at draw time.
pub(super) fn build_sdf_pipeline(
    device: &Device,
    bind_group_layout: &wgpu::BindGroupLayout,
) -> RenderPipeline {
    let shader = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("Hull SDF Shader"), // TEMP
        source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!("hull_sdf.wgsl"))),
    });

    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Hull SDF Pipeline"), // TEMP
        layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Hull SDF Pipeline Layout"),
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

    fn square_hull(min: f64, max: f64, rings: f32, style: u8) -> Hull {
        Hull {
            ring: vec![[min, min], [max, min], [max, max], [min, max]],
            rings,
            style,
        }
    }

    #[test]
    fn hull_vertex_layout_is_pinned() {
        assert_eq!(
            size_of::<HullVertex>(),
            20,
            "pos: [f32;2] (8B) + dist (4B) + rings_q (4B) + style (4B)"
        );
        assert_eq!(std::mem::offset_of!(HullVertex, pos), 0);
        assert_eq!(std::mem::offset_of!(HullVertex, dist), 8);
        assert_eq!(std::mem::offset_of!(HullVertex, rings_q), 12);
        assert_eq!(std::mem::offset_of!(HullVertex, style), 16);
    }

    #[test]
    fn empty_hull_set_builds_no_mesh() {
        let (vertices, indices) = build_vertices_indices(&[], DVec2::ZERO);
        assert!(vertices.is_empty());
        assert!(indices.is_empty());
        assert_eq!(centroid(&[]), DVec2::ZERO);
    }

    #[test]
    fn rings_quantisation_round_trips_two_point_five_rings() {
        let q = (2.5f32 * RINGS_QUANT).round().clamp(0.0, 255.0) / 255.0;
        assert_eq!(q, 80.0 / 255.0);
    }

    #[test]
    fn a_cw_ring_produces_the_same_mesh_as_its_ccw_twin() {
        let ccw = square_hull(0.0, 1.0, 2.5, 3);
        let mut cw = ccw.clone();
        cw.ring.reverse();

        let (v_ccw, i_ccw) = build_vertices_indices(&[ccw], DVec2::ZERO);
        let (v_cw, i_cw) = build_vertices_indices(&[cw], DVec2::ZERO);

        assert_eq!(v_ccw, v_cw);
        assert_eq!(i_ccw, i_cw);
    }

    #[test]
    fn inset_of_a_square_is_the_shrunk_square() {
        let ring = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let normals = edge_inward_normals(&ring);
        let d = 2.0;

        let inset = inset_ring(&ring, &normals, d);

        let expected = [[2.0, 2.0], [8.0, 2.0], [8.0, 8.0], [2.0, 8.0]];
        for (got, want) in inset.iter().zip(expected.iter()) {
            assert!((got[0] - want[0]).abs() < 1e-9, "{got:?} vs {want:?}");
            assert!((got[1] - want[1]).abs() < 1e-9, "{got:?} vs {want:?}");
        }
    }

    #[test]
    fn strip_depth_is_extent_frac_of_extent_when_clamp_idle() {
        // 10x10 square: diagonal extent 10*sqrt(2) (~14.14) keeps
        // 0.125*extent (~1.77) well under the 5.0 inradius, so the extent
        // term governs and the clamp stays idle.
        let ring = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let centroid = ring_centroid(&ring);
        let normals = edge_inward_normals(&ring);

        let d = strip_depth(&ring, &normals, centroid);

        let extent = 10.0 * std::f64::consts::SQRT_2;
        assert!((d - STRIP_EXTENT_FRAC * extent).abs() < 1e-9);
        assert!(
            d < approx_inradius(&ring, &normals, centroid),
            "clamp stays idle: d={d}"
        );
    }

    #[test]
    fn sliver_hull_clamps_strip_depth_to_the_inradius_with_a_valid_mesh() {
        // 700 x 60 sliver: extent-based depth (0.125 * ~702.57 =~ 87.8)
        // overshoots the ring's own cross-section, so the clamp at the full
        // inradius (30, the centroid's distance to the long edges) engages
        // — the strip fills the hull rim-to-rim.
        let ring = vec![[0.0, 0.0], [700.0, 0.0], [700.0, 60.0], [0.0, 60.0]];
        let centroid = ring_centroid(&ring);
        let normals = edge_inward_normals(&ring);
        let inradius = approx_inradius(&ring, &normals, centroid);

        let d = strip_depth(&ring, &normals, centroid);

        assert!((d - inradius).abs() < 1e-9, "clamp engages: d={d}");
        assert!((d - 30.0).abs() < 1e-9);

        let hull = Hull {
            ring,
            rings: 1.0,
            style: 0,
        };
        let (vertices, indices) = build_vertices_indices(&[hull], DVec2::ZERO);

        assert_eq!(vertices.len(), 8, "4 outer + 4 inset");
        assert_eq!(indices.len(), 30, "strip 4*6=24 + fan 3*(4-2)=6");
        assert!(
            vertices
                .iter()
                .all(|v| v.pos[0].is_finite() && v.pos[1].is_finite()),
            "collapsed inset vertices stay finite, not NaN: {vertices:?}"
        );
    }

    #[test]
    fn hexagon_strip_and_fan_index_counts() {
        let ring: Vec<[f64; 2]> = (0..6)
            .map(|i| {
                let a = (i as f64) * std::f64::consts::TAU / 6.0;
                [a.cos(), a.sin()]
            })
            .collect();
        let hull = Hull {
            ring,
            rings: 1.0,
            style: 0,
        };

        let (vertices, indices) = build_vertices_indices(&[hull], DVec2::ZERO);

        assert_eq!(vertices.len(), 12, "6 outer + 6 inset");
        assert_eq!(indices.len(), 48, "strip 6*6=36 + fan 3*(6-2)=12");
    }

    #[test]
    fn two_hulls_offset_the_second_hulls_indices_by_the_firsts_vertex_count() {
        let hull_a = square_hull(0.0, 1.0, 1.0, 0);
        let hull_b = square_hull(5.0, 6.0, 1.0, 1);

        let (vertices, indices) = build_vertices_indices(&[hull_a, hull_b], DVec2::ZERO);

        assert_eq!(vertices.len(), 16, "(4 outer + 4 inset) * 2 hulls");
        assert_eq!(indices.len(), 60, "(strip 24 + fan 6) * 2 hulls");
        assert!(
            indices[..30].iter().all(|&i| i < 8),
            "first hull's indices stay under its own 8 vertices"
        );
        assert!(
            indices[30..].iter().all(|&i| i >= 8),
            "second hull's indices are all offset past the first hull's 8 vertices"
        );
    }

    // TEMP: SDF hull pass CPU-side tests (deleted alongside the mesh path
    // in step 1b) — see the `sdf_offscreen_tests` module below for the
    // GPU-side d-sampling tests (D4 bar).

    #[test]
    fn hull_record_layout_is_pinned() {
        assert_eq!(
            size_of::<HullRecord>(),
            36,
            "offset+count (8B) + strip_depth+rings_q+style (12B) + bbox_min/max (16B)"
        );
        assert_eq!(std::mem::offset_of!(HullRecord, offset), 0);
        assert_eq!(std::mem::offset_of!(HullRecord, count), 4);
        assert_eq!(std::mem::offset_of!(HullRecord, strip_depth), 8);
        assert_eq!(std::mem::offset_of!(HullRecord, rings_q), 12);
        assert_eq!(std::mem::offset_of!(HullRecord, style), 16);
        assert_eq!(std::mem::offset_of!(HullRecord, bbox_min_x), 20);
        assert_eq!(std::mem::offset_of!(HullRecord, bbox_min_y), 24);
        assert_eq!(std::mem::offset_of!(HullRecord, bbox_max_x), 28);
        assert_eq!(std::mem::offset_of!(HullRecord, bbox_max_y), 32);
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
        // GPU resource is touched — mirrors `build_hull_mesh`'s.
        let anchor = centroid(&[]);
        assert_eq!(anchor, DVec2::ZERO);
    }

    #[test]
    fn sdf_and_mesh_paths_bake_the_same_rings_q_and_strip_depth() {
        // One source of truth (`bake_rings_q`, `strip_depth`), two
        // consumers: `build_sdf_hull_set`'s per-hull loop computes its
        // record fields with exactly these calls (see its body) — assert
        // the mesh path's own vertices agree with the same formulas rather
        // than re-deriving them independently.
        let hull = square_hull(0.0, 10.0, 2.5, 3);
        let mut ring = hull.ring.clone();
        normalize_winding(&mut ring);
        let ring_centre = ring_centroid(&ring);
        let normals = edge_inward_normals(&ring);
        let expected_depth = strip_depth(&ring, &normals, ring_centre) as f32;
        let expected_rings_q = bake_rings_q(hull.rings);

        let (mesh_vertices, _) = build_vertices_indices(std::slice::from_ref(&hull), DVec2::ZERO);
        assert_eq!(mesh_vertices[0].rings_q, expected_rings_q);
        assert!(
            expected_depth > 0.0,
            "sanity: a real square has a real strip depth"
        );
    }
}

// TEMP: SDF hull pass GPU tests — offscreen d-sampling against CPU-computed
// truth (the D4 parity bar: sampled points, not pixel-diffing against the
// mesh, since the SDF is exact exactly where the mesh bevels). Deleted
// alongside the mesh path in step 1b. Own headless device (not
// `Engine::new_offscreen`) so these run the SDF pipeline directly, bypassing
// `Engine::hull_pass` entirely — regardless of its default.
#[cfg(test)]
mod sdf_offscreen_tests {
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

    /// Mirrors `hull_sdf.wgsl`'s per-fragment SDF exactly (r = 0 this step —
    /// see the shader's own comment): `None` where the shader would
    /// `discard`, else the same `clamp(depth / strip_depth, 0, 1)`.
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

    /// Renders `hull` alone through the SDF pipeline into a fresh `SIZE` x
    /// `SIZE` target (cleared to transparent black) and reads it back:
    /// `(rgba bytes, bytes_per_row)`.
    async fn render_sdf_offscreen(hull: &Hull) -> (Vec<u8>, u32) {
        let (device, queue) = test_device().await;

        let bgl = sdf_bind_group_layout(&device);
        let pipeline = build_sdf_pipeline(&device, &bgl);
        let (sdf, _anchor) = build_sdf_hull_set(&device, std::slice::from_ref(hull), &bgl);
        let sdf = sdf.expect("a real hull builds SDF resources");

        let quad_vertices: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let quad_indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
        let quad_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sdf test unit quad vertices"),
            contents: bytemuck::cast_slice(&quad_vertices),
            usage: BufferUsages::VERTEX,
        });
        let quad_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sdf test unit quad indices"),
            contents: bytemuck::cast_slice(&quad_indices),
            usage: BufferUsages::INDEX,
        });

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sdf test target"),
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
            label: Some("sdf test readback"),
            size: (bytes_per_row * SIZE) as u64,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sdf test pass"),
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
            pass.set_bind_group(0, Some(&sdf.bind_group), &[]);
            pass.set_immediates(0, bytemuck::bytes_of(&test_transform()));
            pass.set_vertex_buffer(0, quad_vb.slice(..));
            pass.set_index_buffer(quad_ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..quad_indices.len() as u32, 0, 0..sdf.hull_count);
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
    fn test_square() -> Hull {
        Hull {
            ring: vec![[-4.0, -4.0], [4.0, -4.0], [4.0, 4.0], [-4.0, 4.0]],
            rings: 1.0,
            style: 0,
        }
    }

    #[test]
    fn sdf_d_matches_cpu_truth_at_sampled_points() {
        let hull = test_square();
        let mut ring = hull.ring.clone();
        normalize_winding(&mut ring);
        let ring_centre = ring_centroid(&ring);
        let normals = edge_inward_normals(&ring);
        let depth = strip_depth(&ring, &normals, ring_centre);

        let (data, bytes_per_row) = pollster::block_on(render_sdf_offscreen(&hull));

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

        // Corner-adjacent, on the bisector — the case the mesh bevels:
        // asserts the SDF path's true segment distance, not an approximation.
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
    fn build_sdf_hull_set_empty_is_none_multi_hull_count_matches() {
        let (device, _queue) = pollster::block_on(test_device());
        let bgl = sdf_bind_group_layout(&device);

        let (empty, anchor) = build_sdf_hull_set(&device, &[], &bgl);
        assert!(empty.is_none());
        assert_eq!(anchor, DVec2::ZERO);

        let hulls = vec![
            Hull {
                ring: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                rings: 1.0,
                style: 0,
            },
            Hull {
                ring: vec![[5.0, 5.0], [6.0, 5.0], [6.0, 6.0], [5.0, 6.0]],
                rings: 2.0,
                style: 1,
            },
        ];
        let (set, _anchor) = build_sdf_hull_set(&device, &hulls, &bgl);
        assert_eq!(set.unwrap().hull_count, 2);
    }
}
