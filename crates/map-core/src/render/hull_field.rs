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

        let rings_q = (hull.rings * RINGS_QUANT).round().clamp(0.0, 255.0) / 255.0;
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
}
