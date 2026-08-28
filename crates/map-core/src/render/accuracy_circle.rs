//! Accuracy-circle render pass: a pale ground-space disc at the current
//! location fix, radius in world units so it scales with zoom like any
//! other ground feature (the same translate-then-scale-a-unit-shape idiom
//! `band_overlay_transform` uses). Static unit-circle geometry, built once
//! -- only the per-frame placement/tint immediate varies.

use glam::{DMat4, DVec2, Mat4, dvec3};
use wgpu::util::DeviceExt;
use wgpu::{
    Buffer, BufferUsages, ColorTargetState, Device, FragmentState, PipelineLayoutDescriptor,
    PrimitiveState, PrimitiveTopology, RenderPipeline, RenderPipelineDescriptor,
    ShaderModuleDescriptor, ShaderSource, TextureFormat, VertexState,
};

use crate::camera::Camera;

/// One resolved location fix the pass draws: world position (normalized Web
/// Mercator), accuracy radius already converted to world units at the fix's
/// own latitude, and heading in degrees (`None` when no valid heading is
/// known). The heading rides along for a single source of truth on the
/// fix -- this pass itself only ever reads `world`/`radius_world`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocationPuck {
    pub world: DVec2,
    pub radius_world: f64,
    pub heading_deg: Option<f32>,
}

/// Disc tessellation segment count: dense enough to read as a circle at the
/// on-screen sizes this pass draws.
const SEGMENTS: u32 = 64;

/// Fill colour: pale translucent blue-purple -- provisional, distinct from
/// the map's own orange/green palette so the puck never reads as map
/// content. Oscar retunes on device.
const FILL_COLOR: [f32; 4] = [0.5, 0.5, 0.95, 0.16];

/// Hairline edge colour: same family, fuller alpha so the boundary reads
/// against the fill. Provisional.
const EDGE_COLOR: [f32; 4] = [0.5, 0.5, 0.95, 0.45];

/// One unit-circle vertex: mesh-local position only, matching the tile
/// pipelines' `UnitQuadVertex` shape.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct CircleVertex {
    pos: [f32; 2],
}

/// Immediate data this pass sets fresh per draw: placement transform plus
/// this draw's tint -- same shape as `BandOverlayImmediate`, one struct per
/// module (see this module's doc). Layout must match `accuracy_circle.wgsl`'s
/// `AccuracyCircle` struct exactly (`mat4x4f` then `vec4f`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct AccuracyCircleImmediate {
    transform: Mat4,
    color: [f32; 4],
}

/// Bytes of immediate data the fill/edge pipelines carry: one f32 4x4
/// matrix plus a `vec4f` tint -- same total as `BAND_OVERLAY_IMMEDIATE_BYTES`,
/// comfortably under every backend's guaranteed minimum.
pub(super) const IMMEDIATE_BYTES: u32 = 80;

/// The pass's static GPU-resident geometry: a unit disc (radius 1,
/// mesh-local) as a triangle-fan fill and a closed `LineStrip` edge, built
/// once and placed fresh per frame via `transform`.
pub(super) struct CircleMesh {
    pub fill_vertex_buffer: Buffer,
    pub fill_index_buffer: Buffer,
    pub fill_index_count: u32,
    pub edge_vertex_buffer: Buffer,
    pub edge_vertex_count: u32,
}

/// The unit circle's `SEGMENTS` ring points, mesh-local, starting at angle 0.
fn ring_vertices() -> Vec<CircleVertex> {
    (0..SEGMENTS)
        .map(|i| {
            let angle = std::f32::consts::TAU * i as f32 / SEGMENTS as f32;
            CircleVertex {
                pos: [angle.cos(), angle.sin()],
            }
        })
        .collect()
}

/// Fan vertices for the fill draw: the centre (index 0) followed by the
/// ring, so `fill_indices` can index `0, 1+i, 1+(i+1)%SEGMENTS` per triangle.
fn fill_vertices(ring: &[CircleVertex]) -> Vec<CircleVertex> {
    let mut fan = Vec::with_capacity(1 + ring.len());
    fan.push(CircleVertex { pos: [0.0, 0.0] });
    fan.extend_from_slice(ring);
    fan
}

/// Triangle-fan indices over `fill_vertices`' layout: `SEGMENTS` triangles,
/// each the centre plus one ring edge.
fn fill_indices() -> Vec<u32> {
    (0..SEGMENTS)
        .flat_map(|i| {
            let a = 1 + i;
            let b = 1 + (i + 1) % SEGMENTS;
            [0, a, b]
        })
        .collect()
}

/// `LineStrip` vertices for the edge draw: the ring with its first point
/// repeated at the end, closing the loop.
fn edge_vertices(ring: &[CircleVertex]) -> Vec<CircleVertex> {
    let mut edge = ring.to_vec();
    edge.push(ring[0]);
    edge
}

/// Builds the pass's static geometry -- called once, alongside every other
/// device-resident buffer (see `render::mod`'s `build_pipelines`).
pub(super) fn build_mesh(device: &Device) -> CircleMesh {
    let ring = ring_vertices();
    let fan = fill_vertices(&ring);
    let indices = fill_indices();
    let edge = edge_vertices(&ring);

    let fill_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Accuracy Circle Fill Vertex Buffer"),
        contents: bytemuck::cast_slice(&fan),
        usage: BufferUsages::VERTEX,
    });
    let fill_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Accuracy Circle Fill Index Buffer"),
        contents: bytemuck::cast_slice(&indices),
        usage: BufferUsages::INDEX,
    });
    let edge_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Accuracy Circle Edge Vertex Buffer"),
        contents: bytemuck::cast_slice(&edge),
        usage: BufferUsages::VERTEX,
    });

    CircleMesh {
        fill_vertex_buffer,
        fill_index_buffer,
        fill_index_count: indices.len() as u32,
        edge_vertex_buffer,
        edge_vertex_count: edge.len() as u32,
    }
}

/// Builds one of the pass's two pipelines (fill or edge), sharing the same
/// shader and immediate layout, differing only in primitive topology and
/// blend target -- both ground content, unaffected by tile ownership (see
/// `super::stencil_ignorant`).
fn build_pipeline(
    device: &Device,
    color_format: TextureFormat,
    topology: PrimitiveTopology,
    label: &str,
) -> RenderPipeline {
    let shader = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("Accuracy Circle Shader"),
        source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(
            "accuracy_circle.wgsl"
        ))),
    });

    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Accuracy Circle Pipeline Layout"),
            bind_group_layouts: &[],
            immediate_size: IMMEDIATE_BYTES,
        })),
        vertex: VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<CircleVertex>() as u64,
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
                format: color_format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: PrimitiveState {
            topology,
            ..Default::default()
        },
        multisample: wgpu::MultisampleState::default(),
        depth_stencil: Some(super::stencil_ignorant()),
        cache: None,
        multiview_mask: None,
    })
}

pub(super) fn build_fill_pipeline(device: &Device, color_format: TextureFormat) -> RenderPipeline {
    build_pipeline(
        device,
        color_format,
        PrimitiveTopology::TriangleList,
        "Accuracy Circle Fill Pipeline",
    )
}

pub(super) fn build_edge_pipeline(device: &Device, color_format: TextureFormat) -> RenderPipeline {
    build_pipeline(
        device,
        color_format,
        PrimitiveTopology::LineStrip,
        "Accuracy Circle Edge Pipeline",
    )
}

/// Placement transform for the unit-circle mesh: `camera`'s world->clip
/// matrix, translated to `world` then scaled by `radius_world` -- the same
/// translate-then-scale idiom `band_overlay_transform` applies to the unit
/// quad, applied here to the unit circle instead.
pub(super) fn transform(camera: &Camera, world: DVec2, radius_world: f64) -> Mat4 {
    let placement = DMat4::from_translation(dvec3(world.x, world.y, 0.0))
        * DMat4::from_scale(dvec3(radius_world, radius_world, 1.0));
    (camera.matrix() * placement).as_mat4()
}

/// This frame's fill draw immediate for `location`.
pub(super) fn fill_immediate(camera: &Camera, location: &LocationPuck) -> AccuracyCircleImmediate {
    AccuracyCircleImmediate {
        transform: transform(camera, location.world, location.radius_world),
        color: FILL_COLOR,
    }
}

/// This frame's edge draw immediate for `location`.
pub(super) fn edge_immediate(camera: &Camera, location: &LocationPuck) -> AccuracyCircleImmediate {
    AccuracyCircleImmediate {
        transform: transform(camera, location.world, location.radius_world),
        color: EDGE_COLOR,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{Pose, Viewport};

    fn test_camera(zoom: f64) -> Camera {
        Camera::new(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom,
                bearing: 0.0,
                pitch: 0.0,
            },
            Viewport::new(800.0, 600.0),
        )
    }

    #[test]
    fn the_ring_closes_back_onto_its_first_point() {
        let ring = ring_vertices();
        let edge = edge_vertices(&ring);
        assert_eq!(edge.len(), ring.len() + 1);
        assert_eq!(edge.first(), edge.last());
    }

    #[test]
    fn the_fan_indexes_every_ring_point_exactly_once_per_triangle() {
        let ring = ring_vertices();
        let fan = fill_vertices(&ring);
        let indices = fill_indices();
        assert_eq!(fan.len(), ring.len() + 1, "centre plus the ring");
        assert_eq!(indices.len(), ring.len() * 3);
        // Every index stays in bounds, and every triangle starts at the
        // centre (index 0).
        for tri in indices.as_chunks::<3>().0 {
            assert_eq!(tri[0], 0);
            assert!((tri[1] as usize) < fan.len());
            assert!((tri[2] as usize) < fan.len());
        }
    }

    #[test]
    fn ring_points_sit_at_unit_radius_from_the_centre() {
        let ring = ring_vertices();
        for v in &ring {
            let r = (v.pos[0] * v.pos[0] + v.pos[1] * v.pos[1]).sqrt();
            assert!((r - 1.0).abs() < 1e-5, "{v:?} at radius {r}");
        }
    }

    #[test]
    fn transform_places_the_meshs_own_centre_at_the_world_position() {
        // The mesh-local origin (the fan's own centre vertex) must land
        // exactly on `world` regardless of `radius_world` -- scale never
        // moves the origin, only translate does.
        let camera = test_camera(15.0);
        let world = DVec2::new(0.5001, 0.4998);
        for radius in [0.0, 0.0001, 0.01] {
            let want = camera.matrix() * DMat4::from_translation(dvec3(world.x, world.y, 0.0));
            let got = transform(&camera, world, radius);
            let want_translation = want.as_mat4().w_axis;
            assert!(
                (got.w_axis - want_translation).length() < 1e-4,
                "radius {radius}: {got:?} vs {want_translation:?}"
            );
        }
    }

    #[test]
    fn the_same_world_radius_reads_larger_on_screen_at_a_higher_zoom() {
        // World units are zoom-independent; the on-screen size the shared
        // camera transform gives them must still grow with zoom, exactly
        // like any other ground feature (tiles, hulls).
        let world = DVec2::new(0.5, 0.5);
        let radius_world = 0.0005;
        let ring_local = DVec2::new(1.0, 0.0);

        let mut screen_radii = Vec::new();
        for zoom in [10.0, 12.0, 14.0] {
            let camera = test_camera(zoom);
            let m = transform(&camera, world, radius_world);
            let centre = m * glam::Vec4::new(0.0, 0.0, 0.0, 1.0);
            let edge = m * glam::Vec4::new(ring_local.x as f32, ring_local.y as f32, 0.0, 1.0);
            let d = ((edge.x / edge.w - centre.x / centre.w).powi(2)
                + (edge.y / edge.w - centre.y / centre.w).powi(2))
            .sqrt();
            screen_radii.push(d);
        }
        assert!(
            screen_radii[0] < screen_radii[1] && screen_radii[1] < screen_radii[2],
            "{screen_radii:?} must strictly increase with zoom"
        );
    }

    #[test]
    fn fill_and_edge_immediates_share_the_same_placement_but_differ_in_colour() {
        let camera = test_camera(14.0);
        let location = LocationPuck {
            world: DVec2::new(0.5, 0.5),
            radius_world: 0.0002,
            heading_deg: Some(90.0),
        };
        let fill = fill_immediate(&camera, &location);
        let edge = edge_immediate(&camera, &location);
        assert_eq!(fill.transform, edge.transform);
        assert_ne!(fill.color, edge.color);
        assert_eq!(fill.color, FILL_COLOR);
        assert_eq!(edge.color, EDGE_COLOR);
    }
}
