//! Patina strength field: cell mesh build, the RGBA8 screen-sized offscreen
//! target the strength pass renders into, and the bind group the tile fill/
//! line shaders sample it through.

use glam::{DMat4, DVec2, Mat4, dvec3};
use wgpu::util::DeviceExt;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, Buffer, BufferUsages, ColorTargetState,
    Device, Extent3d, FragmentState, PipelineLayoutDescriptor, RenderPipeline,
    RenderPipelineDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages,
    TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
    TextureView, TextureViewDimension, VertexState,
};

use crate::camera::Camera;

/// Offscreen texture format the strength pass renders into and the tile
/// shaders sample. Four channels: R = patina strength (this module's
/// pipeline), G = hull edge-distance gradient, B = hull ring count
/// (quantised), A = hull style index (`hull_field`'s pipeline, same target,
/// disjoint write mask).
pub(super) const STRENGTH_FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;

/// One strength-field cell: a boundary ring (normalized-mercator world
/// coords, convex, >= 3 points) plus a 0-255 strength. The app supplies
/// these — H3 cell boundaries in production — but this type carries no
/// knowledge of that; it's just a ring and a strength.
#[derive(Clone, Debug, PartialEq)]
pub struct PatinaCell {
    pub ring: Vec<[f64; 2]>,
    pub strength: u8,
}

/// Strength-field vertex: anchor-relative position + baked 0-1 strength
/// (`PatinaCell::strength / 255`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct CellVertex {
    pos: [f32; 2],
    strength: f32,
}

/// One cell set's GPU-resident mesh: every cell's ring fan-triangulated into
/// one shared vertex/index buffer pair.
pub(super) struct PatinaMesh {
    pub vertex_buffer: Buffer,
    pub index_buffer: Buffer,
    pub index_count: u32,
}

/// Centroid of every ring point across `cells` — the shared f64 anchor a
/// cell set's mesh is built relative to. `DVec2::ZERO` for an empty set
/// (meaningless there: no mesh is built).
fn centroid(cells: &[PatinaCell]) -> DVec2 {
    let mut sum = DVec2::ZERO;
    let mut count = 0usize;
    for cell in cells {
        for &[x, y] in &cell.ring {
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

/// Fan-triangulates every cell's ring (convex, indices `0, i, i+1` per cell)
/// into one combined vertex/index list, anchor-relative f32 positions.
fn build_vertices_indices(cells: &[PatinaCell], anchor: DVec2) -> (Vec<CellVertex>, Vec<u32>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for cell in cells {
        let base = vertices.len() as u32;
        let strength = cell.strength as f32 / 255.0;
        for &[x, y] in &cell.ring {
            vertices.push(CellVertex {
                pos: [(x - anchor.x) as f32, (y - anchor.y) as f32],
                strength,
            });
        }
        let n = cell.ring.len() as u32;
        for i in 1..n.saturating_sub(1) {
            indices.extend_from_slice(&[base, base + i, base + i + 1]);
        }
    }
    (vertices, indices)
}

/// Builds `cells`' GPU-resident mesh plus the anchor it's relative to.
/// `None` mesh for an empty set (wgpu buffers can't be zero-sized, and
/// there's nothing to draw anyway — the strength pass then just clears).
pub(super) fn build_patina_mesh(
    device: &Device,
    cells: &[PatinaCell],
) -> (Option<PatinaMesh>, DVec2) {
    let anchor = centroid(cells);
    let (vertices, indices) = build_vertices_indices(cells, anchor);
    if indices.is_empty() {
        return (None, anchor);
    }

    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Patina Cell Vertex Buffer"),
        contents: bytemuck::cast_slice(&vertices),
        usage: BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Patina Cell Index Buffer"),
        contents: bytemuck::cast_slice(&indices),
        usage: BufferUsages::INDEX,
    });

    (
        Some(PatinaMesh {
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
        }),
        anchor,
    )
}

/// Placement transform for the strength pass: camera matrix x anchor
/// translation, f64 then cast — `render::mod`'s `tile_transform` pattern,
/// one shared anchor for the whole cell set instead of one per tile.
pub(super) fn patina_transform(camera: &Camera, anchor: DVec2) -> Mat4 {
    let translation = DMat4::from_translation(dvec3(anchor.x, anchor.y, 0.0));
    (camera.matrix() * translation).as_mat4()
}

/// Creates the screen-sized RGBA8 strength render target at `width`x`height`
/// physical px — mirrors `create_stencil_view`; (re)allocated on init and
/// resize. Usable both as a render attachment (the strength pass writes it)
/// and a sampled texture (the tile shaders read it).
fn create_strength_view(device: &Device, width: u32, height: u32) -> TextureView {
    let texture = device.create_texture(&TextureDescriptor {
        label: Some("Strength Field Texture"),
        size: Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: STRENGTH_FORMAT,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    texture.create_view(&Default::default())
}

/// Bind group layout for the strength texture the tile fill/line shaders
/// sample: fragment-only, texture with no sampler (`textureLoad` needs
/// none) — built once, shared by every bind group `create_strength_target`
/// produces.
pub(super) fn bind_group_layout(device: &Device) -> BindGroupLayout {
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("Strength Field Bind Group Layout"),
        entries: &[BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: false },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    })
}

/// Creates the strength view and the bind group referencing it together —
/// a pairing that must never drift apart (a stale bind group after resize
/// is the classic bug here), so every call site rebuilds both from this one
/// helper: init (surface and offscreen) and `Engine::resize`.
pub(super) fn create_strength_target(
    device: &Device,
    width: u32,
    height: u32,
    layout: &BindGroupLayout,
) -> (TextureView, BindGroup) {
    let view = create_strength_view(device, width, height);
    let bind_group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("Strength Field Bind Group"),
        layout,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: BindingResource::TextureView(&view),
        }],
    });
    (view, bind_group)
}

/// Builds the strength pass's own render pipeline: transforms + writes
/// strength into R only (write mask) — G/B/A are `hull_field`'s pipeline's
/// channels, drawn separately into this same target. No depth/stencil (the
/// pass carries no such attachment), replace blend (each cell's texel is
/// this frame's only write). Immediate block is the same size as the tile
/// pipelines' (one `mat4x4f` transform — see
/// `super::TILE_TRANSFORM_IMMEDIATE_BYTES`).
pub(super) fn build_pipeline(device: &Device) -> RenderPipeline {
    let shader = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("Strength Field Shader"),
        source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!("strength.wgsl"))),
    });

    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Strength Field Pipeline"),
        layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Strength Field Pipeline Layout"),
            bind_group_layouts: &[],
            immediate_size: super::TILE_TRANSFORM_IMMEDIATE_BYTES,
        })),
        vertex: VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<CellVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x2,
                        offset: 0,
                        shader_location: 0,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32,
                        offset: std::mem::offset_of!(CellVertex, strength) as u64,
                        shader_location: 1,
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
                write_mask: wgpu::ColorWrites::RED,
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
    fn strength_format_is_four_channel() {
        // R = patina strength (cells); G/B/A = the hull system (hull_field).
        assert_eq!(STRENGTH_FORMAT, TextureFormat::Rgba8Unorm);
    }

    #[test]
    fn cell_vertex_layout_is_pinned() {
        assert_eq!(
            size_of::<CellVertex>(),
            12,
            "pos: [f32;2] (8B) + strength: f32 (4B)"
        );
        assert_eq!(std::mem::offset_of!(CellVertex, pos), 0);
        assert_eq!(std::mem::offset_of!(CellVertex, strength), 8);
    }

    #[test]
    fn centroid_of_empty_set_is_zero() {
        assert_eq!(centroid(&[]), DVec2::ZERO);
    }

    #[test]
    fn centroid_averages_every_ring_point_across_every_cell() {
        let cells = [
            PatinaCell {
                ring: vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]],
                strength: 100,
            },
            PatinaCell {
                ring: vec![[4.0, 4.0]],
                strength: 200,
            },
        ];
        // (0+2+2+4)/4 = 2, (0+0+2+4)/4 = 1.5
        assert_eq!(centroid(&cells), DVec2::new(2.0, 1.5));
    }

    #[test]
    fn empty_cell_set_builds_no_mesh() {
        let (vertices, indices) = build_vertices_indices(&[], DVec2::ZERO);
        assert!(vertices.is_empty());
        assert!(indices.is_empty());
    }

    #[test]
    fn a_hexagon_fan_triangulates_into_four_triangles() {
        let ring: Vec<[f64; 2]> = (0..6)
            .map(|i| {
                let a = (i as f64) * std::f64::consts::TAU / 6.0;
                [a.cos(), a.sin()]
            })
            .collect();
        let cells = [PatinaCell {
            ring,
            strength: 255,
        }];
        let (vertices, indices) = build_vertices_indices(&cells, DVec2::ZERO);

        assert_eq!(vertices.len(), 6);
        assert!(vertices.iter().all(|v| v.strength == 1.0));
        assert_eq!(indices.len(), 4 * 3, "hexagon fan = 4 triangles");
        assert_eq!(indices[0..3], [0, 1, 2]);
        assert_eq!(indices[9..12], [0, 4, 5]);
    }

    #[test]
    fn a_two_cell_set_offsets_the_second_cells_indices_by_the_firsts_vertex_count() {
        let cells = [
            PatinaCell {
                ring: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
                strength: 0,
            },
            PatinaCell {
                ring: vec![[5.0, 5.0], [6.0, 5.0], [6.0, 6.0]],
                strength: 255,
            },
        ];
        let (vertices, indices) = build_vertices_indices(&cells, DVec2::ZERO);

        assert_eq!(vertices.len(), 6);
        assert_eq!(indices, vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn vertices_are_anchor_relative() {
        let cells = [PatinaCell {
            ring: vec![[10.0, 10.0], [11.0, 10.0], [11.0, 11.0]],
            strength: 128,
        }];
        let anchor = DVec2::new(10.0, 10.0);
        let (vertices, _) = build_vertices_indices(&cells, anchor);

        assert_eq!(vertices[0].pos, [0.0, 0.0]);
        assert_eq!(vertices[1].pos, [1.0, 0.0]);
        assert_eq!(vertices[2].pos, [1.0, 1.0]);
    }
}
