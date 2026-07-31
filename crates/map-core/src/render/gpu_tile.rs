//! GPU-resident geometry for one cached tile: fill and line vertex/index buffers,
//! built once when a tile loads and dropped (freeing the GPU buffers, via `Drop`)
//! whenever `TileCache` evicts it.

use wgpu::util::DeviceExt;
use wgpu::{Buffer, BufferUsages, Device};

use crate::tiles::TileMesh;

/// One mesh kind's GPU buffers, plus the index count `draw_indexed` needs.
pub(super) struct GpuMesh {
    pub vertex_buffer: Buffer,
    pub index_buffer: Buffer,
    pub index_count: u32,
}

/// A tile's fill and line geometry, GPU-resident. Either half is `None` if that
/// mesh was empty (wgpu buffers can't be zero-sized, and there's nothing to draw
/// anyway) — a tile with no roads simply has `line: None`.
pub(super) struct GpuTile {
    pub fill: Option<GpuMesh>,
    pub line: Option<GpuMesh>,
}

impl GpuTile {
    /// Uploads `mesh`'s vertex/index data as new GPU buffers.
    pub fn upload(device: &Device, mesh: &TileMesh) -> Self {
        GpuTile {
            fill: build_gpu_mesh(device, &mesh.fill.vertices, &mesh.fill.indices, "Tile Fill"),
            line: build_gpu_mesh(device, &mesh.line.vertices, &mesh.line.indices, "Tile Line"),
        }
    }
}

fn build_gpu_mesh<V: bytemuck::Pod>(
    device: &Device,
    vertices: &[V],
    indices: &[u32],
    label: &str,
) -> Option<GpuMesh> {
    if vertices.is_empty() || indices.is_empty() {
        return None;
    }

    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(vertices),
        usage: BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(indices),
        usage: BufferUsages::INDEX,
    });

    Some(GpuMesh {
        vertex_buffer,
        index_buffer,
        index_count: indices.len() as u32,
    })
}
