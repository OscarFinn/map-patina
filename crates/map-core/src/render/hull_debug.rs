//! Dev-only hull debug-outline pass: draws each hull's data ring, moved
//! polygon and natural outline as bright lines, checkable by eye against the
//! shader's fill edge. Off by default.

use glam::DVec2;
use wgpu::util::DeviceExt;
use wgpu::{
    Buffer, BufferUsages, ColorTargetState, Device, FragmentState, PipelineLayoutDescriptor,
    PrimitiveState, PrimitiveTopology, RenderPipeline, RenderPipelineDescriptor,
    ShaderModuleDescriptor, ShaderSource, TextureFormat, VertexState,
};

use super::hull_outline::{OutlineElement, OutlineLoop, outline, trace_and_brush};
use super::hull_path::trace_path;
use super::hulls::Hull;

/// One line-pipeline vertex: anchor-relative position cast to f32 plus this
/// segment's debug colour, baked in per-vertex rather than a bind group.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DebugVertex {
    pos: [f32; 2],
    color: [f32; 3],
}

/// Debug outline colours, one per boundary path — bright and mutually
/// distinct so all three read clearly where they overlap on screen.
const RING_COLOR: [f32; 3] = [1.0, 1.0, 0.0]; // yellow: data ring
const NATURAL_COLOR: [f32; 3] = [1.0, 0.5, 0.0]; // orange: natural outline
const TRACE_LINE_COLOR: [f32; 3] = [1.0, 1.0, 1.0]; // white: moved polygon

/// Angular step for the natural outline's flattened arcs, degrees — dense
/// enough to read as a curve at the draw radii this app uses.
const ARC_STEP_DEG: f64 = 6.0;

/// Builds the dev debug-outline pass's render pipeline: `LineList`, 1px,
/// no width emulation. Draws within the tile pass (see `render::mod`'s
/// `encode_pass`), so it carries `depth_stencil` against that pass's
/// stencil attachment like every other pipeline drawn there.
pub(super) fn build_pipeline(device: &Device, color_format: TextureFormat) -> RenderPipeline {
    let shader = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("Hull Debug Outline Shader"),
        source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!("hull_debug.wgsl"))),
    });

    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Hull Debug Outline Pipeline"),
        layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Hull Debug Outline Pipeline Layout"),
            bind_group_layouts: &[],
            immediate_size: super::TILE_TRANSFORM_IMMEDIATE_BYTES,
        })),
        vertex: VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<DebugVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x2,
                        offset: 0,
                        shader_location: 0,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: std::mem::offset_of!(DebugVertex, color) as u64,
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
                format: color_format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: PrimitiveState {
            topology: PrimitiveTopology::LineList,
            ..Default::default()
        },
        multisample: wgpu::MultisampleState::default(),
        depth_stencil: Some(super::stencil_ignorant()),
        cache: None,
        multiview_mask: None,
    })
}

/// Debug vertices for `hulls`, anchor-relative to `anchor` — supplied by
/// the caller (the fill pass's own current reference, in practice) rather
/// than computed here, so there's only ever one anchor value for a given
/// push, not a second one this pass tracks independently. The CPU half of
/// `build_lines`, split out so it's testable without a device.
fn debug_vertices(hulls: &[Hull], anchor: DVec2) -> Vec<DebugVertex> {
    let mut vertices: Vec<DebugVertex> = Vec::new();
    for hull in hulls {
        push_loop(&mut vertices, &hull.ring, anchor, RING_COLOR);

        // The moved polygon and the stroke around it come off one path, so
        // the white loop always belongs to the orange outline drawn over it.
        let (trace, brush) = trace_and_brush(hull);
        let traced = trace_path(&hull.ring, trace);
        let moved: Vec<[f64; 2]> = traced.iter().map(|p| p.pos).collect();
        push_loop(&mut vertices, &moved, anchor, TRACE_LINE_COLOR);
        push_loop(
            &mut vertices,
            &flatten(&outline(&traced, brush, hull.fit)),
            anchor,
            NATURAL_COLOR,
        );
    }

    vertices
}

/// Builds the dev debug-outline pass's vertex buffer for `hulls`,
/// anchor-relative to `anchor`. `None` for an empty hull set — wgpu buffers
/// can't be zero-sized.
pub(super) fn build_lines(device: &Device, hulls: &[Hull], anchor: DVec2) -> Option<(Buffer, u32)> {
    let vertices = debug_vertices(hulls, anchor);
    if vertices.is_empty() {
        return None;
    }

    let count = vertices.len() as u32;
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Hull Debug Outline Vertex Buffer"),
        contents: bytemuck::cast_slice(&vertices),
        usage: BufferUsages::VERTEX,
    });
    Some((buffer, count))
}

/// Appends `points` (a closed polygon loop, world coordinates) to
/// `vertices` as `LineList` segment pairs, anchor-relative and cast to f32.
/// `< 2` points draws nothing; 2 points draws one open segment (closing it
/// would just retrace the same edge); `>= 3` closes the loop.
fn push_loop(vertices: &mut Vec<DebugVertex>, points: &[[f64; 2]], anchor: DVec2, color: [f32; 3]) {
    let n = points.len();
    if n < 2 {
        return;
    }
    for i in 0..n - 1 {
        push_segment(vertices, points[i], points[i + 1], anchor, color);
    }
    if n >= 3 {
        push_segment(vertices, points[n - 1], points[0], anchor, color);
    }
}

/// Appends the open segment `a`-`b` (world coordinates) to `vertices` as one
/// `LineList` pair, anchor-relative and cast to f32. The open form
/// `push_loop` has no way to ask for: a two-point loop retraces itself,
/// a longer one closes back to its start.
fn push_segment(
    vertices: &mut Vec<DebugVertex>,
    a: [f64; 2],
    b: [f64; 2],
    anchor: DVec2,
    color: [f32; 3],
) {
    for [x, y] in [a, b] {
        vertices.push(DebugVertex {
            pos: [(x - anchor.x) as f32, (y - anchor.y) as f32],
            color,
        });
    }
}

/// An outline loop as a closed point list: each element contributes its
/// start point, arcs their `ARC_STEP_DEG` interior samples as well. Element
/// ends are left out — the next element's start is the same point, and
/// `push_loop` supplies the closing edge.
fn flatten(outline: &OutlineLoop) -> Vec<[f64; 2]> {
    let mut pts = Vec::new();
    for element in &outline.elements {
        match *element {
            OutlineElement::Seg { a, .. } => pts.push(a),
            OutlineElement::Arc {
                centre,
                radius,
                start,
                end,
            } => {
                let sweep = end - start;
                let steps = ((sweep.abs() / ARC_STEP_DEG.to_radians()).ceil() as usize).max(1);
                pts.extend((0..steps).map(|k| {
                    let angle = start + sweep * (k as f64 / steps as f64);
                    [
                        centre[0] + angle.cos() * radius,
                        centre[1] + angle.sin() * radius,
                    ]
                }));
            }
        }
    }
    pts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_loop_skips_a_single_point() {
        let mut vertices = Vec::new();
        push_loop(&mut vertices, &[[0.0, 0.0]], DVec2::ZERO, RING_COLOR);
        assert!(vertices.is_empty());
    }

    #[test]
    fn push_loop_draws_one_segment_for_two_points_no_duplicate_close() {
        let mut vertices = Vec::new();
        push_loop(
            &mut vertices,
            &[[0.0, 0.0], [1.0, 0.0]],
            DVec2::ZERO,
            RING_COLOR,
        );
        assert_eq!(vertices.len(), 2);
    }

    #[test]
    fn push_loop_closes_a_triangle_into_three_segments() {
        let mut vertices = Vec::new();
        push_loop(
            &mut vertices,
            &[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            DVec2::ZERO,
            RING_COLOR,
        );
        assert_eq!(vertices.len(), 6); // 3 segments * 2 vertices each
    }

    #[test]
    fn push_segment_draws_one_open_anchor_relative_pair() {
        let mut vertices = Vec::new();
        push_segment(
            &mut vertices,
            [4.0, 1.0],
            [6.0, 5.0],
            DVec2::new(4.0, 1.0),
            TRACE_LINE_COLOR,
        );
        assert_eq!(vertices.len(), 2, "one segment, never closed");
        assert_eq!(vertices[0].pos, [0.0, 0.0]);
        assert_eq!(vertices[1].pos, [2.0, 4.0]);
        assert_eq!(vertices[1].color, TRACE_LINE_COLOR);
    }

    #[test]
    fn build_lines_is_none_for_an_empty_hull_set() {
        // No device needed: an empty hull set returns before touching wgpu.
        let vertices = debug_vertices(&[], DVec2::ZERO);
        assert!(vertices.is_empty());
    }
}
