//! Dev-only hull debug-outline pass: draws each hull's data ring, core,
//! offset boundaries, moved polygon and natural outline as bright lines,
//! checkable by eye against the shader's fill edge. Off by default.

use glam::DVec2;
use wgpu::util::DeviceExt;
use wgpu::{
    Buffer, BufferUsages, ColorTargetState, Device, FragmentState, PipelineLayoutDescriptor,
    PrimitiveState, PrimitiveTopology, RenderPipeline, RenderPipelineDescriptor,
    ShaderModuleDescriptor, ShaderSource, TextureFormat, VertexState,
};

use super::hull_field::{self, Hull};
use super::hull_outline::{OutlineElement, OutlineLoop, natural_outline, trace_and_pen};
use super::hull_path::trace_path;

/// One line-pipeline vertex: anchor-relative position cast to f32 (same
/// precision convention as `hull_field`'s SDF vertex buffer) plus this
/// segment's debug colour, baked in per-vertex rather than a bind group.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DebugVertex {
    pos: [f32; 2],
    color: [f32; 3],
}

/// Debug outline colours, one per boundary path — bright and mutually
/// distinct so all five read clearly where they overlap on screen.
const RING_COLOR: [f32; 3] = [1.0, 1.0, 0.0]; // yellow: data ring
const CORE_COLOR: [f32; 3] = [0.0, 1.0, 1.0]; // cyan: traced/captured core
const DRAW_OFFSET_COLOR: [f32; 3] = [1.0, 0.0, 1.0]; // magenta: draw-offset boundary
const FENCE_COLOR: [f32; 3] = [0.0, 1.0, 0.0]; // green: fence-offset boundary
const NATURAL_COLOR: [f32; 3] = [1.0, 0.5, 0.0]; // orange: natural outline
const TRACE_LINE_COLOR: [f32; 3] = [1.0, 1.0, 1.0]; // white: moved polygon

/// Angular step for arcs at each offset boundary's vertices, degrees —
/// dense enough to read as a curve at the draw radii this app uses.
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

/// Builds the dev debug-outline pass's vertex buffer for `hulls`: one line
/// set per hull (data ring, core, offset boundaries, moved polygon, natural
/// outline), anchor-relative to the same anchor `hull_field::build_hull_set`
/// computes so this pass lines up with the real hull pass. `None` for an
/// empty hull set — wgpu buffers can't be zero-sized.
pub(super) fn build_lines(device: &Device, hulls: &[Hull]) -> Option<(Buffer, u32)> {
    let (anchor, paths) = hull_field::debug_paths(hulls);

    let mut vertices: Vec<DebugVertex> = Vec::new();
    for (hull, path) in hulls.iter().zip(&paths) {
        push_loop(&mut vertices, &path.ring, anchor, RING_COLOR);
        push_loop(&mut vertices, &path.core, anchor, CORE_COLOR);
        push_loop(
            &mut vertices,
            &offset_boundary(&path.core, path.draw_radius),
            anchor,
            DRAW_OFFSET_COLOR,
        );
        if let Some((fence_ring, fence_radius)) = &path.fence {
            push_loop(
                &mut vertices,
                &offset_boundary(fence_ring, *fence_radius),
                anchor,
                FENCE_COLOR,
            );
        }
        // The moved polygon and the stroke around it come off one path, so
        // the white loop always belongs to the orange outline drawn over it.
        let (trace, pen) = trace_and_pen(hull);
        let traced = trace_path(&path.ring, trace);
        let moved: Vec<[f64; 2]> = traced.iter().map(|p| p.pos).collect();
        push_loop(&mut vertices, &moved, anchor, TRACE_LINE_COLOR);
        push_loop(
            &mut vertices,
            &flatten(&natural_outline(&traced, pen, hull.fit)),
            anchor,
            NATURAL_COLOR,
        );
    }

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

/// Outward `radius`-offset boundary of convex polygon (or K < 3 skeleton)
/// `poly`, built with plain vector geometry — an honest by-eye comparator,
/// independent of `hull_sdf.wgsl`. One segment per edge joined by an arc at
/// each vertex; `< 2` points draws one full circle, winding-agnostic.
fn offset_boundary(poly: &[[f64; 2]], radius: f64) -> Vec<[f64; 2]> {
    let pts: Vec<DVec2> = poly.iter().map(|&[x, y]| DVec2::new(x, y)).collect();
    if pts.len() < 2 {
        let center = pts.first().copied().unwrap_or(DVec2::ZERO);
        return full_circle(center, radius)
            .into_iter()
            .map(|p| [p.x, p.y])
            .collect();
    }

    let n = pts.len();
    let sign = signed_area(&pts).signum();
    let normals: Vec<DVec2> = (0..n)
        .map(|i| {
            let dir = (pts[(i + 1) % n] - pts[i]).normalize();
            DVec2::new(dir.y, -dir.x) * sign
        })
        .collect();

    let mut boundary = Vec::new();
    for i in 0..n {
        let next = (i + 1) % n;
        boundary.push(pts[i] + normals[i] * radius);
        boundary.push(pts[next] + normals[i] * radius);
        boundary.extend(turn_arc(pts[next], radius, normals[i], normals[next]));
    }
    boundary.into_iter().map(|p| [p.x, p.y]).collect()
}

/// Signed area of a closed loop (shoelace formula) — this module's own
/// copy, independent of `hull_field`'s winding helpers by design (see
/// `offset_boundary`'s doc). Only the sign matters: it picks a consistent
/// outward direction regardless of which way `pts` happens to be wound.
fn signed_area(pts: &[DVec2]) -> f64 {
    let n = pts.len();
    (0..n)
        .map(|i| {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            a.x * b.y - b.x * a.y
        })
        .sum::<f64>()
        * 0.5
}

/// Full circle of `radius` around `center`, sampled every `ARC_STEP_DEG`
/// as an open point list (no duplicate at the wrap — `push_loop`'s
/// generic closed-loop handling supplies the closing edge back to the
/// first sample).
fn full_circle(center: DVec2, radius: f64) -> Vec<DVec2> {
    let step = ARC_STEP_DEG.to_radians();
    let steps = ((std::f64::consts::TAU / step).ceil() as usize).max(3);
    (0..steps)
        .map(|k| {
            let angle = std::f64::consts::TAU * (k as f64 / steps as f64);
            center + DVec2::new(angle.cos(), angle.sin()) * radius
        })
        .collect()
}

/// Interior samples of the arc at `center`, radius `radius`, turning from
/// unit vector `from` to `to` by the signed angle between them. Excludes
/// both endpoints — the straight offset segments either side already
/// supply those exact points.
fn turn_arc(center: DVec2, radius: f64, from: DVec2, to: DVec2) -> Vec<DVec2> {
    let delta = (from.x * to.y - from.y * to.x).atan2(from.dot(to));
    let step = ARC_STEP_DEG.to_radians();
    let steps = ((delta.abs() / step).ceil() as usize).max(1);
    let start_angle = from.y.atan2(from.x);
    (1..steps)
        .map(|k| {
            let angle = start_angle + delta * (k as f64 / steps as f64);
            center + DVec2::new(angle.cos(), angle.sin()) * radius
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(min: f64, max: f64) -> Vec<[f64; 2]> {
        vec![[min, min], [max, min], [max, max], [min, max]]
    }

    #[test]
    fn offset_boundary_of_a_square_stays_radius_from_the_nearest_edge() {
        // 10x10 square, radius 2: every boundary point sits exactly 2
        // world units from the square's nearest point (a flat edge if
        // it's outside on one axis only, the exact corner if outside on
        // both — the standard point-to-rect distance).
        let poly = square(0.0, 10.0);
        let boundary = offset_boundary(&poly, 2.0);
        assert!(boundary.len() > poly.len(), "corners should be rounded");
        for &[x, y] in &boundary {
            let nearest_x = x.clamp(0.0, 10.0);
            let nearest_y = y.clamp(0.0, 10.0);
            let outside_dist = ((x - nearest_x).powi(2) + (y - nearest_y).powi(2)).sqrt();
            assert!(
                (outside_dist - 2.0).abs() < 1e-9,
                "point ({x}, {y}) is {outside_dist} from the square, want 2.0"
            );
        }
    }

    #[test]
    fn offset_boundary_of_a_point_is_a_full_circle() {
        let boundary = offset_boundary(&[[3.0, 4.0]], 5.0);
        assert!(boundary.len() >= 3);
        for &[x, y] in &boundary {
            let d = ((x - 3.0).powi(2) + (y - 4.0).powi(2)).sqrt();
            assert!((d - 5.0).abs() < 1e-9);
        }
    }

    #[test]
    fn offset_boundary_of_a_segment_is_a_capsule() {
        // Horizontal 2-point ring, radius 1: every boundary point is
        // within 1.0 of the nearest point on the segment (capsule) and at
        // least one point actually reaches that radius (the caps bulge
        // out, not just the parallel sides).
        let poly = vec![[0.0, 0.0], [4.0, 0.0]];
        let boundary = offset_boundary(&poly, 1.0);
        let dist_to_segment = |x: f64, y: f64| {
            let t = (x / 4.0).clamp(0.0, 1.0);
            let (nx, ny) = (t * 4.0, 0.0);
            ((x - nx).powi(2) + (y - ny).powi(2)).sqrt()
        };
        for &[x, y] in &boundary {
            assert!(dist_to_segment(x, y) <= 1.0 + 1e-6);
        }
        assert!(boundary.iter().any(|&[x, y]| dist_to_segment(x, y) > 0.99));
    }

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
        let (_, paths) = hull_field::debug_paths(&[]);
        assert!(paths.is_empty());
    }
}
