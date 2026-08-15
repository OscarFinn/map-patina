//! Hull fill: each hull's trace path resolved to flat GPU stroke pieces,
//! plus the pass that fills them per pixel as the deepest piece.

use bytemuck::Zeroable;
use glam::DVec2;
use wgpu::util::DeviceExt;
use wgpu::{
    Buffer, BufferUsages, ColorTargetState, Device, FragmentState, PipelineLayoutDescriptor,
    RenderPipeline, RenderPipelineDescriptor, ShaderModuleDescriptor, ShaderSource, VertexState,
};

use super::hull_outline::{Piece, stroke_pieces, trace_and_brush};
use super::hull_path::trace_path;
use super::hulls::{Hull, bake_rings_q};
use super::strength_field::STRENGTH_FORMAT;

/// Piece kinds, mirroring `hull_fill.wgsl`'s own constants.
const PIECE_POLY: u32 = 0;
const PIECE_CAPSULE: u32 = 1;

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

/// Per-hull fill record: `piece_offset`/`piece_count` index this hull's run
/// in the piece buffer; `bbox_min`/`bbox_max` (anchor-relative) place the
/// instanced quad; `strip_depth`/`rings_q`/`style` bake the curve/wire
/// values the fragment reads. Flat scalars, same reason as `FillPiece`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct FillRecord {
    piece_offset: u32,
    piece_count: u32,
    strip_depth: f32,
    rings_q: f32,
    style: f32,
    bbox_min_x: f32,
    bbox_min_y: f32,
    bbox_max_x: f32,
    bbox_max_y: f32,
}

/// One hull set's GPU-resident fill resources: the flat anchor-relative
/// point buffer, the piece buffer and one `FillRecord` per hull, bound as
/// `bind_group_layout` expects.
pub(super) struct HullFillSet {
    // Held only so the wgpu resources outlive `bind_group`'s use each frame —
    // never read directly (`render::mod`'s offscreen-target texture/view
    // pairing follows the same belt-and-braces convention).
    #[allow(dead_code)]
    point_buffer: Buffer,
    #[allow(dead_code)]
    piece_buffer: Buffer,
    #[allow(dead_code)]
    record_buffer: Buffer,
    pub bind_group: wgpu::BindGroup,
    pub hull_count: u32,
}

/// CPU mirror of `hull_fill.wgsl`'s `poly_depth`: how deep `p` sits inside a
/// moved polygon's interior — nearest-edge distance plus the stroke radius
/// interpolated to that edge's nearest point; negative outside the run.
/// Even-odd crossings decide inside, so the run may be non-convex.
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

/// Pure CPU-side fill build: per-hull trace path, fit-resolved stroke pieces (`hull_outline::stroke_pieces`, shared
/// with the outline walk), and the flat point/piece/record arrays `build_fill_set` uploads verbatim.
/// `anchor` matches the hull pass's own so both fills place identically.
/// Strip depth is the deepest ink the pieces reach — what the fragment's gradient saturates against.
fn build_records(
    hulls: &[Hull],
    anchor: DVec2,
) -> (Vec<FillPoint>, Vec<FillPiece>, Vec<FillRecord>) {
    let mut points: Vec<FillPoint> = Vec::new();
    let mut pieces: Vec<FillPiece> = Vec::new();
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
        let mut strip_depth = 0.0f64;

        for piece in stroke_pieces(&path, brush, hull.fit) {
            match piece {
                Piece::Poly { pts, radii } => {
                    let offset = points.len() as u32;
                    for (&p, &r) in pts.iter().zip(&radii) {
                        points.push(local(p, r));
                        grow(&mut min, &mut max, p, r);
                    }
                    let run = &points[offset as usize..];
                    let centre = run.iter().fold(DVec2::ZERO, |acc, q| {
                        acc + DVec2::new(q.x as f64, q.y as f64)
                    }) / run.len() as f64;
                    strip_depth = strip_depth.max(poly_depth(centre, run));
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
                    strip_depth = strip_depth.max(ra.max(rb));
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

        records.push(FillRecord {
            piece_offset,
            piece_count: pieces.len() as u32 - piece_offset,
            strip_depth: strip_depth as f32,
            rings_q: bake_rings_q(hull.rings),
            style: hull.style as f32 / 255.0,
            bbox_min_x: bbox_min.x,
            bbox_min_y: bbox_min.y,
            bbox_max_x: bbox_max.x,
            bbox_max_y: bbox_max.y,
        });
    }

    (points, pieces, records)
}

/// Bind group layout for the fill pass's three storage buffers: point list
/// and piece list (fragment-only, for the per-piece depth loop) and the
/// per-hull record list (vertex needs it for bbox placement, fragment for
/// the rest). All read-only.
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
        ],
    })
}

/// Builds `hulls`' fill GPU resources, anchor-relative to `anchor`. `None`
/// for an empty set (nothing to draw, and storage buffers can't be
/// zero-sized).
pub(super) fn build_fill_set(
    device: &Device,
    hulls: &[Hull],
    anchor: DVec2,
    bind_group_layout: &wgpu::BindGroupLayout,
) -> Option<HullFillSet> {
    if hulls.is_empty() {
        return None;
    }
    let (mut points, mut pieces, records) = build_records(hulls, anchor);
    // A set of nothing but capsules has no polygon points, and a set of empty
    // rings no pieces — neither can be a zero-sized buffer, so pad with one
    // element the records never index.
    if points.is_empty() {
        points.push(FillPoint::zeroed());
    }
    if pieces.is_empty() {
        pieces.push(FillPiece::zeroed());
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
        ],
    });

    Some(HullFillSet {
        point_buffer,
        piece_buffer,
        record_buffer,
        bind_group,
        hull_count: hulls.len() as u32,
    })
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
        let (points, pieces, records) = build_records(&[dialled(hull, fit, spread)], DVec2::ZERO);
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
            size_of::<FillRecord>(),
            36,
            "piece_offset+count (8B) + strip_depth+rings_q+style (12B) + bbox (16B)"
        );
        assert_eq!(std::mem::offset_of!(FillRecord, piece_offset), 0);
        assert_eq!(std::mem::offset_of!(FillRecord, piece_count), 4);
        assert_eq!(std::mem::offset_of!(FillRecord, strip_depth), 8);
        assert_eq!(std::mem::offset_of!(FillRecord, rings_q), 12);
        assert_eq!(std::mem::offset_of!(FillRecord, style), 16);
        assert_eq!(std::mem::offset_of!(FillRecord, bbox_min_x), 20);
        assert_eq!(std::mem::offset_of!(FillRecord, bbox_max_y), 32);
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
                let (points, pieces, records) =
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
                let (points, pieces, _) = build_records(&[dialled(&hull, fit, 1.0)], DVec2::ZERO);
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
        let (points, _, _) = build_records(&[dialled(&hull, fit, SPREAD)], DVec2::ZERO);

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
        let (points, pieces, records) =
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
                let (points, pieces, records) =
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
            let (points, pieces, records) = build_records(&[dialled(&hull, fit, 1.0)], DVec2::ZERO);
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
            let (points, pieces, records) = build_records(&[dialled(&hull, fit, 1.0)], DVec2::ZERO);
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
            let (points, pieces, records) = build_records(&[dialled(&hull, fit, 1.0)], DVec2::ZERO);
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
                    let (points, pieces, records) =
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
    fn the_ink_always_reaches_the_strip_depth_it_is_measured_against() {
        // `d` has to saturate somewhere, so strip depth may never overshoot the
        // ink. Each max term is realised at a point of its own piece — the
        // interior run's centroid, a capsule's end centres — so probing those
        // bounds the whole shape without a grid.
        for ring in sweep_rings() {
            for &half in &[1.0, 1.5, 2.0] {
                for fit in [HullFit::Consistent, HullFit::Adjusting] {
                    let hull = hull_with(ring.clone(), half);
                    let (points, pieces, records) =
                        build_records(&[dialled(&hull, fit, 1.0)], DVec2::ZERO);
                    let record = records[0];
                    let strip = record.strip_depth as f64;
                    assert!(strip > 0.0, "ring {ring:?}: no strip depth");

                    let mut probes: Vec<DVec2> = Vec::new();
                    for piece in &pieces {
                        if piece.kind == PIECE_POLY {
                            let run = &points[piece.offset as usize..][..piece.count as usize];
                            let sum = run.iter().fold(DVec2::ZERO, |acc, q| {
                                acc + DVec2::new(q.x as f64, q.y as f64)
                            });
                            probes.push(sum / run.len() as f64);
                        } else {
                            probes.push(DVec2::new(piece.ax as f64, piece.ay as f64));
                            probes.push(DVec2::new(piece.bx as f64, piece.by as f64));
                        }
                    }
                    let deepest = probes
                        .iter()
                        .map(|&p| hull_depth(p, &record, &pieces, &points))
                        .fold(f64::NEG_INFINITY, f64::max);
                    assert!(
                        deepest >= strip - 1e-6,
                        "ring {ring:?} brush {half}: ink reaches \
                         {deepest}, strip {strip}"
                    );
                }
            }
        }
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
        let (_, pieces, records) = build_records(&hulls, DVec2::ZERO);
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
        let (_, pieces, records) = build_records(&hulls, DVec2::ZERO);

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
        let (_, pieces, records) = build_records(&hulls, DVec2::ZERO);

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
        let (points, pieces, records) =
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
        let (points, pieces, records) =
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
        let (points, pieces, records) =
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
        let (points, pieces, records) =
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
        let (points, pieces, records) = build_records(&hulls, DVec2::ZERO);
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
    fn the_gradient_matches_the_pieces_depth_where_it_is_read() {
        // Coverage aside, the value written is what the ramp reads: depth over
        // the hull's own strip depth, clamped.
        let hulls = scene();
        let (points, pieces, records) = build_records(&hulls, DVec2::ZERO);
        let (data, bytes_per_row) = pollster::block_on(render_fill_offscreen(&hulls));

        // 8-bit quantisation (+/- 1 step) plus f32 rounding slack.
        const TOLERANCE: f64 = 2.5 / 255.0;
        let band = 1.5 / SCALE;
        let mut checked = 0usize;
        for row in (0..SIZE).step_by(8) {
            for col in (0..SIZE).step_by(8) {
                let p = test_world_point(col, row);
                let hits: Vec<(f64, f32)> = records
                    .iter()
                    .map(|record| (hull_depth(p, record, &pieces, &points), record.strip_depth))
                    .filter(|hit| hit.0 > band)
                    .collect();
                // One writer only: hulls overdraw each other in list order,
                // so a shared texel carries the last one's value, not the
                // deepest.
                let [(depth, strip)] = hits[..] else { continue };
                let expected = (depth / strip as f64).clamp(0.0, 1.0);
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
