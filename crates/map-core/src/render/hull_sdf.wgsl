// Hull pass — see hull_field.rs's build_pipeline.

// Per-set placement transform: camera matrix x anchor-translation, same
// contract as strength.wgsl's.
var<immediate> transform: mat4x4f;

// Per-hull metadata: `offset`/`count` index this hull's ring within
// `vertices`; `bbox_min`/`bbox_max` (anchor-relative, already inflated by
// `radius`) place the instanced unit quad; `strip_depth`/`rings_q`/`style`/
// `radius` bake the per-hull curve/wire/shape values this shader's fragment
// reads. `fence_offset`/`fence_count` index the optional fence ring the same
// way, right after this hull's core points; `fence_count == 0` means no
// fence. Flat scalars throughout (no vec2/vec4 members) so its layout
// matches `HullRecord`'s `#[repr(C)]` byte-for-byte with no host/device
// padding mismatch to reason about.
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
    fence_offset: u32,
    fence_count: u32,
    fence_radius: f32,
}

@group(0) @binding(0) var<storage, read> vertices: array<vec2f>;
@group(0) @binding(1) var<storage, read> records: array<HullRecord>;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) world_pos: vec2f,
    @location(1) @interpolate(flat) hull_index: u32,
}

// One instance per hull (`@builtin(instance_index)` indexes `records`
// directly — no per-vertex hull-index attribute needed): places the shared
// unit quad (0,0)-(1,1) over this hull's bounding box.
@vertex
fn vs_main(@location(0) unit_pos: vec2f, @builtin(instance_index) hull_index: u32) -> VsOut {
    let record = records[hull_index];
    let bbox_min = vec2f(record.bbox_min_x, record.bbox_min_y);
    let bbox_max = vec2f(record.bbox_max_x, record.bbox_max_y);
    let world_pos = mix(bbox_min, bbox_max, unit_pos);

    var out: VsOut;
    out.pos = transform * vec4f(world_pos, 0.0, 1.0);
    out.world_pos = world_pos;
    out.hull_index = hull_index;
    return out;
}

// Unsigned distance from `p` to segment `a`-`b`.
fn segment_distance(p: vec2f, a: vec2f, b: vec2f) -> f32 {
    let ab = b - a;
    let t = clamp(dot(p - a, ab) / dot(ab, ab), 0.0, 1.0);
    return distance(p, a + ab * t);
}

struct PolyEval {
    edge_dist: f32,
    inside: bool,
}

// Exact convex-polygon SDF for the ring at `vertices[offset..offset+count]`:
// unsigned = min distance to each edge segment; inside = conjunction of
// half-plane tests (the ring winds CCW — see hull_field.rs's
// normalize_winding/edge_inward_normals — so the interior sits left of every
// directed edge). Loop bound is the ring's own vertex count, no fixed
// unroll cap. count == 1 (circle) needs its own branch: the loop's
// degenerate a==b segment divides by zero; count == 2 (capsule) needs
// none — a 2-point "polygon" never satisfies the half-plane conjunction off
// its own segment, so every fragment falls through to the caller's
// r-comparison, which is exactly a capsule's SDF. Shared by the draw
// polygon and the optional fence polygon (`fs_main`).
fn poly_eval(p: vec2f, offset: u32, count: u32) -> PolyEval {
    var edge_dist = 3.4e38;
    var inside = true;
    if count == 1u {
        edge_dist = distance(p, vertices[offset]);
        inside = false;
    } else {
        for (var i: u32 = 0u; i < count; i = i + 1u) {
            let a = vertices[offset + i];
            let b = vertices[offset + (i + 1u) % count];
            edge_dist = min(edge_dist, segment_distance(p, a, b));
            let edge = b - a;
            let cross = edge.x * (p.y - a.y) - edge.y * (p.x - a.x);
            inside = inside && cross >= 0.0;
        }
    }
    return PolyEval(edge_dist, inside);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    let record = records[in.hull_index];

    // Rounding radius (plan §2): interior depth = polygon depth + r,
    // inflation ring = r - outside distance, else discard.
    let draw = poly_eval(in.world_pos, record.offset, record.count);
    let r = record.radius;
    var draw_depth: f32;
    if draw.inside {
        draw_depth = draw.edge_dist + r;
    } else if draw.edge_dist < r {
        draw_depth = r - draw.edge_dist;
    } else {
        discard;
    }

    // Fence clip: the data ring dilated by
    // the hull's clearance budget, bounding the drawn shape so neighbours
    // never overlap. fence_count > 0u implies >= 3 — fences only exist for
    // real rings, see hull_field.rs's build_records.
    var depth = draw_depth;
    if record.fence_count > 0u {
        let fence = poly_eval(in.world_pos, record.fence_offset, record.fence_count);
        let fr = record.fence_radius;
        var fence_depth: f32;
        if fence.inside {
            fence_depth = fence.edge_dist + fr;
        } else if fence.edge_dist < fr {
            fence_depth = fr - fence.edge_dist;
        } else {
            discard;
        }
        depth = min(draw_depth, fence_depth);
    }

    // G = edge-distance gradient (0 at boundary -> 1 at strip depth); B =
    // quantised ring count; A = style index. R untouched here (pipeline
    // write mask).
    let d = clamp(depth / max(record.strip_depth, 1e-9), 0.0, 1.0);
    return vec4f(0.0, d, record.rings_q, record.style);
}
