// Hull pass — see hull_field.rs's build_pipeline.

// Per-set placement transform: camera matrix x anchor-translation, same
// contract as strength.wgsl's.
var<immediate> transform: mat4x4f;

// Per-hull metadata: `offset`/`count` index this hull's ring within
// `vertices`; `bbox_min`/`bbox_max` (anchor-relative, already inflated by
// `radius`) place the instanced unit quad; `strip_depth`/`rings_q`/`style`/
// `radius` bake the per-hull curve/wire/shape values this shader's fragment
// reads. Flat scalars throughout (no vec2/vec4 members) so its layout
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

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    let record = records[in.hull_index];

    // Exact convex-polygon SDF: unsigned = min distance to each edge
    // segment; inside = conjunction of half-plane tests (the ring winds
    // CCW — see hull_field.rs's normalize_winding/edge_inward_normals — so
    // the interior sits left of every directed edge). Loop bound is the
    // hull's own vertex count, no fixed unroll cap. K = 1 (circle) needs
    // its own branch: the loop's degenerate a==b segment divides by zero;
    // K = 2 (capsule) needs none — a 2-point "polygon" never satisfies the
    // half-plane conjunction off its own segment, so every fragment falls
    // through to the r-comparison branch below, which is exactly a
    // capsule's SDF.
    var edge_dist = 3.4e38;
    var inside = true;
    if record.count == 1u {
        edge_dist = distance(in.world_pos, vertices[record.offset]);
        inside = false;
    } else {
        for (var i: u32 = 0u; i < record.count; i = i + 1u) {
            let a = vertices[record.offset + i];
            let b = vertices[record.offset + (i + 1u) % record.count];
            edge_dist = min(edge_dist, segment_distance(in.world_pos, a, b));
            let edge = b - a;
            let cross = edge.x * (in.world_pos.y - a.y) - edge.y * (in.world_pos.x - a.x);
            inside = inside && cross >= 0.0;
        }
    }

    // Rounding radius (plan §2): interior depth = polygon depth + r,
    // inflation ring = r - outside distance, else discard.
    let r = record.radius;
    var depth: f32;
    if inside {
        depth = edge_dist + r;
    } else if edge_dist < r {
        depth = r - edge_dist;
    } else {
        discard;
    }

    // G = edge-distance gradient (0 at boundary -> 1 at strip depth); B =
    // quantised ring count; A = style index. R untouched here (pipeline
    // write mask).
    let d = clamp(depth / max(record.strip_depth, 1e-9), 0.0, 1.0);
    return vec4f(0.0, d, record.rings_q, record.style);
}
