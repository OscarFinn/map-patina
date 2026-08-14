// New-system hull fill — see hull_fill.rs's build_pipeline.

// Per-set placement transform: camera matrix x anchor-translation, same
// contract as hull_sdf.wgsl's.
var<immediate> transform: mat4x4f;

// Piece kinds, mirroring hull_fill.rs's own constants.
const PIECE_POLY: u32 = 0u;

// One point of a moved polygon: anchor-relative position plus the radius the
// pen strokes it at. Flat scalars, matching `FillPoint`'s `#[repr(C)]`.
struct FillPoint {
    x: f32,
    y: f32,
    r: f32,
}

// One convex stroke piece of a hull's ink: the moved polygon's interior
// (`PIECE_POLY` — `offset`/`count` index `points`, each point carrying its
// own radius) or one stroked edge (the segment `a`-`b` with a radius per
// end). Flat scalars throughout so its layout matches `FillPiece`'s
// `#[repr(C)]` byte-for-byte.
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

// Per-hull metadata: `piece_offset`/`piece_count` index this hull's run of
// `pieces`; `bbox_min`/`bbox_max` (anchor-relative, already covering every
// piece's stroke) place the instanced unit quad; `strip_depth`/`rings_q`/
// `style` bake the per-hull curve/wire values the fragment reads. Flat
// scalars, same reason as above.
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

@group(0) @binding(0) var<storage, read> points: array<FillPoint>;
@group(0) @binding(1) var<storage, read> pieces: array<FillPiece>;
@group(0) @binding(2) var<storage, read> records: array<FillRecord>;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) world_pos: vec2f,
    @location(1) @interpolate(flat) hull_index: u32,
}

// One instance per hull (`@builtin(instance_index)` indexes `records`
// directly): places the shared unit quad (0,0)-(1,1) over this hull's
// bounding box.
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

// Unsigned distance from `p` to segment `a`-`b`; to `a` for a degenerate one.
fn segment_distance(p: vec2f, a: vec2f, b: vec2f) -> f32 {
    let ab = b - a;
    let len_sq = dot(ab, ab);
    if len_sq <= 0.0 {
        return distance(p, a);
    }
    let t = clamp(dot(p - a, ab) / len_sq, 0.0, 1.0);
    return distance(p, a + ab * t);
}

// How deep `p` sits inside the moved polygon at `points[offset..offset+count]`
// — the distance to the nearest edge plus the stroke radius interpolated to
// that edge's own nearest point. Negative outside the run, where the per-edge
// capsules own the ink. Even-odd crossings decide inside, so the run may be
// non-convex: the moved points squash flat where the shape pinches.
fn poly_depth(p: vec2f, offset: u32, count: u32) -> f32 {
    var best = 3.4e38;
    var radius = 0.0;
    var inside = false;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let pa = points[offset + i];
        let pb = points[offset + (i + 1u) % count];
        let a = vec2f(pa.x, pa.y);
        let b = vec2f(pb.x, pb.y);
        let ab = b - a;
        let len_sq = dot(ab, ab);
        var t = 0.0;
        if len_sq > 0.0 {
            t = clamp(dot(p - a, ab) / len_sq, 0.0, 1.0);
        }
        let dist = distance(p, a + ab * t);
        if dist < best {
            best = dist;
            radius = mix(pa.r, pb.r, t);
        }
        if (a.y > p.y) != (b.y > p.y) {
            let x = a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x);
            if x > p.x {
                inside = !inside;
            }
        }
    }
    if inside {
        return best + radius;
    }
    return -best;
}

// How deep `p` sits inside the uneven capsule `a`-`b` with end radii
// `ra`/`rb` — the convex hull of the two end discs. Past either tangent
// contact point the nearest boundary is that end's own circle; between them
// it is the tangent line on `p`'s side, which leans in towards the narrower
// end. A segment shorter than the radii differ by has one disc swallowing
// the other, which covers the degenerate `a == b` piece (a disc) too. Ported
// from hull_outline.rs's `uneven_capsule_distance`, sign flipped.
fn capsule_depth(p: vec2f, a: vec2f, b: vec2f, ra: f32, rb: f32) -> f32 {
    let d = b - a;
    let len = length(d);
    let drop = ra - rb;
    if len <= abs(drop) {
        if ra >= rb {
            return ra - distance(p, a);
        }
        return rb - distance(p, b);
    }
    if drop == 0.0 {
        return ra - segment_distance(p, a, b);
    }

    let along = d / len;
    let lean = drop / len;
    let spread = sqrt(1.0 - lean * lean);
    let from_a = p - a;
    let reach = dot(from_a, along);
    if reach <= ra * lean {
        return ra - length(from_a);
    }
    if reach >= len + rb * lean {
        return rb - distance(p, b);
    }
    let perp = from_a.x * along.y - from_a.y * along.x;
    return ra - (reach * lean + abs(perp) * spread);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    let record = records[in.hull_index];

    // The hull is the union of its pieces, so its depth at `p` is the deepest
    // any one piece reads there; at or below 0 no piece covers `p` at all.
    var depth = -3.4e38;
    for (var i: u32 = 0u; i < record.piece_count; i = i + 1u) {
        let piece = pieces[record.piece_offset + i];
        var piece_depth: f32;
        if piece.kind == PIECE_POLY {
            piece_depth = poly_depth(in.world_pos, piece.offset, piece.count);
        } else {
            piece_depth = capsule_depth(
                in.world_pos,
                vec2f(piece.ax, piece.ay),
                vec2f(piece.bx, piece.by),
                piece.ra,
                piece.rb,
            );
        }
        depth = max(depth, piece_depth);
    }
    if depth <= 0.0 {
        discard;
    }

    // G = depth gradient (0 at boundary -> 1 at strip depth); B = quantised
    // ring count; A = style index. R untouched here (pipeline write mask) —
    // the same channels hull_sdf.wgsl writes, read by the same ramp.
    let d = clamp(depth / max(record.strip_depth, 1e-9), 0.0, 1.0);
    return vec4f(0.0, d, record.rings_q, record.style);
}
