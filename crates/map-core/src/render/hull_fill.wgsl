// Hull fill pass — see hull_fill.rs's build_pipeline.

// Per-set placement transform: camera matrix x anchor-translation, same
// contract as strength.wgsl's.
var<immediate> transform: mat4x4f;

// Piece kinds, mirroring hull_fill.rs's own constants.
const PIECE_POLY: u32 = 0u;

// Outline element kinds, mirroring hull_fill.rs's own constants.
const ELEM_SEG: u32 = 0u;

const TAU: f32 = 6.283185307179586;

// One point of a moved polygon: anchor-relative position plus the radius the
// brush strokes it at. Flat scalars, matching `FillPoint`'s `#[repr(C)]`.
struct FillPoint {
    x: f32,
    y: f32,
    r: f32,
}

// One convex stroke piece of a hull's ink: the moved polygon's interior
// (`PIECE_POLY` — `offset`/`count` index `points`, each with its own
// radius) or one stroked edge (segment `a`-`b`, radius per end). Flat
// scalars match `FillPiece`'s `#[repr(C)]` layout.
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

// One stretch of a hull's assembled outline: `ELEM_SEG` runs straight
// `a`-`b`; otherwise sweeps `start`-`end` radians (CCW) around centre
// `ax`/`ay` at `radius` (`bx`/`by` unused). Flat scalars match
// `FillElement`'s `#[repr(C)]` layout.
struct FillElement {
    kind: u32,
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
    radius: f32,
    start: f32,
    end: f32,
}

// Per-hull metadata: `piece_offset`/`piece_count` index this hull's run of
// `pieces`; `outline_offset`/`outline_count` its run of `elements`;
// `bbox_min`/`bbox_max` (anchor-relative, covers every piece's stroke) place
// the instanced quad; `strip_depth`/`rings_q`/`style` bake the per-hull
// curve/wire values. Flat scalars match `FillRecord`'s layout.
struct FillRecord {
    piece_offset: u32,
    piece_count: u32,
    outline_offset: u32,
    outline_count: u32,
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
@group(0) @binding(3) var<storage, read> elements: array<FillElement>;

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

// Whether `p` sits inside the moved polygon at `points[offset..offset+count]`
// — coverage only, even-odd crossings, so the run may be non-convex. The
// stroked edges around it own the ink outside its own raw boundary.
fn poly_covered(p: vec2f, offset: u32, count: u32) -> bool {
    var inside = false;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let pa = points[offset + i];
        let pb = points[offset + (i + 1u) % count];
        let a = vec2f(pa.x, pa.y);
        let b = vec2f(pb.x, pb.y);
        if (a.y > p.y) != (b.y > p.y) {
            let x = a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x);
            if x > p.x {
                inside = !inside;
            }
        }
    }
    return inside;
}

// How deep `p` sits inside the uneven capsule `a`-`b` with end radii
// `ra`/`rb`. Past either tangent point, nearest boundary is that end's own
// circle; between them it's the tangent line on `p`'s side. A segment
// shorter than |ra - rb| degenerates to one disc (covers `a == b` too).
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

// Unsigned distance from `p` to the arc `start`-`end` radians (CCW) of
// `centre`/`radius`: on-ring distance within the sweep, or to the nearer
// endpoint outside it.
fn arc_distance(p: vec2f, centre: vec2f, radius: f32, start: f32, end: f32) -> f32 {
    let from_centre = p - centre;
    let angle = atan2(from_centre.y, from_centre.x);
    var rel = (angle - start) % TAU;
    if rel < 0.0 {
        rel = rel + TAU;
    }
    if rel <= end - start {
        return abs(length(from_centre) - radius);
    }
    let a = centre + vec2f(cos(start), sin(start)) * radius;
    let b = centre + vec2f(cos(end), sin(end)) * radius;
    return min(distance(p, a), distance(p, b));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    let record = records[in.hull_index];

    // The hull is the union of its pieces, used for coverage only: is `p`
    // ink at all. Depth comes from the outline below, not from these.
    var covered = false;
    for (var i: u32 = 0u; i < record.piece_count; i = i + 1u) {
        let piece = pieces[record.piece_offset + i];
        if piece.kind == PIECE_POLY {
            covered = poly_covered(in.world_pos, piece.offset, piece.count);
        } else {
            covered = capsule_depth(
                in.world_pos,
                vec2f(piece.ax, piece.ay),
                vec2f(piece.bx, piece.by),
                piece.ra,
                piece.rb,
            ) > 0.0;
        }
        if covered {
            break;
        }
    }
    if !covered {
        discard;
    }

    // Depth is distance to the hull's assembled outline — a true distance
    // field of the final shape, so it can never disagree with its neighbours
    // at a piece seam the way per-piece depth did.
    var dist = 3.4e38;
    for (var i: u32 = 0u; i < record.outline_count; i = i + 1u) {
        let element = elements[record.outline_offset + i];
        var element_dist: f32;
        if element.kind == ELEM_SEG {
            element_dist = segment_distance(in.world_pos, vec2f(element.ax, element.ay), vec2f(element.bx, element.by));
        } else {
            element_dist = arc_distance(in.world_pos, vec2f(element.ax, element.ay), element.radius, element.start, element.end);
        }
        dist = min(dist, element_dist);
    }

    // G = depth gradient (0 at boundary -> 1 at strip depth); B = quantised
    // ring count; A = style index. R untouched here (pipeline write mask).
    let d = clamp(dist / max(record.strip_depth, 1e-9), 0.0, 1.0);
    return vec4f(0.0, d, record.rings_q, record.style);
}
