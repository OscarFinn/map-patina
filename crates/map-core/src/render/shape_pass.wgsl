// Shape pass, see shape_pass.rs. One instanced quad per shape: the fragment
// samples the cached distance field and reads the shape's whole look from
// its style row at that distance, touching no storage buffer. The field pass
// fills the cache with `candidate_distance`, mirroring shape_bake.rs
// exactly; every constant below is pinned against its Rust source.

// `BakeTexel::arc` sentinels: a footpoint on a straight edge, and a pointer
// at a 2x2 block of children instead of a boundary.
const NO_ARC: f32 = -1.0;
const SPLIT: f32 = -2.0;

// How many times a texel may split, so the descent is bounded.
const BAKE_SPLIT_MAX_LEVELS: u32 = 3u;

// Shortest stored offset still used as a direction; anything shorter names
// no wall and falls back to plain distance.
const BAKE_FOOTPOINT_DIRECTION_MIN_TEXELS: f32 = 5.96e-8;

// Style row texture dimensions.
const SHAPE_ROW_TEXELS: u32 = 256u;
const SHAPE_STYLE_ROW_CAP: u32 = 256u;

// A field layer's side, and the texels of field one carries past the shape's
// own box on every side. Mirrors shape_field.rs.
const SHAPE_FIELD_LAYER_TEXELS: u32 = 128u;
const SHAPE_FIELD_PAD_TEXELS: u32 = 8u;

// Beats any real distance in world units, and squares safely in f32.
const FAR: f32 = 3.4e38;

// Per-pass placement and the two camera scales a live stroke width needs:
// world units per screen pixel and per ground metre at the reference.
struct ShapeImmediate {
    transform: mat4x4f,
    world_per_px: f32,
    world_per_m: f32,
    pad: vec2f,
}

var<immediate> shape: ShapeImmediate;

// One rounded corner, grid-local: centre and radius in texel units from the
// grid origin, `ax`/`ay` and `bx`/`by` the unit vectors to the wedge's two
// end rays, `reflex` above zero past a half turn. Flat scalars match
// `BakeArc`'s layout.
struct ShapeArc {
    cx: f32,
    cy: f32,
    radius: f32,
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
    reflex: f32,
}

// One shape as the pass draws it, positions reference-relative. Flat scalars
// match `ShapeInstance`'s `#[repr(C)]` layout.
struct ShapeInstance {
    centre_x: f32,
    centre_y: f32,
    axis_x: f32,
    axis_y: f32,
    half_along: f32,
    half_across: f32,
    region_x: u32,
    region_y: u32,
    region_w: u32,
    region_h: u32,
    strip_x: u32,
    strip_y: u32,
    arc_base: u32,
    origin_x: f32,
    origin_y: f32,
    texel: f32,
    depth: f32,
    opacity: f32,
    pad: vec2f,
}

// Which layer instance `i`'s field sits in and how to read it: the grid it
// fills the layer's corner with, and the world size of one of its texels;
// then which style row its look is on and the signed-distance range that
// row covers, `-reach` to `span - reach`. A zeroed record names no field.
// Flat scalars match `FieldRecord`'s `#[repr(C)]` layout.
struct FieldRecord {
    layer: u32,
    w: u32,
    h: u32,
    texel: f32,
    row: u32,
    reach: f32,
    span: f32,
    pad: u32,
}

@group(0) @binding(0) var bake_atlas: texture_2d<f32>;
@group(0) @binding(1) var style_rows: texture_2d<f32>;
@group(0) @binding(2) var style_sampler: sampler;
@group(0) @binding(3) var<storage, read> arcs: array<ShapeArc>;
@group(0) @binding(5) var<storage, read> instances: array<ShapeInstance>;
@group(0) @binding(6) var field_layers: texture_2d_array<f32>;
@group(0) @binding(7) var<storage, read> field_records: array<FieldRecord>;
@group(0) @binding(8) var<storage, read> field_jobs: array<u32>;

// Where child `k` of a block sits, as a fraction of the parent texel's size:
// row-major from the top-left, the order the quadrant test picks by.
fn child_offset(k: u32) -> vec2f {
    return vec2f(f32(k % 2u) - 0.5, 0.5 - f32(k / 2u)) * 0.5;
}

// Everything the fragment stage needs, carried flat from the corners: the
// box centre and axis; the field's width, height, texel and the depth; the
// opacity, outward reach and row span; the field layer, style row and
// instance index. Five locations, the device request in shape_pass.rs.
struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) world_pos: vec2f,
    @location(1) @interpolate(flat) frame: vec4f,
    @location(2) @interpolate(flat) field: vec4f,
    @location(3) @interpolate(flat) style: vec4f,
    @location(4) @interpolate(flat) ids: vec4u,
}

// One instance per shape: the shared unit quad over this shape's own box,
// which need not lie on the map axes. Reach is the same in every direction,
// so both half-extents grow by it and every pixel the fragment stage can
// paint stays inside.
@vertex
fn vs_main(@location(0) unit_pos: vec2f, @builtin(instance_index) index: u32) -> VsOut {
    let instance = instances[index];
    let record = field_records[index];
    let along = vec2f(instance.axis_x, instance.axis_y);
    let across = vec2f(-along.y, along.x);

    let half = vec2f(instance.half_along, instance.half_across) + vec2f(record.reach);
    let corner = half * (2.0 * unit_pos - vec2f(1.0));
    let world_pos = vec2f(instance.centre_x, instance.centre_y)
        + along * corner.x
        + across * corner.y;

    var out: VsOut;
    out.pos = shape.transform * vec4f(world_pos, 0.0, 1.0);
    out.world_pos = world_pos;
    out.frame = vec4f(instance.centre_x, instance.centre_y, along);
    out.field = vec4f(f32(record.w), f32(record.h), record.texel, instance.depth);
    out.style = vec4f(instance.opacity, record.reach, record.span, 0.0);
    out.ids = vec4u(record.layer, record.row, index, 0u);
    return out;
}

// A texel the read ends up measuring against, with the centre and size it was
// stored at.
struct Resolved {
    texel: vec4f,
    centre: vec2f,
    size: f32,
}

// Texel `(i, j)` of the instance's grid, descending into the child strip for
// as long as the texel points at a block.
fn resolve_texel(instance: ShapeInstance, i: u32, j: u32, p: vec2f) -> Resolved {
    var out: Resolved;
    out.texel = textureLoad(
        bake_atlas,
        vec2u(instance.region_x + i, instance.region_y + j),
        0,
    );
    out.centre = vec2f(instance.origin_x, instance.origin_y)
        + (vec2f(f32(i), f32(j)) + vec2f(0.5)) * instance.texel;
    out.size = instance.texel;

    for (var level: u32 = 0u; level < BAKE_SPLIT_MAX_LEVELS; level = level + 1u) {
        if out.texel.a != SPLIT {
            break;
        }
        let block = u32(out.texel.g);
        var k: u32 = 0u;
        if p.y < out.centre.y {
            k = k + 2u;
        }
        if p.x >= out.centre.x {
            k = k + 1u;
        }
        out.centre = out.centre + child_offset(k) * out.size;
        out.size = out.size * 0.5;
        out.texel = textureLoad(
            bake_atlas,
            vec2u(
                instance.strip_x + 2u * block + k % 2u,
                instance.strip_y + k / 2u,
            ),
            0,
        );
    }
    return out;
}

// `p`'s signed distance to one rounded corner: to the circle within the
// wedge from `a` to `b`, to the tangent line at the nearer endpoint outside
// it. `reflex` above zero means the wedge runs past a half turn, so it is
// read as everything except the complementary wedge from `b` back to `a`.
fn arc_value(centre: vec2f, radius: f32, a: vec2f, b: vec2f, reflex: f32, p: vec2f) -> f32 {
    let v = p - centre;
    var inside: bool;
    if reflex == 0.0 {
        inside = (a.x * v.y - a.y * v.x) >= 0.0 && (v.x * b.y - v.y * b.x) >= 0.0;
    } else {
        inside = !((b.x * v.y - b.y * v.x) > 0.0 && (v.x * a.y - v.y * a.x) > 0.0);
    }
    if inside {
        return radius - length(v);
    }
    return radius - max(dot(v, a), dot(v, b));
}

// One resolved texel's value at `p`: `x` the distance it reports, `y` above
// zero where that value is a supported one rather than the plain-distance
// fallback.
fn texel_support(instance: ShapeInstance, resolved: Resolved, p: vec2f) -> vec2f {
    let offset = vec2f(resolved.texel.g, resolved.texel.b);
    let foot = resolved.centre + offset * resolved.size;
    if length(offset) < BAKE_FOOTPOINT_DIRECTION_MIN_TEXELS {
        return vec2f(distance(p, foot), 0.0);
    }

    let index = resolved.texel.a;
    if index >= 0.0 {
        let arc = arcs[instance.arc_base + u32(index)];
        let centre = vec2f(instance.origin_x, instance.origin_y)
            + vec2f(arc.cx, arc.cy) * instance.texel;
        return vec2f(
            arc_value(
                centre,
                arc.radius * instance.texel,
                vec2f(arc.ax, arc.ay),
                vec2f(arc.bx, arc.by),
                arc.reflex,
                p,
            ),
            1.0,
        );
    }

    var inward = -1.0;
    if resolved.texel.r < 0.0 {
        inward = 1.0;
    }
    return vec2f(dot(p - foot, normalize(offset) * inward), 1.0);
}

// The pair of texel indices a read at `v` draws on along one axis, clamped
// into the region's content rect before anything else happens.
fn surrounding(v: f32, n: u32) -> vec2u {
    let last = i32(n) - 1;
    let low = clamp(i32(floor(v)), 0, last);
    return vec2u(u32(low), u32(clamp(low + 1, 0, last)));
}

// The bake read back into a signed distance at `p`, positive inside, in world
// units: the minimum of whatever the four surrounding texels support, or the
// nearest plain distance if none of them supports anything.
fn candidate_distance(instance: ShapeInstance, p: vec2f) -> f32 {
    let local = (p - vec2f(instance.origin_x, instance.origin_y)) / instance.texel - vec2f(0.5);
    let i = surrounding(local.x, instance.region_w);
    let j = surrounding(local.y, instance.region_h);
    var corners = array<vec2u, 4>(
        vec2u(i.x, j.x),
        vec2u(i.y, j.x),
        vec2u(i.x, j.y),
        vec2u(i.y, j.y),
    );

    var supported = FAR;
    var fallback = FAR;
    for (var c: u32 = 0u; c < 4u; c = c + 1u) {
        let corner = corners[c];
        let value = texel_support(instance, resolve_texel(instance, corner.x, corner.y, p), p);
        if value.y > 0.0 {
            supported = min(supported, value.x);
        } else {
            fallback = min(fallback, value.x);
        }
    }
    if supported < FAR {
        return supported;
    }
    return fallback;
}

// Texel `(i, j)`'s world centre. This is the field's whole coordinate system:
// the field pass places its texels by it and the sampler below inverts it,
// and neither uses anything else.
fn field_centre(instance: ShapeInstance, record: FieldRecord, ij: vec2f) -> vec2f {
    let along = vec2f(instance.axis_x, instance.axis_y);
    let across = vec2f(-along.y, along.x);
    let size = vec2f(f32(record.w), f32(record.h));
    let offset = (ij + vec2f(0.5) - size * 0.5) * record.texel;
    return vec2f(instance.centre_x, instance.centre_y) + along * offset.x + across * offset.y;
}

// The field's signed distance at `p`, world units, from the frame's own
// values. Discards where the bilinear footprint would leave the region: past
// the pad there is no field.
fn field_distance_in(
    centre: vec2f,
    along: vec2f,
    size: vec2f,
    texel: f32,
    layer: u32,
    depth: f32,
    p: vec2f,
) -> f32 {
    let across = vec2f(-along.y, along.x);
    let q = p - centre;
    let f = vec2f(dot(q, along), dot(q, across)) / texel + size * 0.5;
    if any(f < vec2f(0.5)) || any(f > size - vec2f(0.5)) {
        discard;
    }
    let uv = f / f32(SHAPE_FIELD_LAYER_TEXELS);
    return textureSampleLevel(field_layers, style_sampler, uv, layer, 0.0).r * depth;
}

// `field_distance_in` off the storage records, for the entry points that
// still read them.
fn field_distance(instance: ShapeInstance, record: FieldRecord, p: vec2f) -> f32 {
    return field_distance_in(
        vec2f(instance.centre_x, instance.centre_y),
        vec2f(instance.axis_x, instance.axis_y),
        vec2f(f32(record.w), f32(record.h)),
        record.texel,
        record.layer,
        instance.depth,
        p,
    );
}

struct FieldVsOut {
    @builtin(position) pos: vec4f,
    @location(0) @interpolate(flat) instance: u32,
}

// One field per pass, drawn into its layer's corner: the shared unit quad
// laid over the field's `w` by `h` texels, then mapped to NDC.
@vertex
fn vs_field(@location(0) unit_pos: vec2f, @builtin(instance_index) job: u32) -> FieldVsOut {
    let index = field_jobs[job];
    let record = field_records[index];
    let corner = unit_pos * vec2f(f32(record.w), f32(record.h));
    let ndc = corner / f32(SHAPE_FIELD_LAYER_TEXELS) * 2.0 - vec2f(1.0);

    var out: FieldVsOut;
    out.pos = vec4f(ndc.x, -ndc.y, 0.0, 1.0);
    out.instance = index;
    return out;
}

// One field texel: the exact read at its world centre, over the shape's depth
// — the same value the bake's own r channel holds.
@fragment
fn fs_field(in: FieldVsOut) -> @location(0) vec4f {
    let instance = instances[in.instance];
    let record = field_records[in.instance];
    let s = candidate_distance(instance, field_centre(instance, record, floor(in.pos.xy)));
    return vec4f(s / instance.depth, 0.0, 0.0, 1.0);
}

// The style row's colour at `u`, its position along the row from the reach
// outside the rim (0) to the deepest point (1), premultiplied.
fn row_sample(row: u32, u: f32) -> vec4f {
    let x = (0.5 + u * f32(SHAPE_ROW_TEXELS - 1u)) / f32(SHAPE_ROW_TEXELS);
    let v = (f32(row) + 0.5) / f32(SHAPE_STYLE_ROW_CAP);
    return textureSampleLevel(style_rows, style_sampler, vec2f(x, v), 0.0);
}

// The field's signed distance at this fragment, off the carried frame.
fn carried_distance(in: VsOut) -> f32 {
    return field_distance_in(
        in.frame.xy,
        in.frame.zw,
        in.field.xy,
        in.field.z,
        in.ids.x,
        in.field.w,
        in.world_pos,
    );
}

// The whole look at distance `s`: fill, rim fade and strokes, all baked into
// the row over `-reach` to `span - reach`. Nothing paints past the reach.
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    let s = carried_distance(in);
    let reach = in.style.y;
    if s < -reach {
        discard;
    }
    let color = row_sample(in.ids.y, clamp((s + reach) / in.style.z, 0.0, 1.0));
    return color * in.style.x;
}

// Readback entry point: the shader's own normalised depth and the world
// position it measured, so a test can compare against the exact distance to
// the shape without inverting the camera.
@fragment
fn fs_depth(in: VsOut) -> @location(0) vec4f {
    let s = carried_distance(in);
    return vec4f(s / in.field.w, in.world_pos.x, in.world_pos.y, 1.0);
}

// Measurement entry point: one flat premultiplied colour over the whole quad,
// no sample, no discard, so a run times rasterising and blending the quads
// and nothing else.
@fragment
fn fs_flat(in: VsOut) -> @location(0) vec4f {
    return vec4f(0.25, 0.0, 0.0, 0.25);
}

// Measurement entry point: the field sample and the reach discard as the
// real path, then a flat colour instead of the row sample.
@fragment
fn fs_no_row(in: VsOut) -> @location(0) vec4f {
    let s = carried_distance(in);
    if s < -in.style.y {
        discard;
    }
    return vec4f(0.25, 0.0, 0.0, 0.25) * in.style.x;
}
