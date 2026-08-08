// Per-set placement transform: camera matrix x anchor-translation, same
// contract as strength.wgsl's.
var<immediate> transform: mat4x4f;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) dist: f32,
    @location(1) rings_q: f32,
    @location(2) style: f32,
}

@vertex
fn vs_main(
    @location(0) pos: vec2f,
    @location(1) dist: f32,
    @location(2) rings_q: f32,
    @location(3) style: f32,
) -> VsOut {
    var out: VsOut;
    out.pos = transform * vec4f(pos, 0.0, 1.0);
    out.dist = dist;
    out.rings_q = rings_q;
    out.style = style;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    // G = edge-distance gradient; B = quantised ring count; A = style
    // index. R untouched here (pipeline write mask) — the cells pass owns it.
    return vec4f(0.0, in.dist, in.rings_q, in.style);
}
