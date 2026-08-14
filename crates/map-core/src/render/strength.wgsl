// Per-set placement transform: camera matrix x anchor-translation, same
// contract as tile_fill.wgsl's per-tile transform.
var<immediate> transform: mat4x4f;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) strength: f32,
}

@vertex
fn vs_main(@location(0) pos: vec2f, @location(1) strength: f32) -> VsOut {
    var out: VsOut;
    out.pos = transform * vec4f(pos, 0.0, 1.0);
    out.strength = strength;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    // R = strength; only R is written here (pipeline write mask) — G/B/A
    // come from the hull fill pass (hull_fill.wgsl) into this same target.
    return vec4f(in.strength, 0.0, 0.0, 0.0);
}
