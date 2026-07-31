// Per-tile placement transform: camera matrix x tile-origin translation, f64
// computed CPU-side and cast to f32, set fresh via immediate data before each
// tile's draw call (see `render::mod`'s doc on why immediates, not a bind group).
var<immediate> transform: mat4x4f;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) color: vec3f,
}

@vertex
fn vs_main(@location(0) pos: vec2f, @location(1) color: vec3f) -> VsOut {
    var out: VsOut;
    out.pos = transform * vec4f(pos, 0.0, 1.0);
    out.color = color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    return vec4f(in.color, 1.0);
}
