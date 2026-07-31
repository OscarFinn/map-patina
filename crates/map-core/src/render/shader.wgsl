@group(0) @binding(0)
var<uniform> transform: mat4x4f;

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
