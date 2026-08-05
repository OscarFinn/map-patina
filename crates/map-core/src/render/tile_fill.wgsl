// Per-tile placement transform: camera matrix x tile-origin translation, f64
// computed CPU-side and cast to f32, set fresh via immediate data before each
// tile's draw call (see `render::mod`'s doc on why immediates, not a bind group).
var<immediate> transform: mat4x4f;

// One row per `style::Paint` variant. 21: must match `Paint::COUNT`.
@group(0) @binding(0)
var<uniform> palette: array<vec4f, 21>;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) color: vec3f,
}

@vertex
fn vs_main(@location(0) pos: vec2f, @location(1) paint: u32) -> VsOut {
    var out: VsOut;
    out.pos = transform * vec4f(pos, 0.0, 1.0);
    out.color = palette[paint].rgb;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    return vec4f(in.color, 1.0);
}
