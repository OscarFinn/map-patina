// Per-tile placement transform, same contract as tile_fill.wgsl's.
var<immediate> transform: mat4x4f;

// Half-width per `style::Paint` row (line rows 0-10 + the debug row; fill-row
// slots stay zero, never indexed), in tile-local (normalized mercator) units,
// re-evaluated and re-uploaded once per frame from `style::width_px` at the
// camera's current zoom — see `render::mod`'s doc.
// Only `.x` of each slot is used; array-of-vec4 (not array<f32>) sidesteps
// WGSL's 16-byte-stride rule for scalar arrays in uniform buffers.
// 21: must match `Paint::COUNT`.
@group(0) @binding(0)
var<uniform> half_widths: array<vec4f, 21>;

// One row per `style::Paint` variant. 21: must match `Paint::COUNT`.
@group(1) @binding(0)
var<uniform> palette: array<vec4f, 21>;

// Patina strength field, written by the strength pass earlier this frame.
// R channel only; `textureLoad` needs no sampler.
@group(2) @binding(0)
var strength_tex: texture_2d<f32>;

// Debug stand-in for the colour transform: visualises the strength field
// directly as a flat tint.
const DEBUG_TINT = vec3f(0.2, 0.9, 0.5);

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) color: vec3f,
}

@vertex
fn vs_main(
    @location(0) pos: vec2f,
    @location(1) normal: vec2f,
    @location(2) paint: u32,
) -> VsOut {
    var out: VsOut;
    let half_width = half_widths[paint].x;
    let extruded = pos + normal * half_width;
    out.pos = transform * vec4f(extruded, 0.0, 1.0);
    out.color = palette[paint].rgb;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    let strength = textureLoad(strength_tex, vec2<i32>(in.pos.xy), 0).r;
    let color = mix(in.color, DEBUG_TINT, strength * 0.6);
    return vec4f(color, 1.0);
}
