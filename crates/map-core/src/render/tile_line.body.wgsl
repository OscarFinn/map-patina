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

// Patina LUT: class x strength colour table baked by `patina::bake_lut`.
// x = strength column (0-255), y = paint row (`style::Paint`).
@group(1) @binding(0)
var lut: texture_2d<f32>;

// Patina strength field, written by the strength pass earlier this frame.
// R = patina strength (unread here); G = hull edge distance, B = hull ring
// count, A = hull style-table index (`hull_field`'s pipeline). `textureLoad`
// needs no sampler.
@group(2) @binding(0)
var strength_tex: texture_2d<f32>;

// Hull style ramp: `Hull::style` indexed row (y), edge-distance step (x,
// t = x/255). RGB the ramp colour (Srgb format, so `textureLoad` returns it
// already linear), A the ramp alpha. Baked CPU-side (`hull_ramp::bake_ramp`):
// OKLCH-interpolated colour, curve-shaped t, alpha lerped plain. An unset
// style row bakes all-zero -> alpha 0, invisible by construction.
@group(3) @binding(0)
var hull_styles: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) @interpolate(flat, either) paint: u32,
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
    out.paint = paint;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    let texel = textureLoad(strength_tex, vec2<i32>(in.pos.xy), 0);
    let col = i32(round(texel.r * 255.0));
    var color = textureLoad(lut, vec2<i32>(col, i32(in.paint)), 0).rgb;

    let d = texel.g; // 0 at hull edge -> 1 at strip depth.
    if d > 0.0 {
        let style = i32(round(texel.a * 255.0));
        let edge = textureLoad(hull_styles, vec2<i32>(0, style), 0);
        let grad = textureLoad(hull_styles, vec2<i32>(i32(round(d * 255.0)), style), 0);
        let sample = HullSample(d, texel.b * 255.0 / 32.0, edge.rgb, edge.a, grad.rgb, grad.a);
        color = effect_gradient(color, sample);
        color = effect_rings(color, sample);
        color = effect_border(color, sample);
    }

    return vec4f(color, 1.0);
}
