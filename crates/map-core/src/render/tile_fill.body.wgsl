// Per-tile placement transform: camera matrix x tile-origin translation, f64
// computed CPU-side and cast to f32, set fresh via immediate data before each
// tile's draw call (see `render::mod`'s doc on why immediates, not a bind group).
var<immediate> transform: mat4x4f;

// Patina LUT: class x strength colour table baked by `patina::bake_lut`.
// x = strength column (0-255), y = paint row (`style::Paint`).
@group(0) @binding(0)
var lut: texture_2d<f32>;

// Patina strength field, written by the strength pass earlier this frame.
// R = patina strength (this module); G = hull edge distance, B = hull ring
// count, A = hull style-table index (`hull_field`'s pipeline). `textureLoad`
// needs no sampler.
@group(1) @binding(0)
var strength_tex: texture_2d<f32>;

// Hull style table: `Hull::style` indexed row, RGB the hull colour (Srgb
// format, so `textureLoad` returns it already linear), A the hull's master
// opacity. An unset index reads alpha 0 — invisible by construction.
@group(2) @binding(0)
var hull_styles: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) @interpolate(flat, either) paint: u32,
}

@vertex
fn vs_main(@location(0) pos: vec2f, @location(1) paint: u32) -> VsOut {
    var out: VsOut;
    out.pos = transform * vec4f(pos, 0.0, 1.0);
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
        let style = textureLoad(hull_styles, vec2<i32>(i32(round(texel.a * 255.0)), 0), 0);
        let sample = HullSample(d, texel.b * 255.0 / 32.0, style.rgb, style.a);
        color = effect_glow(color, sample);
        color = effect_rings(color, sample);
        color = effect_border(color, sample);
    }

    return vec4f(color, 1.0);
}
