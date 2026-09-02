// Tile fill fragment: the patina strength field colours the tile's own paint
// class through the LUT.

// Per-tile placement transform: camera matrix x tile-origin translation, f64
// computed CPU-side and cast to f32, set fresh via immediate data before each
// tile's draw call (see `render::mod`'s doc on why immediates, not a bind group).
var<immediate> transform: mat4x4f;

// Patina LUT: class x strength colour table baked by `patina::bake_lut`.
// x = strength column (0-255), y = paint row (`style::Paint`).
@group(0) @binding(0)
var lut: texture_2d<f32>;

// Patina strength field, written by the strength pass earlier this frame.
// R = patina strength, the only channel written. `textureLoad` needs no
// sampler.
@group(1) @binding(0)
var strength_tex: texture_2d<f32>;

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
    let color = textureLoad(lut, vec2<i32>(col, i32(in.paint)), 0).rgb;
    return vec4f(color, 1.0);
}
