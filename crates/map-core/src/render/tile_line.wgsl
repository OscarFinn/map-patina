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

// Hull style table: `Hull::style` indexed row, RGB the hull colour (Srgb
// format, so `textureLoad` returns it already linear), A the hull's master
// opacity. An unset index reads alpha 0 — invisible by construction.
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

// Hull composed-look layer tunables, settled by eye.
const GLOW_STRENGTH: f32 = 0.55; // Edge glow's peak mix toward hull_col.
const GLOW_FALLOFF: f32 = 2.0; // Edge glow's inward falloff exponent.
const RING_PITCH: f32 = 0.125; // Ring spacing, edge-distance units.
const RING_DUTY: f32 = 0.35; // Ring band width as a fraction of RING_PITCH.
const RING_ALPHA: f32 = 0.18; // Ring layer's mix toward hull_col.
const BORDER_W: f32 = 0.06; // Border band width, edge-distance units.
const BORDER_ALPHA: f32 = 0.9; // Border layer's mix toward hull_col.

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    let texel = textureLoad(strength_tex, vec2<i32>(in.pos.xy), 0);
    let col = i32(round(texel.r * 255.0));
    var color = textureLoad(lut, vec2<i32>(col, i32(in.paint)), 0).rgb;

    let d = texel.g; // 0 at hull edge -> 1 at strip depth.
    if d > 0.0 {
        let style = textureLoad(hull_styles, vec2<i32>(i32(round(texel.a * 255.0)), 0), 0);
        let hull_col = style.rgb;
        let master = style.a;

        // 1: edge glow, fading hull_col back to the base map inward.
        color = mix(color, hull_col, master * GLOW_STRENGTH * pow(1.0 - d, GLOW_FALLOFF));

        // 2: subtle rings at fixed pitch/duty, one band per whole ring plus
        // a partial band for the fractional remainder.
        let r = texel.b * 255.0 / 32.0;
        let fw = fwidth(d);
        let duty_half = RING_DUTY * RING_PITCH * 0.5;
        var mask = 0.0;
        let full = floor(r);
        for (var k: u32 = 1u; k <= 8u; k = k + 1u) {
            if f32(k) > full {
                break;
            }
            let c_k = (f32(k) - 0.5) * RING_PITCH;
            let ring = 1.0 - smoothstep(duty_half - fw, duty_half + fw, abs(d - c_k));
            mask = max(mask, ring);
        }
        let frac = fract(r);
        if frac > 0.0 {
            let c_k = (full + 0.5) * RING_PITCH;
            let centre = mix(1.0, c_k, frac);
            let ring = 1.0 - smoothstep(duty_half - fw, duty_half + fw, abs(d - centre));
            mask = max(mask, ring);
        }
        color = mix(color, hull_col, mask * RING_ALPHA * master);

        // 3: crisp border on top.
        let border = 1.0 - smoothstep(BORDER_W - fw, BORDER_W + fw, d);
        color = mix(color, hull_col, border * BORDER_ALPHA * master);
    }

    return vec4f(color, 1.0);
}
