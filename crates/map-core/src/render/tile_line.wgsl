// Per-tile placement transform, same contract as tile_fill.wgsl's.
// TEMP: carries a debug vec4 (mode + p1 + p2 + unused) alongside.
struct TileImmediate {
    transform: mat4x4f,
    debug: vec4f,
}
var<immediate> imm: TileImmediate;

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
// Four channels; only R (strength) is read here. `textureLoad` needs no
// sampler.
@group(2) @binding(0)
var strength_tex: texture_2d<f32>;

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
    out.pos = imm.transform * vec4f(extruded, 0.0, 1.0);
    out.paint = paint;
    return out;
}

// TEMP: shared hull-look debug tint.
const HULL_DEBUG_TINT: vec3f = vec3f(0.9, 0.4, 0.2);

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    let strength = textureLoad(strength_tex, vec2<i32>(in.pos.xy), 0).r;
    let col = i32(round(strength * 255.0));
    var color = textureLoad(lut, vec2<i32>(col, i32(in.paint)), 0).rgb;

    // TEMP: hull-look debug overlay, read-side over the
    // strength field's G (edge distance) / B (ring count) channels.
    let texel = textureLoad(strength_tex, vec2<i32>(in.pos.xy), 0);
    let d = texel.g;                      // 0 at hull edge -> 1 at strip depth
    let mode = u32(imm.debug.x);
    let p1 = imm.debug.y;
    let p2 = imm.debug.z;
    if mode == 1u {
        // Banded rings: p1 = slot pitch (band-space fraction per ring), p2 = duty.
        let r = texel.b * 255.0 / 32.0;
        var mask = 0.0;
        if d > 0.0 {
            let fw = fwidth(d);
            let duty_half = p2 * p1 * 0.5;
            let full = floor(r);
            for (var k: u32 = 1u; k <= 8u; k = k + 1u) {
                if f32(k) > full {
                    break;
                }
                let c_k = (f32(k) - 0.5) * p1;
                let ring = 1.0 - smoothstep(duty_half - fw, duty_half + fw, abs(d - c_k));
                mask = max(mask, ring);
            }
            let frac = fract(r);
            if frac > 0.0 {
                let c_k = (full + 0.5) * p1;
                let centre = mix(1.0, c_k, frac);
                let ring = 1.0 - smoothstep(duty_half - fw, duty_half + fw, abs(d - centre));
                mask = max(mask, ring);
            }
        }
        color = mix(color, HULL_DEBUG_TINT, mask * 0.6);
    } else if mode == 2u {
        // Flat wash + border: p1 = border width (G units), p2 = wash alpha.
        let inside = step(0.0001, d);
        let border = inside * (1.0 - step(p1, d));
        color = mix(color, HULL_DEBUG_TINT, inside * p2 + border * 0.45);
    } else if mode == 3u {
        // Edge glow: p1 = falloff exponent, p2 = glow strength.
        let glow = step(0.0001, d) * p2 * pow(1.0 - d, p1);
        color = mix(color, HULL_DEBUG_TINT, glow);
    } else if mode == 4u {
        // TEMP: composed look — glow + subtle rings + crisp
        // border, layered bottom-up and tinted by a size-driven purple ramp.
        // p1 = glow falloff exponent, p2 = ring alpha.
        let r = texel.b * 255.0 / 32.0;
        let size01 = clamp(r / 8.0, 0.0, 1.0);
        let hull_col = mix(vec3f(0.72, 0.55, 0.82), vec3f(0.32, 0.10, 0.48), size01);
        if d > 0.0 {
            // 1: edge glow, fading hull_col back to the base map inward.
            color = mix(color, hull_col, 0.55 * pow(1.0 - d, p1));

            // 2: subtle rings, fixed pitch/duty (mode 1's slot function),
            // mixed at p2 alpha instead of the fixed 0.6.
            let fw = fwidth(d);
            const RING_PITCH: f32 = 0.125;
            const RING_DUTY: f32 = 0.35;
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
            color = mix(color, hull_col, mask * p2);

            // 3: crisp border on top.
            const BORDER_W: f32 = 0.06;
            let border = 1.0 - smoothstep(BORDER_W - fw, BORDER_W + fw, d);
            color = mix(color, hull_col, border * 0.9);
        }
    }

    return vec4f(color, 1.0);
}
