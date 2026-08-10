// Shared hull-effect fragment, stitched into both tile_fill.wgsl and
// tile_line.wgsl by build.rs.

// Per-fragment hull inputs shared by the effect functions.
struct HullSample {
    d: f32, // Edge distance: 0 at hull edge -> 1 at strip depth.
    ring_count: f32, // Ring count at this fragment, whole + fractional.
    hull_col: vec3f, // Hull colour, linear (Srgb texture already decodes).
    master: f32, // Hull's master opacity, 0-1.
}

const GLOW_STRENGTH: f32 = 0.55; // Edge glow's peak mix toward hull_col.
const GLOW_FALLOFF: f32 = 2.0; // Edge glow's inward falloff exponent.

// 1: edge glow, fading hull_col back to the base map inward.
fn effect_glow(color: vec3f, sample: HullSample) -> vec3f {
    let weight = sample.master * GLOW_STRENGTH * pow(1.0 - sample.d, GLOW_FALLOFF);
    return mix(color, sample.hull_col, weight);
}

const RING_PITCH: f32 = 0.25; // Ring spacing, edge-distance units.
const RING_DUTY: f32 = 0.35; // Ring band width as a fraction of RING_PITCH.
const RING_ALPHA: f32 = 0.18; // Ring layer's mix toward hull_col.

// 2: subtle rings at fixed pitch/duty, one band per whole ring plus a
// partial band for the fractional remainder.
fn effect_rings(color: vec3f, sample: HullSample) -> vec3f {
    let d = sample.d;
    let r = sample.ring_count;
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
    return mix(color, sample.hull_col, mask * RING_ALPHA * sample.master);
}

const BORDER_W: f32 = 0.06; // Border band width, edge-distance units.
const BORDER_ALPHA: f32 = 0.9; // Border layer's mix toward hull_col.

// 3: crisp border on top.
fn effect_border(color: vec3f, sample: HullSample) -> vec3f {
    let fw = fwidth(sample.d);
    let border = 1.0 - smoothstep(BORDER_W - fw, BORDER_W + fw, sample.d);
    return mix(color, sample.hull_col, border * BORDER_ALPHA * sample.master);
}
