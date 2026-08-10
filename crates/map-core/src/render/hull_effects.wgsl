// Shared hull-effect fragment, stitched into both tile_fill.wgsl and
// tile_line.wgsl by build.rs.

// Per-fragment hull inputs shared by the effect functions. `edge_col`/
// `edge_a` and `grad_col`/`grad_a` are the ramp texture sampled at columns 0
// and `d` respectively (`hull_ramp::bake_ramp`'s bake, sRGB texture already
// decodes to linear).
struct HullSample {
    d: f32, // Edge distance: 0 at hull edge -> 1 at strip depth.
    ring_count: f32, // Ring count at this fragment, whole + fractional.
    edge_col: vec3f, // Ramp colour at d=0 — the style's rim colour.
    edge_a: f32, // Ramp alpha at d=0 — the style's master: rings/border scale by it.
    grad_col: vec3f, // Ramp colour at this fragment's own d.
    grad_a: f32, // Ramp alpha at this fragment's own d — the gradient's own weight.
}

// All-layer fade toward the interior, opt-in; 1.0 is a no-op.
const MASTER_INTERIOR_FADE: f32 = 1.0;

// Fade factor at edge-distance `d`, linear, shared by every effect's weight.
fn interior_fade(d: f32) -> f32 {
    return mix(1.0, MASTER_INTERIOR_FADE, d);
}

// 1: edge->interior gradient, replacing the old glow. `grad_a` is already
// the baked weight (edge alpha at d=0, interior alpha at d=1) — it must not
// be multiplied by edge_a again, or the edge term would square.
fn effect_gradient(color: vec3f, sample: HullSample) -> vec3f {
    let weight = sample.grad_a * interior_fade(sample.d);
    return mix(color, sample.grad_col, weight);
}

const RING_PITCH: f32 = 0.25; // Ring spacing, edge-distance units.
const RING_DUTY: f32 = 0.15; // Ring band width as a fraction of RING_PITCH.
const RING_ALPHA: f32 = 0.18; // Ring layer's mix toward its colour.
// Ring/border colour source: false mixes toward edge_col (the rim colour,
// today's look), true toward grad_col (the ramp at the fragment's own d).
const RING_BORDER_FROM_GRADIENT: bool = true;

// Colour rings/border mix toward, per RING_BORDER_FROM_GRADIENT.
fn ring_border_color(sample: HullSample) -> vec3f {
    return select(sample.edge_col, sample.grad_col, RING_BORDER_FROM_GRADIENT);
}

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
    let weight = mask * RING_ALPHA * sample.edge_a * interior_fade(d);
    return mix(color, ring_border_color(sample), weight);
}

const BORDER_W: f32 = 0.04; // Border band width, edge-distance units.
const BORDER_ALPHA: f32 = 1.0; // Border layer's mix toward its colour.

// 3: crisp border on top.
fn effect_border(color: vec3f, sample: HullSample) -> vec3f {
    let fw = fwidth(sample.d);
    let border = 1.0 - smoothstep(BORDER_W - fw, BORDER_W + fw, sample.d);
    let weight = border * BORDER_ALPHA * sample.edge_a * interior_fade(sample.d);
    return mix(color, ring_border_color(sample), weight);
}
