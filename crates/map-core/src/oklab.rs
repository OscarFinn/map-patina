//! sRGB <-> OKLCH conversion (Björn Ottosson's reference matrices) and sRGB
//! gamut clamping — the perceptual space colour derivation works in.

// The reference matrices are quoted at published precision; f32 rounds them.
#![allow(clippy::excessive_precision)]

/// A colour in OKLCH: perceptual lightness `l` (0-1 for in-gamut sRGB),
/// chroma `c` (0+, unbounded until [`oklch_to_srgb`] clamps it into gamut),
/// and hue `h_deg` in degrees (wraps at 360).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Oklch {
    pub l: f32,
    pub c: f32,
    pub h_deg: f32,
}

struct Oklab {
    l: f32,
    a: f32,
    b: f32,
}

/// Converts an sRGB colour (0-1 per channel) to OKLCH.
pub fn srgb_to_oklch(rgb: [f32; 3]) -> Oklch {
    oklab_to_oklch(linear_to_oklab(rgb.map(srgb_channel_to_linear)))
}

/// Converts an OKLCH colour to sRGB. An out-of-gamut colour has its chroma
/// reduced — at the same lightness and hue — down to the sRGB gamut boundary,
/// so clipping can never shift the authored hue.
pub fn oklch_to_srgb(oklch: Oklch) -> [f32; 3] {
    let clamped = clamp_chroma_to_gamut(oklch);
    oklab_to_linear(oklch_to_oklab(clamped)).map(linear_channel_to_srgb)
}

/// sRGB transfer decode: one encoded channel (0-1) to linear.
pub fn srgb_channel_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// sRGB transfer encode: one linear channel to encoded (0-1), clamped.
pub fn linear_channel_to_srgb(linear: f32) -> f32 {
    let c = linear.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn oklab_to_oklch(lab: Oklab) -> Oklch {
    Oklch {
        l: lab.l,
        c: lab.a.hypot(lab.b),
        h_deg: lab.b.atan2(lab.a).to_degrees().rem_euclid(360.0),
    }
}

fn oklch_to_oklab(oklch: Oklch) -> Oklab {
    let (sin_h, cos_h) = oklch.h_deg.to_radians().sin_cos();
    Oklab {
        l: oklch.l,
        a: oklch.c * cos_h,
        b: oklch.c * sin_h,
    }
}

// Ottosson's published linear-sRGB -> LMS' (M1) matrix, applied before the
// cube root, then M2: LMS' -> OKLab.
fn linear_to_oklab([r, g, b]: [f32; 3]) -> Oklab {
    let l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    let m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    let s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;

    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();

    Oklab {
        l: 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        a: 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        b: 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    }
}

// Inverse M2 followed by the cube, then inverse M1 — the exact reverse of
// `linear_to_oklab`.
fn oklab_to_linear(lab: Oklab) -> [f32; 3] {
    let l_ = lab.l + 0.3963377774 * lab.a + 0.2158037573 * lab.b;
    let m_ = lab.l - 0.1055613458 * lab.a - 0.0638541728 * lab.b;
    let s_ = lab.l - 0.0894841775 * lab.a - 1.2914855480 * lab.b;

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    [
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ]
}

/// A channel is treated as in-gamut within this tolerance of `[0, 1]` —
/// large enough to absorb float error at the exact boundary, small enough
/// not to visibly matter (well under a single 8-bit step).
const GAMUT_TOLERANCE: f32 = 1e-4;

fn in_gamut(rgb: [f32; 3]) -> bool {
    rgb.iter()
        .all(|&c| (-GAMUT_TOLERANCE..=1.0 + GAMUT_TOLERANCE).contains(&c))
}

/// Bisects chroma down to the sRGB gamut boundary at constant lightness and
/// hue. 24 iterations halve an initial chroma of up to a few units to well
/// under [`GAMUT_TOLERANCE`]'s precision.
fn clamp_chroma_to_gamut(oklch: Oklch) -> Oklch {
    if oklch.c <= 0.0 {
        return oklch;
    }
    if in_gamut(oklab_to_linear(oklch_to_oklab(oklch))) {
        return oklch;
    }

    let mut lo = 0.0;
    let mut hi = oklch.c;
    for _ in 0..24 {
        let mid = (lo + hi) / 2.0;
        let candidate = Oklch { c: mid, ..oklch };
        if in_gamut(oklab_to_linear(oklch_to_oklab(candidate))) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Oklch { c: lo, ..oklch }
}

/// Signed degrees to add to `from` to arrive at `to` the shortest way round
/// the wheel, in `(-180, 180]`.
pub fn shortest_arc_hue(from: f32, to: f32) -> f32 {
    let mut delta = (to - from).rem_euclid(360.0);
    if delta > 180.0 {
        delta -= 360.0
    };
    delta
}

/// Max sRGB-representable chroma at this lightness and hue.
/// Measured by round-tripping an over-asked chroma (0.5, beyond any sRGB
/// chroma) through the gamut bisection in [`oklch_to_srgb`]; the clamped
/// result IS the ceiling.
pub fn c_max(l: f32, h_deg: f32) -> f32 {
    srgb_to_oklch(oklch_to_srgb(Oklch { l, c: 0.5, h_deg })).c
}

/// `Some((intended_c, measured_c))` when round-tripping `intended` through
/// sRGB loses more than 0.005 chroma to gamut clamping, else `None`.
pub fn clamped_chroma(intended: Oklch) -> Option<(f32, f32)> {
    let measured = srgb_to_oklch(oklch_to_srgb(intended));
    if intended.c - measured.c > 0.005 {
        Some((intended.c, measured.c))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greys_have_no_chroma_and_lightness_spans_black_to_white() {
        let black = srgb_to_oklch([0.0, 0.0, 0.0]);
        let white = srgb_to_oklch([1.0, 1.0, 1.0]);
        let grey = srgb_to_oklch([0.5, 0.5, 0.5]);
        assert!(black.l.abs() < 1e-3, "black L = {}", black.l);
        assert!((white.l - 1.0).abs() < 1e-3, "white L = {}", white.l);
        for c in [black.c, white.c, grey.c] {
            assert!(c < 1e-3, "grey chroma = {c}");
        }
    }

    #[test]
    fn matches_ottosson_reference_for_pure_red() {
        // Reference values from the published OKLab test table.
        let red = srgb_to_oklch([1.0, 0.0, 0.0]);
        assert!((red.l - 0.628).abs() < 1e-3, "red L = {}", red.l);
        assert!((red.c - 0.258).abs() < 1e-3, "red C = {}", red.c);
        assert!((red.h_deg - 29.2).abs() < 0.5, "red H = {}", red.h_deg);
    }

    #[test]
    fn in_gamut_colours_round_trip() {
        for rgb in [
            [0.93, 0.66, 0.53],
            [0.68, 0.78, 0.82],
            [0.80, 0.87, 0.76],
            [0.55, 0.52, 0.52],
            [0.01, 0.99, 0.5],
        ] {
            let back = oklch_to_srgb(srgb_to_oklch(rgb));
            for (a, b) in rgb.iter().zip(&back) {
                assert!((a - b).abs() < 1e-3, "{rgb:?} round-tripped to {back:?}");
            }
        }
    }

    #[test]
    fn out_of_gamut_chroma_clamps_at_constant_lightness_and_hue() {
        let wild = Oklch {
            l: 0.8,
            c: 2.0,
            h_deg: 250.0,
        };
        let rgb = oklch_to_srgb(wild);
        assert!(rgb.iter().all(|&c| (0.0..=1.0).contains(&c)));
        let back = srgb_to_oklch(rgb);
        assert!((back.l - wild.l).abs() < 1e-2, "L moved to {}", back.l);
        assert!(
            (back.h_deg - wild.h_deg).abs() < 1.0,
            "hue bent to {}",
            back.h_deg
        );
        assert!(back.c < wild.c, "chroma not reduced: {}", back.c);
    }

    #[test]
    fn shortest_arc_takes_the_direct_route_across_the_seam() {
        assert_eq!(shortest_arc_hue(350.0, 10.0), 20.0);
        assert_eq!(shortest_arc_hue(10.0, 350.0), -20.0);
        assert_eq!(shortest_arc_hue(0.0, 180.0), 180.0);
        assert_eq!(shortest_arc_hue(90.0, 90.0), 0.0);
    }

    #[test]
    fn hue_stays_in_degree_range() {
        let blue = srgb_to_oklch([0.1, 0.2, 0.9]);
        assert!((0.0..360.0).contains(&blue.h_deg), "H = {}", blue.h_deg);
    }

    #[test]
    fn clamped_chroma_is_none_in_gamut() {
        let intended = srgb_to_oklch([0.93, 0.66, 0.53]);
        assert_eq!(clamped_chroma(intended), None);
    }

    #[test]
    fn clamped_chroma_is_some_out_of_gamut() {
        let intended = Oklch {
            l: 0.65,
            c: 0.4,
            h_deg: 160.0,
        };
        let (intended_c, measured_c) = clamped_chroma(intended).expect("chroma should clamp");
        assert_eq!(intended_c, intended.c);
        assert!(
            measured_c < intended_c,
            "measured {measured_c} not below intended {intended_c}"
        );
    }

    #[test]
    fn c_max_matches_the_green_cusp() {
        let c = c_max(0.866, 142.5);
        assert!((c - 0.29).abs() < 0.015, "c_max = {c}");
    }

    #[test]
    fn c_max_matches_a_known_ceiling_off_the_cusp() {
        let c = c_max(0.65, 161.0);
        assert!((c - 0.15).abs() < 0.015, "c_max = {c}");
    }

    #[test]
    fn c_max_is_tiny_near_white() {
        for h_deg in [0.0, 90.0, 180.0, 270.0] {
            let c = c_max(0.99, h_deg);
            assert!(c < 0.05, "c_max(0.99, {h_deg}) = {c}");
        }
    }
}
