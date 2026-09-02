//! One gradient between two colours, interpolated in OKLCH over normalised
//! depth: the colour maths `style_rows` bakes a style's gradient fills with.

use crate::oklab::{self, Oklch};

/// A gradient's shaping curve. Numbering is the FFI contract
/// (`map_set_shapes`'s layer encoding); pinned to it by
/// `curve_discriminants_match_the_ffi_contract`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum HullCurve {
    #[default]
    Linear = 0,
    Pow = 1,
    Smoothstep = 2,
}

/// Pow curve's exponent, applied as an ease OUT — a `(1-t)^k` envelope, so
/// the gradient moves fast near the rim and settles deeper in.
const POW_EASE_K: f32 = 2.0;

impl HullCurve {
    /// Unknown IDs bake as linear — never an error.
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => HullCurve::Pow,
            2 => HullCurve::Smoothstep,
            _ => HullCurve::Linear,
        }
    }

    /// Shapes linear progress `t` (0-1) into this curve's progress (0-1).
    fn apply(self, t: f32) -> f32 {
        match self {
            HullCurve::Linear => t,
            HullCurve::Pow => 1.0 - (1.0 - t).powf(POW_EASE_K),
            HullCurve::Smoothstep => t * t * (3.0 - 2.0 * t),
        }
    }
}

/// Which way a gradient's hue travels round the wheel. Numbering is the FFI
/// contract (`map_set_shapes`'s layer encoding); pinned to it by
/// `hue_direction_discriminants_match_the_ffi_contract`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum HullHueDirection {
    #[default]
    Shortest = 0,
    Anticlockwise = 1,
    Clockwise = 2,
    Longest = 3,
}

impl HullHueDirection {
    /// Unknown IDs bake as shortest — never an error.
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => HullHueDirection::Anticlockwise,
            2 => HullHueDirection::Clockwise,
            3 => HullHueDirection::Longest,
            _ => HullHueDirection::Shortest,
        }
    }

    /// Signed degrees to add to `from` reaching `to`, travelling this
    /// direction round the hue wheel.
    fn hue_delta(self, from: f32, to: f32) -> f32 {
        match self {
            HullHueDirection::Shortest => oklab::shortest_arc_hue(from, to),
            HullHueDirection::Anticlockwise => (to - from).rem_euclid(360.0),
            HullHueDirection::Clockwise => (to - from).rem_euclid(360.0) - 360.0,
            HullHueDirection::Longest => {
                let shortest = oklab::shortest_arc_hue(from, to);
                if shortest > 0.0 {
                    shortest - 360.0
                } else {
                    shortest + 360.0
                }
            }
        }
    }
}

/// Chroma at or below this counts as achromatic — an endpoint here has no
/// meaningful hue of its own (see `resolve_hues`).
const ACHROMATIC_CHROMA_EPS: f32 = 1e-4;

/// One gradient's endpoints resolved once, ready to be evaluated at any
/// progress along the ramp: both ends in OKLCH, the hue arc the chosen
/// direction travels, and the curve/span shaping applied to progress.
pub(super) struct HullRamp {
    edge: Oklch,
    interior: Oklch,
    edge_hue: f32,
    hue_arc: f32,
    edge_a: f32,
    interior_a: f32,
    curve: HullCurve,
    span: u8,
}

impl HullRamp {
    pub(super) fn new(
        edge: [u8; 4],
        interior: [u8; 4],
        curve: HullCurve,
        span: u8,
        direction: HullHueDirection,
    ) -> Self {
        let edge_oklch = oklab::srgb_to_oklch(rgb_bytes_to_unit(edge));
        let interior_oklch = oklab::srgb_to_oklch(rgb_bytes_to_unit(interior));
        warn_if_clamped(edge, edge_oklch, "edge");
        warn_if_clamped(interior, interior_oklch, "interior");
        let (edge_hue, interior_hue, no_arc) = resolve_hues(edge_oklch, interior_oklch);
        Self {
            edge: edge_oklch,
            interior: interior_oklch,
            edge_hue,
            hue_arc: if no_arc {
                0.0
            } else {
                direction.hue_delta(edge_hue, interior_hue)
            },
            edge_a: edge[3] as f32,
            interior_a: interior[3] as f32,
            curve,
            span,
        }
    }

    /// The gradient at linear progress `t` (0 at the edge, 1 at the
    /// interior): sRGB channels in 0-1, alpha on the wire's own 0-255 scale.
    pub(super) fn sample(&self, t: f32) -> ([f32; 3], f32) {
        let tc = self.curve.apply(apply_span(t, self.span));
        let rgb = oklab::oklch_to_srgb(Oklch {
            l: lerp(self.edge.l, self.interior.l, tc),
            c: lerp(self.edge.c, self.interior.c, tc),
            h_deg: self.edge_hue + self.hue_arc * tc,
        });
        (rgb, lerp(self.edge_a, self.interior_a, tc))
    }
}

/// The hue each endpoint contributes to the lerp, and whether there's no
/// arc to travel: an achromatic endpoint (C <= [`ACHROMATIC_CHROMA_EPS`])
/// has no meaningful hue, so it adopts the other endpoint's rather than
/// lerping toward `atan2` noise near zero chroma. Direction never applies
/// then — both ends are the same hue by construction.
fn resolve_hues(edge: Oklch, interior: Oklch) -> (f32, f32, bool) {
    let edge_achromatic = edge.c <= ACHROMATIC_CHROMA_EPS;
    let interior_achromatic = interior.c <= ACHROMATIC_CHROMA_EPS;
    match (edge_achromatic, interior_achromatic) {
        (true, false) => (interior.h_deg, interior.h_deg, true),
        (false, true) => (edge.h_deg, edge.h_deg, true),
        _ => (edge.h_deg, interior.h_deg, false),
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Remaps linear progress `t` (0-1) by the span byte: 0 = unset = identity
/// (the full depth); 1-255 stretches `t` so the gradient completes over
/// `span/255` of it, holding at 1.0 past that. Applied before the curve so
/// the curve always shapes a plain 0-1 ramp.
fn apply_span(t: f32, span_byte: u8) -> f32 {
    if span_byte == 0 {
        t
    } else {
        (t / (span_byte as f32 / 255.0)).min(1.0)
    }
}

fn rgb_bytes_to_unit(rgba: [u8; 4]) -> [f32; 3] {
    [
        rgba[0] as f32 / 255.0,
        rgba[1] as f32 / 255.0,
        rgba[2] as f32 / 255.0,
    ]
}

/// Logs the same diagnostic `patina::bake_lut` uses when an endpoint's
/// intended chroma got clamped hitting the sRGB gamut edge.
fn warn_if_clamped(rgba: [u8; 4], endpoint: Oklch, which: &str) {
    if let Some((intended_c, measured_c)) = oklab::clamped_chroma(endpoint) {
        log::warn!(
            "gradient {rgba:?}: {which} endpoint past the sRGB gamut edge \
             (intended C {intended_c:.3}, gamut ceiling here {measured_c:.3})"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ramp from the plain wire values: curve and hue direction as their
    /// contract ids, so a test reads the same way the wire does.
    fn ramp(edge: [u8; 4], interior: [u8; 4], curve: u8, span: u8, hue: u8) -> HullRamp {
        HullRamp::new(
            edge,
            interior,
            HullCurve::from_u8(curve),
            span,
            HullHueDirection::from_u8(hue),
        )
    }

    /// The hue at progress `t`, degrees — what every direction test measures.
    fn hue_at(ramp: &HullRamp, t: f32) -> f32 {
        oklab::srgb_to_oklch(ramp.sample(t).0).h_deg
    }

    #[test]
    fn curve_discriminants_match_the_ffi_contract() {
        assert_eq!(HullCurve::Linear as u8, 0);
        assert_eq!(HullCurve::Pow as u8, 1);
        assert_eq!(HullCurve::Smoothstep as u8, 2);
    }

    #[test]
    fn unknown_curve_id_samples_identical_to_linear() {
        let known = ramp([200, 100, 50, 255], [10, 20, 220, 0], 0, 0, 0);
        let unknown = ramp([200, 100, 50, 255], [10, 20, 220, 0], 99, 0, 0);
        for i in 0..=8 {
            let t = i as f32 / 8.0;
            assert_eq!(known.sample(t), unknown.sample(t), "t={t}");
        }
    }

    #[test]
    fn hue_direction_discriminants_match_the_ffi_contract() {
        assert_eq!(HullHueDirection::Shortest as u8, 0);
        assert_eq!(HullHueDirection::Anticlockwise as u8, 1);
        assert_eq!(HullHueDirection::Clockwise as u8, 2);
        assert_eq!(HullHueDirection::Longest as u8, 3);
    }

    #[test]
    fn shortest_direction_matches_the_plain_oklch_lerp() {
        let (edge_rgba, interior_rgba) = ([200u8, 30, 30, 255], [30u8, 200, 30, 255]);
        let ramp = ramp(edge_rgba, interior_rgba, 0, 0, 0);

        let edge = oklab::srgb_to_oklch(rgb_bytes_to_unit(edge_rgba));
        let interior = oklab::srgb_to_oklch(rgb_bytes_to_unit(interior_rgba));
        let hue_arc = oklab::shortest_arc_hue(edge.h_deg, interior.h_deg);

        for i in 0..=4 {
            let t = i as f32 / 4.0;
            let expected = oklab::oklch_to_srgb(Oklch {
                l: lerp(edge.l, interior.l, t),
                c: lerp(edge.c, interior.c, t),
                h_deg: edge.h_deg + hue_arc * t,
            });
            let (got, _) = ramp.sample(t);
            for (g, e) in got.iter().zip(&expected) {
                assert!(
                    (g - e).abs() < 1e-4,
                    "t={t}: {got:?} vs expected {expected:?}"
                );
            }
        }
    }

    #[test]
    fn anticlockwise_and_clockwise_traverse_opposite_sides_of_the_wheel() {
        let red = [255u8, 0, 0, 255];
        let green = [0u8, 255, 0, 255];
        let edge_hue = oklab::srgb_to_oklch(rgb_bytes_to_unit(red)).h_deg;
        let interior_hue = oklab::srgb_to_oklch(rgb_bytes_to_unit(green)).h_deg;

        let acw_arc = (interior_hue - edge_hue).rem_euclid(360.0);
        let cw_arc = acw_arc - 360.0;
        let expected_acw_mid = edge_hue + acw_arc * 0.5;
        let expected_cw_mid = edge_hue + cw_arc * 0.5;

        let acw_mid_hue = hue_at(&ramp(red, green, 0, 0, 1), 0.5);
        let cw_mid_hue = hue_at(&ramp(red, green, 0, 0, 2), 0.5);

        assert!(
            oklab::shortest_arc_hue(acw_mid_hue, expected_acw_mid).abs() < 3.0,
            "anticlockwise mid hue {acw_mid_hue}, expected near {expected_acw_mid}"
        );
        assert!(
            oklab::shortest_arc_hue(cw_mid_hue, expected_cw_mid).abs() < 3.0,
            "clockwise mid hue {cw_mid_hue}, expected near {expected_cw_mid}"
        );
        // The two directions land on opposite sides of the wheel for this pair.
        assert!(
            oklab::shortest_arc_hue(acw_mid_hue, cw_mid_hue).abs() > 90.0,
            "anticlockwise {acw_mid_hue} and clockwise {cw_mid_hue} too close together"
        );
    }

    #[test]
    fn longest_direction_is_360_minus_the_shortest_arc() {
        let (edge_rgba, interior_rgba) = ([200u8, 30, 30, 255], [30u8, 200, 30, 255]);
        let edge = oklab::srgb_to_oklch(rgb_bytes_to_unit(edge_rgba));
        let interior = oklab::srgb_to_oklch(rgb_bytes_to_unit(interior_rgba));
        let shortest = oklab::shortest_arc_hue(edge.h_deg, interior.h_deg);
        let expected_longest_arc = if shortest > 0.0 {
            shortest - 360.0
        } else {
            shortest + 360.0
        };
        assert!((expected_longest_arc.abs() - (360.0 - shortest.abs())).abs() < 1e-3);

        let t = 0.5;
        let expected_hue = edge.h_deg + expected_longest_arc * t;
        let got_hue = hue_at(&ramp(edge_rgba, interior_rgba, 0, 0, 3), t);
        assert!(
            oklab::shortest_arc_hue(got_hue, expected_hue).abs() < 3.0,
            "got mid hue {got_hue}, expected near {expected_hue}"
        );
    }

    #[test]
    fn unknown_hue_direction_byte_travels_the_shortest_arc() {
        let (edge, interior) = ([200u8, 30, 30, 255], [30u8, 200, 30, 255]);
        let known = hue_at(&ramp(edge, interior, 0, 0, 0), 0.5);
        let unknown = hue_at(&ramp(edge, interior, 0, 0, 99), 0.5);
        assert!(oklab::shortest_arc_hue(known, unknown).abs() < 1e-3);
    }

    #[test]
    fn achromatic_endpoint_ignores_hue_direction() {
        let grey = [128u8, 128, 128, 255];
        let vivid = [10u8, 200, 60, 255];
        let shortest = ramp(grey, vivid, 0, 0, 0);
        for direction in [2u8, 3] {
            let other = ramp(grey, vivid, 0, 0, direction);
            for i in 0..=4 {
                let t = i as f32 / 4.0;
                assert_eq!(shortest.sample(t), other.sample(t), "direction {direction}");
            }
        }
    }

    #[test]
    fn progress_zero_is_the_edge_endpoint() {
        let edge = [200u8, 100, 50, 255];
        let (rgb, alpha) = ramp(edge, [10, 20, 220, 128], 0, 0, 0).sample(0.0);
        for (got, want) in rgb.iter().zip(&edge[..3]) {
            assert!((got * 255.0 - *want as f32).abs() < 0.5, "{rgb:?}");
        }
        assert_eq!(alpha, edge[3] as f32);
    }

    #[test]
    fn progress_one_is_the_interior_endpoint() {
        let interior = [10u8, 20, 220, 128];
        let (rgb, alpha) = ramp([200, 100, 50, 255], interior, 0, 0, 0).sample(1.0);
        for (got, want) in rgb.iter().zip(&interior[..3]) {
            assert!((got * 255.0 - *want as f32).abs() < 0.5, "{rgb:?}");
        }
        assert_eq!(alpha, interior[3] as f32);
    }

    #[test]
    fn pow_curve_matches_the_ease_out_envelope_on_alpha() {
        let ramp = ramp([0, 0, 0, 0], [0, 0, 0, 255], 1, 0, 0);
        for i in 1..8 {
            let t = i as f32 / 8.0;
            let expected = (1.0 - (1.0 - t).powf(POW_EASE_K)) * 255.0;
            let (_, got) = ramp.sample(t);
            assert!(
                (got - expected).abs() < 1e-3,
                "t={t}: got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn span_zero_is_the_identity_remap() {
        for t in [0.0, 0.25, 0.5, 0.75, 1.0] {
            assert_eq!(apply_span(t, 0), t);
        }
    }

    #[test]
    fn a_span_reaches_the_interior_at_its_fraction_and_holds_beyond() {
        let span: u8 = 128;
        let fraction = span as f32 / 255.0;
        let interior = [10u8, 20, 220, 128];
        let ramp = ramp([200, 100, 50, 255], interior, 0, span, 0);
        for t in [fraction, fraction + 0.1, 1.0] {
            let (rgb, alpha) = ramp.sample(t);
            for (got, want) in rgb.iter().zip(&interior[..3]) {
                assert!((got * 255.0 - *want as f32).abs() < 0.5, "t={t}: {rgb:?}");
            }
            assert_eq!(alpha, interior[3] as f32, "t={t}");
        }
    }

    #[test]
    fn span_composes_with_a_non_linear_curve() {
        let span: u8 = 128;
        let fraction = span as f32 / 255.0;
        let interior = [0u8, 0, 0, 255];
        let ramp = ramp([0, 0, 0, 0], interior, 1, span, 0); // pow

        // Within the span: half way along it, then the pow ease-out shapes it.
        let t_span: f32 = 0.5;
        let expected = (1.0 - (1.0 - t_span).powf(POW_EASE_K)) * 255.0;
        let (_, got) = ramp.sample(fraction * t_span);
        assert!(
            (got - expected).abs() < 1e-3,
            "got {got}, expected {expected}"
        );

        // Past the span: held at the interior alpha.
        let (_, past) = ramp.sample(fraction + 0.1);
        assert_eq!(past, interior[3] as f32);
    }

    #[test]
    fn achromatic_endpoint_adopts_the_other_endpoints_hue() {
        // Grey edge, vivid interior: the mid-ramp colour should sit near the
        // interior's hue rather than drifting through an arbitrary one.
        let grey = [128u8, 128, 128, 255];
        let vivid = [10u8, 200, 60, 255];
        let mid_hue = hue_at(&ramp(grey, vivid, 0, 0, 0), 0.8);
        let interior_hue = oklab::srgb_to_oklch(rgb_bytes_to_unit(vivid)).h_deg;
        let hue_off = oklab::shortest_arc_hue(mid_hue, interior_hue).abs();
        assert!(hue_off < 5.0, "hue drifted: off by {hue_off}");
    }
}
