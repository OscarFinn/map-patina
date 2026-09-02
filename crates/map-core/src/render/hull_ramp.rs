//! Hull style ramp bake: per-style edge->interior gradient, curve-shaped and
//! OKLCH-interpolated, reusing `oklab` — the CPU-side source `render::mod`
//! bakes and uploads as the ramp texture the tile fill/line shaders sample.

use crate::oklab::{self, Oklch};

/// One style entry crossing the FFI boundary: edge quad (colour+alpha at
/// d=0), interior quad (colour+alpha at d=1), params quad (byte 0 = curve
/// ID, byte 1 = gradient span, byte 2 = hue direction, byte 3 reserved
/// zero — encodings on `HullCurve`/`HullHueDirection`). 12 bytes total;
/// FFI contract source of truth: `map_ffi::hulls::map_set_hull_styles`'s
/// doc comment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HullStyleEntry {
    pub edge: [u8; 4],
    pub interior: [u8; 4],
    pub params: [u8; 4],
}

impl HullStyleEntry {
    /// Builds an entry from edge/interior RGBA and a curve ID — params byte
    /// 1 (span) and byte 2 (hue direction) default to 0 (unset = full strip /
    /// shortest arc), byte 3 is always the reserved zero.
    pub const fn new(edge: [u8; 4], interior: [u8; 4], curve: u8) -> Self {
        HullStyleEntry {
            edge,
            interior,
            params: [curve, 0, 0, 0],
        }
    }

    /// Sets the gradient span byte (params byte 1) — 0 = unset = full strip;
    /// 1-255 = span as `value/255` of the strip.
    pub const fn with_span(mut self, span: u8) -> Self {
        self.params[1] = span;
        self
    }

    /// Sets the hue direction byte (params byte 2) — see `HullHueDirection`
    /// for the numbering; unknown values bake as shortest arc.
    pub const fn with_hue_direction(mut self, direction: u8) -> Self {
        self.params[2] = direction;
        self
    }
}

/// Per-style gradient curve, selected by the params quad's byte 0.
/// Numbering is the FFI contract (`map_set_hull_styles`'s doc comment);
/// pinned to it by `curve_discriminants_match_the_ffi_contract`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum HullCurve {
    #[default]
    Linear = 0,
    Pow = 1,
    Smoothstep = 2,
}

/// Pow curve's ease-out exponent: reproduces the old glow's `(1-d)^2`
/// envelope on alpha (plain `pow(t, k)` would ease IN, not out).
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

/// Per-style hue travel direction, selected by the params quad's byte 2.
/// Numbering is the FFI contract (`map_set_hull_styles`'s doc comment);
/// pinned to it by `hue_direction_discriminants_match_the_ffi_contract`.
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

/// Ramp steps per style (t = i/255) — the baked texture's column count
/// (`render::mod`'s `HULL_STYLES_WIDTH`).
const RAMP_STEPS: usize = 256;
/// Style rows the ramp bakes — the baked texture's row count
/// (`render::mod`'s `HULL_STYLES_HEIGHT`), and `map_set_hull_styles`'s cap.
pub const RAMP_STYLE_CAP: usize = 256;

/// Chroma at or below this counts as achromatic — an endpoint here has no
/// meaningful hue of its own (see `resolve_hues`).
const ACHROMATIC_CHROMA_EPS: f32 = 1e-4;

/// Bakes `entries` into a `RAMP_STYLE_CAP`(style) x `RAMP_STEPS`(t) RGBA byte
/// buffer, row-major. Rows beyond `entries.len()` are all-zero (alpha 0,
/// invisible). Entries past `RAMP_STYLE_CAP` are dropped defensively — the
/// FFI/engine cap already enforces this.
pub fn bake_ramp(entries: &[HullStyleEntry]) -> Vec<u8> {
    let mut ramp = vec![0u8; RAMP_STYLE_CAP * RAMP_STEPS * 4];
    for (row, entry) in entries.iter().take(RAMP_STYLE_CAP).enumerate() {
        let start = row * RAMP_STEPS * 4;
        bake_row(&mut ramp[start..start + RAMP_STEPS * 4], entry);
    }
    ramp
}

/// Bakes one style's 256-step row into `row` (already `RAMP_STEPS * 4`
/// bytes): OKLCH-lerped colour (span-remapped, curve-shaped t), plain-lerped
/// alpha.
fn bake_row(row: &mut [u8], entry: &HullStyleEntry) {
    let ramp = HullRamp::new(
        entry.edge,
        entry.interior,
        HullCurve::from_u8(entry.params[0]),
        entry.params[1],
        HullHueDirection::from_u8(entry.params[2]),
    );

    for (i, texel) in row.chunks_exact_mut(4).enumerate().take(RAMP_STEPS) {
        let (rgb, a) = ramp.sample(i as f32 / (RAMP_STEPS - 1) as f32);
        texel[0] = (rgb[0] * 255.0).round() as u8;
        texel[1] = (rgb[1] * 255.0).round() as u8;
        texel[2] = (rgb[2] * 255.0).round() as u8;
        texel[3] = a.round() as u8;
    }

    warn_if_clamped(entry, ramp.edge, "edge");
    warn_if_clamped(entry, ramp.interior, "interior");
}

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

/// Remaps linear strip progress `t` (0-1) by the params byte-1 span: 0 =
/// unset = identity (full strip); 1-255 stretches `t` so the curve
/// completes over `span/255` of the strip, holding at 1.0 past it. Applied
/// before the curve so the curve always shapes a plain 0-1 ramp.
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
fn warn_if_clamped(entry: &HullStyleEntry, endpoint: Oklch, which: &str) {
    if let Some((intended_c, measured_c)) = oklab::clamped_chroma(endpoint) {
        log::warn!(
            "hull style {entry:?}: {which} endpoint past the sRGB gamut edge \
             (intended C {intended_c:.3}, gamut ceiling here {measured_c:.3})"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row_of(entries: &[HullStyleEntry], style: usize) -> Vec<u8> {
        let ramp = bake_ramp(entries);
        ramp[style * RAMP_STEPS * 4..(style + 1) * RAMP_STEPS * 4].to_vec()
    }

    fn column(row: &[u8], t_step: usize) -> [u8; 4] {
        let px = t_step * 4;
        [row[px], row[px + 1], row[px + 2], row[px + 3]]
    }

    #[test]
    fn curve_discriminants_match_the_ffi_contract() {
        assert_eq!(HullCurve::Linear as u8, 0);
        assert_eq!(HullCurve::Pow as u8, 1);
        assert_eq!(HullCurve::Smoothstep as u8, 2);
    }

    #[test]
    fn unknown_curve_id_bakes_identical_to_linear() {
        let known = HullStyleEntry::new([200, 100, 50, 255], [10, 20, 220, 0], 0);
        let unknown = HullStyleEntry::new([200, 100, 50, 255], [10, 20, 220, 0], 99);
        assert_eq!(row_of(&[known], 0), row_of(&[unknown], 0));
    }

    #[test]
    fn hue_direction_discriminants_match_the_ffi_contract() {
        assert_eq!(HullHueDirection::Shortest as u8, 0);
        assert_eq!(HullHueDirection::Anticlockwise as u8, 1);
        assert_eq!(HullHueDirection::Clockwise as u8, 2);
        assert_eq!(HullHueDirection::Longest as u8, 3);
    }

    #[test]
    fn shortest_direction_matches_the_original_shortest_arc_formula() {
        let entry = HullStyleEntry::new([200, 30, 30, 255], [30, 200, 30, 255], 0);
        let row = row_of(&[entry], 0);

        let edge = oklab::srgb_to_oklch(rgb_bytes_to_unit(entry.edge));
        let interior = oklab::srgb_to_oklch(rgb_bytes_to_unit(entry.interior));
        let hue_arc = oklab::shortest_arc_hue(edge.h_deg, interior.h_deg);

        for i in [0usize, 64, 128, 192, 255] {
            let t = i as f32 / (RAMP_STEPS - 1) as f32;
            let expected_oklch = Oklch {
                l: lerp(edge.l, interior.l, t),
                c: lerp(edge.c, interior.c, t),
                h_deg: edge.h_deg + hue_arc * t,
            };
            let expected_rgb = oklab::oklch_to_srgb(expected_oklch);
            let got = column(&row, i);
            for (g, e) in got[..3].iter().zip(&expected_rgb) {
                let e_byte = (e * 255.0).round() as u8;
                assert!(
                    g.abs_diff(e_byte) <= 1,
                    "i={i}: {got:?} vs expected rgb byte {e_byte}"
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

        let acw_row = row_of(
            &[HullStyleEntry::new(red, green, 0).with_hue_direction(1)],
            0,
        );
        let cw_row = row_of(
            &[HullStyleEntry::new(red, green, 0).with_hue_direction(2)],
            0,
        );
        let acw_mid_hue = oklab::srgb_to_oklch(rgb_bytes_to_unit(column(&acw_row, 128))).h_deg;
        let cw_mid_hue = oklab::srgb_to_oklch(rgb_bytes_to_unit(column(&cw_row, 128))).h_deg;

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
        let entry = HullStyleEntry::new([200, 30, 30, 255], [30, 200, 30, 255], 0);
        let edge = oklab::srgb_to_oklch(rgb_bytes_to_unit(entry.edge));
        let interior = oklab::srgb_to_oklch(rgb_bytes_to_unit(entry.interior));
        let shortest = oklab::shortest_arc_hue(edge.h_deg, interior.h_deg);
        let expected_longest_arc = if shortest > 0.0 {
            shortest - 360.0
        } else {
            shortest + 360.0
        };
        assert!((expected_longest_arc.abs() - (360.0 - shortest.abs())).abs() < 1e-3);

        let row = row_of(&[entry.with_hue_direction(3)], 0);
        let t = 128.0 / (RAMP_STEPS - 1) as f32;
        let expected_hue = edge.h_deg + expected_longest_arc * t;
        let got_hue = oklab::srgb_to_oklch(rgb_bytes_to_unit(column(&row, 128))).h_deg;
        assert!(
            oklab::shortest_arc_hue(got_hue, expected_hue).abs() < 3.0,
            "got mid hue {got_hue}, expected near {expected_hue}"
        );
    }

    #[test]
    fn unknown_hue_direction_byte_bakes_as_shortest() {
        let known = HullStyleEntry::new([200, 30, 30, 255], [30, 200, 30, 255], 0);
        let unknown =
            HullStyleEntry::new([200, 30, 30, 255], [30, 200, 30, 255], 0).with_hue_direction(99);
        assert_eq!(row_of(&[known], 0), row_of(&[unknown], 0));
    }

    #[test]
    fn achromatic_endpoint_ignores_hue_direction() {
        let grey = [128u8, 128, 128, 255];
        let vivid = [10u8, 200, 60, 255];
        let shortest_row = row_of(&[HullStyleEntry::new(grey, vivid, 0)], 0);
        let clockwise_row = row_of(
            &[HullStyleEntry::new(grey, vivid, 0).with_hue_direction(2)],
            0,
        );
        let longest_row = row_of(
            &[HullStyleEntry::new(grey, vivid, 0).with_hue_direction(3)],
            0,
        );
        assert_eq!(shortest_row, clockwise_row);
        assert_eq!(shortest_row, longest_row);
    }

    #[test]
    fn column_zero_is_the_edge_quad() {
        let entry = HullStyleEntry::new([200, 100, 50, 255], [10, 20, 220, 128], 0);
        let row = row_of(&[entry], 0);
        let got = column(&row, 0);
        for (g, e) in got.iter().zip(&entry.edge) {
            assert!(g.abs_diff(*e) <= 1, "{got:?} vs edge {:?}", entry.edge);
        }
    }

    #[test]
    fn column_255_is_the_interior_quad() {
        let entry = HullStyleEntry::new([200, 100, 50, 255], [10, 20, 220, 128], 0);
        let row = row_of(&[entry], 0);
        let got = column(&row, RAMP_STEPS - 1);
        for (g, e) in got.iter().zip(&entry.interior) {
            assert!(
                g.abs_diff(*e) <= 1,
                "{got:?} vs interior {:?}",
                entry.interior
            );
        }
    }

    #[test]
    fn pow_curve_matches_the_ease_out_envelope_on_alpha() {
        let entry = HullStyleEntry::new([0, 0, 0, 0], [0, 0, 0, 255], 1);
        let row = row_of(&[entry], 0);
        for i in [32usize, 96, 160, 224] {
            let t = i as f32 / (RAMP_STEPS - 1) as f32;
            let expected = (1.0 - (1.0 - t).powf(2.0)) * 255.0;
            let got = column(&row, i)[3] as f32;
            assert!(
                (got - expected).abs() <= 1.0,
                "t={t}: got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn all_zero_style_bakes_all_zero() {
        let row = row_of(&[HullStyleEntry::default()], 0);
        assert!(row.iter().all(|&b| b == 0));
    }

    #[test]
    fn unset_style_rows_stay_all_zero() {
        let entry = HullStyleEntry::new([200, 100, 50, 255], [10, 20, 220, 128], 0);
        let row = row_of(&[entry], 1); // row 1: never set
        assert!(row.iter().all(|&b| b == 0));
    }

    #[test]
    fn span_zero_is_the_identity_remap() {
        for t in [0.0, 0.25, 0.5, 0.75, 1.0] {
            assert_eq!(apply_span(t, 0), t);
        }
    }

    #[test]
    fn span_128_reaches_interior_at_its_fraction_and_holds_beyond() {
        let entry = HullStyleEntry::new([200, 100, 50, 255], [10, 20, 220, 128], 0).with_span(128);
        let row = row_of(&[entry], 0);
        // i=128: t = 128/255, span fraction = 128/255 -> t_span == 1.0 exactly.
        for i in [128usize, 160, 224, 255] {
            let got = column(&row, i);
            for (g, e) in got.iter().zip(&entry.interior) {
                assert!(
                    g.abs_diff(*e) <= 1,
                    "i={i}: {got:?} vs interior {:?}",
                    entry.interior
                );
            }
        }
    }

    #[test]
    fn span_composes_with_a_non_linear_curve() {
        let entry = HullStyleEntry::new([0, 0, 0, 0], [0, 0, 0, 255], 1).with_span(128); // pow
        let row = row_of(&[entry], 0);

        // Within the span: t=64/255 remaps to t_span=0.5 (span fraction is
        // 128/255), then the pow ease-out shapes it.
        let t_span: f32 = 0.5;
        let expected = (1.0 - (1.0 - t_span).powf(POW_EASE_K)) * 255.0;
        let got = column(&row, 64)[3] as f32;
        assert!(
            (got - expected).abs() <= 1.0,
            "got {got}, expected {expected}"
        );

        // Past the span: held at the interior alpha.
        let got_past = column(&row, 200)[3];
        assert_eq!(got_past, entry.interior[3]);
    }

    #[test]
    fn achromatic_endpoint_adopts_the_other_endpoints_hue() {
        // Grey edge, vivid interior: the mid-ramp colour should sit near the
        // interior's hue rather than drifting through an arbitrary one.
        let grey = [128u8, 128, 128, 255];
        let vivid = [10u8, 200, 60, 255];
        let entry = HullStyleEntry::new(grey, vivid, 0);
        let row = row_of(&[entry], 0);
        let mid = column(&row, 200);
        let mid_oklch = oklab::srgb_to_oklch([
            mid[0] as f32 / 255.0,
            mid[1] as f32 / 255.0,
            mid[2] as f32 / 255.0,
        ]);
        let interior_oklch = oklab::srgb_to_oklch([
            vivid[0] as f32 / 255.0,
            vivid[1] as f32 / 255.0,
            vivid[2] as f32 / 255.0,
        ]);
        let hue_off = oklab::shortest_arc_hue(mid_oklch.h_deg, interior_oklch.h_deg).abs();
        assert!(hue_off < 5.0, "hue drifted: off by {hue_off}");
    }
}
