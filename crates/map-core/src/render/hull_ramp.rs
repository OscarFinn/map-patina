//! Hull style ramp bake: per-style edge->interior gradient, curve-shaped and
//! OKLCH-interpolated, reusing `oklab` — the CPU-side source `render::mod`
//! bakes and uploads as the ramp texture the tile fill/line shaders sample.

use crate::oklab::{self, Oklch};

/// One style entry crossing the FFI boundary: edge quad (colour+alpha at
/// d=0), interior quad (colour+alpha at d=1), params quad (byte 0 = curve
/// ID, bytes 1-3 reserved zero). 12 bytes total — FFI contract source of
/// truth: `map_ffi::hulls::map_set_hull_styles`'s doc comment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HullStyleEntry {
    pub edge: [u8; 4],
    pub interior: [u8; 4],
    pub params: [u8; 4],
}

impl HullStyleEntry {
    /// Builds an entry from edge/interior RGBA and a curve ID — params
    /// bytes 1-3 are always the reserved zero.
    pub const fn new(edge: [u8; 4], interior: [u8; 4], curve: u8) -> Self {
        HullStyleEntry {
            edge,
            interior,
            params: [curve, 0, 0, 0],
        }
    }
}

/// Per-style gradient curve, selected by the params quad's byte 0.
/// Numbering is the FFI contract (`map_set_hull_styles`'s doc comment);
/// pinned to it by `curve_discriminants_match_the_ffi_contract`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum HullCurve {
    Linear = 0,
    Pow = 1,
    Smoothstep = 2,
}

/// Pow curve's ease-out exponent: reproduces the old glow's `(1-d)^2`
/// envelope on alpha (plain `pow(t, k)` would ease IN, not out).
const POW_EASE_K: f32 = 2.0;

impl HullCurve {
    /// Unknown IDs bake as linear — never an error.
    fn from_u8(v: u8) -> Self {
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
/// buffer, row-major (row = style index, column = t step). Rows beyond
/// `entries.len()` are all-zero — an unset style reads alpha 0, invisible by
/// construction. Entries past `RAMP_STYLE_CAP` are dropped (the FFI/engine
/// cap already enforces this; defensive here).
pub fn bake_ramp(entries: &[HullStyleEntry]) -> Vec<u8> {
    let mut ramp = vec![0u8; RAMP_STYLE_CAP * RAMP_STEPS * 4];
    for (row, entry) in entries.iter().take(RAMP_STYLE_CAP).enumerate() {
        let start = row * RAMP_STEPS * 4;
        bake_row(&mut ramp[start..start + RAMP_STEPS * 4], entry);
    }
    ramp
}

/// Bakes one style's 256-step row into `row` (already `RAMP_STEPS * 4`
/// bytes): OKLCH-lerped colour (curve-shaped t), plain-lerped alpha.
fn bake_row(row: &mut [u8], entry: &HullStyleEntry) {
    let edge = oklab::srgb_to_oklch(rgb_bytes_to_unit(entry.edge));
    let interior = oklab::srgb_to_oklch(rgb_bytes_to_unit(entry.interior));
    let curve = HullCurve::from_u8(entry.params[0]);
    let (edge_hue, interior_hue) = resolve_hues(edge, interior);
    let hue_arc = oklab::shortest_arc_hue(edge_hue, interior_hue);

    let edge_a = entry.edge[3] as f32;
    let interior_a = entry.interior[3] as f32;

    for i in 0..RAMP_STEPS {
        let t = i as f32 / (RAMP_STEPS - 1) as f32;
        let tc = curve.apply(t);

        let oklch = Oklch {
            l: lerp(edge.l, interior.l, tc),
            c: lerp(edge.c, interior.c, tc),
            h_deg: edge_hue + hue_arc * tc,
        };
        let rgb = oklab::oklch_to_srgb(oklch);
        let a = lerp(edge_a, interior_a, tc);

        let px = i * 4;
        row[px] = (rgb[0] * 255.0).round() as u8;
        row[px + 1] = (rgb[1] * 255.0).round() as u8;
        row[px + 2] = (rgb[2] * 255.0).round() as u8;
        row[px + 3] = a.round() as u8;
    }

    warn_if_clamped(entry, edge, "edge");
    warn_if_clamped(entry, interior, "interior");
}

/// The hue each endpoint contributes to the lerp: an achromatic endpoint (C
/// at or below [`ACHROMATIC_CHROMA_EPS`]) has no meaningful hue of its own,
/// so it adopts the other endpoint's instead of lerping toward whatever
/// noise `atan2` produced near zero chroma.
fn resolve_hues(edge: Oklch, interior: Oklch) -> (f32, f32) {
    let edge_achromatic = edge.c <= ACHROMATIC_CHROMA_EPS;
    let interior_achromatic = interior.c <= ACHROMATIC_CHROMA_EPS;
    match (edge_achromatic, interior_achromatic) {
        (true, false) => (interior.h_deg, interior.h_deg),
        (false, true) => (edge.h_deg, edge.h_deg),
        _ => (edge.h_deg, interior.h_deg),
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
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
