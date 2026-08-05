//! Harness palette file: parsing and OKLCH-derived rows. The engine only ever
//! sees the resolved flat colour array (`Engine::set_palette`) and, if given,
//! a theme (`Engine::set_theme`).
//!
//! Line grammar (blank lines and `#` comments skipped); a colour source is a
//! `#RRGGBB` literal or a base name, optionally followed by OKLCH deltas
//! (`L±x` lightness, `C±x` chroma, `H±x` hue degrees):
//! - `base <name> <source> [deltas]` — a named base. Bases resolve top to
//!   bottom, so a base deriving from another sits below its parent.
//! - `<class> <source> [deltas]` — one `style::Paint` row.
//! - `theme <hue_deg | #RRGGBB>` — the patina end-state target hue, as a
//!   bare OKLCH hue or a colour whose hue is measured.
//!
//! Retuning a base moves everything derived from it, transitively, while
//! preserving every derived L/C/H contrast step.

use std::collections::HashMap;

use map_core::oklab;
use map_core::tiles::Paint;

/// Palette file, reloaded on P — lives beside this crate.
const PALETTE_FILE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/palette.txt");

/// One `load()` call's result: resolved palette rows plus, if the file set
/// one, the theme hue line.
pub struct LoadedPalette {
    pub colors: [[f32; 3]; Paint::COUNT],
    pub theme_hue: Option<f32>,
}

/// The built-in defaults overlaid with whatever `PALETTE_FILE` holds; missing
/// file or unparsable lines warn and fall back per row. `theme_hue` is `None`
/// with no `theme` line — the caller then leaves the engine's current theme
/// untouched rather than resetting it.
pub fn load() -> LoadedPalette {
    let mut colors = Paint::ALL.map(|paint| paint.color());
    let mut theme_hue = None;
    match std::fs::read_to_string(PALETTE_FILE) {
        Ok(text) => parse(&text, &mut colors, &mut theme_hue),
        Err(_) => log::warn!("{PALETTE_FILE} not found - using built in palette"),
    }
    LoadedPalette { colors, theme_hue }
}

/// Overlays `palette` with every valid row in `text` and sets `theme_hue` if
/// a `theme` line parses, warning on (and skipping) anything invalid. Bases
/// resolve first, top to bottom — a base deriving from another must sit below
/// its parent — then rows resolve, so a row may reference a base defined
/// anywhere in the file.
fn parse(text: &str, palette: &mut [[f32; 3]; Paint::COUNT], theme_hue: &mut Option<f32>) {
    let lines = || {
        text.lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
    };

    let mut bases: HashMap<&str, [f32; 3]> = HashMap::new();
    for line in lines() {
        let mut parts = line.split_whitespace();
        if parts.next() != Some("base") {
            continue;
        }
        match parts.next().and_then(|name| {
            let rgb = resolve_color(parts, &bases)?;
            Some((name, rgb))
        }) {
            Some((name, rgb)) => {
                bases.insert(name, rgb);
            }
            None => log::warn!("Invalid base in {PALETTE_FILE}: '{line}'"),
        }
    }

    for line in lines() {
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("base") => continue, // resolved above
            Some("theme") => match parts.next().and_then(parse_theme_hue) {
                Some(hue) => *theme_hue = Some(hue),
                None => log::warn!("Invalid theme line in {PALETTE_FILE}: '{line}'"),
            },
            Some(name) => {
                let resolved = paint_by_name(name)
                    .and_then(|paint| Some((paint, resolve_color(parts, &bases)?)));
                match resolved {
                    Some((paint, rgb)) => palette[paint as usize] = rgb,
                    None => log::warn!("Invalid line in {PALETTE_FILE}: '{line}'"),
                }
            }
            None => {}
        }
    }
}

/// `<source> [L±x] [C±x] [H±x]` -> a colour: `source` is a `#RRGGBB` literal
/// or the name of an already-resolved base, then OKLCH deltas apply in order.
fn resolve_color<'a>(
    mut parts: impl Iterator<Item = &'a str>,
    bases: &HashMap<&str, [f32; 3]>,
) -> Option<[f32; 3]> {
    let source = parts.next()?;
    let rgb = match parse_hex_color(source) {
        Some(rgb) => rgb,
        None => *bases.get(source)?,
    };

    let mut lch = oklab::srgb_to_oklch(rgb);
    let mut any_delta = false;
    for delta in parts {
        any_delta = true;
        let (channel, value) = delta.split_at_checked(1)?;
        let value: f32 = value.parse().ok()?;
        match channel {
            "L" => lch.l = (lch.l + value).clamp(0.0, 1.0),
            "C" => lch.c = (lch.c + value).max(0.0),
            "H" => lch.h_deg += value,
            _ => return None,
        }
    }
    // A delta-less source skips the OKLCH round trip entirely: a hex line
    // means exactly those bytes.
    if any_delta {
        Some(oklab::oklch_to_srgb(lch))
    } else {
        Some(rgb)
    }
}

/// A theme token -> target hue: a bare OKLCH hue in degrees, or a `#RRGGBB`
/// colour whose measured hue is taken.
fn parse_theme_hue(token: &str) -> Option<f32> {
    if let Some(rgb) = parse_hex_color(token) {
        return Some(oklab::srgb_to_oklch(rgb).h_deg);
    }
    token.parse::<f32>().ok()
}

fn parse_hex_color(token: &str) -> Option<[f32; 3]> {
    let hex = token.strip_prefix('#')?;
    if hex.len() != 6 {
        return None;
    }
    let v = u32::from_str_radix(hex, 16).ok()?;
    Some([
        ((v >> 16) & 0xFF) as f32 / 255.0,
        ((v >> 8) & 0xFF) as f32 / 255.0,
        (v & 0xFF) as f32 / 255.0,
    ])
}

fn paint_by_name(name: &str) -> Option<Paint> {
    Some(match name {
        "motorway" => Paint::Motorway,
        "trunk" => Paint::Trunk,
        "primary" => Paint::Primary,
        "secondary" => Paint::Secondary,
        "tertiary" => Paint::Tertiary,
        "minor" => Paint::Minor,
        "service" => Paint::Service,
        "path" => Paint::Path,
        "path_pedestrian" => Paint::PathPedestrian,
        "rail" => Paint::Rail,
        "waterway" => Paint::Waterway,
        "land" => Paint::Land,
        "water" => Paint::Water,
        "landcover" => Paint::Landcover,
        "landuse" => Paint::Landuse,
        "park" => Paint::Park,
        "building" => Paint::Building,
        "bridge" => Paint::Bridge,
        "pier" => Paint::Pier,
        "track" => Paint::Track,
        "debug" => Paint::Debug,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn defaults() -> [[f32; 3]; Paint::COUNT] {
        Paint::ALL.map(|paint| paint.color())
    }

    /// `parse` with the theme line ignored — most tests below only care
    /// about palette rows.
    fn parse_colors(text: &str, palette: &mut [[f32; 3]; Paint::COUNT]) {
        parse(text, palette, &mut None);
    }

    #[test]
    fn standalone_rows_overlay_and_bad_lines_leave_defaults() {
        let mut palette = defaults();
        parse_colors(
            "# comment\nland #FF0000\nnot_a_class #00FF00\nwater #00FF00 junk\n",
            &mut palette,
        );
        assert_eq!(palette[Paint::Land as usize], [1.0, 0.0, 0.0]);
        assert_eq!(
            palette[Paint::Water as usize],
            Paint::Water.color(),
            "trailing junk must not half-apply"
        );
    }

    #[test]
    fn derived_rows_apply_oklch_deltas_to_the_base() {
        let mut palette = defaults();
        parse_colors(
            "minor road\nmotorway road L-0.1 C+0.05 H-40\nbase road #F0EDE6\n",
            &mut palette,
        );
        // Delta-less derivation is the base itself (also proves bases resolve
        // regardless of definition order).
        let base = [
            0xF0 as f32 / 255.0,
            0xED as f32 / 255.0,
            0xE6 as f32 / 255.0,
        ];
        for (got, want) in palette[Paint::Minor as usize].iter().zip(&base) {
            assert!((got - want).abs() < 2e-3, "minor {got} vs base {want}");
        }

        let base_lch = oklab::srgb_to_oklch(base);
        let motorway = oklab::srgb_to_oklch(palette[Paint::Motorway as usize]);
        assert!((motorway.l - (base_lch.l - 0.1)).abs() < 1e-2);
        assert!((motorway.c - (base_lch.c + 0.05)).abs() < 1e-2);
        let hue_delta =
            (motorway.h_deg - (base_lch.h_deg - 40.0) + 180.0).rem_euclid(360.0) - 180.0;
        assert!(hue_delta.abs() < 1.0, "hue off by {hue_delta}");
    }

    #[test]
    fn bases_chain_and_the_root_moves_the_whole_family() {
        let mut palette = defaults();
        // Low-chroma base: every derived step stays well inside the sRGB
        // gamut, so no clamp interferes with the exact-delta assertions.
        parse_colors(
            "base land #8C8585\nbase road land L+0.1 H-10\nminor road\nsecondary road C+0.02\n",
            &mut palette,
        );
        let land = oklab::srgb_to_oklch([
            0x8C as f32 / 255.0,
            0x85 as f32 / 255.0,
            0x85 as f32 / 255.0,
        ]);
        let minor = oklab::srgb_to_oklch(palette[Paint::Minor as usize]);
        assert!(
            (minor.l - (land.l + 0.1)).abs() < 1e-2,
            "minor L {}",
            minor.l
        );
        let hue_delta = (minor.h_deg - (land.h_deg - 10.0) + 180.0).rem_euclid(360.0) - 180.0;
        assert!(hue_delta.abs() < 1.0, "minor hue off by {hue_delta}");

        let secondary = oklab::srgb_to_oklch(palette[Paint::Secondary as usize]);
        assert!(
            (secondary.c - (minor.c + 0.02)).abs() < 1e-2,
            "secondary C {} vs minor C {}",
            secondary.c,
            minor.c
        );
    }

    #[test]
    fn base_deriving_from_a_base_below_it_is_rejected() {
        let mut palette = defaults();
        parse_colors(
            "base road land L+0.1\nbase land #E65828\nminor road\n",
            &mut palette,
        );
        assert_eq!(
            palette[Paint::Minor as usize],
            Paint::Minor.color(),
            "row against an unresolved base must fall back to the default"
        );
    }

    #[test]
    fn unknown_base_and_bad_delta_are_rejected() {
        let mut palette = defaults();
        parse_colors(
            "minor nosuchbase L-0.1\nbase road #F0EDE6\nrail road X+0.1\n",
            &mut palette,
        );
        assert_eq!(palette[Paint::Minor as usize], Paint::Minor.color());
        assert_eq!(palette[Paint::Rail as usize], Paint::Rail.color());
    }

    #[test]
    fn theme_line_is_parsed() {
        let mut palette = defaults();
        let mut theme_hue = None;
        parse("theme 160\n", &mut palette, &mut theme_hue);
        assert_eq!(theme_hue, Some(160.0));
    }

    #[test]
    fn theme_hex_colour_yields_its_measured_hue() {
        let mut palette = defaults();
        let mut theme_hue = None;
        parse("theme #1AAA6A\n", &mut palette, &mut theme_hue);
        let hue = theme_hue.expect("hex theme parsed");
        assert!((hue - 157.1).abs() < 0.5, "measured hue {hue}");
    }

    #[test]
    fn bad_theme_line_warns_and_is_skipped() {
        let mut palette = defaults();
        let mut theme_hue = None;
        parse("theme not_a_number\n", &mut palette, &mut theme_hue);
        assert_eq!(theme_hue, None);
    }

    #[test]
    fn absent_theme_line_leaves_it_none() {
        let mut palette = defaults();
        let mut theme_hue = None;
        parse("land #FF0000\n", &mut palette, &mut theme_hue);
        assert_eq!(theme_hue, None);
    }
}
