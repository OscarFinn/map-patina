//! Style file parsing: palette.txt grammar, resolution, and the engine's
//! compiled-in default. `crates/map-desktop/src/palette.rs` reloads the same
//! file from disk via `parse`; this module owns the grammar itself.
//!
//! Line grammar (blank lines and `#` comments skipped); a colour source is a
//! `#RRGGBB` literal or a base name, optionally followed by OKLCH deltas
//! (`L±x` lightness, `C±x` chroma, `H±x` hue degrees):
//! - `base <name> <source> [deltas]` — a named base. Bases resolve top to
//!   bottom, so a base deriving from another sits below its parent.
//! - `<class> <source> [deltas]` — one `style::Paint` row.
//! - `contrast <name> L<m> C<m> H<m>` — named multiplier set; channel tokens
//!   are optional, any order, missing ones default to 1.0.
//! - `contrast base <name>` — applies a set to scale every base/row delta.
//! - `theme <#RRGGBB> [<set-name>]` — the patina end-state target colour,
//!   optionally scaled by a named contrast set.
//!
//! Retuning a base moves everything derived from it, transitively, while
//! preserving every derived L/C/H contrast step.

use std::collections::HashMap;

use crate::oklab;
use crate::patina::Contrast;
use crate::tiles::Paint;

/// The engine's built-in style: palette.txt compiled in.
const EMBEDDED_STYLE: &str = include_str!("../palette.txt");

/// One `parse()` call's result: resolved palette rows plus, if the source set
/// one, the theme line and its contrast set.
pub struct LoadedPalette {
    pub colors: [[f32; 3]; Paint::COUNT],
    pub theme: Option<[f32; 3]>,
    pub theme_contrast: Option<Contrast>,
}

/// The embedded style resolved: built-in Paint colours overlaid with the
/// compiled-in palette.txt.
pub fn embedded() -> LoadedPalette {
    let mut colors = Paint::ALL.map(|paint| paint.color());
    let mut theme = None;
    let mut theme_contrast = None;
    parse(EMBEDDED_STYLE, &mut colors, &mut theme, &mut theme_contrast);
    LoadedPalette {
        colors,
        theme,
        theme_contrast,
    }
}

/// The embedded style resolved with the `land` base's colour replaced
/// wholesale by `rgb`: every base/row chained from `land` re-resolves from
/// it, authored offsets intact (`contrast`, `debug`, and any other
/// standalone base are unaffected).
pub fn embedded_with_base(rgb: [f32; 3]) -> LoadedPalette {
    let mut colors = Paint::ALL.map(|paint| paint.color());
    let mut theme = None;
    let mut theme_contrast = None;
    parse_inner(
        EMBEDDED_STYLE,
        &mut colors,
        &mut theme,
        &mut theme_contrast,
        Some(rgb),
    );
    LoadedPalette {
        colors,
        theme,
        theme_contrast,
    }
}

type Rgb = [f32; 3];

/// Overlays `palette` with every valid row in `text` and sets `theme`/
/// `theme_contrast` if a `theme` line parses, warning on (and skipping)
/// anything invalid. Contrast sets resolve first (position-independent, so
/// `contrast base` may sit above its definition), then bases resolve top to
/// bottom — a base deriving from another must sit below its parent — then
/// rows resolve, so a row may reference a base defined anywhere in the file.
pub fn parse(
    text: &str,
    palette: &mut [[f32; 3]; Paint::COUNT],
    theme: &mut Option<[f32; 3]>,
    theme_contrast: &mut Option<Contrast>,
) {
    parse_inner(text, palette, theme, theme_contrast, None);
}

/// Shared body of `parse`/`embedded_with_base`: `base_override` is `None`
/// for both public zero-override doors, `Some(rgb)` only from
/// `embedded_with_base`, wholesale-replacing the base named `land` once
/// the base pass resolves it.
fn parse_inner(
    text: &str,
    palette: &mut [[f32; 3]; Paint::COUNT],
    theme: &mut Option<[f32; 3]>,
    theme_contrast: &mut Option<Contrast>,
    base_override: Option<[f32; 3]>,
) {
    let lines = || {
        text.lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
    };

    let mut contrasts: HashMap<&str, Contrast> = HashMap::new();
    let mut base_contrast_name = None;
    for line in lines() {
        let mut parts = line.split_whitespace();
        if parts.next() != Some("contrast") {
            continue;
        }
        match parts.next() {
            Some("base") => match parts.next() {
                Some(name) => base_contrast_name = Some(name),
                None => log::warn!("Invalid contrast line in palette: '{line}'"),
            },
            Some(name) => match parse_contrast_set(parts) {
                Some(set) => {
                    contrasts.insert(name, set);
                }
                None => log::warn!("Invalid contrast line in palette: '{line}'"),
            },
            None => log::warn!("Invalid contrast line in palette: '{line}'"),
        }
    }
    let base_contrast = match base_contrast_name {
        Some(name) => match contrasts.get(name) {
            Some(set) => *set,
            None => {
                log::warn!("Unknown contrast set in palette: '{name}'");
                Contrast::default()
            }
        },
        None => Contrast::default(),
    };

    let mut bases: HashMap<&str, Rgb> = HashMap::new();
    for line in lines() {
        let mut parts = line.split_whitespace();
        if parts.next() != Some("base") {
            continue;
        }
        match parts.next().and_then(|name| {
            let (rgb, intended) = resolve_color(parts, &bases, base_contrast)?;
            Some((name, rgb, intended))
        }) {
            Some((name, rgb, intended)) => {
                let rgb = match (name, base_override) {
                    ("land", Some(rgb)) => rgb,
                    _ => {
                        warn_if_clamped(line, intended);
                        rgb
                    }
                };
                bases.insert(name, rgb);
            }
            None => log::warn!("Invalid base in palette: '{line}'"),
        }
    }

    for line in lines() {
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("base") => continue,     // resolved above
            Some("contrast") => continue, // resolved above
            Some("theme") => match parts.next().and_then(parse_hex_color) {
                Some(rgb) => {
                    *theme = Some(rgb);
                    *theme_contrast = match parts.next() {
                        Some(name) => match contrasts.get(name) {
                            Some(set) => Some(relative_to_base(*set, base_contrast)),
                            None => {
                                log::warn!("Unknown contrast set in palette: '{name}'");
                                None
                            }
                        },
                        None => None,
                    };
                }
                None => log::warn!("Invalid theme line in palette: '{line}'"),
            },
            Some(name) => {
                let resolved = paint_by_name(name)
                    .and_then(|paint| Some((paint, resolve_color(parts, &bases, base_contrast)?)));
                match resolved {
                    Some((paint, (rgb, intended))) => {
                        warn_if_clamped(line, intended);
                        palette[paint as usize] = rgb;
                    }
                    None => log::warn!("Invalid line in palette: '{line}'"),
                }
            }
            None => {}
        }
    }
}

/// `L<m> C<m> H<m>` (any order, tokens optional) -> a multiplier set; missing
/// channels default to 1.0. `None` on an unknown channel letter or bad float.
fn parse_contrast_set<'a>(parts: impl Iterator<Item = &'a str>) -> Option<Contrast> {
    let mut set = Contrast::default();
    for token in parts {
        let (channel, value) = token.split_at_checked(1)?;
        let value: f32 = value.parse().ok()?;
        match channel {
            "L" => set.l = value,
            "C" => set.c = value,
            "H" => set.h = value,
            _ => return None,
        }
    }
    Some(set)
}

/// The channel magnitude below which a base contrast channel is treated as
/// zero rather than divided into.
const BASE_CONTRAST_EPSILON: f32 = 1e-3;

/// Converts a theme contrast set (file-authored, absolute) into the engine's
/// multiplier (relative to `base`, since `bake_lut`'s row offsets already
/// carry the base contrast). Divides per channel; a channel with a near-zero
/// base passes through undivided and warns, since it can't be recovered.
fn relative_to_base(theme: Contrast, base: Contrast) -> Contrast {
    let divide = |t: f32, b: f32, channel: &str| {
        if b.abs() >= BASE_CONTRAST_EPSILON {
            t / b
        } else {
            log::warn!("palette base contrast zero on channel {channel} - offsets unrecoverable");
            t
        }
    };
    Contrast {
        l: divide(theme.l, base.l, "L"),
        c: divide(theme.c, base.c, "C"),
        h: divide(theme.h, base.h, "H"),
    }
}

/// Warns when a resolved line's authored OKLCH intent got chroma-clamped by
/// the sRGB gamut, so tuning can see it. No-op when `intended` is `None`
/// (delta-less lines skip the OKLCH round trip entirely).
fn warn_if_clamped(line: &str, intended: Option<oklab::Oklch>) {
    if let Some((intended_c, measured_c)) = intended.and_then(oklab::clamped_chroma) {
        log::warn!(
            "palette chroma clamped by sRGB gamut: '{line}' \
             (intended C {intended_c:.3}, measured C {measured_c:.3})"
        );
    }
}

/// `<source> [L±x] [C±x] [H±x]` -> a colour: `source` is a `#RRGGBB` literal
/// or the name of an already-resolved base, then OKLCH deltas apply in order,
/// each scaled by `contrast` before being added.
/// The second element of the result is the pre-clamp OKLCH intent when any
/// delta applied, `None` for a delta-less (exact byte) source.
fn resolve_color<'a>(
    mut parts: impl Iterator<Item = &'a str>,
    bases: &HashMap<&str, Rgb>,
    contrast: Contrast,
) -> Option<([f32; 3], Option<oklab::Oklch>)> {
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
            "L" => lch.l = (lch.l + value * contrast.l).clamp(0.0, 1.0),
            "C" => lch.c = (lch.c + value * contrast.c).max(0.0),
            "H" => lch.h_deg += value * contrast.h,
            _ => return None,
        }
    }
    // A delta-less source skips the OKLCH round trip entirely: a hex line
    // means exactly those bytes.
    if any_delta {
        Some((oklab::oklch_to_srgb(lch), Some(lch)))
    } else {
        Some((rgb, None))
    }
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
        parse(text, palette, &mut None, &mut None);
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
        let mut theme = None;
        let mut theme_contrast = None;
        parse(
            "theme #1aaa6a\n",
            &mut palette,
            &mut theme,
            &mut theme_contrast,
        );
        assert_eq!(
            theme,
            Some([
                0x1a as f32 / 255.0,
                0xaa as f32 / 255.0,
                0x6a as f32 / 255.0
            ])
        );
    }

    #[test]
    fn bad_theme_line_warns_and_is_skipped() {
        let mut palette = defaults();
        let mut theme = None;
        let mut theme_contrast = None;
        parse(
            "theme not_a_colour\ntheme 160\n",
            &mut palette,
            &mut theme,
            &mut theme_contrast,
        );
        assert_eq!(theme, None);
    }

    #[test]
    fn absent_theme_line_leaves_it_none() {
        let mut palette = defaults();
        let mut theme = None;
        let mut theme_contrast = None;
        parse(
            "land #FF0000\n",
            &mut palette,
            &mut theme,
            &mut theme_contrast,
        );
        assert_eq!(theme, None);
    }

    #[test]
    fn theme_line_with_contrast_set() {
        let mut palette = defaults();
        let mut theme = None;
        let mut theme_contrast = None;
        parse(
            "contrast flip L1.0 C1.0 H-1.0\ntheme #1aaa6a flip\n",
            &mut palette,
            &mut theme,
            &mut theme_contrast,
        );
        assert_eq!(
            theme,
            Some([
                0x1a as f32 / 255.0,
                0xaa as f32 / 255.0,
                0x6a as f32 / 255.0
            ])
        );
        assert_eq!(
            theme_contrast,
            Some(Contrast {
                l: 1.0,
                c: 1.0,
                h: -1.0
            })
        );
    }

    #[test]
    fn theme_line_without_contrast_set_leaves_it_none() {
        let mut palette = defaults();
        let mut theme = None;
        let mut theme_contrast = None;
        parse(
            "theme #1aaa6a\n",
            &mut palette,
            &mut theme,
            &mut theme_contrast,
        );
        assert!(theme.is_some());
        assert_eq!(theme_contrast, None);
    }

    #[test]
    fn theme_line_with_unknown_contrast_set_still_applies_colour() {
        let mut palette = defaults();
        let mut theme = None;
        let mut theme_contrast = None;
        parse(
            "theme #1aaa6a nosuchset\n",
            &mut palette,
            &mut theme,
            &mut theme_contrast,
        );
        assert_eq!(
            theme,
            Some([
                0x1a as f32 / 255.0,
                0xaa as f32 / 255.0,
                0x6a as f32 / 255.0
            ])
        );
        assert_eq!(theme_contrast, None);
    }

    #[test]
    fn parse_contrast_set_defaults_missing_channels_to_one() {
        let set = parse_contrast_set("L2.0".split_whitespace()).expect("should parse");
        assert_eq!(
            set,
            Contrast {
                l: 2.0,
                c: 1.0,
                h: 1.0
            }
        );
    }

    #[test]
    fn parse_contrast_set_rejects_unknown_channel() {
        assert_eq!(parse_contrast_set("X2.0".split_whitespace()), None);
    }

    #[test]
    fn malformed_contrast_definition_is_skipped_and_absent_from_lookup() {
        let mut palette = defaults();
        // "bad" never successfully defines, so applying it as the base
        // contrast set falls back to identity (proving it's absent).
        parse_colors(
            "contrast bad X2.0\ncontrast base bad\nbase road #F0EDE6\nminor road L+0.05\n",
            &mut palette,
        );
        let base = oklab::srgb_to_oklch([
            0xF0 as f32 / 255.0,
            0xED as f32 / 255.0,
            0xE6 as f32 / 255.0,
        ]);
        let minor = oklab::srgb_to_oklch(palette[Paint::Minor as usize]);
        assert!(
            (minor.l - (base.l + 0.05)).abs() < 1e-2,
            "minor L {}",
            minor.l
        );
    }

    #[test]
    fn contrast_base_scales_row_deltas() {
        let mut palette = defaults();
        // Low-chroma base keeps every derived step in-gamut so exact-delta
        // assertions aren't disturbed by clamping.
        parse_colors(
            "contrast double L2.0 C2.0 H0.5\n\
             contrast base double\n\
             base land #8C8585\n\
             minor land L+0.05 C+0.01 H+4.0\n",
            &mut palette,
        );
        let land = oklab::srgb_to_oklch([
            0x8C as f32 / 255.0,
            0x85 as f32 / 255.0,
            0x85 as f32 / 255.0,
        ]);
        let minor = oklab::srgb_to_oklch(palette[Paint::Minor as usize]);
        assert!(
            (minor.l - (land.l + 0.10)).abs() < 1e-2,
            "minor L {} vs expected {}",
            minor.l,
            land.l + 0.10
        );
        assert!(
            (minor.c - (land.c + 0.02)).abs() < 1e-2,
            "minor C {} vs expected {}",
            minor.c,
            land.c + 0.02
        );
        let hue_delta = (minor.h_deg - (land.h_deg + 2.0) + 180.0).rem_euclid(360.0) - 180.0;
        assert!(hue_delta.abs() < 1.0, "minor hue off by {hue_delta}");
    }

    #[test]
    fn unknown_contrast_base_name_warns_and_uses_identity() {
        let mut palette = defaults();
        parse_colors(
            "contrast base nosuchset\nbase road #F0EDE6\nminor road L+0.05\n",
            &mut palette,
        );
        let base = oklab::srgb_to_oklch([
            0xF0 as f32 / 255.0,
            0xED as f32 / 255.0,
            0xE6 as f32 / 255.0,
        ]);
        let minor = oklab::srgb_to_oklch(palette[Paint::Minor as usize]);
        assert!(
            (minor.l - (base.l + 0.05)).abs() < 1e-2,
            "minor L {}",
            minor.l
        );
    }

    #[test]
    fn theme_contrast_is_divided_by_the_active_base_contrast() {
        let mut palette = defaults();
        let mut theme = None;
        let mut theme_contrast = None;
        parse(
            "contrast double L2.0 C2.0 H2.0\n\
             contrast base double\n\
             theme #1aaa6a double\n",
            &mut palette,
            &mut theme,
            &mut theme_contrast,
        );
        assert_eq!(
            theme_contrast,
            Some(Contrast {
                l: 1.0,
                c: 1.0,
                h: 1.0
            })
        );
    }

    #[test]
    fn theme_contrast_channel_passes_through_undivided_when_base_channel_is_zero() {
        let mut palette = defaults();
        let mut theme = None;
        let mut theme_contrast = None;
        parse(
            "contrast flat L0.0 C1.0 H1.0\n\
             contrast base flat\n\
             contrast boost L3.0 C4.0 H2.0\n\
             theme #1aaa6a boost\n",
            &mut palette,
            &mut theme,
            &mut theme_contrast,
        );
        assert_eq!(
            theme_contrast,
            Some(Contrast {
                l: 3.0,
                c: 4.0,
                h: 2.0
            })
        );
    }

    #[test]
    fn embedded_style_parses_and_sets_a_theme() {
        let loaded = embedded();
        assert!(loaded.theme.is_some(), "embedded style must set a theme");
        assert_ne!(
            loaded.colors[Paint::Land as usize],
            Paint::Land.color(),
            "embedded style must overlay the built-in Land colour"
        );
    }

    #[test]
    fn base_override_moves_the_whole_family() {
        let override_rgb = [0.1, 0.7, 0.9];
        let overridden = embedded_with_base(override_rgb);
        for (got, want) in overridden.colors[Paint::Land as usize]
            .iter()
            .zip(&override_rgb)
        {
            assert!((got - want).abs() < 2e-3, "land {got} vs override {want}");
        }

        let default = embedded();
        assert_ne!(
            overridden.colors[Paint::Water as usize],
            default.colors[Paint::Water as usize],
            "water must follow the overridden root"
        );
        assert_ne!(
            overridden.colors[Paint::Motorway as usize],
            default.colors[Paint::Motorway as usize],
            "motorway must follow the overridden root"
        );
    }

    #[test]
    fn base_override_leaves_debug_alone() {
        let default = embedded();
        let overridden = embedded_with_base([0.1, 0.7, 0.9]);
        assert_eq!(
            overridden.colors[Paint::Debug as usize],
            default.colors[Paint::Debug as usize]
        );
    }

    #[test]
    fn base_override_preserves_offsets() {
        let default = embedded();
        let default_land = oklab::srgb_to_oklch(default.colors[Paint::Land as usize]);
        let default_water = oklab::srgb_to_oklch(default.colors[Paint::Water as usize]);
        let default_offset = default_water.l - default_land.l;

        let overridden = embedded_with_base([0.2, 0.55, 0.35]);
        let overridden_land = oklab::srgb_to_oklch(overridden.colors[Paint::Land as usize]);
        let overridden_water = oklab::srgb_to_oklch(overridden.colors[Paint::Water as usize]);
        let overridden_offset = overridden_water.l - overridden_land.l;

        assert!(
            (overridden_offset - default_offset).abs() < 0.01,
            "default offset {default_offset} vs overridden offset {overridden_offset}"
        );
    }
}
