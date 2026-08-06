//! Patina LUT bake: palette + theme -> the class x strength colour table
//! the tile shaders read. Pure colour math, no GPU.

use crate::{
    oklab::{self, Oklch},
    tiles::{Paint, Stratum},
};

/// Patina onsets: strength (u8) at which each stratum starts transforming.
const GROUND_ONSET: u8 = 0;
const ROAD_ONSET: u8 = 60;
const BUILDING_ONSET: u8 = 110;

/// The strength at and above which `stratum` starts transforming.
fn onset_for(stratum: Stratum) -> u8 {
    match stratum {
        Stratum::Ground => GROUND_ONSET,
        Stratum::Road => ROAD_ONSET,
        Stratum::Building => BUILDING_ONSET,
    }
}

/// The patina end-state target colour, measured OKLCH.
#[derive(Clone, Copy)]
pub struct Theme {
    pub target: Oklch,
}

/// Default theme target: verdigris land #1aaa6a.
const DEFAULT_TARGET_SRGB: [f32; 3] = [
    0x1a as f32 / 255.0,
    0xaa as f32 / 255.0,
    0x6a as f32 / 255.0,
];

impl Theme {
    /// Theme from its target colour (encoded sRGB).
    pub fn from_srgb(rgb: [f32; 3]) -> Self {
        Theme {
            target: oklab::srgb_to_oklch(rgb),
        }
    }
}

impl Default for Theme {
    fn default() -> Self {
        Theme::from_srgb(DEFAULT_TARGET_SRGB)
    }
}

/// Bakes the full class x strength LUT: RGBA8, Paint::COUNT rows of 256
/// columns, row-major. When `srgb_target` is true, channels are stored
/// linear-decoded (the render target re-encodes).
pub fn bake_lut(palette: &[[f32; 3]; Paint::COUNT], theme: &Theme, srgb_target: bool) -> Vec<u8> {
    let mut lut: Vec<u8> = Vec::with_capacity(Paint::COUNT * 256 * 4);

    let anchor = oklab::srgb_to_oklch(palette[Paint::Land as usize]);

    // Chroma & Lightness move by the anchor (Land) row's delta to the target, so
    // their offsets are preserved.
    let dl = theme.target.l - anchor.l;
    let dc = theme.target.c - anchor.c;

    for paint in Paint::ALL {
        let base = oklab::srgb_to_oklch(palette[paint as usize]);
        let hue_arc = oklab::shortest_arc_hue(base.h_deg, theme.target.h_deg);
        for s in 0..=255u8 {
            let t = match paint.stratum() {
                None => 0.0,
                Some(stratum) => {
                    let onset = onset_for(stratum);
                    if s <= onset {
                        0.0
                    } else {
                        (s - onset) as f32 / (255 - onset) as f32
                    }
                }
            };
            let rgb = oklab::oklch_to_srgb(oklab::Oklch {
                l: (base.l + dl * t).clamp(0.0, 1.0),
                c: (base.c + dc * t).max(0.0),
                h_deg: base.h_deg + hue_arc * t,
            });
            for channel in rgb {
                let v = if srgb_target {
                    oklab::srgb_channel_to_linear(channel)
                } else {
                    channel
                };
                lut.push((v * 255.0).round() as u8);
            }
            lut.push(255);
        }
    }
    lut
}

#[cfg(test)]
mod tests {
    use super::*;

    const TARGET_HUE: f32 = 160.0;
    const TARGET_C: f32 = 0.13;
    const TARGET_L: f32 = 0.70;

    fn theme() -> Theme {
        Theme {
            target: oklab::Oklch {
                l: TARGET_L,
                c: TARGET_C,
                h_deg: TARGET_HUE,
            },
        }
    }

    /// Uniform mid-chroma copper across every row — hue moves are cleanly
    /// measurable against it.
    fn test_palette() -> [[f32; 3]; Paint::COUNT] {
        [[0.85, 0.45, 0.25]; Paint::COUNT]
    }

    fn bake() -> Vec<u8> {
        bake_lut(&test_palette(), &theme(), false)
    }

    /// One column's RGB bytes (alpha dropped).
    fn column(lut: &[u8], paint: Paint, s: u8) -> [u8; 3] {
        let i = (paint as usize * 256 + s as usize) * 4;
        [lut[i], lut[i + 1], lut[i + 2]]
    }

    fn column_oklch(lut: &[u8], paint: Paint, s: u8) -> oklab::Oklch {
        let rgb = column(lut, paint, s);
        oklab::srgb_to_oklch(rgb.map(|c| c as f32 / 255.0))
    }

    #[test]
    fn buffer_is_count_rows_of_256_rgba_columns() {
        assert_eq!(bake().len(), Paint::COUNT * 256 * 4);
    }

    #[test]
    fn column_zero_is_the_palette_colour() {
        let lut = bake();
        let expected = test_palette()[0].map(|c| (c * 255.0).round() as u8);
        for paint in Paint::ALL {
            let got = column(&lut, paint, 0);
            for (g, e) in got.iter().zip(&expected) {
                assert!(
                    g.abs_diff(*e) <= 1,
                    "{paint:?} column 0: {got:?} vs palette {expected:?}"
                );
            }
        }
    }

    #[test]
    fn full_strength_lands_exactly_on_the_target_hue() {
        let lut = bake();
        let end = column_oklch(&lut, Paint::Land, 255);
        let off = oklab::shortest_arc_hue(end.h_deg, TARGET_HUE).abs();
        assert!(
            off < 2.0,
            "endpoint hue {} vs target {TARGET_HUE}",
            end.h_deg
        );
    }

    #[test]
    fn rows_hold_their_base_colour_through_their_stratum_onset() {
        let lut = bake();
        let motorway_base = column(&lut, Paint::Motorway, 0);
        for s in 0..=ROAD_ONSET {
            assert_eq!(column(&lut, Paint::Motorway, s), motorway_base, "at {s}");
        }
        assert_ne!(
            column(&lut, Paint::Motorway, 255),
            motorway_base,
            "row never transforms"
        );
        let building_base = column(&lut, Paint::Building, 0);
        for s in 0..=BUILDING_ONSET {
            assert_eq!(column(&lut, Paint::Building, s), building_base, "at {s}");
        }
    }

    /// Land + Water (same stratum) with a known L offset; in-gamut before
    /// and after the shift, so the [0,1] clamp can't dilute the offset.
    fn lightness_offset_palette() -> [[f32; 3]; Paint::COUNT] {
        let mut palette = [[0.5, 0.5, 0.5]; Paint::COUNT];
        palette[Paint::Land as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.30,
            c: 0.05,
            h_deg: TARGET_HUE,
        });
        palette[Paint::Water as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.20,
            c: 0.06,
            h_deg: TARGET_HUE,
        });
        palette
    }

    #[test]
    fn lightness_offsets_preserved() {
        let lut = bake_lut(&lightness_offset_palette(), &theme(), false);
        let offset_at =
            |s| column_oklch(&lut, Paint::Water, s).l - column_oklch(&lut, Paint::Land, s).l;
        let start = offset_at(0);
        for s in [64, 128, 192, 255] {
            let offset = offset_at(s);
            assert!(
                (offset - start).abs() < 0.01,
                "offset drifted to {offset} (base {start}) at strength {s}"
            );
        }
    }

    #[test]
    fn anchor_row_lands_exactly_on_target_lightness() {
        let lut = bake();
        let l = column_oklch(&lut, Paint::Land, 255).l;
        assert!(
            (l - TARGET_L).abs() < 0.005,
            "endpoint lightness {l} vs target {TARGET_L}"
        );
    }

    #[test]
    fn debug_row_never_transforms() {
        let lut = bake();
        let base = column(&lut, Paint::Debug, 0);
        for s in [1, 60, 110, 200, 255] {
            assert_eq!(column(&lut, Paint::Debug, s), base, "at {s}");
        }
    }

    #[test]
    fn srgb_target_stores_linear_channel_values() {
        let linear = bake_lut(&test_palette(), &theme(), true);
        let expected =
            test_palette()[0].map(|c| (oklab::srgb_channel_to_linear(c) * 255.0).round() as u8);
        let got = column(&linear, Paint::Land, 0);
        for (g, e) in got.iter().zip(&expected) {
            assert!(g.abs_diff(*e) <= 1, "{got:?} vs linearised {expected:?}");
        }
    }

    #[test]
    fn anchor_row_lands_exactly_on_target_chroma() {
        let lut = bake();
        let c = column_oklch(&lut, Paint::Land, 255).c;
        assert!(
            (c - TARGET_C).abs() < 0.005,
            "endpoint chroma {c} vs target {TARGET_C}"
        );
    }

    /// Land + Water (same stratum) at the target hue with a known chroma
    /// offset between them; all values in-gamut before AND after the shift,
    /// so the gamut clamp can't dilute the offset.
    fn chroma_offset_palette() -> [[f32; 3]; Paint::COUNT] {
        let mut palette = [[0.5, 0.5, 0.5]; Paint::COUNT];
        palette[Paint::Land as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.65,
            c: 0.05,
            h_deg: TARGET_HUE,
        });
        palette[Paint::Water as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.65,
            c: 0.06,
            h_deg: TARGET_HUE,
        });
        palette
    }

    #[test]
    fn chroma_offsets_preserved() {
        let lut = bake_lut(&chroma_offset_palette(), &theme(), false);
        let offset_at =
            |s| column_oklch(&lut, Paint::Water, s).c - column_oklch(&lut, Paint::Land, s).c;
        let start = offset_at(0);
        for s in [64, 128, 192, 255] {
            let offset = offset_at(s);
            assert!(
                (offset - start).abs() < 0.01,
                "offset drifted to {offset} (base {start}) at strength {s}"
            );
        }
    }

    /// Land is a high-chroma anchor, Water a near-grey row; the target's zero
    /// chroma drives Water's shifted chroma negative.
    fn zero_target_clamp_palette() -> [[f32; 3]; Paint::COUNT] {
        let mut palette = [[0.5, 0.5, 0.5]; Paint::COUNT];
        palette[Paint::Land as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.65,
            c: 0.13,
            h_deg: TARGET_HUE,
        });
        palette[Paint::Water as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.65,
            c: 0.01,
            h_deg: 30.0,
        });
        palette
    }

    #[test]
    fn negative_chroma_shift_clamps_to_neutral_instead_of_flipping_hue() {
        let zero_theme = Theme {
            target: oklab::Oklch {
                l: 0.65,
                c: 0.0,
                h_deg: TARGET_HUE,
            },
        };
        let lut = bake_lut(&zero_target_clamp_palette(), &zero_theme, false);
        let c = column_oklch(&lut, Paint::Water, 255).c;
        assert!(c < 0.02, "clamped chroma {c} not near-neutral");
    }

    #[test]
    fn from_srgb_measures_the_target_colour() {
        let t = Theme::from_srgb([
            0x1a as f32 / 255.0,
            0xaa as f32 / 255.0,
            0x6a as f32 / 255.0,
        ]);
        assert!(
            (t.target.h_deg - 157.1).abs() < 0.5,
            "hue {}",
            t.target.h_deg
        );
        assert!((t.target.c - 0.149).abs() < 0.005, "chroma {}", t.target.c);
        assert!(
            (t.target.l - 0.652).abs() < 0.005,
            "lightness {}",
            t.target.l
        );
    }
}
