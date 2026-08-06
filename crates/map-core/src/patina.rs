//! Patina LUT bake: palette + theme -> the class x strength colour table
//! the tile shaders read. Pure colour math, no GPU.

use crate::{
    oklab::{self, Oklch, shortest_arc_hue},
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

/// Fraction of the chroma headroom an offset fills before squashing begins.
const CHROMA_KNEE_START: f32 = 0.5;

/// The hue clock: linear t -> the hue channel's progress; f(0)=0, f(1)=1.
/// Smoothstep S: slow at both ends, fast through the middle — minimises
/// dwell in the low-ceiling yellow-green mid-hues.
fn ease_hue(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

/// Compresses a positive chroma offset into `headroom`: identity below the
/// knee, then an exponential approach that never reaches the ceiling.
/// Non-positive offsets pass through unchanged; a non-positive headroom
/// squashes any positive offset to 0.
fn squash_offset(offset: f32, headroom: f32) -> f32 {
    if offset <= 0.0 {
        return offset;
    }
    if headroom <= 0.0 {
        return 0.0;
    }
    let free = headroom * CHROMA_KNEE_START;
    if offset <= free {
        offset
    } else {
        free + (headroom - free) * (1.0 - (-(offset - free) / (headroom - free)).exp())
    }
}

/// Per-channel multipliers on each row's measured offset from the anchor.
/// 1 preserves an offset, 0 collapses it onto the anchor, negative inverts it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Contrast {
    pub l: f32,
    pub c: f32,
    pub h: f32,
}

impl Default for Contrast {
    fn default() -> Self {
        Contrast {
            l: 1.0,
            c: 1.0,
            h: 1.0,
        }
    }
}

/// The patina end state: target colour (measured OKLCH) + offset contrast.
#[derive(Clone, Copy)]
pub struct Theme {
    pub target: Oklch,
    pub contrast: Contrast,
}

/// Default theme target: verdigris land #1aaa6a.
const DEFAULT_TARGET_SRGB: [f32; 3] = [
    0x1a as f32 / 255.0,
    0xaa as f32 / 255.0,
    0x6a as f32 / 255.0,
];

impl Theme {
    /// Theme from its target colour (encoded sRGB).
    pub fn from_srgb(rgb: [f32; 3], contrast: Contrast) -> Self {
        Theme {
            target: oklab::srgb_to_oklch(rgb),
            contrast,
        }
    }
}

impl Default for Theme {
    fn default() -> Self {
        Theme::from_srgb(DEFAULT_TARGET_SRGB, Contrast::default())
    }
}

/// Bakes the full class x strength LUT: RGBA8, Paint::COUNT rows of 256
/// columns, row-major. When `srgb_target` is true, channels are stored
/// linear-decoded (the render target re-encodes).
pub fn bake_lut(palette: &[[f32; 3]; Paint::COUNT], theme: &Theme, srgb_target: bool) -> Vec<u8> {
    let mut lut: Vec<u8> = Vec::with_capacity(Paint::COUNT * 256 * 4);

    let anchor = oklab::srgb_to_oklch(palette[Paint::Land as usize]);

    // The anchor travels to the target; every other row rides along as its
    // measured offset from the anchor, scaled per channel by the contrast.
    // L travels as the anchor's absolute delta; chroma travels as a fraction
    // of the local gamut ceiling (relative vividness), so displaced rows
    // don't over-ask their own, lower ceiling. Hue rides an eased clock
    // (fast start) so it clears low-ceiling hues early in the ramp.
    let dl = theme.target.l - anchor.l;
    let hue_arc_anchor = shortest_arc_hue(anchor.h_deg, theme.target.h_deg);

    let ceiling_anchor = oklab::c_max(anchor.l, anchor.h_deg);
    let f0 = if ceiling_anchor < 1e-4 {
        0.0
    } else {
        anchor.c / ceiling_anchor
    };
    let ceiling_target = oklab::c_max(theme.target.l, theme.target.h_deg);
    let f1 = if ceiling_target < 1e-4 {
        0.0
    } else {
        theme.target.c / ceiling_target
    };

    let m = theme.contrast;

    for paint in Paint::ALL {
        let base = oklab::srgb_to_oklch(palette[paint as usize]);

        // `c` here is the row's chroma offset in FRACTION space: its own
        // fraction of the local ceiling minus the anchor's fraction (f0),
        // AT THE ROW'S OWN BASE POSITION. Not a chroma quantity. l and
        // h_deg are still the anchor-relative deltas.
        let ceiling_row = oklab::c_max(base.l, base.h_deg);
        let f_row = if ceiling_row < 1e-4 {
            0.0
        } else {
            base.c / ceiling_row
        };
        let row_offset = Oklch {
            l: base.l - anchor.l,
            c: f_row - f0,
            h_deg: shortest_arc_hue(anchor.h_deg, base.h_deg),
        };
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
            let l_raw = (anchor.l + dl * t) + row_offset.l * (1.0 + (m.l - 1.0) * t);
            let l_t = l_raw.clamp(0.0, 1.0);
            let t_h = ease_hue(t);
            let h_t = (anchor.h_deg + hue_arc_anchor * t_h)
                + row_offset.h_deg * (1.0 + (m.h - 1.0) * t_h);

            let ceiling_t = oklab::c_max(l_t, h_t);
            let f_main = f0 + (f1 - f0) * t;
            let offset_f = row_offset.c * (1.0 + (m.c - 1.0) * t);
            let headroom_f = 1.0 - f_main;
            let squashed_f = squash_offset(offset_f, headroom_f);
            let f_final = f_main + offset_f + (squashed_f - offset_f) * t;
            let c_raw = f_final * ceiling_t;
            let intended = oklab::Oklch {
                l: l_t,
                c: c_raw.max(0.0),
                h_deg: h_t,
            };

            if s == 255 {
                if c_raw < 0.0 {
                    log::warn!(
                        "patina endpoint {paint:?}: offsets drove chroma negative ({c_raw:.3}), floored at 0"
                    );
                }
                if !(0.0..=1.0).contains(&l_raw) {
                    log::warn!(
                        "patina endpoint {paint:?}: lightness {l_raw:.3} outside [0,1], clamped"
                    );
                }
                if let Some((intended_c, measured_c)) = oklab::clamped_chroma(intended) {
                    log::warn!(
                        "patina endpoint {paint:?}: past the sRGB gamut edge \
                         (intended C {intended_c:.3}, gamut ceiling here {measured_c:.3})"
                    );
                }
            }

            let rgb = oklab::oklch_to_srgb(intended);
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

    #[test]
    fn squash_offset_below_knee_is_identity() {
        let headroom = 0.10;
        let offset = 0.03; // < headroom * CHROMA_KNEE_START (0.05)
        assert_eq!(squash_offset(offset, headroom), offset);
    }

    #[test]
    fn squash_offset_huge_stays_below_headroom() {
        // Ratio kept under ~12 so f32 can still resolve 1.0 - exp(-ratio)
        // away from exactly 1.0; a truly huge offset underflows to headroom.
        let headroom = 0.10;
        let squashed = squash_offset(0.5, headroom);
        assert!(
            squashed < headroom,
            "squashed {squashed} reached or exceeded headroom {headroom}"
        );
    }

    #[test]
    fn squash_offset_zero_headroom_squashes_positive_offset_to_zero() {
        assert_eq!(squash_offset(0.05, 0.0), 0.0);
        assert_eq!(squash_offset(0.05, -0.02), 0.0);
    }

    #[test]
    fn squash_offset_negative_offset_passes_through() {
        assert_eq!(squash_offset(-0.04, 0.10), -0.04);
    }

    #[test]
    fn squash_offset_is_monotone_past_the_knee() {
        let headroom = 0.05; // knee at 0.025: 0.04 falls past it, 0.02 doesn't
        let low = squash_offset(0.02, headroom);
        let high = squash_offset(0.04, headroom);
        assert!(
            low < high,
            "squash not monotone: {low} at 0.02 vs {high} at 0.04"
        );
    }

    fn theme() -> Theme {
        Theme {
            target: oklab::Oklch {
                l: TARGET_L,
                c: TARGET_C,
                h_deg: TARGET_HUE,
            },
            contrast: Contrast::default(),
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
            contrast: Contrast::default(),
        };
        let lut = bake_lut(&zero_target_clamp_palette(), &zero_theme, false);
        let c = column_oklch(&lut, Paint::Water, 255).c;
        assert!(c < 0.02, "clamped chroma {c} not near-neutral");
    }

    #[test]
    fn from_srgb_measures_the_target_colour() {
        let t = Theme::from_srgb(
            [
                0x1a as f32 / 255.0,
                0xaa as f32 / 255.0,
                0x6a as f32 / 255.0,
            ],
            Contrast::default(),
        );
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

    /// Land + Water (same Ground stratum) with distinct L/C/H offsets, all
    /// in-gamut.
    fn distinct_offset_palette() -> [[f32; 3]; Paint::COUNT] {
        let mut palette = [[0.5, 0.5, 0.5]; Paint::COUNT];
        palette[Paint::Land as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.60,
            c: 0.06,
            h_deg: 155.0,
        });
        palette[Paint::Water as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.55,
            c: 0.10,
            h_deg: 165.0,
        });
        palette
    }

    #[test]
    fn strength_zero_reproduces_the_palette_under_nonidentity_contrast() {
        let contrast_theme = Theme {
            contrast: Contrast {
                l: 2.0,
                c: 2.0,
                h: -1.0,
            },
            ..theme()
        };
        let palette = distinct_offset_palette();
        let lut = bake_lut(&palette, &contrast_theme, false);
        for paint in Paint::ALL {
            let expected = palette[paint as usize].map(|c| (c * 255.0).round() as u8);
            let got = column(&lut, paint, 0);
            for (g, e) in got.iter().zip(&expected) {
                assert!(
                    g.abs_diff(*e) <= 1,
                    "{paint:?} column 0: {got:?} vs palette {expected:?}"
                );
            }
        }
    }

    /// Land + Water with L, C and H offsets, all in-gamut before and after
    /// the shift to `identity_contrast_preserves_lch_offsets_at_endpoint`'s
    /// target.
    fn lch_offset_palette() -> [[f32; 3]; Paint::COUNT] {
        let mut palette = [[0.5, 0.5, 0.5]; Paint::COUNT];
        palette[Paint::Land as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.60,
            c: 0.05,
            h_deg: 160.0,
        });
        palette[Paint::Water as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.55,
            c: 0.07,
            h_deg: 165.0,
        });
        palette
    }

    #[test]
    fn identity_contrast_preserves_lch_offsets_at_endpoint() {
        let identity_theme = Theme {
            target: oklab::Oklch {
                l: 0.62,
                c: 0.08,
                h_deg: 160.0,
            },
            contrast: Contrast {
                l: 1.0,
                c: 1.0,
                h: 1.0,
            },
        };
        let lut = bake_lut(&lch_offset_palette(), &identity_theme, false);
        let land0 = column_oklch(&lut, Paint::Land, 0);
        let water0 = column_oklch(&lut, Paint::Water, 0);
        let land255 = column_oklch(&lut, Paint::Land, 255);
        let water255 = column_oklch(&lut, Paint::Water, 255);

        let l_off0 = water0.l - land0.l;
        let l_off255 = water255.l - land255.l;
        assert!(
            (l_off255 - l_off0).abs() < 0.01,
            "L offset {l_off0} at 0 vs {l_off255} at 255"
        );

        let c_off0 = water0.c - land0.c;
        let c_off255 = water255.c - land255.c;
        assert!(
            (c_off255 - c_off0).abs() < 0.01,
            "C offset {c_off0} at 0 vs {c_off255} at 255"
        );

        let hue_off0 = oklab::shortest_arc_hue(land0.h_deg, water0.h_deg);
        let hue_off255 = oklab::shortest_arc_hue(land255.h_deg, water255.h_deg);
        assert!(
            (hue_off255 - hue_off0).abs() < 1.0,
            "hue offset {hue_off0} at 0 vs {hue_off255} at 255"
        );
    }

    /// Land + Water at equal L/C, hue offset +10 deg from Land, both in-gamut.
    fn hue_offset_palette() -> [[f32; 3]; Paint::COUNT] {
        let mut palette = [[0.5, 0.5, 0.5]; Paint::COUNT];
        palette[Paint::Land as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.60,
            c: 0.10,
            h_deg: 160.0,
        });
        palette[Paint::Water as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.60,
            c: 0.10,
            h_deg: 170.0,
        });
        palette
    }

    #[test]
    fn hue_contrast_negative_one_flips_the_offset_at_endpoint() {
        let flip_theme = Theme {
            contrast: Contrast {
                l: 1.0,
                c: 1.0,
                h: -1.0,
            },
            ..theme()
        };
        let lut = bake_lut(&hue_offset_palette(), &flip_theme, false);
        let land = column_oklch(&lut, Paint::Land, 255);
        let water = column_oklch(&lut, Paint::Water, 255);
        let hue_off = oklab::shortest_arc_hue(land.h_deg, water.h_deg);
        assert!(
            (hue_off - (-10.0)).abs() < 1.5,
            "endpoint hue offset {hue_off}, expected ~-10"
        );
    }

    #[test]
    fn hue_contrast_zero_converges_to_target_hue_at_endpoint() {
        let converge_theme = Theme {
            contrast: Contrast {
                l: 1.0,
                c: 1.0,
                h: 0.0,
            },
            ..theme()
        };
        let lut = bake_lut(&hue_offset_palette(), &converge_theme, false);
        let land = column_oklch(&lut, Paint::Land, 255);
        let water = column_oklch(&lut, Paint::Water, 255);
        let hue_off = oklab::shortest_arc_hue(land.h_deg, water.h_deg);
        assert!(
            hue_off.abs() < 1.5,
            "endpoint hue offset {hue_off}, expected convergence to 0"
        );
    }

    #[test]
    fn chroma_contrast_scales_the_offset_at_endpoint() {
        // Endpoint intended chroma (0.08) sits well below the ceiling here
        // (~0.135) and below the squash knee, so the offset expresses fully.
        let chroma_theme = Theme {
            target: oklab::Oklch {
                l: 0.60,
                c: 0.04,
                h_deg: 160.0,
            },
            contrast: Contrast {
                l: 1.0,
                c: 2.0,
                h: 1.0,
            },
        };
        let mut palette = [[0.5, 0.5, 0.5]; Paint::COUNT];
        palette[Paint::Land as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.60,
            c: 0.02,
            h_deg: 160.0,
        });
        palette[Paint::Water as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.60,
            c: 0.04,
            h_deg: 160.0,
        });
        let lut = bake_lut(&palette, &chroma_theme, false);
        let land = column_oklch(&lut, Paint::Land, 255);
        let water = column_oklch(&lut, Paint::Water, 255);
        let c_off = water.c - land.c;
        assert!(
            (c_off - 0.04).abs() < 0.01,
            "endpoint chroma offset {c_off}, expected ~0.04"
        );
    }

    /// Three same-stratum, same-L/hue rows at increasing chroma; at the
    /// endpoint the larger offsets exceed the squash knee.
    fn ordering_palette() -> [[f32; 3]; Paint::COUNT] {
        let mut palette = [[0.5, 0.5, 0.5]; Paint::COUNT];
        palette[Paint::Land as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.60,
            c: 0.04,
            h_deg: 160.0,
        });
        palette[Paint::Water as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.60,
            c: 0.055,
            h_deg: 160.0,
        });
        palette[Paint::Park as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.60,
            c: 0.10,
            h_deg: 160.0,
        });
        palette
    }

    #[test]
    fn squash_preserves_chroma_ordering_at_the_endpoint() {
        let ordering_theme = Theme {
            target: oklab::Oklch {
                l: 0.60,
                c: 0.08,
                h_deg: 160.0,
            },
            contrast: Contrast::default(),
        };
        let lut = bake_lut(&ordering_palette(), &ordering_theme, false);
        let land = column_oklch(&lut, Paint::Land, 255).c;
        let water = column_oklch(&lut, Paint::Water, 255).c;
        let park = column_oklch(&lut, Paint::Park, 255).c;
        let ceiling = oklab::c_max(0.60, 160.0);
        assert!(land < water, "land {land} not below water {water}");
        assert!(water < park, "water {water} not below park {park}");
        assert!(
            park <= ceiling + 0.005,
            "park {park} exceeds ceiling {ceiling}"
        );
    }

    /// Land + Water where Water's offset sits below half the endpoint
    /// headroom — fully expressed, no squash compression.
    fn full_expression_palette() -> [[f32; 3]; Paint::COUNT] {
        let mut palette = [[0.5, 0.5, 0.5]; Paint::COUNT];
        palette[Paint::Land as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.60,
            c: 0.05,
            h_deg: 160.0,
        });
        palette[Paint::Water as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.60,
            c: 0.07,
            h_deg: 160.0,
        });
        palette
    }

    #[test]
    fn offset_below_half_headroom_expresses_fully_at_endpoint() {
        let theme = Theme {
            target: oklab::Oklch {
                l: 0.60,
                c: 0.06,
                h_deg: 160.0,
            },
            contrast: Contrast::default(),
        };
        let lut = bake_lut(&full_expression_palette(), &theme, false);
        let c = column_oklch(&lut, Paint::Water, 255).c;
        let expected = 0.06 + 0.02; // target C + full offset
        assert!(
            (c - expected).abs() < 0.005,
            "endpoint chroma {c}, expected ~{expected}"
        );
    }

    /// Land safely in-gamut, Water's base chroma at ~90% of its own ceiling
    /// (0.13 vs c_max(0.65, 161) ~= 0.145).
    fn near_ceiling_palette() -> [[f32; 3]; Paint::COUNT] {
        let mut palette = [[0.5, 0.5, 0.5]; Paint::COUNT];
        palette[Paint::Land as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.65,
            c: 0.05,
            h_deg: 161.0,
        });
        palette[Paint::Water as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.65,
            c: 0.13,
            h_deg: 161.0,
        });
        palette
    }

    #[test]
    fn strength_zero_exact_when_base_chroma_near_its_ceiling() {
        let pressure_theme = Theme {
            target: oklab::Oklch {
                l: 0.65,
                c: 0.05,
                h_deg: 161.0,
            },
            contrast: Contrast {
                l: 1.0,
                c: 3.0,
                h: 1.0,
            },
        };
        let palette = near_ceiling_palette();
        let lut = bake_lut(&palette, &pressure_theme, false);
        let expected = palette[Paint::Water as usize].map(|c| (c * 255.0).round() as u8);
        let got = column(&lut, Paint::Water, 0);
        for (g, e) in got.iter().zip(&expected) {
            assert!(
                g.abs_diff(*e) <= 1,
                "Water column 0: {got:?} vs palette {expected:?}"
            );
        }
    }

    /// Land anchor away from the vivid target; Water displaced darker and
    /// cyan-ward, its chroma fraction-carried so its offset from the main
    /// starts at ~0 at its own base position.
    fn relative_vividness_palette() -> [[f32; 3]; Paint::COUNT] {
        let mut palette = [[0.5, 0.5, 0.5]; Paint::COUNT];
        let anchor = oklab::Oklch {
            l: 0.60,
            c: 0.06,
            h_deg: 155.0,
        };
        let f0 = anchor.c / oklab::c_max(anchor.l, anchor.h_deg);
        palette[Paint::Land as usize] = oklab::oklch_to_srgb(anchor);
        let water_l = anchor.l - 0.08;
        let water_h = anchor.h_deg + 10.0;
        palette[Paint::Water as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: water_l,
            c: f0 * oklab::c_max(water_l, water_h),
            h_deg: water_h,
        });
        palette
    }

    /// A theme target at ~90% of its own gamut ceiling.
    fn vivid_theme() -> Theme {
        Theme {
            target: oklab::Oklch {
                l: 0.70,
                c: 0.9 * oklab::c_max(0.70, 150.0),
                h_deg: 150.0,
            },
            contrast: Contrast::default(),
        }
    }

    #[test]
    fn fraction_carried_chroma_holds_relative_vividness_at_endpoint() {
        let vivid = vivid_theme();
        let lut = bake_lut(&relative_vividness_palette(), &vivid, false);
        let water = column_oklch(&lut, Paint::Water, 255);
        let f1 = vivid.target.c / oklab::c_max(vivid.target.l, vivid.target.h_deg);
        let ceiling = oklab::c_max(water.l, water.h_deg);
        let expected = f1 * ceiling;
        assert!(
            (water.c - expected).abs() < 0.008,
            "endpoint chroma {}, expected ~{expected} (f1 {f1}, ceiling {ceiling})",
            water.c
        );
    }

    /// Land anchor away from the vivid target; Park based near its own
    /// ceiling, well above the fraction-carried main, exercising the squash.
    fn near_own_ceiling_offset_palette() -> [[f32; 3]; Paint::COUNT] {
        let mut palette = [[0.5, 0.5, 0.5]; Paint::COUNT];
        palette[Paint::Land as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.60,
            c: 0.06,
            h_deg: 155.0,
        });
        let park_l = 0.55;
        let park_h = 160.0;
        palette[Paint::Park as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: park_l,
            c: 0.9 * oklab::c_max(park_l, park_h),
            h_deg: park_h,
        });
        palette
    }

    #[test]
    fn main_plus_squash_never_exceeds_the_local_ceiling_at_endpoint() {
        let lut = bake_lut(&near_own_ceiling_offset_palette(), &vivid_theme(), false);
        let park = column_oklch(&lut, Paint::Park, 255);
        let ceiling = oklab::c_max(park.l, park.h_deg);
        assert!(
            park.c <= ceiling + 0.005,
            "endpoint chroma {} exceeds ceiling {ceiling}",
            park.c
        );
        assert!(
            park.c >= 0.8 * ceiling,
            "endpoint chroma {} fell well below ceiling {ceiling}",
            park.c
        );
    }

    /// Water base chroma is low at a high-ceiling position — its offset from
    /// the fraction-carried main is strongly negative.
    fn low_chroma_high_ceiling_palette() -> [[f32; 3]; Paint::COUNT] {
        let mut palette = [[0.5, 0.5, 0.5]; Paint::COUNT];
        palette[Paint::Land as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.60,
            c: 0.06,
            h_deg: 155.0,
        });
        palette[Paint::Water as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.65,
            c: 0.02,
            h_deg: 145.0,
        });
        palette
    }

    #[test]
    fn strength_zero_exact_when_offset_strongly_negative() {
        let palette = low_chroma_high_ceiling_palette();
        let lut = bake_lut(&palette, &theme(), false);
        let expected = palette[Paint::Water as usize].map(|c| (c * 255.0).round() as u8);
        let got = column(&lut, Paint::Water, 0);
        for (g, e) in got.iter().zip(&expected) {
            assert!(
                g.abs_diff(*e) <= 1,
                "Water column 0: {got:?} vs palette {expected:?}"
            );
        }
    }

    /// Land + Water at the same L/hue (zero L/H offset) with a negative
    /// chroma offset — the offset rides as a fraction of the local ceiling.
    fn fraction_offset_palette() -> [[f32; 3]; Paint::COUNT] {
        let mut palette = [[0.5, 0.5, 0.5]; Paint::COUNT];
        palette[Paint::Land as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.6,
            c: 0.10,
            h_deg: 160.0,
        });
        palette[Paint::Water as usize] = oklab::oklch_to_srgb(oklab::Oklch {
            l: 0.6,
            c: 0.06,
            h_deg: 160.0,
        });
        palette
    }

    #[test]
    fn chroma_fraction_offset_held_along_the_ramp() {
        let anchor = oklab::Oklch {
            l: 0.6,
            c: 0.10,
            h_deg: 160.0,
        };
        let water_base_c = 0.06;
        let t = theme();
        let ceiling_anchor = oklab::c_max(anchor.l, anchor.h_deg);
        let f0 = anchor.c / ceiling_anchor;
        let f1 = t.target.c / oklab::c_max(t.target.l, t.target.h_deg);
        let o_f = water_base_c / ceiling_anchor - f0;
        let hue_arc = oklab::shortest_arc_hue(anchor.h_deg, t.target.h_deg);
        let dl = t.target.l - anchor.l;

        let lut = bake_lut(&fraction_offset_palette(), &t, false);
        for s in [64u8, 128, 192, 255] {
            let frac = s as f32 / 255.0;
            let f_main = f0 + (f1 - f0) * frac;
            let l_t = anchor.l + dl * frac;
            let h_t = anchor.h_deg + hue_arc * ease_hue(frac);
            let ceiling_t = oklab::c_max(l_t, h_t);
            let expected = (f_main + o_f) * ceiling_t;
            let measured = column_oklch(&lut, Paint::Water, s).c;
            assert!(
                (measured - expected).abs() < 0.008,
                "s={s}: measured {measured}, expected {expected}"
            );
        }
    }

    #[test]
    fn hue_progress_follows_the_active_ease() {
        let anchor_hue = oklab::srgb_to_oklch(test_palette()[Paint::Land as usize]).h_deg;
        let lut = bake();
        let hue_at_128 = column_oklch(&lut, Paint::Land, 128).h_deg;
        let full_arc = oklab::shortest_arc_hue(anchor_hue, TARGET_HUE);
        let progress = oklab::shortest_arc_hue(anchor_hue, hue_at_128) / full_arc;
        let expected = ease_hue(128.0 / 255.0);
        assert!(
            (progress - expected).abs() < 0.05,
            "hue progress at s=128: {progress}, ease says {expected}"
        );
    }
}
