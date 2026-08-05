//! Patina LUT bake: palette + theme -> the class x strength colour table
//! the tile shaders read. Pure colour math, no GPU.

use crate::{
    oklab,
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

/// v1 theme: where every hue ends up at strength 255.
#[derive(Clone, Copy)]
pub struct Theme {
    pub target_hue_deg: f32,
}

/// Default target hue: verdigris, the patina end-state seed.
const DEFAULT_TARGET_HUE_DEG: f32 = 160.0;

impl Default for Theme {
    fn default() -> Self {
        Theme {
            target_hue_deg: DEFAULT_TARGET_HUE_DEG,
        }
    }
}

/// Bakes the full class x strength LUT: RGBA8, Paint::COUNT rows of 256
/// columns, row-major. `srgb_target` per pad_palette's convention.
pub fn bake_lut(palette: &[[f32; 3]; Paint::COUNT], theme: &Theme, srgb_target: bool) -> Vec<u8> {
    let mut lut: Vec<u8> = Vec::with_capacity(Paint::COUNT * 256 * 4);
    for paint in Paint::ALL {
        let base = oklab::srgb_to_oklch(palette[paint as usize]);
        let hue_arc = oklab::shortest_arc_hue(base.h_deg, theme.target_hue_deg);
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
                l: base.l,
                c: base.c,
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

    const TARGET: f32 = 160.0;

    /// Uniform mid-chroma copper across every row — hue moves are cleanly
    /// measurable against it.
    fn test_palette() -> [[f32; 3]; Paint::COUNT] {
        [[0.85, 0.45, 0.25]; Paint::COUNT]
    }

    fn bake() -> Vec<u8> {
        bake_lut(
            &test_palette(),
            &Theme {
                target_hue_deg: TARGET,
            },
            false,
        )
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
        let off = oklab::shortest_arc_hue(end.h_deg, TARGET).abs();
        assert!(off < 2.0, "endpoint hue {} vs target {TARGET}", end.h_deg);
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

    #[test]
    fn lightness_is_preserved_across_the_whole_ramp() {
        let lut = bake();
        let base_l = column_oklch(&lut, Paint::Land, 0).l;
        for s in [32, 64, 128, 192, 255] {
            let l = column_oklch(&lut, Paint::Land, s).l;
            assert!(
                (l - base_l).abs() < 0.02,
                "L drifted to {l} (base {base_l}) at strength {s}"
            );
        }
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
        let linear = bake_lut(
            &test_palette(),
            &Theme {
                target_hue_deg: TARGET,
            },
            true,
        );
        let expected =
            test_palette()[0].map(|c| (oklab::srgb_channel_to_linear(c) * 255.0).round() as u8);
        let got = column(&linear, Paint::Land, 0);
        for (g, e) in got.iter().zip(&expected) {
            assert!(g.abs_diff(*e) <= 1, "{got:?} vs linearised {expected:?}");
        }
    }
}
