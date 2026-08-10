//! Harness-only synthetic hulls: a handful of fixed shapes around the camera
//! centre, cycled by the `H` keybind (`app.rs`) via `Engine::set_hulls`
//! directly — no FFI involved, this never crosses the boundary the app does.
//! Also installs a demo style table (`Engine::set_hull_styles`), standing in
//! for the app's own colour-by-size policy.

use glam::DVec2;

use map_core::camera::{Camera, world_units_per_metre, world_y_to_lat};
use map_core::render::{Engine, Hull, HullStyleEntry};

/// Regular-hull mode's ring radius, ground metres (~600m across).
const REGULAR_RADIUS_M: f64 = 300.0;
/// Regular-hull mode's point count: a rounded-ish convex ring.
const REGULAR_POINTS: usize = 10;
/// Regular-hull mode's ring count.
const REGULAR_RINGS: f32 = 2.5;

/// Sliver mode's half-length/half-width, ground metres (~700 x 60m).
const SLIVER_HALF_LENGTH_M: f64 = 350.0;
const SLIVER_HALF_WIDTH_M: f64 = 30.0;
/// Sliver mode's ring count — proves the strip-depth clamp at a low value.
const SLIVER_RINGS: f32 = 1.0;

/// Overlapping-pair mode's per-hull radius, ground metres (~400m across),
/// and the offset between the two centres so they visibly overlap.
const PAIR_RADIUS_M: f64 = 200.0;
const PAIR_OFFSET_M: f64 = 150.0;
const PAIR_RINGS: f32 = 2.0;

/// Demo style ramp's small-hull edge endpoint, sRGB `#RRGGBB` — mirrors the
/// composed look's own size-driven colour (settled by eye alongside it).
const RAMP_LOW: &str = "#b52351";
/// Demo style ramp's large-hull edge endpoint, sRGB `#RRGGBB` — also every
/// entry's interior wash colour (`INTERIOR_ALPHA`), so every hull's
/// gradient fades from its own edge colour into one shared interior.
const RAMP_HIGH: &str = "#15ea8e";
/// Demo ramp's entry count: one style-table slot per whole ring, 0-7.
const RAMP_ENTRIES: usize = 8;
/// Entries 0-7's shared interior alpha — visible but translucent, so the
/// wash reads as a fade rather than a flat fill.
const INTERIOR_ALPHA: u8 = 0;
/// Entry index that gets the pow curve instead of linear — one synthetic
/// style shows a non-linear gradient falloff on screen (Regular mode, and
/// OverlappingPair's first hull, both use `RAMP_ENTRIES`-indexed style 2).
const POW_CURVE_ENTRY: usize = 2;
/// Entry index that gets a shortened gradient span instead of the full
/// strip — Sliver mode uses style 1, so it shows a visibly faster fade.
const SPAN_ENTRY: usize = 1;
/// `SPAN_ENTRY`'s span byte: `102/255` ≈ 0.4 of the strip.
const SPAN_ENTRY_SPAN: u8 = 102;
/// Ghost hull's edge RGB, `#RRGGBB` — mid-grey.
const GHOST_EDGE_RGB: &str = "#808080";
/// Ghost hull's edge alpha — reduced master opacity.
const GHOST_EDGE_ALPHA: u8 = 140;
/// Ghost hull's style-table index — one past the ramp's last entry.
const GHOST_INDEX: u8 = RAMP_ENTRIES as u8;

/// Maps a hull's fractional ring count to its demo style-table index: one
/// ramp entry per whole ring, clamped to the ramp's range.
fn style_for_rings(rings: f32) -> u8 {
    rings.clamp(0.0, (RAMP_ENTRIES - 1) as f32) as u8
}

/// Parses a paste-from-picker `#RRGGBB` string into raw sRGB wire bytes —
/// `set_hull_styles`'s wire format expects sRGB-encoded bytes directly (the
/// style texture is Srgb, decoded back to linear on sample), so these pass
/// straight through with no further encoding. Panics with the offending
/// string on anything but exactly 7 chars, a leading `#`, and 6
/// case-insensitive hex digits (a dev harness: a bad paste should fail
/// loudly at startup, not limp).
fn parse_hex_rgb(hex: &str) -> [u8; 3] {
    let digits = hex
        .strip_prefix('#')
        .filter(|d| d.len() == 6)
        .unwrap_or_else(|| panic!("hull_demo: {hex:?} is not a '#RRGGBB' hex colour"));
    let byte = |i: usize| {
        u8::from_str_radix(&digits[i..i + 2], 16)
            .unwrap_or_else(|_| panic!("hull_demo: {hex:?} has non-hex digits"))
    };
    [byte(0), byte(2), byte(4)]
}

/// Linearly interpolates two sRGB-encoded byte channels in byte space —
/// good enough for a two-hue demo spread; the real OKLCH gradient work
/// happens in the engine bake.
fn lerp_byte(a: u8, b: u8, t: f32) -> u8 {
    (a as f32 + (b as f32 - a as f32) * t).round() as u8
}

/// Builds the demo style table: entries 0-7 keep the `RAMP_LOW` ->
/// `RAMP_HIGH` edge ramp (opaque), each fading into a shared `RAMP_HIGH`
/// interior wash (`INTERIOR_ALPHA`) — a visible two-colour gradient, the
/// spread lerped directly in sRGB byte space (a demo shortcut; the real
/// OKLCH gradient work happens in the engine bake), curve 0 except
/// `POW_CURVE_ENTRY` (curve 1: Regular's style 2 vs Sliver's style 1 becomes
/// a linear-vs-pow curve comparison on screen); full gradient span except
/// `SPAN_ENTRY` (shortened, so Sliver's style 1 also shows the span cutoff);
/// entry 8 the ghost grey, unchanged opacity-only fade to alpha 0. Installed
/// once per `Off` -> non-`Off` transition (`cycle`), so the committed
/// default table isn't the only thing ever on screen.
fn demo_styles() -> Vec<HullStyleEntry> {
    let ramp_low = parse_hex_rgb(RAMP_LOW);
    let ramp_high = parse_hex_rgb(RAMP_HIGH);
    let mut styles: Vec<HullStyleEntry> = (0..RAMP_ENTRIES)
        .map(|i| {
            let t = i as f32 / (RAMP_ENTRIES - 1) as f32;
            let edge_rgb = [
                lerp_byte(ramp_low[0], ramp_high[0], t),
                lerp_byte(ramp_low[1], ramp_high[1], t),
                lerp_byte(ramp_low[2], ramp_high[2], t),
            ];
            let curve = if i == POW_CURVE_ENTRY { 1 } else { 0 };
            let entry = HullStyleEntry::new(
                [edge_rgb[0], edge_rgb[1], edge_rgb[2], 255],
                [ramp_high[0], ramp_high[1], ramp_high[2], INTERIOR_ALPHA],
                curve,
            );
            if i == SPAN_ENTRY {
                entry.with_span(SPAN_ENTRY_SPAN)
            } else {
                entry
            }
        })
        .collect();
    let ghost_rgb = parse_hex_rgb(GHOST_EDGE_RGB);
    styles.push(HullStyleEntry::new(
        [ghost_rgb[0], ghost_rgb[1], ghost_rgb[2], GHOST_EDGE_ALPHA],
        [ghost_rgb[0], ghost_rgb[1], ghost_rgb[2], 0],
        0,
    ));
    styles
}

/// `H` keybind cycle state: off -> regular -> sliver -> overlapping pair -> off.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Mode {
    #[default]
    Off,
    Regular,
    Sliver,
    OverlappingPair,
}

impl Mode {
    fn next(self) -> Self {
        match self {
            Mode::Off => Mode::Regular,
            Mode::Regular => Mode::Sliver,
            Mode::Sliver => Mode::OverlappingPair,
            Mode::OverlappingPair => Mode::Off,
        }
    }
}

/// Advances `mode` to its next state and applies the corresponding hull set
/// to `engine` — off clears, every other mode rebuilds fresh, centred on
/// `camera`'s current pose (so a press after panning recentres it). Logs the
/// new mode.
pub fn cycle(mode: &mut Mode, engine: &mut Engine, camera: &Camera) {
    let previous = *mode;
    *mode = mode.next();
    if previous == Mode::Off && *mode != Mode::Off {
        engine.set_hull_styles(&demo_styles());
    }
    log::info!("hull demo: {mode:?}");
    let centre = camera.pose().centre;
    let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));

    let hulls = match *mode {
        Mode::Off => Vec::new(),
        Mode::Regular => vec![Hull {
            ring: regular_ring(
                centre,
                world_per_m,
                DVec2::ZERO,
                REGULAR_RADIUS_M,
                REGULAR_POINTS,
            ),
            rings: REGULAR_RINGS,
            style: style_for_rings(REGULAR_RINGS),
        }],
        Mode::Sliver => vec![Hull {
            ring: sliver_ring(centre, world_per_m),
            rings: SLIVER_RINGS,
            style: style_for_rings(SLIVER_RINGS),
        }],
        Mode::OverlappingPair => vec![
            Hull {
                ring: regular_ring(
                    centre,
                    world_per_m,
                    DVec2::new(-PAIR_OFFSET_M, 0.0),
                    PAIR_RADIUS_M,
                    REGULAR_POINTS,
                ),
                rings: PAIR_RINGS,
                style: style_for_rings(PAIR_RINGS),
            },
            Hull {
                ring: regular_ring(
                    centre,
                    world_per_m,
                    DVec2::new(PAIR_OFFSET_M, 0.0),
                    PAIR_RADIUS_M,
                    REGULAR_POINTS,
                ),
                rings: PAIR_RINGS,
                style: GHOST_INDEX,
            },
        ],
    };
    engine.set_hulls(&hulls);
}

/// One rounded-ish convex ring: `points` around a circle of `radius_m`,
/// centred `offset_m` (east/north, ground metres) from `centre`.
fn regular_ring(
    centre: DVec2,
    world_per_m: f64,
    offset_m: DVec2,
    radius_m: f64,
    points: usize,
) -> Vec<[f64; 2]> {
    (0..points)
        .map(|i| {
            let angle = (i as f64) * std::f64::consts::TAU / points as f64;
            let vx_m = offset_m.x + radius_m * angle.cos();
            let vy_m = offset_m.y + radius_m * angle.sin();
            // World Y increases south; `vy_m` is north-positive, so it
            // subtracts rather than adds.
            [centre.x + vx_m * world_per_m, centre.y - vy_m * world_per_m]
        })
        .collect()
}

/// A long thin rectangle centred on `centre` — proves the strip-depth
/// inradius clamp (`hull_field::strip_depth`).
fn sliver_ring(centre: DVec2, world_per_m: f64) -> Vec<[f64; 2]> {
    let corners_m = [
        (-SLIVER_HALF_LENGTH_M, -SLIVER_HALF_WIDTH_M),
        (SLIVER_HALF_LENGTH_M, -SLIVER_HALF_WIDTH_M),
        (SLIVER_HALF_LENGTH_M, SLIVER_HALF_WIDTH_M),
        (-SLIVER_HALF_LENGTH_M, SLIVER_HALF_WIDTH_M),
    ];
    corners_m
        .into_iter()
        .map(|(vx_m, vy_m)| [centre.x + vx_m * world_per_m, centre.y - vy_m * world_per_m])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use map_core::camera::{Pose, Viewport};

    fn test_camera() -> Camera {
        Camera::new(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 15.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            Viewport::new(400.0, 800.0),
        )
    }

    #[test]
    fn mode_cycles_off_regular_sliver_pair_off() {
        assert_eq!(Mode::Off.next(), Mode::Regular);
        assert_eq!(Mode::Regular.next(), Mode::Sliver);
        assert_eq!(Mode::Sliver.next(), Mode::OverlappingPair);
        assert_eq!(Mode::OverlappingPair.next(), Mode::Off);
    }

    #[test]
    fn regular_ring_has_the_requested_point_count_and_is_centred() {
        let camera = test_camera();
        let centre = camera.pose().centre;
        let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));
        let ring = regular_ring(
            centre,
            world_per_m,
            DVec2::ZERO,
            REGULAR_RADIUS_M,
            REGULAR_POINTS,
        );

        assert_eq!(ring.len(), REGULAR_POINTS);
        let cx: f64 = ring.iter().map(|p| p[0]).sum::<f64>() / ring.len() as f64;
        let cy: f64 = ring.iter().map(|p| p[1]).sum::<f64>() / ring.len() as f64;
        assert!((cx - centre.x).abs() < 1e-9);
        assert!((cy - centre.y).abs() < 1e-9);
    }

    #[test]
    fn sliver_ring_has_four_points() {
        let camera = test_camera();
        let centre = camera.pose().centre;
        let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));
        let ring = sliver_ring(centre, world_per_m);
        assert_eq!(ring.len(), 4);
    }
}
