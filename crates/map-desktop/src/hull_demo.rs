//! Harness-only synthetic hulls: a handful of fixed shapes around the camera
//! centre, cycled by the `H` keybind (`app.rs`) via `Engine::set_hulls`
//! directly — no FFI involved, this never crosses the boundary the app does.
//! Also installs a demo style table (`Engine::set_hull_styles`) — every
//! entry shows the same full edge->interior gradient, varying only
//! curve/span; colour-by-style is an app policy, not this harness's.
//!
//! Capture debug overlay: no text-rendering stack in this harness, so a
//! miss is flagged on-screen the way the existing style system already
//! can — an uncaptured hull's style is swapped to [WARNING_INDEX] (see
//! `apply_hulls_with_capture_overlay`) — plus a captured/total count in the
//! window title (`cycle`'s return value, applied by `app.rs`). Full
//! per-hull numbers (requested/effective trace, worst miss, relaxed count)
//! go to `log::info!`, a supplement to the on-screen flag, not a
//! replacement for it.

use glam::DVec2;

use map_core::camera::{Camera, world_units_per_metre, world_y_to_lat};
use map_core::render::{Engine, Hull, HullStyleEntry, TraceSide};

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

/// Gallery mode's per-hull radius, ground metres — smaller than Regular's
/// (`REGULAR_RADIUS_M`) so all `RAMP_ENTRIES` hulls fit on screen at once.
const GALLERY_RADIUS_M: f64 = 150.0;
/// Gallery mode's grid spacing (centre-to-centre), ground metres — more than
/// twice `GALLERY_RADIUS_M` so no two hulls' strips ever touch.
const GALLERY_SPACING_M: f64 = 400.0;
/// Gallery mode's grid width in hulls — `RAMP_ENTRIES` must divide evenly by
/// this for the grid to come out rectangular.
const GALLERY_COLUMNS: usize = 4;
// Spacing exceeds the diameter, so even adjacent (non-diagonal) hulls'
// strips never touch.
const _: () = assert!(GALLERY_SPACING_M > 2.0 * GALLERY_RADIUS_M);

/// Rounded mode's ring count — one plain value, since this mode compares
/// shape/radius/alignment, not style.
const ROUNDED_RINGS: f32 = 2.0;
/// Rounded mode's circle radius, ground metres.
const ROUNDED_CIRCLE_RADIUS_M: f64 = 120.0;
/// Rounded mode's capsule half-length and radius, ground metres.
const ROUNDED_CAPSULE_HALF_LENGTH_M: f64 = 150.0;
const ROUNDED_CAPSULE_RADIUS_M: f64 = 80.0;
/// Rounded mode's alignment-trio polygon half-size and rounding radius,
/// ground metres — chunky relative to the polygon so inside/centre/outside
/// are visibly different from one another.
const ROUNDED_TRIO_POLY_RADIUS_M: f64 = 150.0;
const ROUNDED_TRIO_RADIUS_M: f64 = 100.0;
/// Rounded mode's row spacing (centre-to-centre), ground metres — clear of
/// the widest pair of adjacent shapes (capsule half-width 230 + trio
/// half-width 250) with margin.
const ROUNDED_SPACING_M: f64 = 600.0;

/// SharpLobe mode's kite apex angle, ground degrees — the brief's "~20°"
/// sharp corner, shared by all four dial-combo entries.
const SHARP_LOBE_APEX_DEG: f64 = 20.0;
/// SharpLobe mode's kite arm length / base bulge, ground metres.
const SHARP_LOBE_ARM_M: f64 = 120.0;
const SHARP_LOBE_BULGE_M: f64 = 50.0;
/// SharpLobe mode's trace radius, ground metres — shared by every dial
/// combo; only draw radius and ensure_capture vary between them.
const SHARP_LOBE_TRACE_M: f64 = 60.0;
/// SharpLobe mode's two draw radii either side of the shared trace radius.
const SHARP_LOBE_DRAW_BELOW_M: f64 = 40.0;
const SHARP_LOBE_DRAW_ABOVE_M: f64 = 90.0;
/// SharpLobe mode's ring count — one plain value, since this mode compares
/// capture behaviour, not style.
const SHARP_LOBE_RINGS: f32 = 2.0;
/// SharpLobe mode's row spacing (centre-to-centre), ground metres.
const SHARP_LOBE_SPACING_M: f64 = 500.0;
/// Long-thin lobe variant's apex angle — sharper than SharpLobe's own kite,
/// so `ensure_capture`'s pull-point "finger" reads as a pronounced spike
/// rather than a subtle nudge.
const LONG_LOBE_APEX_DEG: f64 = 8.0;
const LONG_LOBE_ARM_M: f64 = 220.0;
const LONG_LOBE_BULGE_M: f64 = 30.0;
const LONG_LOBE_TRACE_M: f64 = 60.0;
const LONG_LOBE_DRAW_M: f64 = 45.0;
/// Long-thin lobe's row slot, `SHARP_LOBE_SPACING_M` units — half past the
/// four-combo row's last slot, clear of it.
const LONG_LOBE_SLOT: f64 = 2.5;

/// TinyFloor mode's hull radius, ground metres — small enough that
/// `STRIP_EXTENT_FRAC * extent` sits under `hull_field`'s stroke-depth
/// floor, so the floor is what sets the strip depth here, not the extent
/// term (see `hull_field::strip_depth_from`).
const TINY_HULL_RADIUS_M: f64 = 4.0;
/// TinyFloor mode's ring count.
const TINY_HULL_RINGS: f32 = 2.0;

/// Crowding mode's kite apex angle, ground degrees — sharper than
/// `SHARP_LOBE_APEX_DEG` so the self-clamp bloat below is pronounced.
const CROWDING_APEX_DEG: f64 = 16.0;
/// Crowding mode's kite arm length / base bulge, ground metres — same scale
/// as SharpLobe's kite.
const CROWDING_ARM_M: f64 = 120.0;
const CROWDING_BULGE_M: f64 = 50.0;
/// Crowding mode's level pen (trace == draw), ground metres — bigger than
/// the kite's own inradius (~14m at this apex/arm/bulge), forcing the
/// inside-trace self-clamp: without a fence the drawn boundary would bulge
/// past the ring by `CROWDING_PEN_M - inradius` on every side.
const CROWDING_PEN_M: f64 = 45.0;
/// Crowding mode's ring-to-ring gap, ground metres — well under twice the
/// self-clamp bloat above (~62m), so the two hulls' drawn boundaries would
/// cross without the fence clip.
const CROWDING_GAP_M: f64 = 20.0;
/// Crowding mode's ring count.
const CROWDING_RINGS: f32 = 2.0;

/// Entries 0-7's shared edge colour, sRGB `#RRGGBB` — every hull shows the
/// same edge->interior gradient; colour-by-style is an app concern, not
/// this harness's.
const GRADIENT_EDGE_HEX: &str = "#570b24";
/// Entries 0-7's shared interior colour, sRGB `#RRGGBB` (`INTERIOR_ALPHA`).
const GRADIENT_INTERIOR_HEX: &str = "#29ab93";
/// Demo style table's entry count: one slot per whole ring, 0-7 — entries
/// differ only by curve/span, not colour.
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
/// Entry index that gets a non-default hue direction — clockwise instead of
/// the default shortest arc, so its mid-ramp colour visibly arrives via the
/// opposite side of the hue wheel from the other (shortest-arc) entries.
const HUE_DIRECTION_ENTRY: usize = 3;
/// Ghost hull's edge RGB, `#RRGGBB` — mid-grey.
const GHOST_EDGE_RGB: &str = "#808080";
/// Ghost hull's edge alpha — reduced master opacity.
const GHOST_EDGE_ALPHA: u8 = 140;
/// Ghost hull's style-table index — one past the ramp's last entry.
const GHOST_INDEX: u8 = RAMP_ENTRIES as u8;
/// Uncaptured-hull warning style's edge RGB — a red distinctly off the
/// gradient/ghost palette, so a capture miss reads at a glance (see
/// `apply_hulls_with_capture_overlay`).
const WARNING_EDGE_RGB: &str = "#ff3b30";
/// Warning style's interior alpha — solid-ish, so a miss reads as a filled
/// flag rather than just a rim.
const WARNING_INTERIOR_ALPHA: u8 = 200;
/// Warning style's index — one past the ghost entry.
const WARNING_INDEX: u8 = GHOST_INDEX + 1;

/// Maps a hull's fractional ring count to its demo style-table index: one
/// entry per whole ring, clamped to the table's range — selects a
/// curve/span variant now, not a colour (see `demo_styles`).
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

/// Builds the demo style table: entries 0-7 all show one full
/// `GRADIENT_EDGE_HEX` -> `GRADIENT_INTERIOR_HEX` gradient (edge opaque,
/// interior at `INTERIOR_ALPHA`) — colour-by-style is an app concern, not
/// this harness's, so every entry shares it; entries differ only by
/// curve/span: curve 0 (linear) except `POW_CURVE_ENTRY` (curve 1, pow
/// ease-out — Regular's style 2 vs Sliver's style 1 becomes a
/// linear-vs-pow comparison on screen), full gradient span except
/// `SPAN_ENTRY` (shortened, so Sliver's style 1 also shows the span
/// cutoff), shortest-arc hue direction except `HUE_DIRECTION_ENTRY`
/// (clockwise); entry 8 the ghost grey, unchanged opacity-only fade to
/// alpha 0; entry 9 (`WARNING_INDEX`) the capture-miss red, solid-ish
/// interior. Installed once per `Off` -> non-`Off` transition (`cycle`), so
/// the committed default table isn't the only thing ever on screen.
fn demo_styles() -> Vec<HullStyleEntry> {
    let edge_rgb = parse_hex_rgb(GRADIENT_EDGE_HEX);
    let interior_rgb = parse_hex_rgb(GRADIENT_INTERIOR_HEX);
    let mut styles: Vec<HullStyleEntry> = (0..RAMP_ENTRIES)
        .map(|i| {
            let curve = if i == POW_CURVE_ENTRY { 1 } else { 0 };
            let entry = HullStyleEntry::new(
                [edge_rgb[0], edge_rgb[1], edge_rgb[2], 255],
                [
                    interior_rgb[0],
                    interior_rgb[1],
                    interior_rgb[2],
                    INTERIOR_ALPHA,
                ],
                curve,
            );
            let entry = if i == SPAN_ENTRY {
                entry.with_span(SPAN_ENTRY_SPAN)
            } else {
                entry
            };
            if i == HUE_DIRECTION_ENTRY {
                entry.with_hue_direction(2) // clockwise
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
    let warning_rgb = parse_hex_rgb(WARNING_EDGE_RGB);
    styles.push(HullStyleEntry::new(
        [warning_rgb[0], warning_rgb[1], warning_rgb[2], 255],
        [
            warning_rgb[0],
            warning_rgb[1],
            warning_rgb[2],
            WARNING_INTERIOR_ALPHA,
        ],
        0,
    ));
    styles
}

/// `H` keybind cycle state: off -> regular -> sliver -> overlapping pair ->
/// gallery -> rounded -> sharp lobe -> tiny floor -> crowding -> off.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Mode {
    #[default]
    Off,
    Regular,
    Sliver,
    OverlappingPair,
    Gallery,
    Rounded,
    SharpLobe,
    TinyFloor,
    Crowding,
}

impl Mode {
    fn next(self) -> Self {
        match self {
            Mode::Off => Mode::Regular,
            Mode::Regular => Mode::Sliver,
            Mode::Sliver => Mode::OverlappingPair,
            Mode::OverlappingPair => Mode::Gallery,
            Mode::Gallery => Mode::Rounded,
            Mode::Rounded => Mode::SharpLobe,
            Mode::SharpLobe => Mode::TinyFloor,
            Mode::TinyFloor => Mode::Crowding,
            Mode::Crowding => Mode::Off,
        }
    }
}

/// Advances `mode` to its next state and applies the corresponding hull set
/// to `engine` — off clears, every other mode rebuilds fresh, centred on
/// `camera`'s current pose (so a press after panning recentres it). Logs the
/// new mode. Returns the window-title suffix `app.rs` appends after
/// `Patina Map` — see `apply_hulls_with_capture_overlay`.
pub fn cycle(mode: &mut Mode, engine: &mut Engine, camera: &Camera) -> String {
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
            trace_radius: 0.0,
            trace_side: TraceSide::Inside,
            draw_radius: 0.0,
            ensure_capture: false,
        }],
        Mode::Sliver => vec![Hull {
            ring: sliver_ring(centre, world_per_m),
            rings: SLIVER_RINGS,
            style: style_for_rings(SLIVER_RINGS),
            trace_radius: 0.0,
            trace_side: TraceSide::Inside,
            draw_radius: 0.0,
            ensure_capture: false,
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
                trace_radius: 0.0,
                trace_side: TraceSide::Inside,
                draw_radius: 0.0,
                ensure_capture: false,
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
                trace_radius: 0.0,
                trace_side: TraceSide::Inside,
                draw_radius: 0.0,
                ensure_capture: false,
            },
        ],
        Mode::Gallery => gallery_hulls(centre, world_per_m),
        Mode::Rounded => rounded_hulls(centre, world_per_m),
        Mode::SharpLobe => sharp_lobe_hulls(centre, world_per_m),
        Mode::TinyFloor => tiny_floor_hulls(centre, world_per_m),
        Mode::Crowding => crowding_hulls(centre, world_per_m),
    };
    apply_hulls_with_capture_overlay(engine, hulls, *mode, world_per_m)
}

/// Applies `hulls` to `engine`, reads back the resulting per-hull capture
/// diagnostics, and — if any hull missed — re-applies once more with its
/// style swapped to [WARNING_INDEX]: an on-screen flag via the existing
/// style system rather than a bespoke text-rendering stack (see this
/// module's doc). Logs each hull's full capture digest (`log::info!`) as a
/// supplement to that on-screen flag. Returns the window-title suffix
/// (empty for `Mode::Off`) `app.rs` appends after `Patina Map`.
fn apply_hulls_with_capture_overlay(
    engine: &mut Engine,
    hulls: Vec<Hull>,
    mode: Mode,
    world_per_m: f64,
) -> String {
    engine.set_hulls(&hulls);
    if mode == Mode::Off {
        return String::new();
    }

    let captures = engine.hull_captures().to_vec();
    let summary = engine.hull_capture_summary();

    for (i, capture) in captures.iter().enumerate() {
        log::info!(
            "hull_demo: hull {i} captured={} trace(req/eff)={:.1}/{:.1}m miss={:.2}m \
             relaxed={}",
            capture.captured,
            hulls[i].trace_radius / world_per_m,
            capture.effective_trace / world_per_m,
            capture.worst_miss / world_per_m,
            capture.relaxed_count,
        );
    }

    if captures.iter().any(|c| !c.captured) {
        let flagged: Vec<Hull> = hulls
            .into_iter()
            .zip(&captures)
            .map(|(mut hull, capture)| {
                if !capture.captured {
                    hull.style = WARNING_INDEX;
                }
                hull
            })
            .collect();
        engine.set_hulls(&flagged);
    }

    format!(
        " — H:{mode:?} {}/{} hulls captured",
        summary.captured, summary.total
    )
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

/// One hull per style-table entry (styles 0 to `RAMP_ENTRIES - 1`), laid out
/// in a `GALLERY_COLUMNS`-wide grid centred on `centre`. Ring counts are
/// `i + 0.5` so `style_for_rings` floors each hull onto its own entry index
/// in order — every style sits on screen at once for direct comparison.
fn gallery_hulls(centre: DVec2, world_per_m: f64) -> Vec<Hull> {
    let rows = RAMP_ENTRIES / GALLERY_COLUMNS;
    (0..RAMP_ENTRIES)
        .map(|i| {
            let col = i % GALLERY_COLUMNS;
            let row = i / GALLERY_COLUMNS;
            let offset_m = DVec2::new(
                (col as f64 - (GALLERY_COLUMNS - 1) as f64 / 2.0) * GALLERY_SPACING_M,
                (row as f64 - (rows - 1) as f64 / 2.0) * GALLERY_SPACING_M,
            );
            let rings = i as f32 + 0.5;
            Hull {
                ring: regular_ring(
                    centre,
                    world_per_m,
                    offset_m,
                    GALLERY_RADIUS_M,
                    REGULAR_POINTS,
                ),
                rings,
                style: style_for_rings(rings),
                trace_radius: 0.0,
                trace_side: TraceSide::Inside,
                draw_radius: 0.0,
                ensure_capture: false,
            }
        })
        .collect()
}

/// A single-point ring (K = 1, circle) `offset_m` (east/north, ground
/// metres) from `centre` — the hull's own `radius` supplies the shape.
fn point_ring(centre: DVec2, world_per_m: f64, offset_m: DVec2) -> Vec<[f64; 2]> {
    vec![[
        centre.x + offset_m.x * world_per_m,
        centre.y - offset_m.y * world_per_m,
    ]]
}

/// A two-point ring (K = 2, capsule skeleton): a `half_length_m`-long
/// east-west segment centred `offset_m` from `centre`.
fn capsule_ring(
    centre: DVec2,
    world_per_m: f64,
    offset_m: DVec2,
    half_length_m: f64,
) -> Vec<[f64; 2]> {
    [-half_length_m, half_length_m]
        .into_iter()
        .map(|dx_m| {
            [
                centre.x + (offset_m.x + dx_m) * world_per_m,
                centre.y - offset_m.y * world_per_m,
            ]
        })
        .collect()
}

/// Rounded mode's five hulls, laid out in a row centred on `centre`: a
/// circle (K = 1), a capsule (K = 2), then the SAME polygon at three
/// trace/draw dial settings — the old inside/centre/outside look —
/// directly comparable side by side.
fn rounded_hulls(centre: DVec2, world_per_m: f64) -> Vec<Hull> {
    let row_x = |slot: f64| DVec2::new(slot * ROUNDED_SPACING_M, 0.0);
    let trio_radius_m = ROUNDED_TRIO_RADIUS_M * world_per_m;

    vec![
        Hull {
            ring: point_ring(centre, world_per_m, row_x(-2.0)),
            rings: ROUNDED_RINGS,
            style: style_for_rings(ROUNDED_RINGS),
            trace_radius: 0.0, // ignored for K = 1
            trace_side: TraceSide::Inside,
            draw_radius: ROUNDED_CIRCLE_RADIUS_M * world_per_m,
            ensure_capture: false,
        },
        Hull {
            ring: capsule_ring(
                centre,
                world_per_m,
                row_x(-1.0),
                ROUNDED_CAPSULE_HALF_LENGTH_M,
            ),
            rings: ROUNDED_RINGS,
            style: style_for_rings(ROUNDED_RINGS),
            trace_radius: 0.0, // ignored for K = 2
            trace_side: TraceSide::Inside,
            draw_radius: ROUNDED_CAPSULE_RADIUS_M * world_per_m,
            ensure_capture: false,
        },
        Hull {
            ring: regular_ring(
                centre,
                world_per_m,
                row_x(0.0),
                ROUNDED_TRIO_POLY_RADIUS_M,
                REGULAR_POINTS,
            ),
            rings: ROUNDED_RINGS,
            style: style_for_rings(ROUNDED_RINGS),
            trace_radius: trio_radius_m, // old inside
            trace_side: TraceSide::Inside,
            draw_radius: trio_radius_m,
            ensure_capture: false,
        },
        Hull {
            ring: regular_ring(
                centre,
                world_per_m,
                row_x(1.0),
                ROUNDED_TRIO_POLY_RADIUS_M,
                REGULAR_POINTS,
            ),
            rings: ROUNDED_RINGS,
            style: style_for_rings(ROUNDED_RINGS),
            trace_radius: trio_radius_m * 0.5, // old centre
            trace_side: TraceSide::Inside,
            draw_radius: trio_radius_m,
            ensure_capture: false,
        },
        Hull {
            ring: regular_ring(
                centre,
                world_per_m,
                row_x(2.0),
                ROUNDED_TRIO_POLY_RADIUS_M,
                REGULAR_POINTS,
            ),
            rings: ROUNDED_RINGS,
            style: style_for_rings(ROUNDED_RINGS),
            trace_radius: 0.0, // old outside
            trace_side: TraceSide::Inside,
            draw_radius: trio_radius_m,
            ensure_capture: false,
        },
    ]
}

/// A long thin rectangle centred on `centre` — proves the strip-depth
/// inradius clamp (`hull_field::strip_depth_from`).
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

/// A convex kite ring (4 vertices): an `apex_deg`-angle sharp corner at
/// `offset_m`, `arm_len_m`-long edges out to the wing vertices,
/// `base_bulge_m` further to the opposite vertex — ground-metre mirror of
/// map-core's own `kite_ring` test helper (`hull_field.rs`), apex pointing
/// south (screen up) from `offset_m`.
fn kite_ring(
    centre: DVec2,
    world_per_m: f64,
    offset_m: DVec2,
    apex_deg: f64,
    arm_len_m: f64,
    base_bulge_m: f64,
) -> Vec<[f64; 2]> {
    let half = (apex_deg / 2.0).to_radians();
    let wing_y = arm_len_m * half.cos();
    let wing_x = arm_len_m * half.sin();
    let local_m = [
        (0.0, 0.0),
        (wing_x, wing_y),
        (0.0, wing_y + base_bulge_m),
        (-wing_x, wing_y),
    ];
    local_m
        .into_iter()
        .map(|(dx_m, dy_m)| {
            [
                centre.x + (offset_m.x + dx_m) * world_per_m,
                centre.y - (offset_m.y + dy_m) * world_per_m,
            ]
        })
        .collect()
}

/// SharpLobe mode's five hulls in a row: the `SHARP_LOBE_APEX_DEG` kite at
/// every ensure_capture x draw-above/below-trace combination, then the
/// long-thin variant (ensure_capture on) so the pull-point "finger" look is
/// judgable on its own, clear of the four-combo comparison.
fn sharp_lobe_hulls(centre: DVec2, world_per_m: f64) -> Vec<Hull> {
    let row_x = |slot: f64| DVec2::new(slot * SHARP_LOBE_SPACING_M, 0.0);
    let trace_radius = SHARP_LOBE_TRACE_M * world_per_m;

    let combo = |slot: f64, draw_m: f64, ensure_capture: bool| Hull {
        ring: kite_ring(
            centre,
            world_per_m,
            row_x(slot),
            SHARP_LOBE_APEX_DEG,
            SHARP_LOBE_ARM_M,
            SHARP_LOBE_BULGE_M,
        ),
        rings: SHARP_LOBE_RINGS,
        style: style_for_rings(SHARP_LOBE_RINGS),
        trace_radius,
        trace_side: TraceSide::Inside,
        draw_radius: draw_m * world_per_m,
        ensure_capture,
    };

    vec![
        combo(-2.0, SHARP_LOBE_DRAW_BELOW_M, false),
        combo(-1.0, SHARP_LOBE_DRAW_ABOVE_M, false),
        combo(0.0, SHARP_LOBE_DRAW_BELOW_M, true),
        combo(1.0, SHARP_LOBE_DRAW_ABOVE_M, true),
        Hull {
            ring: kite_ring(
                centre,
                world_per_m,
                row_x(LONG_LOBE_SLOT),
                LONG_LOBE_APEX_DEG,
                LONG_LOBE_ARM_M,
                LONG_LOBE_BULGE_M,
            ),
            rings: SHARP_LOBE_RINGS,
            style: style_for_rings(SHARP_LOBE_RINGS),
            trace_radius: LONG_LOBE_TRACE_M * world_per_m,
            trace_side: TraceSide::Inside,
            draw_radius: LONG_LOBE_DRAW_M * world_per_m,
            ensure_capture: true,
        },
    ]
}

/// TinyFloor mode's one hull: `TINY_HULL_RADIUS_M` is small enough that
/// `STRIP_EXTENT_FRAC * extent` sits under `hull_field`'s stroke-depth
/// floor, so the floor — not the extent term — sets the strip depth here.
/// No trace/draw radius: this mode is about the floor, not rounding.
fn tiny_floor_hulls(centre: DVec2, world_per_m: f64) -> Vec<Hull> {
    vec![Hull {
        ring: regular_ring(
            centre,
            world_per_m,
            DVec2::ZERO,
            TINY_HULL_RADIUS_M,
            REGULAR_POINTS,
        ),
        rings: TINY_HULL_RINGS,
        style: style_for_rings(TINY_HULL_RINGS),
        trace_radius: 0.0,
        trace_side: TraceSide::Inside,
        draw_radius: 0.0,
        ensure_capture: false,
    }]
}

/// Vertically mirrors a `kite_ring` about its own apex (`ring[0]`, always
/// the shape's local origin) — flips which way the body bulges without
/// moving the apex, so two kites can be placed apex-to-apex (see
/// `crowding_hulls`).
fn mirror_kite_ring_ns(ring: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let apex_y = ring[0][1];
    ring.iter().map(|&[x, y]| [x, 2.0 * apex_y - y]).collect()
}

/// Crowding mode's two hulls: identical `CROWDING_APEX_DEG` kites,
/// `CROWDING_GAP_M` apart along the north-south axis with their apexes
/// facing each other (one mirrored via `mirror_kite_ring_ns`, one plain) —
/// each apex is provably the nearest point between the two rings, since
/// every other vertex sits strictly further from the gap on its own side.
/// Both use the level-pen policy (`trace_radius == draw_radius`,
/// `TraceSide::Inside`, `ensure_capture` on): without the fence clip the
/// self-clamp bloat (see `CROWDING_PEN_M`) would push the two boundaries
/// across the gap; with it they show two clean parallel lines and both
/// hulls still come out captured.
fn crowding_hulls(centre: DVec2, world_per_m: f64) -> Vec<Hull> {
    let half_gap = CROWDING_GAP_M / 2.0;
    let pen = CROWDING_PEN_M * world_per_m;
    let ring_a = mirror_kite_ring_ns(&kite_ring(
        centre,
        world_per_m,
        DVec2::new(0.0, -half_gap),
        CROWDING_APEX_DEG,
        CROWDING_ARM_M,
        CROWDING_BULGE_M,
    ));
    let ring_b = kite_ring(
        centre,
        world_per_m,
        DVec2::new(0.0, half_gap),
        CROWDING_APEX_DEG,
        CROWDING_ARM_M,
        CROWDING_BULGE_M,
    );
    [ring_a, ring_b]
        .into_iter()
        .map(|ring| Hull {
            ring,
            rings: CROWDING_RINGS,
            style: style_for_rings(CROWDING_RINGS),
            trace_radius: pen,
            trace_side: TraceSide::Inside,
            draw_radius: pen,
            ensure_capture: true,
        })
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
    fn mode_cycles_off_regular_sliver_pair_gallery_rounded_sharp_lobe_tiny_floor_crowding_off() {
        assert_eq!(Mode::Off.next(), Mode::Regular);
        assert_eq!(Mode::Regular.next(), Mode::Sliver);
        assert_eq!(Mode::Sliver.next(), Mode::OverlappingPair);
        assert_eq!(Mode::OverlappingPair.next(), Mode::Gallery);
        assert_eq!(Mode::Gallery.next(), Mode::Rounded);
        assert_eq!(Mode::Rounded.next(), Mode::SharpLobe);
        assert_eq!(Mode::SharpLobe.next(), Mode::TinyFloor);
        assert_eq!(Mode::TinyFloor.next(), Mode::Crowding);
        assert_eq!(Mode::Crowding.next(), Mode::Off);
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

    #[test]
    fn gallery_hulls_selects_every_style_entry_in_ascending_order() {
        let camera = test_camera();
        let centre = camera.pose().centre;
        let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));
        let hulls = gallery_hulls(centre, world_per_m);

        assert_eq!(hulls.len(), RAMP_ENTRIES);
        for (i, hull) in hulls.iter().enumerate() {
            assert_eq!(hull.style, i as u8);
        }
    }

    #[test]
    fn rounded_hulls_are_a_circle_a_capsule_and_the_trace_draw_trio() {
        let camera = test_camera();
        let centre = camera.pose().centre;
        let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));
        let hulls = rounded_hulls(centre, world_per_m);

        assert_eq!(hulls.len(), 5);
        assert_eq!(hulls[0].ring.len(), 1, "circle: K = 1");
        assert_eq!(hulls[1].ring.len(), 2, "capsule: K = 2");
        let trio_radius_m = ROUNDED_TRIO_RADIUS_M * world_per_m;
        for hull in &hulls[2..] {
            assert_eq!(hull.ring.len(), REGULAR_POINTS, "trio: same polygon");
            assert_eq!(hull.draw_radius, trio_radius_m);
            assert_eq!(hull.trace_side, TraceSide::Inside);
        }
        assert_eq!(hulls[2].trace_radius, trio_radius_m, "old inside");
        assert_eq!(hulls[3].trace_radius, trio_radius_m * 0.5, "old centre");
        assert_eq!(hulls[4].trace_radius, 0.0, "old outside");
    }

    #[test]
    fn kite_ring_has_four_points_apex_at_the_offset() {
        let camera = test_camera();
        let centre = camera.pose().centre;
        let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));
        let offset_m = DVec2::new(100.0, 0.0);
        let ring = kite_ring(centre, world_per_m, offset_m, 20.0, 120.0, 50.0);

        assert_eq!(ring.len(), 4);
        let expected_apex = [
            centre.x + offset_m.x * world_per_m,
            centre.y - offset_m.y * world_per_m,
        ];
        assert!((ring[0][0] - expected_apex[0]).abs() < 1e-15);
        assert!((ring[0][1] - expected_apex[1]).abs() < 1e-15);
    }

    #[test]
    fn sharp_lobe_hulls_has_five_kites_with_the_expected_dial_combos() {
        let camera = test_camera();
        let centre = camera.pose().centre;
        let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));
        let hulls = sharp_lobe_hulls(centre, world_per_m);

        assert_eq!(hulls.len(), 5);
        for hull in &hulls {
            assert_eq!(hull.ring.len(), 4, "every entry is a 4-point kite");
            assert_eq!(hull.trace_side, TraceSide::Inside);
        }

        let trace_m = SHARP_LOBE_TRACE_M * world_per_m;
        assert_eq!(hulls[0].trace_radius, trace_m);
        assert!(!hulls[0].ensure_capture);
        assert_eq!(hulls[0].draw_radius, SHARP_LOBE_DRAW_BELOW_M * world_per_m);
        assert!(!hulls[1].ensure_capture);
        assert_eq!(hulls[1].draw_radius, SHARP_LOBE_DRAW_ABOVE_M * world_per_m);
        assert!(hulls[2].ensure_capture);
        assert_eq!(hulls[2].draw_radius, SHARP_LOBE_DRAW_BELOW_M * world_per_m);
        assert!(hulls[3].ensure_capture);
        assert_eq!(hulls[3].draw_radius, SHARP_LOBE_DRAW_ABOVE_M * world_per_m);

        // Long-thin lobe: its own sharper apex/trace/draw, ensure_capture on.
        assert!(hulls[4].ensure_capture);
        assert_eq!(hulls[4].trace_radius, LONG_LOBE_TRACE_M * world_per_m);
        assert_eq!(hulls[4].draw_radius, LONG_LOBE_DRAW_M * world_per_m);
    }

    #[test]
    fn tiny_floor_hulls_is_one_small_k_gte_3_polygon() {
        let camera = test_camera();
        let centre = camera.pose().centre;
        let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));
        let hulls = tiny_floor_hulls(centre, world_per_m);

        assert_eq!(hulls.len(), 1);
        assert_eq!(
            hulls[0].ring.len(),
            REGULAR_POINTS,
            "K >= 3: a rounded polygon, not a point/capsule skeleton"
        );
        assert_eq!(hulls[0].draw_radius, 0.0);
        assert_eq!(hulls[0].trace_radius, 0.0);
    }

    #[test]
    fn capture_overlay_off_mode_clears_and_returns_an_empty_suffix() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let suffix = apply_hulls_with_capture_overlay(&mut engine, Vec::new(), Mode::Off, 1.0);
        assert_eq!(suffix, "");
        assert!(engine.hull_captures().is_empty());
    }

    #[test]
    fn capture_overlay_reports_the_missed_and_ensure_captured_kites_correctly() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let camera = test_camera();
        let centre = camera.pose().centre;
        let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));
        let hulls = sharp_lobe_hulls(centre, world_per_m);

        let suffix =
            apply_hulls_with_capture_overlay(&mut engine, hulls, Mode::SharpLobe, world_per_m);

        // The re-apply (uncaptured hulls get WARNING_INDEX) must leave the
        // capture diagnostics themselves unchanged -- same geometry/dials.
        let captures = engine.hull_captures();
        assert_eq!(captures.len(), 5);
        assert!(
            !captures[0].captured,
            "ensure_capture off, draw < trace, sharp apex: must miss"
        );
        assert!(
            captures[2].captured,
            "ensure_capture on: must always capture"
        );
        assert!(captures[4].captured, "long-thin lobe: ensure_capture on");

        let summary = engine.hull_capture_summary();
        assert!(summary.captured < summary.total, "at least one miss");
        assert!(suffix.contains("SharpLobe"));
        assert!(suffix.contains(&format!("{}/{}", summary.captured, summary.total)));
    }

    #[test]
    fn capture_overlay_tiny_floor_hull_is_trivially_captured() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let camera = test_camera();
        let centre = camera.pose().centre;
        let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));
        let hulls = tiny_floor_hulls(centre, world_per_m);

        let suffix =
            apply_hulls_with_capture_overlay(&mut engine, hulls, Mode::TinyFloor, world_per_m);

        assert!(suffix.contains("1/1"));
        assert!(engine.hull_captures()[0].captured);
    }

    /// Smallest distance between any vertex of `a` and any vertex of `b` —
    /// equals the true ring-to-ring (edge-inclusive) distance for
    /// `crowding_hulls`'s two rings specifically: every vertex of one ring
    /// sits on its own side of the gap, so no edge ever interpolates closer
    /// than its own ring's nearest vertex.
    fn min_ring_pair_distance(a: &[[f64; 2]], b: &[[f64; 2]]) -> f64 {
        a.iter()
            .flat_map(|&pa| b.iter().map(move |&pb| (pa, pb)))
            .map(|([ax, ay], [bx, by])| ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt())
            .fold(f64::INFINITY, f64::min)
    }

    #[test]
    fn crowding_hulls_is_two_facing_kites_captured_with_the_intended_ring_gap() {
        let camera = test_camera();
        let centre = camera.pose().centre;
        let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));
        let hulls = crowding_hulls(centre, world_per_m);

        assert_eq!(hulls.len(), 2);
        for hull in &hulls {
            assert!(hull.ring.len() >= 3, "K >= 3: kites, not skeleton shapes");
            assert!(hull.ensure_capture);
            assert_eq!(hull.trace_side, TraceSide::Inside);
            assert_eq!(hull.trace_radius, hull.draw_radius, "level pen");
        }

        let gap = min_ring_pair_distance(&hulls[0].ring, &hulls[1].ring);
        let expected = CROWDING_GAP_M * world_per_m;
        assert!(
            (gap - expected).abs() < expected * 1e-9,
            "ring-to-ring gap: got {gap}, expected {expected}"
        );
    }

    #[test]
    fn capture_overlay_crowding_hulls_are_both_captured() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let camera = test_camera();
        let centre = camera.pose().centre;
        let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));
        let hulls = crowding_hulls(centre, world_per_m);

        let suffix =
            apply_hulls_with_capture_overlay(&mut engine, hulls, Mode::Crowding, world_per_m);

        assert!(suffix.contains("2/2"));
        assert!(engine.hull_captures().iter().all(|c| c.captured));
    }
}
