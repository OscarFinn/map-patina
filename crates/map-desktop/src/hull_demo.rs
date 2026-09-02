//! Harness-only synthetic shapes: fixed geometry around the camera centre,
//! cycled by the `H` keybind (`app.rs`) straight through `Engine::set_shapes`,
//! no FFI involved. One mode also pushes the scene to the old hull path,
//! shifted west, so the two can be read side by side.

use glam::DVec2;

use map_core::camera::{Camera, world_units_per_metre, world_y_to_lat};
use map_core::render::{
    Engine, Fill, Hull, HullAlign, HullCurve, HullFit, HullHueDirection, HullStyleEntry, Length,
    Shape, ShapeGeometry, ShapePushStats, Stroke, StrokeAlign, StyleStack,
};

/// Regular-hull mode's ring radius, ground metres (~600m across).
const REGULAR_RADIUS_M: f64 = 300.0;
/// Regular-hull mode's point count: a rounded-ish convex ring.
const REGULAR_POINTS: usize = 10;
/// Regular-hull mode's ring count.
const REGULAR_RINGS: f32 = 2.5;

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

/// Fits mode's shared level brush, ground metres — every hull in the row is
/// stroked at this one dial.
const FITS_BRUSH_M: f64 = 10.0;
/// Fits mode's row spacing (centre-to-centre), ground metres.
const FITS_SPACING_M: f64 = 500.0;
/// Fits mode's ring count — one plain value, since this mode compares corner
/// behaviour, not style.
const FITS_RINGS: f32 = 2.0;
/// Mixed hull's spike apex angle, ground degrees — the sharp corner, where
/// almost nothing fits.
const FITS_MIXED_APEX_DEG: f64 = 10.0;
const FITS_MIXED_ARM_M: f64 = 150.0;
/// Mixed hull's base bulge, ground metres — small relative to the arm, which
/// brings the base's own interior angle out near 160 degrees: the blunt
/// corner on the same ring as the spike.
const FITS_MIXED_BULGE_M: f64 = 2.3;
/// Lobe hull's fat body radius, ground metres — comfortably over the brush.
const FITS_LOBE_BODY_RADIUS_M: f64 = 60.0;
/// Lobe hull's body point count, before the thin lobe replaces the gap.
const FITS_LOBE_BODY_POINTS: usize = 6;
/// Lobe hull's tip radius, ground metres — far enough past the body that the
/// lobe's own half-width runs well under the brush for a good stretch of it.
const FITS_LOBE_TIP_RADIUS_M: f64 = 250.0;
/// Hexagon hull's circumradius, ground metres — equal to its own side
/// length, comfortably over the brush.
const FITS_HEXAGON_RADIUS_M: f64 = 80.0;
/// Sliver hull's kite apex angle, ground degrees — sharp enough that the
/// whole shape collapses under the scene brush.
const FITS_SLIVER_APEX_DEG: f64 = 8.0;
const FITS_SLIVER_ARM_M: f64 = 100.0;
const FITS_SLIVER_BULGE_M: f64 = 15.0;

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
/// Entry index that gets the pow curve instead of linear, so one style shows
/// a non-linear falloff — Regular's own ring count lands here.
const POW_CURVE_ENTRY: usize = 2;
/// Entry index that gets a shortened gradient span instead of the full strip
/// — Gallery's second hull shows the faster fade beside its neighbours.
const SPAN_ENTRY: usize = 1;
/// `SPAN_ENTRY`'s span byte: `102/255` ≈ 0.4 of the strip.
const SPAN_ENTRY_SPAN: u8 = 102;
/// Entry index that gets a non-default hue direction — clockwise instead of
/// shortest-arc, so its mid-ramp colour visibly differs from the others.
const HUE_DIRECTION_ENTRY: usize = 3;
/// Ghost entry's edge RGB, `#RRGGBB` — mid-grey.
const GHOST_EDGE_RGB: &str = "#808080";
/// Ghost entry's edge alpha — reduced master opacity.
const GHOST_EDGE_ALPHA: u8 = 140;

/// Maps a hull's fractional ring count to its demo style-table index: one
/// entry per whole ring, clamped to range — a curve/span variant, not a
/// colour (see `demo_styles`).
fn style_for_rings(rings: f32) -> u8 {
    rings.clamp(0.0, (RAMP_ENTRIES - 1) as f32) as u8
}

/// Parses a `#RRGGBB` string into raw sRGB wire bytes for `set_hull_styles`
/// — the style texture is Srgb, decoded to linear on sample, so no encoding
/// happens here. Panics on anything but 7 chars, a leading `#`, and 6 hex
/// digits: a dev harness, fail loud rather than limp.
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

/// Builds the demo style table: entries 0-7 share one gradient
/// (`GRADIENT_EDGE_HEX` -> `GRADIENT_INTERIOR_HEX`) differing only by
/// curve/span, for Gallery's side-by-side comparison; entry 8 is a ghost
/// grey fading to alpha 0. Installed once per `Off` -> non-`Off` transition.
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
    styles
}

/// Rim stroke width in every demo stack, logical px.
const RIM_STROKE_PX: f32 = 2.0;
/// Ring stroke width, logical px.
const RING_STROKE_PX: f32 = 1.5;
/// Ring stroke alpha, so a ring reads over the gradient without hiding it.
const RING_STROKE_ALPHA: u8 = 180;
/// Ring strokes a demo stack may carry: entry `i` gets `i % (this + 1)`, so
/// the gallery shows none, one and two side by side.
const DEMO_RING_STROKES: usize = 2;
/// How far apart the side-by-side mode pushes the two paths, ground metres —
/// old to the west, new to the east.
const SIDE_BY_SIDE_OFFSET_M: f64 = 400.0;

/// `H` keybind cycle state: off -> regular -> gallery -> fits -> side by
/// side -> off.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Mode {
    #[default]
    Off,
    Regular,
    Gallery,
    Fits,
    SideBySide,
}

impl Mode {
    fn next(self) -> Self {
        match self {
            Mode::Off => Mode::Regular,
            Mode::Regular => Mode::Gallery,
            Mode::Gallery => Mode::Fits,
            Mode::Fits => Mode::SideBySide,
            Mode::SideBySide => Mode::Off,
        }
    }
}

/// The demo style stacks, one per hull style index: entries 0-7 share the
/// gradient the old ramp table uses, differing by curve, span, hue direction
/// and how many ring strokes sit inside the rim; entry 8 is the ghost.
fn demo_stacks() -> Vec<StyleStack> {
    let edge_rgb = parse_hex_rgb(GRADIENT_EDGE_HEX);
    let interior_rgb = parse_hex_rgb(GRADIENT_INTERIOR_HEX);
    let edge = [edge_rgb[0], edge_rgb[1], edge_rgb[2], 255];
    let interior = [
        interior_rgb[0],
        interior_rgb[1],
        interior_rgb[2],
        INTERIOR_ALPHA,
    ];

    let mut stacks: Vec<StyleStack> = (0..RAMP_ENTRIES)
        .map(|i| {
            let rings = i % (DEMO_RING_STROKES + 1);
            let mut strokes = vec![Stroke {
                offset: 0.0,
                width: Length::Px(RIM_STROKE_PX),
                rgba: edge,
                align: StrokeAlign::Inside,
            }];
            for ring in 1..=rings {
                strokes.push(Stroke {
                    offset: ring as f32 / (rings + 1) as f32,
                    width: Length::Px(RING_STROKE_PX),
                    rgba: [
                        interior_rgb[0],
                        interior_rgb[1],
                        interior_rgb[2],
                        RING_STROKE_ALPHA,
                    ],
                    align: StrokeAlign::Centre,
                });
            }
            StyleStack {
                fills: vec![Fill::Gradient {
                    edge,
                    interior,
                    curve: if i == POW_CURVE_ENTRY {
                        HullCurve::Pow
                    } else {
                        HullCurve::Linear
                    },
                    span: if i == SPAN_ENTRY { SPAN_ENTRY_SPAN } else { 0 },
                    hue: if i == HUE_DIRECTION_ENTRY {
                        HullHueDirection::Clockwise
                    } else {
                        HullHueDirection::Shortest
                    },
                }],
                strokes,
            }
        })
        .collect();

    let ghost_rgb = parse_hex_rgb(GHOST_EDGE_RGB);
    stacks.push(StyleStack {
        fills: vec![Fill::Gradient {
            edge: [ghost_rgb[0], ghost_rgb[1], ghost_rgb[2], GHOST_EDGE_ALPHA],
            interior: [ghost_rgb[0], ghost_rgb[1], ghost_rgb[2], 0],
            curve: HullCurve::Linear,
            span: 0,
            hue: HullHueDirection::Shortest,
        }],
        strokes: Vec::new(),
    });
    stacks
}

/// One demo hull as a shape: the same geometry dials, its style index
/// pointing at `demo_stacks`, drawn at full opacity.
fn shape_of(hull: &Hull) -> Shape {
    Shape {
        geometry: ShapeGeometry {
            ring: hull.ring.clone(),
            brush: hull.brush,
            align: hull.align,
            fit: hull.fit,
            spread: hull.spread,
        },
        style: hull.style as u32,
        opacity: 1.0,
    }
}

/// Every ring point moved `east_m` metres east.
fn shifted(hulls: &[Hull], east_m: f64, world_per_m: f64) -> Vec<Hull> {
    let dx = east_m * world_per_m;
    hulls
        .iter()
        .map(|hull| Hull {
            ring: hull.ring.iter().map(|&[x, y]| [x + dx, y]).collect(),
            ..hull.clone()
        })
        .collect()
}

/// Pushes `hulls` down whichever paths `mode` asks for: the shape path alone
/// everywhere but `SideBySide`, which puts the old hull path west of it.
/// Logs what the push cost — once here, never per frame.
pub fn apply(engine: &mut Engine, mode: Mode, hulls: &[Hull], camera: &Camera) {
    let world_per_m = world_units_per_metre(world_y_to_lat(camera.pose().centre.y));
    let (old, new) = match mode {
        Mode::Off => (Vec::new(), Vec::new()),
        Mode::SideBySide => (
            shifted(hulls, -SIDE_BY_SIDE_OFFSET_M, world_per_m),
            shifted(hulls, SIDE_BY_SIDE_OFFSET_M, world_per_m),
        ),
        _ => (Vec::new(), hulls.to_vec()),
    };

    engine.set_hulls(&old);
    let shapes: Vec<Shape> = new.iter().map(shape_of).collect();
    log_push(&engine.set_shapes(&shapes, &demo_stacks()));
}

/// One line per push: what was built, what it is holding, what it draws.
pub(crate) fn log_push(stats: &ShapePushStats) {
    log::info!(
        "shape push: {} shapes ({} arrivals in {:?}, worst {:?}), {} instances, \
         {} unplaced, {} unstyled | atlas {} regions {}/{} texels, {} bytes up, \
         {} arcs {} child blocks | rows {} baked in {:?}, {} live, {} strokes ({} dropped)",
        stats.shapes,
        stats.arrivals,
        stats.build_total,
        stats.build_max,
        stats.instances,
        stats.unplaced,
        stats.unstyled,
        stats.atlas.regions,
        stats.atlas.slot_texels,
        stats.atlas.capacity_texels,
        stats.upload_bytes,
        stats.arcs,
        stats.child_blocks,
        stats.rows_baked,
        stats.row_bake,
        stats.rows_in_use,
        stats.strokes,
        stats.strokes_dropped,
    );
}

/// One hull from its ring/rings/style plus the brush/align dials — this
/// demo's scenes never touch spread/fit beyond the plain values every hull
/// here uses.
fn dial_hull(ring: Vec<[f64; 2]>, rings: f32, style: u8, brush: f64, align: HullAlign) -> Hull {
    Hull {
        ring,
        rings,
        style,
        brush,
        align,
        fit: HullFit::Adjusting,
        spread: 1.0,
    }
}

/// Advances `mode` and applies the corresponding scene to `engine` — off
/// clears, every other mode rebuilds fresh centred on `camera`'s current
/// pose (so panning first recentres it). Returns the window-title suffix
/// `app.rs` appends after `Patina Map` (empty for `Off`) and the scene as
/// built, which the dial keys re-apply their overrides over.
pub fn cycle(mode: &mut Mode, engine: &mut Engine, camera: &Camera) -> (String, Vec<Hull>) {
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
        // Bare ring: no brush. Align is moot at brush 0 (inside/centre agree).
        Mode::Regular | Mode::SideBySide => vec![dial_hull(
            regular_ring(
                centre,
                world_per_m,
                DVec2::ZERO,
                REGULAR_RADIUS_M,
                REGULAR_POINTS,
            ),
            REGULAR_RINGS,
            style_for_rings(REGULAR_RINGS),
            0.0,
            HullAlign::Inside,
        )],
        Mode::Gallery => gallery_hulls(centre, world_per_m),
        Mode::Fits => fits_hulls(centre, world_per_m),
    };

    apply(engine, *mode, &hulls, camera);
    let suffix = match *mode {
        Mode::Off => String::new(),
        _ => format!(" — H:{mode:?}"),
    };
    (suffix, hulls)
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
            // Bare ring: no brush, same as Regular mode.
            dial_hull(
                regular_ring(
                    centre,
                    world_per_m,
                    offset_m,
                    GALLERY_RADIUS_M,
                    REGULAR_POINTS,
                ),
                rings,
                style_for_rings(rings),
                0.0,
                HullAlign::Inside,
            )
        })
        .collect()
}

/// A convex kite ring (4 vertices): an `apex_deg`-angle sharp corner at
/// `offset_m`, `arm_len_m`-long edges out to the wing vertices,
/// `base_bulge_m` further to the opposite vertex. Apex points south (screen
/// up) from `offset_m`.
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

/// A convex ring around a `FITS_LOBE_BODY_RADIUS_M` body: the north gap is
/// replaced by tangent points and a tip at `FITS_LOBE_TIP_RADIUS_M` — the
/// exact convex hull of a circle and an external point, not a pulled-out
/// vertex, which loses convexity once the tip is far enough out.
fn fits_lobe_ring(centre: DVec2, world_per_m: f64, offset_m: DVec2) -> Vec<[f64; 2]> {
    let (body_r, tip_r) = (FITS_LOBE_BODY_RADIUS_M, FITS_LOBE_TIP_RADIUS_M);
    let spike_dir = std::f64::consts::FRAC_PI_2; // local north
    let half_gap = (body_r / tip_r).acos(); // tangent half-angle from spike_dir
    let (t1, t2) = (spike_dir - half_gap, spike_dir + half_gap);
    let span = (t1 + std::f64::consts::TAU) - t2;

    let mut local_m: Vec<(f64, f64)> = vec![(body_r * t2.cos(), body_r * t2.sin())];
    for i in 1..FITS_LOBE_BODY_POINTS {
        let angle = t2 + span * (i as f64) / (FITS_LOBE_BODY_POINTS as f64);
        local_m.push((body_r * angle.cos(), body_r * angle.sin()));
    }
    local_m.push((body_r * t1.cos(), body_r * t1.sin()));
    local_m.push((tip_r * spike_dir.cos(), tip_r * spike_dir.sin()));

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

/// Fits mode's four hulls in a row, all at the shared level brush
/// (`FITS_BRUSH_M`): MIXED (a spike and a blunt corner on one ring), LOBE (a
/// fat body with one thin protruding lobe), HEXAGON (nothing pinches
/// anywhere), SLIVER (a long thin kite, squashed flat at this brush).
fn fits_hulls(centre: DVec2, world_per_m: f64) -> Vec<Hull> {
    let row_x = |slot: f64| DVec2::new(slot * FITS_SPACING_M, 0.0);
    // The row's shared brush radius: inside align puts the trace offset at
    // the same value, `brush` — the level look every shape here compares
    // corner behaviour under.
    let brush = FITS_BRUSH_M * world_per_m;

    let level = |ring: Vec<[f64; 2]>| {
        dial_hull(
            ring,
            FITS_RINGS,
            style_for_rings(FITS_RINGS),
            brush,
            HullAlign::Inside,
        )
    };

    vec![
        level(kite_ring(
            centre,
            world_per_m,
            row_x(-1.5),
            FITS_MIXED_APEX_DEG,
            FITS_MIXED_ARM_M,
            FITS_MIXED_BULGE_M,
        )),
        level(fits_lobe_ring(centre, world_per_m, row_x(-0.5))),
        level(regular_ring(
            centre,
            world_per_m,
            row_x(0.5),
            FITS_HEXAGON_RADIUS_M,
            6,
        )),
        level(kite_ring(
            centre,
            world_per_m,
            row_x(1.5),
            FITS_SLIVER_APEX_DEG,
            FITS_SLIVER_ARM_M,
            FITS_SLIVER_BULGE_M,
        )),
    ]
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

    /// `ring`'s own interior angle at vertex `i`, degrees — the test's own
    /// geometry, independent of any hull-path machinery.
    fn interior_angle_at(ring: &[[f64; 2]], i: usize) -> f64 {
        let n = ring.len();
        let pt = |p: [f64; 2]| DVec2::new(p[0], p[1]);
        let v = pt(ring[i]);
        let prev = (pt(ring[(i + n - 1) % n]) - v).normalize();
        let next = (pt(ring[(i + 1) % n]) - v).normalize();
        prev.dot(next).clamp(-1.0, 1.0).acos().to_degrees()
    }

    /// Whether `ring` turns the same way at every vertex — convex whatever
    /// its winding.
    fn is_convex(ring: &[[f64; 2]]) -> bool {
        let n = ring.len();
        let pt = |p: [f64; 2]| DVec2::new(p[0], p[1]);
        let cross = |i: usize| {
            let (a, b, c) = (pt(ring[i]), pt(ring[(i + 1) % n]), pt(ring[(i + 2) % n]));
            (b - a).perp_dot(c - b)
        };
        let signs: Vec<f64> = (0..n).map(cross).collect();
        signs.iter().all(|&s| s >= 0.0) || signs.iter().all(|&s| s <= 0.0)
    }

    #[test]
    fn mode_cycles_off_regular_gallery_fits_side_by_side_off() {
        assert_eq!(Mode::Off.next(), Mode::Regular);
        assert_eq!(Mode::Regular.next(), Mode::Gallery);
        assert_eq!(Mode::Gallery.next(), Mode::Fits);
        assert_eq!(Mode::Fits.next(), Mode::SideBySide);
        assert_eq!(Mode::SideBySide.next(), Mode::Off);
    }

    #[test]
    fn every_demo_hull_style_has_a_stack_and_a_rim_stroke() {
        let stacks = demo_stacks();
        assert_eq!(stacks.len(), RAMP_ENTRIES + 1, "the ghost rides along");
        for (i, stack) in stacks.iter().enumerate().take(RAMP_ENTRIES) {
            assert_eq!(stack.fills.len(), 1, "one gradient per entry");
            assert_eq!(
                stack.strokes.len(),
                1 + i % (DEMO_RING_STROKES + 1),
                "a rim stroke plus this entry's rings"
            );
            assert_eq!(stack.strokes[0].offset, 0.0, "the rim stroke sits on it");
            for ring in &stack.strokes[1..] {
                assert!(ring.offset > 0.0 && ring.offset < 1.0, "rings sit inside");
            }
        }

        let camera = test_camera();
        let centre = camera.pose().centre;
        let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));
        for hull in gallery_hulls(centre, world_per_m) {
            assert!(
                (hull.style as usize) < stacks.len(),
                "gallery style {} has no stack",
                hull.style
            );
        }
    }

    #[test]
    fn side_by_side_moves_the_two_paths_apart_without_reshaping_either() {
        let camera = test_camera();
        let centre = camera.pose().centre;
        let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));
        let hulls = vec![dial_hull(
            regular_ring(
                centre,
                world_per_m,
                DVec2::ZERO,
                REGULAR_RADIUS_M,
                REGULAR_POINTS,
            ),
            REGULAR_RINGS,
            style_for_rings(REGULAR_RINGS),
            0.0,
            HullAlign::Inside,
        )];

        let west = shifted(&hulls, -SIDE_BY_SIDE_OFFSET_M, world_per_m);
        let east = shifted(&hulls, SIDE_BY_SIDE_OFFSET_M, world_per_m);
        let gap = 2.0 * SIDE_BY_SIDE_OFFSET_M * world_per_m;
        for ((old, new), source) in west.iter().zip(&east).zip(&hulls) {
            for ((a, b), c) in old.ring.iter().zip(&new.ring).zip(&source.ring) {
                assert!((b[0] - a[0] - gap).abs() < 1e-15, "the shift is even");
                assert_eq!((a[1], b[1]), (c[1], c[1]), "nothing moves north");
            }
            assert_eq!(old.brush, source.brush, "the dials ride along untouched");
        }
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
    fn fits_hulls_is_four_shapes_at_the_shared_level_brush() {
        let camera = test_camera();
        let centre = camera.pose().centre;
        let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));
        let hulls = fits_hulls(centre, world_per_m);

        assert_eq!(hulls.len(), 4);
        let brush = FITS_BRUSH_M * world_per_m;
        for hull in &hulls {
            assert_eq!(hull.brush, brush, "level brush");
            assert_eq!(hull.align, HullAlign::Inside);
        }
    }

    #[test]
    fn fits_mixed_ring_is_convex_with_a_spike_and_a_blunt_corner() {
        let camera = test_camera();
        let centre = camera.pose().centre;
        let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));
        let ring = kite_ring(
            centre,
            world_per_m,
            DVec2::ZERO,
            FITS_MIXED_APEX_DEG,
            FITS_MIXED_ARM_M,
            FITS_MIXED_BULGE_M,
        );

        assert!(is_convex(&ring), "the mixed polygon must be convex");
        let apex_angle = interior_angle_at(&ring, 0);
        let base_angle = interior_angle_at(&ring, 2);
        assert!(
            (apex_angle - FITS_MIXED_APEX_DEG).abs() < 1.0,
            "apex angle {apex_angle}, want ~{FITS_MIXED_APEX_DEG}"
        );
        assert!(
            (base_angle - 160.0).abs() < 1.0,
            "base angle {base_angle}, want ~160"
        );
    }

    #[test]
    fn fits_lobe_ring_is_convex_with_a_half_width_well_under_the_brush() {
        let camera = test_camera();
        let centre = camera.pose().centre;
        let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));
        let ring = fits_lobe_ring(centre, world_per_m, DVec2::ZERO);

        assert!(is_convex(&ring), "the lobe ring must be convex");
        let tip = ring.len() - 1;
        let half = (interior_angle_at(&ring, tip) / 2.0).to_radians();
        let half_width_at_brush_depth = FITS_BRUSH_M * half.sin();
        assert!(
            half_width_at_brush_depth < 0.5 * FITS_BRUSH_M,
            "half-width {half_width_at_brush_depth}m at one brush depth, want well under \
             {FITS_BRUSH_M}m"
        );
    }

    #[test]
    fn fits_hexagon_ring_has_an_inradius_over_the_brush() {
        let camera = test_camera();
        let centre = camera.pose().centre;
        let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));
        let ring = regular_ring(centre, world_per_m, DVec2::ZERO, FITS_HEXAGON_RADIUS_M, 6);

        // A regular hexagon's inradius is its circumradius * cos(30deg).
        let inradius_m = FITS_HEXAGON_RADIUS_M * (std::f64::consts::PI / 6.0).cos();
        assert!(
            inradius_m > FITS_BRUSH_M,
            "inradius {inradius_m}m must clear the brush {FITS_BRUSH_M}m"
        );
        assert_eq!(ring.len(), 6);
    }

    #[test]
    fn fits_sliver_ring_collapses_under_the_scene_brush() {
        // Inradius from apex/arm/bulge alone, this test's own geometry.
        let half = (FITS_SLIVER_APEX_DEG / 2.0).to_radians();
        let wing = DVec2::new(
            FITS_SLIVER_ARM_M * half.sin(),
            FITS_SLIVER_ARM_M * half.cos(),
        );
        let base_y = wing.y + FITS_SLIVER_BULGE_M;
        let base_rate = wing.x / DVec2::new(-wing.x, FITS_SLIVER_BULGE_M).length();
        let junction_y = base_rate * base_y / (half.sin() + base_rate);
        let inradius_m = junction_y * half.sin();
        assert!(
            inradius_m < FITS_BRUSH_M,
            "inradius {inradius_m}m must sit under the brush {FITS_BRUSH_M}m"
        );
    }
}
