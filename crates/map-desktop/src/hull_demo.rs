//! Harness-only synthetic hulls: a handful of fixed shapes around the camera
//! centre, cycled by the `H` keybind (`app.rs`) via `Engine::set_hulls`
//! directly — no FFI involved, this never crosses the boundary the app does.

use glam::DVec2;

use map_core::camera::{Camera, world_units_per_metre, world_y_to_lat};
use map_core::render::{Engine, Hull};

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
    *mode = mode.next();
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
            style: 0,
        }],
        Mode::Sliver => vec![Hull {
            ring: sliver_ring(centre, world_per_m),
            rings: SLIVER_RINGS,
            style: 0,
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
                style: 0,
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
                style: 1,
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
