//! Location-puck vertex geometry: the dot's ground-plane ring and the
//! heading cone's world-space fan, both anchored at the current location fix
//! and sized to a constant apparent screen size, built in world coordinates
//! and projected through the camera's own transform -- the same pipeline
//! `map_project_points` uses for markers. Building in world space rather
//! than screen space is what turns the dot into an ellipse under pitch and
//! counter-rotates the cone against bearing for free: the camera's own
//! foreshortening and rotation apply to every vertex exactly as they would
//! to any other ground feature.

use glam::DVec2;

use crate::camera::Camera;
use crate::render::LocationPuck;

/// Dot ring segment count: dense enough to read as a circle/ellipse at the
/// on-screen sizes this draws.
pub const DOT_SEGMENTS: usize = 28;

/// Dot's constant apparent screen radius, logical px -- the world radius
/// feeding the ring is re-solved from this at the camera's current scale
/// every call, so the dot never grows or shrinks with zoom, unlike the
/// engine-rendered accuracy circle.
pub const DOT_APPARENT_RADIUS_PX: f64 = 7.0;

/// Cone outer-arc sample count, not counting the anchor vertex.
pub const CONE_ARC_SEGMENTS: usize = 9;

/// Cone vertex count: the anchor plus its outer-arc samples.
pub const CONE_VERTEX_COUNT: usize = CONE_ARC_SEGMENTS + 1;

/// Cone's constant apparent screen length, logical px, same re-solved-per-call
/// treatment as [DOT_APPARENT_RADIUS_PX].
pub const CONE_APPARENT_LENGTH_PX: f64 = 42.0;

/// Cone half-angle, degrees: the arc sweeps `heading_deg` ± this.
pub const CONE_HALF_ANGLE_DEG: f64 = 24.0;

/// `NaN` screen point: every vertex this module returns when there is
/// nothing to draw there -- the same "NaN pair = invisible" convention
/// `map_project_points` uses for a point behind the camera.
const NO_POINT: DVec2 = DVec2::new(f64::NAN, f64::NAN);

/// World-space radius that reads as `apparent_px` screen px at `camera`'s
/// current zoom -- the inverse of the accuracy circle's metres-to-world
/// conversion: a fixed *screen* size rather than a fixed *ground* size.
fn world_radius_for_apparent_px(camera: &Camera, apparent_px: f64) -> f64 {
    apparent_px / camera.scale()
}

/// The dot's `DOT_SEGMENTS` ring points, world-space, centred on `world` at
/// `radius_world`.
fn dot_ring_world(world: DVec2, radius_world: f64) -> [DVec2; DOT_SEGMENTS] {
    std::array::from_fn(|i| {
        let angle = std::f64::consts::TAU * i as f64 / DOT_SEGMENTS as f64;
        world + DVec2::new(angle.cos(), angle.sin()) * radius_world
    })
}

/// The cone's `CONE_VERTEX_COUNT` fan points, world-space: `world` (the
/// anchor) followed by `CONE_ARC_SEGMENTS` points swept from
/// `heading_deg - CONE_HALF_ANGLE_DEG` to `heading_deg + CONE_HALF_ANGLE_DEG`
/// at `length_world`. `heading_deg` is a compass bearing (0 = north,
/// clockwise positive); this engine's world frame has north at -Y (world Y
/// increases south -- see `render::mod`'s module doc), so the direction
/// vector is `(sin, -cos)`, matching every other bearing/heading conversion
/// in this crate.
fn cone_fan_world(world: DVec2, heading_deg: f64, length_world: f64) -> [DVec2; CONE_VERTEX_COUNT] {
    let heading_rad = heading_deg.to_radians();
    let half_rad = CONE_HALF_ANGLE_DEG.to_radians();
    let mut out = [world; CONE_VERTEX_COUNT];
    for i in 0..CONE_ARC_SEGMENTS {
        let t = i as f64 / (CONE_ARC_SEGMENTS - 1) as f64;
        let angle = heading_rad - half_rad + 2.0 * half_rad * t;
        let dir = DVec2::new(angle.sin(), -angle.cos());
        out[i + 1] = world + dir * length_world;
    }
    out
}

/// `points` projected through `camera`, each landing as [NO_POINT] where
/// `Camera::world_to_screen` returns `None` (behind the camera).
fn project<const N: usize>(camera: &Camera, points: [DVec2; N]) -> [DVec2; N] {
    points.map(|p| camera.world_to_screen(p).unwrap_or(NO_POINT))
}

/// This frame's dot vertices, screen-space logical px -- every vertex
/// [NO_POINT] when `location` is `None`.
pub fn dot_vertices(camera: &Camera, location: Option<&LocationPuck>) -> [DVec2; DOT_SEGMENTS] {
    let Some(location) = location else {
        return [NO_POINT; DOT_SEGMENTS];
    };
    let radius_world = world_radius_for_apparent_px(camera, DOT_APPARENT_RADIUS_PX);
    project(camera, dot_ring_world(location.world, radius_world))
}

/// This frame's cone vertices, screen-space logical px -- every vertex
/// [NO_POINT] when `location` is `None` or carries no heading.
pub fn cone_vertices(
    camera: &Camera,
    location: Option<&LocationPuck>,
) -> [DVec2; CONE_VERTEX_COUNT] {
    let Some(location) = location else {
        return [NO_POINT; CONE_VERTEX_COUNT];
    };
    let Some(heading_deg) = location.heading_deg else {
        return [NO_POINT; CONE_VERTEX_COUNT];
    };
    let length_world = world_radius_for_apparent_px(camera, CONE_APPARENT_LENGTH_PX);
    project(
        camera,
        cone_fan_world(location.world, heading_deg as f64, length_world),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{Pose, Viewport};

    fn test_camera(zoom: f64, bearing_deg: f64, pitch_deg: f64) -> Camera {
        Camera::new(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom,
                bearing: bearing_deg.to_radians(),
                pitch: pitch_deg.to_radians(),
            },
            Viewport::new(800.0, 600.0),
        )
    }

    fn location_at(world: DVec2, heading_deg: Option<f32>) -> LocationPuck {
        LocationPuck {
            world,
            radius_world: 0.0, // irrelevant here: puck.rs never reads it
            heading_deg,
        }
    }

    #[test]
    fn no_location_yields_every_point_nan() {
        let camera = test_camera(14.0, 0.0, 0.0);
        for p in dot_vertices(&camera, None) {
            assert!(p.x.is_nan() && p.y.is_nan());
        }
        for p in cone_vertices(&camera, None) {
            assert!(p.x.is_nan() && p.y.is_nan());
        }
    }

    #[test]
    fn a_location_with_no_heading_draws_the_dot_but_not_the_cone() {
        let camera = test_camera(14.0, 0.0, 0.0);
        let location = location_at(DVec2::new(0.5, 0.5), None);

        for p in dot_vertices(&camera, Some(&location)) {
            assert!(p.x.is_finite() && p.y.is_finite());
        }
        for p in cone_vertices(&camera, Some(&location)) {
            assert!(p.x.is_nan() && p.y.is_nan());
        }
    }

    /// The dot's screen "radius": mean distance from `centre` (the anchor's
    /// own projection) to each ring vertex -- exact, not approximate, at
    /// pitch 0, where every vertex foreshortens identically.
    fn mean_radius_px(camera: &Camera, location: &LocationPuck) -> f64 {
        let centre = camera.world_to_screen(location.world).unwrap();
        let ring = dot_vertices(camera, Some(location));
        ring.iter().map(|p| (*p - centre).length()).sum::<f64>() / ring.len() as f64
    }

    #[test]
    fn the_dots_apparent_radius_holds_constant_across_zoom() {
        let location = location_at(DVec2::new(0.5, 0.5), None);
        let low = mean_radius_px(&test_camera(10.0, 0.0, 0.0), &location);
        let high = mean_radius_px(&test_camera(18.0, 0.0, 0.0), &location);

        assert!(
            (low - DOT_APPARENT_RADIUS_PX).abs() < 1e-6,
            "got {low}, want {DOT_APPARENT_RADIUS_PX}"
        );
        assert!(
            (high - DOT_APPARENT_RADIUS_PX).abs() < 1e-6,
            "got {high}, want {DOT_APPARENT_RADIUS_PX}"
        );
    }

    #[test]
    fn the_dot_is_a_true_circle_at_zero_pitch_and_an_ellipse_under_pitch() {
        let location = location_at(DVec2::new(0.5, 0.5), None);
        let camera = test_camera(16.0, 0.0, 0.0);
        let centre = camera.world_to_screen(location.world).unwrap();
        let ring = dot_vertices(&camera, Some(&location));
        let radii: Vec<f64> = ring.iter().map(|p| (*p - centre).length()).collect();
        let (min, max) = (
            radii.iter().cloned().fold(f64::INFINITY, f64::min),
            radii.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        );
        assert!(
            (max - min).abs() < 1e-6,
            "zero pitch must read as a true circle: min {min} max {max}"
        );

        let pitched = test_camera(16.0, 0.0, 55.0);
        let pitched_centre = pitched.world_to_screen(location.world).unwrap();
        let pitched_ring = dot_vertices(&pitched, Some(&location));
        let pitched_radii: Vec<f64> = pitched_ring
            .iter()
            .map(|p| (*p - pitched_centre).length())
            .collect();
        let (pmin, pmax) = (
            pitched_radii.iter().cloned().fold(f64::INFINITY, f64::min),
            pitched_radii
                .iter()
                .cloned()
                .fold(f64::NEG_INFINITY, f64::max),
        );
        assert!(
            pmax - pmin > 1.0,
            "pitch must foreshorten the ring into an ellipse: min {pmin} max {pmax}"
        );
    }

    /// Screen-space direction from the cone's own anchor (vertex 0) to its
    /// centre-of-sweep tip (the middle arc sample) -- the cone's own
    /// "pointing" direction, read off its own vertices rather than assumed.
    fn cone_direction(camera: &Camera, location: &LocationPuck) -> DVec2 {
        let cone = cone_vertices(camera, Some(location));
        let mid = cone[1 + CONE_ARC_SEGMENTS / 2];
        (mid - cone[0]).normalize()
    }

    #[test]
    fn the_cone_counter_rotates_against_bearing_so_it_stays_compass_locked() {
        // A screen-anchored cone (the old, broken shape this rework
        // replaces) would hold its screen angle fixed as bearing changes.
        // Built in world space and projected through the camera like any
        // other ground feature, it instead turns WITH the map by exactly
        // the bearing delta, opposite in sign -- compass bearing turns the
        // camera clockwise, so ground features (this cone included) sweep
        // counterclockwise on screen, the same turn every other
        // ground-anchored feature (tiles, markers) gets for free through
        // this identical pipeline.
        let location = location_at(DVec2::new(0.5, 0.5), Some(90.0)); // heading: due east
        let bearing_delta_deg = 40.0;

        let level = test_camera(15.0, 0.0, 0.0);
        let rotated = test_camera(15.0, bearing_delta_deg, 0.0);

        let dir_level = cone_direction(&level, &location);
        let dir_rotated = cone_direction(&rotated, &location);

        let angle_level = dir_level.y.atan2(dir_level.x);
        let angle_rotated = dir_rotated.y.atan2(dir_rotated.x);
        let screen_rotation_deg = (angle_rotated - angle_level).to_degrees().rem_euclid(360.0);
        let want_deg = (-bearing_delta_deg).rem_euclid(360.0);
        assert!(
            (screen_rotation_deg - want_deg).abs() < 1e-6,
            "got {screen_rotation_deg} degrees of screen rotation, want {want_deg}"
        );
    }

    #[test]
    fn the_cones_apparent_length_holds_constant_across_zoom() {
        let location = location_at(DVec2::new(0.5, 0.5), Some(0.0));
        let anchor_screen = |camera: &Camera| camera.world_to_screen(location.world).unwrap();

        for zoom in [10.0, 18.0] {
            let camera = test_camera(zoom, 0.0, 0.0);
            let cone = cone_vertices(&camera, Some(&location));
            let anchor = anchor_screen(&camera);
            let tip = cone[1 + CONE_ARC_SEGMENTS / 2];
            assert!(
                ((tip - anchor).length() - CONE_APPARENT_LENGTH_PX).abs() < 1e-6,
                "zoom {zoom}: got {}, want {CONE_APPARENT_LENGTH_PX}",
                (tip - anchor).length()
            );
        }
    }
}
