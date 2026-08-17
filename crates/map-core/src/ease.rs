//! Per-axis eased camera moves: centre, zoom, bearing, pitch, each started,
//! retargeted, and cancelled independently -- ticked by the harness like
//! `inertia`. Clock-free: `dt` is caller-supplied seconds.

use std::f64::consts::{PI, TAU};
use std::ops::{Add, Mul, Sub};

use glam::DVec2;

use crate::camera::{Camera, Pose};

/// Ease-in-out cubic, `t` in `[0, 1]` -> eased progress in `[0, 1]`. Shared
/// curve for every track. Placeholder -- tuned on feel later.
fn ease_in_out_cubic(t: f64) -> f64 {
    if t < 0.5 {
        4.0 * t * t * t
    } else {
        1.0 - (-2.0 * t + 2.0).powi(3) / 2.0
    }
}

/// Derivative of `ease_in_out_cubic`, `t` in `[0, 1]`.
fn ease_in_out_cubic_prime(t: f64) -> f64 {
    if t < 0.5 {
        12.0 * t * t
    } else {
        3.0 * (2.0 - 2.0 * t).powi(2)
    }
}

/// Momentum fade for a retargeted track's carried velocity `v0`: `g(0) = 0`,
/// `g'(0) = 1`, `g(1) = 0`, `g'(1) = 0` -- leaves at exactly `v0`, dies with
/// zero slope at landing. Decays as `(1-t)^3`, at least as fast as the base
/// curve's own closing gap, so an ordinary retarget cannot cross its target
/// -- though momentum large relative to a tiny move still can, undamped.
fn momentum(t: f64) -> f64 {
    t * (1.0 - t).powi(3)
}

/// Derivative of `momentum`.
fn momentum_prime(t: f64) -> f64 {
    (1.0 - t).powi(2) * (1.0 - 4.0 * t)
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Wraps an angle delta to `[-PI, PI)` -- shortest-arc signed difference.
fn wrap_angle(delta: f64) -> f64 {
    (delta + PI).rem_euclid(TAU) - PI
}

/// One eased track's state: `from` -> `target` over `duration` seconds,
/// carrying `v0` -- the velocity the track it replaced was moving at, zero
/// for a fresh move. `Copy` so ticking can read it out of its `Option` slot,
/// advance the copy, and write it back -- no borrow held on the owning
/// `CameraAnimator` field.
#[derive(Clone, Copy)]
struct Track<T: Copy> {
    from: T,
    target: T,
    elapsed: f64,
    duration: f64,
    v0: T,
}

impl<T: Copy> Track<T> {
    fn new(from: T, target: T, duration: f64, v0: T) -> Self {
        Track {
            from,
            target,
            elapsed: 0.0,
            duration,
            v0,
        }
    }

    /// Advances by `dt`; returns this tick's raw normalized progress
    /// (`elapsed / duration`, clamped to `1.0`) and whether the track just
    /// landed. Non-positive duration lands on the first call.
    fn advance(&mut self, dt: f64) -> (f64, bool) {
        self.elapsed += dt;
        if self.duration <= 0.0 || self.elapsed >= self.duration {
            (1.0, true)
        } else {
            (self.elapsed / self.duration, false)
        }
    }
}

impl<T> Track<T>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T> + Mul<f64, Output = T>,
{
    /// Analytic velocity at the track's current elapsed time: the base
    /// curve's own slope plus the carried momentum term's, so a track that
    /// already carries momentum folds it into the result. Zero for a
    /// non-positive duration, which has no rate to carry forward.
    fn velocity(&self) -> T {
        if self.duration <= 0.0 {
            return T::default();
        }
        let t = (self.elapsed / self.duration).min(1.0);
        (self.target - self.from) * (ease_in_out_cubic_prime(t) / self.duration)
            + self.v0 * momentum_prime(t)
    }
}

/// Per-axis targets for `CameraAnimator::ease`. `None` leaves that track
/// alone -- an in-flight track it doesn't name keeps animating untouched.
#[derive(Default)]
pub struct EaseTargets {
    pub centre: Option<DVec2>,
    pub zoom: Option<f64>,
    pub bearing: Option<f64>,
    pub pitch: Option<f64>,
}

/// Four independent eased camera tracks -- centre (world-space line), zoom,
/// bearing (shortest arc), pitch -- each started, retargeted, and cancelled
/// on its own.
pub struct CameraAnimator {
    centre: Option<Track<DVec2>>,
    zoom: Option<Track<f64>>,
    bearing: Option<Track<f64>>,
    pitch: Option<Track<f64>>,
}

impl CameraAnimator {
    pub fn new() -> Self {
        CameraAnimator {
            centre: None,
            zoom: None,
            bearing: None,
            pitch: None,
        }
    }

    /// Starts (or retargets) every fed track, from `camera`'s live value to
    /// its clamped target, over `duration_s`. A track already animating
    /// restarts from the camera's current value but carries that track's
    /// velocity forward as the new track's `v0` (see `Track::velocity`), so
    /// the new curve leaves at the rate the outgoing one was moving rather
    /// than snapping to rest. A fresh track starts at `v0` zero.
    ///
    /// Targets are clamped through `Camera::set_pose`'s own zoom/pitch rules
    /// on a scratch copy, so mid-flight values never leave range. Bearing
    /// takes the shortest arc: the stored target is `from + wrapped_delta`,
    /// which may land outside `[0, TAU)` -- consistent with the camera's own
    /// unnormalised accumulation (`rotate_by`).
    pub fn ease(&mut self, camera: &Camera, targets: EaseTargets, duration_s: f64) {
        let current = camera.pose();

        let mut probe = *camera;
        probe.set_pose(Pose {
            centre: targets.centre.unwrap_or(current.centre),
            zoom: targets.zoom.unwrap_or(current.zoom),
            bearing: targets.bearing.unwrap_or(current.bearing),
            pitch: targets.pitch.unwrap_or(current.pitch),
        });
        let clamped = probe.pose();

        if targets.centre.is_some() {
            let v0 = self.centre.map_or(DVec2::ZERO, |track| track.velocity());
            self.centre = Some(Track::new(current.centre, clamped.centre, duration_s, v0));
        }
        if targets.zoom.is_some() {
            let v0 = self.zoom.map_or(0.0, |track| track.velocity());
            self.zoom = Some(Track::new(current.zoom, clamped.zoom, duration_s, v0));
        }
        if targets.bearing.is_some() {
            let delta = wrap_angle(clamped.bearing - current.bearing);
            let v0 = self.bearing.map_or(0.0, |track| track.velocity());
            self.bearing = Some(Track::new(
                current.bearing,
                current.bearing + delta,
                duration_s,
                v0,
            ));
        }
        if targets.pitch.is_some() {
            let v0 = self.pitch.map_or(0.0, |track| track.velocity());
            self.pitch = Some(Track::new(current.pitch, clamped.pitch, duration_s, v0));
        }
    }

    /// Advances every live track by `dt` seconds, writing the composed pose
    /// through `Camera::set_pose`. Returns whether any track is still live.
    /// A landed track writes exactly its target and clears.
    pub fn tick(&mut self, camera: &mut Camera, dt: f64) -> bool {
        let mut pose = camera.pose();
        let mut touched = false;
        let mut active = false;

        if let Some(mut track) = self.centre {
            touched = true;
            let (t, landed) = track.advance(dt);
            pose.centre = if landed {
                track.target
            } else {
                track.from.lerp(track.target, ease_in_out_cubic(t))
                    + track.v0 * (track.duration * momentum(t))
            };
            self.centre = if landed { None } else { Some(track) };
            active |= !landed;
        }
        if let Some(mut track) = self.zoom {
            touched = true;
            let (t, landed) = track.advance(dt);
            pose.zoom = if landed {
                track.target
            } else {
                lerp(track.from, track.target, ease_in_out_cubic(t))
                    + track.v0 * (track.duration * momentum(t))
            };
            self.zoom = if landed { None } else { Some(track) };
            active |= !landed;
        }
        if let Some(mut track) = self.bearing {
            touched = true;
            let (t, landed) = track.advance(dt);
            pose.bearing = if landed {
                track.target
            } else {
                lerp(track.from, track.target, ease_in_out_cubic(t))
                    + track.v0 * (track.duration * momentum(t))
            };
            self.bearing = if landed { None } else { Some(track) };
            active |= !landed;
        }
        if let Some(mut track) = self.pitch {
            touched = true;
            let (t, landed) = track.advance(dt);
            pose.pitch = if landed {
                track.target
            } else {
                lerp(track.from, track.target, ease_in_out_cubic(t))
                    + track.v0 * (track.duration * momentum(t))
            };
            self.pitch = if landed { None } else { Some(track) };
            active |= !landed;
        }

        if touched {
            camera.set_pose(pose);
        }
        active
    }

    /// Stops the centre track only, leaving zoom/bearing/pitch untouched.
    pub fn cancel_centre(&mut self) {
        self.centre = None;
    }

    /// Stops the zoom track only, leaving centre/bearing/pitch untouched.
    pub fn cancel_zoom(&mut self) {
        self.zoom = None;
    }

    /// Stops the bearing track only, leaving centre/zoom/pitch untouched.
    pub fn cancel_bearing(&mut self) {
        self.bearing = None;
    }

    /// Stops the pitch track only, leaving centre/zoom/bearing untouched.
    pub fn cancel_pitch(&mut self) {
        self.pitch = None;
    }

    /// Stops every track.
    pub fn cancel_all(&mut self) {
        self.centre = None;
        self.zoom = None;
        self.bearing = None;
        self.pitch = None;
    }
}

impl Default for CameraAnimator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Viewport;

    /// Zoom/pitch start with headroom in both directions ([MIN_ZOOM,
    /// MAX_ZOOM], [0, MAX_PITCH_DEG]) so clamp tests have room to overshoot.
    fn camera() -> Camera {
        Camera::new(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 18.0,
                bearing: 0.0,
                pitch: 20.0_f64.to_radians(),
            },
            Viewport::new(1000.0, 800.0),
        )
    }

    fn camera_with_bearing(bearing: f64) -> Camera {
        Camera::new(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 18.0,
                bearing,
                pitch: 20.0_f64.to_radians(),
            },
            Viewport::new(1000.0, 800.0),
        )
    }

    #[test]
    fn zoom_track_progresses_and_lands_exactly_on_target() {
        let mut cam = camera();
        let mut animator = CameraAnimator::new();
        let target = cam.pose().zoom + 3.0;
        animator.ease(
            &cam,
            EaseTargets {
                zoom: Some(target),
                ..Default::default()
            },
            1.0,
        );

        let mut elapsed = 0.0;
        let mut active = true;
        while active {
            active = animator.tick(&mut cam, 0.1);
            elapsed += 0.1;
            assert!(elapsed < 10.0, "track never finished");
        }
        assert_eq!(cam.pose().zoom, target);
    }

    #[test]
    fn progress_is_monotone_under_the_curve() {
        let mut cam = camera();
        let mut animator = CameraAnimator::new();
        let start = cam.pose().zoom;
        let target = start + 4.0;
        animator.ease(
            &cam,
            EaseTargets {
                zoom: Some(target),
                ..Default::default()
            },
            0.5,
        );

        let mut prev = start;
        for _ in 0..60 {
            animator.tick(&mut cam, 0.01);
            let now = cam.pose().zoom;
            assert!(now >= prev - 1e-12, "zoom regressed: prev={prev} now={now}");
            assert!(
                now <= target + 1e-12,
                "zoom overshot target: {now} > {target}"
            );
            prev = now;
        }
        assert_eq!(prev, target);
    }

    #[test]
    fn easing_one_track_does_not_disturb_another_in_flight_track() {
        let mut cam = camera();
        let mut animator = CameraAnimator::new();
        let bearing_target = cam.pose().bearing + 1.0;
        animator.ease(
            &cam,
            EaseTargets {
                bearing: Some(bearing_target),
                ..Default::default()
            },
            1.0,
        );
        animator.tick(&mut cam, 0.4);
        let bearing_mid = cam.pose().bearing;
        assert_ne!(bearing_mid, 0.0);

        // A fresh zoom-only ease call must not restart or perturb bearing.
        let zoom_target = cam.pose().zoom + 2.0;
        animator.ease(
            &cam,
            EaseTargets {
                zoom: Some(zoom_target),
                ..Default::default()
            },
            1.0,
        );
        assert_eq!(cam.pose().bearing, bearing_mid, "ease() call moved bearing");

        // Ticking the remaining 0.6s must land bearing exactly on schedule.
        animator.tick(&mut cam, 0.6);
        assert_eq!(cam.pose().bearing, bearing_target);
    }

    #[test]
    fn retargeting_mid_flight_starts_the_new_ease_from_the_live_value() {
        let mut cam = camera();
        let mut animator = CameraAnimator::new();
        let start = cam.pose().zoom;
        animator.ease(
            &cam,
            EaseTargets {
                zoom: Some(start + 4.0),
                ..Default::default()
            },
            1.0,
        );
        animator.tick(&mut cam, 0.5);
        let mid_value = cam.pose().zoom;
        assert_ne!(mid_value, start);

        let new_target = start - 2.0;
        animator.ease(
            &cam,
            EaseTargets {
                zoom: Some(new_target),
                ..Default::default()
            },
            1.0,
        );
        assert_eq!(
            cam.pose().zoom,
            mid_value,
            "retarget must not jump the camera"
        );

        animator.tick(&mut cam, 1.0);
        assert_eq!(
            cam.pose().zoom,
            new_target,
            "retarget must land on the new target, not the original one"
        );
    }

    #[test]
    fn cancel_per_track_stops_only_that_track() {
        let mut cam = camera();
        let mut animator = CameraAnimator::new();
        let zoom_target = cam.pose().zoom + 2.0;
        let bearing_target = cam.pose().bearing + 1.0;
        animator.ease(
            &cam,
            EaseTargets {
                zoom: Some(zoom_target),
                bearing: Some(bearing_target),
                ..Default::default()
            },
            1.0,
        );

        animator.cancel_zoom();
        let zoom_before = cam.pose().zoom;
        let active = animator.tick(&mut cam, 0.5);
        assert!(active, "bearing track should still be active");
        assert_eq!(
            cam.pose().zoom,
            zoom_before,
            "cancelled track must not move"
        );

        let still_active = animator.tick(&mut cam, 0.5);
        assert!(!still_active, "bearing should have landed");
        assert_eq!(
            cam.pose().zoom,
            zoom_before,
            "cancelled track must not move"
        );
        assert_eq!(cam.pose().bearing, bearing_target, "bearing should land");
    }

    #[test]
    fn cancel_all_stops_every_track() {
        let mut cam = camera();
        let mut animator = CameraAnimator::new();
        animator.ease(
            &cam,
            EaseTargets {
                centre: Some(cam.pose().centre + DVec2::new(0.01, 0.01)),
                zoom: Some(cam.pose().zoom + 2.0),
                bearing: Some(cam.pose().bearing + 1.0),
                pitch: Some(cam.pose().pitch + 0.1),
            },
            1.0,
        );

        animator.cancel_all();
        let before = cam.pose();
        let active = animator.tick(&mut cam, 1.0);
        assert!(!active);
        assert_eq!(cam.pose(), before);
    }

    #[test]
    fn bearing_takes_the_shortest_arc_forward_across_north() {
        let mut cam = camera_with_bearing(350.0_f64.to_radians());
        let mut animator = CameraAnimator::new();
        animator.ease(
            &cam,
            EaseTargets {
                bearing: Some(10.0_f64.to_radians()),
                ..Default::default()
            },
            1.0,
        );

        animator.tick(&mut cam, 0.5);
        let half_deg = cam.pose().bearing.to_degrees();
        assert!(
            (350.0..370.0).contains(&half_deg),
            "expected the short arc through north, got {half_deg}"
        );

        animator.tick(&mut cam, 0.5);
        let landed_deg = cam.pose().bearing.to_degrees();
        assert!(
            (landed_deg - 370.0).abs() < 1e-9,
            "expected 10 deg (370 unnormalised), got {landed_deg}"
        );
    }

    #[test]
    fn bearing_takes_the_shortest_arc_backward_across_north() {
        let mut cam = camera_with_bearing(10.0_f64.to_radians());
        let mut animator = CameraAnimator::new();
        animator.ease(
            &cam,
            EaseTargets {
                bearing: Some(350.0_f64.to_radians()),
                ..Default::default()
            },
            1.0,
        );

        animator.tick(&mut cam, 1.0);
        let landed_deg = cam.pose().bearing.to_degrees();
        assert!(
            (landed_deg - (-10.0)).abs() < 1e-9,
            "expected -10 deg (350 unnormalised backward), got {landed_deg}"
        );
    }

    #[test]
    fn zoom_target_clamps_at_ease_time() {
        let mut cam = camera();
        let mut animator = CameraAnimator::new();
        animator.ease(
            &cam,
            EaseTargets {
                zoom: Some(9999.0),
                ..Default::default()
            },
            0.2,
        );
        while animator.tick(&mut cam, 0.05) {}
        // Matches Camera's MAX_ZOOM clamp (14.5-22.0).
        assert_eq!(cam.pose().zoom, 22.0);
    }

    #[test]
    fn pitch_target_clamps_at_ease_time() {
        let mut cam = camera();
        let mut animator = CameraAnimator::new();
        animator.ease(
            &cam,
            EaseTargets {
                pitch: Some(999.0_f64.to_radians()),
                ..Default::default()
            },
            0.2,
        );
        while animator.tick(&mut cam, 0.05) {}
        // Matches Camera's MAX_PITCH_DEG clamp (70 deg).
        assert!((cam.pose().pitch - 70.0_f64.to_radians()).abs() < 1e-9);
    }

    #[test]
    fn centre_eases_as_a_straight_line_in_world_space() {
        let mut cam = camera();
        let mut animator = CameraAnimator::new();
        let start = cam.pose().centre;
        let target = start + DVec2::new(0.1, -0.04);
        animator.ease(
            &cam,
            EaseTargets {
                centre: Some(target),
                ..Default::default()
            },
            1.0,
        );

        animator.tick(&mut cam, 0.3);
        let now = cam.pose().centre;
        let travelled = now - start;
        let full = target - start;
        // Every intermediate point lies on the segment from start to target:
        // the travelled vector is a non-negative scalar multiple of the full
        // displacement (parallel, same direction).
        let cross = travelled.x * full.y - travelled.y * full.x;
        assert!(
            cross.abs() < 1e-12,
            "centre left the straight line: cross={cross}"
        );
    }

    #[test]
    fn fresh_move_samples_match_the_plain_ease_formula_exactly() {
        let mut cam = camera();
        let mut animator = CameraAnimator::new();
        let start = cam.pose().centre;
        let target = start + DVec2::new(0.08, -0.05);
        let duration = 1.0;
        animator.ease(
            &cam,
            EaseTargets {
                centre: Some(target),
                ..Default::default()
            },
            duration,
        );

        let mut elapsed: f64 = 0.0;
        for _ in 0..6 {
            animator.tick(&mut cam, 0.1);
            elapsed += 0.1;
            let expected = start.lerp(target, ease_in_out_cubic(elapsed / duration));
            assert_eq!(
                cam.pose().centre,
                expected,
                "a fresh move (v0 = 0) must match the plain ease formula exactly"
            );
        }
    }

    #[test]
    fn zero_velocity_retarget_matches_the_plain_ease_formula_exactly() {
        let mut cam = camera();
        let mut animator = CameraAnimator::new();
        let start = cam.pose().centre;
        animator.ease(
            &cam,
            EaseTargets {
                centre: Some(start + DVec2::new(0.02, 0.03)),
                ..Default::default()
            },
            1.0,
        );
        // Retargeted before its first tick: the outgoing track's sampled
        // velocity at elapsed = 0 is exactly zero, so this track's v0 is
        // zero too.
        let target = start + DVec2::new(-0.05, 0.09);
        let duration = 1.0;
        animator.ease(
            &cam,
            EaseTargets {
                centre: Some(target),
                ..Default::default()
            },
            duration,
        );

        let mut elapsed: f64 = 0.0;
        for _ in 0..6 {
            animator.tick(&mut cam, 0.1);
            elapsed += 0.1;
            let expected = start.lerp(target, ease_in_out_cubic(elapsed / duration));
            assert_eq!(
                cam.pose().centre,
                expected,
                "a zero-velocity retarget must match the plain ease formula exactly"
            );
        }
    }

    #[test]
    fn retargeted_track_leaves_at_its_sampled_velocity_and_lands_exactly() {
        let mut cam = camera();
        let mut animator = CameraAnimator::new();
        let start = cam.pose().centre;

        animator.ease(
            &cam,
            EaseTargets {
                centre: Some(start + DVec2::new(0.2, 0.0)),
                ..Default::default()
            },
            1.0,
        );
        animator.tick(&mut cam, 0.4);

        let retarget_from = cam.pose().centre;
        let sampled_v0 = animator.centre.expect("track still live").velocity();
        let target = retarget_from + DVec2::new(-0.1, 0.15);
        animator.ease(
            &cam,
            EaseTargets {
                centre: Some(target),
                ..Default::default()
            },
            1.0,
        );
        assert_eq!(
            cam.pose().centre,
            retarget_from,
            "retarget must not jump the camera"
        );

        // Finite-difference the curve's own initial slope against v0.
        let tiny_dt = 1e-6;
        animator.tick(&mut cam, tiny_dt);
        let measured_velocity = (cam.pose().centre - retarget_from) / tiny_dt;
        assert!(
            (measured_velocity - sampled_v0).length() < 1e-3,
            "measured {measured_velocity:?} vs sampled v0 {sampled_v0:?}"
        );

        while animator.tick(&mut cam, 0.2) {}
        assert_eq!(
            cam.pose().centre,
            target,
            "the momentum term must vanish at landing"
        );
    }

    #[test]
    fn reversing_direction_keeps_the_perpendicular_axis_exactly_fixed() {
        let mut cam = camera();
        let mut animator = CameraAnimator::new();
        let start = cam.pose().centre;

        animator.ease(
            &cam,
            EaseTargets {
                centre: Some(start + DVec2::new(0.2, 0.0)),
                ..Default::default()
            },
            1.0,
        );
        animator.tick(&mut cam, 0.5);
        assert_ne!(cam.pose().centre.x, start.x);

        // Retarget straight back along the same axis: v0 is purely +x, the
        // new base motion purely -x -- y must never move.
        animator.ease(
            &cam,
            EaseTargets {
                centre: Some(start + DVec2::new(-0.2, 0.0)),
                ..Default::default()
            },
            1.0,
        );

        let mut elapsed: f64 = 0.0;
        while animator.tick(&mut cam, 0.05) {
            elapsed += 0.05;
            assert_eq!(cam.pose().centre.y, start.y, "y moved at elapsed={elapsed}");
            assert!(elapsed < 5.0, "track never finished");
        }
        assert_eq!(cam.pose().centre.y, start.y);
    }

    #[test]
    fn retargeting_perpendicular_shows_the_carried_velocity_pulling_off_axis() {
        let mut cam = camera();
        let mut animator = CameraAnimator::new();
        let start = cam.pose().centre;

        animator.ease(
            &cam,
            EaseTargets {
                centre: Some(start + DVec2::new(0.2, 0.0)),
                ..Default::default()
            },
            1.0,
        );
        animator.tick(&mut cam, 0.5);

        // Retarget to a point due north: the base path from here is pure y,
        // but the carried +x velocity must still show up before the
        // momentum term fades out.
        let retarget_from = cam.pose().centre;
        let target = DVec2::new(retarget_from.x, retarget_from.y + 0.1);
        animator.ease(
            &cam,
            EaseTargets {
                centre: Some(target),
                ..Default::default()
            },
            1.0,
        );

        let mut saw_x_excursion = false;
        while animator.tick(&mut cam, 0.05) {
            if (cam.pose().centre.x - retarget_from.x).abs() > 1e-9 {
                saw_x_excursion = true;
            }
        }
        assert!(
            saw_x_excursion,
            "expected the carried x-velocity to show up mid-move"
        );
        assert_eq!(cam.pose().centre, target);
    }

    #[test]
    fn retarget_of_a_retarget_carries_the_momentum_terms_own_contribution() {
        let mut cam = camera();
        let mut animator = CameraAnimator::new();
        let start = cam.pose().centre;

        // First move: fresh, so its own carried v0 is zero.
        animator.ease(
            &cam,
            EaseTargets {
                centre: Some(start + DVec2::new(0.2, 0.0)),
                ..Default::default()
            },
            1.0,
        );
        animator.tick(&mut cam, 0.5);

        // Retarget once: this track's v0 is the first track's nonzero
        // velocity, so it carries a momentum term of its own.
        let second_from = cam.pose().centre;
        animator.ease(
            &cam,
            EaseTargets {
                centre: Some(second_from + DVec2::new(0.0, 0.15)),
                ..Default::default()
            },
            1.0,
        );
        animator.tick(&mut cam, 0.3);

        let track = animator.centre.expect("track still live");
        assert_ne!(
            track.v0,
            DVec2::ZERO,
            "second track must carry a nonzero v0 for this test to be meaningful"
        );

        let t = track.elapsed / track.duration;
        let base_term = (track.target - track.from) * (ease_in_out_cubic_prime(t) / track.duration);
        let momentum_term = track.v0 * momentum_prime(t);
        let expected = base_term + momentum_term;

        assert_eq!(
            track.velocity(),
            expected,
            "sampled velocity must equal base-term + momentum-term"
        );
        assert_ne!(
            momentum_term,
            DVec2::ZERO,
            "the fade term's own contribution must be nonzero here"
        );
        assert_ne!(
            track.velocity(),
            base_term,
            "omitting the momentum term must change the sampled velocity"
        );
    }

    #[test]
    fn aligned_retarget_with_comparable_momentum_never_exceeds_target() {
        for scale in [1.0, 2.0] {
            let mut cam = camera();
            let mut animator = CameraAnimator::new();
            let start = cam.pose().zoom;
            let first_move = 0.5;

            // Build carried velocity partway through a first move.
            animator.ease(
                &cam,
                EaseTargets {
                    zoom: Some(start + first_move),
                    ..Default::default()
                },
                1.0,
            );
            animator.tick(&mut cam, 0.5);

            // Retarget aligned (same direction) by `scale` times the first
            // move's own length -- momentum comparable to (or double) the
            // new move's scale.
            let retarget_from = cam.pose().zoom;
            let target = retarget_from + scale * first_move;
            let duration = 1.0;
            animator.ease(
                &cam,
                EaseTargets {
                    zoom: Some(target),
                    ..Default::default()
                },
                duration,
            );

            let dt = 0.001;
            let mut elapsed = 0.0;
            while elapsed < duration + dt {
                animator.tick(&mut cam, dt);
                elapsed += dt;
                let now = cam.pose().zoom;
                assert!(
                    now <= target + 1e-9,
                    "scale={scale}: overshot target: {now} > {target}"
                );
            }
            assert_eq!(cam.pose().zoom, target, "scale={scale}: must land exactly");
        }
    }
}
