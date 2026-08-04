//! Per-axis eased camera moves: centre, zoom, bearing, pitch, each started,
//! retargeted, and cancelled independently -- ticked by the harness like
//! `inertia`. Clock-free: `dt` is caller-supplied seconds.

use std::f64::consts::{PI, TAU};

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

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Wraps an angle delta to `[-PI, PI)` -- shortest-arc signed difference.
fn wrap_angle(delta: f64) -> f64 {
    (delta + PI).rem_euclid(TAU) - PI
}

/// One eased track's state: `from` -> `target` over `duration` seconds.
/// `Copy` so ticking can read it out of its `Option` slot, advance the copy,
/// and write it back -- no borrow held on the owning `CameraAnimator` field.
#[derive(Clone, Copy)]
struct Track<T: Copy> {
    from: T,
    target: T,
    elapsed: f64,
    duration: f64,
}

impl<T: Copy> Track<T> {
    fn new(from: T, target: T, duration: f64) -> Self {
        Track {
            from,
            target,
            elapsed: 0.0,
            duration,
        }
    }

    /// Advances by `dt`; returns this tick's eased progress in `[0, 1]` and
    /// whether the track just landed. Non-positive duration lands on the
    /// first call.
    fn advance(&mut self, dt: f64) -> (f64, bool) {
        self.elapsed += dt;
        if self.duration <= 0.0 || self.elapsed >= self.duration {
            (1.0, true)
        } else {
            (ease_in_out_cubic(self.elapsed / self.duration), false)
        }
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
    /// its clamped target, over `duration_s`. A track already animating is
    /// replaced: it restarts from the camera's current value, not its old
    /// `from` -- no velocity blend, an accepted retarget discontinuity.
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
            self.centre = Some(Track::new(current.centre, clamped.centre, duration_s));
        }
        if targets.zoom.is_some() {
            self.zoom = Some(Track::new(current.zoom, clamped.zoom, duration_s));
        }
        if targets.bearing.is_some() {
            let delta = wrap_angle(clamped.bearing - current.bearing);
            self.bearing = Some(Track::new(
                current.bearing,
                current.bearing + delta,
                duration_s,
            ));
        }
        if targets.pitch.is_some() {
            self.pitch = Some(Track::new(current.pitch, clamped.pitch, duration_s));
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
                track.from.lerp(track.target, t)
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
                lerp(track.from, track.target, t)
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
                lerp(track.from, track.target, t)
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
                lerp(track.from, track.target, t)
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
}
