//! Post-release fling for pan/rotate/pitch/zoom: records gesture samples, estimates
//! a release velocity from them, and decays it tick by tick — an exponential
//! term for the fast phase, plus a constant deceleration floor so a slow tail
//! stops in finite time instead of inching forever.
//!
//! Clock-free: every timestamp/dt is caller-supplied seconds (f64, monotonic,
//! any origin) — this module never reads a clock itself.

use std::collections::VecDeque;
use std::f64::consts::{PI, TAU};

use glam::DVec2;

use crate::camera::Camera;

/// One fling channel: its active velocity (`None` when idle) plus the
/// trailing sample history used to estimate that velocity at release.
struct Channel<T: Copy> {
    samples: VecDeque<(f64, T)>,
    velocity: Option<T>,
}

impl<T: Copy> Channel<T> {
    fn new() -> Self {
        Channel {
            samples: VecDeque::new(),
            velocity: None,
        }
    }

    /// Appends a sample and drops everything older than `window` before it.
    fn record(&mut self, value: T, t: f64, window: f64) {
        self.samples.push_back((t, value));
        self.trim(t, window);
    }

    /// Drops samples older than `t - window`.
    fn trim(&mut self, t: f64, window: f64) {
        while let Some(&(ts, _)) = self.samples.front() {
            if ts < t - window {
                self.samples.pop_front();
            } else {
                break;
            }
        }
    }

    fn cancel(&mut self) {
        self.samples.clear();
        self.velocity = None;
    }

    /// Clears recorded samples only, leaving `velocity` untouched.
    fn clear_samples(&mut self) {
        self.samples.clear();
    }
}

/// Straight-line velocity from a sample buffer's oldest and newest points:
/// `(last - first) / elapsed`.
/// `None` if fewer than two samples remain or elapsed time is non-positive —
/// a stale buffer (no motion since the window opened) naturally lands here.
fn endpoint_velocity<T>(samples: &VecDeque<(f64, T)>) -> Option<T>
where
    T: Copy + std::ops::Sub<Output = T> + std::ops::Div<f64, Output = T>,
{
    if samples.len() < 2 {
        return None;
    }
    let (t0, p0) = *samples.front().unwrap();
    let (t1, p1) = *samples.back().unwrap();
    let elapsed = t1 - t0;
    if elapsed <= 0.0 {
        return None;
    }
    Some((p1 - p0) / elapsed)
}

/// Angular velocity from a bearing sample buffer.
/// Wraps each consecutive step to `(-pi, pi]` before summing, so a gesture
/// crossing the 0/2pi seam doesn't register as a huge spurious spike.
/// `None` if fewer than two samples remain or elapsed time is non-positive.
fn rotate_velocity(samples: &VecDeque<(f64, f64)>) -> Option<f64> {
    if samples.len() < 2 {
        return None;
    }
    let elapsed = samples.back().unwrap().0 - samples.front().unwrap().0;
    if elapsed <= 0.0 {
        return None;
    }

    let mut iter = samples.iter();
    let mut prev = iter.next().unwrap().1;
    let mut total = 0.0;
    for &(_, bearing) in iter {
        total += (bearing - prev + PI).rem_euclid(TAU) - PI;
        prev = bearing;
    }
    Some(total / elapsed)
}

/// One tick of hybrid decay: an exponential factor for the fast phase, then a
/// further `floor * dt` shaved off the resulting speed (direction unchanged),
/// clamped at zero rather than allowed to overshoot into reversal.
/// `dv/dt = -v/tau - floor`: fast flings glide on the exponential term; slow
/// tails are terminated in finite time by the floor instead of inching.
fn decay_toward_floor(v: DVec2, tau: f64, floor: f64, dt: f64) -> DVec2 {
    let exp_decayed = v * (-dt / tau).exp();
    let speed = exp_decayed.length();
    let floor_step = floor * dt;
    if speed <= floor_step {
        DVec2::ZERO
    } else {
        exp_decayed * ((speed - floor_step) / speed)
    }
}

/// Scalar counterpart of `decay_toward_floor`, for the signed rotate/pitch rates.
fn decay_scalar_toward_floor(v: f64, tau: f64, floor: f64, dt: f64) -> f64 {
    let exp_decayed = v * (-dt / tau).exp();
    let speed = exp_decayed.abs();
    let floor_step = floor * dt;
    if speed <= floor_step {
        0.0
    } else {
        exp_decayed * ((speed - floor_step) / speed)
    }
}

/// Fling state for pan (world centre), rotate (bearing, about a fixed pivot),
/// pitch, and zoom (level, about a fixed pivot): sample recording during a
/// gesture, release-velocity estimation, and per-tick hybrid
/// exponential/floor decay.
pub struct Inertia {
    pan: Channel<DVec2>,
    rotate: Channel<f64>,
    /// Screen point rotate flings turn about, fixed for the gesture's duration.
    rotate_pivot: Option<DVec2>,
    pitch: Channel<f64>,
    zoom: Channel<f64>,
    /// Screen point zoom flings zoom about, fixed for the gesture's duration.
    zoom_pivot: Option<DVec2>,
}

impl Inertia {
    /// Trailing window, seconds, of recorded samples used to estimate release velocity.
    const SAMPLE_WINDOW: f64 = 0.15;

    /// Pan decay time constant, seconds.
    const PAN_TAU: f64 = 0.5;
    /// Pan release speed at or below which no fling starts, screen px/s.
    /// Screen units so the gate feels the same at every zoom; converted through
    /// `Camera::scale()` where used. `pub`: callers past this crate (the FFI
    /// fling entry's tests) derive fixtures from it rather than copying it.
    pub const PAN_START_THRESHOLD_PX_S: f64 = 250.0;
    /// Pan speed at or below which an active fling stops, screen px/s.
    const PAN_STOP_THRESHOLD_PX_S: f64 = 1.2;
    /// Pan deceleration floor on top of the exponential term, screen px/s².
    const PAN_DECEL_FLOOR_PX_S2: f64 = 300.0;

    /// Rotate decay time constant, seconds.
    const ROTATE_TAU: f64 = 0.3;
    /// Rotate release angular speed at or below which no fling starts, rad/s.
    /// `pub`: same cross-crate fixture reason as `PAN_START_THRESHOLD_PX_S`.
    pub const ROTATE_START_THRESHOLD: f64 = 0.2;
    /// Rotate angular speed at or below which an active fling stops, rad/s.
    const ROTATE_STOP_THRESHOLD: f64 = 0.01;
    /// Rotate deceleration floor on top of the exponential term, rad/s².
    const ROTATE_DECEL_FLOOR: f64 = 0.5;

    /// Pitch decay time constant, seconds: small — a quick settle, not real momentum.
    const PITCH_TAU: f64 = 0.2;
    /// Pitch release angular speed at or below which no fling starts, rad/s.
    const PITCH_START_THRESHOLD: f64 = 0.3;
    /// Pitch angular speed at or below which an active fling stops, rad/s.
    const PITCH_STOP_THRESHOLD: f64 = 0.02;
    /// Pitch deceleration floor on top of the exponential term, rad/s².
    const PITCH_DECEL_FLOOR: f64 = 1.0;

    /// Zoom decay time constant, seconds. Starting value — tuned on device.
    const ZOOM_TAU: f64 = 0.25;
    /// Zoom release speed at or below which no fling starts, zoom-levels/s.
    /// Starting value — tuned on device. `pub`: same cross-crate fixture
    /// reason as `PAN_START_THRESHOLD_PX_S`.
    pub const ZOOM_START_THRESHOLD: f64 = 1.0;
    /// Zoom speed at or below which an active fling stops, zoom-levels/s.
    /// Starting value — tuned on device.
    const ZOOM_STOP_THRESHOLD: f64 = 0.05;
    /// Zoom deceleration floor on top of the exponential term, zoom-levels/s².
    /// Starting value — tuned on device.
    const ZOOM_DECEL_FLOOR: f64 = 2.0;

    pub fn new() -> Self {
        Inertia {
            pan: Channel::new(),
            rotate: Channel::new(),
            rotate_pivot: None,
            pitch: Channel::new(),
            zoom: Channel::new(),
            zoom_pivot: None,
        }
    }

    /// Records a pan sample (world centre) during a drag.
    pub fn record_pan(&mut self, centre: DVec2, t: f64) {
        self.pan.record(centre, t, Self::SAMPLE_WINDOW);
    }

    /// Records a rotate sample (bearing, radians) during a drag.
    /// `pivot` is the gesture's fixed screen anchor; harmless to pass on every
    /// call since it does not change for the gesture's duration.
    pub fn record_rotate(&mut self, bearing: f64, pivot: DVec2, t: f64) {
        self.rotate_pivot = Some(pivot);
        self.rotate.record(bearing, t, Self::SAMPLE_WINDOW);
    }

    /// Records a pitch sample (radians) during a drag.
    pub fn record_pitch(&mut self, pitch: f64, t: f64) {
        self.pitch.record(pitch, t, Self::SAMPLE_WINDOW);
    }

    /// Records a zoom sample (zoom level) during a pinch.
    /// `pivot` is the gesture's current screen midpoint; harmless to pass on
    /// every call since it is simply overwritten each time.
    pub fn record_zoom(&mut self, zoom: f64, pivot: DVec2, t: f64) {
        self.zoom_pivot = Some(pivot);
        self.zoom.record(zoom, t, Self::SAMPLE_WINDOW);
    }

    /// Admits `v` (world units/s) as the pan fling velocity only past
    /// `PAN_START_THRESHOLD_PX_S`, converted through `camera.scale()`. One
    /// gate for gesture release and `seed_fling` alike, so both start an
    /// identical fling.
    fn gate_pan(&mut self, v: Option<DVec2>, camera: &Camera) {
        let start_threshold = Self::PAN_START_THRESHOLD_PX_S / camera.scale();
        self.pan.velocity = v.filter(|v| v.length() > start_threshold);
    }

    /// Rotate release-velocity gate plus pivot bookkeeping: `v` becomes the
    /// active fling velocity, `pivot` fixed for its duration, only if `v`
    /// clears `ROTATE_START_THRESHOLD` and a pivot is present; otherwise
    /// both are cleared. Shared by `release_rotate` and `seed_fling`.
    fn gate_rotate(&mut self, v: Option<f64>, pivot: Option<DVec2>) {
        let started = v.filter(|v| v.abs() > Self::ROTATE_START_THRESHOLD);
        match (started, pivot) {
            (Some(v), Some(p)) => {
                self.rotate.velocity = Some(v);
                self.rotate_pivot = Some(p);
            }
            _ => {
                self.rotate.velocity = None;
                self.rotate_pivot = None;
            }
        }
    }

    /// Pitch release-velocity gate: `v` becomes the active fling velocity
    /// only if it clears `PITCH_START_THRESHOLD`. Shared by `release_pitch`
    /// and `seed_fling`.
    fn gate_pitch(&mut self, v: Option<f64>) {
        self.pitch.velocity = v.filter(|v| v.abs() > Self::PITCH_START_THRESHOLD);
    }

    /// Zoom release-velocity gate plus pivot bookkeeping, same shape as
    /// `gate_rotate`. Shared by `release_zoom` and `seed_fling`.
    fn gate_zoom(&mut self, v: Option<f64>, pivot: Option<DVec2>) {
        let started = v.filter(|v| v.abs() > Self::ZOOM_START_THRESHOLD);
        match (started, pivot) {
            (Some(v), Some(p)) => {
                self.zoom.velocity = Some(v);
                self.zoom_pivot = Some(p);
            }
            _ => {
                self.zoom.velocity = None;
                self.zoom_pivot = None;
            }
        }
    }

    /// Estimates pan release velocity and starts that channel's fling if it
    /// exceeds the start threshold. Takes `camera` to convert the screen-space
    /// threshold into the world-unit velocity `record_pan` samples are in.
    pub fn release_pan(&mut self, camera: &Camera, t: f64) {
        self.pan.trim(t, Self::SAMPLE_WINDOW);
        let v = endpoint_velocity(&self.pan.samples);
        self.gate_pan(v, camera);
    }

    /// Estimates rotate release velocity and starts that channel's fling if
    /// it exceeds the start threshold.
    pub fn release_rotate(&mut self, t: f64) {
        self.rotate.trim(t, Self::SAMPLE_WINDOW);
        let v = rotate_velocity(&self.rotate.samples);
        let pivot = self.rotate_pivot;
        self.gate_rotate(v, pivot);
    }

    /// Estimates pitch release velocity and starts that channel's fling if it
    /// exceeds the start threshold.
    pub fn release_pitch(&mut self, t: f64) {
        self.pitch.trim(t, Self::SAMPLE_WINDOW);
        let v = endpoint_velocity(&self.pitch.samples);
        self.gate_pitch(v);
    }

    /// Estimates zoom release velocity and starts that channel's fling if it
    /// exceeds the start threshold.
    pub fn release_zoom(&mut self, t: f64) {
        self.zoom.trim(t, Self::SAMPLE_WINDOW);
        let v = endpoint_velocity(&self.zoom.samples);
        let pivot = self.zoom_pivot;
        self.gate_zoom(v, pivot);
    }

    /// Starts a fling from explicit velocities, no touch involved -- for
    /// scripted drivers that need it reproducible. Runs the same gates the
    /// `release_*` fns use, so it ticks identically to a gesture fling of
    /// equal velocity. `pan` screen px/s, `bearing`/`pitch` radians/s,
    /// `zoom` levels/s, `pivot` the screen point rotate/zoom turn about.
    /// Clears recorded samples, so a later release estimates from its own.
    pub fn seed_fling(
        &mut self,
        camera: &Camera,
        pan: DVec2,
        bearing: f64,
        zoom: f64,
        pitch: f64,
        pivot: DVec2,
    ) {
        self.pan.cancel();
        self.gate_pan(Some(pan / camera.scale()), camera);

        self.rotate.cancel();
        self.gate_rotate(Some(bearing), Some(pivot));

        self.pitch.cancel();
        self.gate_pitch(Some(pitch));

        self.zoom.cancel();
        self.gate_zoom(Some(zoom), Some(pivot));
    }

    /// Clears every channel's samples and stops any active fling.
    pub fn cancel_all(&mut self) {
        self.pan.cancel();
        self.rotate.cancel();
        self.rotate_pivot = None;
        self.pitch.cancel();
        self.zoom.cancel();
        self.zoom_pivot = None;
    }

    /// Stops the pan fling only, leaving rotate/pitch untouched.
    pub fn cancel_pan(&mut self) {
        self.pan.cancel();
    }

    /// Stops the rotate fling only, leaving pan/pitch untouched.
    pub fn cancel_rotate(&mut self) {
        self.rotate.cancel();
        self.rotate_pivot = None;
    }

    /// Stops the pitch fling only, leaving pan/rotate untouched.
    pub fn cancel_pitch(&mut self) {
        self.pitch.cancel();
    }

    /// Stops the zoom fling only, leaving pan/rotate/pitch untouched.
    pub fn cancel_zoom(&mut self) {
        self.zoom.cancel();
        self.zoom_pivot = None;
    }

    /// Clears the pan channel's recorded samples only, leaving its velocity
    /// untouched. Used when a transform episode ends: a follow-on
    /// single-finger episode must estimate release velocity from its own
    /// samples only, not the transform's re-pin history.
    pub fn clear_pan_samples(&mut self) {
        self.pan.clear_samples();
    }

    /// Advances every active channel by `dt` seconds and decays its velocity.
    /// Returns `true` while any channel is still active.
    pub fn tick(&mut self, camera: &mut Camera, dt: f64) -> bool {
        let mut active = false;

        if let Some(v) = self.pan.velocity {
            camera.translate_centre(v * dt);
            // Pan's screen-space thresholds convert through the live scale,
            // not a snapshot from release — a mid-fling zoom stays consistent.
            let scale = camera.scale();
            let floor = Self::PAN_DECEL_FLOOR_PX_S2 / scale;
            let stop_threshold = Self::PAN_STOP_THRESHOLD_PX_S / scale;
            let decayed = decay_toward_floor(v, Self::PAN_TAU, floor, dt);
            if decayed.length() <= stop_threshold {
                self.pan.velocity = None;
            } else {
                self.pan.velocity = Some(decayed);
                active = true;
            }
        }

        if let (Some(omega), Some(pivot)) = (self.rotate.velocity, self.rotate_pivot) {
            camera.rotate_at(pivot.x, pivot.y, -omega * dt);
            let decayed =
                decay_scalar_toward_floor(omega, Self::ROTATE_TAU, Self::ROTATE_DECEL_FLOOR, dt);
            if decayed.abs() <= Self::ROTATE_STOP_THRESHOLD {
                self.rotate.velocity = None;
                self.rotate_pivot = None;
            } else {
                self.rotate.velocity = Some(decayed);
                active = true;
            }
        }

        if let Some(v) = self.pitch.velocity {
            camera.adjust_pitch(v * dt);
            let decayed =
                decay_scalar_toward_floor(v, Self::PITCH_TAU, Self::PITCH_DECEL_FLOOR, dt);
            if decayed.abs() <= Self::PITCH_STOP_THRESHOLD {
                self.pitch.velocity = None;
            } else {
                self.pitch.velocity = Some(decayed);
                active = true;
            }
        }

        if let (Some(v), Some(pivot)) = (self.zoom.velocity, self.zoom_pivot) {
            camera.zoom_at_raw(pivot.x, pivot.y, v * dt);
            let decayed = decay_scalar_toward_floor(v, Self::ZOOM_TAU, Self::ZOOM_DECEL_FLOOR, dt);
            if decayed.abs() <= Self::ZOOM_STOP_THRESHOLD {
                self.zoom.velocity = None;
                self.zoom_pivot = None;
            } else {
                self.zoom.velocity = Some(decayed);
                active = true;
            }
        }

        active
    }
}

impl Default for Inertia {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{Pose, Viewport};

    fn camera() -> Camera {
        Camera::new(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 10.0,
                bearing: 0.0,
                pitch: 20.0_f64.to_radians(),
            },
            Viewport::new(1000.0, 800.0),
        )
    }

    /// Same as `camera()` but with a zoom inside `[MIN_ZOOM, MAX_ZOOM]` — the
    /// zoom channel's own tests need headroom to move in either direction
    /// without immediately hitting the clamp.
    fn zoom_test_camera() -> Camera {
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

    #[test]
    fn constant_velocity_samples_reproduce_that_velocity_on_release() {
        let mut cam = camera();
        let mut inertia = Inertia::new();
        let velocity = DVec2::new(0.02, -0.01);
        let start = DVec2::new(0.5, 0.5);

        for i in 0..4 {
            let t = i as f64 * 0.05;
            inertia.record_pan(start + velocity * t, t);
        }
        inertia.release_pan(&cam, 0.15);

        let before = cam.pose().centre;
        let dt = 1e-6;
        inertia.tick(&mut cam, dt);
        let measured_velocity = (cam.pose().centre - before) / dt;

        assert!(
            (measured_velocity - velocity).length() < 1e-3,
            "expected ~{velocity:?}, measured {measured_velocity:?}"
        );
    }

    #[test]
    fn samples_older_than_window_are_ignored() {
        let mut cam = camera();
        let mut inertia = Inertia::new();
        // A large, stale jump well outside the window...
        inertia.record_pan(DVec2::new(0.5, 0.5), 0.0);
        // ...followed by samples with no net motion, all inside the window.
        inertia.record_pan(DVec2::new(0.9, 0.9), 0.8);
        inertia.record_pan(DVec2::new(0.9, 0.9), 0.85);
        inertia.record_pan(DVec2::new(0.9, 0.9), 0.9);
        inertia.release_pan(&cam, 0.9);

        let before = cam.pose().centre;
        let started = inertia.tick(&mut cam, 0.01);
        assert!(
            !started,
            "stale jump outside the window should not start a fling"
        );
        assert_eq!(cam.pose().centre, before);
    }

    #[test]
    fn stopped_motion_before_release_yields_no_fling() {
        let mut cam = camera();
        let mut inertia = Inertia::new();
        // Motion happens, then stops — held long enough for the window to
        // age the moving samples out before release.
        inertia.record_pan(DVec2::new(0.5, 0.5), 0.0);
        inertia.record_pan(DVec2::new(0.52, 0.5), 0.05);
        inertia.record_pan(DVec2::new(0.52, 0.5), 0.25);
        inertia.record_pan(DVec2::new(0.52, 0.5), 0.30);
        inertia.release_pan(&cam, 0.30);

        let before = cam.pose().centre;
        let started = inertia.tick(&mut cam, 0.01);
        assert!(
            !started,
            "buffer with no motion at release should not fling"
        );
        assert_eq!(cam.pose().centre, before);
    }

    #[test]
    fn pan_speed_strictly_decreases_and_direction_holds_until_stop() {
        let mut cam = camera();
        let mut inertia = Inertia::new();
        let velocity = DVec2::new(0.05, 0.02);
        for i in 0..4 {
            let t = i as f64 * 0.05;
            inertia.record_pan(DVec2::new(0.5, 0.5) + velocity * t, t);
        }
        inertia.release_pan(&cam, 0.15);

        let direction = velocity.normalize();
        let mut prev_speed = f64::MAX;
        let mut iterations = 0;
        loop {
            let before = cam.pose().centre;
            let still_active = inertia.tick(&mut cam, 0.02);
            let displacement = cam.pose().centre - before;
            let speed = displacement.length() / 0.02;

            if speed > 0.0 {
                let cos = displacement.normalize().dot(direction);
                assert!(cos > 0.999, "direction drifted: cos={cos}");
            }
            assert!(
                speed <= prev_speed,
                "speed increased: prev={prev_speed} now={speed}"
            );
            prev_speed = speed;

            iterations += 1;
            assert!(iterations < 10_000, "fling never stopped");
            if !still_active {
                break;
            }
        }
    }

    #[test]
    fn pan_channel_deactivates_at_stop_threshold_and_camera_settles() {
        let mut cam = camera();
        let mut inertia = Inertia::new();
        let velocity = DVec2::new(0.05, 0.0);
        for i in 0..4 {
            let t = i as f64 * 0.05;
            inertia.record_pan(DVec2::new(0.5, 0.5) + velocity * t, t);
        }
        inertia.release_pan(&cam, 0.15);

        let mut iterations = 0;
        while inertia.tick(&mut cam, 0.02) {
            iterations += 1;
            assert!(iterations < 10_000, "fling never stopped");
        }

        let settled = cam.pose().centre;
        assert!(!inertia.tick(&mut cam, 0.02));
        assert_eq!(
            cam.pose().centre,
            settled,
            "camera moved after channel deactivated"
        );
    }

    #[test]
    fn time_to_stop_grows_logarithmically_with_release_speed() {
        let ticks_to_stop = |velocity: DVec2| -> u32 {
            let mut cam = camera();
            let mut inertia = Inertia::new();
            for i in 0..4 {
                let t = i as f64 * 0.05;
                inertia.record_pan(DVec2::new(0.5, 0.5) + velocity * t, t);
            }
            inertia.release_pan(&cam, 0.15);

            let mut ticks = 0;
            while inertia.tick(&mut cam, 0.01) {
                ticks += 1;
                assert!(ticks < 100_000, "fling never stopped");
            }
            ticks
        };

        let base = DVec2::new(0.02, 0.0);
        let t1 = ticks_to_stop(base);
        let t5 = ticks_to_stop(base * 5.0);

        assert!(
            t5 > t1,
            "5x release speed should take longer to stop: t1={t1} t5={t5}"
        );
        assert!(
            (t5 as f64) < 5.0 * (t1 as f64),
            "5x release speed should take less than 5x as long: t1={t1} t5={t5}"
        );
    }

    #[test]
    fn bearing_wrap_crossing_does_not_spike_velocity() {
        let mut inertia = Inertia::new();
        let pivot = DVec2::new(300.0, 400.0);
        // Steady forward rotation that crosses the 0/2pi seam.
        let bearings = [TAU - 0.06, TAU - 0.03, 0.02, 0.05];
        for (i, &b) in bearings.iter().enumerate() {
            let t = i as f64 * 0.05;
            inertia.record_rotate(b, pivot, t);
        }
        inertia.release_rotate(0.15);

        let mut cam = camera();
        let before = cam.pose().bearing;
        inertia.tick(&mut cam, 0.01);
        let after = cam.pose().bearing;
        let mut step = after - before;
        step = (step + PI).rem_euclid(TAU) - PI;
        let measured_omega = step / 0.01;

        // True rate is ~0.03 rad per 0.05s step -> ~0.6 rad/s. A naive
        // (last-first)/elapsed reading of the raw wrapped values would give
        // something on the order of -6 / 0.15 =~ -40 rad/s.
        assert!(
            measured_omega.abs() < 5.0,
            "wrap crossing produced an implausible velocity: {measured_omega}"
        );
    }

    #[test]
    fn rotate_pivot_world_point_stays_fixed_through_fling() {
        let mut inertia = Inertia::new();
        let pivot = DVec2::new(250.0, 350.0);
        // Slope comfortably clears the rotate start threshold so the fling
        // actually starts (a value below it would make this test vacuous).
        for i in 0..4 {
            let t = i as f64 * 0.05;
            inertia.record_rotate(0.3 + t, pivot, t);
        }
        inertia.release_rotate(0.15);

        let mut cam = camera();
        let anchor_world = cam.screen_to_world(pivot.x, pivot.y);

        let mut iterations = 0;
        while inertia.tick(&mut cam, 0.02) {
            let world = cam.screen_to_world(pivot.x, pivot.y);
            assert!(
                (world - anchor_world).length() < 1e-7,
                "pivot world point moved: {anchor_world:?} -> {world:?}"
            );
            iterations += 1;
            assert!(iterations < 10_000, "fling never stopped");
        }
    }

    #[test]
    fn zoom_constant_velocity_samples_reproduce_that_velocity_on_release() {
        let mut cam = zoom_test_camera();
        let mut inertia = Inertia::new();
        let pivot = DVec2::new(500.0, 400.0);
        let velocity = 3.0; // zoom-levels/s, comfortably above ZOOM_START_THRESHOLD.
        let start_zoom = cam.pose().zoom;

        for i in 0..4 {
            let t = i as f64 * 0.05;
            inertia.record_zoom(start_zoom + velocity * t, pivot, t);
        }
        inertia.release_zoom(0.15);

        let before = cam.pose().zoom;
        let dt = 1e-6;
        inertia.tick(&mut cam, dt);
        let measured_velocity = (cam.pose().zoom - before) / dt;

        assert!(
            (measured_velocity - velocity).abs() < 1e-3,
            "expected ~{velocity}, measured {measured_velocity}"
        );
    }

    #[test]
    fn zoom_speed_strictly_decreases_and_direction_holds_until_stop() {
        let mut cam = zoom_test_camera();
        let mut inertia = Inertia::new();
        let pivot = DVec2::new(500.0, 400.0);
        let velocity = 2.0;
        let start_zoom = cam.pose().zoom;
        for i in 0..4 {
            let t = i as f64 * 0.05;
            inertia.record_zoom(start_zoom + velocity * t, pivot, t);
        }
        inertia.release_zoom(0.15);

        let sign = velocity.signum();
        let mut prev_speed = f64::MAX;
        let mut iterations = 0;
        loop {
            let before = cam.pose().zoom;
            let still_active = inertia.tick(&mut cam, 0.02);
            let displacement = cam.pose().zoom - before;
            let speed = displacement.abs() / 0.02;

            if speed > 0.0 {
                assert_eq!(displacement.signum(), sign, "direction drifted");
            }
            assert!(
                speed <= prev_speed,
                "speed increased: prev={prev_speed} now={speed}"
            );
            prev_speed = speed;

            iterations += 1;
            assert!(iterations < 10_000, "fling never stopped");
            if !still_active {
                break;
            }
        }
    }

    #[test]
    fn zoom_direction_holds_as_the_floor_clamps_to_zero() {
        let mut cam = zoom_test_camera();
        let mut inertia = Inertia::new();
        let pivot = DVec2::new(500.0, 400.0);
        let velocity = 2.0;
        let start_zoom = cam.pose().zoom;
        for i in 0..4 {
            let t = i as f64 * 0.05;
            inertia.record_zoom(start_zoom + velocity * t, pivot, t);
        }
        inertia.release_zoom(0.15);

        let sign = velocity.signum();
        let dt = 0.02;

        // Keep only the tail of displacements — the ticks right before the
        // floor clamps speed to zero, where an unclamped subtraction would
        // overshoot into reversed motion.
        let mut tail: VecDeque<f64> = VecDeque::new();
        let mut iterations = 0;
        loop {
            let before = cam.pose().zoom;
            let still_active = inertia.tick(&mut cam, dt);
            tail.push_back(cam.pose().zoom - before);
            if tail.len() > 5 {
                tail.pop_front();
            }

            iterations += 1;
            assert!(iterations < 1_000_000, "fling never stopped");
            if !still_active {
                break;
            }
        }

        for displacement in tail {
            if displacement != 0.0 {
                assert_eq!(
                    displacement.signum(),
                    sign,
                    "displacement reversed direction near stop"
                );
            }
        }
    }

    #[test]
    fn cancel_all_mid_fling_stops_ticking_and_leaves_camera_untouched() {
        let mut cam = camera();
        let mut inertia = Inertia::new();
        let velocity = DVec2::new(0.05, 0.0);
        for i in 0..4 {
            let t = i as f64 * 0.05;
            inertia.record_pan(DVec2::new(0.5, 0.5) + velocity * t, t);
        }
        inertia.release_pan(&cam, 0.15);

        assert!(
            inertia.tick(&mut cam, 0.02),
            "fling should be active before cancel"
        );

        inertia.cancel_all();
        let after_cancel = cam.pose().centre;
        let active = inertia.tick(&mut cam, 0.02);

        assert!(!active, "tick should report inactive after cancel_all");
        assert_eq!(
            cam.pose().centre,
            after_cancel,
            "camera moved after cancel_all"
        );
    }

    #[test]
    fn pan_fling_stops_within_a_floor_bounded_tick_count() {
        let mut cam = camera();
        let mut inertia = Inertia::new();
        let velocity = DVec2::new(0.05, 0.0);
        for i in 0..4 {
            let t = i as f64 * 0.05;
            inertia.record_pan(DVec2::new(0.5, 0.5) + velocity * t, t);
        }
        inertia.release_pan(&cam, 0.15);

        let dt = 0.02;
        let floor_world = Inertia::PAN_DECEL_FLOOR_PX_S2 / cam.scale();
        // Worst case, as if the exponential term contributed nothing: the
        // floor alone removes at least `floor_world * dt` of speed per tick,
        // so this many ticks is enough regardless of tau.
        let max_ticks = (velocity.length() / (floor_world * dt)).ceil() as u32 + 1;

        let mut ticks = 0;
        while inertia.tick(&mut cam, dt) {
            ticks += 1;
            assert!(
                ticks <= max_ticks,
                "fling outlasted the floor-only bound: ticks={ticks} max={max_ticks}"
            );
        }
    }

    #[test]
    fn pan_fling_direction_does_not_flip_as_the_floor_clamps_to_zero() {
        let mut cam = camera();
        let mut inertia = Inertia::new();
        let velocity = DVec2::new(0.05, 0.0);
        for i in 0..4 {
            let t = i as f64 * 0.05;
            inertia.record_pan(DVec2::new(0.5, 0.5) + velocity * t, t);
        }
        inertia.release_pan(&cam, 0.15);

        let direction = velocity.normalize();
        let dt = 0.02;

        // Keep only the tail of displacements — the ticks right before the
        // floor clamps speed to zero, where an unclamped subtraction would
        // overshoot into reversed motion.
        let mut tail: VecDeque<DVec2> = VecDeque::new();
        let mut iterations = 0;
        loop {
            let before = cam.pose().centre;
            let still_active = inertia.tick(&mut cam, dt);
            tail.push_back(cam.pose().centre - before);
            if tail.len() > 5 {
                tail.pop_front();
            }

            iterations += 1;
            assert!(iterations < 1_000_000, "fling never stopped");
            if !still_active {
                break;
            }
        }

        for displacement in tail {
            if displacement.length() > 0.0 {
                assert!(
                    displacement.normalize().dot(direction) >= 0.0,
                    "displacement reversed direction near stop: {displacement:?}"
                );
            }
        }
    }

    #[test]
    fn pan_start_gate_is_zoom_invariant() {
        // Same screen-space release speed at very different zooms should gate
        // identically: both start a fling, or neither does.
        let comfortably_above = Inertia::PAN_START_THRESHOLD_PX_S * 2.0;
        let comfortably_below = Inertia::PAN_START_THRESHOLD_PX_S * 0.5;

        for speed_px_s in [comfortably_above, comfortably_below] {
            let mut started_per_zoom = Vec::new();
            for zoom in [4.0, 18.0] {
                let mut cam = Camera::new(
                    Pose {
                        centre: DVec2::new(0.5, 0.5),
                        zoom,
                        bearing: 0.0,
                        pitch: 0.0,
                    },
                    Viewport::new(1000.0, 800.0),
                );
                let velocity = DVec2::new(speed_px_s / cam.scale(), 0.0);

                let mut inertia = Inertia::new();
                for i in 0..4 {
                    let t = i as f64 * 0.05;
                    inertia.record_pan(DVec2::new(0.5, 0.5) + velocity * t, t);
                }
                inertia.release_pan(&cam, 0.15);

                started_per_zoom.push(inertia.tick(&mut cam, 0.001));
            }
            assert_eq!(
                started_per_zoom[0], started_per_zoom[1],
                "release at {speed_px_s} px/s gated differently across zooms: {started_per_zoom:?}"
            );
        }
    }

    #[test]
    fn seeded_pan_fling_matches_a_released_fling_of_the_same_velocity() {
        let start = DVec2::new(0.5, 0.5);
        let screen_velocity = DVec2::new(
            Inertia::PAN_START_THRESHOLD_PX_S * 3.0,
            -Inertia::PAN_START_THRESHOLD_PX_S * 1.5,
        );

        let mut released_cam = camera();
        let mut released_inertia = Inertia::new();
        let world_velocity = screen_velocity / released_cam.scale();
        for i in 0..4 {
            let t = i as f64 * 0.05;
            released_inertia.record_pan(start + world_velocity * t, t);
        }
        released_inertia.release_pan(&released_cam, 0.15);

        let mut seeded_cam = camera();
        let mut seeded_inertia = Inertia::new();
        seeded_inertia.seed_fling(
            &seeded_cam,
            screen_velocity,
            0.0,
            0.0,
            0.0,
            DVec2::new(500.0, 400.0),
        );

        for dt in [0.02, 0.02, 0.05, 0.1, 0.02, 0.3] {
            released_inertia.tick(&mut released_cam, dt);
            seeded_inertia.tick(&mut seeded_cam, dt);
            assert!(
                (released_cam.pose().centre - seeded_cam.pose().centre).length() < 1e-9,
                "trajectories diverged: released={:?} seeded={:?}",
                released_cam.pose().centre,
                seeded_cam.pose().centre
            );
        }
    }

    #[test]
    fn seeded_rotate_fling_matches_a_released_fling_of_the_same_velocity() {
        let pivot = DVec2::new(300.0, 250.0);
        let omega = Inertia::ROTATE_START_THRESHOLD * 3.0;

        let mut released_cam = camera();
        let mut released_inertia = Inertia::new();
        for i in 0..4 {
            let t = i as f64 * 0.05;
            released_inertia.record_rotate(0.2 + omega * t, pivot, t);
        }
        released_inertia.release_rotate(0.15);

        let mut seeded_cam = camera();
        let mut seeded_inertia = Inertia::new();
        seeded_inertia.seed_fling(&seeded_cam, DVec2::ZERO, omega, 0.0, 0.0, pivot);

        for dt in [0.02, 0.02, 0.05, 0.1, 0.02] {
            released_inertia.tick(&mut released_cam, dt);
            seeded_inertia.tick(&mut seeded_cam, dt);
            assert!(
                (released_cam.pose().bearing - seeded_cam.pose().bearing).abs() < 1e-9,
                "bearing diverged: released={} seeded={}",
                released_cam.pose().bearing,
                seeded_cam.pose().bearing
            );
            assert!(
                (released_cam.pose().centre - seeded_cam.pose().centre).length() < 1e-9,
                "pivot re-pin diverged: released={:?} seeded={:?}",
                released_cam.pose().centre,
                seeded_cam.pose().centre
            );
        }
    }

    #[test]
    fn seeded_pitch_fling_matches_a_released_fling_of_the_same_velocity() {
        let rate = Inertia::PITCH_START_THRESHOLD * 3.0;

        let mut released_cam = camera();
        let mut released_inertia = Inertia::new();
        let start_pitch = released_cam.pose().pitch;
        for i in 0..4 {
            let t = i as f64 * 0.05;
            released_inertia.record_pitch(start_pitch + rate * t, t);
        }
        released_inertia.release_pitch(0.15);

        let mut seeded_cam = camera();
        let mut seeded_inertia = Inertia::new();
        seeded_inertia.seed_fling(
            &seeded_cam,
            DVec2::ZERO,
            0.0,
            0.0,
            rate,
            DVec2::new(500.0, 400.0),
        );

        for dt in [0.02, 0.02, 0.05, 0.1, 0.02] {
            released_inertia.tick(&mut released_cam, dt);
            seeded_inertia.tick(&mut seeded_cam, dt);
            assert!(
                (released_cam.pose().pitch - seeded_cam.pose().pitch).abs() < 1e-9,
                "pitch diverged: released={} seeded={}",
                released_cam.pose().pitch,
                seeded_cam.pose().pitch
            );
        }
    }

    #[test]
    fn seeded_zoom_fling_matches_a_released_fling_of_the_same_velocity() {
        let pivot = DVec2::new(500.0, 400.0);
        let rate = Inertia::ZOOM_START_THRESHOLD * 3.0;

        let mut released_cam = zoom_test_camera();
        let mut released_inertia = Inertia::new();
        let start_zoom = released_cam.pose().zoom;
        for i in 0..4 {
            let t = i as f64 * 0.05;
            released_inertia.record_zoom(start_zoom + rate * t, pivot, t);
        }
        released_inertia.release_zoom(0.15);

        let mut seeded_cam = zoom_test_camera();
        let mut seeded_inertia = Inertia::new();
        seeded_inertia.seed_fling(&seeded_cam, DVec2::ZERO, 0.0, rate, 0.0, pivot);

        for dt in [0.02, 0.02, 0.05, 0.1, 0.02] {
            released_inertia.tick(&mut released_cam, dt);
            seeded_inertia.tick(&mut seeded_cam, dt);
            assert!(
                (released_cam.pose().zoom - seeded_cam.pose().zoom).abs() < 1e-9,
                "zoom diverged: released={} seeded={}",
                released_cam.pose().zoom,
                seeded_cam.pose().zoom
            );
            assert!(
                (released_cam.pose().centre - seeded_cam.pose().centre).length() < 1e-9,
                "pivot re-pin diverged: released={:?} seeded={:?}",
                released_cam.pose().centre,
                seeded_cam.pose().centre
            );
        }
    }

    #[test]
    fn seeded_fling_matches_a_released_fling_across_all_axes_combined() {
        let pivot = DVec2::new(420.0, 260.0);
        let pan_screen = DVec2::new(
            Inertia::PAN_START_THRESHOLD_PX_S * 2.0,
            -Inertia::PAN_START_THRESHOLD_PX_S * 1.2,
        );
        let omega = Inertia::ROTATE_START_THRESHOLD * 2.5;
        let zoom_rate = Inertia::ZOOM_START_THRESHOLD * 2.5;
        let pitch_rate = Inertia::PITCH_START_THRESHOLD * 2.5;

        let mut released_cam = zoom_test_camera();
        let mut released_inertia = Inertia::new();
        let pan_world = pan_screen / released_cam.scale();
        let start_centre = released_cam.pose().centre;
        let start_zoom = released_cam.pose().zoom;
        let start_pitch = released_cam.pose().pitch;
        for i in 0..4 {
            let t = i as f64 * 0.05;
            released_inertia.record_pan(start_centre + pan_world * t, t);
            released_inertia.record_rotate(omega * t, pivot, t);
            released_inertia.record_pitch(start_pitch + pitch_rate * t, t);
            released_inertia.record_zoom(start_zoom + zoom_rate * t, pivot, t);
        }
        released_inertia.release_pan(&released_cam, 0.15);
        released_inertia.release_rotate(0.15);
        released_inertia.release_pitch(0.15);
        released_inertia.release_zoom(0.15);

        let mut seeded_cam = zoom_test_camera();
        let mut seeded_inertia = Inertia::new();
        seeded_inertia.seed_fling(&seeded_cam, pan_screen, omega, zoom_rate, pitch_rate, pivot);

        for dt in [0.02, 0.02, 0.05, 0.1, 0.02, 0.3] {
            released_inertia.tick(&mut released_cam, dt);
            seeded_inertia.tick(&mut seeded_cam, dt);
            let r = released_cam.pose();
            let s = seeded_cam.pose();
            assert!((r.centre - s.centre).length() < 1e-9, "centre diverged");
            assert!((r.zoom - s.zoom).abs() < 1e-9, "zoom diverged");
            assert!((r.bearing - s.bearing).abs() < 1e-9, "bearing diverged");
            assert!((r.pitch - s.pitch).abs() < 1e-9, "pitch diverged");
        }
    }

    #[test]
    fn seed_fling_zero_velocity_starts_no_fling_on_that_axis() {
        let mut cam = zoom_test_camera();
        let mut inertia = Inertia::new();
        let pivot = DVec2::new(500.0, 400.0);

        // Only the zoom axis is seeded; pan/rotate/pitch are all zero.
        let zoom_rate = Inertia::ZOOM_START_THRESHOLD * 3.0;
        inertia.seed_fling(&cam, DVec2::ZERO, 0.0, zoom_rate, 0.0, pivot);

        let before = cam.pose();
        inertia.tick(&mut cam, 0.02);
        let after = cam.pose();

        assert!(
            (after.centre - before.centre).length() < 1e-9,
            "zero pan must not fling"
        );
        assert_eq!(after.bearing, before.bearing, "zero bearing must not fling");
        assert_eq!(after.pitch, before.pitch, "zero pitch must not fling");
        assert_ne!(after.zoom, before.zoom, "nonzero zoom must fling");
    }

    #[test]
    fn cancel_all_stops_a_seeded_fling_and_leaves_camera_untouched() {
        let mut cam = camera();
        let mut inertia = Inertia::new();
        let screen_velocity = DVec2::new(Inertia::PAN_START_THRESHOLD_PX_S * 3.0, 0.0);
        inertia.seed_fling(
            &cam,
            screen_velocity,
            0.0,
            0.0,
            0.0,
            DVec2::new(500.0, 400.0),
        );

        assert!(
            inertia.tick(&mut cam, 0.02),
            "seeded fling should be active before cancel"
        );

        inertia.cancel_all();
        let after_cancel = cam.pose().centre;
        let active = inertia.tick(&mut cam, 0.02);

        assert!(!active, "tick should report inactive after cancel_all");
        assert_eq!(
            cam.pose().centre,
            after_cancel,
            "camera moved after cancel_all"
        );
    }

    #[test]
    fn seeded_fling_is_cancelled_by_a_new_gesture_same_as_a_released_fling() {
        let mut cam = camera();
        let mut inertia = Inertia::new();
        let mut touch = crate::input::TouchController::new();

        let screen_velocity = DVec2::new(Inertia::PAN_START_THRESHOLD_PX_S * 3.0, 0.0);
        inertia.seed_fling(
            &cam,
            screen_velocity,
            0.0,
            0.0,
            0.0,
            DVec2::new(500.0, 400.0),
        );

        assert!(
            inertia.tick(&mut cam, 0.02),
            "seeded fling should be active before a new gesture starts"
        );

        // A new gesture starting (a finger touching down) cancels it, exactly
        // as it would a released fling -- see input.rs's
        // fast_drag_then_release_flings_and_a_new_gesture_cancels_it.
        touch.touch_down(1, DVec2::new(100.0, 100.0), 0.1, &mut cam, &mut inertia);
        let settled = cam.pose().centre;
        let still_active = inertia.tick(&mut cam, 0.02);

        assert!(!still_active, "a new gesture must cancel the seeded fling");
        assert_eq!(
            cam.pose().centre,
            settled,
            "camera moved after cancellation"
        );
    }
}
