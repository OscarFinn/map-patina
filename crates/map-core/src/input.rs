//! Multi-touch gesture policy: raw pointer tracking -> `Camera`/`Inertia` dispatch.
//!
//! Gesture is selected by pointer count: 1 finger pans; 2 (or more — see
//! `recompute_gesture`) classify once as pitch or pan+zoom+rotate ("transform"),
//! latched until the count changes. Any pointer-count change re-anchors every
//! gesture from scratch (`recompute_gesture`, called nowhere else) so no delta
//! ever spans a transition — same invariant as the spike's `TouchController`.

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

use glam::DVec2;

use crate::camera::Camera;
use crate::inertia::Inertia;

/// Two-finger classification requires at least one finger to clear this much
/// cumulative displacement (px) since the episode began before deciding —
/// filters out hold jitter. Starting value — tuned on device.
const CLASSIFY_MIN_DISPLACEMENT_PX: f64 = 6.0;

/// Per-finger vertical:horizontal displacement ratio required for pitch.
/// Starting value — tuned on device.
const PITCH_VERTICAL_DOMINANCE: f64 = 2.0;

/// Max span drift (fraction of the episode's starting span) allowed for
/// pitch — a real pinch fails this immediately. Starting value — tuned on
/// device.
const PITCH_SPAN_DRIFT_FRAC: f64 = 0.15;

/// Max pair-angle drift (degrees) from the episode's starting angle allowed
/// for pitch — a real rotate fails this immediately. Starting value — tuned
/// on device.
const PITCH_ANGLE_DRIFT_DEG: f64 = 5.0;

/// Cumulative pair-angle delta (degrees) since transform classification that
/// unlocks bearing; one-way per episode. Starting value — tuned on device.
const ROTATE_LOCK_IN_DEG: f64 = 10.0;

/// Wraps an angle delta to `(-PI, PI]` — shortest-arc signed difference.
fn wrap_angle(delta: f64) -> f64 {
    (delta + PI).rem_euclid(TAU) - PI
}

fn centroid_y(a: DVec2, b: DVec2) -> f64 {
    (a.y + b.y) / 2.0
}

/// One active gesture. `Idle`/`Pan` mirror the spike; `TwoFinger` replaces its
/// two-finger arm and three-finger pitch stand-in (deleted — see the module
/// doc and the parent brief's gate).
enum Gesture {
    Idle,
    Pan { anchor: DVec2 },
    TwoFinger(TwoFingerState),
}

/// A two-finger (or more — see `recompute_gesture`) episode's state: the
/// pointer pair's positions when the episode began, used by `classify`'s
/// cumulative deltas, plus the current mode.
struct TwoFingerState {
    start_a: DVec2,
    start_b: DVec2,
    mode: TwoFingerMode,
}

/// A two-finger episode's mode, decided once by `classify` and latched until
/// the pointer count changes.
enum TwoFingerMode {
    /// Not yet classified: fingers may move without driving the camera.
    Classifying,
    /// Parallel vertical drag: drives pitch only.
    Pitch { centroid_from: f64 },
    /// Pan + zoom live immediately (spike's single-pin two-finger arm);
    /// bearing frozen until `cumulative_angle` crosses the lock-in threshold,
    /// then live (one-way) for the rest of the episode.
    Transform {
        anchor: DVec2,
        prev_span: f64,
        prev_angle: f64,
        bearing_locked: bool,
        cumulative_angle: f64,
    },
}

enum Classification {
    Pitch,
    Transform,
}

/// Decides pitch vs transform from cumulative per-finger displacement since
/// the episode began. `None` while every finger's displacement is still under
/// `CLASSIFY_MIN_DISPLACEMENT_PX` — holding fingers without moving must not
/// force a decision.
fn classify(start_a: DVec2, start_b: DVec2, a: DVec2, b: DVec2) -> Option<Classification> {
    let disp_a = a - start_a;
    let disp_b = b - start_b;
    // Both fingers, not just one: touch events arrive one pointer at a time,
    // so gating on the max would decide (wrongly, as transform) the instant
    // the first finger alone crosses the floor, before the second has moved
    // at all to confirm or deny "both fingers move parallel".
    if disp_a.length().min(disp_b.length()) < CLASSIFY_MIN_DISPLACEMENT_PX {
        return None;
    }

    let vertical_dominance = |d: DVec2| d.y.abs() / d.x.abs().max(1e-6);
    let same_vertical_direction = disp_a.y.signum() == disp_b.y.signum();
    let both_vertical = vertical_dominance(disp_a) >= PITCH_VERTICAL_DOMINANCE
        && vertical_dominance(disp_b) >= PITCH_VERTICAL_DOMINANCE;

    let start_span = (start_b - start_a).length();
    let span = (b - a).length();
    let span_drift = (span - start_span).abs() / start_span.max(1e-6);

    let start_angle = (start_b.y - start_a.y).atan2(start_b.x - start_a.x);
    let angle = (b.y - a.y).atan2(b.x - a.x);
    let angle_drift = wrap_angle(angle - start_angle).abs();

    if same_vertical_direction
        && both_vertical
        && span_drift < PITCH_SPAN_DRIFT_FRAC
        && angle_drift < PITCH_ANGLE_DRIFT_DEG.to_radians()
    {
        Some(Classification::Pitch)
    } else {
        Some(Classification::Transform)
    }
}

impl TwoFingerState {
    /// Applies one move of the current pair `(a, b)` per the episode's mode.
    fn on_move(&mut self, a: DVec2, b: DVec2, camera: &mut Camera, inertia: &mut Inertia, t: f64) {
        match &mut self.mode {
            TwoFingerMode::Classifying => {
                let Some(classification) = classify(self.start_a, self.start_b, a, b) else {
                    return;
                };
                // The new mode's baseline is the *current* pair, not the
                // episode start — classification itself must consume no
                // delta (the pre-classification accumulation never reaches
                // the camera).
                self.mode = match classification {
                    Classification::Pitch => TwoFingerMode::Pitch {
                        centroid_from: centroid_y(a, b),
                    },
                    Classification::Transform => {
                        let mid = (a + b) / 2.0;
                        TwoFingerMode::Transform {
                            anchor: camera.screen_to_ground_pan(mid.x, mid.y),
                            prev_span: (b - a).length(),
                            prev_angle: (b.y - a.y).atan2(b.x - a.x),
                            bearing_locked: true,
                            cumulative_angle: 0.0,
                        }
                    }
                };
            }
            TwoFingerMode::Pitch { centroid_from } => {
                let cy = centroid_y(a, b);
                camera.pitch_by(cy - *centroid_from);
                inertia.record_pitch(camera.pose().pitch, t);
                *centroid_from = cy;
            }
            TwoFingerMode::Transform {
                anchor,
                prev_span,
                prev_angle,
                bearing_locked,
                cumulative_angle,
            } => {
                let mid = (a + b) / 2.0;
                let span = (b - a).length();
                let angle = (b.y - a.y).atan2(b.x - a.x);

                if span > 1e-6 && *prev_span > 1e-6 {
                    camera.zoom_by_raw((span / *prev_span).log2());
                }

                let dtheta = wrap_angle(angle - *prev_angle);
                if *bearing_locked {
                    *cumulative_angle += dtheta;
                    if cumulative_angle.abs() >= ROTATE_LOCK_IN_DEG.to_radians() {
                        // Unlocks now; only this move's own delta is applied —
                        // the frozen portion is discarded, not caught up, so
                        // unlocking never produces a visible jump.
                        *bearing_locked = false;
                        camera.rotate_by(dtheta);
                        inertia.record_rotate(camera.pose().bearing, mid, t);
                    }
                } else {
                    camera.rotate_by(dtheta);
                    inertia.record_rotate(camera.pose().bearing, mid, t);
                }

                // Re-pin: makes zoom/rotate read as "about the midpoint",
                // same trick as the spike's single `drag_to` call.
                camera.drag_to(mid.x, mid.y, *anchor);
                inertia.record_pan(camera.pose().centre, t);

                *prev_span = span;
                *prev_angle = angle;
            }
        }
    }
}

/// Tracks active touch pointers (logical px) and dispatches gesture policy
/// onto a `Camera`/`Inertia` pair. One per `MapEngine` — no rendering state of
/// its own, just pointer bookkeeping.
///
/// `BTreeMap` (not `HashMap`) is deliberate: "first"/"second" finger must mean
/// the same finger across a gesture's down event and every following move, so
/// span/angle deltas don't randomly flip sign — sorting by pointer id gives
/// that for free without recording arrival order.
pub struct TouchController {
    pointers: BTreeMap<i64, DVec2>,
    gesture: Gesture,
}

impl Default for TouchController {
    fn default() -> Self {
        Self::new()
    }
}

impl TouchController {
    pub fn new() -> Self {
        TouchController {
            pointers: BTreeMap::new(),
            gesture: Gesture::Idle,
        }
    }

    /// A new pointer touched down. `pos` is logical px. Cancels any active
    /// fling — a touch during a fling stops map movement.
    pub fn touch_down(
        &mut self,
        id: i64,
        pos: DVec2,
        _t: f64,
        camera: &mut Camera,
        inertia: &mut Inertia,
    ) {
        inertia.cancel_all();
        self.pointers.insert(id, pos);
        self.recompute_gesture(camera);
    }

    /// An existing pointer moved. No-op if `id` isn't currently down (a stray
    /// move that arrived before its down, or after this pointer's up) — never
    /// invents a pointer, never changes pointer count, so never re-anchors.
    pub fn touch_move(
        &mut self,
        id: i64,
        pos: DVec2,
        t: f64,
        camera: &mut Camera,
        inertia: &mut Inertia,
    ) {
        let Some(p) = self.pointers.get_mut(&id) else {
            return;
        };
        *p = pos;

        match &mut self.gesture {
            Gesture::Idle => {}
            Gesture::Pan { anchor } => {
                camera.drag_to(pos.x, pos.y, *anchor);
                inertia.record_pan(camera.pose().centre, t);
            }
            Gesture::TwoFinger(state) => {
                // Only the first two ids (BTreeMap order) drive the gesture —
                // a 3rd+ finger's position is tracked above but never read
                // here, so its moves are no-ops for the camera.
                let mut fingers = self.pointers.values();
                let a = *fingers.next().expect("TwoFinger implies >= 2 pointers");
                let b = *fingers.next().expect("TwoFinger implies >= 2 pointers");
                state.on_move(a, b, camera, inertia, t);
            }
        }
    }

    /// A pointer lifted normally. Fewer-fingers-remaining re-anchors; lifting
    /// the last finger triggers inertia's release-estimation.
    pub fn touch_up(&mut self, id: i64, t: f64, camera: &mut Camera, inertia: &mut Inertia) {
        self.pointers.remove(&id);
        if self.pointers.is_empty() {
            // Harmless to call all three regardless of which mode was active:
            // each gates on its own recorded samples, and `cancel_all` at this
            // episode's `touch_down` already cleared any stale ones.
            inertia.release_pan(camera, t);
            inertia.release_rotate(t);
            inertia.release_pitch(t);
        }
        self.recompute_gesture(camera);
    }

    /// A pointer was cancelled (e.g. the OS reclaimed it for a system
    /// gesture). Same handling as a normal lift — nothing here depends on the
    /// up/cancel distinction.
    pub fn touch_cancel(&mut self, id: i64, t: f64, camera: &mut Camera, inertia: &mut Inertia) {
        self.touch_up(id, t, camera, inertia);
    }

    /// Re-captures every anchor/span/angle from the *current* pointer set and
    /// camera state. Called on every pointer count change (never on move) so
    /// no gesture delta ever spans a transition.
    ///
    /// 3+ fingers: simplest rule that keeps this invariant — reuse the
    /// two-finger episode over the first two ids (BTreeMap order); extra
    /// fingers are tracked but ignored (see `touch_move`).
    fn recompute_gesture(&mut self, camera: &Camera) {
        self.gesture = match self.pointers.len() {
            0 => Gesture::Idle,
            1 => {
                let pos = *self.pointers.values().next().expect("len == 1");
                Gesture::Pan {
                    anchor: camera.screen_to_ground_pan(pos.x, pos.y),
                }
            }
            _ => {
                let mut fingers = self.pointers.values();
                let a = *fingers.next().expect("len >= 2");
                let b = *fingers.next().expect("len >= 2");
                Gesture::TwoFinger(TwoFingerState {
                    start_a: a,
                    start_b: b,
                    mode: TwoFingerMode::Classifying,
                })
            }
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{Pose, Viewport};

    fn test_camera() -> Camera {
        Camera::new(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 18.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            Viewport::new(800.0, 600.0),
        )
    }

    /// Two finger positions with the given midpoint, span and pair-angle —
    /// lets rotate-lock-in tests dial in an exact cumulative angle.
    fn pair_at(mid: DVec2, span: f64, angle_rad: f64) -> (DVec2, DVec2) {
        let r = span / 2.0;
        let offset = DVec2::new(angle_rad.cos(), angle_rad.sin()) * r;
        (mid - offset, mid + offset)
    }

    /// Adding a second finger (a pure count transition, no move) must not
    /// move the camera. `screen_to_ground_pan` is a pure function of camera
    /// state + screen point, so probing it before/after is an indirect but
    /// exact check that nothing in the pose changed.
    #[test]
    fn one_to_two_finger_transition_does_not_move_camera() {
        let mut camera = test_camera();
        let mut inertia = Inertia::new();
        let mut touch = TouchController::new();

        let probe = DVec2::new(400.0, 300.0);
        let before = camera.screen_to_ground_pan(probe.x, probe.y);

        touch.touch_down(1, DVec2::new(300.0, 300.0), 0.0, &mut camera, &mut inertia);
        touch.touch_down(2, DVec2::new(500.0, 300.0), 0.0, &mut camera, &mut inertia);

        let after = camera.screen_to_ground_pan(probe.x, probe.y);
        assert_eq!(before, after);
    }

    /// Pinch (classifies transform), lift one finger, and the remaining
    /// finger must not have accumulated any stale delta — the classic
    /// jump-on-lift bug if the pan anchor weren't recaptured on lift.
    #[test]
    fn lifting_a_finger_mid_pinch_does_not_jump_on_the_next_move() {
        let mut camera = test_camera();
        let mut inertia = Inertia::new();
        let mut touch = TouchController::new();

        touch.touch_down(1, DVec2::new(300.0, 300.0), 0.0, &mut camera, &mut inertia);
        touch.touch_down(2, DVec2::new(500.0, 300.0), 0.0, &mut camera, &mut inertia);

        // An actual pinch: spread + rotate — classifies transform, then
        // changes zoom/bearing/centre.
        touch.touch_move(1, DVec2::new(250.0, 320.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(560.0, 260.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(1, DVec2::new(220.0, 340.0), 0.04, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(590.0, 230.0), 0.04, &mut camera, &mut inertia);

        touch.touch_up(2, 0.05, &mut camera, &mut inertia);

        let remaining = DVec2::new(220.0, 340.0);
        let before = camera.screen_to_ground_pan(remaining.x, remaining.y);
        // A "move" that reports the same position the finger is already at.
        touch.touch_move(1, remaining, 0.06, &mut camera, &mut inertia);
        let after = camera.screen_to_ground_pan(remaining.x, remaining.y);

        assert!(
            (before - after).length() < 1e-9,
            "camera jumped on lift: {before:?} -> {after:?}"
        );
    }

    /// Single-finger pan pins the world point under the finger.
    #[test]
    fn single_finger_pan_pins_world_point_under_finger() {
        let mut camera = test_camera();
        let mut inertia = Inertia::new();
        let mut touch = TouchController::new();

        let start = DVec2::new(300.0, 300.0);
        touch.touch_down(1, start, 0.0, &mut camera, &mut inertia);
        let anchor = camera.screen_to_ground_pan(start.x, start.y);

        let moved = DVec2::new(340.0, 260.0);
        touch.touch_move(1, moved, 0.02, &mut camera, &mut inertia);

        let now = camera.screen_to_ground_pan(moved.x, moved.y);
        assert!((now - anchor).length() < 1e-9);
    }

    /// Both fingers dragging straight up together (span/angle unchanged)
    /// classifies as pitch and drives pitch only.
    #[test]
    fn parallel_vertical_drag_classifies_as_pitch_and_drives_only_pitch() {
        let mut camera = test_camera();
        let mut inertia = Inertia::new();
        let mut touch = TouchController::new();

        touch.touch_down(1, DVec2::new(300.0, 380.0), 0.0, &mut camera, &mut inertia);
        touch.touch_down(2, DVec2::new(500.0, 380.0), 0.0, &mut camera, &mut inertia);

        let start_zoom = camera.pose().zoom;
        let start_bearing = camera.pose().bearing;
        let start_centre = camera.pose().centre;

        // First move (up 40px, past the classify threshold) decides the mode
        // but consumes no delta.
        touch.touch_move(1, DVec2::new(300.0, 340.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(500.0, 340.0), 0.02, &mut camera, &mut inertia);
        assert_eq!(
            camera.pose().pitch,
            0.0,
            "classification itself must not pitch"
        );

        // Second move (further up) is now live in pitch mode.
        touch.touch_move(1, DVec2::new(300.0, 300.0), 0.04, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(500.0, 300.0), 0.04, &mut camera, &mut inertia);

        assert!(camera.pose().pitch > 0.0, "expected pitch to increase");
        assert_eq!(camera.pose().zoom, start_zoom, "pitch mode must not zoom");
        assert_eq!(
            camera.pose().bearing,
            start_bearing,
            "pitch mode must not rotate"
        );
        assert_eq!(
            camera.pose().centre,
            start_centre,
            "pitch mode must not pan"
        );
    }

    /// A horizontal spread (a pinch, not a parallel vertical drag) classifies
    /// as transform and drives pan/zoom, leaving pitch untouched.
    #[test]
    fn horizontal_spread_classifies_as_transform_and_drives_pan_zoom() {
        let mut camera = test_camera();
        let mut inertia = Inertia::new();
        let mut touch = TouchController::new();

        touch.touch_down(1, DVec2::new(350.0, 300.0), 0.0, &mut camera, &mut inertia);
        touch.touch_down(2, DVec2::new(450.0, 300.0), 0.0, &mut camera, &mut inertia);

        touch.touch_move(1, DVec2::new(300.0, 300.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(500.0, 300.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(1, DVec2::new(250.0, 300.0), 0.04, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(550.0, 300.0), 0.04, &mut camera, &mut inertia);

        assert_eq!(camera.pose().pitch, 0.0, "transform mode must not pitch");
        assert_ne!(camera.pose().zoom, 18.0, "expected the spread to zoom");
    }

    /// Once latched, a later move that looks pitch-like (parallel vertical)
    /// must not reclassify a transform episode into pitch.
    #[test]
    fn latch_holds_transform_despite_later_pitch_like_motion() {
        let mut camera = test_camera();
        let mut inertia = Inertia::new();
        let mut touch = TouchController::new();

        touch.touch_down(1, DVec2::new(350.0, 300.0), 0.0, &mut camera, &mut inertia);
        touch.touch_down(2, DVec2::new(450.0, 300.0), 0.0, &mut camera, &mut inertia);
        // Classifies transform via a horizontal spread.
        touch.touch_move(1, DVec2::new(300.0, 300.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(500.0, 300.0), 0.02, &mut camera, &mut inertia);

        // Now move both fingers straight down together — pitch-shaped, but
        // the episode is already latched as transform.
        touch.touch_move(1, DVec2::new(300.0, 340.0), 0.04, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(500.0, 340.0), 0.04, &mut camera, &mut inertia);

        assert_eq!(
            camera.pose().pitch,
            0.0,
            "latch must not reclassify into pitch"
        );
    }

    /// Cumulative pair-angle wobble below the lock-in threshold leaves
    /// bearing exactly unchanged; crossing it rotates, and it stays unlocked
    /// (live) for the rest of the episode.
    #[test]
    fn rotate_stays_frozen_below_lock_in_then_unlocks_past_threshold() {
        let mut camera = test_camera();
        let mut inertia = Inertia::new();
        let mut touch = TouchController::new();
        let mid = DVec2::new(400.0, 300.0);
        let span = 300.0;

        let (a0, b0) = pair_at(mid, span, 0.0_f64.to_radians());
        touch.touch_down(1, a0, 0.0, &mut camera, &mut inertia);
        touch.touch_down(2, b0, 0.0, &mut camera, &mut inertia);

        // Classifies transform via a horizontal spread (span drift), angle
        // unchanged at 0 deg.
        let (a1, b1) = pair_at(mid, span + 60.0, 0.0_f64.to_radians());
        touch.touch_move(1, a1, 0.02, &mut camera, &mut inertia);
        touch.touch_move(2, b1, 0.02, &mut camera, &mut inertia);

        let start_bearing = camera.pose().bearing;

        // 3 deg: below the 10 deg lock-in.
        let (a2, b2) = pair_at(mid, span + 60.0, 3.0_f64.to_radians());
        touch.touch_move(1, a2, 0.04, &mut camera, &mut inertia);
        touch.touch_move(2, b2, 0.04, &mut camera, &mut inertia);
        assert_eq!(
            camera.pose().bearing,
            start_bearing,
            "sub-threshold wobble must leave bearing exactly unchanged"
        );

        // 9 deg cumulative: still below the 10 deg lock-in.
        let (a3, b3) = pair_at(mid, span + 60.0, 9.0_f64.to_radians());
        touch.touch_move(1, a3, 0.06, &mut camera, &mut inertia);
        touch.touch_move(2, b3, 0.06, &mut camera, &mut inertia);
        assert_eq!(
            camera.pose().bearing,
            start_bearing,
            "still below the lock-in threshold, bearing must stay exactly unchanged"
        );

        // 15 deg cumulative: crosses the 10 deg lock-in — rotation begins.
        let (a4, b4) = pair_at(mid, span + 60.0, 15.0_f64.to_radians());
        touch.touch_move(1, a4, 0.08, &mut camera, &mut inertia);
        touch.touch_move(2, b4, 0.08, &mut camera, &mut inertia);
        let unlocked_bearing = camera.pose().bearing;
        assert_ne!(
            unlocked_bearing, start_bearing,
            "crossing lock-in must rotate"
        );

        // 20 deg cumulative: unlocked, so this keeps rotating live.
        let (a5, b5) = pair_at(mid, span + 60.0, 20.0_f64.to_radians());
        touch.touch_move(1, a5, 0.10, &mut camera, &mut inertia);
        touch.touch_move(2, b5, 0.10, &mut camera, &mut inertia);
        assert_ne!(
            camera.pose().bearing,
            unlocked_bearing,
            "expected rotation to stay live after unlocking"
        );
    }

    /// Pinching well past both zoom limits lands exactly on the clamp value
    /// (camera's `MIN_ZOOM`/`MAX_ZOOM`, 14.5/22.0).
    #[test]
    fn pinch_zoom_clamps_exactly_at_both_limits() {
        let mut camera = test_camera();
        let mut inertia = Inertia::new();
        let mut touch = TouchController::new();

        touch.touch_down(1, DVec2::new(350.0, 300.0), 0.0, &mut camera, &mut inertia);
        touch.touch_down(2, DVec2::new(450.0, 300.0), 0.0, &mut camera, &mut inertia);
        // Classifies transform (span drift), then a huge spread blows past MAX_ZOOM.
        touch.touch_move(1, DVec2::new(300.0, 300.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(500.0, 300.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(1, DVec2::new(1.0, 300.0), 0.04, &mut camera, &mut inertia);
        touch.touch_move(
            2,
            DVec2::new(100_000.0, 300.0),
            0.04,
            &mut camera,
            &mut inertia,
        );
        assert_eq!(camera.pose().zoom, 22.0);

        touch.touch_up(1, 0.05, &mut camera, &mut inertia);
        touch.touch_up(2, 0.05, &mut camera, &mut inertia);

        // Fresh episode: pinch together to blow past MIN_ZOOM.
        touch.touch_down(1, DVec2::new(100.0, 300.0), 0.1, &mut camera, &mut inertia);
        touch.touch_down(2, DVec2::new(700.0, 300.0), 0.1, &mut camera, &mut inertia);
        touch.touch_move(1, DVec2::new(150.0, 300.0), 0.12, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(650.0, 300.0), 0.12, &mut camera, &mut inertia);
        touch.touch_move(
            1,
            DVec2::new(399.9999, 300.0),
            0.14,
            &mut camera,
            &mut inertia,
        );
        touch.touch_move(
            2,
            DVec2::new(400.0001, 300.0),
            0.14,
            &mut camera,
            &mut inertia,
        );
        assert_eq!(camera.pose().zoom, 14.5);
    }

    /// A 3rd+ finger is tracked but must not affect the gesture: the same
    /// two-finger sequence produces an identical camera pose whether or not a
    /// wildly-moving 3rd pointer is also present.
    #[test]
    fn third_finger_does_not_affect_two_finger_gesture() {
        let mut without_extra = test_camera();
        let mut inertia_a = Inertia::new();
        let mut touch_a = TouchController::new();

        let mut with_extra = test_camera();
        let mut inertia_b = Inertia::new();
        let mut touch_b = TouchController::new();

        touch_a.touch_down(
            1,
            DVec2::new(300.0, 300.0),
            0.0,
            &mut without_extra,
            &mut inertia_a,
        );
        touch_a.touch_down(
            2,
            DVec2::new(500.0, 300.0),
            0.0,
            &mut without_extra,
            &mut inertia_a,
        );

        touch_b.touch_down(
            1,
            DVec2::new(300.0, 300.0),
            0.0,
            &mut with_extra,
            &mut inertia_b,
        );
        touch_b.touch_down(
            2,
            DVec2::new(500.0, 300.0),
            0.0,
            &mut with_extra,
            &mut inertia_b,
        );
        touch_b.touch_down(
            3,
            DVec2::new(700.0, 700.0),
            0.0,
            &mut with_extra,
            &mut inertia_b,
        );

        touch_a.touch_move(
            1,
            DVec2::new(260.0, 320.0),
            0.02,
            &mut without_extra,
            &mut inertia_a,
        );
        touch_a.touch_move(
            2,
            DVec2::new(560.0, 260.0),
            0.02,
            &mut without_extra,
            &mut inertia_a,
        );

        touch_b.touch_move(
            1,
            DVec2::new(260.0, 320.0),
            0.02,
            &mut with_extra,
            &mut inertia_b,
        );
        touch_b.touch_move(
            2,
            DVec2::new(560.0, 260.0),
            0.02,
            &mut with_extra,
            &mut inertia_b,
        );
        touch_b.touch_move(
            3,
            DVec2::new(10.0, 10.0),
            0.02,
            &mut with_extra,
            &mut inertia_b,
        );

        // Epsilon, not exact equality: two independently-run chains of
        // otherwise-identical float ops can differ by an ULP or two under
        // FMA contraction, even with no semantic difference.
        assert!((without_extra.pose().centre - with_extra.pose().centre).length() < 1e-9);
        assert!((without_extra.pose().zoom - with_extra.pose().zoom).abs() < 1e-9);
        assert!((without_extra.pose().bearing - with_extra.pose().bearing).abs() < 1e-9);
    }

    /// A fast one-finger drag then release leaves a pan fling active; a new
    /// gesture starting (a second finger touching down) cancels it.
    #[test]
    fn fast_drag_then_release_flings_and_a_new_gesture_cancels_it() {
        let mut camera = test_camera();
        let mut inertia = Inertia::new();
        let mut touch = TouchController::new();

        touch.touch_down(1, DVec2::new(400.0, 300.0), 0.0, &mut camera, &mut inertia);
        // 50px per 20ms = 2500px/s, well above the pan fling start threshold.
        touch.touch_move(1, DVec2::new(450.0, 300.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(1, DVec2::new(500.0, 300.0), 0.04, &mut camera, &mut inertia);
        touch.touch_move(1, DVec2::new(550.0, 300.0), 0.06, &mut camera, &mut inertia);
        touch.touch_up(1, 0.08, &mut camera, &mut inertia);

        let before = camera.pose().centre;
        let active = inertia.tick(&mut camera, 0.02);
        assert!(active, "expected a pan fling to start on release");
        assert_ne!(
            camera.pose().centre,
            before,
            "expected the fling to move the camera"
        );

        // A new gesture starting cancels the active fling.
        touch.touch_down(2, DVec2::new(100.0, 100.0), 0.1, &mut camera, &mut inertia);
        let settled = camera.pose().centre;
        let still_active = inertia.tick(&mut camera, 0.02);
        assert!(!still_active, "gesture start must cancel the active fling");
        assert_eq!(
            camera.pose().centre,
            settled,
            "camera must not move after cancellation"
        );
    }
}
