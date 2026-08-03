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
const PITCH_ANGLE_DRIFT_DEG: f64 = 10.0;

/// Cumulative pair-angle delta (degrees) since transform classification that
/// unlocks bearing; one-way per episode. Starting value — tuned on device.
const ROTATE_LOCK_IN_DEG: f64 = 10.0;

/// Hold (seconds) a pitch-downgraded survivor finger must stay down before its
/// movement registers as pan at all — the tail of a staggered pitch release is
/// pitch residue, not pan intent. Starting value — tuned on device.
const PITCH_RESIDUE_HOLD_S: f64 = 0.2;

/// Hold (seconds) a transform survivor keeps driving the episode against the
/// lifted finger's ghost — a staggered pinch release's tail reads as more
/// zoom/rotate, never as pan, and the flings wait for the real end. Held past
/// this, the survivor converts to a deliberate pan. Starting value — tuned on
/// device.
const TRANSFORM_RESIDUE_HOLD_S: f64 = 0.2;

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
    /// One finger: anchored pan.
    Pan {
        anchor: DVec2,
    },
    /// One finger surviving a pitch episode: inert (no pan, no samples) until
    /// it holds `PITCH_RESIDUE_HOLD_S`, then promotes to `Pan` (`touch_move`).
    PitchResidue {
        since: f64,
    },
    /// One finger surviving a transform episode: the lifted finger lives on as
    /// a frozen `ghost` and the survivor keeps driving the episode, so a
    /// staggered release's tail stays zoom/rotate and the flings release at
    /// the true end (`touch_up`) with sample continuity. Past
    /// `TRANSFORM_RESIDUE_HOLD_S` it converts to a deliberate `Pan`.
    /// `ghost_is_first` preserves the pair's BTreeMap-order identity so
    /// span/angle deltas keep their sign.
    TransformResidue {
        state: TwoFingerState,
        ghost: DVec2,
        ghost_is_first: bool,
        since: f64,
    },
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
                // Inherited-fling cancellation: a fling released by whatever
                // episode ended just before this one must not survive into a
                // new two-finger episode. Idempotent and cheap, so it just
                // runs on every classifying move rather than needing a flag.
                inertia.cancel_all();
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
                    inertia.record_zoom(camera.pose().zoom, mid, t);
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
        t: f64,
        camera: &mut Camera,
        inertia: &mut Inertia,
    ) {
        inertia.cancel_all();
        self.pointers.insert(id, pos);
        self.recompute_gesture(camera, t);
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

        // Pitch residue: movement is ignored until the finger has held long
        // enough to mean pan; then it promotes, anchored here so the ignored
        // motion never replays. Falls through to the Pan arm (a no-op drag).
        if let Gesture::PitchResidue { since } = &self.gesture {
            if t - *since < PITCH_RESIDUE_HOLD_S {
                return;
            }
            self.gesture = Gesture::Pan {
                anchor: camera.screen_to_ground_pan(pos.x, pos.y),
            };
        }

        // Transform residue: within the hold the survivor keeps driving the
        // episode against the ghost; held past it, the residue converts to a
        // deliberate pan anchored here (falls through to the Pan arm).
        if let Gesture::TransformResidue { since, .. } = &self.gesture {
            if t - *since < TRANSFORM_RESIDUE_HOLD_S {
                let Gesture::TransformResidue {
                    state,
                    ghost,
                    ghost_is_first,
                    ..
                } = &mut self.gesture
                else {
                    unreachable!("matched above");
                };
                let (a, b) = if *ghost_is_first {
                    (*ghost, pos)
                } else {
                    (pos, *ghost)
                };
                state.on_move(a, b, camera, inertia, t);
                return;
            }
            self.gesture = Gesture::Pan {
                anchor: camera.screen_to_ground_pan(pos.x, pos.y),
            };
        }

        match &mut self.gesture {
            Gesture::Idle => {}
            Gesture::PitchResidue { .. } | Gesture::TransformResidue { .. } => {
                unreachable!("promoted, driven, or returned above")
            }
            Gesture::Pan { anchor } => {
                // Inherited-fling cancellation: a rotate/pitch/zoom fling
                // released by a two-finger episode that just ended (see
                // `touch_up`) must not survive into this pan. Idempotent and
                // cheap, so it just runs on every pan move rather than
                // needing a flag.
                inertia.cancel_rotate();
                inertia.cancel_pitch();
                inertia.cancel_zoom();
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

    /// A pointer lifted normally. Flings release when the gesture *episode*
    /// they belong to ends, not when the last finger lifts: matches the
    /// gesture being ended (before the pointer set/re-anchor below) and
    /// releases only that episode's own channel(s). A transform losing its
    /// second-to-last finger doesn't end — see `TransformResidue`.
    pub fn touch_up(&mut self, id: i64, t: f64, camera: &mut Camera, inertia: &mut Inertia) {
        // Stray up for a pointer that was never down: ignore entirely.
        let Some(lifted) = self.pointers.get(&id).copied() else {
            return;
        };
        self.pointers.remove(&id);

        // Transform downgrade: ghost the lifted finger and keep the episode
        // alive under the survivor. No releases, no re-anchor — continuity is
        // the point.
        if self.pointers.len() == 1
            && matches!(&self.gesture,
                Gesture::TwoFinger(s) if matches!(s.mode, TwoFingerMode::Transform { .. }))
        {
            let Gesture::TwoFinger(state) = std::mem::replace(&mut self.gesture, Gesture::Idle)
            else {
                unreachable!("matched above");
            };
            let survivor_id = *self.pointers.keys().next().expect("len == 1");
            self.gesture = Gesture::TransformResidue {
                state,
                ghost: lifted,
                ghost_is_first: id < survivor_id,
                since: t,
            };
            return;
        }

        match &self.gesture {
            Gesture::Idle => {}
            // Lifting during pitch residue: nothing registered, nothing flings.
            Gesture::PitchResidue { .. } => {}
            Gesture::Pan { .. } => {
                // Pan only ever tracks one pointer, so ending and "zero
                // pointers remaining" coincide.
                if self.pointers.is_empty() {
                    inertia.release_pan(camera, t);
                }
            }
            // The survivor lifted: the transform episode truly ends here.
            Gesture::TransformResidue { state, .. } | Gesture::TwoFinger(state) => {
                match &state.mode {
                    TwoFingerMode::Classifying => {}
                    TwoFingerMode::Pitch { .. } => inertia.release_pitch(t),
                    TwoFingerMode::Transform { bearing_locked, .. } => {
                        // Never release_pan from a transform — pan only flings
                        // out of a genuine single-finger episode.
                        if !*bearing_locked {
                            inertia.release_rotate(t);
                        }
                        // Zoom needs no lock-in: always released at the
                        // episode's true end, locked bearing or not.
                        inertia.release_zoom(t);
                        inertia.clear_pan_samples();
                    }
                }
            }
        }
        self.recompute_gesture(camera, t);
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
    /// Downgrades to one finger are mode-aware: a pitch survivor is residue
    /// (inert until held — see `PitchResidue`); a transform survivor never
    /// reaches here (`touch_up` ghosts it into `TransformResidue` first).
    ///
    /// 3+ fingers: simplest rule that keeps this invariant — reuse the
    /// two-finger episode over the first two ids (BTreeMap order); extra
    /// fingers are tracked but ignored (see `touch_move`).
    fn recompute_gesture(&mut self, camera: &Camera, t: f64) {
        self.gesture = match self.pointers.len() {
            0 => Gesture::Idle,
            1 => {
                let pos = *self.pointers.values().next().expect("len == 1");
                let anchor = camera.screen_to_ground_pan(pos.x, pos.y);
                match &self.gesture {
                    Gesture::TwoFinger(state) => match state.mode {
                        TwoFingerMode::Pitch { .. } => Gesture::PitchResidue { since: t },
                        _ => Gesture::Pan { anchor },
                    },
                    _ => Gesture::Pan { anchor },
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

    /// Drives a pinch-with-rotation past the rotate lock-in threshold, at a
    /// pair-angle rate matching `rotate_stays_frozen_below_lock_in_...`'s
    /// generous margin over `ROTATE_START_THRESHOLD`.
    fn spin_past_lock_in(
        touch: &mut TouchController,
        camera: &mut Camera,
        inertia: &mut Inertia,
        mid: DVec2,
        span: f64,
        mut t: f64,
    ) -> f64 {
        for deg in [20.0_f64, 40.0, 60.0] {
            let (a, b) = pair_at(mid, span, deg.to_radians());
            touch.touch_move(1, a, t, camera, inertia);
            touch.touch_move(2, b, t, camera, inertia);
            t += 0.02;
        }
        t
    }

    /// Pinch-with-rotation, then both fingers release ~30ms apart (staggered,
    /// realistic): the rotate fling releases at the episode's end, but the
    /// pan channel's stale re-pin samples must not also produce a fling —
    /// no phantom pan on later ticks.
    #[test]
    fn transform_episode_end_releases_rotate_without_phantom_pan() {
        let mut camera = test_camera();
        let mut inertia = Inertia::new();
        let mut touch = TouchController::new();
        let mid = DVec2::new(400.0, 300.0);
        let span = 300.0;

        let (a0, b0) = pair_at(mid, span, 0.0);
        touch.touch_down(1, a0, 0.0, &mut camera, &mut inertia);
        touch.touch_down(2, b0, 0.0, &mut camera, &mut inertia);

        // Classify transform via span drift, angle unchanged.
        let (a1, b1) = pair_at(mid, span + 60.0, 0.0);
        touch.touch_move(1, a1, 0.02, &mut camera, &mut inertia);
        touch.touch_move(2, b1, 0.02, &mut camera, &mut inertia);

        let t = spin_past_lock_in(
            &mut touch,
            &mut camera,
            &mut inertia,
            mid,
            span + 60.0,
            0.04,
        );

        // Staggered release, ~30ms apart, no further movement from either finger.
        touch.touch_up(1, t, &mut camera, &mut inertia);
        touch.touch_up(2, t + 0.03, &mut camera, &mut inertia);

        let centre_before = camera.pose().centre;
        let bearing_before = camera.pose().bearing;
        let active = inertia.tick(&mut camera, 0.02);
        assert!(
            active,
            "expected a rotate fling to be active after the transform released"
        );
        assert_ne!(
            camera.pose().bearing,
            bearing_before,
            "expected the rotate fling to move bearing"
        );
        // Epsilon, not exact equality: the active rotate fling pivots about
        // the screen centre, which round-trips through the projection matrix
        // with an ULP or two of float noise even with no real pan involved.
        assert!(
            (camera.pose().centre - centre_before).length() < 1e-9,
            "phantom pan: centre moved on tick with no pan fling active: \
             {centre_before:?} -> {:?}",
            camera.pose().centre
        );
    }

    /// A plain pinch (span changes, angle never crosses the rotate lock-in)
    /// staggered-released: bearing was never unlocked, so no rotate fling,
    /// and pan is never released from a transform. A zoom fling is now the
    /// correct outcome (the property under test is no-phantom-pan/rotate,
    /// not zoom-stillness) — cancelling it must leave nothing else riding
    /// along underneath.
    #[test]
    fn plain_pinch_bearing_locked_staggered_release_flings_zoom_without_phantom_pan_or_rotate() {
        let mut camera = test_camera();
        let mut inertia = Inertia::new();
        let mut touch = TouchController::new();

        touch.touch_down(1, DVec2::new(350.0, 300.0), 0.0, &mut camera, &mut inertia);
        touch.touch_down(2, DVec2::new(450.0, 300.0), 0.0, &mut camera, &mut inertia);

        // Pure horizontal spread, no rotation: classifies transform, bearing
        // stays locked (cumulative angle never crosses ROTATE_LOCK_IN_DEG).
        // Three driving moves (past the classifying one) give the zoom
        // channel two samples to estimate a release velocity from.
        touch.touch_move(1, DVec2::new(300.0, 300.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(500.0, 300.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(1, DVec2::new(250.0, 300.0), 0.04, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(550.0, 300.0), 0.04, &mut camera, &mut inertia);
        touch.touch_move(1, DVec2::new(200.0, 300.0), 0.06, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(600.0, 300.0), 0.06, &mut camera, &mut inertia);

        // Staggered release, ~30ms apart, no further movement.
        touch.touch_up(1, 0.08, &mut camera, &mut inertia);
        touch.touch_up(2, 0.11, &mut camera, &mut inertia);

        let before = camera.pose();
        let active = inertia.tick(&mut camera, 0.02);
        assert!(active, "expected a zoom fling after a real pinch release");
        assert_eq!(
            camera.pose().bearing,
            before.bearing,
            "bearing must stay locked - no rotate fling"
        );
        assert_eq!(
            camera.pose().pitch,
            before.pitch,
            "transform must not pitch"
        );

        // Cancel the zoom fling and confirm nothing else was riding along
        // underneath it — the no-phantom-pan property this test protects.
        inertia.cancel_zoom();
        let settled = camera.pose().centre;
        let still_active = inertia.tick(&mut camera, 0.02);
        assert!(
            !still_active,
            "plain pinch must not leave any non-zoom channel flinging"
        );
        assert_eq!(
            camera.pose().centre,
            settled,
            "no phantom pan after cancelling the zoom fling"
        );
    }

    /// Pinch-with-rotation past lock-in, lift one finger (rotate would fling),
    /// then drag the survivor: the drag must cancel the inherited rotate
    /// fling, and release then flings pan from the survivor's own samples
    /// only (the transform's re-pin history was cleared at episode end).
    #[test]
    fn transform_lift_one_then_drag_survivor_cancels_rotate_then_pans_fresh() {
        let mut camera = test_camera();
        let mut inertia = Inertia::new();
        let mut touch = TouchController::new();
        let mid = DVec2::new(400.0, 300.0);
        let span = 300.0;

        let (a0, b0) = pair_at(mid, span, 0.0);
        touch.touch_down(1, a0, 0.0, &mut camera, &mut inertia);
        touch.touch_down(2, b0, 0.0, &mut camera, &mut inertia);

        let (a1, b1) = pair_at(mid, span + 60.0, 0.0);
        touch.touch_move(1, a1, 0.02, &mut camera, &mut inertia);
        touch.touch_move(2, b1, 0.02, &mut camera, &mut inertia);

        let t = spin_past_lock_in(
            &mut touch,
            &mut camera,
            &mut inertia,
            mid,
            span + 60.0,
            0.04,
        );
        let (last_a, _) = pair_at(mid, span + 60.0, 60.0_f64.to_radians());

        // Lift finger 2; finger 1 survives into a fresh pan episode.
        touch.touch_up(2, t, &mut camera, &mut inertia);

        // Drag the survivor fast enough to fling on its own (50px/20ms,
        // matching `fast_drag_then_release_flings...`'s comfortably-above
        // margin over the pan fling start threshold), releasing past the
        // transform fling hold so the downgrade-born pan is fling-eligible.
        touch.touch_move(
            1,
            last_a + DVec2::new(50.0, 0.0),
            t + 0.24,
            &mut camera,
            &mut inertia,
        );
        touch.touch_move(
            1,
            last_a + DVec2::new(100.0, 0.0),
            t + 0.26,
            &mut camera,
            &mut inertia,
        );
        touch.touch_up(1, t + 0.28, &mut camera, &mut inertia);

        let before = camera.pose();
        let active = inertia.tick(&mut camera, 0.02);
        assert!(active, "expected the survivor's drag to leave a pan fling");
        assert_eq!(
            camera.pose().bearing,
            before.bearing,
            "rotate fling should have been cancelled by the survivor's drag"
        );
        assert_ne!(
            camera.pose().centre,
            before.centre,
            "expected the fresh pan fling to move the camera"
        );
    }

    /// Pinch-with-rotation past lock-in, then lift both fingers promptly with
    /// no movement from the survivor: nothing cancels the rotate fling, so it
    /// survives.
    #[test]
    fn transform_lift_both_promptly_without_movement_leaves_rotate_fling_active() {
        let mut camera = test_camera();
        let mut inertia = Inertia::new();
        let mut touch = TouchController::new();
        let mid = DVec2::new(400.0, 300.0);
        let span = 300.0;

        let (a0, b0) = pair_at(mid, span, 0.0);
        touch.touch_down(1, a0, 0.0, &mut camera, &mut inertia);
        touch.touch_down(2, b0, 0.0, &mut camera, &mut inertia);

        let (a1, b1) = pair_at(mid, span + 60.0, 0.0);
        touch.touch_move(1, a1, 0.02, &mut camera, &mut inertia);
        touch.touch_move(2, b1, 0.02, &mut camera, &mut inertia);

        let t = spin_past_lock_in(
            &mut touch,
            &mut camera,
            &mut inertia,
            mid,
            span + 60.0,
            0.04,
        );

        // Lift both promptly, no further movement from the survivor.
        touch.touch_up(1, t, &mut camera, &mut inertia);
        touch.touch_up(2, t + 0.03, &mut camera, &mut inertia);

        let bearing_before = camera.pose().bearing;
        let active = inertia.tick(&mut camera, 0.02);
        assert!(
            active,
            "expected the rotate fling to survive an immediate second lift"
        );
        assert_ne!(
            camera.pose().bearing,
            bearing_before,
            "expected the surviving rotate fling to move bearing"
        );
    }

    /// Staggered pitch release with the survivor still sweeping: the survivor
    /// is residue, so nothing registers as pan — centre untouched during its
    /// movement and no pan fling after (the pitch fling itself may live).
    #[test]
    fn pitch_staggered_release_with_moving_survivor_registers_no_pan() {
        let mut camera = test_camera();
        let mut inertia = Inertia::new();
        let mut touch = TouchController::new();

        touch.touch_down(1, DVec2::new(300.0, 400.0), 0.0, &mut camera, &mut inertia);
        touch.touch_down(2, DVec2::new(500.0, 400.0), 0.0, &mut camera, &mut inertia);
        // Classify pitch, then drive it.
        touch.touch_move(1, DVec2::new(300.0, 360.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(500.0, 360.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(1, DVec2::new(300.0, 320.0), 0.04, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(500.0, 320.0), 0.04, &mut camera, &mut inertia);
        assert!(camera.pose().pitch > 0.0, "setup: pitch must be driving");

        // Finger 1 lifts; finger 2 keeps sweeping up fast, then lifts within
        // the residue hold.
        touch.touch_up(1, 0.06, &mut camera, &mut inertia);
        let centre_before = camera.pose().centre;
        touch.touch_move(2, DVec2::new(500.0, 270.0), 0.08, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(500.0, 220.0), 0.10, &mut camera, &mut inertia);
        touch.touch_up(2, 0.12, &mut camera, &mut inertia);

        assert_eq!(
            camera.pose().centre,
            centre_before,
            "residue movement must not pan"
        );
        inertia.tick(&mut camera, 0.02);
        assert_eq!(
            camera.pose().centre,
            centre_before,
            "no pan fling may start from residue"
        );
    }

    /// A pitch survivor that holds past the residue window promotes to a real
    /// pan: drags move the camera and its release flings normally.
    #[test]
    fn pitch_survivor_promotes_to_pan_after_hold() {
        let mut camera = test_camera();
        let mut inertia = Inertia::new();
        let mut touch = TouchController::new();

        touch.touch_down(1, DVec2::new(300.0, 400.0), 0.0, &mut camera, &mut inertia);
        touch.touch_down(2, DVec2::new(500.0, 400.0), 0.0, &mut camera, &mut inertia);
        touch.touch_move(1, DVec2::new(300.0, 360.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(500.0, 360.0), 0.02, &mut camera, &mut inertia);
        touch.touch_up(1, 0.04, &mut camera, &mut inertia);

        // Held past the residue window: the first move promotes (a no-op
        // drag), the following fast drags pan and then fling.
        let centre_before = camera.pose().centre;
        touch.touch_move(2, DVec2::new(500.0, 360.0), 0.30, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(550.0, 360.0), 0.32, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(600.0, 360.0), 0.34, &mut camera, &mut inertia);
        assert_ne!(
            camera.pose().centre,
            centre_before,
            "promoted survivor must pan"
        );

        touch.touch_up(2, 0.36, &mut camera, &mut inertia);
        let centre_settled = camera.pose().centre;
        let active = inertia.tick(&mut camera, 0.02);
        assert!(active, "promoted pan must fling on release");
        assert_ne!(camera.pose().centre, centre_settled);
    }

    /// Quick staggered release of a plain pinch with the survivor still
    /// moving: the downgrade-born pan is inside its fling hold, so pan never
    /// flings. A zoom fling is now the correct outcome (the survivor's
    /// residue-driven spreading still builds zoom samples) — the property
    /// under test is no-phantom-pan, not zoom-stillness.
    #[test]
    fn transform_quick_stagger_release_with_moving_survivor_flings_zoom_without_phantom_pan() {
        let mut camera = test_camera();
        let mut inertia = Inertia::new();
        let mut touch = TouchController::new();

        touch.touch_down(1, DVec2::new(350.0, 300.0), 0.0, &mut camera, &mut inertia);
        touch.touch_down(2, DVec2::new(450.0, 300.0), 0.0, &mut camera, &mut inertia);
        // Classify transform via a horizontal spread (bearing stays locked).
        touch.touch_move(1, DVec2::new(300.0, 300.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(500.0, 300.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(1, DVec2::new(250.0, 300.0), 0.04, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(550.0, 300.0), 0.04, &mut camera, &mut inertia);

        // Finger 1 lifts; finger 2 keeps moving outward fast and lifts within
        // the fling hold.
        touch.touch_up(1, 0.06, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(600.0, 300.0), 0.08, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(650.0, 300.0), 0.10, &mut camera, &mut inertia);
        touch.touch_up(2, 0.12, &mut camera, &mut inertia);

        let before = camera.pose();
        let active = inertia.tick(&mut camera, 0.02);
        assert!(
            active,
            "expected a zoom fling after a fast staggered pinch release"
        );
        assert_eq!(
            camera.pose().bearing,
            before.bearing,
            "bearing must stay locked - no rotate fling"
        );

        // Cancel the zoom fling and confirm no pan was riding along
        // underneath it — the no-phantom-pan property this test protects.
        inertia.cancel_zoom();
        let settled = camera.pose().centre;
        let still_active = inertia.tick(&mut camera, 0.02);
        assert!(
            !still_active,
            "staggered pinch release must not leave any non-zoom channel flinging"
        );
        assert_eq!(
            camera.pose().centre,
            settled,
            "no phantom pan after cancelling the zoom fling"
        );
    }

    /// Survivor wiggle during a staggered rotate release keeps driving the
    /// ghost-pair episode instead of cancelling anything: the rotate fling
    /// still releases at the true end, and no pan fling rides along.
    #[test]
    fn rotate_fling_survives_survivor_wiggle_during_staggered_release() {
        let mut camera = test_camera();
        let mut inertia = Inertia::new();
        let mut touch = TouchController::new();
        let mid = DVec2::new(400.0, 300.0);
        let span = 300.0;

        let (a0, b0) = pair_at(mid, span, 0.0);
        touch.touch_down(1, a0, 0.0, &mut camera, &mut inertia);
        touch.touch_down(2, b0, 0.0, &mut camera, &mut inertia);

        let (a1, b1) = pair_at(mid, span + 60.0, 0.0);
        touch.touch_move(1, a1, 0.02, &mut camera, &mut inertia);
        touch.touch_move(2, b1, 0.02, &mut camera, &mut inertia);

        let t = spin_past_lock_in(
            &mut touch,
            &mut camera,
            &mut inertia,
            mid,
            span + 60.0,
            0.04,
        );
        let (last_a, _) = pair_at(mid, span + 60.0, 60.0_f64.to_radians());

        // Finger 2 lifts; finger 1 wiggles within the residue hold, then lifts.
        touch.touch_up(2, t, &mut camera, &mut inertia);
        touch.touch_move(
            1,
            last_a + DVec2::new(6.0, 4.0),
            t + 0.03,
            &mut camera,
            &mut inertia,
        );
        touch.touch_move(
            1,
            last_a + DVec2::new(10.0, 2.0),
            t + 0.06,
            &mut camera,
            &mut inertia,
        );
        touch.touch_up(1, t + 0.08, &mut camera, &mut inertia);

        let bearing_before = camera.pose().bearing;
        let active = inertia.tick(&mut camera, 0.02);
        assert!(
            active,
            "rotate fling must survive a wiggling staggered release"
        );
        assert_ne!(camera.pose().bearing, bearing_before);

        // Kill the rotate fling: nothing else may be active underneath it.
        inertia.cancel_rotate();
        let centre = camera.pose().centre;
        let still_active = inertia.tick(&mut camera, 0.02);
        assert!(!still_active, "only the rotate fling may be active");
        assert_eq!(camera.pose().centre, centre);
    }

    /// A fast pinch (span change only, no rotation) released with both
    /// fingers leaves a zoom fling active, pivoted on the episode's last
    /// midpoint: the world point under that midpoint stays fixed as it ticks.
    #[test]
    fn pinch_release_leaves_zoom_fling_active_with_pivot_fixed() {
        let mut camera = test_camera();
        let mut inertia = Inertia::new();
        let mut touch = TouchController::new();
        let mid = DVec2::new(400.0, 300.0);

        touch.touch_down(1, DVec2::new(350.0, 300.0), 0.0, &mut camera, &mut inertia);
        touch.touch_down(2, DVec2::new(450.0, 300.0), 0.0, &mut camera, &mut inertia);

        // First move classifies (consumes no delta); the following three
        // keep spreading, giving the zoom channel samples to estimate a
        // release velocity from. The pair stays centred on `mid` throughout.
        touch.touch_move(1, DVec2::new(300.0, 300.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(500.0, 300.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(1, DVec2::new(250.0, 300.0), 0.04, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(550.0, 300.0), 0.04, &mut camera, &mut inertia);
        touch.touch_move(1, DVec2::new(200.0, 300.0), 0.06, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(600.0, 300.0), 0.06, &mut camera, &mut inertia);
        touch.touch_move(1, DVec2::new(150.0, 300.0), 0.08, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(650.0, 300.0), 0.08, &mut camera, &mut inertia);

        touch.touch_up(1, 0.09, &mut camera, &mut inertia);
        touch.touch_up(2, 0.09, &mut camera, &mut inertia);

        let pivot_world_before = camera.screen_to_world(mid.x, mid.y);
        let mut iterations = 0;
        let mut ever_active = false;
        while inertia.tick(&mut camera, 0.02) {
            ever_active = true;
            let pivot_world_now = camera.screen_to_world(mid.x, mid.y);
            assert!(
                (pivot_world_now - pivot_world_before).length() < 1e-7,
                "pivot world point moved: {pivot_world_before:?} -> {pivot_world_now:?}"
            );
            iterations += 1;
            assert!(iterations < 10_000, "fling never stopped");
        }
        assert!(
            ever_active,
            "expected a zoom fling after a fast pinch release"
        );
    }

    /// Pinch (span change, not rotation) past enough drift to build zoom
    /// samples, lift one finger, then drag the survivor: the drag's Pan-arm
    /// inherited-fling cancellation must reach zoom (idempotent, same as
    /// rotate/pitch), and release then flings pan from the survivor's own
    /// samples only.
    #[test]
    fn transform_lift_one_then_drag_survivor_cancels_zoom_then_pans_fresh() {
        let mut camera = test_camera();
        let mut inertia = Inertia::new();
        let mut touch = TouchController::new();

        touch.touch_down(1, DVec2::new(350.0, 300.0), 0.0, &mut camera, &mut inertia);
        touch.touch_down(2, DVec2::new(450.0, 300.0), 0.0, &mut camera, &mut inertia);
        // Classify transform via a horizontal spread, keep spreading (builds
        // zoom samples); bearing stays locked throughout.
        touch.touch_move(1, DVec2::new(300.0, 300.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(500.0, 300.0), 0.02, &mut camera, &mut inertia);
        touch.touch_move(1, DVec2::new(250.0, 300.0), 0.04, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(550.0, 300.0), 0.04, &mut camera, &mut inertia);
        touch.touch_move(1, DVec2::new(200.0, 300.0), 0.06, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(600.0, 300.0), 0.06, &mut camera, &mut inertia);

        // Lift finger 1; finger 2 survives into a fresh pan episode (residue).
        touch.touch_up(1, 0.08, &mut camera, &mut inertia);

        // Drag the survivor fast enough to fling on its own, releasing past
        // the transform fling hold so the downgrade-born pan is
        // fling-eligible.
        touch.touch_move(2, DVec2::new(650.0, 350.0), 0.32, &mut camera, &mut inertia);
        touch.touch_move(2, DVec2::new(700.0, 400.0), 0.34, &mut camera, &mut inertia);
        touch.touch_up(2, 0.36, &mut camera, &mut inertia);

        let before = camera.pose();
        let active = inertia.tick(&mut camera, 0.02);
        assert!(active, "expected the survivor's drag to leave a pan fling");
        assert_eq!(
            camera.pose().zoom,
            before.zoom,
            "zoom fling should have been cancelled by the survivor's drag"
        );
        assert_ne!(
            camera.pose().centre,
            before.centre,
            "expected the fresh pan fling to move the camera"
        );
    }
}
