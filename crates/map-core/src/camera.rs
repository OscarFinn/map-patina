//! Camera over a global Web Mercator world: f64 pose (centre/zoom/bearing/pitch),
//! screen<->world projection, and the pan/zoom/rotate/pitch gesture math.
//!
//! World space: normalized Web Mercator, `[0, 1]` on both axes. Origin (0, 0) is
//! lng -180, lat +85.051129 (Web Mercator's own north limit); X increases east, Y
//! increases south. Screen space: origin top-left, Y down, logical px.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

use glam::dcamera::rh::proj::directx::perspective;
use glam::{DMat3, DMat4, DVec2, DVec3, dvec3, dvec4};

/// Web Mercator's own latitude limit (deg): where `tan(pi/4 + lat/2)` diverges.
/// Both mercator conversions clamp to this range.
const MAX_MERCATOR_LAT_DEG: f64 = 85.051_128_78;

/// Web Mercator sphere radius (WGS84 semi-major axis), metres.
const EARTH_RADIUS_M: f64 = 6_378_137.0;

/// Web Mercator's local scale at `lat_deg`: normalized world units per metre
/// of ground distance. Conformal projection, so this is uniform in x and y
/// at a given latitude.
pub fn world_units_per_metre(lat_deg: f64) -> f64 {
    1.0 / (2.0 * PI * EARTH_RADIUS_M * lat_deg.to_radians().cos())
}

/// Longitude (deg) -> normalized world X in `[0, 1]`.
pub fn lng_to_world_x(lng_deg: f64) -> f64 {
    (lng_deg + 180.0) / 360.0
}

/// Normalized world X in `[0, 1]` -> longitude (deg).
pub fn world_x_to_lng(x: f64) -> f64 {
    x * 360.0 - 180.0
}

/// Latitude (deg) -> normalized world Y in `[0, 1]`.
/// Clamps to `MAX_MERCATOR_LAT_DEG` before projecting.
pub fn lat_to_world_y(lat_deg: f64) -> f64 {
    let lat = lat_deg
        .clamp(-MAX_MERCATOR_LAT_DEG, MAX_MERCATOR_LAT_DEG)
        .to_radians();
    0.5 - (FRAC_PI_4 + lat / 2.0).tan().ln() / (2.0 * PI)
}

/// Normalized world Y in `[0, 1]` -> latitude (deg).
pub fn world_y_to_lat(y: f64) -> f64 {
    let n = PI - y * 2.0 * PI;
    (2.0 * n.exp().atan() - FRAC_PI_2).to_degrees()
}

/// Longitude/latitude (deg) -> normalized Web Mercator world coordinates.
pub fn lng_lat_to_world(lng_deg: f64, lat_deg: f64) -> DVec2 {
    DVec2::new(lng_to_world_x(lng_deg), lat_to_world_y(lat_deg))
}

/// Normalized Web Mercator world coordinates -> longitude/latitude (deg).
pub fn world_to_lng_lat(world: DVec2) -> (f64, f64) {
    (world_x_to_lng(world.x), world_y_to_lat(world.y))
}

/// Camera pose snapshot: mercator centre, zoom, bearing (radians), pitch (radians).
/// Cheap to copy — this is the per-frame shape handed across the FFI boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub centre: DVec2,
    pub zoom: f64,
    /// Compass convention: 0 = north up, clockwise-positive (+90 faces east,
    /// putting east at the screen top and north at the screen left).
    pub bearing: f64,
    pub pitch: f64,
}

/// Screen safe-area insets, logical px (e.g. notches, home indicator).
/// Zeroed until the platform layer supplies real values.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Insets {
    pub top: f64,
    pub right: f64,
    pub bottom: f64,
    pub left: f64,
}

/// Render target shape: logical px size, safe-area insets, device pixel ratio.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    pub size: DVec2,
    pub insets: Insets,
    pub dpr: f64,
}

impl Viewport {
    /// Viewport of the given logical size, no insets, dpr 1.
    pub fn new(width: f64, height: f64) -> Self {
        Viewport {
            size: DVec2::new(width, height),
            insets: Insets::default(),
            dpr: 1.0,
        }
    }
}

/// Camera over a global Web Mercator world: f64 pose + viewport, screen<->world
/// projection, and pan/zoom/rotate/pitch gesture math.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pose: Pose,
    viewport: Viewport,
}

impl Camera {
    /// Full field of view (degrees) of `matrix`'s perspective projection.
    const CAM_FOV_DEG: f64 = 30.0;
    /// Pitch clamp (degrees), matching `pitch_by`'s clamp.
    const MAX_PITCH_DEG: f64 = 70.0;
    /// Pitch drag sensitivity: cos(pitch) span covered by a full-viewport-height
    /// drag. `pitch_by` maps drag linearly in cos space (not degrees) so equal
    /// drag distance produces equal foreshortening change across the whole
    /// range — a linear-degrees map felt sluggish near `MAX_PITCH_DEG`.
    /// Starting value — tune on device.
    const PITCH_DRAG_COS_SPAN: f64 = 3.0;
    /// Zoom lower bound: the app's own minimum zoom (app parity).
    const MIN_ZOOM: f64 = 14.5;
    /// Zoom upper bound: a conventional map-SDK default: past this, retuning needs
    /// real content to judge against, not a camera-only guess.
    const MAX_ZOOM: f64 = 22.0;

    pub fn new(pose: Pose, viewport: Viewport) -> Self {
        Camera { pose, viewport }
    }

    /// Snapshot of the current pose.
    pub fn pose(&self) -> Pose {
        self.pose
    }

    /// Current viewport.
    pub fn viewport(&self) -> Viewport {
        self.viewport
    }

    pub fn set_viewport(&mut self, viewport: Viewport) {
        self.viewport = viewport;
    }

    /// Overwrites the pose, clamping zoom/pitch to the same ranges gesture
    /// input enforces (`zoom_at`/`pitch_by`'s clamps). Centre and bearing
    /// pass through unchanged.
    pub fn set_pose(&mut self, pose: Pose) {
        self.pose = Pose {
            zoom: pose.zoom.clamp(Self::MIN_ZOOM, Self::MAX_ZOOM),
            pitch: pose.pitch.clamp(0.0, Self::MAX_PITCH_DEG.to_radians()),
            ..pose
        };
    }

    /// Pixels per world unit at this zoom: `512 * 2^zoom` (512px-tile convention).
    pub fn scale(&self) -> f64 {
        512.0 * 2f64.powf(self.pose.zoom)
    }

    /// Camera-to-centre distance, px: the distance along the view axis that fits
    /// the viewport height exactly inside `CAM_FOV_DEG`, keeping `scale()`
    /// viewport-size-independent.
    fn cam_distance(&self) -> f64 {
        let cam_fov = Self::CAM_FOV_DEG.to_radians();
        (self.viewport.size.y / 2.0) / (cam_fov / 2.0).tan()
    }

    /// View-axis distance from the camera to the centre ground point, world units.
    pub(crate) fn centre_depth(&self) -> f64 {
        self.cam_distance() / self.scale()
    }

    /// View-axis depth of a world-space ground-plane point, world units.
    /// Linear over the ground plane, so a rect's minimum is at one of its corners.
    pub(crate) fn ground_point_depth(&self, ground_point: DVec2) -> f64 {
        let point_px =
            ((ground_point - self.pose.centre) * DVec2::new(1.0, -1.0) * self.scale()).extend(0.0);
        let forward = self.forward_vector();
        let eye_px = -self.cam_distance() * forward;
        let depth_px = (point_px - eye_px).dot(forward);
        depth_px / self.scale()
    }

    /// Unit view direction in the y-flipped px frame: `matrix()`'s rotation
    /// chain inverted (reversed order, negated angles).
    fn forward_vector(&self) -> DVec3 {
        let down_vector = DVec3::new(0.0, 0.0, -1.0);
        let cam_pitch = DMat3::from_rotation_x(self.pose.pitch);
        let cam_bearing = DMat3::from_rotation_z(-self.pose.bearing);
        cam_bearing * cam_pitch * down_vector
    }

    /// World -> clip space. `pub(crate)`: consumed by the render pipeline.
    pub(crate) fn matrix(&self) -> DMat4 {
        let s = self.scale();
        let (vx, vy) = (self.viewport.size.x, self.viewport.size.y);

        // Isotropic world -> px scale ahead of the rotations; the per-axis viewport
        // normalization happens after them, in the projection, so bearing/pitch
        // never rotate across two differently-scaled axes (that squashes shapes).
        // Y negated: world Y increases south, wgpu clip space is Y-up.
        let y_flip = DMat4::from_scale(dvec3(s, -s, 1.0));
        let cam_translation =
            DMat4::from_translation(dvec3(-self.pose.centre.x, -self.pose.centre.y, 0.0));

        let cam_fov = Self::CAM_FOV_DEG.to_radians();
        let d = self.cam_distance();
        let cam_pitch = DMat4::from_rotation_x(-self.pose.pitch);
        // Compass bearing is clockwise-positive; screen-space rotation from a
        // clockwise (larger) bearing is counterclockwise, which a positive
        // (un-negated) z-rotation of the world already produces here.
        let cam_bearing = DMat4::from_rotation_z(self.pose.bearing);
        let cam_z = DMat4::from_translation(dvec3(0.0, 0.0, -d));
        let cam_perspective = perspective(cam_fov, vx / vy, d / 10.0, d * 50.0);

        // Post-projection NDC translation moving the pose centre off clip-space
        // origin, onto the inset-reduced viewport's centre. A 4x4 translation
        // matrix scales its offset by the input's w, so applied here (after the
        // perspective divide's w is set) it's a depth-independent NDC shift, not
        // a world-space one. Screen space is Y-down, clip space is Y-up, so a
        // bottom-heavier inset (more bottom than top) must push the centre up in
        // NDC (+y) to land lower on screen -- opposite sign to the x axis, where
        // NDC and screen agree in direction.
        let insets = self.viewport.insets;
        let ndc_shift = DMat4::from_translation(dvec3(
            (insets.left - insets.right) / vx,
            (insets.bottom - insets.top) / vy,
            0.0,
        ));

        ndc_shift * cam_perspective * cam_z * cam_pitch * cam_bearing * y_flip * cam_translation
    }

    /// Zoom in/out about a screen point: the world point under `(cx, cy)` is
    /// unchanged by the op. `delta` is a scroll-wheel-scale unit (see `zoom_by`'s
    /// `k`).
    pub fn zoom_at(&mut self, cx: f64, cy: f64, delta: f64) {
        let world_before = self.screen_to_world(cx, cy);
        self.zoom_by(delta);
        let world_after = self.screen_to_world(cx, cy);
        self.pose.centre += world_before - world_after;
    }

    fn zoom_by(&mut self, delta: f64) {
        let k = 0.1;
        self.pose.zoom = (self.pose.zoom + delta * k).clamp(Self::MIN_ZOOM, Self::MAX_ZOOM);
    }

    /// Adjusts zoom by a raw delta already in zoom-level units (e.g.
    /// `log2(span_ratio)` from a pinch), clamped to `[MIN_ZOOM, MAX_ZOOM]`.
    /// `pub(crate)`: lets pinch write zoom directly — its own `drag_to` re-pin
    /// already handles the anchor, so `zoom_at`'s anchor-preserving wrapper
    /// isn't wanted here.
    pub(crate) fn zoom_by_raw(&mut self, delta: f64) {
        self.pose.zoom = (self.pose.zoom + delta).clamp(Self::MIN_ZOOM, Self::MAX_ZOOM);
    }

    /// Zoom in/out about a screen point by a raw zoom-level delta (no wheel
    /// sensitivity): the world point under `(cx, cy)` is unchanged by the op.
    /// `pub(crate)`: lets a zoom fling apply pinch-derived deltas directly,
    /// same reasoning as `zoom_by_raw` — anchor-preserving where that alone
    /// isn't.
    pub(crate) fn zoom_at_raw(&mut self, cx: f64, cy: f64, delta: f64) {
        let world_before = self.screen_to_world(cx, cy);
        self.zoom_by_raw(delta);
        let world_after = self.screen_to_world(cx, cy);
        self.pose.centre += world_before - world_after;
    }

    /// Rotate (bearing) about a screen point: the world point under `(cx, cy)` is
    /// unchanged by the op.
    pub fn rotate_at(&mut self, cx: f64, cy: f64, dtheta: f64) {
        let world_before = self.screen_to_world(cx, cy);
        self.rotate_by(dtheta);
        let world_after = self.screen_to_world(cx, cy);
        self.pose.centre += world_before - world_after;
    }

    /// `pub(crate)`: lets pinch apply rotation directly, same reasoning as
    /// `zoom_by_raw` — its own `drag_to` re-pin handles the anchor. `dtheta`
    /// is a screen-space (Y-down), clockwise-positive angle: subtracting it
    /// keeps a clockwise two-finger twist turning the rendered map clockwise,
    /// matching `matrix()`'s compass-bearing sign.
    pub(crate) fn rotate_by(&mut self, dtheta: f64) {
        self.pose.bearing = (self.pose.bearing - dtheta).rem_euclid(TAU);
    }

    /// Saturated pan: moves centre so the world point under `drag_anchor` tracks
    /// `(cx, cy)`, via `screen_to_ground_pan`'s saturation curve.
    pub fn drag_to(&mut self, cx: f64, cy: f64, drag_anchor: DVec2) {
        let drag_point = self.screen_to_ground_pan(cx, cy);
        self.pose.centre += drag_anchor - drag_point;
    }

    /// Translates centre directly by a world-space delta: no saturation, no
    /// fixed screen anchor. `pub(crate)`: lets a pan fling continue centre's
    /// raw world velocity after the drag that produced `drag_to` calls ends.
    pub(crate) fn translate_centre(&mut self, delta: DVec2) {
        self.pose.centre += delta;
    }

    /// Pitch by a screen-space `dy` drag (drag up = pitch on), mapped linearly
    /// in cos(pitch) space (see `PITCH_DRAG_COS_SPAN`); clamps to
    /// `[0, MAX_PITCH_DEG]`.
    pub fn pitch_by(&mut self, dy: f64) {
        let min_cos = Self::MAX_PITCH_DEG.to_radians().cos();
        let max_cos = 1.0; // cos(0)
        let target_cos = (self.pose.pitch.cos()
            + (dy / self.viewport.size.y) * Self::PITCH_DRAG_COS_SPAN)
            .clamp(min_cos, max_cos);
        self.adjust_pitch(target_cos.acos() - self.pose.pitch);
    }

    /// Adjusts pitch by a raw radians delta, clamped to `[0, MAX_PITCH_DEG]`.
    /// `pub(crate)`: lets a pitch fling drive pitch without `pitch_by`'s
    /// screen-drag scaling.
    pub(crate) fn adjust_pitch(&mut self, delta_rad: f64) {
        let min_pitch = 0.0_f64.to_radians();
        let max_pitch = Self::MAX_PITCH_DEG.to_radians();
        self.pose.pitch = (self.pose.pitch + delta_rad).clamp(min_pitch, max_pitch);
    }

    /// Forward projection: world point (implicitly z=0, the ground plane) -> screen
    /// px, or `None` if behind the camera (`w <= 0`, reachable at high pitch).
    pub fn world_to_screen(&self, world: DVec2) -> Option<DVec2> {
        let clip = self.matrix() * dvec4(world.x, world.y, 0.0, 1.0);
        if clip.w <= 0.0 {
            return None;
        }
        let ndc_x = clip.x / clip.w;
        let ndc_y = clip.y / clip.w;

        let sx = (ndc_x + 1.0) * 0.5 * self.viewport.size.x;
        let sy = (1.0 - ndc_y) * 0.5 * self.viewport.size.y;
        Some(DVec2::new(sx, sy))
    }

    /// Inverse projection: screen px -> world point on the ground plane (z=0).
    pub fn screen_to_world(&self, cx: f64, cy: f64) -> DVec2 {
        let x_clip = (2.0 * cx / self.viewport.size.x) - 1.0;
        let y_clip = 1.0 - (2.0 * cy / self.viewport.size.y);

        let inv_mat = self.matrix().inverse();
        let proj_near = inv_mat.project_point3(dvec3(x_clip, y_clip, 0.0));
        let proj_far = inv_mat.project_point3(dvec3(x_clip, y_clip, 1.0));

        let t = proj_near.z / (proj_near.z - proj_far.z);
        let hit = proj_near + (proj_far - proj_near) * t;
        DVec2::new(hit.x, hit.y)
    }

    /// `screen_to_world` with the drag distance saturated by `d_max * tanh(d /
    /// d_max)`: caps how far from centre a drag can reach, bounding pan speed
    /// (raw grab-drag panned too fast). Pins a drag's anchor.
    pub fn screen_to_ground_pan(&self, cx: f64, cy: f64) -> DVec2 {
        let k = 2.8;
        // World units of vertical viewport extent at this zoom, scaled by `k` — see
        // `scale`'s px-per-world-unit contract.
        let d_max = k * (self.viewport.size.y / self.scale());

        let hit = self.screen_to_world(cx, cy);
        let off = hit - self.pose.centre;
        let d = off.length();
        if d < 1e-9 {
            return hit;
        }

        let d_adjusted = d_max * (d / d_max).tanh();
        self.pose.centre + off * (d_adjusted / d)
    }

    /// Worst-case ground distance (world units) a corner ray may travel from
    /// centre. Numerical guard, not a product cap: near/past-horizon rays would
    /// otherwise unproject arbitrarily far. Derived from FOV + max pitch so it
    /// tracks retunes of either.
    fn ground_distance_cap(&self) -> f64 {
        let half_fov = (Self::CAM_FOV_DEG / 2.0).to_radians();
        let max_pitch = Self::MAX_PITCH_DEG.to_radians();
        // Clamped under 90 deg: divide-by-zero guard on tan, not a tuning knob.
        let grazing_angle = (half_fov + max_pitch).min(89.0_f64.to_radians());
        let multiplier = grazing_angle.tan() / half_fov.tan();

        let visible_height_pitch0 = self.viewport.size.y / self.scale();
        multiplier * visible_height_pitch0
    }

    /// `screen_to_world` clamped to `cap` world units from `centre`; never
    /// infinite/NaN, even for rays that miss the ground plane (at/past horizon).
    fn screen_to_ground_capped(&self, cx: f64, cy: f64, centre: DVec2, cap: f64) -> DVec2 {
        let x_clip = (2.0 * cx / self.viewport.size.x) - 1.0;
        let y_clip = 1.0 - (2.0 * cy / self.viewport.size.y);

        let inv_mat = self.matrix().inverse();
        let proj_near = inv_mat.project_point3(dvec3(x_clip, y_clip, 0.0));
        let proj_far = inv_mat.project_point3(dvec3(x_clip, y_clip, 1.0));

        let t = proj_near.z / (proj_near.z - proj_far.z);
        // The ray's own ground-plane direction, near -> far — the substitute
        // direction when the ray doesn't hit the ground plane in front of itself.
        let ground_dir =
            DVec2::new(proj_far.x - proj_near.x, proj_far.y - proj_near.y).normalize_or_zero();

        if !t.is_finite() || t <= 0.0 {
            return centre + ground_dir * cap;
        }

        let hit = proj_near + (proj_far - proj_near) * t;
        let point = DVec2::new(hit.x, hit.y);
        let offset = point - centre;
        let dist = offset.length();
        if dist <= cap || dist < 1e-9 {
            point
        } else {
            centre + (offset / dist) * cap
        }
    }

    /// `screen_to_world`, guarded by `ground_distance_cap` against the same
    /// near/past-horizon blowup `visible_ground_quad` guards. The unproject
    /// entry point for geometric FFI queries (tap-to-ground, corner pairs) —
    /// unlike `screen_to_ground_pan`, whose `tanh` saturation is drag-feel
    /// shaping, not a geometry guard.
    pub fn screen_to_world_capped(&self, cx: f64, cy: f64) -> DVec2 {
        let cap = self.ground_distance_cap();
        self.screen_to_ground_capped(cx, cy, self.pose.centre, cap)
    }

    /// Ground-plane quad the viewport covers: the four screen corners unprojected
    /// via `screen_to_ground_capped`. Order: NW, NE, SE, SW.
    /// `pub(crate)`: consumed by the tiles resident-set computation.
    pub(crate) fn visible_ground_quad(&self) -> [DVec2; 4] {
        let (w, h) = (self.viewport.size.x, self.viewport.size.y);
        // Screen centre always unprojects to `pose.centre` exactly: `matrix`'s
        // bearing/pitch rotations pivot around it, so it needs no ray cast here.
        let centre = self.pose.centre;
        let cap = self.ground_distance_cap();

        [
            self.screen_to_ground_capped(0.0, 0.0, centre, cap),
            self.screen_to_ground_capped(w, 0.0, centre, cap),
            self.screen_to_ground_capped(w, h, centre, cap),
            self.screen_to_ground_capped(0.0, h, centre, cap),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera(pose: Pose, w: f64, h: f64) -> Camera {
        Camera::new(pose, Viewport::new(w, h))
    }

    fn camera_with_insets(pose: Pose, w: f64, h: f64, insets: Insets) -> Camera {
        Camera::new(
            pose,
            Viewport {
                size: DVec2::new(w, h),
                insets,
                dpr: 1.0,
            },
        )
    }

    /// Drives pitch to an exact angle through `pitch_by` (no private-field access):
    /// saturate to 0 (cos = 1) with a large positive `dy`, then invert
    /// `pitch_by`'s cos-space formula for the `dy` that lands on `target_deg`.
    fn set_pitch_deg(camera: &mut Camera, target_deg: f64) {
        camera.pitch_by(1e12);
        let target_cos = target_deg.to_radians().cos();
        let dy = (target_cos - 1.0) * camera.viewport().size.y / Camera::PITCH_DRAG_COS_SPAN;
        camera.pitch_by(dy);
    }

    #[test]
    fn screen_round_trips_through_world_across_pose_sweep() {
        let (w, h) = (1000.0, 800.0);
        let screen_points = [
            (w * 0.5, h * 0.5),
            (w * 0.3, h * 0.35),
            (w * 0.7, h * 0.4),
            (w * 0.45, h * 0.65),
        ];

        // (centre, zoom, pitch_deg, bearing_deg) — a pan/zoom/pitch/bearing sweep.
        let poses: [(DVec2, f64, f64, f64); 5] = [
            (DVec2::new(0.5, 0.5), 8.0, 0.0, 0.0),
            (DVec2::new(0.2, 0.8), 12.0, Camera::MAX_PITCH_DEG - 1.0, 0.0),
            (DVec2::new(0.65, 0.3), 8.0, 30.0, 137.0),
            (DVec2::new(0.05, 0.95), 18.0, 45.0, 250.0),
            (DVec2::new(0.9, 0.1), Camera::MIN_ZOOM + 1.0, 60.0, 10.0),
        ];

        for (centre, zoom, pitch_deg, bearing_deg) in poses {
            let mut cam = camera(
                Pose {
                    centre,
                    zoom,
                    bearing: 0.0,
                    pitch: 0.0,
                },
                w,
                h,
            );
            set_pitch_deg(&mut cam, pitch_deg);
            cam.rotate_by(bearing_deg.to_radians());

            for (cx, cy) in screen_points {
                let world = cam.screen_to_world(cx, cy);
                let screen = cam.world_to_screen(world).unwrap_or_else(|| {
                    panic!(
                        "pose zoom={zoom} pitch={pitch_deg} bearing={bearing_deg}: \
                         expected Some for a point derived from screen_to_world({cx},{cy})"
                    )
                });
                assert!(
                    (screen.x - cx).abs() < 1e-6,
                    "pose zoom={zoom} pitch={pitch_deg} bearing={bearing_deg}: \
                     x round-trip failed, ({cx},{cy}) -> world {world:?} -> {screen:?}"
                );
                assert!(
                    (screen.y - cy).abs() < 1e-6,
                    "pose zoom={zoom} pitch={pitch_deg} bearing={bearing_deg}: \
                     y round-trip failed, ({cx},{cy}) -> world {world:?} -> {screen:?}"
                );
            }
        }
    }

    #[test]
    fn zoom_about_point_keeps_anchor_fixed() {
        let (w, h) = (1000.0, 800.0);
        let base = camera(
            Pose {
                centre: DVec2::new(0.4, 0.55),
                zoom: 10.0,
                bearing: 0.3,
                pitch: 0.0,
            },
            w,
            h,
        );
        let (cx, cy) = (w * 0.3, h * 0.7);

        for delta in [-8.0, -2.0, 0.5, 4.0, 15.0] {
            let mut cam = base;
            let world_before = cam.screen_to_world(cx, cy);
            cam.zoom_at(cx, cy, delta);
            let world_after = cam.screen_to_world(cx, cy);
            assert!(
                (world_before - world_after).length() < 1e-7,
                "delta={delta}: anchor moved from {world_before:?} to {world_after:?}"
            );
        }
    }

    #[test]
    fn rotate_about_point_keeps_anchor_fixed() {
        let (w, h) = (1000.0, 800.0);
        let base = camera(
            Pose {
                centre: DVec2::new(0.4, 0.55),
                zoom: 10.0,
                bearing: 0.0,
                pitch: 20.0_f64.to_radians(),
            },
            w,
            h,
        );
        let (cx, cy) = (w * 0.35, h * 0.6);

        for dtheta in [-2.5, -0.3, 0.1, 1.0, 4.0] {
            let mut cam = base;
            let world_before = cam.screen_to_world(cx, cy);
            cam.rotate_at(cx, cy, dtheta);
            let world_after = cam.screen_to_world(cx, cy);
            assert!(
                (world_before - world_after).length() < 1e-7,
                "dtheta={dtheta}: anchor moved from {world_before:?} to {world_after:?}"
            );
        }
    }

    #[test]
    fn rotation_preserves_shape_on_non_square_viewports() {
        let (w, h) = (400.0, 800.0);
        let eps = 1e-6;

        for bearing_deg in [0.0_f64, 30.0, 45.0, 137.0, 250.0] {
            let cam = camera(
                Pose {
                    centre: DVec2::new(0.5, 0.5),
                    zoom: 10.0,
                    bearing: bearing_deg.to_radians(),
                    pitch: 0.0,
                },
                w,
                h,
            );
            let origin = cam.world_to_screen(cam.pose().centre).unwrap();
            let px = cam
                .world_to_screen(cam.pose().centre + DVec2::new(eps, 0.0))
                .unwrap()
                - origin;
            let py = cam
                .world_to_screen(cam.pose().centre + DVec2::new(0.0, eps))
                .unwrap()
                - origin;

            // Equal world offsets stay equal on screen — no axis squash under rotation.
            assert!(
                (px.length() - py.length()).abs() < px.length() * 1e-9,
                "bearing={bearing_deg}: |px|={} |py|={}",
                px.length(),
                py.length()
            );
            // Orthogonal offsets stay orthogonal.
            assert!(
                px.dot(py).abs() < px.length() * py.length() * 1e-9,
                "bearing={bearing_deg}: axes sheared, dot={}",
                px.dot(py)
            );
            // And the px-per-world-unit contract holds at every bearing.
            assert!(
                (px.length() - eps * cam.scale()).abs() < eps * cam.scale() * 1e-9,
                "bearing={bearing_deg}: |px|={} expected {}",
                px.length(),
                eps * cam.scale()
            );
        }
    }

    #[test]
    fn north_is_up_at_bearing_zero() {
        let (w, h) = (1000.0, 1000.0);
        let cam = camera(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 8.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            w,
            h,
        );

        // World Y increases south: north of centre is *smaller* world Y.
        let north = cam
            .world_to_screen(DVec2::new(0.5, 0.5 - 1e-4))
            .expect("north point in view");
        let south = cam
            .world_to_screen(DVec2::new(0.5, 0.5 + 1e-4))
            .expect("south point in view");

        // Screen space is Y-down: "up" is a smaller screen Y.
        assert!(
            north.y < south.y,
            "north should render above south: north={north:?} south={south:?}"
        );
    }

    #[test]
    fn zoom_writes_outside_range_clamp_and_stay_monotonic() {
        let (w, h) = (1000.0, 800.0);
        let base = camera(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 10.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            w,
            h,
        );
        let (cx, cy) = (w / 2.0, h / 2.0);

        let mut below = base;
        below.zoom_at(cx, cy, -1e9);
        assert_eq!(below.pose().zoom, Camera::MIN_ZOOM);

        let mut above = base;
        above.zoom_at(cx, cy, 1e9);
        assert_eq!(above.pose().zoom, Camera::MAX_ZOOM);

        let mut prev = None;
        for delta in [-20.0, -5.0, -1.0, 0.0, 1.0, 5.0, 20.0] {
            let mut cam = base;
            cam.zoom_at(cx, cy, delta);
            let zoom = cam.pose().zoom;
            if let Some(prev_zoom) = prev {
                assert!(
                    zoom >= prev_zoom,
                    "zoom not monotonic: prev={prev_zoom} now={zoom} for delta={delta}"
                );
            }
            prev = Some(zoom);
        }
    }

    #[test]
    fn pitch_never_exceeds_max() {
        let (w, h) = (1000.0, 800.0);
        let base = camera(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 8.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            w,
            h,
        );
        let max_pitch = Camera::MAX_PITCH_DEG.to_radians();

        for dy in [-1e12, -1e6, -1000.0, -1.0, 0.0, 500.0] {
            let mut cam = base;
            cam.pitch_by(dy);
            let pitch = cam.pose().pitch;
            assert!(
                pitch <= max_pitch + 1e-9,
                "pitch {pitch} exceeded max {max_pitch} for dy={dy}"
            );
            assert!(pitch >= 0.0, "pitch {pitch} went below 0 for dy={dy}");
        }

        let mut saturated = base;
        saturated.pitch_by(-1e12);
        assert!((saturated.pose().pitch - max_pitch).abs() < 1e-9);
    }

    #[test]
    fn set_pose_clamps_zoom_below_floor() {
        let mut cam = camera(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 18.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            1000.0,
            800.0,
        );
        cam.set_pose(Pose {
            centre: DVec2::new(0.2, 0.3),
            zoom: Camera::MIN_ZOOM - 5.0,
            bearing: 1.0,
            pitch: 0.0,
        });
        assert_eq!(cam.pose().zoom, Camera::MIN_ZOOM);
    }

    #[test]
    fn set_pose_clamps_zoom_above_cap() {
        let mut cam = camera(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 18.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            1000.0,
            800.0,
        );
        cam.set_pose(Pose {
            centre: DVec2::new(0.2, 0.3),
            zoom: Camera::MAX_ZOOM + 5.0,
            bearing: 1.0,
            pitch: 0.0,
        });
        assert_eq!(cam.pose().zoom, Camera::MAX_ZOOM);
    }

    #[test]
    fn set_pose_clamps_pitch_at_max() {
        let mut cam = camera(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 15.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            1000.0,
            800.0,
        );
        let max_pitch = Camera::MAX_PITCH_DEG.to_radians();
        cam.set_pose(Pose {
            centre: DVec2::new(0.2, 0.3),
            zoom: 15.0,
            bearing: 1.0,
            pitch: max_pitch + 1.0,
        });
        assert_eq!(cam.pose().pitch, max_pitch);
    }

    #[test]
    fn set_pose_stores_in_range_pose_exactly() {
        let mut cam = camera(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 15.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            1000.0,
            800.0,
        );
        let in_range = Pose {
            centre: DVec2::new(0.33, 0.77),
            zoom: 16.5,
            bearing: 2.1,
            pitch: 0.5,
        };
        cam.set_pose(in_range);
        assert_eq!(cam.pose(), in_range);
    }

    /// The point of the cos-space remap: the same screen-space drag produces
    /// the same cos(pitch) change whether started near the bottom or the top
    /// of the range (a linear-degrees map would shrink the visible effect
    /// near the top instead).
    #[test]
    fn equal_drags_produce_equal_cos_pitch_deltas_at_both_ends_of_the_range() {
        let (w, h) = (1000.0, 800.0);
        // Derived from the tunables, not hard-coded: a drag consuming half
        // the high camera's clamp headroom stays unclamped at both ends no
        // matter how MAX_PITCH_DEG / PITCH_DRAG_COS_SPAN are tuned.
        let headroom = (Camera::MAX_PITCH_DEG - 5.0).to_radians().cos()
            - Camera::MAX_PITCH_DEG.to_radians().cos();
        let dy = -(headroom * 0.5) * h / Camera::PITCH_DRAG_COS_SPAN;

        let mut low = camera(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 10.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            w,
            h,
        );
        let mut high = camera(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 10.0,
                bearing: 0.0,
                pitch: (Camera::MAX_PITCH_DEG - 5.0).to_radians(),
            },
            w,
            h,
        );

        let low_cos_before = low.pose().pitch.cos();
        let high_cos_before = high.pose().pitch.cos();

        low.pitch_by(dy);
        high.pitch_by(dy);

        let low_delta = low.pose().pitch.cos() - low_cos_before;
        let high_delta = high.pose().pitch.cos() - high_cos_before;

        assert!(
            (low_delta - high_delta).abs() < 1e-9,
            "expected equal cos deltas: low={low_delta} high={high_delta}"
        );
    }

    #[test]
    fn saturated_pan_bounds_magnitude_and_approaches_identity() {
        let (w, h) = (1000.0, 800.0);
        let cam = camera(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 14.0,
                bearing: 0.2,
                pitch: 20.0_f64.to_radians(),
            },
            w,
            h,
        );
        let cy = h / 2.0;

        let mut prev_d_adj = 0.0_f64;
        for off_px in [1.0, 5.0, 20.0, 100.0, 400.0, 2000.0] {
            let cx = w / 2.0 + off_px;
            let raw = cam.screen_to_world(cx, cy);
            let d_raw = (raw - cam.pose().centre).length();
            let adjusted = cam.screen_to_ground_pan(cx, cy);
            let d_adj = (adjusted - cam.pose().centre).length();

            assert!(
                d_adj <= d_raw + 1e-12,
                "saturated pan exceeded input magnitude: d_adj={d_adj} d_raw={d_raw}"
            );
            assert!(
                d_adj >= prev_d_adj - 1e-12,
                "saturated pan not monotonic: prev={prev_d_adj} now={d_adj}"
            );
            prev_d_adj = d_adj;
        }

        // As the drag distance shrinks toward 0, the saturation curve should act as
        // identity (d_adjusted / d -> 1).
        let cx_tiny = w / 2.0 + 1e-3;
        let raw_tiny = cam.screen_to_world(cx_tiny, cy);
        let d_raw_tiny = (raw_tiny - cam.pose().centre).length();
        let adjusted_tiny = cam.screen_to_ground_pan(cx_tiny, cy);
        let d_adj_tiny = (adjusted_tiny - cam.pose().centre).length();
        assert!(
            (d_adj_tiny - d_raw_tiny).abs() < 1e-6 * d_raw_tiny.max(1.0),
            "saturated pan should be near-identity for a tiny drag: d_adj={d_adj_tiny} d_raw={d_raw_tiny}"
        );
    }

    #[test]
    fn ground_quad_stays_finite_at_max_pitch() {
        let (w, h) = (1000.0, 800.0);
        let mut cam = camera(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 15.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            w,
            h,
        );
        cam.pitch_by(-1e12); // saturate to MAX_PITCH_DEG via the public API

        for p in cam.visible_ground_quad() {
            assert!(
                p.x.is_finite() && p.y.is_finite(),
                "expected a finite guarded ground point, got {p:?}"
            );
        }
    }

    #[test]
    fn project_of_unproject_round_trips_through_lng_lat_across_pose_sweep() {
        let (w, h) = (1000.0, 800.0);
        // Corners + centre — the FFI's actual corner-pairs/tap-to-ground callers.
        let screen_points = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h), (w / 2.0, h / 2.0)];

        for pitch_deg in [0.0, 45.0, Camera::MAX_PITCH_DEG] {
            for bearing_deg in [0.0_f64, 137.0] {
                let mut cam = camera(
                    Pose {
                        centre: DVec2::new(0.5, 0.5),
                        zoom: 15.0,
                        bearing: 0.0,
                        pitch: 0.0,
                    },
                    w,
                    h,
                );
                set_pitch_deg(&mut cam, pitch_deg);
                cam.rotate_by(bearing_deg.to_radians());

                for (cx, cy) in screen_points {
                    let world = cam.screen_to_world_capped(cx, cy);
                    let (lng, lat) = world_to_lng_lat(world);
                    let world_back = lng_lat_to_world(lng, lat);
                    let screen = cam.world_to_screen(world_back).unwrap_or_else(|| {
                        panic!(
                            "pitch={pitch_deg} bearing={bearing_deg}: expected Some for \
                             ({cx},{cy})"
                        )
                    });
                    assert!(
                        (screen.x - cx).abs() < 1e-6,
                        "pitch={pitch_deg} bearing={bearing_deg}: x round-trip failed, \
                         ({cx},{cy}) -> world {world:?} -> lnglat ({lng},{lat}) -> {screen:?}"
                    );
                    assert!(
                        (screen.y - cy).abs() < 1e-6,
                        "pitch={pitch_deg} bearing={bearing_deg}: y round-trip failed, \
                         ({cx},{cy}) -> world {world:?} -> lnglat ({lng},{lat}) -> {screen:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn lng_lat_round_trips_through_world() {
        let samples = [
            (0.0, 0.0),
            (-180.0, 0.0),
            (179.999, -40.0),
            (30.5, 84.9),
            (-30.5, -84.9),
            (100.0, 51.5),
        ];
        for (lng, lat) in samples {
            let world = lng_lat_to_world(lng, lat);
            let (lng2, lat2) = world_to_lng_lat(world);
            assert!((lng2 - lng).abs() < 1e-9, "lng round trip: {lng} -> {lng2}");
            assert!((lat2 - lat).abs() < 1e-9, "lat round trip: {lat} -> {lat2}");
        }
    }

    #[test]
    fn depth_at_pitch_zero_is_centre_depth_for_every_ground_point() {
        let cam = camera(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 14.5,
                bearing: 0.0,
                pitch: 0.0,
            },
            400.0,
            800.0,
        );
        let d = cam.centre_depth();
        for p in [
            cam.pose().centre,
            DVec2::new(0.497, 0.503),
            DVec2::new(0.51, 0.488),
        ] {
            let depth = cam.ground_point_depth(p);
            assert!(
                (depth - d).abs() < d * 1e-12,
                "pitch 0 must flatten depth: got {depth}, centre depth {d}"
            );
        }
    }

    #[test]
    fn depth_increases_up_the_screen_when_pitched() {
        let mut cam = camera(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 14.5,
                bearing: 0.0,
                pitch: 0.0,
            },
            400.0,
            800.0,
        );
        set_pitch_deg(&mut cam, 45.0);

        let low = cam.ground_point_depth(cam.screen_to_world(200.0, 700.0));
        let mid = cam.ground_point_depth(cam.screen_to_world(200.0, 400.0));
        let high = cam.ground_point_depth(cam.screen_to_world(200.0, 100.0));

        assert!(low < mid && mid < high, "low {low}, mid {mid}, high {high}");

        // The screen centre unprojects to pose.centre, whose depth is the
        // centre depth by definition.
        let d = cam.centre_depth();
        assert!((mid - d).abs() < d * 1e-9);
    }

    #[test]
    fn depth_of_a_screen_pixel_is_bearing_invariant() {
        // The world point under a pixel changes with bearing; its depth must
        // not. screen_to_world derives from matrix(), depth from the hand-built
        // forward vector — agreement across bearings pins their conventions
        // to each other.
        let mut reference = None;
        for bearing_deg in [0.0_f64, 57.0, 133.0, 251.0] {
            let mut cam = camera(
                Pose {
                    centre: DVec2::new(0.5, 0.5),
                    zoom: 14.5,
                    bearing: bearing_deg.to_radians(),
                    pitch: 0.0,
                },
                400.0,
                800.0,
            );
            set_pitch_deg(&mut cam, 55.0);
            let depth = cam.ground_point_depth(cam.screen_to_world(120.0, 180.0));
            match reference {
                None => reference = Some(depth),
                Some(r) => assert!(
                    (depth - r).abs() < r * 1e-9,
                    "bearing {bearing_deg}: depth {depth} != reference {r}"
                ),
            }
        }
    }

    #[test]
    fn centre_depth_matches_ground_depth_at_centre_and_halves_per_zoom_level() {
        let pose = Pose {
            centre: DVec2::new(0.5, 0.5),
            zoom: 14.5,
            bearing: 20.0_f64.to_radians(),
            pitch: 0.0,
        };
        let mut cam = camera(pose, 400.0, 800.0);
        set_pitch_deg(&mut cam, 37.0);

        let d = cam.centre_depth();
        let at_centre = cam.ground_point_depth(cam.pose().centre);
        assert!((at_centre - d).abs() < d * 1e-9);

        let zoomed = camera(Pose { zoom: 15.5, ..pose }, 400.0, 800.0);
        let ratio = d / zoomed.centre_depth();
        assert!(
            (ratio - 2.0).abs() < 1e-9,
            "one zoom level in must halve centre depth, ratio {ratio}"
        );
    }

    #[test]
    fn world_to_screen_lands_pose_centre_on_inset_reduced_viewport_centre() {
        let (w, h) = (1000.0, 800.0);
        let insets = Insets {
            top: 120.0,
            right: 40.0,
            bottom: 20.0,
            left: 200.0,
        };
        let usable_centre = DVec2::new(
            insets.left + (w - insets.left - insets.right) / 2.0,
            insets.top + (h - insets.top - insets.bottom) / 2.0,
        );

        // (pitch_deg, bearing_deg) -- centre projection must hold at every tilt/rotation.
        for (pitch_deg, bearing_deg) in
            [(0.0_f64, 0.0_f64), (0.0, 137.0), (45.0, 0.0), (55.0, 210.0)]
        {
            let mut cam = camera_with_insets(
                Pose {
                    centre: DVec2::new(0.37, 0.62),
                    zoom: 12.0,
                    bearing: 0.0,
                    pitch: 0.0,
                },
                w,
                h,
                insets,
            );
            set_pitch_deg(&mut cam, pitch_deg);
            cam.rotate_by(bearing_deg.to_radians());

            let screen = cam.world_to_screen(cam.pose().centre).unwrap();
            assert!(
                (screen - usable_centre).length() < 1e-6,
                "pitch={pitch_deg} bearing={bearing_deg}: expected {usable_centre:?}, got {screen:?}"
            );
        }
    }

    #[test]
    fn screen_to_world_of_usable_centre_returns_pose_centre() {
        let (w, h) = (1000.0, 800.0);
        let insets = Insets {
            top: 120.0,
            right: 40.0,
            bottom: 20.0,
            left: 200.0,
        };
        let usable_centre = DVec2::new(
            insets.left + (w - insets.left - insets.right) / 2.0,
            insets.top + (h - insets.top - insets.bottom) / 2.0,
        );

        let mut cam = camera_with_insets(
            Pose {
                centre: DVec2::new(0.37, 0.62),
                zoom: 12.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            w,
            h,
            insets,
        );
        set_pitch_deg(&mut cam, 30.0);
        cam.rotate_by(80.0_f64.to_radians());

        let world = cam.screen_to_world(usable_centre.x, usable_centre.y);
        assert!(
            (world - cam.pose().centre).length() < 1e-9,
            "expected pose centre {:?}, got {world:?}",
            cam.pose().centre
        );
    }

    #[test]
    fn zero_insets_project_pose_centre_to_surface_centre() {
        let (w, h) = (1000.0, 800.0);
        let cam = camera(
            Pose {
                centre: DVec2::new(0.4, 0.3),
                zoom: 14.0,
                bearing: 25.0_f64.to_radians(),
                pitch: 0.0,
            },
            w,
            h,
        );
        let screen = cam.world_to_screen(cam.pose().centre).unwrap();
        assert!(
            (screen - DVec2::new(w / 2.0, h / 2.0)).length() < 1e-9,
            "expected surface centre, got {screen:?}"
        );
    }
}
