//! Camera entry points crossing the FFI boundary.

use map_core::camera::{Insets, Pose, Viewport, lng_lat_to_world, world_to_lng_lat};

use crate::MapEngine;
use crate::error::{self, MapStatus};

/// Longitude validation bound (deg): the full range.
const LNG_MAX_DEG: f64 = 180.0;
/// Latitude validation bound (deg): Web Mercator's own limit.
const LAT_MAX_DEG: f64 = 85.05113;

/// Overlays a `map_set_camera` call's args onto `current`: NaN keeps that
/// field, lng/lat convert to world via `lng_lat_to_world`, bearing/pitch
/// degrees -> radians. Zoom/bearing are not range-validated here — `zoom`
/// clamps in `Camera::set_pose`, `bearing` is unclamped. Pure function (no
/// engine) so it unit-tests standalone; `Err` carries the
/// `map_set_camera: ...` message.
fn overlay_pose(
    current: Pose,
    lng: f64,
    lat: f64,
    zoom: f64,
    bearing: f64,
    pitch: f64,
    duration_s: f64,
) -> Result<Pose, String> {
    for (name, v) in [
        ("lng", lng),
        ("lat", lat),
        ("zoom", zoom),
        ("bearing", bearing),
        ("pitch", pitch),
        ("duration_s", duration_s),
    ] {
        if v.is_infinite() {
            return Err(format!("map_set_camera: infinite {name}"));
        }
    }

    if lng.is_nan() != lat.is_nan() {
        return Err("map_set_camera: lng/lat must be both-or-neither".to_string());
    }

    let centre = if lng.is_nan() {
        current.centre
    } else {
        if !(-LNG_MAX_DEG..=LNG_MAX_DEG).contains(&lng) {
            return Err("map_set_camera: lng out of range".to_string());
        }
        if !(-LAT_MAX_DEG..=LAT_MAX_DEG).contains(&lat) {
            return Err("map_set_camera: lat out of range".to_string());
        }
        lng_lat_to_world(lng, lat)
    };

    // Catches NaN too (NaN != 0.0 is true) — a NaN duration is invalid,
    // same as any other nonzero value.
    if duration_s != 0.0 {
        return Err("map_set_camera: nonzero duration unsupported".to_string());
    }

    Ok(Pose {
        centre,
        zoom: if zoom.is_nan() { current.zoom } else { zoom },
        bearing: if bearing.is_nan() {
            current.bearing
        } else {
            bearing.to_radians()
        },
        pitch: if pitch.is_nan() {
            current.pitch
        } else {
            pitch.to_radians()
        },
    })
}

/// Writes the current camera pose as 5 doubles into `out`:
/// `[lng, lat, zoom, bearing, pitch]`. lng/lat/bearing/pitch are degrees,
/// zoom as-is — the camera stores bearing/pitch in radians, converted here.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`. `out` must be non-null and writable for
/// 5 f64s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_get_pose(engine: *mut MapEngine, out: *mut f64) -> i32 {
    error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_ref() }) else {
            return MapStatus::NullPointer.fail("map_get_pose: null engine pointer");
        };
        if out.is_null() {
            return MapStatus::InvalidArgument.fail("map_get_pose: null out pointer");
        }

        let pose = e.camera.pose();
        let (lng, lat) = world_to_lng_lat(pose.centre);

        // Safety: the caller contract in `# Safety` guarantees 5 contiguous,
        // writable f64s behind `out`.
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out, 5) };
        out_slice[0] = lng;
        out_slice[1] = lat;
        out_slice[2] = pose.zoom;
        out_slice[3] = pose.bearing.to_degrees();
        out_slice[4] = pose.pitch.to_degrees();

        MapStatus::Ok as i32
    })
}

/// Overlays a partial pose write onto the camera: NaN args keep that
/// field's current value, per field. lng/lat convert through
/// `lng_lat_to_world`; bearing/pitch degrees -> radians -- same units as
/// `map_get_pose`, both directions. Applied via `Camera::set_pose`, so zoom
/// clamps to the engine's range and pitch to its max; bearing is
/// unclamped. A successful write cancels any active fling, the same
/// mechanism touch-down uses -- one pose driver at a time.
///
/// `duration_s` must be `0.0`; nonzero is reserved for eased moves.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_set_camera(
    engine: *mut MapEngine,
    lng: f64,
    lat: f64,
    zoom: f64,
    bearing: f64,
    pitch: f64,
    duration_s: f64,
) -> i32 {
    error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return MapStatus::NullPointer.fail("map_set_camera: null engine pointer");
        };

        let pose = match overlay_pose(e.camera.pose(), lng, lat, zoom, bearing, pitch, duration_s) {
            Ok(pose) => pose,
            Err(msg) => return MapStatus::InvalidArgument.fail(&msg),
        };

        e.camera.set_pose(pose);
        e.inertia.cancel_all();

        MapStatus::Ok as i32
    })
}

/// Validates a `map_set_insets` call's args against the current viewport size:
/// non-finite or negative -> per-field error; an inset pair leaving no usable
/// rect (`left + right >=` width or `top + bottom >=` height) -> error. Pure
/// function (no engine) so it unit-tests standalone; `Err` carries the
/// `map_set_insets: ...` message.
fn validate_insets(
    viewport_size: glam::DVec2,
    top: f64,
    right: f64,
    bottom: f64,
    left: f64,
) -> Result<Insets, String> {
    for (name, v) in [
        ("top", top),
        ("right", right),
        ("bottom", bottom),
        ("left", left),
    ] {
        if !v.is_finite() {
            return Err(format!("map_set_insets: non-finite {name}"));
        }
        if v < 0.0 {
            return Err(format!("map_set_insets: negative {name}"));
        }
    }

    if left + right >= viewport_size.x {
        return Err("map_set_insets: left + right leaves no usable width".to_string());
    }
    if top + bottom >= viewport_size.y {
        return Err("map_set_insets: top + bottom leaves no usable height".to_string());
    }

    Ok(Insets {
        top,
        right,
        bottom,
        left,
    })
}

/// Sets the camera's content insets (logical px): the pose centre projects to
/// the centre of the inset-reduced viewport rather than the surface centre.
/// Applied via `Camera::set_viewport`, keeping the current size/dpr.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_set_insets(
    engine: *mut MapEngine,
    top: f64,
    right: f64,
    bottom: f64,
    left: f64,
) -> i32 {
    error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return MapStatus::NullPointer.fail("map_set_insets: null engine pointer");
        };

        let viewport = e.camera.viewport();
        let insets = match validate_insets(viewport.size, top, right, bottom, left) {
            Ok(insets) => insets,
            Err(msg) => return MapStatus::InvalidArgument.fail(&msg),
        };

        e.camera.set_viewport(Viewport { insets, ..viewport });

        MapStatus::Ok as i32
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

    use glam::DVec2;

    use super::*;

    #[test]
    fn get_pose_null_engine_fails() {
        let mut out = [0.0_f64; 5];
        let status = unsafe { map_get_pose(std::ptr::null_mut(), out.as_mut_ptr()) };
        assert_eq!(status, error::MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(error::map_last_error());
            assert_eq!(msg.to_str().unwrap(), "map_get_pose: null engine pointer");
        }
    }

    #[test]
    fn set_camera_null_engine_fails() {
        let status = unsafe { map_set_camera(std::ptr::null_mut(), 0.0, 0.0, 15.0, 0.0, 0.0, 0.0) };
        assert_eq!(status, error::MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(error::map_last_error());
            assert_eq!(msg.to_str().unwrap(), "map_set_camera: null engine pointer");
        }
    }

    #[test]
    fn set_insets_null_engine_fails() {
        let status = unsafe { map_set_insets(std::ptr::null_mut(), 0.0, 0.0, 0.0, 0.0) };
        assert_eq!(status, error::MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(error::map_last_error());
            assert_eq!(msg.to_str().unwrap(), "map_set_insets: null engine pointer");
        }
    }

    #[test]
    fn validate_insets_non_finite_is_rejected() {
        let size = DVec2::new(1000.0, 800.0);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = validate_insets(size, bad, 0.0, 0.0, 0.0).unwrap_err();
            assert_eq!(err, "map_set_insets: non-finite top");
        }
    }

    #[test]
    fn validate_insets_negative_is_rejected() {
        let size = DVec2::new(1000.0, 800.0);
        let err = validate_insets(size, 0.0, -1.0, 0.0, 0.0).unwrap_err();
        assert_eq!(err, "map_set_insets: negative right");
    }

    #[test]
    fn validate_insets_rejects_zero_usable_width() {
        let size = DVec2::new(1000.0, 800.0);
        let err = validate_insets(size, 0.0, 500.0, 0.0, 500.0).unwrap_err();
        assert_eq!(err, "map_set_insets: left + right leaves no usable width");
    }

    #[test]
    fn validate_insets_rejects_zero_usable_height() {
        let size = DVec2::new(1000.0, 800.0);
        let err = validate_insets(size, 400.0, 0.0, 400.0, 0.0).unwrap_err();
        assert_eq!(err, "map_set_insets: top + bottom leaves no usable height");
    }

    #[test]
    fn validate_insets_accepts_a_valid_set() {
        let size = DVec2::new(1000.0, 800.0);
        let insets = validate_insets(size, 100.0, 40.0, 20.0, 200.0).unwrap();
        assert_eq!(
            insets,
            Insets {
                top: 100.0,
                right: 40.0,
                bottom: 20.0,
                left: 200.0,
            }
        );
    }

    fn base_pose() -> Pose {
        Pose {
            centre: DVec2::new(0.5, 0.5),
            zoom: 15.0,
            bearing: 0.1,
            pitch: 0.2,
        }
    }

    #[test]
    fn overlay_pose_all_nan_keeps_current_pose() {
        let current = base_pose();
        let result = overlay_pose(
            current,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            0.0,
        )
        .unwrap();
        assert_eq!(result, current);
    }

    #[test]
    fn overlay_pose_each_field_nan_keeps_only_that_field() {
        let current = base_pose();

        let zoom_kept = overlay_pose(current, 10.0, 20.0, f64::NAN, 0.3, 0.1, 0.0).unwrap();
        assert_eq!(zoom_kept.zoom, current.zoom);

        let bearing_kept = overlay_pose(current, 10.0, 20.0, 16.0, f64::NAN, 0.1, 0.0).unwrap();
        assert_eq!(bearing_kept.bearing, current.bearing);

        let pitch_kept = overlay_pose(current, 10.0, 20.0, 16.0, 0.3, f64::NAN, 0.0).unwrap();
        assert_eq!(pitch_kept.pitch, current.pitch);

        let centre_kept = overlay_pose(current, f64::NAN, f64::NAN, 16.0, 0.3, 0.1, 0.0).unwrap();
        assert_eq!(centre_kept.centre, current.centre);
    }

    #[test]
    fn overlay_pose_lng_without_lat_is_rejected() {
        let err = overlay_pose(base_pose(), 10.0, f64::NAN, 15.0, 0.0, 0.0, 0.0).unwrap_err();
        assert_eq!(err, "map_set_camera: lng/lat must be both-or-neither");

        let err = overlay_pose(base_pose(), f64::NAN, 10.0, 15.0, 0.0, 0.0, 0.0).unwrap_err();
        assert_eq!(err, "map_set_camera: lng/lat must be both-or-neither");
    }

    #[test]
    fn overlay_pose_infinite_argument_is_rejected() {
        let template = [10.0_f64, 20.0, 15.0, 0.0, 0.0, 0.0];
        for i in 0..template.len() {
            let mut args = template;
            args[i] = f64::INFINITY;
            let err = overlay_pose(
                base_pose(),
                args[0],
                args[1],
                args[2],
                args[3],
                args[4],
                args[5],
            )
            .unwrap_err();
            assert!(
                err.starts_with("map_set_camera: infinite"),
                "arg index {i}: {err}"
            );
        }
    }

    #[test]
    fn overlay_pose_out_of_range_lat_is_rejected() {
        let err = overlay_pose(base_pose(), 10.0, 90.0, 15.0, 0.0, 0.0, 0.0).unwrap_err();
        assert_eq!(err, "map_set_camera: lat out of range");
    }

    #[test]
    fn overlay_pose_out_of_range_lng_is_rejected() {
        let err = overlay_pose(base_pose(), 200.0, 10.0, 15.0, 0.0, 0.0, 0.0).unwrap_err();
        assert_eq!(err, "map_set_camera: lng out of range");
    }

    #[test]
    fn overlay_pose_converts_degrees_to_radians() {
        let result = overlay_pose(base_pose(), 90.0, 0.0, 15.0, 45.0, 30.0, 0.0).unwrap();
        assert!((result.bearing - 45.0_f64.to_radians()).abs() < 1e-12);
        assert!((result.pitch - 30.0_f64.to_radians()).abs() < 1e-12);
        assert_eq!(result.centre, lng_lat_to_world(90.0, 0.0));
    }

    #[test]
    fn overlay_pose_nonzero_duration_is_rejected() {
        let err = overlay_pose(
            base_pose(),
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            1.0,
        )
        .unwrap_err();
        assert_eq!(err, "map_set_camera: nonzero duration unsupported");
    }

    #[test]
    fn overlay_pose_nan_duration_is_rejected() {
        let err = overlay_pose(
            base_pose(),
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        )
        .unwrap_err();
        assert_eq!(err, "map_set_camera: nonzero duration unsupported");
    }
}
