//! Location entry points crossing the FFI boundary.

use map_core::camera::{lng_lat_to_world, world_units_per_metre};
use map_core::puck;
use map_core::render::LocationPuck;

use crate::MapEngine;
use crate::error::MapStatus;

/// Longitude validation bound (deg): the full range.
const LNG_MAX_DEG: f64 = 180.0;
/// Latitude validation bound (deg): Web Mercator's own span.
const LAT_MAX_DEG: f64 = 85.06;

/// Validates and resolves a `map_set_location` call into `None` (clear) or a
/// world-space `LocationPuck`. `lng`/`lat` both `NaN` clears -- a mix is
/// rejected, same convention as `map_set_camera`'s centre fields. `heading_deg`
/// carries through unclamped, `NaN` meaning no valid heading (mirrors
/// `map_set_camera`'s bearing/pitch NaN-omit convention). Pure function (no
/// engine) so it unit-tests standalone; `Err` carries the
/// `map_set_location: ...` message.
fn resolve_location(
    lng: f64,
    lat: f64,
    accuracy_m: f32,
    heading_deg: f32,
) -> Result<Option<LocationPuck>, String> {
    for (name, v) in [("lng", lng), ("lat", lat)] {
        if v.is_infinite() {
            return Err(format!("map_set_location: infinite {name}"));
        }
    }

    if lng.is_nan() != lat.is_nan() {
        return Err("map_set_location: lng/lat must be both-or-neither".to_string());
    }
    if lng.is_nan() {
        return Ok(None);
    }

    if !(-LNG_MAX_DEG..=LNG_MAX_DEG).contains(&lng) {
        return Err(format!("map_set_location: lng out of range: {lng}"));
    }
    if !(-LAT_MAX_DEG..=LAT_MAX_DEG).contains(&lat) {
        return Err(format!("map_set_location: lat out of range: {lat}"));
    }
    if !accuracy_m.is_finite() || accuracy_m < 0.0 {
        return Err(format!(
            "map_set_location: accuracy_m must be finite and >= 0 (got {accuracy_m})"
        ));
    }
    if heading_deg.is_infinite() {
        return Err("map_set_location: infinite heading_deg".to_string());
    }

    Ok(Some(LocationPuck {
        world: lng_lat_to_world(lng, lat),
        radius_world: accuracy_m as f64 * world_units_per_metre(lat),
        heading_deg: if heading_deg.is_nan() {
            None
        } else {
            Some(heading_deg)
        },
    }))
}

/// Replaces the engine's location fix wholesale, or clears it: `lng`/`lat`
/// both `NaN` clears the fix (the accuracy-circle pass then draws nothing);
/// any other value must be a valid, in-range degree pair. `accuracy_m` is
/// the fix's accuracy radius in METRES, finite and `>= 0`, converted to
/// world units at the fix's own latitude before crossing into `map-core`'s
/// `LocationPuck::radius_world`. `heading_deg` is `NaN` for no valid heading,
/// otherwise degrees, unclamped. Takes effect next frame (see
/// `Engine::set_location`).
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_set_location(
    engine: *mut MapEngine,
    lng: f64,
    lat: f64,
    accuracy_m: f32,
    heading_deg: f32,
) -> i32 {
    crate::error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return MapStatus::NullPointer.fail("map_set_location: null engine pointer");
        };

        let location = match resolve_location(lng, lat, accuracy_m, heading_deg) {
            Ok(location) => location,
            Err(msg) => return MapStatus::InvalidArgument.fail(&msg),
        };

        e.engine.set_location(location);
        MapStatus::Ok as i32
    })
}

/// Toggles whether the engine draws the accuracy circle: `map_set_location`
/// still updates the stored fix and `map_get_location_vertices` regardless —
/// this only gates the GPU-rendered circle (see
/// `Engine::set_location_visible`). The location-puck dot widget's own
/// lifecycle switch: on while mounted, off once it isn't. `visible` is a C
/// bool: 0 = off, nonzero = on.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_set_location_visible(engine: *mut MapEngine, visible: i32) -> i32 {
    crate::error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return MapStatus::NullPointer.fail("map_set_location_visible: null engine pointer");
        };
        e.engine.set_location_visible(visible != 0);
        MapStatus::Ok as i32
    })
}

/// Writes this frame's location-puck vertices, screen-space logical px, flat
/// xy pairs: `dot_out` gets `map_core::puck::DOT_SEGMENTS` pairs, `cone_out`
/// gets `map_core::puck::CONE_VERTEX_COUNT` pairs — see `puck::dot_vertices`/
/// `cone_vertices`. A NaN pair marks nothing to draw there: every dot AND
/// cone pair when no location is set, every cone pair alone when the fix
/// carries no heading — the same convention `map_project_points` uses for a
/// point behind the camera. Independent of `map_set_location_visible`: these
/// always reflect the current fix, whether or not the accuracy circle is
/// drawn.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`. `dot_out` must be non-null and writable
/// for `2 * map_core::puck::DOT_SEGMENTS` f64s; `cone_out` must be non-null
/// and writable for `2 * map_core::puck::CONE_VERTEX_COUNT` f64s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_get_location_vertices(
    engine: *mut MapEngine,
    dot_out: *mut f64,
    cone_out: *mut f64,
) -> i32 {
    crate::error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return MapStatus::NullPointer.fail("map_get_location_vertices: null engine pointer");
        };
        if dot_out.is_null() {
            return MapStatus::InvalidArgument
                .fail("map_get_location_vertices: null dot_out pointer");
        }
        if cone_out.is_null() {
            return MapStatus::InvalidArgument
                .fail("map_get_location_vertices: null cone_out pointer");
        }

        let location = e.engine.location();
        let dot = puck::dot_vertices(&e.camera, location);
        let cone = puck::cone_vertices(&e.camera, location);

        // Safety: the caller contract in `# Safety` guarantees these are
        // writable for the documented lengths.
        let dot_slice = unsafe { std::slice::from_raw_parts_mut(dot_out, dot.len() * 2) };
        for (i, p) in dot.iter().enumerate() {
            dot_slice[i * 2] = p.x;
            dot_slice[i * 2 + 1] = p.y;
        }
        let cone_slice = unsafe { std::slice::from_raw_parts_mut(cone_out, cone.len() * 2) };
        for (i, p) in cone.iter().enumerate() {
            cone_slice[i * 2] = p.x;
            cone_slice[i * 2 + 1] = p.y;
        }

        MapStatus::Ok as i32
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

    use super::*;

    /// A real (offscreen) `MapEngine`, host-buildable since neither the
    /// Android nor iOS cfg-gated fields exist on this test target — mirrors
    /// `shapes.rs`'s own `test_engine`. Never pass this to `map_destroy` — it
    /// isn't heap-allocated.
    fn test_engine() -> MapEngine {
        let engine = pollster::block_on(map_core::render::Engine::new_offscreen(64, 64));
        let camera = map_core::camera::Camera::new(
            map_core::camera::Pose {
                centre: glam::DVec2::new(0.5, 0.5),
                zoom: 10.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            map_core::camera::Viewport::new(400.0, 800.0),
        );
        MapEngine {
            engine,
            camera,
            inertia: map_core::inertia::Inertia::new(),
            animator: map_core::ease::CameraAnimator::new(),
            touch: map_core::input::TouchController::new(),
            last_tick: None,
            dpr: 1.0,
            perf_logging: false,
            last_render_at: None,
            gpu_ts_support_logged: false,
            frame_counter: 0,
            last_pose: None,
            last_pose_change: std::time::Instant::now(),
        }
    }

    #[test]
    fn set_location_visible_null_engine_fails() {
        let status = unsafe { map_set_location_visible(std::ptr::null_mut(), 1) };
        assert_eq!(status, MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(crate::error::map_last_error());
            assert_eq!(
                msg.to_str().unwrap(),
                "map_set_location_visible: null engine pointer"
            );
        }
    }

    #[test]
    fn get_location_vertices_null_engine_fails() {
        let mut dot = [0.0_f64; puck::DOT_SEGMENTS * 2];
        let mut cone = [0.0_f64; puck::CONE_VERTEX_COUNT * 2];
        let status = unsafe {
            map_get_location_vertices(std::ptr::null_mut(), dot.as_mut_ptr(), cone.as_mut_ptr())
        };
        assert_eq!(status, MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(crate::error::map_last_error());
            assert_eq!(
                msg.to_str().unwrap(),
                "map_get_location_vertices: null engine pointer"
            );
        }
    }

    #[test]
    fn get_location_vertices_null_dot_out_fails() {
        let mut e = test_engine();
        let mut cone = [0.0_f64; puck::CONE_VERTEX_COUNT * 2];
        let status =
            unsafe { map_get_location_vertices(&mut e, std::ptr::null_mut(), cone.as_mut_ptr()) };
        assert_eq!(status, MapStatus::InvalidArgument as i32);
        unsafe {
            let msg = CStr::from_ptr(crate::error::map_last_error());
            assert_eq!(
                msg.to_str().unwrap(),
                "map_get_location_vertices: null dot_out pointer"
            );
        }
    }

    #[test]
    fn get_location_vertices_null_cone_out_fails() {
        let mut e = test_engine();
        let mut dot = [0.0_f64; puck::DOT_SEGMENTS * 2];
        let status =
            unsafe { map_get_location_vertices(&mut e, dot.as_mut_ptr(), std::ptr::null_mut()) };
        assert_eq!(status, MapStatus::InvalidArgument as i32);
        unsafe {
            let msg = CStr::from_ptr(crate::error::map_last_error());
            assert_eq!(
                msg.to_str().unwrap(),
                "map_get_location_vertices: null cone_out pointer"
            );
        }
    }

    #[test]
    fn get_location_vertices_writes_nan_with_no_location_set() {
        let mut e = test_engine();
        let mut dot = [0.0_f64; puck::DOT_SEGMENTS * 2];
        let mut cone = [0.0_f64; puck::CONE_VERTEX_COUNT * 2];
        let status =
            unsafe { map_get_location_vertices(&mut e, dot.as_mut_ptr(), cone.as_mut_ptr()) };
        assert_eq!(status, MapStatus::Ok as i32);
        assert!(dot.iter().all(|v| v.is_nan()));
        assert!(cone.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn get_location_vertices_writes_the_dot_but_not_the_cone_without_a_heading() {
        let mut e = test_engine();
        let status = unsafe { map_set_location(&mut e, 0.0, 0.0, 10.0, f32::NAN) };
        assert_eq!(status, MapStatus::Ok as i32);

        let mut dot = [0.0_f64; puck::DOT_SEGMENTS * 2];
        let mut cone = [0.0_f64; puck::CONE_VERTEX_COUNT * 2];
        let status =
            unsafe { map_get_location_vertices(&mut e, dot.as_mut_ptr(), cone.as_mut_ptr()) };
        assert_eq!(status, MapStatus::Ok as i32);
        assert!(dot.iter().all(|v| v.is_finite()));
        assert!(cone.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn get_location_vertices_writes_both_with_a_heading() {
        let mut e = test_engine();
        let status = unsafe { map_set_location(&mut e, 0.0, 0.0, 10.0, 45.0) };
        assert_eq!(status, MapStatus::Ok as i32);

        let mut dot = [0.0_f64; puck::DOT_SEGMENTS * 2];
        let mut cone = [0.0_f64; puck::CONE_VERTEX_COUNT * 2];
        let status =
            unsafe { map_get_location_vertices(&mut e, dot.as_mut_ptr(), cone.as_mut_ptr()) };
        assert_eq!(status, MapStatus::Ok as i32);
        assert!(dot.iter().all(|v| v.is_finite()));
        assert!(cone.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn set_location_null_engine_fails() {
        let status = unsafe { map_set_location(std::ptr::null_mut(), 0.0, 0.0, 10.0, f32::NAN) };
        assert_eq!(status, MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(crate::error::map_last_error());
            assert_eq!(
                msg.to_str().unwrap(),
                "map_set_location: null engine pointer"
            );
        }
    }

    #[test]
    fn resolve_location_both_nan_clears() {
        let result = resolve_location(f64::NAN, f64::NAN, 10.0, f32::NAN).unwrap();
        assert_eq!(result, None);
    }

    #[test]
    fn resolve_location_lng_without_lat_is_rejected() {
        let err = resolve_location(10.0, f64::NAN, 10.0, f32::NAN).unwrap_err();
        assert_eq!(err, "map_set_location: lng/lat must be both-or-neither");

        let err = resolve_location(f64::NAN, 10.0, 10.0, f32::NAN).unwrap_err();
        assert_eq!(err, "map_set_location: lng/lat must be both-or-neither");
    }

    #[test]
    fn resolve_location_infinite_lng_lat_is_rejected() {
        let err = resolve_location(f64::INFINITY, 0.0, 10.0, f32::NAN).unwrap_err();
        assert_eq!(err, "map_set_location: infinite lng");
        let err = resolve_location(0.0, f64::NEG_INFINITY, 10.0, f32::NAN).unwrap_err();
        assert_eq!(err, "map_set_location: infinite lat");
    }

    #[test]
    fn resolve_location_out_of_range_lng_is_rejected() {
        let err = resolve_location(200.0, 0.0, 10.0, f32::NAN).unwrap_err();
        assert_eq!(err, "map_set_location: lng out of range: 200");
    }

    #[test]
    fn resolve_location_out_of_range_lat_is_rejected() {
        let err = resolve_location(0.0, 90.0, 10.0, f32::NAN).unwrap_err();
        assert_eq!(err, "map_set_location: lat out of range: 90");
    }

    #[test]
    fn resolve_location_negative_accuracy_is_rejected() {
        let err = resolve_location(0.0, 0.0, -1.0, f32::NAN).unwrap_err();
        assert_eq!(
            err,
            "map_set_location: accuracy_m must be finite and >= 0 (got -1)"
        );
    }

    #[test]
    fn resolve_location_nan_accuracy_is_rejected() {
        let err = resolve_location(0.0, 0.0, f32::NAN, f32::NAN).unwrap_err();
        assert_eq!(
            err,
            "map_set_location: accuracy_m must be finite and >= 0 (got NaN)"
        );
    }

    #[test]
    fn resolve_location_infinite_heading_is_rejected() {
        let err = resolve_location(0.0, 0.0, 10.0, f32::INFINITY).unwrap_err();
        assert_eq!(err, "map_set_location: infinite heading_deg");
    }

    #[test]
    fn resolve_location_nan_heading_means_no_heading() {
        let location = resolve_location(0.0, 0.0, 10.0, f32::NAN).unwrap().unwrap();
        assert_eq!(location.heading_deg, None);
    }

    #[test]
    fn resolve_location_finite_heading_carries_through_unclamped() {
        let location = resolve_location(0.0, 0.0, 10.0, 725.0).unwrap().unwrap();
        assert_eq!(location.heading_deg, Some(725.0));
    }

    #[test]
    fn resolve_location_happy_path_converts_degrees_and_metres() {
        let location = resolve_location(30.0, 0.0, 100.0, 45.0).unwrap().unwrap();
        assert_eq!(location.world, lng_lat_to_world(30.0, 0.0));
        let expected_radius = 100.0 * world_units_per_metre(0.0);
        assert!(
            (location.radius_world - expected_radius).abs() < 1e-12,
            "got {} want {}",
            location.radius_world,
            expected_radius
        );
        assert_eq!(location.heading_deg, Some(45.0));
    }
}
