//! Camera entry points crossing the FFI boundary.

use map_core::camera::world_to_lng_lat;

use crate::MapEngine;
use crate::error::{self, MapStatus};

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

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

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
}
