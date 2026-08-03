//! C ABI surface for the Flutter map renderer. Hand-rolled, `dart:ffi` friendly:
//! opaque pointer + plain scalar args only, no structs crossing the boundary.
//! Translation only — all engine logic lives in `map-core`.

mod error;

#[cfg(target_os = "android")]
mod android;

use std::ffi::CStr;
use std::time::Instant;

use core::ffi::c_char;

use map_core::camera::{Camera, Viewport};
use map_core::inertia::Inertia;
use map_core::render::Engine;
use map_core::tiles::HttpTileSource;

use crate::error::MapStatus;

/// Opaque engine handle crossing the FFI boundary: the mobile harness — core
/// engine plus the camera/inertia/clock state the desktop harness keeps in its
/// app loop. Created whole by an init fn (`Box::into_raw`), destroyed exactly
/// once by `map_destroy` (`Box::from_raw`); Dart only ever carries the pointer.
// Fields are only constructed and read by platform init/entry paths; host
// (desktop) builds compile the struct without ever touching them.
#[allow(dead_code)]
pub struct MapEngine {
    engine: Engine,
    camera: Camera,
    inertia: Inertia,
    last_tick: Option<Instant>,
    dpr: f64,
    #[cfg(target_os = "android")]
    native_window: ndk::native_window::NativeWindow,
}

/// Destroys a `MapEngine`, releasing everything it owns. Null is a no-op
/// (recorded in last-error to help catch double-destroy bugs).
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not already passed to `map_destroy`. After this call the pointer is dead —
/// passing it to any other function is undefined behaviour.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_destroy(engine: *mut MapEngine) {
    let _ = error::ffi_guard(|| {
        if engine.is_null() {
            return error::MapStatus::NullPointer.fail("map_destroy: null engine pointer");
        }
        drop(unsafe { Box::from_raw(engine) });
        error::MapStatus::Ok as i32
    });
}

/// Renders one frame with the current camera pose.
/// Returns 1 if the engine wants another frame (content still loading/animating),
/// 0 when idle — the Dart ticker uses this to stop scheduling frames — or a
/// negative status code on failure.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_render(engine: *mut MapEngine) -> i32 {
    error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return error::MapStatus::NullPointer.fail("map_render: null engine pointer");
        };
        if e.engine.render(&e.camera) { 1 } else { 0 }
    })
}

/// Reconfigures the render surface and camera viewport for a new size, e.g.
/// rotation or fold/unfold. `width`/`height` are physical px; `dpr` refreshes
/// the stored ratio because a fold can change panel density without teardown.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_resize(
    engine: *mut MapEngine,
    width: u32,
    height: u32,
    dpr: f64,
) -> i32 {
    error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return error::MapStatus::NullPointer.fail("map_resize: null engine pointer");
        };
        e.engine.resize(width, height);
        e.camera
            .set_viewport(Viewport::new(width as f64 / dpr, height as f64 / dpr));
        e.dpr = dpr;
        error::MapStatus::Ok as i32
    })
}

#[cfg(target_os = "android")]
static LOG_INIT: std::sync::Once = std::sync::Once::new();

/// Installs the logcat backend for the log facade.
/// Once-guarded: nativeInit runs again on surface recreate.
#[cfg(target_os = "android")]
fn init_logging() {
    LOG_INIT.call_once(|| {
        android_logger::init_once(
            android_logger::Config::default().with_max_level(log::LevelFilter::Debug),
        );
    });
}

/// Points the engine at the HTTP tile source (cache dir + API key), replaces any
/// existing source.
///
/// # Safety
/// - `engine`: must be null or a pointer previously returned by an init fn and
///   not yet passed to `map_destroy`.
/// - `cache_dir`, `api_key`: borrow-for-call - valid, zero-terminated C strings,
///   unchanged for the duration of the call; copied before return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_set_tile_source(
    engine: *mut MapEngine,
    cache_dir: *const c_char,
    api_key: *const c_char,
) -> i32 {
    error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return error::MapStatus::NullPointer.fail("map_set_tile_source: null engine pointer");
        };

        if cache_dir.is_null() {
            return error::MapStatus::InvalidArgument.fail("map_set_tile_source: null cache_dir");
        }

        if api_key.is_null() {
            return error::MapStatus::InvalidArgument.fail("map_set_tile_source: null api_key");
        }

        let Ok(dir) = (unsafe { CStr::from_ptr(cache_dir).to_str() }) else {
            return MapStatus::InvalidArgument
                .fail("map_set_tile_source: cache_dir is not valid UTF-8");
        };

        let Ok(key) = (unsafe { CStr::from_ptr(api_key).to_str() }) else {
            return MapStatus::InvalidArgument
                .fail("map_set_tile_source: api_key is not valid UTF-8");
        };

        if dir.is_empty() {
            return error::MapStatus::InvalidArgument.fail("map_set_tile_source: empty cache_dir");
        }

        e.engine
            .set_tile_source(Box::new(HttpTileSource::new(dir, key.to_owned())));

        MapStatus::Ok as i32
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn destroy_null_is_a_no_op() {
        unsafe { map_destroy(std::ptr::null_mut()) };
    }

    #[test]
    fn set_tile_source_null_engine_fails() {
        let cache_dir = std::ffi::CString::new("cache").unwrap();
        let api_key = std::ffi::CString::new("key").unwrap();
        let status = unsafe {
            map_set_tile_source(std::ptr::null_mut(), cache_dir.as_ptr(), api_key.as_ptr())
        };
        assert_eq!(status, error::MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(error::map_last_error());
            assert_eq!(
                msg.to_str().unwrap(),
                "map_set_tile_source: null engine pointer"
            );
        }
    }
}
