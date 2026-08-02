//! C ABI surface for the Flutter map renderer. Hand-rolled, `dart:ffi` friendly:
//! opaque pointer + plain scalar args only, no structs crossing the boundary.
//! Translation only — all engine logic lives in `map-core`.

mod error;

use std::time::Instant;

use map_core::camera::Camera;
use map_core::inertia::Inertia;
use map_core::render::Engine;

/// Opaque engine handle crossing the FFI boundary: the mobile harness — core
/// engine plus the camera/inertia/clock state the desktop harness keeps in its
/// app loop. Created whole by an init fn (`Box::into_raw`), destroyed exactly
/// once by `map_destroy` (`Box::from_raw`); Dart only ever carries the pointer.
#[allow(dead_code)]
pub struct MapEngine {
    engine: Engine,
    camera: Camera,
    inertia: Inertia,
    last_tick: Option<Instant>,
    dpr: f64,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn destroy_null_is_a_no_op() {
        unsafe { map_destroy(std::ptr::null_mut()) };
    }
}
