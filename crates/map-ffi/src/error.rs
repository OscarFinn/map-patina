//! Status codes and the last-error message for the C ABI surface.

use std::cell::RefCell;
use std::ffi::{CString, c_char};

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

/// Status codes returned across the FFI boundary; mirrored as constants on the Dart side.
/// Append only: never renumber, never reuse a value
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum MapStatus {
    Ok = 0,
    NullPointer = -1,
    Panic = -2,
    InvalidArgument = -3,
}

impl MapStatus {
    #[allow(dead_code)]
    pub(crate) fn fail(self, msg: &str) -> i32 {
        set_last_error(msg);
        self as i32
    }
}

#[allow(dead_code)]
pub(crate) fn set_last_error(msg: &str) {
    let clean = msg.replace('\0', "");
    // Can't fail: NULs stripped above.
    let text = CString::new(clean).unwrap();
    LAST_ERROR.with(|slot| slot.replace(text));
}

/// Returns the address of the last failure message.
/// Address is only valid until next failure on this thread.
/// Empty string before any failure, never null.
/// The caller must copy immediately, never store the address.
#[unsafe(no_mangle)]
pub extern "C" fn map_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

/// Runs an FFI entry point's body, converting any panic into `MapStatus::Panic`.
/// A panic must never unwind across the C boundary — it would abort the process.
/// After a `Panic` return the engine is poisoned: the only legal next call is `map_destroy`.
pub(crate) fn ffi_guard(f: impl FnOnce() -> i32) -> i32 {
    ffi_guard_or(MapStatus::Panic as i32, f)
}

pub(crate) fn ffi_guard_or<T>(fallback: T, f: impl FnOnce() -> T) -> T {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                *s
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.as_str()
            } else {
                "panic (no message)"
            };
            set_last_error(msg);
            fallback
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

    use super::*;

    #[test]
    fn last_error_round_trips() {
        let err_msg = "Test error";
        set_last_error(err_msg);
        unsafe {
            let map_err = CStr::from_ptr(map_last_error());
            assert_eq!(map_err.to_str().unwrap(), err_msg);
        }
    }

    #[test]
    fn interior_zero_byte_is_stripped() {
        let err_msg = "zero\0byte error";
        let msg_no_zero_byte = "zerobyte error";
        set_last_error(err_msg);
        unsafe {
            let result = CStr::from_ptr(map_last_error());
            assert_eq!(result.to_str().unwrap(), msg_no_zero_byte);
        }
    }

    #[test]
    fn fail_returns_code_and_stores_message() {
        let err_msg = "bad input";
        assert_eq!(MapStatus::InvalidArgument.fail(err_msg), -3);
        unsafe {
            let result = CStr::from_ptr(map_last_error());
            assert_eq!(result.to_str().unwrap(), err_msg);
        }
    }

    #[test]
    fn closure_returning_0_passes_through_as_0() {
        let status = ffi_guard(|| 0);
        assert_eq!(status, 0);
    }

    #[test]
    fn ffi_guard_returns_panic_code_and_sets_error() {
        let err_code = ffi_guard(|| panic!("boom"));
        assert_eq!(err_code, -2);
        unsafe {
            let result = CStr::from_ptr(map_last_error());
            assert_eq!(result.to_str().unwrap(), "boom");
        }
    }
}
