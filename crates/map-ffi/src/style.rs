//! Style entry points crossing the FFI boundary.

use map_core::tiles::Paint;

use crate::MapEngine;
use crate::error::MapStatus;

/// Validates and unpacks a `map_set_style` call's flat RGB buffer into
/// `Paint::COUNT` triples, `Paint::ALL` row order. Rejects a `len` mismatch,
/// any non-finite value, any value outside `0.0..=1.0`. Pure function (no
/// engine) so it unit-tests standalone; `Err` carries the
/// `map_set_style: ...` message.
fn validate_palette(colors: &[f32]) -> Result<[[f32; 3]; Paint::COUNT], String> {
    if colors.len() != Paint::COUNT * 3 {
        return Err(format!(
            "map_set_style: len must be {}, got {}",
            Paint::COUNT * 3,
            colors.len()
        ));
    }

    for (i, &v) in colors.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("map_set_style: non-finite value at index {i}"));
        }
        if !(0.0..=1.0).contains(&v) {
            return Err(format!(
                "map_set_style: value at index {i} out of 0-1 range"
            ));
        }
    }

    let mut palette = [[0.0_f32; 3]; Paint::COUNT];
    for (row, chunk) in palette.iter_mut().zip(colors.chunks_exact(3)) {
        *row = [chunk[0], chunk[1], chunk[2]];
    }
    Ok(palette)
}

/// Replaces the engine's palette wholesale: `colors` is `Paint::COUNT` flat
/// RGB triples, 0-1 floats, `Paint::ALL` row order (all rows, including
/// `Debug`). Takes effect next frame (see `Engine::set_palette`).
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`. `colors` must be non-null and readable
/// for `len` contiguous f32s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_set_style(
    engine: *mut MapEngine,
    colors: *const f32,
    len: usize,
) -> i32 {
    crate::error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return MapStatus::NullPointer.fail("map_set_style: null engine pointer");
        };
        if colors.is_null() {
            return MapStatus::InvalidArgument.fail("map_set_style: null colors pointer");
        }

        // Safety: the caller contract in `# Safety` guarantees `len`
        // contiguous, readable f32s behind `colors`.
        let slice = unsafe { std::slice::from_raw_parts(colors, len) };
        let palette = match validate_palette(slice) {
            Ok(palette) => palette,
            Err(msg) => return MapStatus::InvalidArgument.fail(&msg),
        };

        e.engine.set_palette(&palette);

        MapStatus::Ok as i32
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

    use super::*;

    #[test]
    fn set_style_null_engine_fails() {
        let colors = [0.0_f32; Paint::COUNT * 3];
        let status = unsafe { map_set_style(std::ptr::null_mut(), colors.as_ptr(), colors.len()) };
        assert_eq!(status, crate::error::MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(crate::error::map_last_error());
            assert_eq!(msg.to_str().unwrap(), "map_set_style: null engine pointer");
        }
    }

    #[test]
    fn validate_palette_len_mismatch_is_rejected() {
        let colors = [0.0_f32; Paint::COUNT * 3 - 3];
        let err = validate_palette(&colors).unwrap_err();
        assert_eq!(
            err,
            format!(
                "map_set_style: len must be {}, got {}",
                Paint::COUNT * 3,
                colors.len()
            )
        );
    }

    #[test]
    fn validate_palette_nan_is_rejected() {
        let mut colors = [0.5_f32; Paint::COUNT * 3];
        colors[10] = f32::NAN;
        let err = validate_palette(&colors).unwrap_err();
        assert_eq!(err, "map_set_style: non-finite value at index 10");
    }

    #[test]
    fn validate_palette_infinite_is_rejected() {
        let mut colors = [0.5_f32; Paint::COUNT * 3];
        colors[3] = f32::INFINITY;
        let err = validate_palette(&colors).unwrap_err();
        assert_eq!(err, "map_set_style: non-finite value at index 3");
    }

    #[test]
    fn validate_palette_out_of_range_is_rejected() {
        let mut colors = [0.5_f32; Paint::COUNT * 3];
        colors[5] = 1.5;
        let err = validate_palette(&colors).unwrap_err();
        assert_eq!(err, "map_set_style: value at index 5 out of 0-1 range");

        let mut colors = [0.5_f32; Paint::COUNT * 3];
        colors[7] = -0.1;
        let err = validate_palette(&colors).unwrap_err();
        assert_eq!(err, "map_set_style: value at index 7 out of 0-1 range");
    }

    #[test]
    fn validate_palette_happy_path_packs_row_order() {
        let mut colors = [0.0_f32; Paint::COUNT * 3];
        // Row 1 (Trunk) = [0.1, 0.2, 0.3], rest stay zero.
        colors[3] = 0.1;
        colors[4] = 0.2;
        colors[5] = 0.3;
        let palette = validate_palette(&colors).unwrap();
        assert_eq!(palette[1], [0.1, 0.2, 0.3]);
        assert_eq!(palette[0], [0.0, 0.0, 0.0]);
        assert_eq!(palette.len(), Paint::COUNT);
    }
}
