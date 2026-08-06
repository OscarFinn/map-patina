//! Style entry points crossing the FFI boundary.

use map_core::patina::{Contrast, Theme};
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

/// Validates a `map_set_theme` call's six scalars into a target sRGB triple
/// and `Contrast`. `r,g,b` must be finite and in `0.0..=1.0`; the contrast
/// multipliers only need to be finite (negative and >1 are meaningful).
/// Pure function (no engine) so it unit-tests standalone; `Err` carries the
/// `map_set_theme: ...` message.
fn validate_theme(
    r: f32,
    g: f32,
    b: f32,
    contrast_l: f32,
    contrast_c: f32,
    contrast_h: f32,
) -> Result<([f32; 3], Contrast), String> {
    for (name, v) in [
        ("r", r),
        ("g", g),
        ("b", b),
        ("contrast_l", contrast_l),
        ("contrast_c", contrast_c),
        ("contrast_h", contrast_h),
    ] {
        if !v.is_finite() {
            return Err(format!("map_set_theme: non-finite {name}"));
        }
    }

    for (name, v) in [("r", r), ("g", g), ("b", b)] {
        if !(0.0..=1.0).contains(&v) {
            return Err(format!("map_set_theme: {name} out of 0-1 range"));
        }
    }

    Ok((
        [r, g, b],
        Contrast {
            l: contrast_l,
            c: contrast_c,
            h: contrast_h,
        },
    ))
}

/// Sets the engine's theme: `r,g,b` is the target colour as encoded sRGB
/// 0-1 (the engine measures OKLCH internally via `Theme::from_srgb`, this
/// boundary never touches `Oklch`). `contrast_l/c/h` are per-channel offset
/// multipliers applied as-is, relative to the palette as set via
/// `map_set_style` -- a caller sending flat resolved colours (the app) can
/// treat them as absolute. Takes effect next frame (see `Engine::set_theme`).
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_set_theme(
    engine: *mut MapEngine,
    r: f32,
    g: f32,
    b: f32,
    contrast_l: f32,
    contrast_c: f32,
    contrast_h: f32,
) -> i32 {
    crate::error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return MapStatus::NullPointer.fail("map_set_theme: null engine pointer");
        };

        let (rgb, contrast) = match validate_theme(r, g, b, contrast_l, contrast_c, contrast_h) {
            Ok(v) => v,
            Err(msg) => return MapStatus::InvalidArgument.fail(&msg),
        };

        e.engine.set_theme(Theme::from_srgb(rgb, contrast));

        MapStatus::Ok as i32
    })
}

/// Validates a `map_set_base_color` call's three scalars into an sRGB
/// triple: each must be finite and in `0.0..=1.0`. Pure function (no
/// engine) so it unit-tests standalone; `Err` carries the
/// `map_set_base_color: ...` message.
fn validate_base_color(r: f32, g: f32, b: f32) -> Result<[f32; 3], String> {
    for (name, v) in [("r", r), ("g", g), ("b", b)] {
        if !v.is_finite() {
            return Err(format!("map_set_base_color: non-finite {name}"));
        }
        if !(0.0..=1.0).contains(&v) {
            return Err(format!("map_set_base_color: {name} out of 0-1 range"));
        }
    }
    Ok([r, g, b])
}

/// Sets the engine's whole base palette from one colour: `r,g,b` (encoded
/// sRGB 0-1) replaces the embedded palette.txt's `land` base wholesale —
/// every chained base/row re-resolves from it, authored offsets intact.
/// `map_set_style` remains the full-palette override; this is the
/// one-colour door. Takes effect next frame (see `Engine::set_base_color`).
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_set_base_color(engine: *mut MapEngine, r: f32, g: f32, b: f32) -> i32 {
    crate::error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return MapStatus::NullPointer.fail("map_set_base_color: null engine pointer");
        };

        let rgb = match validate_base_color(r, g, b) {
            Ok(v) => v,
            Err(msg) => return MapStatus::InvalidArgument.fail(&msg),
        };

        e.engine.set_base_color(rgb);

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

    #[test]
    fn set_theme_null_engine_fails() {
        let status = unsafe { map_set_theme(std::ptr::null_mut(), 0.0, 0.0, 0.0, 1.0, 1.0, 1.0) };
        assert_eq!(status, crate::error::MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(crate::error::map_last_error());
            assert_eq!(msg.to_str().unwrap(), "map_set_theme: null engine pointer");
        }
    }

    #[test]
    fn validate_theme_nan_colour_is_rejected() {
        let err = validate_theme(f32::NAN, 0.5, 0.5, 1.0, 1.0, 1.0).unwrap_err();
        assert_eq!(err, "map_set_theme: non-finite r");
    }

    #[test]
    fn validate_theme_out_of_range_colour_is_rejected() {
        let err = validate_theme(1.5, 0.5, 0.5, 1.0, 1.0, 1.0).unwrap_err();
        assert_eq!(err, "map_set_theme: r out of 0-1 range");

        let err = validate_theme(0.5, -0.1, 0.5, 1.0, 1.0, 1.0).unwrap_err();
        assert_eq!(err, "map_set_theme: g out of 0-1 range");
    }

    #[test]
    fn validate_theme_nan_contrast_is_rejected() {
        let err = validate_theme(0.5, 0.5, 0.5, f32::NAN, 1.0, 1.0).unwrap_err();
        assert_eq!(err, "map_set_theme: non-finite contrast_l");
    }

    #[test]
    fn validate_theme_negative_contrast_is_accepted() {
        let (rgb, contrast) = validate_theme(0.5, 0.5, 0.5, 1.0, 1.0, -1.0).unwrap();
        assert_eq!(rgb, [0.5, 0.5, 0.5]);
        assert_eq!(contrast.h, -1.0);
    }

    #[test]
    fn validate_theme_happy_path() {
        let (rgb, contrast) = validate_theme(0.1, 0.2, 0.3, 2.0, 0.5, -1.0).unwrap();
        assert_eq!(rgb, [0.1, 0.2, 0.3]);
        assert_eq!(
            contrast,
            Contrast {
                l: 2.0,
                c: 0.5,
                h: -1.0
            }
        );
    }

    #[test]
    fn set_base_color_null_engine_fails() {
        let status = unsafe { map_set_base_color(std::ptr::null_mut(), 0.0, 0.0, 0.0) };
        assert_eq!(status, crate::error::MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(crate::error::map_last_error());
            assert_eq!(
                msg.to_str().unwrap(),
                "map_set_base_color: null engine pointer"
            );
        }
    }

    #[test]
    fn validate_base_color_nan_is_rejected() {
        let err = validate_base_color(f32::NAN, 0.5, 0.5).unwrap_err();
        assert_eq!(err, "map_set_base_color: non-finite r");
    }

    #[test]
    fn validate_base_color_out_of_range_is_rejected() {
        let err = validate_base_color(1.5, 0.5, 0.5).unwrap_err();
        assert_eq!(err, "map_set_base_color: r out of 0-1 range");

        let err = validate_base_color(0.5, -0.1, 0.5).unwrap_err();
        assert_eq!(err, "map_set_base_color: g out of 0-1 range");
    }

    #[test]
    fn validate_base_color_happy_path() {
        let rgb = validate_base_color(0.1, 0.2, 0.3).unwrap();
        assert_eq!(rgb, [0.1, 0.2, 0.3]);
    }
}
