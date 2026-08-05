//! Patina strength-field entry points crossing the FFI boundary.

use map_core::camera::lng_lat_to_world;
use map_core::render::PatinaCell;

use crate::MapEngine;
use crate::error::MapStatus;

/// Longitude validation bound (deg): the full range.
const LNG_MAX_DEG: f64 = 180.0;
/// Latitude validation bound (deg): Web Mercator's own span.
const LAT_MAX_DEG: f64 = 85.06;

/// Validates and unpacks a `map_set_patina_cells` call's flat arrays into
/// `PatinaCell`s: `point_counts`/`strengths` must be the same length, every
/// `point_count >= 3`, `sum(point_counts) * 2 == boundaries.len()`, and
/// every (lng, lat) pair finite and in range. Pure function (no engine) so
/// it unit-tests standalone; `Err` carries the `map_set_patina_cells: ...`
/// message.
fn validate_cells(
    boundaries: &[f64],
    point_counts: &[u32],
    strengths: &[u8],
) -> Result<Vec<PatinaCell>, String> {
    if point_counts.len() != strengths.len() {
        return Err(format!(
            "map_set_patina_cells: point_counts len ({}) != strengths len ({})",
            point_counts.len(),
            strengths.len()
        ));
    }

    let total_points: u64 = point_counts.iter().map(|&c| u64::from(c)).sum();
    if total_points * 2 != boundaries.len() as u64 {
        return Err(format!(
            "map_set_patina_cells: sum(point_counts)*2 ({}) != boundaries_len ({})",
            total_points * 2,
            boundaries.len()
        ));
    }

    for (i, count) in point_counts.iter().enumerate() {
        if *count < 3 {
            return Err(format!(
                "map_set_patina_cells: point_count at cell {i} < 3 (got {count})"
            ));
        }
    }

    for (i, chunk) in boundaries.chunks_exact(2).enumerate() {
        let (lng, lat) = (chunk[0], chunk[1]);
        if !lng.is_finite() || !lat.is_finite() {
            return Err(format!(
                "map_set_patina_cells: non-finite lng/lat at point {i}"
            ));
        }
        if !(-LNG_MAX_DEG..=LNG_MAX_DEG).contains(&lng) {
            return Err(format!(
                "map_set_patina_cells: lng out of range at point {i}: {lng}"
            ));
        }
        if !(-LAT_MAX_DEG..=LAT_MAX_DEG).contains(&lat) {
            return Err(format!(
                "map_set_patina_cells: lat out of range at point {i}: {lat}"
            ));
        }
    }

    let mut cells = Vec::with_capacity(point_counts.len());
    let mut offset = 0usize;
    for (&count, &strength) in point_counts.iter().zip(strengths) {
        let n = count as usize;
        let ring = boundaries[offset * 2..(offset + n) * 2]
            .chunks_exact(2)
            .map(|chunk| lng_lat_to_world(chunk[0], chunk[1]).to_array())
            .collect();
        cells.push(PatinaCell { ring, strength });
        offset += n;
    }
    Ok(cells)
}

/// Replaces the engine's patina strength field wholesale: `boundaries` is a
/// flat (lng, lat) DEGREE buffer, cell after cell, canonical ring order;
/// `point_counts` is each cell's point count (`>= 3`); `strengths` is each
/// cell's 0-255 strength, unvalidated. `cell_count == 0` clears the field
/// (any/null array pointers accepted in that case). Takes effect next frame
/// (see `Engine::set_patina_cells`).
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`. If `cell_count > 0`: `boundaries` must
/// be non-null and readable for `boundaries_len` contiguous f64s;
/// `point_counts` and `strengths` must be non-null and readable for
/// `cell_count` contiguous u32s/u8s respectively.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_set_patina_cells(
    engine: *mut MapEngine,
    boundaries: *const f64,
    boundaries_len: usize,
    point_counts: *const u32,
    strengths: *const u8,
    cell_count: usize,
) -> i32 {
    crate::error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return MapStatus::NullPointer.fail("map_set_patina_cells: null engine pointer");
        };

        if cell_count == 0 {
            e.engine.set_patina_cells(&[]);
            return MapStatus::Ok as i32;
        }

        if boundaries.is_null() || point_counts.is_null() || strengths.is_null() {
            return MapStatus::InvalidArgument.fail("map_set_patina_cells: null array pointer");
        }

        // Safety: the caller contract in `# Safety` guarantees these are
        // readable for `boundaries_len`/`cell_count` contiguous elements.
        let boundaries = unsafe { std::slice::from_raw_parts(boundaries, boundaries_len) };
        let point_counts = unsafe { std::slice::from_raw_parts(point_counts, cell_count) };
        let strengths = unsafe { std::slice::from_raw_parts(strengths, cell_count) };

        let cells = match validate_cells(boundaries, point_counts, strengths) {
            Ok(cells) => cells,
            Err(msg) => return MapStatus::InvalidArgument.fail(&msg),
        };

        e.engine.set_patina_cells(&cells);
        MapStatus::Ok as i32
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

    use super::*;

    #[test]
    fn set_patina_cells_null_engine_fails() {
        let status = unsafe {
            map_set_patina_cells(
                std::ptr::null_mut(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                0,
            )
        };
        assert_eq!(status, MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(crate::error::map_last_error());
            assert_eq!(
                msg.to_str().unwrap(),
                "map_set_patina_cells: null engine pointer"
            );
        }
    }

    #[test]
    fn validate_cells_point_counts_strengths_length_mismatch_is_rejected() {
        let err = validate_cells(&[], &[3, 3], &[10]).unwrap_err();
        assert_eq!(
            err,
            "map_set_patina_cells: point_counts len (2) != strengths len (1)"
        );
    }

    #[test]
    fn validate_cells_boundaries_len_mismatch_is_rejected() {
        let boundaries = vec![0.0; 5]; // odd/short: not 2*3
        let err = validate_cells(&boundaries, &[3], &[10]).unwrap_err();
        assert_eq!(
            err,
            "map_set_patina_cells: sum(point_counts)*2 (6) != boundaries_len (5)"
        );
    }

    #[test]
    fn validate_cells_point_count_below_three_is_rejected() {
        let boundaries = vec![0.0; 4]; // 2 points
        let err = validate_cells(&boundaries, &[2], &[10]).unwrap_err();
        assert_eq!(
            err,
            "map_set_patina_cells: point_count at cell 0 < 3 (got 2)"
        );
    }

    #[test]
    fn validate_cells_non_finite_is_rejected() {
        let boundaries = vec![0.0, 0.0, 1.0, 1.0, f64::NAN, 2.0];
        let err = validate_cells(&boundaries, &[3], &[10]).unwrap_err();
        assert_eq!(err, "map_set_patina_cells: non-finite lng/lat at point 2");
    }

    #[test]
    fn validate_cells_out_of_range_lng_is_rejected() {
        let boundaries = vec![0.0, 0.0, 200.0, 1.0, 1.0, 2.0];
        let err = validate_cells(&boundaries, &[3], &[10]).unwrap_err();
        assert_eq!(
            err,
            "map_set_patina_cells: lng out of range at point 1: 200"
        );
    }

    #[test]
    fn validate_cells_out_of_range_lat_is_rejected() {
        let boundaries = vec![0.0, 0.0, 1.0, 90.0, 1.0, 2.0];
        let err = validate_cells(&boundaries, &[3], &[10]).unwrap_err();
        assert_eq!(err, "map_set_patina_cells: lat out of range at point 1: 90");
    }

    #[test]
    fn validate_cells_happy_path_packs_ring_and_converts_degrees() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
        let cells = validate_cells(&boundaries, &[4], &[128]).unwrap();
        assert_eq!(cells.len(), 1);
        assert_eq!(cells[0].strength, 128);
        assert_eq!(cells[0].ring.len(), 4);
        let expected_origin = lng_lat_to_world(0.0, 0.0).to_array();
        assert_eq!(cells[0].ring[0], expected_origin);
    }

    #[test]
    fn validate_cells_two_cells_split_at_the_right_offset() {
        let boundaries = vec![
            0.0, 0.0, 1.0, 0.0, 1.0, 1.0, // cell 0: 3 points
            10.0, 10.0, 11.0, 10.0, 11.0, 11.0, 10.0, 11.0, // cell 1: 4 points
        ];
        let cells = validate_cells(&boundaries, &[3, 4], &[10, 20]).unwrap();
        assert_eq!(cells.len(), 2);
        assert_eq!(cells[0].ring.len(), 3);
        assert_eq!(cells[0].strength, 10);
        assert_eq!(cells[1].ring.len(), 4);
        assert_eq!(cells[1].strength, 20);
        assert_eq!(cells[1].ring[0], lng_lat_to_world(10.0, 10.0).to_array());
    }

    #[test]
    fn validate_cells_empty_input_clears() {
        // The wrapper short-circuits `cell_count == 0` before ever calling
        // this, but the pure function agrees independently: empty in,
        // empty (not rejected) out.
        let cells = validate_cells(&[], &[], &[]).unwrap();
        assert!(cells.is_empty());
    }
}
