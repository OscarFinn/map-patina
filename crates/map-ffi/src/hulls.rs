//! Hull entry points crossing the FFI boundary.

use map_core::camera::{lng_lat_to_world, world_units_per_metre};
use map_core::render::{Hull, HullAlign, HullBuildTimings, HullFit, HullStyleEntry};

use crate::MapEngine;
use crate::error::MapStatus;
use crate::perf;

/// Longitude validation bound (deg): the full range.
pub(crate) const LNG_MAX_DEG: f64 = 180.0;
/// Latitude validation bound (deg): Web Mercator's own span.
pub(crate) const LAT_MAX_DEG: f64 = 85.06;
/// `map_set_hull_styles`' table size cap — matches `Hull::style`'s u8 range.
const MAX_STYLE_COUNT: usize = 256;
/// `map_set_hulls`' per-hull point cap (plan D2): the hull pass's storage
/// buffer scan cost is per-fragment, so this bounds worst-case per-hull
/// work. Strict here; the Dart binding simplifies down to this before
/// crossing, so the FFI never legitimately sees more.
const MAX_HULL_POINTS: u32 = 64;

/// Sign of a ring's edge-to-edge turn at one vertex, for the convexity scan
/// below. `Straight` (near-zero cross product) never breaks a run of turns
/// the same way.
#[derive(Clone, Copy, PartialEq)]
enum Turn {
    Left,
    Right,
    Straight,
}

/// Cross-product sign of consecutive edges `p1->p2` and `p2->p3`.
fn turn(p1: [f64; 2], p2: [f64; 2], p3: [f64; 2]) -> Turn {
    let (ax, ay) = (p2[0] - p1[0], p2[1] - p1[1]);
    let (bx, by) = (p3[0] - p2[0], p3[1] - p2[1]);
    let cross = ax * by - ay * bx;
    if cross > 0.0 {
        Turn::Left
    } else if cross < 0.0 {
        Turn::Right
    } else {
        Turn::Straight
    }
}

/// Every consecutive-edge cross product one sign (zero/collinear allowed) —
/// a convex ring never turns both left and right.
pub(crate) fn is_convex(ring: &[[f64; 2]]) -> bool {
    let n = ring.len();
    let mut seen: Option<Turn> = None;
    for i in 0..n {
        let t = turn(ring[i], ring[(i + 1) % n], ring[(i + 2) % n]);
        if t == Turn::Straight {
            continue;
        }
        match seen {
            None => seen = Some(t),
            Some(prev) if prev != t => return false,
            Some(_) => {}
        }
    }
    true
}

/// World units per metre at `ring_deg`'s own centroid latitude (plan D1 —
/// precedent: the old `BAND_DEPTH_M` conversion). `ring_deg` is the hull's
/// boundary in lng/lat degrees, before world conversion. `map_set_hulls`
/// applies this to a hull's brush going in.
pub(crate) fn ring_metre_factor(ring_deg: &[[f64; 2]]) -> f64 {
    let centroid_lat: f64 =
        ring_deg.iter().map(|&[_, lat]| lat).sum::<f64>() / ring_deg.len() as f64;
    world_units_per_metre(centroid_lat)
}

/// One `map_set_hulls` call's per-hull dial arrays, grouped into their own
/// type so `validate_hulls`'s own parameter list stays short — mirrors the
/// wire's own `brush_m`/`align`/`spread`/`fit` grouping (see
/// `map_set_hulls`'s doc comment, the numbering's source of truth).
struct HullDials<'a> {
    brushes_m: &'a [f32],
    aligns: &'a [u8],
    spreads: &'a [f32],
    fits: &'a [u8],
}

/// Validates and unpacks a `map_set_hulls` call's flat arrays into `Hull`s:
/// patina's rules (point_counts/rings/`dials`' arrays/styles same length,
/// every (lng, lat) pair finite and in range),
/// plus per-hull: point count in `1..=64` (plan D2), convex ring for K >= 3
/// (K < 3 has no convexity to check), `rings` finite and >= 0, `brush_m`
/// finite and >= 0, `brush_m > 0` required when K < 3 (plan D3 — a bare
/// point/segment has no area without one), `spread` finite and >= 0, `align`
/// byte in `0..=2`, `fit` byte in `0..=1` — unknown align/fit bytes reject
/// loudly, nothing recoverable from one (Dart pins the bytes by
/// construction, so a mismatch can only mean the `.so` and the Dart package
/// are out of sync). Pure function (no engine) so it unit-tests standalone;
/// `Err` carries the `map_set_hulls: ...` message.
fn validate_hulls(
    boundaries: &[f64],
    point_counts: &[u32],
    rings: &[f32],
    dials: HullDials,
    styles: &[u8],
) -> Result<Vec<Hull>, String> {
    let HullDials {
        brushes_m,
        aligns,
        spreads,
        fits,
    } = dials;

    if point_counts.len() != rings.len()
        || point_counts.len() != brushes_m.len()
        || point_counts.len() != aligns.len()
        || point_counts.len() != spreads.len()
        || point_counts.len() != fits.len()
        || point_counts.len() != styles.len()
    {
        return Err(format!(
            "map_set_hulls: point_counts len ({}) != rings len ({}), brushes_m len ({}), aligns \
             len ({}), spreads len ({}), fits len ({}), or styles len ({})",
            point_counts.len(),
            rings.len(),
            brushes_m.len(),
            aligns.len(),
            spreads.len(),
            fits.len(),
            styles.len()
        ));
    }

    let total_points: u64 = point_counts.iter().map(|&c| u64::from(c)).sum();
    if total_points * 2 != boundaries.len() as u64 {
        return Err(format!(
            "map_set_hulls: sum(point_counts)*2 ({}) != boundaries_len ({})",
            total_points * 2,
            boundaries.len()
        ));
    }

    for (i, count) in point_counts.iter().enumerate() {
        if *count < 1 {
            return Err(format!(
                "map_set_hulls: point_count at hull {i} < 1 (got {count})"
            ));
        }
        if *count > MAX_HULL_POINTS {
            return Err(format!(
                "map_set_hulls: point_count at hull {i} exceeds the {MAX_HULL_POINTS}-point \
                 cap (got {count})"
            ));
        }
    }

    for (i, chunk) in boundaries.chunks_exact(2).enumerate() {
        let (lng, lat) = (chunk[0], chunk[1]);
        if !lng.is_finite() || !lat.is_finite() {
            return Err(format!("map_set_hulls: non-finite lng/lat at point {i}"));
        }
        if !(-LNG_MAX_DEG..=LNG_MAX_DEG).contains(&lng) {
            return Err(format!(
                "map_set_hulls: lng out of range at point {i}: {lng}"
            ));
        }
        if !(-LAT_MAX_DEG..=LAT_MAX_DEG).contains(&lat) {
            return Err(format!(
                "map_set_hulls: lat out of range at point {i}: {lat}"
            ));
        }
    }

    for (i, &r) in rings.iter().enumerate() {
        if !r.is_finite() || r < 0.0 {
            return Err(format!(
                "map_set_hulls: rings at hull {i} must be finite and >= 0 (got {r})"
            ));
        }
    }

    for (i, (&count, (&brush_m, &spread))) in point_counts
        .iter()
        .zip(brushes_m.iter().zip(spreads))
        .enumerate()
    {
        if !brush_m.is_finite() || brush_m < 0.0 {
            return Err(format!(
                "map_set_hulls: brush_m at hull {i} must be finite and >= 0 (got {brush_m})"
            ));
        }
        if count < 3 && brush_m <= 0.0 {
            return Err(format!(
                "map_set_hulls: brush_m at hull {i} must be > 0 (got {brush_m}) — a K < 3 hull \
                 (point_count {count}) has no area without one"
            ));
        }
        if !spread.is_finite() || spread < 0.0 {
            return Err(format!(
                "map_set_hulls: spread at hull {i} must be finite and >= 0 (got {spread})"
            ));
        }
    }

    for (i, &byte) in aligns.iter().enumerate() {
        if byte > 2 {
            return Err(format!(
                "map_set_hulls: align at hull {i} must be 0 (inside), 1 (centre), or 2 \
                 (outside) (got {byte})"
            ));
        }
    }

    for (i, &byte) in fits.iter().enumerate() {
        if byte > 1 {
            return Err(format!(
                "map_set_hulls: fit at hull {i} must be 0 (adjusting) or 1 (consistent) \
                 (got {byte})"
            ));
        }
    }

    let mut hulls = Vec::with_capacity(point_counts.len());
    let mut offset = 0usize;
    for i in 0..point_counts.len() {
        let n = point_counts[i] as usize;
        let ring: Vec<[f64; 2]> = boundaries[offset * 2..(offset + n) * 2]
            .chunks_exact(2)
            .map(|chunk| [chunk[0], chunk[1]])
            .collect();
        if n >= 3 && !is_convex(&ring) {
            return Err(format!("map_set_hulls: ring at hull {i} is not convex"));
        }
        let factor = ring_metre_factor(&ring);
        let align = match aligns[i] {
            0 => HullAlign::Inside,
            1 => HullAlign::Centre,
            2 => HullAlign::Outside,
            _ => unreachable!("align already validated to be 0..=2"),
        };
        let fit = match fits[i] {
            0 => HullFit::Adjusting,
            1 => HullFit::Consistent,
            _ => unreachable!("fit already validated to be 0 or 1"),
        };
        let world_ring = ring
            .into_iter()
            .map(|[lng, lat]| lng_lat_to_world(lng, lat).to_array())
            .collect();
        let hull = Hull {
            ring: world_ring,
            rings: rings[i],
            style: styles[i],
            brush: brushes_m[i] as f64 * factor,
            align,
            fit,
            spread: spreads[i] as f64,
        };
        hulls.push(hull);
        offset += n;
    }
    Ok(hulls)
}

/// Replaces the engine's hull set wholesale: `boundaries` is a flat (lng,
/// lat) DEGREE buffer, hull after hull, canonical (convex for K >= 3) ring
/// order; `point_counts` is each hull's point count — `K = point_count`
/// selects the primitive (1 = circle, 2 = capsule, >= 3 = rounded convex
/// polygon), capped at 64; `rings` is each hull's fractional ring count
/// (`>= 0`, finite).
///
/// The four dials, one value per hull:
/// - `brushes_m` — the brush RADIUS in METRES, finite, `>= 0`, `> 0`
///   required when `K < 3` (a bare point/segment has no area without one);
///   converted to world units at the hull's own centroid latitude before
///   crossing into `map-core`'s `Hull::brush`.
/// - `aligns` — where the line runs against the ring: 0 inside (ink's outer
///   edge on the ring), 1 centre (brush straddles the ring), 2 outside
///   (ink's inner edge on the ring). Anything else rejects the call — an
///   unknown byte can only mean the `.so` and the Dart package are out of
///   sync, and nothing sensible is recoverable from it.
/// - `spreads` — multiplier on the brush, finite, `>= 0`. Excess over 1.0
///   rides as a flat margin; under 1.0 eats in uniformly.
/// - `fits` — 0 adjusting (brush shrinks to what fits, corners inscribed), 1
///   consistent (brush keeps its own size everywhere). Anything else
///   rejects the call, same reasoning as `aligns`.
///
/// `styles` is each hull's style-table index, unvalidated. `hull_count == 0`
/// clears the field (any/null array pointers accepted in that case). Takes
/// effect next frame (see `Engine::set_hulls`).
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`. If `hull_count > 0`: `boundaries` must
/// be non-null and readable for `boundaries_len` contiguous f64s;
/// `point_counts` must be non-null and readable for `hull_count` contiguous
/// u32s; `rings`/`brushes_m`/`spreads` must be non-null and readable for
/// `hull_count` contiguous f32s; `aligns`/`fits`/`styles` must be non-null
/// and readable for `hull_count` contiguous u8s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_set_hulls(
    engine: *mut MapEngine,
    boundaries: *const f64,
    boundaries_len: usize,
    point_counts: *const u32,
    rings: *const f32,
    brushes_m: *const f32,
    aligns: *const u8,
    spreads: *const f32,
    fits: *const u8,
    styles: *const u8,
    hull_count: usize,
) -> i32 {
    crate::error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return MapStatus::NullPointer.fail("map_set_hulls: null engine pointer");
        };

        if hull_count == 0 {
            let timings = e.engine.set_hulls(&[]);
            log_hull_build_timings(e, timings);
            return MapStatus::Ok as i32;
        }

        if boundaries.is_null()
            || point_counts.is_null()
            || rings.is_null()
            || brushes_m.is_null()
            || aligns.is_null()
            || spreads.is_null()
            || fits.is_null()
            || styles.is_null()
        {
            return MapStatus::InvalidArgument.fail("map_set_hulls: null array pointer");
        }

        // Safety: the caller contract in `# Safety` guarantees these are
        // readable for `boundaries_len`/`hull_count` contiguous elements.
        let boundaries = unsafe { std::slice::from_raw_parts(boundaries, boundaries_len) };
        let point_counts = unsafe { std::slice::from_raw_parts(point_counts, hull_count) };
        let rings = unsafe { std::slice::from_raw_parts(rings, hull_count) };
        let brushes_m = unsafe { std::slice::from_raw_parts(brushes_m, hull_count) };
        let aligns = unsafe { std::slice::from_raw_parts(aligns, hull_count) };
        let spreads = unsafe { std::slice::from_raw_parts(spreads, hull_count) };
        let fits = unsafe { std::slice::from_raw_parts(fits, hull_count) };
        let styles = unsafe { std::slice::from_raw_parts(styles, hull_count) };

        let dials = HullDials {
            brushes_m,
            aligns,
            spreads,
            fits,
        };
        let hulls = match validate_hulls(boundaries, point_counts, rings, dials, styles) {
            Ok(result) => result,
            Err(msg) => return MapStatus::InvalidArgument.fail(&msg),
        };

        let timings = e.engine.set_hulls(&hulls);
        log_hull_build_timings(e, timings);
        MapStatus::Ok as i32
    })
}

/// Logs one `map_set_hulls` call's build-cost breakdown, gated on
/// `engine.perf_logging`. `frame` names the frame it landed on without
/// stepping the counter — this is a record, not a render.
fn log_hull_build_timings(engine: &MapEngine, timings: HullBuildTimings) {
    if !engine.perf_logging {
        return;
    }
    let frame = engine.frame_counter;
    perf::perf_line(format_args!(
        r#"{{"metric":"hull_fill_build","frame":{},"dur_us":{},"clock":"rust_instant"}}"#,
        frame,
        timings.fill_build.as_micros()
    ));
    if let Some(debug_build) = timings.debug_build {
        perf::perf_line(format_args!(
            r#"{{"metric":"hull_debug_build","frame":{},"dur_us":{},"clock":"rust_instant"}}"#,
            frame,
            debug_build.as_micros()
        ));
    }
}

/// Validates `style_count` against `MAX_STYLE_COUNT`. Pure function (no
/// engine, no pointer) so it unit-tests standalone; `Err` carries the
/// `map_set_hull_styles: ...` message.
fn validate_style_count(style_count: usize) -> Result<(), String> {
    if style_count > MAX_STYLE_COUNT {
        return Err(format!(
            "map_set_hull_styles: style_count {style_count} exceeds the {MAX_STYLE_COUNT} cap"
        ));
    }
    Ok(())
}

/// Bytes per style entry: three RGBA quads (edge, interior, params).
const STYLE_ENTRY_BYTES: usize = 12;

/// Unpacks a flat byte buffer (`STYLE_ENTRY_BYTES`-byte chunks) into
/// `HullStyleEntry`s, per this module's doc-comment byte layout. Pure
/// function (no engine, no pointer) so it unit-tests standalone; assumes
/// `bytes.len()` is a multiple of `STYLE_ENTRY_BYTES` (trailing partial
/// bytes are dropped by `chunks_exact`).
fn unpack_style_entries(bytes: &[u8]) -> Vec<HullStyleEntry> {
    bytes
        .chunks_exact(STYLE_ENTRY_BYTES)
        .map(|c| HullStyleEntry {
            edge: [c[0], c[1], c[2], c[3]],
            interior: [c[4], c[5], c[6], c[7]],
            params: [c[8], c[9], c[10], c[11]],
        })
        .collect()
}

/// Replaces the engine's hull style table wholesale: `styles` is a flat byte
/// buffer, `style_count` entries of `STYLE_ENTRY_BYTES` bytes each (`<=
/// 256`), `Hull::style`'s index space. Each entry is three RGBA quads:
/// 1. edge — colour + alpha at d=0 (hull rim). Edge alpha doubles as the
///    style's master: rings and border scale by it.
/// 2. interior — colour + alpha at d=1, the uniform tint of the whole deep
///    interior (d saturates at strip depth).
/// 3. params — byte 0 = curve ID (0 = linear, 1 = pow ease-out, 2 =
///    smoothstep; unknown IDs bake as linear); byte 1 = gradient span (0 =
///    unset = gradient runs the full strip; 1-255 = `value/255` of the
///    strip the gradient completes over, holding the interior colour/alpha
///    past it); byte 2 = hue travel direction (0 = shortest arc; 1 =
///    anticlockwise, hue delta wrapped positive/increasing; 2 = clockwise,
///    wrapped negative/decreasing; 3 = longest arc; unknown IDs bake as
///    shortest); byte 3 reserved, must be zero.
///
/// All-zero entry -> alphas 0 -> invisible, curve 0 = linear. `style_count
/// == 0` resets to the engine's built-in default (any array pointer
/// accepted in that case — see `Engine::set_hull_styles`). Takes effect next
/// frame: the engine bakes an OKLCH-interpolated ramp and rewrites the ramp
/// texture the tile fill/line shaders sample, keyed by `Hull::style`.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`. If `style_count > 0`: `styles` must be
/// non-null and readable for `STYLE_ENTRY_BYTES * style_count` contiguous
/// u8s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_set_hull_styles(
    engine: *mut MapEngine,
    styles: *const u8,
    style_count: usize,
) -> i32 {
    crate::error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return MapStatus::NullPointer.fail("map_set_hull_styles: null engine pointer");
        };

        if let Err(msg) = validate_style_count(style_count) {
            return MapStatus::InvalidArgument.fail(&msg);
        }

        if style_count == 0 {
            let bake = e.engine.set_hull_styles(&[]);
            log_hull_style_bake(e, bake);
            return MapStatus::Ok as i32;
        }

        if styles.is_null() {
            return MapStatus::InvalidArgument.fail("map_set_hull_styles: null styles pointer");
        }

        // Safety: the caller contract in `# Safety` guarantees this is
        // readable for `STYLE_ENTRY_BYTES * style_count` contiguous bytes.
        let bytes = unsafe { std::slice::from_raw_parts(styles, style_count * STYLE_ENTRY_BYTES) };
        let bake = e.engine.set_hull_styles(&unpack_style_entries(bytes));
        log_hull_style_bake(e, bake);
        MapStatus::Ok as i32
    })
}

/// Logs one `map_set_hull_styles` call's ramp-bake cost to the `PATINA_PERF`
/// sink, gated on `engine.perf_logging` the same way as every other metric.
/// Same `frame` semantics as `log_hull_build_timings`.
fn log_hull_style_bake(engine: &MapEngine, bake: std::time::Duration) {
    if !engine.perf_logging {
        return;
    }
    perf::perf_line(format_args!(
        r#"{{"metric":"hull_style_bake","frame":{},"dur_us":{},"clock":"rust_instant"}}"#,
        engine.frame_counter,
        bake.as_micros()
    ));
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

    use super::*;

    fn test_engine() -> MapEngine {
        crate::test_engine(
            map_core::camera::Pose {
                centre: glam::DVec2::new(0.5, 0.5),
                zoom: 10.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            map_core::camera::Viewport::new(400.0, 800.0),
        )
    }

    #[test]
    fn set_hulls_null_engine_fails() {
        let status = unsafe {
            map_set_hulls(
                std::ptr::null_mut(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0,
            )
        };
        assert_eq!(status, MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(crate::error::map_last_error());
            assert_eq!(msg.to_str().unwrap(), "map_set_hulls: null engine pointer");
        }
    }

    #[test]
    fn set_hulls_real_engine_accepts_a_valid_call() {
        let mut e = test_engine();
        let boundaries = [0.0, 0.0, 0.001, 0.0, 0.001, 0.001, 0.0, 0.001];
        let point_counts = [4u32];
        let rings = [1.0f32];
        let brushes_m = [20.0f32];
        let aligns = [0u8];
        let spreads = [1.0f32];
        let fits = [0u8];
        let styles = [0u8];

        let status = unsafe {
            map_set_hulls(
                &mut e,
                boundaries.as_ptr(),
                boundaries.len(),
                point_counts.as_ptr(),
                rings.as_ptr(),
                brushes_m.as_ptr(),
                aligns.as_ptr(),
                spreads.as_ptr(),
                fits.as_ptr(),
                styles.as_ptr(),
                point_counts.len(),
            )
        };
        assert_eq!(status, MapStatus::Ok as i32);
    }

    #[test]
    fn set_hull_styles_null_engine_fails() {
        let status = unsafe { map_set_hull_styles(std::ptr::null_mut(), std::ptr::null(), 0) };
        assert_eq!(status, MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(crate::error::map_last_error());
            assert_eq!(
                msg.to_str().unwrap(),
                "map_set_hull_styles: null engine pointer"
            );
        }
    }

    /// `HullDials` with the common "1.0/inside/1.0/adjusting" values every
    /// validation test that doesn't care about the dials themselves uses.
    fn plain_dials() -> HullDials<'static> {
        HullDials {
            brushes_m: &[1.0],
            aligns: &[0],
            spreads: &[1.0],
            fits: &[0],
        }
    }

    #[test]
    fn validate_hulls_length_mismatch_is_rejected() {
        let dials = HullDials {
            brushes_m: &[1.0],
            aligns: &[0],
            spreads: &[1.0],
            fits: &[0],
        };
        let err = validate_hulls(&[], &[3, 3], &[1.0], dials, &[0, 0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: point_counts len (2) != rings len (1), brushes_m len (1), aligns \
             len (1), spreads len (1), fits len (1), or styles len (2)"
        );
    }

    #[test]
    fn validate_hulls_boundaries_len_mismatch_is_rejected() {
        let boundaries = vec![0.0; 5]; // odd/short: not 2*3
        let err = validate_hulls(&boundaries, &[3], &[1.0], plain_dials(), &[0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: sum(point_counts)*2 (6) != boundaries_len (5)"
        );
    }

    #[test]
    fn validate_hulls_zero_point_count_is_rejected() {
        let err = validate_hulls(&[], &[0], &[1.0], plain_dials(), &[0]).unwrap_err();
        assert_eq!(err, "map_set_hulls: point_count at hull 0 < 1 (got 0)");
    }

    #[test]
    fn validate_hulls_point_count_over_the_cap_is_rejected() {
        let boundaries = vec![0.0; 130]; // 65 points
        let err = validate_hulls(&boundaries, &[65], &[1.0], plain_dials(), &[0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: point_count at hull 0 exceeds the 64-point cap (got 65)"
        );
    }

    #[test]
    fn validate_hulls_non_finite_lng_lat_is_rejected() {
        let boundaries = vec![0.0, 0.0, 1.0, 1.0, f64::NAN, 2.0];
        let err = validate_hulls(&boundaries, &[3], &[1.0], plain_dials(), &[0]).unwrap_err();
        assert_eq!(err, "map_set_hulls: non-finite lng/lat at point 2");
    }

    #[test]
    fn validate_hulls_out_of_range_lat_is_rejected() {
        let boundaries = vec![0.0, 0.0, 1.0, 90.0, 1.0, 2.0];
        let err = validate_hulls(&boundaries, &[3], &[1.0], plain_dials(), &[0]).unwrap_err();
        assert_eq!(err, "map_set_hulls: lat out of range at point 1: 90");
    }

    #[test]
    fn validate_hulls_negative_rings_is_rejected() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let err = validate_hulls(&boundaries, &[3], &[-1.0], plain_dials(), &[0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: rings at hull 0 must be finite and >= 0 (got -1)"
        );
    }

    #[test]
    fn validate_hulls_nan_rings_is_rejected() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let err = validate_hulls(&boundaries, &[3], &[f32::NAN], plain_dials(), &[0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: rings at hull 0 must be finite and >= 0 (got NaN)"
        );
    }

    #[test]
    fn validate_hulls_negative_brush_is_rejected() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let dials = HullDials {
            brushes_m: &[-2.0],
            ..plain_dials()
        };
        let err = validate_hulls(&boundaries, &[3], &[1.0], dials, &[0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: brush_m at hull 0 must be finite and >= 0 (got -2)"
        );
    }

    #[test]
    fn validate_hulls_nan_brush_is_rejected() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let dials = HullDials {
            brushes_m: &[f32::NAN],
            ..plain_dials()
        };
        let err = validate_hulls(&boundaries, &[3], &[1.0], dials, &[0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: brush_m at hull 0 must be finite and >= 0 (got NaN)"
        );
    }

    #[test]
    fn validate_hulls_negative_spread_is_rejected() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let dials = HullDials {
            spreads: &[-2.0],
            ..plain_dials()
        };
        let err = validate_hulls(&boundaries, &[3], &[1.0], dials, &[0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: spread at hull 0 must be finite and >= 0 (got -2)"
        );
    }

    #[test]
    fn validate_hulls_nan_spread_is_rejected() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let dials = HullDials {
            spreads: &[f32::NAN],
            ..plain_dials()
        };
        let err = validate_hulls(&boundaries, &[3], &[1.0], dials, &[0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: spread at hull 0 must be finite and >= 0 (got NaN)"
        );
    }

    #[test]
    fn validate_hulls_zero_brush_on_a_circle_is_rejected() {
        let boundaries = vec![0.0, 0.0];
        let dials = HullDials {
            brushes_m: &[0.0],
            ..plain_dials()
        };
        let err = validate_hulls(&boundaries, &[1], &[1.0], dials, &[0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: brush_m at hull 0 must be > 0 (got 0) — a K < 3 hull (point_count \
             1) has no area without one"
        );
    }

    #[test]
    fn validate_hulls_zero_brush_on_a_capsule_is_rejected() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0];
        let dials = HullDials {
            brushes_m: &[0.0],
            ..plain_dials()
        };
        let err = validate_hulls(&boundaries, &[2], &[1.0], dials, &[0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: brush_m at hull 0 must be > 0 (got 0) — a K < 3 hull (point_count \
             2) has no area without one"
        );
    }

    #[test]
    fn validate_hulls_align_is_ignored_by_a_circles_area_requirement() {
        // K < 3 rejects a zero brush regardless of align — a bare skeleton
        // has no area under any of the three.
        let boundaries = vec![0.0, 0.0];
        let expected_brush = ring_metre_factor(&[[0.0, 0.0]]); // brush_m 1.0
        for byte in [0u8, 1, 2] {
            let dials = HullDials {
                aligns: &[byte],
                ..plain_dials()
            };
            let hulls = validate_hulls(&boundaries, &[1], &[1.0], dials, &[0]).unwrap();
            assert_eq!(hulls[0].brush, expected_brush, "align byte {byte}");
        }
    }

    #[test]
    fn validate_hulls_zero_brush_on_a_polygon_is_accepted() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let dials = HullDials {
            brushes_m: &[0.0],
            ..plain_dials()
        };
        let hulls = validate_hulls(&boundaries, &[3], &[1.0], dials, &[0]).unwrap();
        assert_eq!(hulls[0].brush, 0.0);
    }

    #[test]
    fn validate_hulls_bad_align_byte_is_rejected() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let dials = HullDials {
            aligns: &[3],
            ..plain_dials()
        };
        let err = validate_hulls(&boundaries, &[3], &[1.0], dials, &[0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: align at hull 0 must be 0 (inside), 1 (centre), or 2 (outside) \
             (got 3)"
        );
    }

    #[test]
    fn validate_hulls_align_bytes_map_to_the_documented_variants() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let expected = [
            (0u8, HullAlign::Inside),
            (1, HullAlign::Centre),
            (2, HullAlign::Outside),
        ];
        for (byte, align) in expected {
            let dials = HullDials {
                aligns: &[byte],
                ..plain_dials()
            };
            let hulls = validate_hulls(&boundaries, &[3], &[1.0], dials, &[0]).unwrap();
            assert_eq!(hulls[0].align, align, "byte {byte}");
        }
    }

    #[test]
    fn validate_hulls_bad_fit_byte_is_rejected() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let dials = HullDials {
            fits: &[2],
            ..plain_dials()
        };
        let err = validate_hulls(&boundaries, &[3], &[1.0], dials, &[0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: fit at hull 0 must be 0 (adjusting) or 1 (consistent) (got 2)"
        );
    }

    #[test]
    fn validate_hulls_fit_bytes_map_to_adjusting_and_consistent() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        for (byte, expected) in [(0u8, HullFit::Adjusting), (1, HullFit::Consistent)] {
            let dials = HullDials {
                fits: &[byte],
                ..plain_dials()
            };
            let hulls = validate_hulls(&boundaries, &[3], &[1.0], dials, &[0]).unwrap();
            assert_eq!(hulls[0].fit, expected, "byte {byte}");
        }
    }

    #[test]
    fn validate_hulls_non_convex_ring_is_rejected() {
        // A square with one corner dented inward: not convex.
        let boundaries = vec![
            0.0, 0.0, // p0
            2.0, 0.0, // p1
            1.0, 0.5, // p2: dented inward
            2.0, 2.0, // p3
            0.0, 2.0, // p4
        ];
        let err = validate_hulls(&boundaries, &[5], &[1.0], plain_dials(), &[0]).unwrap_err();
        assert_eq!(err, "map_set_hulls: ring at hull 0 is not convex");
    }

    #[test]
    fn validate_hulls_convexity_is_not_checked_below_k_3() {
        // A 2-point "ring" can't be convex/non-convex; the check must skip.
        let boundaries = vec![0.0, 0.0, 1.0, 1.0];
        let hulls = validate_hulls(&boundaries, &[2], &[1.0], plain_dials(), &[0]).unwrap();
        assert_eq!(hulls.len(), 1);
    }

    #[test]
    fn validate_hulls_happy_path_packs_ring_and_converts_degrees() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
        let hulls = validate_hulls(&boundaries, &[4], &[2.5], plain_dials(), &[7]).unwrap();
        assert_eq!(hulls.len(), 1);
        assert_eq!(hulls[0].rings, 2.5);
        assert_eq!(hulls[0].style, 7);
        assert_eq!(hulls[0].ring.len(), 4);
        assert_eq!(hulls[0].align, HullAlign::Inside);
        assert_eq!(hulls[0].fit, HullFit::Adjusting);
        assert_eq!(hulls[0].spread, 1.0);
        let expected_origin = lng_lat_to_world(0.0, 0.0).to_array();
        assert_eq!(hulls[0].ring[0], expected_origin);
    }

    #[test]
    fn validate_hulls_converts_brush_metres_to_world_units_at_the_centroid_latitude() {
        // A tiny ring near the equator: world_units_per_metre(0) is a known
        // constant, so the expected world radius is checkable exactly.
        let boundaries = vec![0.0, 0.0, 0.001, 0.0, 0.001, 0.001, 0.0, 0.001];
        let dials = HullDials {
            brushes_m: &[100.0],
            ..plain_dials()
        };
        let hulls = validate_hulls(&boundaries, &[4], &[1.0], dials, &[0]).unwrap();
        let factor = world_units_per_metre(0.0005); // centroid lat
        let expected_brush = 100.0 * factor;
        assert!(
            (hulls[0].brush - expected_brush).abs() < 1e-12,
            "got {} want {}",
            hulls[0].brush,
            expected_brush
        );
    }

    #[test]
    fn validate_hulls_empty_input_clears() {
        // The wrapper short-circuits `hull_count == 0` before ever calling
        // this, but the pure function agrees independently: empty in,
        // empty (not rejected) out.
        let dials = HullDials {
            brushes_m: &[],
            aligns: &[],
            spreads: &[],
            fits: &[],
        };
        let hulls = validate_hulls(&[], &[], &[], dials, &[]).unwrap();
        assert!(hulls.is_empty());
    }

    #[test]
    fn validate_style_count_257_is_rejected() {
        let err = validate_style_count(257).unwrap_err();
        assert_eq!(
            err,
            "map_set_hull_styles: style_count 257 exceeds the 256 cap"
        );
    }

    #[test]
    fn validate_style_count_256_is_accepted() {
        assert!(validate_style_count(256).is_ok());
    }

    #[test]
    fn unpack_style_entries_reads_the_documented_byte_layout() {
        #[rustfmt::skip]
        let bytes = [
            10, 20, 30, 255, // edge RGBA
            40, 50, 60, 128, // interior RGBA
            2, 77, 1, 0,     // params: curve=2, span=77, hue direction=1, reserved=0
        ];
        let entries = unpack_style_entries(&bytes);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].edge, [10, 20, 30, 255]);
        assert_eq!(entries[0].interior, [40, 50, 60, 128]);
        assert_eq!(entries[0].params, [2, 77, 1, 0]);
    }

    #[test]
    fn unpack_style_entries_drops_a_trailing_partial_chunk() {
        let bytes = [0u8; STYLE_ENTRY_BYTES + 5];
        assert_eq!(unpack_style_entries(&bytes).len(), 1);
    }
}
