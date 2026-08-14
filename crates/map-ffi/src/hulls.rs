//! Hull entry points crossing the FFI boundary.

use map_core::camera::{lng_lat_to_world, world_units_per_metre};
use map_core::render::{Hull, HullAlign, HullStyleEntry, StrokeFit, TraceSide};

use crate::MapEngine;
use crate::error::MapStatus;

/// Longitude validation bound (deg): the full range.
const LNG_MAX_DEG: f64 = 180.0;
/// Latitude validation bound (deg): Web Mercator's own span.
const LAT_MAX_DEG: f64 = 85.06;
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
fn is_convex(ring: &[[f64; 2]]) -> bool {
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
/// boundary in lng/lat degrees, before world conversion. The single factor
/// `map_set_hulls` applies to a hull's pen going in, and
/// `map_get_hull_capture_stats` divides back out to report metres.
fn hull_metre_factor(ring_deg: &[[f64; 2]]) -> f64 {
    let centroid_lat: f64 =
        ring_deg.iter().map(|&[_, lat]| lat).sum::<f64>() / ring_deg.len() as f64;
    world_units_per_metre(centroid_lat)
}

/// One `map_set_hulls` call's per-hull dial arrays, grouped into their own
/// type so `validate_hulls`'s own parameter list stays short — mirrors the
/// wire's own `pen_m`/`align`/`draw`/`fit` grouping (see `map_set_hulls`'s
/// doc comment, the numbering's source of truth).
struct HullDials<'a> {
    pens_m: &'a [f32],
    aligns: &'a [u8],
    draws: &'a [f32],
    fits: &'a [u8],
}

/// Validates and unpacks a `map_set_hulls` call's flat arrays into `Hull`s
/// plus the per-hull metre conversion factor `map_get_hull_capture_stats`
/// later divides back out: patina's rules (point_counts/rings/`dials`'
/// arrays/styles same length, every (lng, lat) pair finite and in range),
/// plus per-hull: point count in `1..=64` (plan D2), convex ring for K >= 3
/// (K < 3 has no convexity to check), `rings` finite and >= 0, `pen_m`
/// finite and >= 0, `pen_m > 0` required when K < 3 (plan D3 — a bare
/// point/segment has no area without one), `draw` finite and >= 0, `align`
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
) -> Result<(Vec<Hull>, Vec<f64>), String> {
    let HullDials {
        pens_m,
        aligns,
        draws,
        fits,
    } = dials;

    if point_counts.len() != rings.len()
        || point_counts.len() != pens_m.len()
        || point_counts.len() != aligns.len()
        || point_counts.len() != draws.len()
        || point_counts.len() != fits.len()
        || point_counts.len() != styles.len()
    {
        return Err(format!(
            "map_set_hulls: point_counts len ({}) != rings len ({}), pens_m len ({}), aligns \
             len ({}), draws len ({}), fits len ({}), or styles len ({})",
            point_counts.len(),
            rings.len(),
            pens_m.len(),
            aligns.len(),
            draws.len(),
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

    for (i, (&count, (&pen_m, &draw))) in point_counts
        .iter()
        .zip(pens_m.iter().zip(draws))
        .enumerate()
    {
        if !pen_m.is_finite() || pen_m < 0.0 {
            return Err(format!(
                "map_set_hulls: pen_m at hull {i} must be finite and >= 0 (got {pen_m})"
            ));
        }
        if count < 3 && pen_m <= 0.0 {
            return Err(format!(
                "map_set_hulls: pen_m at hull {i} must be > 0 (got {pen_m}) — a K < 3 hull \
                 (point_count {count}) has no area without one"
            ));
        }
        if !draw.is_finite() || draw < 0.0 {
            return Err(format!(
                "map_set_hulls: draw at hull {i} must be finite and >= 0 (got {draw})"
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
    let mut metre_factors = Vec::with_capacity(point_counts.len());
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
        let factor = hull_metre_factor(&ring);
        let align = match aligns[i] {
            0 => HullAlign::Inside,
            1 => HullAlign::Centre,
            2 => HullAlign::Outside,
            _ => unreachable!("align already validated to be 0..=2"),
        };
        let fit = match fits[i] {
            0 => StrokeFit::Adjusting,
            1 => StrokeFit::Consistent,
            _ => unreachable!("fit already validated to be 0 or 1"),
        };
        let world_ring = ring
            .into_iter()
            .map(|[lng, lat]| lng_lat_to_world(lng, lat).to_array())
            .collect();
        let mut hull = Hull {
            ring: world_ring,
            rings: rings[i],
            style: styles[i],
            trace_radius: 0.0,
            trace_side: TraceSide::Inside,
            draw_radius: 0.0,
            fit,
            draw: draws[i] as f64,
            ensure_capture: false,
        };
        hull.set_pen_align(pens_m[i] as f64 * factor, align);
        hulls.push(hull);
        metre_factors.push(factor);
        offset += n;
    }
    Ok((hulls, metre_factors))
}

/// Replaces the engine's hull set wholesale: `boundaries` is a flat (lng,
/// lat) DEGREE buffer, hull after hull, canonical (convex for K >= 3) ring
/// order; `point_counts` is each hull's point count — `K = point_count`
/// selects the primitive (1 = circle, 2 = capsule, >= 3 = rounded convex
/// polygon), capped at 64; `rings` is each hull's fractional ring count
/// (`>= 0`, finite).
///
/// The four dials, one value per hull:
/// - `pens_m` — the brush WIDTH in METRES (its radius is half this),
///   finite, `>= 0`, `> 0` required when `K < 3` (a bare point/segment has
///   no area without one); converted to world units at the hull's own
///   centroid latitude before `map-core` derives `draw_radius`/
///   `trace_radius`/`trace_side` from it (see `Hull::set_pen_align`).
/// - `aligns` — where the line runs against the ring: 0 inside (ink's outer
///   edge on the ring), 1 centre (pen straddles the ring), 2 outside (ink's
///   inner edge on the ring). Anything else rejects the call — an unknown
///   byte can only mean the `.so` and the Dart package are out of sync, and
///   nothing sensible is recoverable from it.
/// - `draws` — multiplier on the pen, finite, `>= 0`. Excess over 1.0 rides
///   as a flat margin; under 1.0 eats in uniformly.
/// - `fits` — 0 adjusting (pen shrinks to what fits, corners inscribed), 1
///   consistent (pen keeps its own size everywhere). Anything else rejects
///   the call, same reasoning as `aligns`.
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
/// u32s; `rings`/`pens_m`/`draws` must be non-null and readable for
/// `hull_count` contiguous f32s; `aligns`/`fits`/`styles` must be non-null
/// and readable for `hull_count` contiguous u8s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_set_hulls(
    engine: *mut MapEngine,
    boundaries: *const f64,
    boundaries_len: usize,
    point_counts: *const u32,
    rings: *const f32,
    pens_m: *const f32,
    aligns: *const u8,
    draws: *const f32,
    fits: *const u8,
    styles: *const u8,
    hull_count: usize,
) -> i32 {
    crate::error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return MapStatus::NullPointer.fail("map_set_hulls: null engine pointer");
        };

        if hull_count == 0 {
            e.engine.set_hulls(&[]);
            e.hull_metre_factors.clear();
            return MapStatus::Ok as i32;
        }

        if boundaries.is_null()
            || point_counts.is_null()
            || rings.is_null()
            || pens_m.is_null()
            || aligns.is_null()
            || draws.is_null()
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
        let pens_m = unsafe { std::slice::from_raw_parts(pens_m, hull_count) };
        let aligns = unsafe { std::slice::from_raw_parts(aligns, hull_count) };
        let draws = unsafe { std::slice::from_raw_parts(draws, hull_count) };
        let fits = unsafe { std::slice::from_raw_parts(fits, hull_count) };
        let styles = unsafe { std::slice::from_raw_parts(styles, hull_count) };

        let dials = HullDials {
            pens_m,
            aligns,
            draws,
            fits,
        };
        let (hulls, metre_factors) =
            match validate_hulls(boundaries, point_counts, rings, dials, styles) {
                Ok(result) => result,
                Err(msg) => return MapStatus::InvalidArgument.fail(&msg),
            };

        e.engine.set_hulls(&hulls);
        e.hull_metre_factors = metre_factors;
        MapStatus::Ok as i32
    })
}

/// Writes the last `map_set_hulls` call's per-hull capture diagnostics plus
/// set-level counts — a dev/diagnostic surface, index-aligned with that
/// call's submission order, no product-API stability guarantee.
/// Cluster-level grouping is the app's job; the engine never learns cluster
/// levels.
///
/// `hull_count` must equal the last `map_set_hulls` call's own hull count
/// (0 if none has ever been made, or the last one cleared the field) —
/// a mismatch rejects rather than silently truncating or padding.
/// `effective_trace_m_out`/`worst_miss_m_out` are back-converted to metres
/// with the SAME per-hull factor `map_set_hulls` used to convert in, so they
/// round-trip against the metre values just submitted, not raw world units.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`. `captured_count_out`/`total_count_out`
/// must be non-null and writable for one `i32` each. If `hull_count > 0`:
/// `captured_out` must be non-null and writable for `hull_count` u8s;
/// `effective_trace_m_out`/`worst_miss_m_out` must be non-null and writable
/// for `hull_count` f32s; `relaxed_count_out` must be non-null and writable
/// for `hull_count` u32s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_get_hull_capture_stats(
    engine: *mut MapEngine,
    hull_count: usize,
    captured_out: *mut u8,
    effective_trace_m_out: *mut f32,
    worst_miss_m_out: *mut f32,
    relaxed_count_out: *mut u32,
    captured_count_out: *mut i32,
    total_count_out: *mut i32,
) -> i32 {
    crate::error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_ref() }) else {
            return MapStatus::NullPointer.fail("map_get_hull_capture_stats: null engine pointer");
        };

        if captured_count_out.is_null() || total_count_out.is_null() {
            return MapStatus::InvalidArgument
                .fail("map_get_hull_capture_stats: null count out pointer");
        }

        let captures = e.engine.hull_captures();
        if hull_count != captures.len() {
            let msg = format!(
                "map_get_hull_capture_stats: hull_count {hull_count} doesn't match the last \
                 map_set_hulls call's {} hulls",
                captures.len()
            );
            return MapStatus::InvalidArgument.fail(&msg);
        }

        let summary = e.engine.hull_capture_summary();
        // Safety: validated non-null above.
        unsafe {
            *captured_count_out = summary.captured as i32;
            *total_count_out = summary.total as i32;
        }

        if hull_count == 0 {
            return MapStatus::Ok as i32;
        }

        if captured_out.is_null()
            || effective_trace_m_out.is_null()
            || worst_miss_m_out.is_null()
            || relaxed_count_out.is_null()
        {
            return MapStatus::InvalidArgument
                .fail("map_get_hull_capture_stats: null array pointer");
        }

        // Safety: the caller contract in `# Safety` guarantees these are
        // writable for `hull_count` contiguous elements.
        let captured_slice = unsafe { std::slice::from_raw_parts_mut(captured_out, hull_count) };
        let trace_slice =
            unsafe { std::slice::from_raw_parts_mut(effective_trace_m_out, hull_count) };
        let miss_slice = unsafe { std::slice::from_raw_parts_mut(worst_miss_m_out, hull_count) };
        let relaxed_slice =
            unsafe { std::slice::from_raw_parts_mut(relaxed_count_out, hull_count) };

        for (i, capture) in captures.iter().enumerate() {
            let factor = e.hull_metre_factors[i];
            captured_slice[i] = capture.captured as u8;
            trace_slice[i] = (capture.effective_trace / factor) as f32;
            miss_slice[i] = (capture.worst_miss / factor) as f32;
            relaxed_slice[i] = capture.relaxed_count as u32;
        }

        MapStatus::Ok as i32
    })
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
            e.engine.set_hull_styles(&[]);
            return MapStatus::Ok as i32;
        }

        if styles.is_null() {
            return MapStatus::InvalidArgument.fail("map_set_hull_styles: null styles pointer");
        }

        // Safety: the caller contract in `# Safety` guarantees this is
        // readable for `STYLE_ENTRY_BYTES * style_count` contiguous bytes.
        let bytes = unsafe { std::slice::from_raw_parts(styles, style_count * STYLE_ENTRY_BYTES) };
        e.engine.set_hull_styles(&unpack_style_entries(bytes));
        MapStatus::Ok as i32
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

    use super::*;

    /// A real (offscreen) `MapEngine`, host-buildable since neither the
    /// Android nor iOS cfg-gated fields exist on this test target — lets
    /// `map_set_hulls`/`map_get_hull_capture_stats` be exercised end to end
    /// instead of only through the pure `validate_hulls` helper. Never pass
    /// this to `map_destroy` — it isn't heap-allocated.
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
            hull_metre_factors: Vec::new(),
            last_tick: None,
            clock_zero: std::time::Instant::now(),
            dpr: 1.0,
            perf_logging: false,
            last_render_at: None,
            last_pose: None,
            last_pose_change: std::time::Instant::now(),
        }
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
    fn get_hull_capture_stats_null_engine_fails() {
        let (mut captured_count, mut total_count) = (0i32, 0i32);
        let status = unsafe {
            map_get_hull_capture_stats(
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut captured_count,
                &mut total_count,
            )
        };
        assert_eq!(status, MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(crate::error::map_last_error());
            assert_eq!(
                msg.to_str().unwrap(),
                "map_get_hull_capture_stats: null engine pointer"
            );
        }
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
            pens_m: &[1.0],
            aligns: &[0],
            draws: &[1.0],
            fits: &[0],
        }
    }

    #[test]
    fn validate_hulls_length_mismatch_is_rejected() {
        let dials = HullDials {
            pens_m: &[1.0],
            aligns: &[0],
            draws: &[1.0],
            fits: &[0],
        };
        let err = validate_hulls(&[], &[3, 3], &[1.0], dials, &[0, 0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: point_counts len (2) != rings len (1), pens_m len (1), aligns len \
             (1), draws len (1), fits len (1), or styles len (2)"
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
    fn validate_hulls_negative_pen_is_rejected() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let dials = HullDials {
            pens_m: &[-2.0],
            ..plain_dials()
        };
        let err = validate_hulls(&boundaries, &[3], &[1.0], dials, &[0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: pen_m at hull 0 must be finite and >= 0 (got -2)"
        );
    }

    #[test]
    fn validate_hulls_nan_pen_is_rejected() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let dials = HullDials {
            pens_m: &[f32::NAN],
            ..plain_dials()
        };
        let err = validate_hulls(&boundaries, &[3], &[1.0], dials, &[0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: pen_m at hull 0 must be finite and >= 0 (got NaN)"
        );
    }

    #[test]
    fn validate_hulls_negative_draw_is_rejected() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let dials = HullDials {
            draws: &[-2.0],
            ..plain_dials()
        };
        let err = validate_hulls(&boundaries, &[3], &[1.0], dials, &[0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: draw at hull 0 must be finite and >= 0 (got -2)"
        );
    }

    #[test]
    fn validate_hulls_nan_draw_is_rejected() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let dials = HullDials {
            draws: &[f32::NAN],
            ..plain_dials()
        };
        let err = validate_hulls(&boundaries, &[3], &[1.0], dials, &[0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: draw at hull 0 must be finite and >= 0 (got NaN)"
        );
    }

    #[test]
    fn validate_hulls_zero_pen_on_a_circle_is_rejected() {
        let boundaries = vec![0.0, 0.0];
        let dials = HullDials {
            pens_m: &[0.0],
            ..plain_dials()
        };
        let err = validate_hulls(&boundaries, &[1], &[1.0], dials, &[0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: pen_m at hull 0 must be > 0 (got 0) — a K < 3 hull (point_count 1) \
             has no area without one"
        );
    }

    #[test]
    fn validate_hulls_zero_pen_on_a_capsule_is_rejected() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0];
        let dials = HullDials {
            pens_m: &[0.0],
            ..plain_dials()
        };
        let err = validate_hulls(&boundaries, &[2], &[1.0], dials, &[0]).unwrap_err();
        assert_eq!(
            err,
            "map_set_hulls: pen_m at hull 0 must be > 0 (got 0) — a K < 3 hull (point_count 2) \
             has no area without one"
        );
    }

    #[test]
    fn validate_hulls_align_is_ignored_by_a_circles_area_requirement() {
        // K < 3 rejects a zero pen regardless of align — a bare skeleton has
        // no area under any of the three.
        let boundaries = vec![0.0, 0.0];
        let expected_draw_radius = 0.5 * hull_metre_factor(&[[0.0, 0.0]]); // pen_m 1.0
        for byte in [0u8, 1, 2] {
            let dials = HullDials {
                aligns: &[byte],
                ..plain_dials()
            };
            let (hulls, _) = validate_hulls(&boundaries, &[1], &[1.0], dials, &[0]).unwrap();
            assert_eq!(
                hulls[0].draw_radius, expected_draw_radius,
                "align byte {byte}"
            );
        }
    }

    #[test]
    fn validate_hulls_zero_pen_on_a_polygon_is_accepted() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let dials = HullDials {
            pens_m: &[0.0],
            ..plain_dials()
        };
        let (hulls, _) = validate_hulls(&boundaries, &[3], &[1.0], dials, &[0]).unwrap();
        assert_eq!(hulls[0].draw_radius, 0.0);
        assert_eq!(hulls[0].trace_radius, 0.0);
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
    fn validate_hulls_align_bytes_map_to_the_documented_field_triples() {
        let ring = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]];
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let draw_radius = 0.5 * hull_metre_factor(&ring); // pen_m 1.0
        let expected = [
            (0u8, draw_radius, TraceSide::Inside), // inside
            (1, 0.0, TraceSide::Inside),           // centre
            (2, draw_radius, TraceSide::Outside),  // outside
        ];
        for (byte, trace_radius, trace_side) in expected {
            let dials = HullDials {
                aligns: &[byte],
                ..plain_dials()
            };
            let (hulls, _) = validate_hulls(&boundaries, &[3], &[1.0], dials, &[0]).unwrap();
            assert_eq!(hulls[0].draw_radius, draw_radius, "byte {byte}");
            assert_eq!(hulls[0].trace_radius, trace_radius, "byte {byte}");
            assert_eq!(hulls[0].trace_side, trace_side, "byte {byte}");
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
        for (byte, expected) in [(0u8, StrokeFit::Adjusting), (1, StrokeFit::Consistent)] {
            let dials = HullDials {
                fits: &[byte],
                ..plain_dials()
            };
            let (hulls, _) = validate_hulls(&boundaries, &[3], &[1.0], dials, &[0]).unwrap();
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
        let (hulls, _) = validate_hulls(&boundaries, &[2], &[1.0], plain_dials(), &[0]).unwrap();
        assert_eq!(hulls.len(), 1);
    }

    #[test]
    fn validate_hulls_happy_path_packs_ring_and_converts_degrees() {
        let boundaries = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
        let (hulls, factors) =
            validate_hulls(&boundaries, &[4], &[2.5], plain_dials(), &[7]).unwrap();
        assert_eq!(hulls.len(), 1);
        assert_eq!(factors.len(), 1);
        assert_eq!(hulls[0].rings, 2.5);
        assert_eq!(hulls[0].style, 7);
        assert_eq!(hulls[0].ring.len(), 4);
        assert_eq!(hulls[0].trace_side, TraceSide::Inside);
        assert_eq!(hulls[0].fit, StrokeFit::Adjusting);
        assert_eq!(hulls[0].draw, 1.0);
        let expected_origin = lng_lat_to_world(0.0, 0.0).to_array();
        assert_eq!(hulls[0].ring[0], expected_origin);
    }

    #[test]
    fn validate_hulls_converts_pen_metres_to_world_units_at_the_centroid_latitude() {
        // A tiny ring near the equator: world_units_per_metre(0) is a known
        // constant, so the expected world radius is checkable exactly.
        let boundaries = vec![0.0, 0.0, 0.001, 0.0, 0.001, 0.001, 0.0, 0.001];
        let dials = HullDials {
            pens_m: &[100.0],
            ..plain_dials()
        };
        let (hulls, factors) = validate_hulls(&boundaries, &[4], &[1.0], dials, &[0]).unwrap();
        let factor = world_units_per_metre(0.0005); // centroid lat
        assert!((factors[0] - factor).abs() < 1e-18);
        let expected_draw_radius = 0.5 * 100.0 * factor;
        assert!(
            (hulls[0].draw_radius - expected_draw_radius).abs() < 1e-12,
            "got {} want {}",
            hulls[0].draw_radius,
            expected_draw_radius
        );
        assert_eq!(hulls[0].trace_radius, hulls[0].draw_radius, "inside align");
    }

    #[test]
    fn validate_hulls_empty_input_clears() {
        // The wrapper short-circuits `hull_count == 0` before ever calling
        // this, but the pure function agrees independently: empty in,
        // empty (not rejected) out.
        let dials = HullDials {
            pens_m: &[],
            aligns: &[],
            draws: &[],
            fits: &[],
        };
        let (hulls, factors) = validate_hulls(&[], &[], &[], dials, &[]).unwrap();
        assert!(hulls.is_empty());
        assert!(factors.is_empty());
    }

    #[test]
    fn hull_capture_stats_round_trip_on_a_small_set() {
        let mut e = test_engine();

        // Hull 0: a ~111m square at CENTRE align — trace_radius 0, so the
        // (old, still-alive) capture diagnostic's core is the ring itself:
        // trivially captured regardless of pen. Hull 1: a ~111m triangle at
        // INSIDE align, where trace_radius == draw_radius exactly (no
        // headroom) — any real corner recedes past its own draw_radius
        // (`r / sin(halfAngle) > r`), so it trivially misses.
        #[rustfmt::skip]
        let boundaries = vec![
            0.0, 0.0,  0.001, 0.0,  0.001, 0.001,  0.0, 0.001,
            10.0, 10.0,  10.001, 10.0,  10.001, 10.001,
        ];
        let point_counts = [4u32, 3];
        let rings = [1.0f32, 1.0];
        let pens_m = [20.0f32, 10.0];
        let aligns = [1u8, 0]; // centre, inside
        let draws = [1.0f32, 1.0];
        let fits = [0u8, 0];
        let styles = [0u8, 0];

        let status = unsafe {
            map_set_hulls(
                &mut e,
                boundaries.as_ptr(),
                boundaries.len(),
                point_counts.as_ptr(),
                rings.as_ptr(),
                pens_m.as_ptr(),
                aligns.as_ptr(),
                draws.as_ptr(),
                fits.as_ptr(),
                styles.as_ptr(),
                point_counts.len(),
            )
        };
        assert_eq!(status, MapStatus::Ok as i32);

        let mut captured = [0u8; 2];
        let mut effective_trace_m = [0.0f32; 2];
        let mut worst_miss_m = [0.0f32; 2];
        let mut relaxed_count = [0u32; 2];
        let (mut captured_count, mut total_count) = (0i32, 0i32);

        let status = unsafe {
            map_get_hull_capture_stats(
                &mut e,
                2,
                captured.as_mut_ptr(),
                effective_trace_m.as_mut_ptr(),
                worst_miss_m.as_mut_ptr(),
                relaxed_count.as_mut_ptr(),
                &mut captured_count,
                &mut total_count,
            )
        };
        assert_eq!(status, MapStatus::Ok as i32);
        assert_eq!(total_count, 2);
        assert_eq!(captured_count, 1);

        assert_eq!(captured[0], 1, "hull 0: centre align, core is the ring");
        assert_eq!(captured[1], 0, "hull 1: inside align, corners recede");
        assert_eq!(relaxed_count[0], 0, "ensure_capture is always off now");
        assert_eq!(relaxed_count[1], 0, "ensure_capture is always off now");

        assert_eq!(effective_trace_m[0], 0.0, "centre align traces nothing");
        assert!(
            (effective_trace_m[1] - 5.0).abs() < 0.05,
            "inside align traces the pen's own radius: got {}",
            effective_trace_m[1]
        );
        assert_eq!(worst_miss_m[0], 0.0);
        assert!(worst_miss_m[1] > 0.0, "hull 1 misses");
    }

    #[test]
    fn hull_capture_stats_hull_count_mismatch_is_rejected() {
        let mut e = test_engine(); // no map_set_hulls call yet: 0 hulls
        let (mut captured_count, mut total_count) = (0i32, 0i32);
        let status = unsafe {
            map_get_hull_capture_stats(
                &mut e,
                3,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut captured_count,
                &mut total_count,
            )
        };
        assert_eq!(status, MapStatus::InvalidArgument as i32);
        unsafe {
            let msg = CStr::from_ptr(crate::error::map_last_error());
            assert_eq!(
                msg.to_str().unwrap(),
                "map_get_hull_capture_stats: hull_count 3 doesn't match the last \
                 map_set_hulls call's 0 hulls"
            );
        }
    }

    #[test]
    fn hull_capture_stats_empty_set_reports_zero_counts() {
        let mut e = test_engine();
        let (mut captured_count, mut total_count) = (0i32, 0i32);
        let status = unsafe {
            map_get_hull_capture_stats(
                &mut e,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut captured_count,
                &mut total_count,
            )
        };
        assert_eq!(status, MapStatus::Ok as i32);
        assert_eq!(captured_count, 0);
        assert_eq!(total_count, 0);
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
