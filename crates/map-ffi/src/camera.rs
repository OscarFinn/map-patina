//! Camera entry points crossing the FFI boundary.

use glam::DVec2;

use map_core::camera::{Insets, Pose, Viewport, lng_lat_to_world, world_to_lng_lat};
use map_core::ease::EaseTargets;
use map_core::fit::{FitCard, FitError, FitRequest, camera_to_fit};

use crate::MapEngine;
use crate::error::{self, MapStatus};

/// Longitude validation bound (deg): the full range.
const LNG_MAX_DEG: f64 = 180.0;
/// Latitude validation bound (deg): Web Mercator's own limit.
const LAT_MAX_DEG: f64 = 85.05113;

/// Slots a pose occupies in an out buffer: `[lng, lat, zoom, bearing, pitch]`.
const POSE_SLOTS: usize = 5;

/// Screen corners `map_get_view` unprojects, as viewport-size fractions, in
/// the order it writes them. Fractions of the FULL viewport — content insets
/// shrink where the pose centre lands, never what the texture covers.
const VIEW_QUAD_CORNERS: [(f64, f64); 4] = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)];

/// Slots `map_get_view` writes: a pose, then one lng/lat pair per corner.
const VIEW_SLOTS: usize = POSE_SLOTS + VIEW_QUAD_CORNERS.len() * 2;

/// A validated `map_set_camera` call, resolved to per-field targets: `None`
/// means that field wasn't fed (fed = a non-NaN arg). Centre converts
/// through `lng_lat_to_world`; bearing/pitch degrees -> radians. Zoom/bearing
/// are not range-validated here — `zoom` clamps in `Camera::set_pose` (or at
/// `CameraAnimator::ease` time), `bearing` is unclamped.
#[derive(Debug)]
struct CameraWrite {
    centre: Option<DVec2>,
    zoom: Option<f64>,
    bearing: Option<f64>,
    pitch: Option<f64>,
    duration_s: f64,
}

/// Validates and converts a `map_set_camera` call's args into a
/// `CameraWrite`: NaN fields are omitted (kept as-is by the caller), lng/lat
/// convert to world via `lng_lat_to_world`, bearing/pitch degrees ->
/// radians. `duration_s` must be finite and `>= 0` (0 = instant, negative
/// and NaN rejected). Pure function (no engine, no current pose) so it
/// unit-tests standalone; `Err` carries the `map_set_camera: ...` message.
fn overlay_pose(
    lng: f64,
    lat: f64,
    zoom: f64,
    bearing: f64,
    pitch: f64,
    duration_s: f64,
) -> Result<CameraWrite, String> {
    for (name, v) in [
        ("lng", lng),
        ("lat", lat),
        ("zoom", zoom),
        ("bearing", bearing),
        ("pitch", pitch),
        ("duration_s", duration_s),
    ] {
        if v.is_infinite() {
            return Err(format!("map_set_camera: infinite {name}"));
        }
    }

    if lng.is_nan() != lat.is_nan() {
        return Err("map_set_camera: lng/lat must be both-or-neither".to_string());
    }

    let centre = if lng.is_nan() {
        None
    } else {
        if !(-LNG_MAX_DEG..=LNG_MAX_DEG).contains(&lng) {
            return Err("map_set_camera: lng out of range".to_string());
        }
        if !(-LAT_MAX_DEG..=LAT_MAX_DEG).contains(&lat) {
            return Err("map_set_camera: lat out of range".to_string());
        }
        Some(lng_lat_to_world(lng, lat))
    };

    if duration_s.is_nan() || duration_s < 0.0 {
        return Err("map_set_camera: duration must be >= 0".to_string());
    }

    Ok(CameraWrite {
        centre,
        zoom: if zoom.is_nan() { None } else { Some(zoom) },
        bearing: if bearing.is_nan() {
            None
        } else {
            Some(bearing.to_radians())
        },
        pitch: if pitch.is_nan() {
            None
        } else {
            Some(pitch.to_radians())
        },
        duration_s,
    })
}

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
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out, POSE_SLOTS) };
        out_slice[0] = lng;
        out_slice[1] = lat;
        out_slice[2] = pose.zoom;
        out_slice[3] = pose.bearing.to_degrees();
        out_slice[4] = pose.pitch.to_degrees();

        MapStatus::Ok as i32
    })
}

/// Writes the current pose followed by the ground quad the viewport covers,
/// as 13 doubles: `map_get_pose`'s five scalars, then four lng/lat corner
/// pairs in screen order — (0,0), (w,0), (0,h), (w,h). One read, so a caller
/// can never pair a quad with a pose the camera has since moved off. Corners
/// unproject through `Camera::screen_to_world_capped`, the same call
/// `map_unproject_points` makes, so both answer identically for these four
/// screen points.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`. `out` must be non-null and writable for
/// 13 f64s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_get_view(engine: *mut MapEngine, out: *mut f64) -> i32 {
    error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_ref() }) else {
            return MapStatus::NullPointer.fail("map_get_view: null engine pointer");
        };
        if out.is_null() {
            return MapStatus::InvalidArgument.fail("map_get_view: null out pointer");
        }

        let pose = e.camera.pose();
        let (lng, lat) = world_to_lng_lat(pose.centre);
        let size = e.camera.viewport().size;

        // Safety: the caller contract in `# Safety` guarantees `VIEW_SLOTS`
        // contiguous, writable f64s behind `out`.
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out, VIEW_SLOTS) };
        out_slice[0] = lng;
        out_slice[1] = lat;
        out_slice[2] = pose.zoom;
        out_slice[3] = pose.bearing.to_degrees();
        out_slice[4] = pose.pitch.to_degrees();

        for (i, (fx, fy)) in VIEW_QUAD_CORNERS.into_iter().enumerate() {
            let corner = e.camera.screen_to_world_capped(fx * size.x, fy * size.y);
            let (corner_lng, corner_lat) = world_to_lng_lat(corner);
            out_slice[POSE_SLOTS + i * 2] = corner_lng;
            out_slice[POSE_SLOTS + i * 2 + 1] = corner_lat;
        }

        MapStatus::Ok as i32
    })
}

/// Writes a partial pose onto the camera, instantly or eased: NaN args keep
/// that field's current value, per field. lng/lat convert through
/// `lng_lat_to_world`; bearing/pitch degrees -> radians -- same units as
/// `map_get_pose`, both directions.
///
/// `duration_s == 0.0`: resolves against the current pose and writes via
/// `Camera::set_pose` (zoom clamps to the engine's range, pitch to its max,
/// bearing unclamped) -- instant, same as before eased moves existed.
/// Cancels any active fling (one pose driver at a time) and, per fed field
/// only, that field's active ease -- an unfed track keeps animating.
///
/// `duration_s > 0.0`: starts (or retargets) an ease over the fed fields via
/// `CameraAnimator::ease`, cancelling any active fling. Dropped with
/// `InvalidArgument` if a touch is currently down -- the gesture wins.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_set_camera(
    engine: *mut MapEngine,
    lng: f64,
    lat: f64,
    zoom: f64,
    bearing: f64,
    pitch: f64,
    duration_s: f64,
) -> i32 {
    error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return MapStatus::NullPointer.fail("map_set_camera: null engine pointer");
        };

        let write = match overlay_pose(lng, lat, zoom, bearing, pitch, duration_s) {
            Ok(write) => write,
            Err(msg) => return MapStatus::InvalidArgument.fail(&msg),
        };

        if write.duration_s == 0.0 {
            let current = e.camera.pose();
            e.camera.set_pose(Pose {
                centre: write.centre.unwrap_or(current.centre),
                zoom: write.zoom.unwrap_or(current.zoom),
                bearing: write.bearing.unwrap_or(current.bearing),
                pitch: write.pitch.unwrap_or(current.pitch),
            });
            e.inertia.cancel_all();
            if write.centre.is_some() {
                e.animator.cancel_centre();
            }
            if write.zoom.is_some() {
                e.animator.cancel_zoom();
            }
            if write.bearing.is_some() {
                e.animator.cancel_bearing();
            }
            if write.pitch.is_some() {
                e.animator.cancel_pitch();
            }
        } else {
            if e.touch.has_pointer_down() {
                return MapStatus::InvalidArgument
                    .fail("map_set_camera: eased write during gesture");
            }
            e.inertia.cancel_all();
            e.animator.ease(
                &e.camera,
                EaseTargets {
                    centre: write.centre,
                    zoom: write.zoom,
                    bearing: write.bearing,
                    pitch: write.pitch,
                },
                write.duration_s,
            );
        }

        MapStatus::Ok as i32
    })
}

/// A validated `map_fling` call: `pan` screen px/s as-is, `bearing`/`pitch`
/// degrees/s converted to radians/s -- matching `Inertia::seed_fling`'s
/// units. Pure function so it unit-tests standalone; `Err` carries the
/// `map_fling: ...` message.
#[derive(Debug, PartialEq)]
struct FlingVelocities {
    pan: DVec2,
    bearing: f64,
    zoom: f64,
    pitch: f64,
}

/// Validates a `map_fling` call's args: every one must be finite (NaN or
/// infinite rejected outright) -- zero, not NaN, is this entry's "no fling
/// on this axis" sentinel, so it passes through untouched rather than being
/// filtered like `map_set_camera`'s per-field NaN.
fn validate_fling(
    pan_x: f64,
    pan_y: f64,
    bearing: f64,
    zoom: f64,
    pitch: f64,
) -> Result<FlingVelocities, String> {
    for (name, v) in [
        ("pan_x", pan_x),
        ("pan_y", pan_y),
        ("bearing", bearing),
        ("zoom", zoom),
        ("pitch", pitch),
    ] {
        if !v.is_finite() {
            return Err(format!("map_fling: non-finite {name}"));
        }
    }

    Ok(FlingVelocities {
        pan: DVec2::new(pan_x, pan_y),
        bearing: bearing.to_radians(),
        zoom,
        pitch: pitch.to_radians(),
    })
}

/// Starts a fling from explicit per-axis velocities, no touch gesture
/// involved -- reproducible motion for scripted drivers. `pan_x`/`pan_y`
/// screen px/s, `bearing`/`pitch` deg/s, `zoom`
/// zoom-levels/s -- same units `map_get_pose` reports in, one direction.
/// Zero on an axis starts no fling there; non-finite is rejected.
///
/// Runs through `Inertia::seed_fling`, the same gates a gesture release
/// uses, so the resulting motion ticks identically to a released fling of
/// equal velocity. Rotate/zoom pivot about the viewport's geometric centre.
/// Cancels any active ease -- one driver at a time, same as
/// `map_set_camera`. Dropped with `InvalidArgument` if a touch is currently
/// down -- the live gesture wins.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_fling(
    engine: *mut MapEngine,
    pan_x: f64,
    pan_y: f64,
    bearing: f64,
    zoom: f64,
    pitch: f64,
) -> i32 {
    error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return MapStatus::NullPointer.fail("map_fling: null engine pointer");
        };

        let v = match validate_fling(pan_x, pan_y, bearing, zoom, pitch) {
            Ok(v) => v,
            Err(msg) => return MapStatus::InvalidArgument.fail(&msg),
        };

        if e.touch.has_pointer_down() {
            return MapStatus::InvalidArgument.fail("map_fling: fling during a live touch gesture");
        }

        e.animator.cancel_all();
        let pivot = e.camera.viewport().size / 2.0;
        e.inertia
            .seed_fling(&e.camera, v.pan, v.bearing, v.zoom, v.pitch, pivot);

        MapStatus::Ok as i32
    })
}

/// Validates a `map_set_insets` call's args against the current viewport size:
/// non-finite or negative -> per-field error; an inset pair leaving no usable
/// rect (`left + right >=` width or `top + bottom >=` height) -> error. Pure
/// function (no engine) so it unit-tests standalone; `Err` carries the
/// `map_set_insets: ...` message.
fn validate_insets(
    viewport_size: glam::DVec2,
    top: f64,
    right: f64,
    bottom: f64,
    left: f64,
) -> Result<Insets, String> {
    for (name, v) in [
        ("top", top),
        ("right", right),
        ("bottom", bottom),
        ("left", left),
    ] {
        if !v.is_finite() {
            return Err(format!("map_set_insets: non-finite {name}"));
        }
        if v < 0.0 {
            return Err(format!("map_set_insets: negative {name}"));
        }
    }

    if left + right >= viewport_size.x {
        return Err("map_set_insets: left + right leaves no usable width".to_string());
    }
    if top + bottom >= viewport_size.y {
        return Err("map_set_insets: top + bottom leaves no usable height".to_string());
    }

    Ok(Insets {
        top,
        right,
        bottom,
        left,
    })
}

/// Sets the camera's content insets (logical px): the pose centre projects to
/// the centre of the inset-reduced viewport rather than the surface centre.
/// Applied via `Camera::set_viewport`, keeping the current size/dpr.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_set_insets(
    engine: *mut MapEngine,
    top: f64,
    right: f64,
    bottom: f64,
    left: f64,
) -> i32 {
    error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return MapStatus::NullPointer.fail("map_set_insets: null engine pointer");
        };

        let viewport = e.camera.viewport();
        let insets = match validate_insets(viewport.size, top, right, bottom, left) {
            Ok(insets) => insets,
            Err(msg) => return MapStatus::InvalidArgument.fail(&msg),
        };

        e.camera.set_viewport(Viewport { insets, ..viewport });

        MapStatus::Ok as i32
    })
}

/// Doubles per card in `map_camera_to_fit`'s packed array.
const FIT_CARD_STRIDE: usize = 4;

/// Resolves a `map_camera_to_fit` inset argument set against `current`: all
/// four NaN keeps the current insets, none NaN takes the given ones, a mix is
/// an error. All-or-nothing rather than per-field because a half-stated
/// layout reads as a caller bug, not an intent.
fn fit_insets(
    current: Insets,
    top: f64,
    right: f64,
    bottom: f64,
    left: f64,
) -> Result<Insets, String> {
    let nans = [top, right, bottom, left]
        .iter()
        .filter(|v| v.is_nan())
        .count();
    if nans == 4 {
        return Ok(current);
    }
    if nans != 0 {
        return Err("map_camera_to_fit: insets must be all-or-none NaN".to_string());
    }
    for (name, v) in [
        ("inset_top", top),
        ("inset_right", right),
        ("inset_bottom", bottom),
        ("inset_left", left),
    ] {
        if !v.is_finite() || v < 0.0 {
            return Err(format!("map_camera_to_fit: bad {name}"));
        }
    }
    Ok(Insets {
        top,
        right,
        bottom,
        left,
    })
}

/// Maps a `FitError` onto its status and message. Every one is a caller
/// mistake about geometry, so they share `InvalidArgument` and separate on
/// the message rather than growing the status table.
fn fit_failure(error: FitError) -> i32 {
    let msg = match error {
        FitError::DegenerateBounds => "map_camera_to_fit: bounds have no span",
        FitError::NoSolveArea => "map_camera_to_fit: insets and padding leave no area",
        FitError::CardsExceedSolveArea => "map_camera_to_fit: a card is larger than the area",
        FitError::InvalidArgument => "map_camera_to_fit: non-finite or negative argument",
        FitError::PitchUnsupported => "map_camera_to_fit: pitch must be 0",
    };
    MapStatus::InvalidArgument.fail(msg)
}

/// Solves the pose that frames a ground box together with a set of
/// fixed-size screen boxes anchored to ground positions, writing
/// `[lng, lat, zoom]` into `out`.
///
/// A pure query: nothing about the engine's own camera changes. The caller
/// decides whether to apply the result, and over what duration.
///
/// `cards` is `4*card_count` contiguous f64s, flat quads:
/// `[lng, lat, width_px, height_px, ...]`. Each box's **bottom-middle** sits
/// at its `lng, lat`, which is how a marker card floats above its anchor. A
/// null pointer with `card_count == 0` fits the ground box alone.
///
/// `pad_px` is uniform breathing room and must be finite and non-negative; it
/// shrinks the area solved against without moving the rendered centre, unlike
/// insets. Anything the content itself needs goes in a card box, not here.
/// Insets are all-NaN to keep the camera's current ones, or all given.
/// `bearing_deg`/`pitch_deg` are NaN to keep current, matching
/// `map_set_camera`'s convention. Only a resolved pitch of 0 is supported.
///
/// Zoom clamps to the camera's own limits and still returns Ok: at the top of
/// the range the view is merely wider than needed, and only at the bottom can
/// the content genuinely not fit.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`. `cards` must be null or readable for
/// `4*card_count` f64s. `out` must be non-null and writable for 3 f64s.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn map_camera_to_fit(
    engine: *mut MapEngine,
    min_lng: f64,
    min_lat: f64,
    max_lng: f64,
    max_lat: f64,
    cards: *const f64,
    card_count: usize,
    pad_px: f64,
    inset_top: f64,
    inset_right: f64,
    inset_bottom: f64,
    inset_left: f64,
    bearing_deg: f64,
    pitch_deg: f64,
    out: *mut f64,
) -> i32 {
    error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_ref() }) else {
            return MapStatus::NullPointer.fail("map_camera_to_fit: null engine pointer");
        };
        if out.is_null() {
            return MapStatus::InvalidArgument.fail("map_camera_to_fit: null out pointer");
        }
        if cards.is_null() && card_count != 0 {
            return MapStatus::InvalidArgument.fail("map_camera_to_fit: null cards pointer");
        }

        for (name, v) in [("min_lng", min_lng), ("max_lng", max_lng)] {
            if !(-LNG_MAX_DEG..=LNG_MAX_DEG).contains(&v) {
                return MapStatus::InvalidArgument
                    .fail(&format!("map_camera_to_fit: {name} out of range"));
            }
        }
        for (name, v) in [("min_lat", min_lat), ("max_lat", max_lat)] {
            if !(-LAT_MAX_DEG..=LAT_MAX_DEG).contains(&v) {
                return MapStatus::InvalidArgument
                    .fail(&format!("map_camera_to_fit: {name} out of range"));
            }
        }

        let current = e.camera.pose();
        let insets = match fit_insets(
            e.camera.viewport().insets,
            inset_top,
            inset_right,
            inset_bottom,
            inset_left,
        ) {
            Ok(insets) => insets,
            Err(msg) => return MapStatus::InvalidArgument.fail(&msg),
        };

        let card_slice = if card_count == 0 {
            &[][..]
        } else {
            // Safety: the caller contract in `# Safety` guarantees
            // `4*card_count` contiguous, valid f64s behind `cards`.
            unsafe { std::slice::from_raw_parts(cards, card_count * FIT_CARD_STRIDE) }
        };
        let fit_cards: Vec<FitCard> = card_slice
            .chunks_exact(FIT_CARD_STRIDE)
            .map(|c| FitCard {
                lng: c[0],
                lat: c[1],
                width: c[2],
                height: c[3],
            })
            .collect();

        let request = FitRequest {
            min_lng,
            min_lat,
            max_lng,
            max_lat,
            padding: pad_px,
            insets,
            bearing: if bearing_deg.is_nan() {
                current.bearing
            } else {
                bearing_deg.to_radians()
            },
            pitch: if pitch_deg.is_nan() {
                current.pitch
            } else {
                pitch_deg.to_radians()
            },
        };

        let pose = match camera_to_fit(&e.camera, &request, &fit_cards) {
            Ok(pose) => pose,
            Err(error) => return fit_failure(error),
        };

        let (lng, lat) = world_to_lng_lat(pose.centre);
        // Safety: the caller contract in `# Safety` guarantees 3 contiguous,
        // writable f64s behind `out`.
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out, 3) };
        out_slice[0] = lng;
        out_slice[1] = lat;
        out_slice[2] = pose.zoom;

        MapStatus::Ok as i32
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

    use glam::DVec2;
    use map_core::inertia::Inertia;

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

    #[test]
    fn get_view_null_engine_fails() {
        let mut out = [0.0_f64; VIEW_SLOTS];
        let status = unsafe { map_get_view(std::ptr::null_mut(), out.as_mut_ptr()) };
        assert_eq!(status, error::MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(error::map_last_error());
            assert_eq!(msg.to_str().unwrap(), "map_get_view: null engine pointer");
        }
    }

    /// Pins the pose convention end to end, through the real FFI projection: 0
    /// = north up, clockwise-positive, so turning to face east (+90) puts
    /// east at the screen top and north at the screen left.
    #[test]
    fn bearing_is_compass_clockwise() {
        let mut e = crate::test_engine(
            Pose {
                centre: DVec2::new(0.5, 0.5), // lng 0, lat 0
                zoom: 16.0,
                bearing: 90.0_f64.to_radians(),
                pitch: 0.0,
            },
            Viewport::new(1000.0, 1000.0),
        );

        // Due east of centre: same latitude, greater longitude.
        let lng_lat = [0.001_f64, 0.0];
        let mut screen = [0.0_f64; 2];
        assert_eq!(
            unsafe { crate::map_project_points(&mut e, lng_lat.as_ptr(), 1, screen.as_mut_ptr()) },
            MapStatus::Ok as i32
        );

        assert!(
            screen[1] < e.camera.viewport().size.y / 2.0,
            "east point should land toward the screen top at bearing +90, got {screen:?}"
        );
    }

    /// A pitched, rotated, inset camera: the pose where an inset-shrunk or
    /// axis-swapped corner list would diverge from the full-viewport one.
    fn view_test_engine() -> MapEngine {
        let mut e = crate::test_engine(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 16.0,
                bearing: 37.0_f64.to_radians(),
                pitch: 55.0_f64.to_radians(),
            },
            Viewport::new(400.0, 800.0),
        );
        let status = unsafe { map_set_insets(&mut e, 120.0, 20.0, 260.0, 40.0) };
        assert_eq!(status, MapStatus::Ok as i32);
        e
    }

    /// The app captures its settle-time quad by unprojecting these same four
    /// screen points, and the two readings must not drift apart.
    #[test]
    fn get_view_quad_equals_unprojecting_the_viewport_corners() {
        let mut e = view_test_engine();
        let size = e.camera.viewport().size;
        let corners = [0.0, 0.0, size.x, 0.0, 0.0, size.y, size.x, size.y];

        let mut view = [0.0_f64; VIEW_SLOTS];
        assert_eq!(
            unsafe { map_get_view(&mut e, view.as_mut_ptr()) },
            MapStatus::Ok as i32
        );

        let mut unprojected = [0.0_f64; VIEW_QUAD_CORNERS.len() * 2];
        assert_eq!(
            unsafe {
                crate::map_unproject_points(
                    &mut e,
                    corners.as_ptr(),
                    VIEW_QUAD_CORNERS.len(),
                    unprojected.as_mut_ptr(),
                )
            },
            MapStatus::Ok as i32
        );

        assert_eq!(&view[POSE_SLOTS..], &unprojected);
    }

    #[test]
    fn get_view_reports_the_same_pose_as_get_pose() {
        let mut e = view_test_engine();

        let mut pose = [0.0_f64; POSE_SLOTS];
        assert_eq!(
            unsafe { map_get_pose(&mut e, pose.as_mut_ptr()) },
            MapStatus::Ok as i32
        );
        let mut view = [0.0_f64; VIEW_SLOTS];
        assert_eq!(
            unsafe { map_get_view(&mut e, view.as_mut_ptr()) },
            MapStatus::Ok as i32
        );

        assert_eq!(&view[..POSE_SLOTS], &pose);
    }

    #[test]
    fn set_camera_null_engine_fails() {
        let status = unsafe { map_set_camera(std::ptr::null_mut(), 0.0, 0.0, 15.0, 0.0, 0.0, 0.0) };
        assert_eq!(status, error::MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(error::map_last_error());
            assert_eq!(msg.to_str().unwrap(), "map_set_camera: null engine pointer");
        }
    }

    #[test]
    fn set_insets_null_engine_fails() {
        let status = unsafe { map_set_insets(std::ptr::null_mut(), 0.0, 0.0, 0.0, 0.0) };
        assert_eq!(status, error::MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(error::map_last_error());
            assert_eq!(msg.to_str().unwrap(), "map_set_insets: null engine pointer");
        }
    }

    #[test]
    fn camera_to_fit_null_engine_fails() {
        let mut out = [0.0_f64; 3];
        let status = unsafe {
            map_camera_to_fit(
                std::ptr::null_mut(),
                -1.0,
                -1.0,
                1.0,
                1.0,
                std::ptr::null(),
                0,
                0.0,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                out.as_mut_ptr(),
            )
        };
        assert_eq!(status, error::MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(error::map_last_error());
            assert_eq!(
                msg.to_str().unwrap(),
                "map_camera_to_fit: null engine pointer"
            );
        }
    }

    #[test]
    fn fit_insets_all_nan_keeps_current() {
        let current = Insets {
            top: 1.0,
            right: 2.0,
            bottom: 3.0,
            left: 4.0,
        };
        let resolved = fit_insets(current, f64::NAN, f64::NAN, f64::NAN, f64::NAN).unwrap();
        assert_eq!(resolved, current);
    }

    #[test]
    fn fit_insets_none_nan_takes_the_given_set() {
        let resolved = fit_insets(Insets::default(), 10.0, 20.0, 30.0, 40.0).unwrap();
        assert_eq!(
            resolved,
            Insets {
                top: 10.0,
                right: 20.0,
                bottom: 30.0,
                left: 40.0,
            }
        );
    }

    #[test]
    fn fit_insets_partial_nan_is_rejected() {
        let err = fit_insets(Insets::default(), 10.0, f64::NAN, 30.0, 40.0).unwrap_err();
        assert_eq!(err, "map_camera_to_fit: insets must be all-or-none NaN");
    }

    #[test]
    fn fit_insets_negative_is_rejected() {
        let err = fit_insets(Insets::default(), 10.0, -1.0, 30.0, 40.0).unwrap_err();
        assert_eq!(err, "map_camera_to_fit: bad inset_right");
    }

    #[test]
    fn fit_insets_infinite_is_rejected() {
        let err = fit_insets(Insets::default(), f64::INFINITY, 1.0, 1.0, 1.0).unwrap_err();
        assert_eq!(err, "map_camera_to_fit: bad inset_top");
    }

    #[test]
    fn fit_failure_maps_every_error_to_invalid_argument() {
        for error in [
            FitError::DegenerateBounds,
            FitError::NoSolveArea,
            FitError::CardsExceedSolveArea,
            FitError::InvalidArgument,
            FitError::PitchUnsupported,
        ] {
            assert_eq!(fit_failure(error), error::MapStatus::InvalidArgument as i32);
            unsafe {
                let msg = CStr::from_ptr(error::map_last_error());
                assert!(
                    msg.to_str().unwrap().starts_with("map_camera_to_fit: "),
                    "{error:?} produced {msg:?}"
                );
            }
        }
    }

    #[test]
    fn validate_insets_non_finite_is_rejected() {
        let size = DVec2::new(1000.0, 800.0);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = validate_insets(size, bad, 0.0, 0.0, 0.0).unwrap_err();
            assert_eq!(err, "map_set_insets: non-finite top");
        }
    }

    #[test]
    fn validate_insets_negative_is_rejected() {
        let size = DVec2::new(1000.0, 800.0);
        let err = validate_insets(size, 0.0, -1.0, 0.0, 0.0).unwrap_err();
        assert_eq!(err, "map_set_insets: negative right");
    }

    #[test]
    fn validate_insets_rejects_zero_usable_width() {
        let size = DVec2::new(1000.0, 800.0);
        let err = validate_insets(size, 0.0, 500.0, 0.0, 500.0).unwrap_err();
        assert_eq!(err, "map_set_insets: left + right leaves no usable width");
    }

    #[test]
    fn validate_insets_rejects_zero_usable_height() {
        let size = DVec2::new(1000.0, 800.0);
        let err = validate_insets(size, 400.0, 0.0, 400.0, 0.0).unwrap_err();
        assert_eq!(err, "map_set_insets: top + bottom leaves no usable height");
    }

    #[test]
    fn validate_insets_accepts_a_valid_set() {
        let size = DVec2::new(1000.0, 800.0);
        let insets = validate_insets(size, 100.0, 40.0, 20.0, 200.0).unwrap();
        assert_eq!(
            insets,
            Insets {
                top: 100.0,
                right: 40.0,
                bottom: 20.0,
                left: 200.0,
            }
        );
    }

    #[test]
    fn overlay_pose_all_nan_yields_no_targets() {
        let result = overlay_pose(f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, 0.0).unwrap();
        assert_eq!(result.centre, None);
        assert_eq!(result.zoom, None);
        assert_eq!(result.bearing, None);
        assert_eq!(result.pitch, None);
        assert_eq!(result.duration_s, 0.0);
    }

    #[test]
    fn overlay_pose_each_field_nan_omits_only_that_target() {
        let zoom_omitted = overlay_pose(10.0, 20.0, f64::NAN, 0.3, 0.1, 0.0).unwrap();
        assert_eq!(zoom_omitted.zoom, None);
        assert!(zoom_omitted.centre.is_some());
        assert!(zoom_omitted.bearing.is_some());
        assert!(zoom_omitted.pitch.is_some());

        let bearing_omitted = overlay_pose(10.0, 20.0, 16.0, f64::NAN, 0.1, 0.0).unwrap();
        assert_eq!(bearing_omitted.bearing, None);
        assert!(bearing_omitted.centre.is_some());
        assert!(bearing_omitted.zoom.is_some());
        assert!(bearing_omitted.pitch.is_some());

        let pitch_omitted = overlay_pose(10.0, 20.0, 16.0, 0.3, f64::NAN, 0.0).unwrap();
        assert_eq!(pitch_omitted.pitch, None);
        assert!(pitch_omitted.centre.is_some());
        assert!(pitch_omitted.zoom.is_some());
        assert!(pitch_omitted.bearing.is_some());

        let centre_omitted = overlay_pose(f64::NAN, f64::NAN, 16.0, 0.3, 0.1, 0.0).unwrap();
        assert_eq!(centre_omitted.centre, None);
        assert!(centre_omitted.zoom.is_some());
        assert!(centre_omitted.bearing.is_some());
        assert!(centre_omitted.pitch.is_some());
    }

    #[test]
    fn overlay_pose_lng_without_lat_is_rejected() {
        let err = overlay_pose(10.0, f64::NAN, 15.0, 0.0, 0.0, 0.0).unwrap_err();
        assert_eq!(err, "map_set_camera: lng/lat must be both-or-neither");

        let err = overlay_pose(f64::NAN, 10.0, 15.0, 0.0, 0.0, 0.0).unwrap_err();
        assert_eq!(err, "map_set_camera: lng/lat must be both-or-neither");
    }

    #[test]
    fn overlay_pose_infinite_argument_is_rejected() {
        let template = [10.0_f64, 20.0, 15.0, 0.0, 0.0, 0.0];
        for i in 0..template.len() {
            let mut args = template;
            args[i] = f64::INFINITY;
            let err =
                overlay_pose(args[0], args[1], args[2], args[3], args[4], args[5]).unwrap_err();
            assert!(
                err.starts_with("map_set_camera: infinite"),
                "arg index {i}: {err}"
            );
        }
    }

    #[test]
    fn overlay_pose_out_of_range_lat_is_rejected() {
        let err = overlay_pose(10.0, 90.0, 15.0, 0.0, 0.0, 0.0).unwrap_err();
        assert_eq!(err, "map_set_camera: lat out of range");
    }

    #[test]
    fn overlay_pose_out_of_range_lng_is_rejected() {
        let err = overlay_pose(200.0, 10.0, 15.0, 0.0, 0.0, 0.0).unwrap_err();
        assert_eq!(err, "map_set_camera: lng out of range");
    }

    #[test]
    fn overlay_pose_converts_degrees_to_radians() {
        let result = overlay_pose(90.0, 0.0, 15.0, 45.0, 30.0, 0.0).unwrap();
        assert!((result.bearing.unwrap() - 45.0_f64.to_radians()).abs() < 1e-12);
        assert!((result.pitch.unwrap() - 30.0_f64.to_radians()).abs() < 1e-12);
        assert_eq!(result.centre, Some(lng_lat_to_world(90.0, 0.0)));
    }

    #[test]
    fn overlay_pose_positive_duration_is_accepted_and_passed_through() {
        let result = overlay_pose(f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, 1.5).unwrap();
        assert_eq!(result.duration_s, 1.5);
    }

    #[test]
    fn overlay_pose_negative_duration_is_rejected() {
        let err = overlay_pose(f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, -0.1).unwrap_err();
        assert_eq!(err, "map_set_camera: duration must be >= 0");
    }

    #[test]
    fn overlay_pose_nan_duration_is_rejected() {
        let err =
            overlay_pose(f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN).unwrap_err();
        assert_eq!(err, "map_set_camera: duration must be >= 0");
    }

    #[test]
    fn fling_null_engine_fails() {
        let status = unsafe { map_fling(std::ptr::null_mut(), 0.0, 0.0, 0.0, 0.0, 0.0) };
        assert_eq!(status, error::MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(error::map_last_error());
            assert_eq!(msg.to_str().unwrap(), "map_fling: null engine pointer");
        }
    }

    #[test]
    fn validate_fling_non_finite_argument_is_rejected() {
        let template = [10.0_f64, -10.0, 5.0, 1.0, 3.0];
        let names = ["pan_x", "pan_y", "bearing", "zoom", "pitch"];
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for i in 0..template.len() {
                let mut args = template;
                args[i] = bad;
                let err = validate_fling(args[0], args[1], args[2], args[3], args[4]).unwrap_err();
                assert_eq!(err, format!("map_fling: non-finite {}", names[i]));
            }
        }
    }

    #[test]
    fn validate_fling_zero_is_accepted_as_the_no_fling_sentinel() {
        let v = validate_fling(0.0, 0.0, 0.0, 0.0, 0.0).unwrap();
        assert_eq!(
            v,
            FlingVelocities {
                pan: DVec2::ZERO,
                bearing: 0.0,
                zoom: 0.0,
                pitch: 0.0,
            }
        );
    }

    #[test]
    fn validate_fling_converts_bearing_and_pitch_degrees_to_radians() {
        let v = validate_fling(100.0, -50.0, 90.0, 2.0, 45.0).unwrap();
        assert_eq!(v.pan, DVec2::new(100.0, -50.0));
        assert!((v.bearing - 90.0_f64.to_radians()).abs() < 1e-12);
        assert_eq!(v.zoom, 2.0);
        assert!((v.pitch - 45.0_f64.to_radians()).abs() < 1e-12);
    }

    fn fling_test_engine() -> MapEngine {
        crate::test_engine(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 16.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            Viewport::new(1000.0, 800.0),
        )
    }

    #[test]
    fn fling_starts_a_pan_motion_with_no_touch_involved() {
        let mut e = fling_test_engine();
        let pan_speed = Inertia::PAN_START_THRESHOLD_PX_S * 3.0;

        let status = unsafe { map_fling(&mut e, pan_speed, 0.0, 0.0, 0.0, 0.0) };
        assert_eq!(status, MapStatus::Ok as i32);

        let before = e.camera.pose().centre;
        let active = e.inertia.tick(&mut e.camera, 0.02);
        assert!(
            active,
            "expected a pan fling to start with no touch involved"
        );
        assert_ne!(e.camera.pose().centre, before);
    }

    /// The FFI's own pivot choice, not `Inertia`'s -- a fling rotating about
    /// the viewport's geometric centre must leave the world point under that
    /// centre fixed, same guarantee `rotate_pivot_world_point_stays_fixed_
    /// through_fling` checks for a gesture-released fling.
    #[test]
    fn fling_pivot_is_the_viewport_geometric_centre() {
        let mut e = fling_test_engine();
        let pivot = e.camera.viewport().size / 2.0;
        let anchor_world = e.camera.screen_to_world(pivot.x, pivot.y);

        let bearing_rate_deg_s = Inertia::ROTATE_START_THRESHOLD.to_degrees() * 3.0;
        let status = unsafe { map_fling(&mut e, 0.0, 0.0, bearing_rate_deg_s, 0.0, 0.0) };
        assert_eq!(status, MapStatus::Ok as i32);

        let mut iterations = 0;
        while e.inertia.tick(&mut e.camera, 0.02) {
            let world = e.camera.screen_to_world(pivot.x, pivot.y);
            assert!(
                (world - anchor_world).length() < 1e-7,
                "pivot world point moved: {anchor_world:?} -> {world:?}"
            );
            iterations += 1;
            assert!(iterations < 10_000, "fling never stopped");
        }
    }

    #[test]
    fn fling_is_rejected_while_a_touch_gesture_is_live() {
        let mut e = fling_test_engine();
        unsafe { crate::map_touch(&mut e, 1, 0, 100.0, 100.0, 0.0) };

        let status = unsafe { map_fling(&mut e, 500.0, 0.0, 0.0, 0.0, 0.0) };
        assert_eq!(status, MapStatus::InvalidArgument as i32);
        unsafe {
            let msg = CStr::from_ptr(error::map_last_error());
            assert_eq!(
                msg.to_str().unwrap(),
                "map_fling: fling during a live touch gesture"
            );
        }
    }

    #[test]
    fn fling_cancels_an_active_ease() {
        let mut e = fling_test_engine();
        let status =
            unsafe { map_set_camera(&mut e, f64::NAN, f64::NAN, 18.0, f64::NAN, f64::NAN, 1.0) };
        assert_eq!(status, MapStatus::Ok as i32);
        assert!(
            e.animator.tick(&mut e.camera, 0.01),
            "ease should be active before the fling"
        );

        let zoom_rate = Inertia::ZOOM_START_THRESHOLD * 3.0;
        let status = unsafe { map_fling(&mut e, 0.0, 0.0, 0.0, zoom_rate, 0.0) };
        assert_eq!(status, MapStatus::Ok as i32);

        assert!(
            !e.animator.tick(&mut e.camera, 0.01),
            "fling must cancel the active ease"
        );
    }
}
