//! C ABI surface for the Flutter map renderer. Hand-rolled, `dart:ffi` friendly:
//! opaque pointer + plain scalar args only, no structs crossing the boundary.
//! Translation only — all engine logic lives in `map-core`.

mod camera;
mod error;
mod hulls;
mod location;
mod patina;
mod perf;
mod shapes;
mod style;

#[cfg(target_os = "android")]
mod android;
#[cfg(target_os = "ios")]
mod ios;

use std::time::{Duration, Instant};

use core::ffi::c_char;

use glam::DVec2;

use map_core::camera::{Camera, Pose, Viewport, lng_lat_to_world, world_to_lng_lat};
use map_core::ease::CameraAnimator;
use map_core::inertia::Inertia;
use map_core::input::TouchController;
use map_core::render::{Activity, Engine};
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
    animator: CameraAnimator,
    touch: TouchController,
    // Frame clock, driving fling and ease advance. Touch events carry their
    // own timestamps from the platform; the two clocks are never compared.
    last_tick: Option<Instant>,
    dpr: f64,
    // `PATINA_PERF` instrumentation toggle (`map_set_perf_logging`, default
    // off) and this engine's previous `map_render` entry time, for the
    // render_interval line — `None` until the first render.
    perf_logging: bool,
    last_render_at: Option<Instant>,
    // Whether the one-time `gpu_ts_support` line went out. Written on the
    // first logged frame, once the sink path is guaranteed set.
    gpu_ts_support_logged: bool,
    // Render-call index carried in every per-frame perf record. Stepped only
    // while logging is on, in lockstep with `GpuTiming`'s own counter, so
    // `frame_lag` subtracts cleanly.
    frame_counter: u64,
    // Previous frame's camera snapshot — the did-anything-move input to
    // `render_and_notify`'s keep-ticking result. `None` until the first frame.
    last_pose: Option<(Pose, Viewport)>,
    // When `last_pose` last changed; creation time until then.
    last_pose_change: Instant,
    #[cfg(target_os = "android")]
    native_window: ndk::native_window::NativeWindow,
    // iOS external-texture route only: the callback
    // `map_render` invokes after a successful offscreen render, with the
    // buffer index just rendered, plus the opaque context Swift's
    // `Unmanaged` recovers `self` from. `None`/null until
    // `map_set_frame_ready_callback` is called.
    #[cfg(target_os = "ios")]
    frame_ready_cb: Option<extern "C" fn(*mut std::ffi::c_void, i32)>,
    #[cfg(target_os = "ios")]
    frame_ready_ctx: *mut std::ffi::c_void,
}

impl MapEngine {
    // Outlasts input-event gaps during continuous pan
    const POSE_IDLE_GRACE: Duration = Duration::from_millis(100);

    /// Ticks the harness clock/inertia/animator, then renders one frame —
    /// the offscreen route (iOS external-texture) or the surface route,
    /// whichever this engine was built for — and, on the offscreen route,
    /// fires the registered frame-ready callback with the rendered buffer
    /// index. Returns `map_render`'s tri-state status: pose still active
    /// (flinging, easing, or within `POSE_IDLE_GRACE`), pose stable but
    /// tiles still loading, or idle.
    fn render_and_notify(&mut self) -> i32 {
        let now = Instant::now();
        let dt = self
            .last_tick
            .map_or(0.0, |last| now.duration_since(last).as_secs_f64());
        self.last_tick = Some(now);

        let flinging = self.inertia.tick(&mut self.camera, dt);
        let animating = self.animator.tick(&mut self.camera, dt);

        let current = (self.camera.pose(), self.camera.viewport());
        let pose_changed = self.last_pose != Some(current);
        if pose_changed {
            self.last_pose_change = now;
        }
        self.last_pose = Some(current);

        if self.engine.is_offscreen() {
            if let Some(index) = self.engine.render_offscreen(&self.camera) {
                self.notify_frame_ready(index);
            }
        } else {
            self.engine.render(&self.camera);
        }

        let pose_active =
            flinging || animating || now - self.last_pose_change < Self::POSE_IDLE_GRACE;
        let loading = matches!(self.engine.content_activity(), Activity::Loading);
        let status = render_status(pose_active, loading);
        // Sleep stops the clock: the next wake's dt must not include the gap.
        if status == 0 {
            self.last_tick = None
        }
        status
    }

    #[cfg(target_os = "ios")]
    fn notify_frame_ready(&self, index: usize) {
        if let Some(cb) = self.frame_ready_cb {
            cb(self.frame_ready_ctx, index as i32);
        }
    }
    #[cfg(not(target_os = "ios"))]
    fn notify_frame_ready(&self, _index: usize) {}
}

/// The optional `"strength_us"`/`"hull_us"` tail of `gpu_pass_stages` —
/// renders as nothing where the device can't measure the split.
struct InsidePassSplit(Option<u64>, Option<u64>);

impl std::fmt::Display for InsidePassSplit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match (self.0, self.1) {
            (Some(strength), Some(hull)) => {
                write!(f, r#","strength_us":{strength},"hull_us":{hull}"#)
            }
            _ => Ok(()),
        }
    }
}

/// The optional `"shape_us"` field of `gpu_pass_stages` — absent on a frame
/// whose shape pass drew nothing and so wrote no end timestamp.
struct ShapePassUs(Option<u64>);

impl std::fmt::Display for ShapePassUs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(shape) => write!(f, r#","shape_us":{shape}"#),
            None => Ok(()),
        }
    }
}

/// The frame a `gpu_pass_stages` line reports: `frame_lag` frames back from
/// this call's counter value.
fn gpu_pass_measured_frame(current: u64, frame_lag: u32) -> u64 {
    current.saturating_sub(u64::from(frame_lag))
}

/// Maps this tick's pose-activity and content-loading state to `map_render`'s
/// tri-state status. Pose activity wins over loading: a moving pose is
/// status 1 even while tiles load.
fn render_status(pose_active: bool, loading: bool) -> i32 {
    if pose_active {
        1
    } else if loading {
        2
    } else {
        0
    }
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

/// Renders one frame with the current camera pose, after ticking any active
/// inertia fling forward by the harness clock's elapsed dt.
/// Returns a tri-state status: 1 = pose active (a fling still decaying, or
/// the camera moved within the pose-stillness grace), 2 = pose stable but
/// tiles still loading, 0 = idle (pose stable and content settled) — the
/// Dart ticker stops only on 0, consulting `map_next_wake_ms` for a
/// scheduled resume — or a negative status code on failure.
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

        let start = Instant::now();

        // Read before stepping so every line below carries the value
        // `GpuTiming` assigned this call; stepped only while logging is on.
        let frame = e.frame_counter;
        if e.perf_logging {
            e.frame_counter += 1;
        }

        // metric=render_interval: wall time since this engine's *previous*
        // map_render entry — the dropped-frame signal during a continuous
        // pan. Updated unconditionally even when quiet, so re-enabling
        // logging mid-session never reports a bogus interval spanning the
        // quiet period.
        if e.perf_logging
            && let Some(last) = e.last_render_at
        {
            perf::perf_line(format_args!(
                r#"{{"metric":"render_interval","frame":{},"interval_us":{},"clock":"rust_instant"}}"#,
                frame,
                last.elapsed().as_micros()
            ));
        }
        e.last_render_at = Some(start);

        let result = e.render_and_notify();

        // metric=frame_stages: this frame's stage breakdown from the
        // engine's own render path (`map_core::render::FrameTimings`) --
        // what a 100ms+ raster spike with no marker events needs to
        // attribute to a cause. One line, not one per stage like the hull
        // build/bake metrics below: those fire only on a `set_hulls`/
        // `set_hull_styles` call, this fires every frame, and a flush per
        // stage per frame would be the kind of IO the module doc warns
        // against -- enough of it to skew the very spike being measured.
        if e.perf_logging {
            let t = e.engine.last_frame_timings();
            perf::perf_line(format_args!(
                r#"{{"metric":"frame_stages","frame":{},"prepare_us":{},"tile_upload_us":{},"tile_upload_n":{},"strength_us":{},"hull_us":{},"basemap_us":{},"shape_us":{},"surface_acquire_us":{},"submit_present_us":{},"clock":"rust_instant"}}"#,
                frame,
                t.prepare_frame.as_micros(),
                t.tile_upload.as_micros(),
                t.tile_upload_count,
                t.strength_pass.as_micros(),
                t.hull_pass.as_micros(),
                t.basemap_pass.as_micros(),
                t.shape_pass.as_micros(),
                t.surface_acquire.as_micros(),
                t.submit_and_present.as_micros(),
            ));
        }

        // One-time support line: what this run's numbers could contain.
        if e.perf_logging && !e.gpu_ts_support_logged {
            e.gpu_ts_support_logged = true;
            let support = e.engine.gpu_timestamp_support();
            perf::perf_line(format_args!(
                r#"{{"metric":"gpu_ts_support","frame":{},"backend":"{}","timestamps":{},"inside_passes":{}}}"#,
                frame, support.backend, support.timestamps as u8, support.inside_passes as u8,
            ));
        }

        // metric=gpu_pass_stages: the same two passes as frame_stages, timed
        // by the GPU itself rather than by the CPU around the encode -- the
        // one measurement that can say whether a heavy frame's
        // submit_present wait was real GPU work. Absent on most frames: a
        // result only exists once the GPU has finished the frame that wrote
        // it, so each line names the frame it describes both ways: `frame`
        // (this call's counter minus `frame_lag`) for a direct join against
        // the per-frame records above, and `frame_lag` itself alongside it.
        if e.perf_logging
            && let Some(gpu) = e.engine.last_gpu_pass_timings()
        {
            perf::perf_line(format_args!(
                r#"{{"metric":"gpu_pass_stages","frame":{},"frame_lag":{},"strength_hull_us":{},"basemap_us":{},"frame_total_us":{}{}{},"clock":"gpu_ts"}}"#,
                gpu_pass_measured_frame(frame, gpu.frame_lag),
                gpu.frame_lag,
                gpu.strength_hull_us,
                gpu.basemap_us,
                gpu.frame_total_us,
                ShapePassUs(gpu.shape_us),
                InsidePassSplit(gpu.strength_us, gpu.hull_us),
            ));
        }

        // metric=map_render: entry -> return (tick + render/render_offscreen
        // dispatch + frame-ready notify).
        if e.perf_logging {
            perf::perf_line(format_args!(
                r#"{{"metric":"map_render","frame":{},"dur_us":{},"clock":"rust_instant"}}"#,
                frame,
                start.elapsed().as_micros()
            ));
        }

        result
    })
}

/// Milliseconds until the earliest pending tile-retry backoff expires, or -1
/// when nothing is scheduled (sleep until input). Meaningful right after
/// `map_render` returns 0 — the caller sets a one-shot timer to resume ticking.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_next_wake_ms(engine: *mut MapEngine) -> i64 {
    error::ffi_guard_or(-1, || {
        let Some(e) = (unsafe { engine.as_ref() }) else {
            error::MapStatus::NullPointer.fail("map_next_wake_ms: null engine pointer");
            return -1;
        };
        match e.engine.content_activity() {
            Activity::RetryAt(t) => t.saturating_duration_since(Instant::now()).as_millis() as i64,
            _ => -1,
        }
    })
}

/// Forwards one touch event (logical px) to the gesture controller.
/// Phases: 0=down 1=move 2=up 3=cancel; up/cancel ignore x/y. `t` is the
/// event's own time in seconds -- origin arbitrary, only gaps mean anything,
/// never compared with the frame clock. Non-finite x/y/t or a bad phase ->
/// InvalidArgument. x/y are logical px straight to the camera -- no dpr math
/// (locked). Phase 0 cancels any active ease -- touch wins over drivers.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_touch(
    engine: *mut MapEngine,
    id: i64,
    phase: i32,
    x: f64,
    y: f64,
    t: f64,
) -> i32 {
    error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return error::MapStatus::NullPointer.fail("map_touch: null engine pointer");
        };

        if !(0..=3).contains(&phase) {
            let msg = format!("map_touch: invalid phase {phase}");
            return MapStatus::InvalidArgument.fail(&msg);
        }

        if !x.is_finite() || !y.is_finite() || !t.is_finite() {
            return MapStatus::InvalidArgument.fail("map_touch: non-finite x/y/t");
        }

        let pos = DVec2::new(x, y);

        match phase {
            0 => {
                // Touch wins: a finger going down cancels any active ease.
                e.animator.cancel_all();
                e.touch
                    .touch_down(id, pos, t, &mut e.camera, &mut e.inertia);
            }
            1 => e
                .touch
                .touch_move(id, pos, t, &mut e.camera, &mut e.inertia),
            2 => e.touch.touch_up(id, t, &mut e.camera, &mut e.inertia),
            _ => e.touch.touch_cancel(id, t, &mut e.camera, &mut e.inertia),
        }

        MapStatus::Ok as i32
    })
}

/// Rebuilds a viewport for a new surface size, carrying `current`'s insets
/// forward. Resize is a surface-size change only; insets are the app's own
/// panel interpretation of that surface and must survive it unchanged.
fn resized_viewport(current: Viewport, width: u32, height: u32, dpr: f64) -> Viewport {
    let mut viewport = Viewport::new(width as f64 / dpr, height as f64 / dpr);
    viewport.insets = current.insets;
    viewport
}

/// Reconfigures the render surface and camera viewport for a new size, e.g.
/// rotation or fold/unfold. `width`/`height` are physical px; `dpr` refreshes
/// the stored ratio because a fold can change panel density without teardown.
/// Preserves the camera's current insets across the resize.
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
            .set_viewport(resized_viewport(e.camera.viewport(), width, height, dpr));
        e.dpr = dpr;
        error::MapStatus::Ok as i32
    })
}

#[cfg(target_os = "android")]
static LOG_INIT: std::sync::Once = std::sync::Once::new();

/// Installs the logcat backend for the log facade.
/// Once-guarded: nativeInit runs again on surface recreate.
/// Foreign crates capped at warn: wgpu/naga at debug flood the console.
#[cfg(target_os = "android")]
fn init_logging() {
    LOG_INIT.call_once(|| {
        android_logger::init_once(
            android_logger::Config::default()
                .with_max_level(log::LevelFilter::Debug)
                .with_filter(
                    android_logger::FilterBuilder::new()
                        .parse("warn,map_core=debug,map_ffi=debug")
                        .build(),
                ),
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

        let dir = match unsafe { error::c_str_arg(cache_dir, "map_set_tile_source", "cache_dir") } {
            Ok(s) => s,
            Err(status) => return status,
        };
        let key = match unsafe { error::c_str_arg(api_key, "map_set_tile_source", "api_key") } {
            Ok(s) => s,
            Err(status) => return status,
        };

        if dir.is_empty() {
            return error::MapStatus::InvalidArgument.fail("map_set_tile_source: empty cache_dir");
        }

        e.engine
            .set_tile_source(Box::new(HttpTileSource::new(dir, key.to_owned())));

        MapStatus::Ok as i32
    })
}

/// Toggles per-frame `PATINA_PERF` instrumentation for `engine` (default
/// off): gates `map_render`'s
/// `render_interval`/`frame_stages`/`gpu_ts_support`/`gpu_pass_stages`/
/// `map_render` lines, and `map_set_hulls`/`map_set_hull_styles`'s own
/// build-timing lines
/// (`metric=hull_fill_build`/`hull_debug_build`/`hull_style_bake`). Also
/// switches the engine's GPU timestamp recording, so an off engine encodes
/// its passes exactly as it would with no instrumentation compiled in.
/// `enabled` is a C bool: 0 = off, nonzero = on.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_set_perf_logging(engine: *mut MapEngine, enabled: i32) -> i32 {
    error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return error::MapStatus::NullPointer.fail("map_set_perf_logging: null engine pointer");
        };
        e.perf_logging = enabled != 0;
        e.engine.set_gpu_timing(e.perf_logging);
        MapStatus::Ok as i32
    })
}

/// Redirects every per-frame `PATINA_PERF` line into the file at `path`,
/// truncating it — file-only output, one file per run (never console; see
/// `perf`'s module doc). The sink is process-global,
/// not per-`engine`; `engine` is validated only, for the usual null-pointer
/// convention.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`. `path` is borrow-for-call: a valid,
/// zero-terminated C string for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_set_perf_log_path(engine: *mut MapEngine, path: *const c_char) -> i32 {
    error::ffi_guard(|| {
        let Some(_e) = (unsafe { engine.as_mut() }) else {
            return error::MapStatus::NullPointer
                .fail("map_set_perf_log_path: null engine pointer");
        };

        let path = match unsafe { error::c_str_arg(path, "map_set_perf_log_path", "path") } {
            Ok(s) => s,
            Err(status) => return status,
        };

        match perf::set_perf_log_path(path) {
            Ok(()) => MapStatus::Ok as i32,
            Err(err) => {
                let msg = format!("map_set_perf_log_path: creating {path} failed: {err}");
                MapStatus::InvalidArgument.fail(&msg)
            }
        }
    })
}

/// Batch-projects lng/lat pairs to screen positions (logical px) at the
/// camera's current pose, for a Flutter marker overlay.
///
/// `lng_lat` and `out` are each `2*count` contiguous f64s, flat pairs:
/// `[lng0, lat0, lng1, lat1, ...]` in, `[x0, y0, x1, y1, ...]` out. Output is
/// logical px -- no dpr math, the camera is already logical-native. A point
/// behind the camera (`world_to_screen` returning `None`, reachable at high
/// pitch) writes `(f64::NAN, f64::NAN)` for that pair.
///
/// Per-element coordinate validation is deliberately skipped (hot path: a
/// NaN lng/lat propagates through to a NaN world point to a `None`
/// projection, i.e. NaN out, on its own).
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`. `lng_lat` must be non-null and readable
/// for `2*count` f64s; `out` must be non-null and writable for `2*count`
/// f64s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_project_points(
    engine: *mut MapEngine,
    lng_lat: *const f64,
    count: i32,
    out: *mut f64,
) -> i32 {
    error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return error::MapStatus::NullPointer.fail("map_project_points: null engine pointer");
        };

        if lng_lat.is_null() {
            return MapStatus::InvalidArgument.fail("map_project_points: null lng_lat pointer");
        }
        if out.is_null() {
            return MapStatus::InvalidArgument.fail("map_project_points: null out pointer");
        }
        if count < 0 {
            return MapStatus::InvalidArgument.fail("map_project_points: negative count");
        }
        if count == 0 {
            return MapStatus::Ok as i32;
        }

        let count = count as usize;
        // Safety: the caller contract in `# Safety` guarantees `2*count`
        // contiguous, valid f64s behind each pointer.
        let lng_lat_in = unsafe { std::slice::from_raw_parts(lng_lat, count * 2) };
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out, count * 2) };

        for i in 0..count {
            let world = lng_lat_to_world(lng_lat_in[i * 2], lng_lat_in[i * 2 + 1]);
            match e.camera.world_to_screen(world) {
                Some(p) => {
                    out_slice[i * 2] = p.x;
                    out_slice[i * 2 + 1] = p.y;
                }
                None => {
                    out_slice[i * 2] = f64::NAN;
                    out_slice[i * 2 + 1] = f64::NAN;
                }
            }
        }

        MapStatus::Ok as i32
    })
}

/// Batch-unprojects screen positions (logical px) to lng/lat pairs on the
/// ground plane at the camera's current pose: view-quad corner pairs,
/// tap-to-ground for the tap grammar, pin placement commit.
///
/// `screen_xy` and `lng_lat_out` are each `2*count` contiguous f64s, flat
/// pairs: `[x0, y0, x1, y1, ...]` in, `[lng0, lat0, ...]` out, degrees. Every
/// ray hits the ground plane by construction (pitch/FOV clamp keeps all rays
/// under grazing), but goes through `Camera::screen_to_world_capped` so a
/// near-horizon corner ray still can't unproject arbitrarily far.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`. `screen_xy` must be non-null and
/// readable for `2*count` f64s; `lng_lat_out` must be non-null and writable
/// for `2*count` f64s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_unproject_points(
    engine: *mut MapEngine,
    screen_xy: *const f64,
    count: usize,
    lng_lat_out: *mut f64,
) -> i32 {
    error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return error::MapStatus::NullPointer.fail("map_unproject_points: null engine pointer");
        };

        if screen_xy.is_null() {
            return MapStatus::InvalidArgument.fail("map_unproject_points: null screen_xy pointer");
        }
        if lng_lat_out.is_null() {
            return MapStatus::InvalidArgument
                .fail("map_unproject_points: null lng_lat_out pointer");
        }
        if count == 0 {
            return MapStatus::Ok as i32;
        }

        // Safety: the caller contract in `# Safety` guarantees `2*count`
        // contiguous, valid f64s behind each pointer.
        let screen_in = unsafe { std::slice::from_raw_parts(screen_xy, count * 2) };
        let out_slice = unsafe { std::slice::from_raw_parts_mut(lng_lat_out, count * 2) };

        for i in 0..count {
            let world = e
                .camera
                .screen_to_world_capped(screen_in[i * 2], screen_in[i * 2 + 1]);
            let (lng, lat) = world_to_lng_lat(world);
            out_slice[i * 2] = lng;
            out_slice[i * 2 + 1] = lat;
        }

        MapStatus::Ok as i32
    })
}

/// A real (offscreen) `MapEngine` at `pose`/`viewport`, host-buildable since
/// neither the Android nor iOS cfg-gated fields exist on this test target —
/// lets entry points be exercised end to end rather than only through their
/// pure helpers. Never pass one to `map_destroy`: it isn't heap-allocated.
#[cfg(test)]
pub(crate) fn test_engine(pose: Pose, viewport: Viewport) -> MapEngine {
    MapEngine {
        engine: pollster::block_on(Engine::new_offscreen(64, 64)),
        camera: Camera::new(pose, viewport),
        inertia: Inertia::new(),
        animator: CameraAnimator::new(),
        touch: TouchController::new(),
        last_tick: None,
        dpr: 1.0,
        perf_logging: false,
        last_render_at: None,
        gpu_ts_support_logged: false,
        frame_counter: 0,
        last_pose: None,
        last_pose_change: Instant::now(),
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

    use map_core::camera::Insets;

    use super::*;

    #[test]
    fn destroy_null_is_a_no_op() {
        unsafe { map_destroy(std::ptr::null_mut()) };
    }

    #[test]
    fn render_status_active_pose_ignores_loading() {
        assert_eq!(render_status(true, true), 1);
        assert_eq!(render_status(true, false), 1);
    }

    #[test]
    fn render_status_stable_pose_still_loading_is_two() {
        assert_eq!(render_status(false, true), 2);
    }

    #[test]
    fn render_status_stable_pose_not_loading_is_idle() {
        assert_eq!(render_status(false, false), 0);
    }

    #[test]
    fn resized_viewport_preserves_current_insets() {
        let insets = Insets {
            top: 100.0,
            right: 40.0,
            bottom: 20.0,
            left: 200.0,
        };
        let current = Viewport {
            size: DVec2::new(500.0, 400.0),
            insets,
            dpr: 1.0,
        };

        let resized = resized_viewport(current, 2000, 1600, 2.0);

        assert_eq!(resized.insets, insets);
        assert_eq!(resized.size, DVec2::new(1000.0, 800.0));
    }

    #[test]
    fn resized_viewport_zero_insets_matches_viewport_new() {
        let current = Viewport::new(500.0, 400.0);
        let resized = resized_viewport(current, 2000, 1600, 2.0);
        assert_eq!(resized, Viewport::new(1000.0, 800.0));
    }

    #[test]
    fn touch_null_engine_fails() {
        let status = unsafe { map_touch(std::ptr::null_mut(), 1, 0, 0.0, 0.0, 0.0) };
        assert_eq!(status, error::MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(error::map_last_error());
            assert_eq!(msg.to_str().unwrap(), "map_touch: null engine pointer");
        }
    }

    /// A garbage timestamp would poison every velocity derived from it.
    #[test]
    fn touch_non_finite_time_fails() {
        let mut e = test_engine(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 16.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            Viewport::new(400.0, 800.0),
        );

        let status = unsafe { map_touch(&mut e, 1, 0, 10.0, 20.0, f64::NAN) };

        assert_eq!(status, MapStatus::InvalidArgument as i32);
        unsafe {
            let msg = CStr::from_ptr(error::map_last_error());
            assert_eq!(msg.to_str().unwrap(), "map_touch: non-finite x/y/t");
        }
    }

    #[test]
    fn project_points_null_engine_fails() {
        let lng_lat = [0.0_f64, 0.0];
        let mut out = [0.0_f64; 2];
        let status = unsafe {
            map_project_points(std::ptr::null_mut(), lng_lat.as_ptr(), 1, out.as_mut_ptr())
        };
        assert_eq!(status, error::MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(error::map_last_error());
            assert_eq!(
                msg.to_str().unwrap(),
                "map_project_points: null engine pointer"
            );
        }
    }

    #[test]
    fn unproject_points_null_engine_fails() {
        let screen_xy = [0.0_f64, 0.0];
        let mut out = [0.0_f64; 2];
        let status = unsafe {
            map_unproject_points(
                std::ptr::null_mut(),
                screen_xy.as_ptr(),
                1,
                out.as_mut_ptr(),
            )
        };
        assert_eq!(status, error::MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(error::map_last_error());
            assert_eq!(
                msg.to_str().unwrap(),
                "map_unproject_points: null engine pointer"
            );
        }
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

    #[test]
    fn set_perf_logging_null_engine_fails() {
        let status = unsafe { map_set_perf_logging(std::ptr::null_mut(), 1) };
        assert_eq!(status, error::MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(error::map_last_error());
            assert_eq!(
                msg.to_str().unwrap(),
                "map_set_perf_logging: null engine pointer"
            );
        }
    }

    /// The `metric=gpu_pass_stages` line as `map_render` writes it (`frame`
    /// already resolved to the measured index), so the optional-field
    /// formatting is checked without a device.
    fn gpu_pass_stages_line(frame: u64, gpu: map_core::render::GpuPassTimings) -> String {
        format!(
            r#"{{"metric":"gpu_pass_stages","frame":{},"frame_lag":{},"strength_hull_us":{},"basemap_us":{},"frame_total_us":{}{}{},"clock":"gpu_ts"}}"#,
            frame,
            gpu.frame_lag,
            gpu.strength_hull_us,
            gpu.basemap_us,
            gpu.frame_total_us,
            ShapePassUs(gpu.shape_us),
            InsidePassSplit(gpu.strength_us, gpu.hull_us),
        )
    }

    #[test]
    fn gpu_pass_stages_without_inside_passes_reports_the_combined_pass_only() {
        let line = gpu_pass_stages_line(
            40,
            map_core::render::GpuPassTimings {
                frame_lag: 2,
                strength_hull_us: 600,
                basemap_us: 2500,
                shape_us: None,
                frame_total_us: 3200,
                strength_us: None,
                hull_us: None,
            },
        );
        assert_eq!(
            line,
            r#"{"metric":"gpu_pass_stages","frame":40,"frame_lag":2,"strength_hull_us":600,"basemap_us":2500,"frame_total_us":3200,"clock":"gpu_ts"}"#
        );
    }

    #[test]
    fn gpu_pass_stages_adds_the_split_where_inside_passes_measured_it() {
        let line = gpu_pass_stages_line(
            41,
            map_core::render::GpuPassTimings {
                frame_lag: 1,
                strength_hull_us: 600,
                basemap_us: 2500,
                shape_us: Some(900),
                frame_total_us: 3200,
                strength_us: Some(400),
                hull_us: Some(200),
            },
        );
        assert_eq!(
            line,
            r#"{"metric":"gpu_pass_stages","frame":41,"frame_lag":1,"strength_hull_us":600,"basemap_us":2500,"frame_total_us":3200,"shape_us":900,"strength_us":400,"hull_us":200,"clock":"gpu_ts"}"#
        );
    }

    #[test]
    fn gpu_pass_stages_reports_the_shape_pass_only_on_a_frame_that_drew_one() {
        let timings = |shape_us| map_core::render::GpuPassTimings {
            frame_lag: 1,
            strength_hull_us: 600,
            basemap_us: 2500,
            shape_us,
            frame_total_us: 3200,
            strength_us: None,
            hull_us: None,
        };
        assert!(gpu_pass_stages_line(9, timings(Some(150))).contains(r#""shape_us":150"#));
        assert!(!gpu_pass_stages_line(9, timings(None)).contains("shape_us"));
    }

    #[test]
    fn a_half_present_split_is_left_off_rather_than_half_reported() {
        let split = format!("{}", InsidePassSplit(Some(400), None));
        assert_eq!(split, "");
    }

    #[test]
    fn gpu_pass_measured_frame_subtracts_the_lag_from_the_current_call() {
        assert_eq!(gpu_pass_measured_frame(42, 2), 40);
        assert_eq!(gpu_pass_measured_frame(1, 5), 0, "never negative");
    }

    #[test]
    fn set_perf_log_path_null_engine_fails() {
        let path = std::ffi::CString::new("perf.log").unwrap();
        let status = unsafe { map_set_perf_log_path(std::ptr::null_mut(), path.as_ptr()) };
        assert_eq!(status, error::MapStatus::NullPointer as i32);
        unsafe {
            let msg = CStr::from_ptr(error::map_last_error());
            assert_eq!(
                msg.to_str().unwrap(),
                "map_set_perf_log_path: null engine pointer"
            );
        }
    }

    /// Minimal recursive-descent JSON validator. This crate has no serde
    /// dependency by design (see `perf`'s module doc: every line is a
    /// hand-formatted `format!` string) so proving a line actually parses
    /// needs its own tiny grammar walk rather than borrowing one. Accepts
    /// the full JSON value grammar even though the perf sink only ever
    /// emits flat objects of strings/numbers/bools — a real parser is no
    /// more code than a shape hard-coded to today's lines, and doesn't need
    /// rewriting the next time a field's type changes.
    mod json_check {
        use std::iter::Peekable;
        use std::str::Chars;

        pub(super) fn is_json(input: &str) -> bool {
            let mut chars = input.trim().chars().peekable();
            parse_value(&mut chars) && chars.next().is_none()
        }

        fn skip_ws(chars: &mut Peekable<Chars<'_>>) {
            while matches!(chars.peek(), Some(c) if c.is_whitespace()) {
                chars.next();
            }
        }

        fn parse_value(chars: &mut Peekable<Chars<'_>>) -> bool {
            skip_ws(chars);
            match chars.peek() {
                Some('{') => parse_object(chars),
                Some('[') => parse_array(chars),
                Some('"') => parse_string(chars),
                Some('t') => parse_literal(chars, "true"),
                Some('f') => parse_literal(chars, "false"),
                Some('n') => parse_literal(chars, "null"),
                Some(c) if *c == '-' || c.is_ascii_digit() => parse_number(chars),
                _ => false,
            }
        }

        fn parse_object(chars: &mut Peekable<Chars<'_>>) -> bool {
            if chars.next() != Some('{') {
                return false;
            }
            skip_ws(chars);
            if chars.peek() == Some(&'}') {
                chars.next();
                return true;
            }
            loop {
                skip_ws(chars);
                if chars.peek() != Some(&'"') || !parse_string(chars) {
                    return false;
                }
                skip_ws(chars);
                if chars.next() != Some(':') {
                    return false;
                }
                if !parse_value(chars) {
                    return false;
                }
                skip_ws(chars);
                match chars.next() {
                    Some(',') => continue,
                    Some('}') => return true,
                    _ => return false,
                }
            }
        }

        fn parse_array(chars: &mut Peekable<Chars<'_>>) -> bool {
            if chars.next() != Some('[') {
                return false;
            }
            skip_ws(chars);
            if chars.peek() == Some(&']') {
                chars.next();
                return true;
            }
            loop {
                if !parse_value(chars) {
                    return false;
                }
                skip_ws(chars);
                match chars.next() {
                    Some(',') => continue,
                    Some(']') => return true,
                    _ => return false,
                }
            }
        }

        fn parse_string(chars: &mut Peekable<Chars<'_>>) -> bool {
            if chars.next() != Some('"') {
                return false;
            }
            loop {
                match chars.next() {
                    Some('"') => return true,
                    Some('\\') => {
                        if chars.next().is_none() {
                            return false;
                        }
                    }
                    Some(_) => {}
                    None => return false,
                }
            }
        }

        fn parse_literal(chars: &mut Peekable<Chars<'_>>, lit: &str) -> bool {
            lit.chars().all(|expected| chars.next() == Some(expected))
        }

        fn parse_number(chars: &mut Peekable<Chars<'_>>) -> bool {
            let mut any = false;
            if chars.peek() == Some(&'-') {
                chars.next();
            }
            while matches!(chars.peek(), Some(c) if c.is_ascii_digit()) {
                chars.next();
                any = true;
            }
            if !any {
                return false;
            }
            if chars.peek() == Some(&'.') {
                chars.next();
                let mut frac = false;
                while matches!(chars.peek(), Some(c) if c.is_ascii_digit()) {
                    chars.next();
                    frac = true;
                }
                if !frac {
                    return false;
                }
            }
            if matches!(chars.peek(), Some('e') | Some('E')) {
                chars.next();
                if matches!(chars.peek(), Some('+') | Some('-')) {
                    chars.next();
                }
                let mut exp = false;
                while matches!(chars.peek(), Some(c) if c.is_ascii_digit()) {
                    chars.next();
                    exp = true;
                }
                if !exp {
                    return false;
                }
            }
            true
        }

        #[test]
        fn accepts_a_flat_perf_line() {
            assert!(is_json(
                r#"{"metric":"map_render","frame":3,"dur_us":120,"clock":"rust_instant"}"#
            ));
        }

        #[test]
        fn rejects_the_old_key_value_format() {
            assert!(!is_json(
                "PATINA_PERF metric=map_render dur_us=120 clock=rust_instant"
            ));
        }

        #[test]
        fn rejects_a_dangling_comma() {
            assert!(!is_json(r#"{"metric":"map_render",}"#));
        }
    }

    #[test]
    fn the_shape_push_lines_are_json() {
        let stats = map_core::render::ShapePushStats {
            shapes: 2,
            fills_dropped: 1,
            strokes_dropped: 2,
            unstyled: 3,
            ..Default::default()
        };
        assert!(json_check::is_json(&shapes::shape_push_line(4, &stats)));
        let dropped = shapes::shape_push_dropped_line(4, &stats).expect("a cap bit");
        assert!(json_check::is_json(&dropped));
    }

    /// Drives a real engine through every perf emission site (render, hull
    /// build, hull style bake, shape push) with a real file sink, then parses every
    /// line the sink wrote back with `json_check` — jsonl has no wrapping
    /// array or line-to-line separator to get subtly wrong, so this is the
    /// one end-to-end check that the hand-formatted `format!` strings above
    /// actually produce valid JSON, not just a plausible-looking template.
    #[test]
    fn every_emitted_perf_line_parses_as_json() {
        let mut e = test_engine(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 10.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            Viewport::new(400.0, 800.0),
        );

        let path = std::env::temp_dir().join(format!(
            "map-ffi-perf-jsonl-test-{}.log",
            std::process::id()
        ));
        let c_path = std::ffi::CString::new(path.to_str().unwrap()).unwrap();

        unsafe {
            assert_eq!(map_set_perf_logging(&mut e, 1), error::MapStatus::Ok as i32);
            assert_eq!(
                map_set_perf_log_path(&mut e, c_path.as_ptr()),
                error::MapStatus::Ok as i32
            );
        }

        for _ in 0..3 {
            unsafe { map_render(&mut e) };
        }

        let boundaries = [0.0, 0.0, 0.001, 0.0, 0.001, 0.001, 0.0, 0.001];
        let point_counts = [4u32];
        let rings = [1.0f32];
        let brushes_m = [20.0f32];
        let aligns = [0u8];
        let spreads = [1.0f32];
        let fits = [0u8];
        let styles = [0u8];
        unsafe {
            hulls::map_set_hulls(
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
            );
        }
        let style_bytes = [0u8; 12];
        unsafe {
            hulls::map_set_hull_styles(&mut e, style_bytes.as_ptr(), 1);
        }

        let shape_bytes = shapes::perf_test_buffer();
        unsafe {
            shapes::map_set_shapes(&mut e, shape_bytes.as_ptr(), shape_bytes.len());
        }

        for _ in 0..3 {
            unsafe { map_render(&mut e) };
        }

        let contents = std::fs::read_to_string(&path).expect("perf log file exists");
        let _ = std::fs::remove_file(&path);

        let lines: Vec<&str> = contents.lines().filter(|l| !l.trim().is_empty()).collect();
        assert!(!lines.is_empty(), "expected at least one perf line");
        for line in lines {
            assert!(json_check::is_json(line), "not valid JSON: {line}");
            assert!(
                line.contains(r#""metric":""#),
                "line missing metric field: {line}"
            );
        }
    }
}
