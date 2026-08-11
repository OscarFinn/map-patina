//! Android surface plumbing and JNI entry points.
//!
//! Symbol names are JNI's mangling of `com.patina.map.MapJni`'s native
//! methods: renaming that Kotlin class or package breaks the binding at first
//! call (`UnsatisfiedLinkError`), and underscores anywhere in it would change
//! the mangling — keep both underscore-free and in sync with these symbols.

use jni::sys::{jdouble, jint, jlong};
use jni::{JNIEnv, objects::JObject};
use map_core::camera::Camera;
use map_core::ease::CameraAnimator;
use map_core::inertia::Inertia;
use map_core::{
    camera::{Pose, Viewport},
    render::Engine,
};
use ndk::native_window::NativeWindow;
use raw_window_handle::{
    AndroidDisplayHandle, AndroidNdkWindowHandle, RawDisplayHandle, RawWindowHandle,
};
use std::ffi::c_void;
use std::ptr::NonNull;
use wgpu::SurfaceTargetUnsafe;

use crate::{MapEngine, error};

// Start zoom until the app supplies a pose; matches the desktop harness.
const INITIAL_ZOOM: f64 = 14.5;

/// Builds an `Engine` targeting a raw `ANativeWindow*` via wgpu's unsafe
/// raw-handle path. Caller guarantees the window outlives the returned engine.
fn engine_from_native_window_ptr(window_ptr: NonNull<c_void>, width: u32, height: u32) -> Engine {
    let raw_window_handle = RawWindowHandle::AndroidNdk(AndroidNdkWindowHandle::new(window_ptr));
    let raw_display_handle = RawDisplayHandle::Android(AndroidDisplayHandle::new());

    let target = SurfaceTargetUnsafe::RawHandle {
        raw_display_handle: Some(raw_display_handle),
        raw_window_handle,
    };

    pollster::block_on(unsafe { Engine::new_from_raw(target, width, height) })
}

/// JNI entry point building the engine for a Kotlin-held `Surface`.
/// Acquires its own `ANativeWindow` reference from the surface — stored on
/// `MapEngine` so its `Drop` (via `nativeDestroy`) releases it at the right
/// moment. Returns the boxed engine as a `jlong` handle; 0 on any failure,
/// with detail in `map_last_error`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_patina_map_MapJni_nativeInit<'local>(
    env: JNIEnv<'local>,
    _this: JObject<'local>,
    surface: JObject<'local>,
    width: jint,
    height: jint,
    dpr: jdouble,
) -> jlong {
    error::ffi_guard_or(0, || {
        crate::init_logging();

        // Safety: `env` is the live JNIEnv the JNI runtime handed this call, and
        // `surface` is a real `android.view.Surface` for the duration of the call.
        let native_window =
            unsafe { NativeWindow::from_surface(env.get_native_interface(), surface.as_raw()) };

        let Some(native_window) = native_window else {
            error::MapStatus::NullPointer
                .fail("nativeInit: ANativeWindow_fromSurface returned null");
            return 0;
        };

        let window_ptr: NonNull<c_void> = native_window.ptr().cast();

        let engine = engine_from_native_window_ptr(window_ptr, width as u32, height as u32);

        let pose = Pose {
            centre: engine.anchor(),
            zoom: INITIAL_ZOOM,
            bearing: 0.0,
            pitch: 0.0,
        };
        let viewport = Viewport::new(width as f64 / dpr, height as f64 / dpr);
        let camera = Camera::new(pose, viewport);

        let map_engine = Box::new(MapEngine {
            engine,
            camera,
            last_pose: None,
            last_pose_change: std::time::Instant::now(),
            inertia: Inertia::new(),
            animator: CameraAnimator::new(),
            touch: map_core::input::TouchController::new(),
            hull_metre_factors: Vec::new(),
            last_tick: None,
            clock_zero: std::time::Instant::now(),
            dpr,
            perf_logging: false,
            last_render_at: None,
            native_window,
        });
        Box::into_raw(map_engine) as jlong
    })
}

/// JNI wrapper for Kotlin's resize callback: thin delegation to `map_resize`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_patina_map_MapJni_nativeResize<'local>(
    _env: JNIEnv<'local>,
    _this: JObject<'local>,
    engine_ptr: jlong,
    width: jint,
    height: jint,
    dpr: jdouble,
) {
    let _ = unsafe {
        crate::map_resize(
            engine_ptr as *mut MapEngine,
            width as u32,
            height as u32,
            dpr,
        )
    };
}

/// JNI wrapper for Kotlin's teardown: thin delegation to `map_destroy`.
/// Kotlin must stop rendering before this — the surface dies with the engine.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_patina_map_MapJni_nativeDestroy<'local>(
    _env: JNIEnv<'local>,
    _this: JObject<'local>,
    engine_ptr: jlong,
) {
    unsafe { crate::map_destroy(engine_ptr as *mut MapEngine) };
}
