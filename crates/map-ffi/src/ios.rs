//! iOS-only IOSurface import and external-texture route entry points.
//!
//! Mirrors `android.rs`'s role: owns the platform-specific engine
//! construction. Unlike Android there's no JNI hop — Swift's `MapTexture`
//! calls these C functions directly, so these `extern "C"` fns live here
//! (not JNI-wrapped) and are the actual crossing point.
//!
//! Swift owns a pool of `CVPixelBuffer`s (`IOSurface`-backed); each buffer's
//! `IOSurfaceRef` is imported into this engine's wgpu device as a render
//! target (`map_core::render::Engine::new_offscreen` +
//! `set_offscreen_targets`) via the chain verified against wgpu-hal 30:
//! `device.as_hal::<Metal>` -> `newTextureWithDescriptor:iosurface:plane:`
//! (plane 0, `RenderTarget` usage, `Shared` storage) ->
//! `wgpu_hal::metal::Device::texture_from_raw` ->
//! `wgpu::Device::create_texture_from_hal`.

use std::ffi::c_void;
use std::sync::Once;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSUInteger;
use objc2_io_surface::IOSurfaceRef;
use objc2_metal::{
    MTLDevice, MTLPixelFormat, MTLStorageMode, MTLTextureDescriptor, MTLTextureType,
    MTLTextureUsage,
};

use map_core::camera::{Camera, Pose, Viewport};
use map_core::ease::CameraAnimator;
use map_core::inertia::Inertia;
use map_core::input::TouchController;
use map_core::render::Engine;

use crate::MapEngine;
use crate::error::{self, MapStatus};

// Start zoom until the app supplies a pose; matches android.rs's placeholder
// (job-8-ffi-platform.md: camera control API is out of this job's scope).
const INITIAL_ZOOM: f64 = 14.5;

static LOG_INIT: Once = Once::new();

/// Installs a stderr logging backend for the log facade — no logcat
/// analogue on iOS; Xcode's console (or `simctl launch --console-pty`
/// headless) is the simplest thing that reaches a visible console.
/// Foreign crates capped at warn: wgpu/naga at debug flood the console.
fn init_logging() {
    LOG_INIT.call_once(|| {
        env_logger::Builder::new()
            .parse_filters("warn,map_core=debug,map_ffi=debug")
            .init();
    });
}

/// Clones the `MTLDevice` wgpu's `device` wraps, for the
/// `newTextureWithDescriptor:iosurface:plane:` call `import_iosurface`
/// needs directly — wgpu has no IOSurface-import API of its own.
///
/// Scoped internally so the `as_hal` guard is dropped before the caller
/// starts creating textures: the `Retained` handle is cloned out (cheap: an
/// Objective-C retain) to keep using it after the guard goes away.
///
/// Returns `None` (and logs) if `device` isn't backed by wgpu's Metal
/// backend.
fn metal_device(device: &wgpu::Device) -> Option<Retained<ProtocolObject<dyn MTLDevice>>> {
    let hal_device = (unsafe { device.as_hal::<wgpu::hal::api::Metal>() })?;
    Some(hal_device.raw_device().clone())
}

/// Wraps one IOSurface as an `MTLTexture` (BGRA8Unorm, shared storage —
/// required for IOSurface-backed textures) and imports it into `device` as
/// a `wgpu::Texture`.
///
/// # Safety
/// `surface_ptr` must be a valid, non-null `IOSurfaceRef` for the lifetime
/// of the returned `wgpu::Texture` (borrow-for-lifetime — see
/// `map_init_ios_texture`'s doc for the full ownership contract).
unsafe fn import_iosurface(
    device: &wgpu::Device,
    mtl_device: &ProtocolObject<dyn MTLDevice>,
    surface_ptr: *mut c_void,
    width: u32,
    height: u32,
) -> Option<wgpu::Texture> {
    if surface_ptr.is_null() {
        log::error!("import_iosurface: null IOSurface pointer");
        return None;
    }
    // Safety: caller guarantees `surface_ptr` is a valid IOSurfaceRef.
    let surface: &IOSurfaceRef = unsafe { &*surface_ptr.cast::<IOSurfaceRef>() };

    let descriptor = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::BGRA8Unorm,
            width as NSUInteger,
            height as NSUInteger,
            false,
        )
    };
    descriptor.setUsage(MTLTextureUsage::RenderTarget);
    // IOSurface-backed textures can't use Private storage — CPU (Flutter's
    // raster thread, via copyPixelBuffer) and GPU both need to see the same
    // backing memory.
    descriptor.setStorageMode(MTLStorageMode::Shared);

    let Some(mtl_texture) =
        mtl_device.newTextureWithDescriptor_iosurface_plane(&descriptor, surface, 0)
    else {
        log::error!("import_iosurface: newTextureWithDescriptor:iosurface:plane: returned nil");
        return None;
    };

    let copy_size = wgpu::hal::CopyExtent {
        width,
        height,
        depth: 1,
    };
    // Safety: `mtl_texture` was just created above to match `descriptor`
    // (format, dimensions, mip/array counts all agree with what's passed to
    // `create_texture_from_hal` below).
    let hal_texture = unsafe {
        wgpu::hal::metal::Device::texture_from_raw(
            mtl_texture,
            wgpu::TextureFormat::Bgra8Unorm,
            MTLTextureType::Type2D,
            1,
            1,
            copy_size,
            None,
        )
    };

    let texture_desc = wgpu::TextureDescriptor {
        label: Some("imported IOSurface"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    };
    // Safety: `hal_texture` was created from this same `device` (via its
    // `as_hal` handle) and matches `texture_desc` exactly, per
    // `create_texture_from_hal`'s contract. `UNINITIALIZED` is correct:
    // nothing has written to it yet, and every caller clears it (or
    // otherwise fully overwrites it) before any read.
    let texture = unsafe {
        device.create_texture_from_hal::<wgpu::hal::api::Metal>(
            hal_texture,
            &texture_desc,
            wgpu::TextureUses::UNINITIALIZED,
        )
    };
    Some(texture)
}

/// Imports `count` IOSurfaces into `engine`'s device, building the pool
/// `render_offscreen` round-robins over — shared by `map_init_ios_texture`
/// (fresh engine) and `map_set_ios_targets` (pool rebuild on resize).
///
/// # Safety
/// `iosurfaces` must be non-null and point to `count` valid `IOSurfaceRef`
/// pointers (Swift's `CVPixelBufferGetIOSurface` results) — see
/// `map_init_ios_texture`'s doc for the full ownership contract.
unsafe fn import_targets(
    engine: &mut Engine,
    iosurfaces: *const *mut c_void,
    count: usize,
    width: u32,
    height: u32,
) -> Result<(), &'static str> {
    // Safety: caller contract above guarantees `count` valid pointers.
    let surfaces = unsafe { std::slice::from_raw_parts(iosurfaces, count) };

    let Some(mtl_device) = metal_device(engine.device()) else {
        return Err("device.as_hal::<Metal> returned None");
    };

    let mut targets = Vec::with_capacity(count);
    for &surface_ptr in surfaces {
        // Safety: caller contract above covers each element of `surfaces`.
        let Some(texture) =
            (unsafe { import_iosurface(engine.device(), &mtl_device, surface_ptr, width, height) })
        else {
            return Err("failed to import an IOSurface");
        };
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        targets.push((texture, view));
    }
    engine.set_offscreen_targets(targets);
    Ok(())
}

/// Creates a `MapEngine` around `Engine::new_offscreen`, importing `count`
/// externally-owned IOSurfaces (Swift's `CVPixelBuffer` pool) as its render
/// targets — the iOS external-texture route (`frame-sync-research.md`'s
/// locked iOS design).
///
/// Returns 0 on failure, detail in `map_last_error`.
///
/// # Safety
/// `iosurfaces` must be non-null and point to `count` valid `IOSurfaceRef`
/// pointers (Swift's `CVPixelBufferGetIOSurface` results) — borrow-for-call
/// for the array itself. Each pointed-to `IOSurfaceRef` is borrow-for-
/// lifetime: it must outlive this engine (Swift's pool acquires/retains it
/// and lives for the app's lifetime — no early-teardown case here) until
/// replaced by a `map_set_ios_targets` call or the engine is destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_init_ios_texture(
    iosurfaces: *const *mut c_void,
    count: i32,
    width: u32,
    height: u32,
    dpr: f64,
) -> i64 {
    error::ffi_guard_or(0, || {
        init_logging();

        if iosurfaces.is_null() {
            error::MapStatus::InvalidArgument.fail("map_init_ios_texture: null iosurfaces pointer");
            return 0;
        }
        if count <= 0 {
            error::MapStatus::InvalidArgument.fail("map_init_ios_texture: count must be positive");
            return 0;
        }
        let count = count as usize;

        let mut engine = pollster::block_on(Engine::new_offscreen(width, height));

        // Safety: caller contract in `# Safety` guarantees `count` valid
        // IOSurfaceRef pointers behind `iosurfaces`.
        if let Err(msg) = unsafe { import_targets(&mut engine, iosurfaces, count, width, height) } {
            let full = format!("map_init_ios_texture: {msg}");
            MapStatus::InvalidArgument.fail(&full);
            return 0;
        }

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
            touch: TouchController::new(),
            last_tick: None,
            dpr,
            perf_logging: false,
            last_render_at: None,
            gpu_ts_support_logged: false,
            frame_counter: 0,
            frame_ready_cb: None,
            frame_ready_ctx: std::ptr::null_mut(),
        });

        Box::into_raw(map_engine) as i64
    })
}

/// Registers the callback `map_render` invokes (with the buffer index just
/// rendered) after each successful offscreen render — Swift updates
/// `latestIndex` inline, then hops to the main thread before
/// `textureFrameAvailable` (that hop is Run B's job; see
/// `frame-sync-research.md`'s "Gotchas" section).
///
/// # Safety
/// `engine` must be null or a pointer previously returned by
/// `map_init_ios_texture` and not yet passed to `map_destroy`. `ctx` is
/// borrow-for-lifetime: it must outlive `engine`, or be cleared (call again
/// with `cb = None`) before it doesn't.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_set_frame_ready_callback(
    engine: *mut MapEngine,
    cb: Option<extern "C" fn(*mut c_void, i32)>,
    ctx: *mut c_void,
) -> i32 {
    error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return MapStatus::NullPointer
                .fail("map_set_frame_ready_callback: null engine pointer");
        };
        e.frame_ready_cb = cb;
        e.frame_ready_ctx = ctx;
        MapStatus::Ok as i32
    })
}

/// Resize path for the iOS external-texture route (option (a), locked):
/// re-imports a fresh IOSurface pool, replaces the engine's render targets,
/// and resizes the engine + camera viewport to match. Not `map_resize` —
/// that fn carries no pointers, and a pool rebuild needs the new
/// IOSurfaces to cross.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by
/// `map_init_ios_texture` and not yet passed to `map_destroy`. `iosurfaces`
/// carries the same ownership contract as `map_init_ios_texture`'s:
/// borrow-for-call for the array, borrow-for-lifetime per surface —
/// replacing whatever pool was imported before.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_set_ios_targets(
    engine: *mut MapEngine,
    iosurfaces: *const *mut c_void,
    count: i32,
    width: u32,
    height: u32,
    dpr: f64,
) -> i32 {
    error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return MapStatus::NullPointer.fail("map_set_ios_targets: null engine pointer");
        };
        if iosurfaces.is_null() {
            return MapStatus::InvalidArgument.fail("map_set_ios_targets: null iosurfaces pointer");
        }
        if count <= 0 {
            return MapStatus::InvalidArgument.fail("map_set_ios_targets: count must be positive");
        }

        // Safety: caller contract above guarantees `count` valid pointers.
        if let Err(msg) =
            unsafe { import_targets(&mut e.engine, iosurfaces, count as usize, width, height) }
        {
            let full = format!("map_set_ios_targets: {msg}");
            return MapStatus::InvalidArgument.fail(&full);
        }

        e.engine.resize(width, height);
        e.camera
            .set_viewport(Viewport::new(width as f64 / dpr, height as f64 / dpr));
        e.dpr = dpr;

        MapStatus::Ok as i32
    })
}
