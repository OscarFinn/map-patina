// C declarations for the subset of map-ffi's C ABI that MapTexture.swift calls
// directly -- the lifecycle-init slice of the boundary (crates/map-ffi/src/{lib,ios}.rs
// is the full surface and the source of truth for these shapes).
//
// Everything else in map-ffi (map_render, map_touch, map_project_points,
// map_set_tile_source, map_set_perf_logging, map_set_perf_log_path) is
// called from Dart via dart:ffi's DynamicLibrary.process(), never from
// Swift -- not declared here.
//
// Symbols come from libmap_ffi.a, linked into the app target by the host app's Xcode
// build phase; this header only declares their shape, it doesn't provide them.
// Included into the app module via its Runner-Bridging-Header.h.

#ifndef map_ffi_h
#define map_ffi_h

#include <stdint.h>

/// Builds a MapEngine importing `count` IOSurfaces as offscreen render targets.
/// Returns 0 on failure (detail in map_last_error). Non-zero is the engine's address as
/// an int64, not a pointer -- the boundary is scalars-only; Swift converts it to a
/// pointer once and holds that.
int64_t map_init_ios_texture(void *const *iosurfaces, int32_t count, uint32_t width, uint32_t height, double dpr);

/// Registers the callback map_render invokes (with the buffer index just rendered)
/// after each successful offscreen render. `ctx` is borrow-for-lifetime: it must
/// outlive `engine`, or be cleared (callback = NULL) first.
int32_t map_set_frame_ready_callback(void *engine, void (*callback)(void *ctx, int32_t index), void *ctx);

/// Resize path for the offscreen route: re-imports a fresh IOSurface pool, replaces
/// the engine's render targets, and resizes the engine + camera viewport to match.
int32_t map_set_ios_targets(void *engine, void *const *iosurfaces, int32_t count, uint32_t width, uint32_t height, double dpr);

/// Destroys a MapEngine, however it was created.
void map_destroy(void *engine);

#endif /* map_ffi_h */
