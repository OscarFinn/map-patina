/// dart:ffi surface for the map engine's C ABI (map-ffi crate).
/// One typedef pair + lookup per function, hand-written -- no codegen.
library;

import 'dart:ffi';
import 'dart:io';

import 'package:ffi/ffi.dart' show Utf8, Utf8Pointer;

/// Status codes returned across the FFI boundary.
/// Mirror of `MapStatus` in map-ffi/src/error.rs -- append-only, kept in
/// sync with error.rs by hand.
abstract final class MapStatus {
  static const int ok = 0;
  static const int nullPointer = -1;
  static const int panic = -2;
  static const int invalidArgument = -3;
}

typedef _MapRenderNative = Int32 Function(Pointer<Void> engine);
typedef _MapRenderDart = int Function(Pointer<Void> engine);

typedef _MapResizeNative =
    Int32 Function(
      Pointer<Void> engine,
      Uint32 width,
      Uint32 height,
      Double dpr,
    );
typedef _MapResizeDart =
    int Function(Pointer<Void> engine, int width, int height, double dpr);

typedef _MapDestroyNative = Void Function(Pointer<Void> engine);
typedef _MapDestroyDart = void Function(Pointer<Void> engine);

typedef _MapLastErrorNative = Pointer<Utf8> Function();
typedef _MapLastErrorDart = Pointer<Utf8> Function();

/// Hand-written bindings for the map engine's C ABI.
/// Loads `libmap_ffi.so` (already resident via Kotlin's `System.loadLibrary`
/// on Android; `open` just resolves symbols in that image). iOS links the
/// crate statically into the app -- that route is point 7, unwired here.
class MapBindings {
  MapBindings._(DynamicLibrary lib)
    : _mapRender = lib
          .lookup<NativeFunction<_MapRenderNative>>('map_render')
          .asFunction(),
      _mapResize = lib
          .lookup<NativeFunction<_MapResizeNative>>('map_resize')
          .asFunction(),
      _mapDestroy = lib
          .lookup<NativeFunction<_MapDestroyNative>>('map_destroy')
          .asFunction(),
      _mapLastError = lib
          .lookup<NativeFunction<_MapLastErrorNative>>('map_last_error')
          .asFunction();

  static final MapBindings instance = MapBindings._(_openLibrary());

  static DynamicLibrary _openLibrary() {
    if (Platform.isAndroid) {
      return DynamicLibrary.open('libmap_ffi.so');
    }
    throw UnsupportedError('MapBindings: only Android is wired up so far.');
  }

  final _MapRenderDart _mapRender;
  final _MapResizeDart _mapResize;
  final _MapDestroyDart _mapDestroy;
  final _MapLastErrorDart _mapLastError;

  int mapRender(Pointer<Void> engine) => _mapRender(engine);

  int mapResize(Pointer<Void> engine, int width, int height, double dpr) =>
      _mapResize(engine, width, height, dpr);

  void mapDestroy(Pointer<Void> engine) => _mapDestroy(engine);

  /// Copies the last-error message into a Dart String immediately.
  /// The native pointer is only valid until the next failure on this thread.
  String lastError() => _mapLastError().toDartString();
}
