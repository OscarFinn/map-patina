/// dart:ffi surface for the map engine's C ABI (map-ffi crate).
///
/// [MapBindings] is the Dart-typed call surface as an abstract interface --
/// production code always calls through it, never [FfiMapBindings] by name,
/// so [MapBindings.instance] can be swapped for a test fake (see
/// `map_patina/testing.dart`). One typedef pair + lookup per function in
/// [FfiMapBindings], hand-written -- no codegen.
library;

import 'dart:ffi';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data' show Float32List, Float64List, Uint8List;
import 'dart:ui' show Color;

import 'package:ffi/ffi.dart' show Utf8, Utf8Pointer, StringUtf8Pointer, malloc;
import 'package:flutter/foundation.dart' show debugPrint, visibleForTesting;

import 'hulls.dart' show Hull, HullStyle;
import 'patina.dart' show PatinaCell;
import 'style.dart' show MapTheme;

/// Status codes returned across the FFI boundary.
/// Mirror of `MapStatus` in map-ffi/src/error.rs -- append-only, kept in
/// sync with error.rs by hand.
abstract final class MapStatus {
  static const int ok = 0;
  static const int nullPointer = -1;
  static const int panic = -2;
  static const int invalidArgument = -3;
}

/// Touch event phases for [MapBindings.mapTouch].
/// Mirror of `map_touch`'s phase contract in map-ffi/src/lib.rs -- kept in
/// sync with it by hand.
abstract final class TouchPhase {
  static const int down = 0;
  static const int move = 1;
  static const int up = 2;
  static const int cancel = 3;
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

typedef _MapTouchNative =
    Int32 Function(
      Pointer<Void> engine,
      Int64 id,
      Int32 phase,
      Double x,
      Double y,
      Double t,
    );
typedef _MapTouchDart =
    int Function(
      Pointer<Void> engine,
      int id,
      int phase,
      double x,
      double y,
      double t,
    );

typedef _MapSetTileSourceNative =
    Int32 Function(
      Pointer<Void> engine,
      Pointer<Utf8> cacheDir,
      Pointer<Utf8> apiKey,
    );
typedef _MapSetTileSourceDart =
    int Function(
      Pointer<Void> engine,
      Pointer<Utf8> cacheDir,
      Pointer<Utf8> apiKey,
    );

typedef _MapSetPerfLoggingNative =
    Int32 Function(Pointer<Void> engine, Int32 enabled);
typedef _MapSetPerfLoggingDart =
    int Function(Pointer<Void> engine, int enabled);

typedef _MapSetPerfLogPathNative =
    Int32 Function(Pointer<Void> engine, Pointer<Utf8> path);
typedef _MapSetPerfLogPathDart =
    int Function(Pointer<Void> engine, Pointer<Utf8> path);

typedef _MapProjectPointsNative =
    Int32 Function(
      Pointer<Void> engine,
      Pointer<Double> lngLat,
      Int32 count,
      Pointer<Double> out,
    );
typedef _MapProjectPointsDart =
    int Function(
      Pointer<Void> engine,
      Pointer<Double> lngLat,
      int count,
      Pointer<Double> out,
    );

// `card_count` is `usize` on the Rust side, like map_unproject_points' own
// count -- IntPtr is dart:ffi's usize mirror.
typedef _MapCameraToFitNative =
    Int32 Function(
      Pointer<Void> engine,
      Double minLng,
      Double minLat,
      Double maxLng,
      Double maxLat,
      Pointer<Double> cards,
      IntPtr cardCount,
      Double padPx,
      Double insetTop,
      Double insetRight,
      Double insetBottom,
      Double insetLeft,
      Double bearingDeg,
      Double pitchDeg,
      Pointer<Double> out,
    );
typedef _MapCameraToFitDart =
    int Function(
      Pointer<Void> engine,
      double minLng,
      double minLat,
      double maxLng,
      double maxLat,
      Pointer<Double> cards,
      int cardCount,
      double padPx,
      double insetTop,
      double insetRight,
      double insetBottom,
      double insetLeft,
      double bearingDeg,
      double pitchDeg,
      Pointer<Double> out,
    );

// `count` is `usize` on the Rust side (map_unproject_points), unlike
// map_project_points' `i32` -- IntPtr is dart:ffi's usize mirror, matching
// the same convention map_set_hulls' hull_count already uses.
typedef _MapUnprojectPointsNative =
    Int32 Function(
      Pointer<Void> engine,
      Pointer<Double> screenXy,
      IntPtr count,
      Pointer<Double> out,
    );
typedef _MapUnprojectPointsDart =
    int Function(
      Pointer<Void> engine,
      Pointer<Double> screenXy,
      int count,
      Pointer<Double> out,
    );

typedef _MapNextWakeMsNative = Int64 Function(Pointer<Void> engine);
typedef _MapNextWakeMsDart = int Function(Pointer<Void> engine);

typedef _MapGetPoseNative =
    Int32 Function(Pointer<Void> engine, Pointer<Double> out);
typedef _MapGetPoseDart =
    int Function(Pointer<Void> engine, Pointer<Double> out);

typedef _MapGetViewNative =
    Int32 Function(Pointer<Void> engine, Pointer<Double> out);
typedef _MapGetViewDart =
    int Function(Pointer<Void> engine, Pointer<Double> out);

typedef _MapSetCameraNative =
    Int32 Function(
      Pointer<Void> engine,
      Double lng,
      Double lat,
      Double zoom,
      Double bearing,
      Double pitch,
      Double durationS,
    );
typedef _MapSetCameraDart =
    int Function(
      Pointer<Void> engine,
      double lng,
      double lat,
      double zoom,
      double bearing,
      double pitch,
      double durationS,
    );

typedef _MapFlingNative =
    Int32 Function(
      Pointer<Void> engine,
      Double panX,
      Double panY,
      Double bearing,
      Double zoom,
      Double pitch,
    );
typedef _MapFlingDart =
    int Function(
      Pointer<Void> engine,
      double panX,
      double panY,
      double bearing,
      double zoom,
      double pitch,
    );

typedef _MapSetInsetsNative =
    Int32 Function(
      Pointer<Void> engine,
      Double top,
      Double right,
      Double bottom,
      Double left,
    );
typedef _MapSetInsetsDart =
    int Function(
      Pointer<Void> engine,
      double top,
      double right,
      double bottom,
      double left,
    );

typedef _MapSetStyleNative =
    Int32 Function(Pointer<Void> engine, Pointer<Float> colors, IntPtr len);
typedef _MapSetStyleDart =
    int Function(Pointer<Void> engine, Pointer<Float> colors, int len);

typedef _MapSetThemeNative =
    Int32 Function(
      Pointer<Void> engine,
      Float r,
      Float g,
      Float b,
      Float contrastL,
      Float contrastC,
      Float contrastH,
    );
typedef _MapSetThemeDart =
    int Function(
      Pointer<Void> engine,
      double r,
      double g,
      double b,
      double contrastL,
      double contrastC,
      double contrastH,
    );

typedef _MapSetBaseColorNative =
    Int32 Function(Pointer<Void> engine, Float r, Float g, Float b);
typedef _MapSetBaseColorDart =
    int Function(Pointer<Void> engine, double r, double g, double b);

typedef _MapSetHullsNative =
    Int32 Function(
      Pointer<Void> engine,
      Pointer<Double> boundaries,
      IntPtr boundariesLen,
      Pointer<Uint32> pointCounts,
      Pointer<Float> rings,
      Pointer<Float> brushesM,
      Pointer<Uint8> aligns,
      Pointer<Float> spreads,
      Pointer<Uint8> fits,
      Pointer<Uint8> styles,
      IntPtr hullCount,
    );
typedef _MapSetHullsDart =
    int Function(
      Pointer<Void> engine,
      Pointer<Double> boundaries,
      int boundariesLen,
      Pointer<Uint32> pointCounts,
      Pointer<Float> rings,
      Pointer<Float> brushesM,
      Pointer<Uint8> aligns,
      Pointer<Float> spreads,
      Pointer<Uint8> fits,
      Pointer<Uint8> styles,
      int hullCount,
    );

typedef _MapSetHullStylesNative =
    Int32 Function(
      Pointer<Void> engine,
      Pointer<Uint8> styles,
      IntPtr styleCount,
    );
typedef _MapSetHullStylesDart =
    int Function(Pointer<Void> engine, Pointer<Uint8> styles, int styleCount);

typedef _MapSetShapesNative =
    Int32 Function(Pointer<Void> engine, Pointer<Uint8> bytes, IntPtr len);
typedef _MapSetShapesDart =
    int Function(Pointer<Void> engine, Pointer<Uint8> bytes, int len);

typedef _MapSetLocationNative =
    Int32 Function(
      Pointer<Void> engine,
      Double lng,
      Double lat,
      Float accuracyM,
      Float headingDeg,
    );
typedef _MapSetLocationDart =
    int Function(
      Pointer<Void> engine,
      double lng,
      double lat,
      double accuracyM,
      double headingDeg,
    );

typedef _MapSetLocationVisibleNative =
    Int32 Function(Pointer<Void> engine, Int32 visible);
typedef _MapSetLocationVisibleDart =
    int Function(Pointer<Void> engine, int visible);

typedef _MapGetLocationVerticesNative =
    Int32 Function(
      Pointer<Void> engine,
      Pointer<Double> dotOut,
      Pointer<Double> coneOut,
    );
typedef _MapGetLocationVerticesDart =
    int Function(
      Pointer<Void> engine,
      Pointer<Double> dotOut,
      Pointer<Double> coneOut,
    );

typedef _MapSetPatinaCellsNative =
    Int32 Function(
      Pointer<Void> engine,
      Pointer<Double> boundaries,
      IntPtr boundariesLen,
      Pointer<Uint32> pointCounts,
      Pointer<Uint8> strengths,
      IntPtr cellCount,
    );
typedef _MapSetPatinaCellsDart =
    int Function(
      Pointer<Void> engine,
      Pointer<Double> boundaries,
      int boundariesLen,
      Pointer<Uint32> pointCounts,
      Pointer<Uint8> strengths,
      int cellCount,
    );

/// [MapBindings.mapSetHulls]'s vertex cap (D2, `MAX_HULL_POINTS` in
/// map-ffi's `hulls.rs`) -- the FFI rejects a ring over this loudly;
/// [_simplifyRingToCap] keeps this binding under the cap so it never sees
/// the violation.
const int _hullVertexCap = 64;

/// Absolute turn angle (radians, `0..pi`) the boundary makes at `curr`,
/// between edges `prev->curr` and `curr->next` -- `0` is dead straight, `pi`
/// a full reversal. Flat (lng, lat) pairs; the angle is scale-invariant so
/// degrees work as well as any projected unit for this comparison.
double _turnAngle(List<double> prev, List<double> curr, List<double> next) {
  final ax = curr[0] - prev[0], ay = curr[1] - prev[1];
  final bx = next[0] - curr[0], by = next[1] - curr[1];
  final cross = ax * by - ay * bx;
  final dot = ax * bx + ay * by;
  return math.atan2(cross, dot).abs();
}

/// D2's graceful path: if `ring` (flat lng/lat pairs, hull index `hullIndex`
/// for the warning) exceeds [_hullVertexCap] points, repeatedly removes the
/// vertex with the shallowest turn angle until it's at the cap --
/// deterministic, convex in and out (dropping any vertex from a convex ring
/// leaves it convex), bounded error (the shallowest-turn vertices contribute
/// least to the silhouette). No-op under the cap. Logs a one-line warning
/// naming the hull and its original point count so the app learns of the
/// simplification without losing the hull.
Float64List _simplifyRingToCap(Float64List ring, int hullIndex) {
  final originalCount = ring.length ~/ 2;
  if (originalCount <= _hullVertexCap) return ring;

  final points = [
    for (var i = 0; i < originalCount; i++) [ring[i * 2], ring[i * 2 + 1]],
  ];
  while (points.length > _hullVertexCap) {
    final n = points.length;
    var shallowestIndex = 0;
    var shallowestAngle = double.infinity;
    for (var i = 0; i < n; i++) {
      final angle = _turnAngle(
        points[(i - 1 + n) % n],
        points[i],
        points[(i + 1) % n],
      );
      if (angle < shallowestAngle) {
        shallowestAngle = angle;
        shallowestIndex = i;
      }
    }
    points.removeAt(shallowestIndex);
  }

  debugPrint(
    'MapPatina: hull $hullIndex ring simplified from $originalCount to '
    '$_hullVertexCap points (FFI cap)',
  );
  return Float64List.fromList([for (final p in points) ...p]);
}

/// Dart-typed call surface of the map engine's C ABI -- one method per
/// `map-ffi` entry point. `engine` crosses as the raw `int` address the app
/// already carries end to end (see `MapPatinaState._enginePtr`); the only
/// `Pointer`s left in this surface are the handful of hot-path buffer
/// arguments ([mapGetPose], [mapProjectPoints], [mapUnprojectPoints]) whose
/// callers reuse a native buffer across calls.
///
/// [instance] is the seam: production code always calls through it, never
/// constructs [FfiMapBindings] directly, so tests can substitute
/// `RecordingMapBindings` (`map_patina/testing.dart`) before anything
/// touches a real library.
abstract class MapBindings {
  static MapBindings _instance = FfiMapBindings();

  /// The live binding -- defaults to a lazily-constructed [FfiMapBindings],
  /// unchanged for every production call site.
  static MapBindings get instance => _instance;

  /// Test-only seam: substitutes [value] for [instance]. Never call outside
  /// tests -- see `map_patina/testing.dart`.
  @visibleForTesting
  static set instance(MapBindings value) => _instance = value;

  int mapRender(int engine);

  int mapResize(int engine, int width, int height, double dpr);

  int mapNextWakeMs(int engine);

  /// Writes the current camera pose (5 doubles: lng/lat/zoom/bearing/pitch)
  /// into [out]. See [MapPoseBuffer] for the reused-buffer wrapper.
  int mapGetPose(int engine, Pointer<Double> out);

  /// Writes the current pose and the viewport's ground quad into [out]
  /// ([kMapViewSlots] doubles) -- one read, so the two can never describe
  /// different camera states. See [MapViewBuffer] for the reused-buffer
  /// wrapper and [MapViewQuad] for the corner layout.
  int mapGetView(int engine, Pointer<Double> out);

  /// Overlays a partial pose write onto [engine]'s camera. Null fields keep
  /// their current value -- NaN only at this edge, app code never types the
  /// sentinel. Degrees for lng/lat/bearing/pitch, matching [mapGetPose].
  /// [durationS] seconds: `0.0` writes instantly, `> 0` eases.
  int mapSetCamera(
    int engine, {
    double? lng,
    double? lat,
    double? zoom,
    double? bearing,
    double? pitch,
    required double durationS,
  });

  /// Starts a fling on [engine]'s camera from explicit per-axis velocities,
  /// no touch gesture involved. [panX]/[panY] screen px/s, [bearing]/[pitch]
  /// deg/s, [zoom] zoom-levels/s -- same units [mapGetPose] reports in. Zero
  /// on an axis starts no fling there; the engine rejects non-finite values
  /// and a call made while a touch is live.
  int mapFling(
    int engine, {
    double panX = 0.0,
    double panY = 0.0,
    double bearing = 0.0,
    double zoom = 0.0,
    double pitch = 0.0,
  });

  /// Sets [engine]'s content insets, logical px -- always a full set, no
  /// nullable semantics (unlike [mapSetCamera]'s partial-write fields).
  int mapSetInsets(
    int engine, {
    required double top,
    required double right,
    required double bottom,
    required double left,
  });

  /// Replaces [engine]'s palette wholesale. [colors] is `Paint::COUNT` flat
  /// RGB triples, 0-1 floats, `Paint::ALL` row order -- see [MapStyle.pack].
  int mapSetStyle(int engine, Float32List colors);

  /// Sets [engine]'s theme: six scalars, no buffers -- see [MapTheme].
  int mapSetTheme(int engine, MapTheme theme);

  /// Sets [engine]'s whole base palette from one colour: the embedded
  /// derivation's root base swaps to [color], every chained base/row
  /// following.
  int mapSetBaseColor(int engine, Color color);

  /// Replaces [engine]'s location fix wholesale -- see
  /// [MapPatinaState.setLocation]. [headingDeg] null means no valid heading.
  int mapSetLocation(
    int engine, {
    required double lng,
    required double lat,
    required double accuracyM,
    double? headingDeg,
  });

  /// Clears [engine]'s location fix -- see [MapPatinaState.clearLocation].
  int mapClearLocation(int engine);

  /// Toggles whether [engine] draws the accuracy circle -- see
  /// [MapPatinaState.setLocationVisible].
  int mapSetLocationVisible(int engine, bool visible);

  /// Writes this frame's location-puck vertices, screen-space logical px,
  /// flat xy pairs: [dotOut] gets [kLocationDotVertexCount] pairs, [coneOut]
  /// gets [kLocationConeVertexCount] pairs -- see [LocationVertexBuffers].
  int mapGetLocationVertices(
    int engine,
    Pointer<Double> dotOut,
    Pointer<Double> coneOut,
  );

  /// Replaces [engine]'s patina strength field wholesale -- see
  /// [PatinaCell]. An empty list clears the field.
  int mapSetPatinaCells(int engine, List<PatinaCell> cells);

  /// Replaces [engine]'s hull set wholesale -- see [Hull]. An empty list
  /// clears the set.
  int mapSetHulls(int engine, List<Hull> hulls);

  /// Replaces [engine]'s hull style table wholesale -- see [HullStyle]. An
  /// empty list resets to the engine's built-in default.
  int mapSetHullStyles(int engine, List<HullStyle> styles);

  /// Replaces [engine]'s shape set wholesale from one push buffer -- see
  /// `encodeShapes`. A zero-count buffer clears the set. Any fault in the
  /// buffer rejects the whole push, leaving the previous scene standing.
  int mapSetShapes(int engine, Uint8List bytes);

  void mapDestroy(int engine);

  /// The last failure message set on this thread by any `map-ffi` call.
  String lastError();

  int mapSetTileSource(int engine, String cacheDir, String apiKey);

  /// [t] is the event's own timestamp in seconds; only differences matter.
  int mapTouch(int engine, int id, int phase, double x, double y, double t);

  /// Batch-projects lng/lat pairs (flat, `2*count` doubles) in [lngLat] to
  /// screen px pairs (flat, `2*count` doubles) in [out]. See
  /// [MarkerProjectionBuffers] for the reused-buffer wrapper.
  int mapProjectPoints(
    int engine,
    Pointer<Double> lngLat,
    int count,
    Pointer<Double> out,
  );

  /// Batch-unprojects screen px pairs (flat, `2*count` doubles) in
  /// [screenXy] to lng/lat degree pairs (flat, `2*count` doubles) in [out]
  /// -- [mapProjectPoints]'s mirror image.
  int mapUnprojectPoints(
    int engine,
    Pointer<Double> screenXy,
    int count,
    Pointer<Double> out,
  );

  /// Solves the pose framing a ground box plus [cardCount] fixed-size screen
  /// boxes, writing `[lng, lat, zoom]` into [out]. Pure query -- the engine's
  /// own camera is untouched. See [MapPatinaState.cameraToFit] for the
  /// buffer-owning wrapper.
  ///
  /// [cards] is `4*cardCount` doubles, flat quads
  /// `[lng, lat, widthPx, heightPx, ...]`, each box's bottom-middle on its
  /// own position. Insets are all-NaN to keep the camera's current ones;
  /// bearing/pitch are NaN to keep current. Only pitch 0 is supported.
  int mapCameraToFit(
    int engine,
    double minLng,
    double minLat,
    double maxLng,
    double maxLat,
    Pointer<Double> cards,
    int cardCount,
    double padPx,
    double insetTop,
    double insetRight,
    double insetBottom,
    double insetLeft,
    double bearingDeg,
    double pitchDeg,
    Pointer<Double> out,
  );

  /// Toggles per-frame `PATINA_PERF` instrumentation for [engine].
  int mapSetPerfLogging(int engine, bool enabled);

  /// Redirects every per-frame `PATINA_PERF` line into the file at [path].
  int mapSetPerfLogPath(int engine, String path);
}

/// Real [MapBindings]: resolves every symbol against the platform's
/// `map-ffi` library. Android: loads `libmap_ffi.so` (already resident via
/// Kotlin's `System.loadLibrary`; `open` just resolves symbols in that
/// image). iOS: the crate is linked statically into the app by the Xcode
/// build phase, so `DynamicLibrary.process()` resolves symbols already in
/// the running image.
class FfiMapBindings implements MapBindings {
  FfiMapBindings() : this._(_openLibrary());

  FfiMapBindings._(DynamicLibrary lib)
    : _mapRender = lib
          .lookup<NativeFunction<_MapRenderNative>>('map_render')
          .asFunction(),
      _mapResize = lib
          .lookup<NativeFunction<_MapResizeNative>>('map_resize')
          .asFunction(),
      _mapNextWakeMs = lib
          .lookup<NativeFunction<_MapNextWakeMsNative>>('map_next_wake_ms')
          .asFunction(),
      _mapGetPose = lib
          .lookup<NativeFunction<_MapGetPoseNative>>('map_get_pose')
          .asFunction(),
      _mapGetView = lib
          .lookup<NativeFunction<_MapGetViewNative>>('map_get_view')
          .asFunction(),
      _mapSetCamera = lib
          .lookup<NativeFunction<_MapSetCameraNative>>('map_set_camera')
          .asFunction(),
      _mapFling = lib
          .lookup<NativeFunction<_MapFlingNative>>('map_fling')
          .asFunction(),
      _mapSetInsets = lib
          .lookup<NativeFunction<_MapSetInsetsNative>>('map_set_insets')
          .asFunction(),
      _mapSetStyle = lib
          .lookup<NativeFunction<_MapSetStyleNative>>('map_set_style')
          .asFunction(),
      _mapSetTheme = lib
          .lookup<NativeFunction<_MapSetThemeNative>>('map_set_theme')
          .asFunction(),
      _mapSetBaseColor = lib
          .lookup<NativeFunction<_MapSetBaseColorNative>>('map_set_base_color')
          .asFunction(),
      _mapSetLocation = lib
          .lookup<NativeFunction<_MapSetLocationNative>>('map_set_location')
          .asFunction(),
      _mapSetLocationVisible = lib
          .lookup<NativeFunction<_MapSetLocationVisibleNative>>(
            'map_set_location_visible',
          )
          .asFunction(),
      _mapGetLocationVertices = lib
          .lookup<NativeFunction<_MapGetLocationVerticesNative>>(
            'map_get_location_vertices',
          )
          .asFunction(),
      _mapSetPatinaCells = lib
          .lookup<NativeFunction<_MapSetPatinaCellsNative>>(
            'map_set_patina_cells',
          )
          .asFunction(),
      _mapSetHulls = lib
          .lookup<NativeFunction<_MapSetHullsNative>>('map_set_hulls')
          .asFunction(),
      _mapSetHullStyles = lib
          .lookup<NativeFunction<_MapSetHullStylesNative>>(
            'map_set_hull_styles',
          )
          .asFunction(),
      _mapSetShapes = lib
          .lookup<NativeFunction<_MapSetShapesNative>>('map_set_shapes')
          .asFunction(),
      _mapDestroy = lib
          .lookup<NativeFunction<_MapDestroyNative>>('map_destroy')
          .asFunction(),
      _mapLastError = lib
          .lookup<NativeFunction<_MapLastErrorNative>>('map_last_error')
          .asFunction(),
      _mapSetTileSource = lib
          .lookup<NativeFunction<_MapSetTileSourceNative>>(
            'map_set_tile_source',
          )
          .asFunction(),
      _mapTouch = lib
          .lookup<NativeFunction<_MapTouchNative>>('map_touch')
          .asFunction(),
      _mapProjectPoints = lib
          .lookup<NativeFunction<_MapProjectPointsNative>>('map_project_points')
          .asFunction(),
      _mapUnprojectPoints = lib
          .lookup<NativeFunction<_MapUnprojectPointsNative>>(
            'map_unproject_points',
          )
          .asFunction(),
      _mapCameraToFit = lib
          .lookup<NativeFunction<_MapCameraToFitNative>>('map_camera_to_fit')
          .asFunction(),
      _mapSetPerfLogging = lib
          .lookup<NativeFunction<_MapSetPerfLoggingNative>>(
            'map_set_perf_logging',
          )
          .asFunction(),
      _mapSetPerfLogPath = lib
          .lookup<NativeFunction<_MapSetPerfLogPathNative>>(
            'map_set_perf_log_path',
          )
          .asFunction();

  static DynamicLibrary _openLibrary() {
    if (Platform.isAndroid) {
      return DynamicLibrary.open('libmap_ffi.so');
    }
    if (Platform.isIOS) {
      // The Xcode build phase links map-ffi's staticlib straight into the app
      // binary -- process() resolves symbols already present in the running
      // image, no library file to open.
      return DynamicLibrary.process();
    }
    throw UnsupportedError(
      'MapBindings: only Android and iOS are wired up so far.',
    );
  }

  final _MapRenderDart _mapRender;
  final _MapResizeDart _mapResize;
  final _MapNextWakeMsDart _mapNextWakeMs;
  final _MapGetPoseDart _mapGetPose;
  final _MapGetViewDart _mapGetView;
  final _MapSetCameraDart _mapSetCamera;
  final _MapFlingDart _mapFling;
  final _MapSetInsetsDart _mapSetInsets;
  final _MapSetStyleDart _mapSetStyle;
  final _MapSetThemeDart _mapSetTheme;
  final _MapSetBaseColorDart _mapSetBaseColor;
  final _MapSetLocationDart _mapSetLocation;
  final _MapSetLocationVisibleDart _mapSetLocationVisible;
  final _MapGetLocationVerticesDart _mapGetLocationVertices;
  final _MapSetPatinaCellsDart _mapSetPatinaCells;
  final _MapSetHullsDart _mapSetHulls;
  final _MapSetHullStylesDart _mapSetHullStyles;
  final _MapSetShapesDart _mapSetShapes;
  final _MapDestroyDart _mapDestroy;
  final _MapLastErrorDart _mapLastError;
  final _MapSetTileSourceDart _mapSetTileSource;
  final _MapTouchDart _mapTouch;
  final _MapProjectPointsDart _mapProjectPoints;
  final _MapUnprojectPointsDart _mapUnprojectPoints;
  final _MapCameraToFitDart _mapCameraToFit;
  final _MapSetPerfLoggingDart _mapSetPerfLogging;
  final _MapSetPerfLogPathDart _mapSetPerfLogPath;

  @override
  int mapRender(int engine) => _mapRender(Pointer<Void>.fromAddress(engine));

  @override
  int mapResize(int engine, int width, int height, double dpr) =>
      _mapResize(Pointer<Void>.fromAddress(engine), width, height, dpr);

  @override
  int mapNextWakeMs(int engine) =>
      _mapNextWakeMs(Pointer<Void>.fromAddress(engine));

  @override
  int mapGetPose(int engine, Pointer<Double> out) =>
      _mapGetPose(Pointer<Void>.fromAddress(engine), out);

  @override
  int mapGetView(int engine, Pointer<Double> out) =>
      _mapGetView(Pointer<Void>.fromAddress(engine), out);

  @override
  int mapSetCamera(
    int engine, {
    double? lng,
    double? lat,
    double? zoom,
    double? bearing,
    double? pitch,
    required double durationS,
  }) => _mapSetCamera(
    Pointer<Void>.fromAddress(engine),
    lng ?? double.nan,
    lat ?? double.nan,
    zoom ?? double.nan,
    bearing ?? double.nan,
    pitch ?? double.nan,
    durationS,
  );

  @override
  int mapFling(
    int engine, {
    double panX = 0.0,
    double panY = 0.0,
    double bearing = 0.0,
    double zoom = 0.0,
    double pitch = 0.0,
  }) => _mapFling(
    Pointer<Void>.fromAddress(engine),
    panX,
    panY,
    bearing,
    zoom,
    pitch,
  );

  @override
  int mapSetInsets(
    int engine, {
    required double top,
    required double right,
    required double bottom,
    required double left,
  }) => _mapSetInsets(
    Pointer<Void>.fromAddress(engine),
    top,
    right,
    bottom,
    left,
  );

  @override
  int mapSetStyle(int engine, Float32List colors) {
    final buf = malloc<Float>(colors.length);
    try {
      buf.asTypedList(colors.length).setAll(0, colors);
      return _mapSetStyle(
        Pointer<Void>.fromAddress(engine),
        buf,
        colors.length,
      );
    } finally {
      malloc.free(buf);
    }
  }

  @override
  int mapSetTheme(int engine, MapTheme theme) => _mapSetTheme(
    Pointer<Void>.fromAddress(engine),
    theme.target.r,
    theme.target.g,
    theme.target.b,
    theme.contrastL,
    theme.contrastC,
    theme.contrastH,
  );

  @override
  int mapSetBaseColor(int engine, Color color) => _mapSetBaseColor(
    Pointer<Void>.fromAddress(engine),
    color.r,
    color.g,
    color.b,
  );

  @override
  int mapSetLocation(
    int engine, {
    required double lng,
    required double lat,
    required double accuracyM,
    double? headingDeg,
  }) => _mapSetLocation(
    Pointer<Void>.fromAddress(engine),
    lng,
    lat,
    accuracyM,
    headingDeg ?? double.nan,
  );

  @override
  int mapClearLocation(int engine) => _mapSetLocation(
    Pointer<Void>.fromAddress(engine),
    double.nan,
    double.nan,
    double.nan,
    double.nan,
  );

  @override
  int mapSetLocationVisible(int engine, bool visible) => _mapSetLocationVisible(
    Pointer<Void>.fromAddress(engine),
    visible ? 1 : 0,
  );

  @override
  int mapGetLocationVertices(
    int engine,
    Pointer<Double> dotOut,
    Pointer<Double> coneOut,
  ) => _mapGetLocationVertices(
    Pointer<Void>.fromAddress(engine),
    dotOut,
    coneOut,
  );

  @override
  int mapSetPatinaCells(int engine, List<PatinaCell> cells) {
    final enginePtr = Pointer<Void>.fromAddress(engine);
    if (cells.isEmpty) {
      return _mapSetPatinaCells(enginePtr, nullptr, 0, nullptr, nullptr, 0);
    }

    final totalPoints = cells.fold<int>(
      0,
      (sum, cell) => sum + cell.ring.length ~/ 2,
    );
    final boundariesBuf = malloc<Double>(totalPoints * 2);
    final pointCountsBuf = malloc<Uint32>(cells.length);
    final strengthsBuf = malloc<Uint8>(cells.length);
    try {
      final boundariesView = boundariesBuf.asTypedList(totalPoints * 2);
      final pointCountsView = pointCountsBuf.asTypedList(cells.length);
      final strengthsView = strengthsBuf.asTypedList(cells.length);
      var offset = 0;
      for (var i = 0; i < cells.length; i++) {
        final cell = cells[i];
        boundariesView.setAll(offset, cell.ring);
        offset += cell.ring.length;
        pointCountsView[i] = cell.ring.length ~/ 2;
        strengthsView[i] = cell.strength;
      }
      return _mapSetPatinaCells(
        enginePtr,
        boundariesBuf,
        totalPoints * 2,
        pointCountsBuf,
        strengthsBuf,
        cells.length,
      );
    } finally {
      malloc.free(boundariesBuf);
      malloc.free(pointCountsBuf);
      malloc.free(strengthsBuf);
    }
  }

  @override
  int mapSetHulls(int engine, List<Hull> hulls) {
    final enginePtr = Pointer<Void>.fromAddress(engine);
    if (hulls.isEmpty) {
      return _mapSetHulls(
        enginePtr,
        nullptr,
        0,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        0,
      );
    }

    final packedRings = [
      for (var i = 0; i < hulls.length; i++)
        _simplifyRingToCap(hulls[i].ring, i),
    ];
    final totalPoints = packedRings.fold<int>(
      0,
      (sum, ring) => sum + ring.length ~/ 2,
    );
    final boundariesBuf = malloc<Double>(totalPoints * 2);
    final pointCountsBuf = malloc<Uint32>(hulls.length);
    final ringsBuf = malloc<Float>(hulls.length);
    final brushesMBuf = malloc<Float>(hulls.length);
    final alignsBuf = malloc<Uint8>(hulls.length);
    final spreadsBuf = malloc<Float>(hulls.length);
    final fitsBuf = malloc<Uint8>(hulls.length);
    final stylesBuf = malloc<Uint8>(hulls.length);
    try {
      final boundariesView = boundariesBuf.asTypedList(totalPoints * 2);
      final pointCountsView = pointCountsBuf.asTypedList(hulls.length);
      final ringsView = ringsBuf.asTypedList(hulls.length);
      final brushesMView = brushesMBuf.asTypedList(hulls.length);
      final alignsView = alignsBuf.asTypedList(hulls.length);
      final spreadsView = spreadsBuf.asTypedList(hulls.length);
      final fitsView = fitsBuf.asTypedList(hulls.length);
      final stylesView = stylesBuf.asTypedList(hulls.length);
      var offset = 0;
      for (var i = 0; i < hulls.length; i++) {
        final hull = hulls[i];
        final ring = packedRings[i];
        boundariesView.setAll(offset, ring);
        offset += ring.length;
        pointCountsView[i] = ring.length ~/ 2;
        ringsView[i] = hull.rings;
        brushesMView[i] = hull.brushM;
        alignsView[i] = hull.align.wire;
        spreadsView[i] = hull.spread;
        fitsView[i] = hull.fit.wire;
        stylesView[i] = hull.style;
      }
      return _mapSetHulls(
        enginePtr,
        boundariesBuf,
        totalPoints * 2,
        pointCountsBuf,
        ringsBuf,
        brushesMBuf,
        alignsBuf,
        spreadsBuf,
        fitsBuf,
        stylesBuf,
        hulls.length,
      );
    } finally {
      malloc.free(boundariesBuf);
      malloc.free(pointCountsBuf);
      malloc.free(ringsBuf);
      malloc.free(brushesMBuf);
      malloc.free(alignsBuf);
      malloc.free(spreadsBuf);
      malloc.free(fitsBuf);
      malloc.free(stylesBuf);
    }
  }

  @override
  int mapSetHullStyles(int engine, List<HullStyle> styles) {
    final enginePtr = Pointer<Void>.fromAddress(engine);
    if (styles.isEmpty) {
      return _mapSetHullStyles(enginePtr, nullptr, 0);
    }

    const entryBytes = 12;
    final buf = malloc<Uint8>(styles.length * entryBytes);
    try {
      final view = buf.asTypedList(styles.length * entryBytes);
      for (var i = 0; i < styles.length; i++) {
        final style = styles[i];
        final base = i * entryBytes;
        final edge = style.edge;
        final interior = style.interior;
        view[base] = (edge.r * 255.0).round();
        view[base + 1] = (edge.g * 255.0).round();
        view[base + 2] = (edge.b * 255.0).round();
        view[base + 3] = (edge.a * 255.0).round();
        view[base + 4] = (interior.r * 255.0).round();
        view[base + 5] = (interior.g * 255.0).round();
        view[base + 6] = (interior.b * 255.0).round();
        view[base + 7] = (interior.a * 255.0).round();
        view[base + 8] = style.curve.wire;
        view[base + 9] = style.span == 1.0
            ? 0
            : (style.span * 255.0).round().clamp(1, 255);
        view[base + 10] = style.hueDirection.wire;
        view[base + 11] = 0;
      }
      return _mapSetHullStyles(enginePtr, buf, styles.length);
    } finally {
      malloc.free(buf);
    }
  }

  @override
  int mapSetShapes(int engine, Uint8List bytes) {
    final enginePtr = Pointer<Void>.fromAddress(engine);
    if (bytes.isEmpty) return _mapSetShapes(enginePtr, nullptr, 0);

    final buf = malloc<Uint8>(bytes.length);
    try {
      buf.asTypedList(bytes.length).setAll(0, bytes);
      return _mapSetShapes(enginePtr, buf, bytes.length);
    } finally {
      malloc.free(buf);
    }
  }

  @override
  void mapDestroy(int engine) => _mapDestroy(Pointer<Void>.fromAddress(engine));

  /// Copies the last-error message into a Dart String immediately.
  /// The native pointer is only valid until the next failure on this thread.
  @override
  String lastError() => _mapLastError().toDartString();

  @override
  int mapSetTileSource(int engine, String cacheDir, String apiKey) {
    final cacheDirPtr = cacheDir.toNativeUtf8();
    final apiKeyPtr = apiKey.toNativeUtf8();
    try {
      return _mapSetTileSource(
        Pointer<Void>.fromAddress(engine),
        cacheDirPtr,
        apiKeyPtr,
      );
    } finally {
      // Borrow-for-call: Rust copies both strings before returning, so
      // freeing here (after the call) is correct.
      malloc.free(cacheDirPtr);
      malloc.free(apiKeyPtr);
    }
  }

  @override
  int mapTouch(int engine, int id, int phase, double x, double y, double t) =>
      _mapTouch(Pointer<Void>.fromAddress(engine), id, phase, x, y, t);

  @override
  int mapProjectPoints(
    int engine,
    Pointer<Double> lngLat,
    int count,
    Pointer<Double> out,
  ) => _mapProjectPoints(Pointer<Void>.fromAddress(engine), lngLat, count, out);

  @override
  int mapUnprojectPoints(
    int engine,
    Pointer<Double> screenXy,
    int count,
    Pointer<Double> out,
  ) => _mapUnprojectPoints(
    Pointer<Void>.fromAddress(engine),
    screenXy,
    count,
    out,
  );

  @override
  int mapCameraToFit(
    int engine,
    double minLng,
    double minLat,
    double maxLng,
    double maxLat,
    Pointer<Double> cards,
    int cardCount,
    double padPx,
    double insetTop,
    double insetRight,
    double insetBottom,
    double insetLeft,
    double bearingDeg,
    double pitchDeg,
    Pointer<Double> out,
  ) => _mapCameraToFit(
    Pointer<Void>.fromAddress(engine),
    minLng,
    minLat,
    maxLng,
    maxLat,
    cards,
    cardCount,
    padPx,
    insetTop,
    insetRight,
    insetBottom,
    insetLeft,
    bearingDeg,
    pitchDeg,
    out,
  );

  @override
  int mapSetPerfLogging(int engine, bool enabled) =>
      _mapSetPerfLogging(Pointer<Void>.fromAddress(engine), enabled ? 1 : 0);

  @override
  int mapSetPerfLogPath(int engine, String path) {
    final pathPtr = path.toNativeUtf8();
    try {
      return _mapSetPerfLogPath(Pointer<Void>.fromAddress(engine), pathPtr);
    } finally {
      // Borrow-for-call: Rust copies the string before returning.
      malloc.free(pathPtr);
    }
  }
}

/// Reusable native buffers for batched `map_project_points` calls: owns a
/// malloc'd input and output array sized to the largest point count seen so
/// far, grown geometrically (never shrunk) so a per-tick projection
/// allocates nothing once warm.
///
/// Buffer-reuse contract (chosen over returning a fresh copy per call): [output]
/// is a zero-copy VIEW over the reused native buffer -- satisfies "no
/// allocation on the hot path, either side" literally, but means the values
/// are only valid until the next [project] call overwrites them in place.
/// Callers needing values across ticks (e.g. a delay buffer) must copy them
/// out before calling [project] again.
class MarkerProjectionBuffers {
  int _capacityPoints = 0;
  int _lastCount = 0;
  Pointer<Double>? _lngLatBuf;
  Pointer<Double>? _outBuf;

  void _ensureCapacity(int count) {
    if (count <= _capacityPoints) return;
    var newCapacity = _capacityPoints == 0 ? 1 : _capacityPoints;
    while (newCapacity < count) {
      newCapacity *= 2;
    }
    _freeBuffers();
    _lngLatBuf = malloc<Double>(newCapacity * 2);
    _outBuf = malloc<Double>(newCapacity * 2);
    _capacityPoints = newCapacity;
  }

  /// Projects `lngLat` (flat lng/lat pairs) through `engine`, growing the
  /// native buffers first if `lngLat` exceeds the current capacity. Returns
  /// `map_project_points`'s status; see [output] for the projected points.
  int project(int engine, Float64List lngLat) {
    final count = lngLat.length ~/ 2;
    if (count == 0) {
      _lastCount = 0;
      return MapStatus.ok;
    }
    _ensureCapacity(count);
    _lngLatBuf!.asTypedList(count * 2).setAll(0, lngLat);
    _lastCount = count;
    return MapBindings.instance.mapProjectPoints(
      engine,
      _lngLatBuf!,
      count,
      _outBuf!,
    );
  }

  /// The most recent [project] call's output, flat x/y pairs in logical px.
  /// A view over the reused native buffer -- see this class's doc. Empty if
  /// the last [project] call had zero points (or none has run yet).
  Float64List output() =>
      _lastCount == 0 ? Float64List(0) : _outBuf!.asTypedList(_lastCount * 2);

  void _freeBuffers() {
    final lngLat = _lngLatBuf;
    final out = _outBuf;
    if (lngLat != null) malloc.free(lngLat);
    if (out != null) malloc.free(out);
    _lngLatBuf = null;
    _outBuf = null;
  }

  /// Releases the native buffers. Call once, when the owner is torn down.
  void dispose() {
    _freeBuffers();
    _capacityPoints = 0;
    _lastCount = 0;
  }
}

/// Slots a pose occupies in an out buffer -- mirror of map-ffi's own
/// `POSE_SLOTS`, kept in sync by hand like [MapStatus]'s codes.
const int kMapPoseSlots = 5;

/// Ground corners `map_get_view` reports -- mirror of map-ffi's
/// `VIEW_QUAD_CORNERS` length. See [MapViewQuad] for which corners.
const int kMapViewQuadCorners = 4;

/// Slots `map_get_view` writes: a pose, then one lng/lat pair per corner.
const int kMapViewSlots = kMapPoseSlots + kMapViewQuadCorners * 2;

/// Camera pose snapshot: lng/lat/bearing/pitch in degrees, zoom as-is.
final class MapPose {
  const MapPose({
    required this.lng,
    required this.lat,
    required this.zoom,
    required this.bearing,
    required this.pitch,
  });

  final double lng;
  final double lat;
  final double zoom;

  /// Compass convention: 0 = north up, clockwise-positive (+90 faces east,
  /// putting east at the screen top and north at the screen left).
  final double bearing;
  final double pitch;
}

/// The one place that knows the [kMapPoseSlots] buffer layout `map_get_pose`
/// and `map_get_view` share -- everywhere else reads [MapPose] by name.
/// Indexed straight off the pointer: a typed-data view would allocate on
/// every tick's read.
MapPose _poseFromBuffer(Pointer<Double> buf) => MapPose(
  lng: buf[0],
  lat: buf[1],
  zoom: buf[2],
  bearing: buf[3],
  pitch: buf[4],
);

/// Reusable native buffer for `map_get_pose`: allocated once, freed in
/// [dispose] -- a per-tick read allocates nothing.
class MapPoseBuffer {
  final Pointer<Double> _buf = malloc<Double>(kMapPoseSlots);

  /// Reads `engine`'s current pose into the native buffer, returning it as a
  /// [MapPose], or null on failure (see [MapBindings.lastError]).
  MapPose? read(int engine) {
    final status = MapBindings.instance.mapGetPose(engine, _buf);
    if (status != MapStatus.ok) return null;
    return _poseFromBuffer(_buf);
  }

  /// Releases the native buffer. Call once, when the owner is torn down.
  void dispose() => malloc.free(_buf);
}

/// The ground the full viewport covers, as its four screen corners
/// unprojected to lng/lat degrees: (0,0), (w,0), (0,h), (w,h). Content
/// insets are not applied -- this is the whole texture's footprint, so it
/// matches a [MapBindings.mapUnprojectPoints] call on those same corners.
/// Named by screen position, not compass direction: bearing rotates which
/// way each corner faces.
final class MapViewQuad {
  const MapViewQuad({
    required this.topLeftLng,
    required this.topLeftLat,
    required this.topRightLng,
    required this.topRightLat,
    required this.bottomLeftLng,
    required this.bottomLeftLat,
    required this.bottomRightLng,
    required this.bottomRightLat,
  });

  final double topLeftLng;
  final double topLeftLat;
  final double topRightLng;
  final double topRightLat;
  final double bottomLeftLng;
  final double bottomLeftLat;
  final double bottomRightLng;
  final double bottomRightLat;
}

/// One `map_get_view` read: [pose] and [quad] taken from the same engine
/// call, so a consumer holding this can never pair a quad with a pose the
/// camera has since moved off.
final class MapView {
  const MapView(this.pose, this.quad);

  final MapPose pose;
  final MapViewQuad quad;
}

/// The one place that knows `map_get_view`'s corner layout -- the pose fills
/// the first [kMapPoseSlots], the quad's corners follow in screen order.
MapView _viewFromBuffer(Pointer<Double> buf) => MapView(
  _poseFromBuffer(buf),
  MapViewQuad(
    topLeftLng: buf[kMapPoseSlots],
    topLeftLat: buf[kMapPoseSlots + 1],
    topRightLng: buf[kMapPoseSlots + 2],
    topRightLat: buf[kMapPoseSlots + 3],
    bottomLeftLng: buf[kMapPoseSlots + 4],
    bottomLeftLat: buf[kMapPoseSlots + 5],
    bottomRightLng: buf[kMapPoseSlots + 6],
    bottomRightLat: buf[kMapPoseSlots + 7],
  ),
);

/// True when any slot in [buf] differs from [view]'s own value. Compared
/// field by field off the pointer so an unmoved camera costs no allocation.
bool _viewDiffersFromBuffer(Pointer<Double> buf, MapView view) {
  final pose = view.pose;
  final quad = view.quad;
  return buf[0] != pose.lng ||
      buf[1] != pose.lat ||
      buf[2] != pose.zoom ||
      buf[3] != pose.bearing ||
      buf[4] != pose.pitch ||
      buf[kMapPoseSlots] != quad.topLeftLng ||
      buf[kMapPoseSlots + 1] != quad.topLeftLat ||
      buf[kMapPoseSlots + 2] != quad.topRightLng ||
      buf[kMapPoseSlots + 3] != quad.topRightLat ||
      buf[kMapPoseSlots + 4] != quad.bottomLeftLng ||
      buf[kMapPoseSlots + 5] != quad.bottomLeftLat ||
      buf[kMapPoseSlots + 6] != quad.bottomRightLng ||
      buf[kMapPoseSlots + 7] != quad.bottomRightLat;
}

/// Reusable native buffer for `map_get_view`: allocated once, freed in
/// [dispose].
class MapViewBuffer {
  final Pointer<Double> _buf = malloc<Double>(kMapViewSlots);

  /// Reads `engine`'s pose and view quad. Returns [previous] itself when the
  /// camera hasn't moved -- so `identical(result, previous)` is the publish
  /// gate, and an unmoved tick builds no [MapView] at all. Null means the
  /// read failed (see [MapBindings.lastError]).
  MapView? read(int engine, MapView? previous) {
    final status = MapBindings.instance.mapGetView(engine, _buf);
    if (status != MapStatus.ok) return null;
    if (previous != null && !_viewDiffersFromBuffer(_buf, previous)) {
      return previous;
    }
    return _viewFromBuffer(_buf);
  }

  /// Releases the native buffer. Call once, when the owner is torn down.
  void dispose() => malloc.free(_buf);
}
