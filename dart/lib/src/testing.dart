/// Test seam for `MapPatina`: swap [MapBindings.instance] for
/// [RecordingMapBindings] to exercise the widget under `flutter_tester`, off
/// real Android/iOS bindings. Not exported from the main `map_patina.dart`
/// barrel -- import `package:map_patina/testing.dart` explicitly, test code
/// only.
///
/// This library ships [RecordingMapBindings] only -- no pump/attach helper.
/// `flutter_test` is a `dev_dependency` of this package, not a regular one,
/// so nothing under `lib/` may import it (a package resolved through `lib/`
/// is pulled in for every consumer, not just test runs). This package's own
/// widget tests keep their pump helper in `dart/test/pump_map_patina.dart`;
/// host apps copy the recipe below into their own test support instead of
/// importing one from here.
///
/// Live-engine recipe: `FfiMapBindings`'s library open throws the moment
/// it's constructed off-device, so production bindings are never reachable
/// under `flutter_tester` -- set [MapBindings.instance] to a
/// [RecordingMapBindings] before anything touches it (assigning
/// `MapBindings.instance` from outside a `test/`-path file needs `// ignore:
/// invalid_use_of_visible_for_testing_member`, the analyzer's
/// `@visibleForTesting` check only recognizes `test/`-path or
/// `_test.dart`-suffixed files). `MapPatina`'s lifecycle `MethodChannel`
/// (`patina-map/lifecycle`) already no-ops harmlessly under
/// `flutter_tester` (no host on the other end, null replies) -- drive the
/// widget's incoming-call handler directly to attach a "live" engine:
/// ```dart
/// MapBindings.instance = RecordingMapBindings(); // or your own fake
/// await tester.pumpWidget(myMapPatinaTestHarness);
/// await tester.binding.defaultBinaryMessenger.handlePlatformMessage(
///   'patina-map/lifecycle',
///   const StandardMethodCodec().encodeMethodCall(
///     MethodCall('engineCreated', {'enginePtr': 0x1, 'textureId': 0}),
///   ),
///   (_) {},
/// );
/// await tester.pump();
/// ```
/// `surfaceDestroyed` (no arguments) drives the teardown half of the same
/// handler, for tests exercising engine recreation.
library;

import 'dart:ffi';
import 'dart:typed_data' show Float32List, Uint8List;
import 'dart:ui' show Color;

import 'bindings.dart';
import 'hulls.dart';
import 'location.dart';
import 'patina.dart';
import 'style.dart';

/// One [RecordingMapBindings] call, in call order: method name + its
/// arguments.
final class RecordedCall {
  const RecordedCall(this.method, this.args);

  final String method;
  final Map<String, Object?> args;

  @override
  String toString() => '$method($args)';
}

/// Test double for [MapBindings]. POLICY (Oscar-approved -- keep it this
/// way): this is a DUMB RECORDER, nothing more. Every method logs its call
/// into [calls], returns [MapStatus.ok], and -- for the buffer-writing set
/// ([mapGetPose], [mapGetView], [mapProjectPoints], [mapUnprojectPoints]) --
/// serves a fixed canned buffer. It never simulates engine behaviour: no
/// state-dependent poses, no camera math, no gesture logic. A test that
/// needs behaviour drives `MapPatina`'s real callback surface (gestures,
/// setters) and asserts on [calls] or the widget's own public state -- never
/// on invented physics reverse-engineered into this fake.
class RecordingMapBindings implements MapBindings {
  RecordingMapBindings({
    this.cannedPose = const MapPose(
      lng: 0,
      lat: 0,
      zoom: 14.5,
      bearing: 0,
      pitch: 0,
    ),
    this.cannedViewQuad = const MapViewQuad(
      topLeftLng: 0,
      topLeftLat: 0,
      topRightLng: 0,
      topRightLat: 0,
      bottomLeftLng: 0,
      bottomLeftLat: 0,
      bottomRightLng: 0,
      bottomRightLat: 0,
    ),
    this.cannedProjection = const [0.0, 0.0],
    this.cannedUnprojection = const [0.0, 0.0],
    this.cannedDotVertices = const [0.0, 0.0],
    this.cannedConeVertices = const [0.0, 0.0],
    this.cannedFit = const (lng: 0.0, lat: 0.0, zoom: 16.0),
    this.cannedNextWakeMs = -1,
    this.cannedLastError = '',
  });

  /// Every call this fake has seen, in order.
  final List<RecordedCall> calls = [];

  /// Pose [mapGetPose] and [mapGetView] write on every call -- fixed, never
  /// derived from prior calls.
  MapPose cannedPose;

  /// Ground quad [mapGetView] writes after the pose -- fixed, never solved
  /// from [cannedPose] or the viewport.
  MapViewQuad cannedViewQuad;

  /// Flat x/y pairs [mapProjectPoints] cycles through into the caller's
  /// buffer -- repeats if the requested count exceeds its length.
  List<double> cannedProjection;

  /// Flat lng/lat pairs [mapUnprojectPoints] cycles through, same rule as
  /// [cannedProjection].
  List<double> cannedUnprojection;

  /// Flat x/y pairs [mapGetLocationVertices] cycles through into the dot
  /// buffer, same rule as [cannedProjection].
  List<double> cannedDotVertices;

  /// Flat x/y pairs [mapGetLocationVertices] cycles through into the cone
  /// buffer, same rule as [cannedProjection].
  List<double> cannedConeVertices;

  /// Pose [mapCameraToFit] writes on every call -- fixed, never solved from
  /// the bounds or cards it was handed.
  ({double lng, double lat, double zoom}) cannedFit;

  /// Value [mapNextWakeMs] returns on every call.
  int cannedNextWakeMs;

  /// Value [lastError] returns on every call.
  String cannedLastError;

  void _record(String method, Map<String, Object?> args) =>
      calls.add(RecordedCall(method, args));

  void _writeFlatPairs(Pointer<Double> out, int count, List<double> canned) {
    final view = out.asTypedList(count * 2);
    if (canned.isEmpty) {
      view.fillRange(0, count * 2, 0.0);
      return;
    }
    for (var i = 0; i < count * 2; i++) {
      view[i] = canned[i % canned.length];
    }
  }

  @override
  int mapRender(int engine) {
    _record('mapRender', {'engine': engine});
    return MapStatus.ok;
  }

  @override
  int mapResize(int engine, int width, int height, double dpr) {
    _record('mapResize', {
      'engine': engine,
      'width': width,
      'height': height,
      'dpr': dpr,
    });
    return MapStatus.ok;
  }

  @override
  int mapNextWakeMs(int engine) {
    _record('mapNextWakeMs', {'engine': engine});
    return cannedNextWakeMs;
  }

  void _writeCannedPose(Pointer<Double> out) {
    final slots = out.asTypedList(kMapPoseSlots);
    slots[0] = cannedPose.lng;
    slots[1] = cannedPose.lat;
    slots[2] = cannedPose.zoom;
    slots[3] = cannedPose.bearing;
    slots[4] = cannedPose.pitch;
  }

  @override
  int mapGetPose(int engine, Pointer<Double> out) {
    _record('mapGetPose', {'engine': engine});
    _writeCannedPose(out);
    return MapStatus.ok;
  }

  @override
  int mapGetView(int engine, Pointer<Double> out) {
    _record('mapGetView', {'engine': engine});
    _writeCannedPose(out);
    final slots = out.asTypedList(kMapViewSlots);
    slots[kMapPoseSlots] = cannedViewQuad.topLeftLng;
    slots[kMapPoseSlots + 1] = cannedViewQuad.topLeftLat;
    slots[kMapPoseSlots + 2] = cannedViewQuad.topRightLng;
    slots[kMapPoseSlots + 3] = cannedViewQuad.topRightLat;
    slots[kMapPoseSlots + 4] = cannedViewQuad.bottomLeftLng;
    slots[kMapPoseSlots + 5] = cannedViewQuad.bottomLeftLat;
    slots[kMapPoseSlots + 6] = cannedViewQuad.bottomRightLng;
    slots[kMapPoseSlots + 7] = cannedViewQuad.bottomRightLat;
    return MapStatus.ok;
  }

  @override
  int mapSetCamera(
    int engine, {
    double? lng,
    double? lat,
    double? zoom,
    double? bearing,
    double? pitch,
    required double durationS,
  }) {
    _record('mapSetCamera', {
      'engine': engine,
      'lng': lng,
      'lat': lat,
      'zoom': zoom,
      'bearing': bearing,
      'pitch': pitch,
      'durationS': durationS,
    });
    return MapStatus.ok;
  }

  @override
  int mapFling(
    int engine, {
    double panX = 0.0,
    double panY = 0.0,
    double bearing = 0.0,
    double zoom = 0.0,
    double pitch = 0.0,
  }) {
    _record('mapFling', {
      'engine': engine,
      'panX': panX,
      'panY': panY,
      'bearing': bearing,
      'zoom': zoom,
      'pitch': pitch,
    });
    return MapStatus.ok;
  }

  @override
  int mapSetInsets(
    int engine, {
    required double top,
    required double right,
    required double bottom,
    required double left,
  }) {
    _record('mapSetInsets', {
      'engine': engine,
      'top': top,
      'right': right,
      'bottom': bottom,
      'left': left,
    });
    return MapStatus.ok;
  }

  @override
  int mapSetStyle(int engine, Float32List colors) {
    _record('mapSetStyle', {'engine': engine, 'colors': colors.toList()});
    return MapStatus.ok;
  }

  @override
  int mapSetTheme(int engine, MapTheme theme) {
    _record('mapSetTheme', {'engine': engine, 'theme': theme});
    return MapStatus.ok;
  }

  @override
  int mapSetBaseColor(int engine, Color color) {
    _record('mapSetBaseColor', {'engine': engine, 'color': color});
    return MapStatus.ok;
  }

  @override
  int mapSetLocation(
    int engine, {
    required double lng,
    required double lat,
    required double accuracyM,
    double? headingDeg,
  }) {
    _record('mapSetLocation', {
      'engine': engine,
      'lng': lng,
      'lat': lat,
      'accuracyM': accuracyM,
      'headingDeg': headingDeg,
    });
    return MapStatus.ok;
  }

  @override
  int mapClearLocation(int engine) {
    _record('mapClearLocation', {'engine': engine});
    return MapStatus.ok;
  }

  @override
  int mapSetLocationVisible(int engine, bool visible) {
    _record('mapSetLocationVisible', {'engine': engine, 'visible': visible});
    return MapStatus.ok;
  }

  @override
  int mapGetLocationVertices(
    int engine,
    Pointer<Double> dotOut,
    Pointer<Double> coneOut,
  ) {
    _record('mapGetLocationVertices', {'engine': engine});
    _writeFlatPairs(dotOut, kLocationDotVertexCount, cannedDotVertices);
    _writeFlatPairs(coneOut, kLocationConeVertexCount, cannedConeVertices);
    return MapStatus.ok;
  }

  @override
  int mapSetPatinaCells(int engine, List<PatinaCell> cells) {
    _record('mapSetPatinaCells', {'engine': engine, 'cells': cells});
    return MapStatus.ok;
  }

  @override
  int mapSetHulls(int engine, List<Hull> hulls) {
    _record('mapSetHulls', {'engine': engine, 'hulls': hulls});
    return MapStatus.ok;
  }

  @override
  int mapSetHullStyles(int engine, List<HullStyle> styles) {
    _record('mapSetHullStyles', {'engine': engine, 'styles': styles});
    return MapStatus.ok;
  }

  @override
  int mapSetShapes(int engine, Uint8List bytes) {
    _record('mapSetShapes', {'engine': engine, 'bytes': bytes});
    return MapStatus.ok;
  }

  @override
  void mapDestroy(int engine) {
    _record('mapDestroy', {'engine': engine});
  }

  @override
  String lastError() {
    _record('lastError', const {});
    return cannedLastError;
  }

  @override
  int mapSetTileSource(int engine, String cacheDir, String apiKey) {
    _record('mapSetTileSource', {
      'engine': engine,
      'cacheDir': cacheDir,
      'apiKey': apiKey,
    });
    return MapStatus.ok;
  }

  @override
  int mapTouch(int engine, int id, int phase, double x, double y, double t) {
    _record('mapTouch', {
      'engine': engine,
      'id': id,
      'phase': phase,
      'x': x,
      'y': y,
      't': t,
    });
    return MapStatus.ok;
  }

  @override
  int mapProjectPoints(
    int engine,
    Pointer<Double> lngLat,
    int count,
    Pointer<Double> out,
  ) {
    _record('mapProjectPoints', {
      'engine': engine,
      'count': count,
      'lngLat': lngLat.asTypedList(count * 2).toList(),
    });
    _writeFlatPairs(out, count, cannedProjection);
    return MapStatus.ok;
  }

  @override
  int mapUnprojectPoints(
    int engine,
    Pointer<Double> screenXy,
    int count,
    Pointer<Double> out,
  ) {
    _record('mapUnprojectPoints', {
      'engine': engine,
      'count': count,
      'screenXy': screenXy.asTypedList(count * 2).toList(),
    });
    _writeFlatPairs(out, count, cannedUnprojection);
    return MapStatus.ok;
  }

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
  ) {
    _record('mapCameraToFit', {
      'engine': engine,
      'bounds': [minLng, minLat, maxLng, maxLat],
      'cardCount': cardCount,
      'cards': cardCount == 0
          ? const <double>[]
          : cards.asTypedList(cardCount * 4).toList(),
      'padding': padPx,
      'insets': [insetTop, insetRight, insetBottom, insetLeft],
      'bearing': bearingDeg,
      'pitch': pitchDeg,
    });
    final buffer = out.asTypedList(3);
    buffer[0] = cannedFit.lng;
    buffer[1] = cannedFit.lat;
    buffer[2] = cannedFit.zoom;
    return MapStatus.ok;
  }

  @override
  int mapSetPerfLogging(int engine, bool enabled) {
    _record('mapSetPerfLogging', {'engine': engine, 'enabled': enabled});
    return MapStatus.ok;
  }

  @override
  int mapSetPerfLogPath(int engine, String path) {
    _record('mapSetPerfLogPath', {'engine': engine, 'path': path});
    return MapStatus.ok;
  }
}
