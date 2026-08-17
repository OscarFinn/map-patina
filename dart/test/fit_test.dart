// Tests for the camera-fit input types and the MapPatinaState wrapper that
// marshals them across the FFI. The solve itself is map-core's, tested there
// against the real projection; what's checked here is that the app's
// arguments reach the boundary intact and that the result comes back.
library;

import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:map_patina/map_patina.dart';
import 'package:map_patina/testing.dart';

import 'pump_map_patina.dart';

void main() {
  group('FitBounds.around', () {
    test('boxes a set of points', () {
      final bounds = FitBounds.around([1.0, 2.0, -3.0, 5.0, 0.5, -1.0])!;
      expect(bounds.minLng, -3.0);
      expect(bounds.maxLng, 1.0);
      expect(bounds.minLat, -1.0);
      expect(bounds.maxLat, 5.0);
    });

    test('returns null when a set has no span on either axis', () {
      expect(FitBounds.around([1.0, 2.0]), isNull);
      expect(FitBounds.around([1.0, 2.0, 1.0, 5.0]), isNull, reason: 'flat lng');
      expect(FitBounds.around([1.0, 2.0, 4.0, 2.0]), isNull, reason: 'flat lat');
      expect(FitBounds.around(const []), isNull);
    });

    test('ignores a trailing unpaired coordinate', () {
      final bounds = FitBounds.around([1.0, 2.0, 3.0, 4.0, 99.0])!;
      expect(bounds.maxLng, 3.0);
    });
  });

  group('FitBounds.expandedByMetres', () {
    test('zero expansion returns the same box', () {
      const bounds = FitBounds(
        minLng: -1,
        minLat: -1,
        maxLng: 1,
        maxLat: 1,
      );
      final grown = bounds.expandedByMetres(0);
      expect(grown.minLng, bounds.minLng);
      expect(grown.maxLat, bounds.maxLat);
    });

    test('grows every side and never shrinks one', () {
      const bounds = FitBounds(minLng: -1, minLat: -1, maxLng: 1, maxLat: 1);
      final grown = bounds.expandedByMetres(1000);
      expect(grown.minLng, lessThan(bounds.minLng));
      expect(grown.minLat, lessThan(bounds.minLat));
      expect(grown.maxLng, greaterThan(bounds.maxLng));
      expect(grown.maxLat, greaterThan(bounds.maxLat));
    });

    test('lng grows faster than lat away from the equator', () {
      const equator = FitBounds(minLng: -1, minLat: -1, maxLng: 1, maxLat: 1);
      const northern = FitBounds(minLng: -1, minLat: 59, maxLng: 1, maxLat: 61);

      final atEquator = equator.expandedByMetres(1000);
      final upNorth = northern.expandedByMetres(1000);

      final equatorLngGrowth = atEquator.maxLng - equator.maxLng;
      final northLngGrowth = upNorth.maxLng - northern.maxLng;
      expect(northLngGrowth, greaterThan(equatorLngGrowth));

      // Latitude degrees are the same length everywhere, so that side of the
      // expansion must not move with the box.
      expect(
        atEquator.maxLat - equator.maxLat,
        closeTo(upNorth.maxLat - northern.maxLat, 1e-12),
      );
    });
  });

  group('cameraToFit', () {
    const bounds = FitBounds(
      minLng: -0.001,
      minLat: -0.001,
      maxLng: 0.001,
      maxLat: 0.001,
    );

    testWidgets('returns null with no live engine', (tester) async {
      final bindings = RecordingMapBindings();
      await pumpMapPatina(
        tester,
        const MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
        attachEngine: false,
      );

      final state = tester.state<MapPatinaState>(find.byType(MapPatina));
      expect(state.cameraToFit(bounds: bounds), isNull);
      expect(
        bindings.calls.where((c) => c.method == 'mapCameraToFit'),
        isEmpty,
      );
    });

    testWidgets('returns the engine-solved pose', (tester) async {
      final bindings = RecordingMapBindings()
        ..cannedFit = (lng: 12.5, lat: -3.25, zoom: 18.75);
      await pumpMapPatina(
        tester,
        const MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
      );

      final state = tester.state<MapPatinaState>(find.byType(MapPatina));
      final fit = state.cameraToFit(bounds: bounds);
      expect(fit, isNotNull);
      expect(fit!.lng, 12.5);
      expect(fit.lat, -3.25);
      expect(fit.zoom, 18.75);
    });

    testWidgets('passes bounds, cards and padding through', (tester) async {
      final bindings = RecordingMapBindings();
      await pumpMapPatina(
        tester,
        const MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
      );

      final state = tester.state<MapPatinaState>(find.byType(MapPatina));
      state.cameraToFit(
        bounds: bounds,
        cards: const [
          FitCardBox(lng: 1, lat: 2, width: 176, height: 88),
          FitCardBox(lng: 3, lat: 4, width: 80, height: 112),
        ],
        padding: 7,
      );

      final call = bindings.calls.lastWhere((c) => c.method == 'mapCameraToFit');
      expect(call.args['bounds'], [-0.001, -0.001, 0.001, 0.001]);
      expect(call.args['cardCount'], 2);
      expect(call.args['cards'], [1, 2, 176, 88, 3, 4, 80, 112]);
      expect(call.args['padding'], 7.0);
    });

    testWidgets('omitted insets and pose cross as NaN', (tester) async {
      final bindings = RecordingMapBindings();
      await pumpMapPatina(
        tester,
        const MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
      );

      final state = tester.state<MapPatinaState>(find.byType(MapPatina));
      state.cameraToFit(bounds: bounds);

      final call = bindings.calls.lastWhere((c) => c.method == 'mapCameraToFit');
      expect((call.args['insets']! as List).every((v) => (v as double).isNaN), isTrue);
      expect((call.args['bearing']! as double).isNaN, isTrue);
      expect((call.args['pitch']! as double).isNaN, isTrue);
      expect(call.args['cardCount'], 0);
    });

    testWidgets('given insets and pose cross as values', (tester) async {
      final bindings = RecordingMapBindings();
      await pumpMapPatina(
        tester,
        const MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
      );

      final state = tester.state<MapPatinaState>(find.byType(MapPatina));
      state.cameraToFit(
        bounds: bounds,
        insets: const EdgeInsets.fromLTRB(10, 20, 30, 40),
        bearing: 137,
        pitch: 0,
      );

      final call = bindings.calls.lastWhere((c) => c.method == 'mapCameraToFit');
      // Wire order is top, right, bottom, left -- map_set_insets' own.
      expect(call.args['insets'], [20.0, 30.0, 40.0, 10.0]);
      expect(call.args['bearing'], 137.0);
      expect(call.args['pitch'], 0.0);
    });
  });
}
