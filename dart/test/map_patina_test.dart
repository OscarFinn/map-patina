// Widget-level tests for MapPatina, running entirely under flutter_tester
// via the map_patina/testing.dart seam (see that file's doc comment) --
// package:map_patina/src/bindings.dart's MapBindings.instance is swapped for
// a RecordingMapBindings before anything touches a real library.
//
// Event timeStamps are supplied explicitly (TestGesture defaults every
// timeStamp to Duration.zero) so tap/long-press duration comparisons are
// deterministic; tester.pump(duration) separately advances the fake clock
// the widget's long-press Timer is scheduled against.
library;

import 'dart:typed_data' show Float64List;

import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:map_patina/map_patina.dart';
import 'package:map_patina/testing.dart';

import 'pump_map_patina.dart';

// Mirrors MapPatinaState's private tap/long-press thresholds by hand (same
// convention as bindings.dart mirroring map-ffi's error codes).
const Duration _longPressDuration = Duration(milliseconds: 500);

void main() {
  group('tap and long-press detection', () {
    testWidgets('clean tap fires onTap at the down position', (tester) async {
      Offset? tapped;
      const downPosition = Offset(50, 50);
      await pumpMapPatina(
        tester,
        MapPatina(cacheDir: 'cache', apiKey: 'key', onTap: (p) => tapped = p),
      );

      final gesture = await tester.createGesture();
      await gesture.down(downPosition, timeStamp: Duration.zero);
      await tester.pump();
      await gesture.up(timeStamp: const Duration(milliseconds: 50));
      await tester.pump();

      expect(tapped, downPosition);
    });

    testWidgets('slow press past the tap duration fires nothing', (
      tester,
    ) async {
      Offset? tapped;
      Offset? longPressed;
      const downPosition = Offset(50, 50);
      await pumpMapPatina(
        tester,
        MapPatina(
          cacheDir: 'cache',
          apiKey: 'key',
          onTap: (p) => tapped = p,
          onLongPress: (p) => longPressed = p,
        ),
      );

      final gesture = await tester.createGesture();
      await gesture.down(downPosition, timeStamp: Duration.zero);
      await tester.pump();
      // Under the long-press threshold (500ms) so it hasn't fired, but past
      // the tap threshold (300ms).
      await tester.pump(const Duration(milliseconds: 350));
      await gesture.up(timeStamp: const Duration(milliseconds: 350));
      await tester.pump();

      expect(tapped, isNull);
      expect(longPressed, isNull);
    });

    testWidgets('a drag past the travel threshold fires nothing', (
      tester,
    ) async {
      Offset? tapped;
      Offset? longPressed;
      const downPosition = Offset(50, 50);
      await pumpMapPatina(
        tester,
        MapPatina(
          cacheDir: 'cache',
          apiKey: 'key',
          onTap: (p) => tapped = p,
          onLongPress: (p) => longPressed = p,
        ),
      );

      final gesture = await tester.createGesture();
      await gesture.down(downPosition, timeStamp: Duration.zero);
      await tester.pump();
      // Well past the 8px stillness gate.
      await gesture.moveTo(
        downPosition + const Offset(40, 0),
        timeStamp: const Duration(milliseconds: 20),
      );
      await tester.pump();
      await gesture.up(timeStamp: const Duration(milliseconds: 40));
      await tester.pump();

      expect(tapped, isNull);
      expect(longPressed, isNull);
    });

    testWidgets('a second pointer touching down cancels the episode', (
      tester,
    ) async {
      Offset? tapped;
      Offset? longPressed;
      const downPosition = Offset(50, 50);
      await pumpMapPatina(
        tester,
        MapPatina(
          cacheDir: 'cache',
          apiKey: 'key',
          onTap: (p) => tapped = p,
          onLongPress: (p) => longPressed = p,
        ),
      );

      final first = await tester.createGesture(pointer: 1);
      final second = await tester.createGesture(pointer: 2);
      await first.down(downPosition, timeStamp: Duration.zero);
      await tester.pump();
      await second.down(
        downPosition + const Offset(60, 0),
        timeStamp: const Duration(milliseconds: 5),
      );
      await tester.pump();
      await first.up(timeStamp: const Duration(milliseconds: 30));
      await second.up(timeStamp: const Duration(milliseconds: 35));
      await tester.pump();

      expect(tapped, isNull);
      expect(longPressed, isNull);
    });

    testWidgets('holding past the long-press duration fires onLongPress and '
        'swallows the tap', (tester) async {
      Offset? tapped;
      Offset? longPressed;
      const downPosition = Offset(50, 50);
      await pumpMapPatina(
        tester,
        MapPatina(
          cacheDir: 'cache',
          apiKey: 'key',
          onTap: (p) => tapped = p,
          onLongPress: (p) => longPressed = p,
        ),
      );

      final gesture = await tester.createGesture();
      await gesture.down(downPosition, timeStamp: Duration.zero);
      await tester.pump();
      await tester.pump(_longPressDuration + const Duration(milliseconds: 1));

      expect(longPressed, downPosition);

      await gesture.up(timeStamp: _longPressDuration);
      await tester.pump();

      expect(tapped, isNull, reason: 'a fired long-press swallows the tap');
    });
  });

  group('reapply on engine recreation', () {
    testWidgets('cached setters replay against the recreated engine', (
      tester,
    ) async {
      final bindings = RecordingMapBindings();
      final key = GlobalKey<MapPatinaState>();
      await pumpMapPatina(
        tester,
        MapPatina(key: key, cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
        enginePtr: 1,
      );

      final state = key.currentState!;
      state.setInsets(const EdgeInsets.all(10));
      state.setBaseColor(const Color(0xFF112233));
      state.setTheme(const MapTheme(target: Color(0xFF000000)));
      state.setPatinaCells([
        PatinaCell(ring: Float64List.fromList([0, 0, 1, 0, 1, 1]), strength: 5),
      ]);
      state.setHulls([Hull.circle(0, 0, 5)]);
      state.setHullStyles([HullStyle(edge: const Color(0xFFFF0000))]);

      bindings.calls.clear();

      // Simulate the host tearing the surface down and recreating it with a
      // new engine handle -- the recipe MapPatinaState._onLifecycleCall
      // documents for engineCreated/surfaceDestroyed.
      await sendLifecycle(tester, 'surfaceDestroyed', const {});
      await sendLifecycle(tester, 'engineCreated', const {
        'enginePtr': 2,
        'textureId': 0,
      });
      await tester.pump();

      Object? engineArgOf(String method) =>
          bindings.calls.firstWhere((c) => c.method == method).args['engine'];

      expect(engineArgOf('mapSetInsets'), 2);
      expect(engineArgOf('mapSetBaseColor'), 2);
      expect(engineArgOf('mapSetTheme'), 2);
      expect(engineArgOf('mapSetPatinaCells'), 2);
      expect(engineArgOf('mapSetHulls'), 2);
      expect(engineArgOf('mapSetHullStyles'), 2);
    });
  });

  group('unprojectPoints', () {
    testWidgets('shape: forwards screen pairs and returns the canned '
        'lng/lat pairs', (tester) async {
      final bindings = RecordingMapBindings(cannedUnprojection: [12.5, 34.5]);
      final key = GlobalKey<MapPatinaState>();
      await pumpMapPatina(
        tester,
        MapPatina(key: key, cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
        enginePtr: 7,
      );

      final result = key.currentState!.unprojectPoints(
        Float64List.fromList([10, 20, 30, 40]),
      );

      expect(result, isNotNull);
      expect(result, Float64List.fromList([12.5, 34.5, 12.5, 34.5]));

      final call = bindings.calls.singleWhere(
        (c) => c.method == 'mapUnprojectPoints',
      );
      expect(call.args['engine'], 7);
      expect(call.args['count'], 2);
      expect(call.args['screenXy'], [10.0, 20.0, 30.0, 40.0]);
    });

    testWidgets('returns null with no live engine', (tester) async {
      final key = GlobalKey<MapPatinaState>();
      await pumpMapPatina(
        tester,
        MapPatina(key: key, cacheDir: 'cache', apiKey: 'key'),
        attachEngine: false,
      );

      final result = key.currentState!.unprojectPoints(
        Float64List.fromList([10, 20]),
      );

      expect(result, isNull);
    });
  });

  group('hullCaptureStats', () {
    testWidgets('shape: forwards the last setHulls count and returns the '
        'canned per-hull records plus counts', (tester) async {
      final bindings = RecordingMapBindings(
        cannedHullCaptures: const [
          HullCapture(
            captured: true,
            effectiveTraceM: 1.5,
            worstMissM: 0.0,
            relaxedCount: 0,
          ),
          HullCapture(
            captured: false,
            effectiveTraceM: 2.0,
            worstMissM: 0.3,
            relaxedCount: 2,
          ),
        ],
        cannedHullCapturedCount: 1,
        cannedHullTotalCount: 2,
      );
      final key = GlobalKey<MapPatinaState>();
      await pumpMapPatina(
        tester,
        MapPatina(key: key, cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
        enginePtr: 9,
      );

      key.currentState!.setHulls([
        Hull.circle(0, 0, 5),
        Hull.circle(1, 1, 5),
      ]);

      final result = key.currentState!.hullCaptureStats();

      expect(result, isNotNull);
      expect(result!.captured, 1);
      expect(result.total, 2);
      expect(result.perHull, hasLength(2));
      expect(result.perHull[0].captured, isTrue);
      expect(result.perHull[0].effectiveTraceM, 1.5);
      expect(result.perHull[1].captured, isFalse);
      expect(result.perHull[1].worstMissM, closeTo(0.3, 1e-6));
      expect(result.perHull[1].relaxedCount, 2);

      final call = bindings.calls.singleWhere(
        (c) => c.method == 'mapGetHullCaptureStats',
      );
      expect(call.args['engine'], 9);
      expect(call.args['hullCount'], 2);
    });

    testWidgets('hullCount is 0 before any setHulls call', (tester) async {
      final bindings = RecordingMapBindings();
      final key = GlobalKey<MapPatinaState>();
      await pumpMapPatina(
        tester,
        MapPatina(key: key, cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
        enginePtr: 3,
      );

      final result = key.currentState!.hullCaptureStats();

      expect(result, isNotNull);
      expect(result!.perHull, isEmpty);
      final call = bindings.calls.singleWhere(
        (c) => c.method == 'mapGetHullCaptureStats',
      );
      expect(call.args['hullCount'], 0);
    });

    testWidgets('returns null with no live engine', (tester) async {
      final key = GlobalKey<MapPatinaState>();
      await pumpMapPatina(
        tester,
        MapPatina(key: key, cacheDir: 'cache', apiKey: 'key'),
        attachEngine: false,
      );

      expect(key.currentState!.hullCaptureStats(), isNull);
    });
  });
}
