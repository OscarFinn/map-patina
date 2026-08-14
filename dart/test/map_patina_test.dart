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

  group('marker projection identity + off-tick reprojection', () {
    final pointsA = Float64List.fromList([1, 1]);
    final pointsB = Float64List.fromList([2, 2, 3, 3]);

    testWidgets(
      'markerPoints change while idle triggers exactly one project call '
      'and no render',
      (tester) async {
        final bindings = RecordingMapBindings();
        final key = GlobalKey<MapPatinaState>();
        await pumpMapPatina(
          tester,
          MapPatina(
            key: key,
            cacheDir: 'cache',
            apiKey: 'key',
            markerPoints: pointsA,
          ),
          bindings: bindings,
        );
        expect(key.currentState!.isTicking, isFalse, reason: 'canned mapRender '
            'always reports idle, so the first tick stops the ticker');

        bindings.calls.clear();

        await tester.pumpWidget(
          MediaQuery(
            data: MediaQueryData.fromView(tester.view),
            child: Directionality(
              textDirection: TextDirection.ltr,
              child: MapPatina(
                key: key,
                cacheDir: 'cache',
                apiKey: 'key',
                markerPoints: pointsB,
              ),
            ),
          ),
        );
        await tester.pump();

        final projectCalls = bindings.calls
            .where((c) => c.method == 'mapProjectPoints')
            .toList();
        expect(projectCalls, hasLength(1));
        expect(projectCalls.single.args['count'], pointsB.length ~/ 2);
        expect(bindings.calls.any((c) => c.method == 'mapRender'), isFalse);
      },
    );

    testWidgets('rebuild with the identical list object does not reproject', (
      tester,
    ) async {
      final bindings = RecordingMapBindings();
      final key = GlobalKey<MapPatinaState>();
      await pumpMapPatina(
        tester,
        MapPatina(
          key: key,
          cacheDir: 'cache',
          apiKey: 'key',
          markerPoints: pointsA,
        ),
        bindings: bindings,
      );

      bindings.calls.clear();

      await tester.pumpWidget(
        MediaQuery(
          data: MediaQueryData.fromView(tester.view),
          child: Directionality(
            textDirection: TextDirection.ltr,
            child: MapPatina(
              key: key,
              cacheDir: 'cache',
              apiKey: 'key',
              markerPoints: pointsA, // same object, not a copy
            ),
          ),
        ),
      );
      await tester.pump();

      expect(
        bindings.calls.any((c) => c.method == 'mapProjectPoints'),
        isFalse,
      );
    });

    testWidgets('change to null publishes null projections without a '
        'project call', (tester) async {
      final bindings = RecordingMapBindings();
      final key = GlobalKey<MapPatinaState>();
      await pumpMapPatina(
        tester,
        MapPatina(
          key: key,
          cacheDir: 'cache',
          apiKey: 'key',
          markerPoints: pointsA,
        ),
        bindings: bindings,
      );

      bindings.calls.clear();

      await tester.pumpWidget(
        MediaQuery(
          data: MediaQueryData.fromView(tester.view),
          child: Directionality(
            textDirection: TextDirection.ltr,
            child: MapPatina(key: key, cacheDir: 'cache', apiKey: 'key'),
          ),
        ),
      );
      await tester.pump();

      expect(
        bindings.calls.any((c) => c.method == 'mapProjectPoints'),
        isFalse,
      );
      expect(key.currentState!.projections.value, isNull);
    });

    testWidgets('change before engineCreated is a no-op', (tester) async {
      final bindings = RecordingMapBindings();
      final key = GlobalKey<MapPatinaState>();
      await pumpMapPatina(
        tester,
        MapPatina(
          key: key,
          cacheDir: 'cache',
          apiKey: 'key',
          markerPoints: pointsA,
        ),
        bindings: bindings,
        attachEngine: false,
      );

      await tester.pumpWidget(
        MediaQuery(
          data: MediaQueryData.fromView(tester.view),
          child: Directionality(
            textDirection: TextDirection.ltr,
            child: MapPatina(
              key: key,
              cacheDir: 'cache',
              apiKey: 'key',
              markerPoints: pointsB,
            ),
          ),
        ),
      );
      await tester.pump();

      expect(
        bindings.calls.any((c) => c.method == 'mapProjectPoints'),
        isFalse,
      );
      expect(key.currentState!.projections.value, isNull);
    });

    testWidgets(
      'published projections carry the token of the list they were '
      'computed from, including the delayed-slot case',
      (tester) async {
        final bindings = RecordingMapBindings();
        final key = GlobalKey<MapPatinaState>();
        await pumpMapPatina(
          tester,
          MapPatina(
            key: key,
            cacheDir: 'cache',
            apiKey: 'key',
            markerPoints: pointsA,
          ),
          bindings: bindings,
        );
        // First tick published nothing yet (no previous slot) -- see
        // MapPatinaState.projections' doc.
        expect(key.currentState!.projections.value, isNull);

        // Record every publish from here on, in order -- both the tick's
        // own publish and (separately, this test host is idle by the time
        // its build phase runs, so didUpdateWidget's off-tick path also
        // fires in the same pump) the off-tick one that follows it.
        final seen = <MarkerProjection?>[];
        key.currentState!.projections.addListener(
          () => seen.add(key.currentState!.projections.value),
        );

        // Restart the ticker WITHOUT going through didUpdateWidget's
        // off-tick path -- a camera write is a plain wake, same as touch.
        key.currentState!.setCamera(lng: 1, ease: null);
        expect(key.currentState!.isTicking, isTrue);

        // A pumped frame runs its due tick BEFORE build (the Ticker fires
        // first), so this tick still sees widget.markerPoints == pointsA
        // and publishes the OTHER slot -- pointsA's own positions, tagged
        // with pointsA's own token -- even though build (right after, same
        // pump) is about to swap the widget to pointsB.
        await tester.pumpWidget(
          MediaQuery(
            data: MediaQueryData.fromView(tester.view),
            child: Directionality(
              textDirection: TextDirection.ltr,
              child: MapPatina(
                key: key,
                cacheDir: 'cache',
                apiKey: 'key',
                markerPoints: pointsB,
              ),
            ),
          ),
        );

        expect(seen, isNotEmpty);
        expect(
          seen.first?.source,
          same(pointsA),
          reason: "the tick's own publish must carry the SLOT's token "
              '(pointsA, computed the tick before), never the list current '
              'at publish time (pointsB, not projected by this tick at all)',
        );
      },
    );

    testWidgets(
      'a rebuilding listener does not throw when a content swap happens '
      'during build',
      (tester) async {
        final bindings = RecordingMapBindings();
        final key = GlobalKey<MapPatinaState>();
        MarkerProjection? seen;
        var attached = false;

        Widget buildTree(Float64List? points) {
          return MediaQuery(
            data: MediaQueryData.fromView(tester.view),
            child: Directionality(
              textDirection: TextDirection.ltr,
              child: StatefulBuilder(
                builder: (context, setState) {
                  if (!attached) {
                    attached = true;
                    WidgetsBinding.instance.addPostFrameCallback((_) {
                      key.currentState!.projections.addListener(() {
                        setState(
                          () => seen = key.currentState!.projections.value,
                        );
                      });
                    });
                  }
                  return MapPatina(
                    key: key,
                    cacheDir: 'cache',
                    apiKey: 'key',
                    markerPoints: points,
                  );
                },
              ),
            ),
          );
        }

        MapBindings.instance = bindings;
        await tester.pumpWidget(buildTree(pointsA));
        await sendLifecycle(tester, 'engineCreated', const {
          'enginePtr': 0x5A5A5A5A,
          'textureId': 0,
        });
        await tester.pump(); // first tick + attaches the listener
        await tester.pump(); // settle

        // Must not throw "setState() called during build".
        await tester.pumpWidget(buildTree(pointsB));
        expect(tester.takeException(), isNull);
        await tester.pump(); // let the deferred publish + listener settle

        expect(seen?.source, same(pointsB));
      },
    );
  });
}
