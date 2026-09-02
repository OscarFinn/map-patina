// Widget-level tests for MapPatina, running entirely under flutter_tester
// via the map_patina/testing.dart seam (see that file's doc comment) --
// package:map_patina/src/bindings.dart's MapBindings.instance is swapped for
// a RecordingMapBindings before anything touches a real library.
//
// The only clock the tap/long-press gate reads is the one its long-press
// Timer is scheduled against, which tester.pump(duration) advances. Event
// timeStamps are supplied explicitly (TestGesture defaults every timeStamp
// to Duration.zero) so each episode carries plausible event data.
library;

import 'dart:ffi' show Double, Pointer;
import 'dart:typed_data' show Float64List;

import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:map_patina/map_patina.dart';
import 'package:map_patina/testing.dart';

import 'pump_map_patina.dart';

// Mirrors MapPatinaState's private tap/long-press thresholds by hand (same
// convention as bindings.dart mirroring map-ffi's error codes). Every
// fixture below is derived from these, never from a repeated literal.
const Duration _longPressDuration = Duration(milliseconds: 500);
const double _tapTravelPx = 18.0;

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

    testWidgets('a still hold released just before the long press is still a '
        'tap -- no dead band', (tester) async {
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

      final held = _longPressDuration - const Duration(milliseconds: 1);
      final gesture = await tester.createGesture();
      await gesture.down(downPosition, timeStamp: Duration.zero);
      await tester.pump();
      await tester.pump(held);
      await gesture.up(timeStamp: held);
      await tester.pump();

      expect(longPressed, isNull, reason: 'released before the timer fires');
      expect(tapped, downPosition);
    });

    testWidgets('a drag just past the travel threshold fires nothing', (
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
      await gesture.moveTo(
        downPosition + Offset(_tapTravelPx + 0.5, 0),
        timeStamp: const Duration(milliseconds: 20),
      );
      await tester.pump();
      // Past the long press too: a cancelled episode fires neither callback.
      await tester.pump(_longPressDuration + const Duration(milliseconds: 1));
      await gesture.up(timeStamp: const Duration(milliseconds: 520));
      await tester.pump();

      expect(tapped, isNull);
      expect(longPressed, isNull);
    });

    testWidgets('travel of exactly the threshold still taps', (tester) async {
      Offset? tapped;
      const downPosition = Offset(50, 50);
      await pumpMapPatina(
        tester,
        MapPatina(cacheDir: 'cache', apiKey: 'key', onTap: (p) => tapped = p),
      );

      final gesture = await tester.createGesture();
      await gesture.down(downPosition, timeStamp: Duration.zero);
      await tester.pump();
      // The gate cancels on travel STRICTLY past the threshold, so the
      // boundary sample itself is still a tap.
      await gesture.moveTo(
        downPosition + Offset(_tapTravelPx, 0),
        timeStamp: const Duration(milliseconds: 20),
      );
      await tester.pump();
      await gesture.up(timeStamp: const Duration(milliseconds: 40));
      await tester.pump();

      expect(tapped, downPosition);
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

  group('touch forwarding', () {
    // Gesture speed is measured on the events' own clock, so every stamp has
    // to reach the engine intact.
    testWidgets('each event reaches the engine with its own timeStamp in '
        'seconds', (tester) async {
      final bindings = RecordingMapBindings();
      await pumpMapPatina(
        tester,
        MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
      );

      const position = Offset(50, 50);
      final down = PointerDownEvent(
        position: position,
        timeStamp: const Duration(milliseconds: 1234, microseconds: 567),
      );
      final up = PointerUpEvent(
        position: position,
        timeStamp: const Duration(milliseconds: 1300),
      );
      await tester.sendEventToBinding(down);
      await tester.pump();
      await tester.sendEventToBinding(up);
      await tester.pump();

      final stamps = bindings.calls
          .where((c) => c.method == 'mapTouch')
          .map((c) => c.args['t']);
      expect(stamps, [
        down.timeStamp.inMicroseconds / 1e6,
        up.timeStamp.inMicroseconds / 1e6,
      ]);
    });
  });

  group('programmatic fling', () {
    testWidgets('reaches the engine and wakes the ticker with no gesture '
        'involved', (tester) async {
      final bindings = RecordingMapBindings();
      final key = GlobalKey<MapPatinaState>();
      await pumpMapPatina(
        tester,
        MapPatina(key: key, cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
      );
      // pumpMapPatina's own post-attach tick already settled to idle -- a
      // fling must wake it back up, same guard as setCamera/touch.
      expect(key.currentState!.isTicking, isFalse);

      final status = key.currentState!.fling(panX: 400, bearing: 30, zoom: 2);

      expect(status, MapStatus.ok);
      expect(
        key.currentState!.isTicking,
        isTrue,
        reason: 'a fling with no gesture involved must still wake the map',
      );
      final call = bindings.calls.singleWhere((c) => c.method == 'mapFling');
      expect(call.args['panX'], 400.0);
      expect(call.args['panY'], 0.0);
      expect(call.args['bearing'], 30.0);
      expect(call.args['zoom'], 2.0);
      expect(call.args['pitch'], 0.0);
    });

    testWidgets('with no live engine is a no-op returning null', (
      tester,
    ) async {
      final key = GlobalKey<MapPatinaState>();
      await pumpMapPatina(
        tester,
        MapPatina(key: key, cacheDir: 'cache', apiKey: 'key'),
        attachEngine: false,
      );

      expect(key.currentState!.fling(panX: 400), isNull);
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
      state.setShapes([MapShape.circle(const LngLat(0, 0), Length.metres(5))]);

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
      expect(engineArgOf('mapSetShapes'), 2);
    });
  });

  group('setShapes', () {
    testWidgets('hands the binding the encoded push buffer', (tester) async {
      final bindings = RecordingMapBindings();
      final key = GlobalKey<MapPatinaState>();
      await pumpMapPatina(
        tester,
        MapPatina(key: key, cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
        enginePtr: 3,
      );

      final shapes = [
        MapShape.circle(
          const LngLat(0.004, 51.502),
          Length.metres(30),
        ).fills([Fill.solid(const Color(0xFFFF6020))]),
      ];
      key.currentState!.setShapes(shapes);

      final call = bindings.calls.singleWhere(
        (c) => c.method == 'mapSetShapes',
      );
      expect(call.args['engine'], 3);
      expect(call.args['bytes'], encodeShapes(shapes));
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
        expect(
          key.currentState!.isTicking,
          isFalse,
          reason:
              'canned mapRender '
              'always reports idle, so the first tick stops the ticker',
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
      // The first tick computed pointsA's positions and published the empty
      // parity slot, so the sleep flush owes it a delivery -- drained here so
      // the rebuild below is the only thing this test measures.
      await tester.pump();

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

    testWidgets('published projections carry the token of the list they were '
        'computed from, including the delayed-slot case', (tester) async {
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
        reason:
            "the tick's own publish must carry the SLOT's token "
            '(pointsA, computed the tick before), never the list current '
            'at publish time (pointsB, not projected by this tick at all)',
      );
    });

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

  group('sleep flush', () {
    final pointsA = Float64List.fromList([1, 1]);
    final pointsB = Float64List.fromList([2, 2, 3, 3]);

    // Two active ticks then idle: the new list lands between the first and
    // the second, so the idle tick is the one that computes its positions --
    // and publishes the delay slot the tick before it wrote.
    List<int> strandScript() => [1, 1, 0];

    testWidgets('a list still unpublished when the engine sleeps is flushed '
        'on the frame after', (tester) async {
      MapPatinaState.debugEmitProjectionPublishes = true;
      addTearDown(() => MapPatinaState.debugEmitProjectionPublishes = false);

      final bindings = _ScriptedRenderBindings(strandScript());
      final key = GlobalKey<MapPatinaState>();
      final publishes = <Map<String, Object?>>[];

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
      key.currentState!.onDiagnostics = (event, fields) {
        if (event == 'projection_publish') publishes.add(fields);
      };
      await sendLifecycle(tester, 'engineCreated', const {
        'enginePtr': 1,
        'textureId': 0,
      });

      await tester.pump(); // first active tick
      // A rebuild's own frame runs its tick before build, so this list is
      // deferred to the cadence -- the suppressed_ticking half of the trail.
      await tester.pumpWidget(_mapTree(tester, key, pointsB));
      await tester.pump(); // idle tick: computes pointsB, publishes pointsA

      expect(key.currentState!.isTicking, isFalse);
      expect(
        key.currentState!.projections.value!.source,
        same(pointsA),
        reason:
            'the strand: pointsB computed into a slot, pointsA published, '
            'and no further tick to deliver pointsB',
      );

      final rendersAtSleep = bindings.calls
          .where((c) => c.method == 'mapRender')
          .length;
      final projectsAtSleep = bindings.calls
          .where((c) => c.method == 'mapProjectPoints')
          .length;

      await tester.pump(); // the flush's own scheduled frame

      expect(key.currentState!.projections.value!.source, same(pointsB));
      expect(
        publishes.map((p) => p['path']),
        containsAllInOrder(const [
          'suppressed_ticking',
          'in_tick_parity',
          'sleep_flush',
        ]),
      );
      expect(publishes.last['paired'], isTrue);
      expect(
        publishes.last['builtAtGeneration'],
        publishes.last['generation'],
        reason: 'the flush delivers the list current at the sleep decision',
      );
      expect(
        bindings.calls.where((c) => c.method == 'mapRender').length,
        rendersAtSleep,
        reason: 'the flush is a publish against the resting pose, not a wake',
      );
      final projects = bindings.calls
          .where((c) => c.method == 'mapProjectPoints')
          .toList();
      expect(projects, hasLength(projectsAtSleep + 1));
      expect(projects.last.args['count'], pointsB.length ~/ 2);
      expect(key.currentState!.isTicking, isFalse);
    });

    testWidgets('a wake landing before the flush fires hands delivery back to '
        'the cadence', (tester) async {
      MapPatinaState.debugEmitProjectionPublishes = true;
      addTearDown(() => MapPatinaState.debugEmitProjectionPublishes = false);

      // One more active tick than the strand script: the woken cadence needs
      // a tick of its own to deliver what the flush stood down from.
      final bindings = _ScriptedRenderBindings(strandScript() + const [1]);
      final key = GlobalKey<MapPatinaState>();
      final publishes = <Map<String, Object?>>[];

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
      key.currentState!.onDiagnostics = (event, fields) {
        if (event == 'projection_publish') publishes.add(fields);
      };
      await sendLifecycle(tester, 'engineCreated', const {
        'enginePtr': 1,
        'textureId': 0,
      });

      await tester.pump();
      await tester.pumpWidget(_mapTree(tester, key, pointsB));
      await tester.pump(); // idle tick: sleeps with pointsB pending

      // A wake from inside the frame the flush's own callback runs in -- the
      // restarted ticker's first tick lands the frame after, so only the
      // flush's own check can stop it publishing.
      WidgetsBinding.instance.scheduleFrameCallback(
        (_) => key.currentState!.setCamera(lng: 1, ease: null),
      );
      await tester.pump();

      expect(key.currentState!.isTicking, isTrue);
      expect(
        key.currentState!.projections.value!.source,
        same(pointsA),
        reason: 'the flush stood down and the woken tick has not run yet',
      );

      await tester.pump(); // the woken cadence's tick delivers pointsB
      expect(key.currentState!.projections.value!.source, same(pointsB));

      await tester.pump(); // idle again, with nothing left owed
      expect(key.currentState!.isTicking, isFalse);
      expect(
        publishes.where((p) => p['path'] == 'sleep_flush'),
        isEmpty,
        reason: 'a flush publish here would be a second delivery of pointsB',
      );
    });
  });

  group('location puck frame sync', () {
    // Attaches an engine with a fix already set, so every tick pumped after
    // this one queries the puck. No markerPoints on purpose: the puck's own
    // slots must survive the no-markers tick path's frame-output reset.
    Future<GlobalKey<MapPatinaState>> pumpWithFix(
      WidgetTester tester,
      MapBindings bindings,
    ) async {
      final key = GlobalKey<MapPatinaState>();
      await pumpMapPatina(
        tester,
        MapPatina(key: key, cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
        attachEngine: false,
      );
      key.currentState!.setLocation(lng: 1, lat: 2, accuracyM: 3);
      await sendLifecycle(tester, 'engineCreated', const {
        'enginePtr': 1,
        'textureId': 0,
      });
      return key;
    }

    testWidgets('a moving camera publishes the previous tick\'s vertices', (
      tester,
    ) async {
      final bindings = _PerTickPuckBindings([1, 1, 1]);
      final key = await pumpWithFix(tester, bindings);

      await tester.pump();
      await tester.pump();
      _expectPuckVertices(key.currentState!.locationPuckVertices.value, 1);

      await tester.pump();
      _expectPuckVertices(key.currentState!.locationPuckVertices.value, 2);
    });

    testWidgets('a resting camera publishes its own tick\'s vertices', (
      tester,
    ) async {
      final bindings = _PerTickPuckBindings([1, 0]);
      final key = await pumpWithFix(tester, bindings);

      await tester.pump(); // camera moving: waits a tick
      await tester.pump(); // camera at rest: publishes straight out

      _expectPuckVertices(
        key.currentState!.locationPuckVertices.value,
        bindings.queries,
      );
      expect(key.currentState!.isTicking, isFalse);
    });

    testWidgets('the first tick after a fix publishes nothing, the next '
        'publishes', (tester) async {
      final bindings = _PerTickPuckBindings([1, 1]);
      final key = await pumpWithFix(tester, bindings);

      await tester.pump();
      expect(
        key.currentState!.locationPuckVertices.value,
        isNull,
        reason: 'no earlier tick to pair the map image with yet',
      );

      await tester.pump();
      _expectPuckVertices(key.currentState!.locationPuckVertices.value, 1);
    });

    testWidgets('a cleared fix drops the waiting vertices', (tester) async {
      final bindings = _PerTickPuckBindings([1, 1, 1, 1]);
      final key = await pumpWithFix(tester, bindings);
      await tester.pump();
      await tester.pump();
      expect(key.currentState!.locationPuckVertices.value, isNotNull);

      key.currentState!.clearLocation();
      await tester.pump();
      expect(key.currentState!.locationPuckVertices.value, isNull);

      key.currentState!.setLocation(lng: 4, lat: 5, accuracyM: 6);
      await tester.pump();

      expect(
        key.currentState!.locationPuckVertices.value,
        isNull,
        reason:
            'vertices held from before the clear were drawn for a fix that '
            'is gone',
      );
    });

    testWidgets('a recreated engine starts the wait over', (tester) async {
      final bindings = _PerTickPuckBindings([1, 1, 1]);
      final key = await pumpWithFix(tester, bindings);
      await tester.pump();
      await tester.pump();
      expect(key.currentState!.locationPuckVertices.value, isNotNull);

      await sendLifecycle(tester, 'surfaceDestroyed', const {});
      await sendLifecycle(tester, 'engineCreated', const {
        'enginePtr': 2,
        'textureId': 0,
      });
      await tester.pump();

      expect(
        key.currentState!.locationPuckVertices.value,
        isNull,
        reason:
            'the dead engine left vertices for a pose the fresh one has '
            'no part in',
      );
    });
  });

  group('sleep decision vs mid-tick wake', () {
    testWidgets('an eased camera write from a settle listener keeps the ticker '
        'alive, and the map still sleeps once the wake is consumed', (
      tester,
    ) async {
      // Active then idle: the idle tick is the one that both fires the
      // settle edge and decides sleep -- the exact tick the wake must
      // survive.
      final bindings = _ScriptedRenderBindings([1, 0]);
      final key = GlobalKey<MapPatinaState>();
      // markerPoints matters: the no-markers tick path resets the settle
      // edge's arming flag every tick (_resetFrameOutputs), which would
      // re-fire the settle -- and this listener -- on every idle tick.
      await pumpMapPatina(
        tester,
        MapPatina(
          key: key,
          cacheDir: 'cache',
          apiKey: 'key',
          markerPoints: Float64List.fromList([1, 1]),
        ),
        bindings: bindings,
      );

      key.currentState!.settledPose.addListener(() {
        key.currentState!.setCamera(
          lng: 2,
          ease: const Duration(milliseconds: 300),
        );
      });

      await tester.pump(); // idle tick: settle edge fires the listener
      expect(
        key.currentState!.isTicking,
        isTrue,
        reason:
            'the settle listener queued an eased move on the engine; '
            'sleeping now would leave it armed with nothing to play it',
      );

      final rendersBeforeReplay = bindings.calls
          .where((c) => c.method == 'mapRender')
          .length;
      await tester.pump(); // the surviving ticker plays the queued move
      expect(
        bindings.calls.where((c) => c.method == 'mapRender').length,
        rendersBeforeReplay + 1,
      );
      // That tick reported idle with no new wake request, so the normal
      // sleep still happens -- the veto is per-tick, not a latch.
      expect(key.currentState!.isTicking, isFalse);
    });
  });

  group('pose publish guard', () {
    testWidgets(
      'ticking with an unchanged pose publishes it once; further ticks '
      'fire no pose notifications',
      (tester) async {
        final bindings = _ScriptedRenderBindings([1, 1, 0]);
        final key = GlobalKey<MapPatinaState>();
        var notifications = 0;

        // markerPoints matters: the no-markers tick path resets frame
        // outputs (and nulls _pose) every tick -- see the sleep-decision
        // group's tests.
        await pumpMapPatina(
          tester,
          MapPatina(
            key: key,
            cacheDir: 'cache',
            apiKey: 'key',
            markerPoints: Float64List.fromList([1, 1]),
          ),
          bindings: bindings,
          attachEngine: false,
        );

        await sendLifecycle(tester, 'engineCreated', const {
          'enginePtr': 1,
          'textureId': 0,
        });
        key.currentState!.pose.addListener(() => notifications++);

        await tester.pump(); // status 1: null -> canned pose, first publish
        expect(notifications, 1);

        await tester.pump(); // status 1 again, same canned pose
        await tester.pump(); // status 0: idle, sleeps
        expect(
          notifications,
          1,
          reason:
              'unchanged pose numbers must not re-fire the pose '
              'listener',
        );
      },
    );

    testWidgets(
      'changing the canned pose mid-run fires a notification carrying the '
      'new values',
      (tester) async {
        final bindings = _ScriptedRenderBindings([1, 0, 1, 0]);
        final key = GlobalKey<MapPatinaState>();

        await pumpMapPatina(
          tester,
          MapPatina(
            key: key,
            cacheDir: 'cache',
            apiKey: 'key',
            markerPoints: Float64List.fromList([1, 1]),
          ),
          bindings: bindings,
          attachEngine: false,
        );

        await sendLifecycle(tester, 'engineCreated', const {
          'enginePtr': 1,
          'textureId': 0,
        });
        await tester.pump(); // status 1: first publish
        await tester.pump(); // status 0: idle, sleeps

        final seen = <MapPose?>[];
        key.currentState!.pose.addListener(
          () => seen.add(key.currentState!.pose.value),
        );

        bindings.cannedPose = const MapPose(
          lng: 5,
          lat: 6,
          zoom: 15,
          bearing: 1,
          pitch: 2,
        );
        key.currentState!.setCamera(lng: 5, ease: null); // wakes the ticker
        await tester.pump(); // status 1: reads the changed pose
        await tester.pump(); // status 0: idle, sleeps

        expect(seen, hasLength(1));
        final pose = seen.single!;
        expect(pose.lng, 5);
        expect(pose.lat, 6);
        expect(pose.zoom, 15);
        expect(pose.bearing, 1);
        expect(pose.pitch, 2);
      },
    );
  });

  group('view quad publish', () {
    testWidgets(
      'every published view carries the quad from its own camera read',
      (tester) async {
        // Four active ticks: enough reads that a pose paired with the wrong
        // read's quad would land on a different step every time.
        final bindings = _MovingViewBindings(const [1, 1, 1, 1, 0]);
        final key = GlobalKey<MapPatinaState>();
        final seen = <MapView>[];

        await pumpMapPatina(
          tester,
          MapPatina(
            key: key,
            cacheDir: 'cache',
            apiKey: 'key',
            markerPoints: Float64List.fromList([1, 1]),
          ),
          bindings: bindings,
          attachEngine: false,
        );
        await sendLifecycle(tester, 'engineCreated', const {
          'enginePtr': 1,
          'textureId': 0,
        });
        key.currentState!.view.addListener(() {
          final view = key.currentState!.view.value;
          if (view != null) seen.add(view);
        });

        for (var i = 0; i < 5; i++) {
          await tester.pump();
        }

        expect(seen, hasLength(greaterThan(1)));
        for (final view in seen) {
          expect(
            _cornersOf(view.quad),
            _cornersOf(_quadAround(view.pose)),
            reason:
                'a quad from a read other than this pose\'s own would '
                'sit a whole step off',
          );
        }
      },
    );

    testWidgets(
      'a tick reads the camera once, and the pose channel reports that '
      'same read',
      (tester) async {
        const activeTicks = 3;
        final bindings = _MovingViewBindings(
          List<int>.filled(activeTicks, 1) + const [0],
        );
        final key = GlobalKey<MapPatinaState>();

        await pumpMapPatina(
          tester,
          MapPatina(
            key: key,
            cacheDir: 'cache',
            apiKey: 'key',
            markerPoints: Float64List.fromList([1, 1]),
          ),
          bindings: bindings,
          attachEngine: false,
        );
        await sendLifecycle(tester, 'engineCreated', const {
          'enginePtr': 1,
          'textureId': 0,
        });

        for (var i = 0; i <= activeTicks; i++) {
          await tester.pump();
        }

        expect(
          bindings.calls.where((c) => c.method == 'mapGetView'),
          hasLength(activeTicks + 1),
        );
        expect(
          bindings.calls.where((c) => c.method == 'mapGetPose'),
          isEmpty,
          reason:
              'a second camera read per tick is what would let a pose '
              'and a quad come from different ticks',
        );

        final state = key.currentState!;
        expect(state.pose.value, same(state.view.value!.pose));
      },
    );

    testWidgets('an unmoved camera publishes the view once', (tester) async {
      final bindings = _ScriptedRenderBindings([1, 1, 0]);
      final key = GlobalKey<MapPatinaState>();
      var notifications = 0;

      await pumpMapPatina(
        tester,
        MapPatina(
          key: key,
          cacheDir: 'cache',
          apiKey: 'key',
          markerPoints: Float64List.fromList([1, 1]),
        ),
        bindings: bindings,
        attachEngine: false,
      );
      await sendLifecycle(tester, 'engineCreated', const {
        'enginePtr': 1,
        'textureId': 0,
      });
      key.currentState!.view.addListener(() => notifications++);

      await tester.pump(); // null -> the canned view, first publish
      await tester.pump(); // same canned view
      await tester.pump(); // idle, sleeps
      expect(notifications, 1);
    });

    testWidgets('a destroyed surface drops the published view', (tester) async {
      final bindings = _MovingViewBindings(const [1, 0]);
      final key = GlobalKey<MapPatinaState>();

      await pumpMapPatina(
        tester,
        MapPatina(
          key: key,
          cacheDir: 'cache',
          apiKey: 'key',
          markerPoints: Float64List.fromList([1, 1]),
        ),
        bindings: bindings,
      );
      await tester.pump();
      expect(key.currentState!.view.value, isNotNull);

      await sendLifecycle(tester, 'surfaceDestroyed', const {});
      expect(key.currentState!.view.value, isNull);
    });
  });

  group('settled pose publish', () {
    testWidgets(
      'a pose-active period that never moves the camera still fires its '
      'settle',
      (tester) async {
        // Two active->stable edges over a fixed canned camera: the second
        // settle republishes the very value the first one left in place,
        // which is the publish a value-equality gate would swallow.
        final bindings = _ScriptedRenderBindings([1, 0, 1, 0]);
        final key = GlobalKey<MapPatinaState>();
        var settles = 0;

        // markerPoints matters: the no-markers tick path resets the settle
        // edge's arming flag every tick, which would re-fire the settle on
        // every idle tick and mask the drop.
        await pumpMapPatina(
          tester,
          MapPatina(
            key: key,
            cacheDir: 'cache',
            apiKey: 'key',
            markerPoints: Float64List.fromList([1, 1]),
          ),
          bindings: bindings,
          attachEngine: false,
        );
        await sendLifecycle(tester, 'engineCreated', const {
          'enginePtr': 1,
          'textureId': 0,
        });
        key.currentState!.settledPose.addListener(() => settles++);

        await tester.pump(); // status 1: pose active
        await tester.pump(); // status 0: first settle, then sleeps
        expect(settles, 1);

        // Wakes the ticker without moving the fake's camera -- the eased
        // write that lands on the pose it started from.
        key.currentState!.setCamera(lng: 1, ease: null);
        await tester.pump(); // status 1: pose active again
        await tester.pump(); // status 0: the settle that must still fire

        expect(
          settles,
          2,
          reason:
              'the app hangs placement/compose un-gates off every settle '
              'notification, so a swallowed one leaves them armed',
        );
      },
    );
  });

  group('onDiagnostics', () {
    testWidgets(
      'reports wake/render_status/sleep for engine creation through an '
      'active tick into idle, then a wake from a camera write',
      (tester) async {
        final bindings = _ScriptedRenderBindings([1, 0]);
        final key = GlobalKey<MapPatinaState>();
        final events = <Map<String, Object?>>[];

        // markerPoints matters: the no-markers tick path resets frame
        // outputs every tick (_resetFrameOutputs via _projectMarkers), which
        // would also mask the active->idle render_status transition.
        await pumpMapPatina(
          tester,
          MapPatina(
            key: key,
            cacheDir: 'cache',
            apiKey: 'key',
            markerPoints: Float64List.fromList([1, 1]),
          ),
          bindings: bindings,
          attachEngine: false,
        );
        key.currentState!.onDiagnostics = (event, fields) =>
            events.add({'event': event, ...fields});

        await sendLifecycle(tester, 'engineCreated', const {
          'enginePtr': 1,
          'textureId': 0,
        });
        await tester.pump(); // active tick: status 1
        await tester.pump(); // idle tick: status 0 -> sleeps

        expect(events, [
          {'event': 'wake', 'source': 'surface_created'},
          {'event': 'render_status', 'from': 1, 'to': 0},
          {'event': 'sleep'},
        ]);

        events.clear();
        key.currentState!.setCamera(lng: 1, ease: null);

        expect(events, [
          {'event': 'wake', 'source': 'camera_write'},
        ]);
      },
    );
  });
}

// The tree shape pumpMapPatina builds, for tests that rebuild with a new
// marker list after the initial pump.
Widget _mapTree(
  WidgetTester tester,
  GlobalKey<MapPatinaState> key,
  Float64List? points,
) => MediaQuery(
  data: MediaQueryData.fromView(tester.view),
  child: Directionality(
    textDirection: TextDirection.ltr,
    child: MapPatina(
      key: key,
      cacheDir: 'cache',
      apiKey: 'key',
      markerPoints: points,
    ),
  ),
);

// Stamps one query's dot and cone vertices with a value naming that query,
// so a published puck snapshot says which tick it came from. Different per
// array, so a dot/cone mix-up cannot pass either.
double _dotStamp(int queryIndex) => queryIndex.toDouble();
double _coneStamp(int queryIndex) => -queryIndex.toDouble();

// Asserts [vertices] is what query [queryIndex] wrote: full dot and cone
// arrays at the engine's own vertex counts, every point carrying that
// query's stamp.
void _expectPuckVertices(LocationPuckVertices? vertices, int queryIndex) {
  expect(vertices, isNotNull);
  expect(vertices!.dotPoints, hasLength(kLocationDotVertexCount * 2));
  expect(vertices.conePoints, hasLength(kLocationConeVertexCount * 2));
  expect(vertices.dotPoints.every((v) => v == _dotStamp(queryIndex)), isTrue);
  expect(vertices.conePoints.every((v) => v == _coneStamp(queryIndex)), isTrue);
}

// Answers mapRender with the scripted statuses in order, then idle --
// RecordingMapBindings always answers ok (idle), which can never produce
// the active-then-stable settle edge these tests drive.
class _ScriptedRenderBindings extends RecordingMapBindings {
  _ScriptedRenderBindings(this.statuses);

  final List<int> statuses;
  int _rendered = 0;

  @override
  int mapRender(int engine) {
    super.mapRender(engine);
    final i = _rendered++;
    return i < statuses.length ? statuses[i] : 0;
  }
}

// Hands every puck query its own stamped vertices, so a snapshot published
// a tick late is told apart from one published in-tick. [queries] counts the
// queries so far, naming the newest.
class _PerTickPuckBindings extends _ScriptedRenderBindings {
  _PerTickPuckBindings(super.statuses);

  int queries = 0;

  @override
  int mapGetLocationVertices(
    int engine,
    Pointer<Double> dotOut,
    Pointer<Double> coneOut,
  ) {
    final index = ++queries;
    cannedDotVertices = [_dotStamp(index)];
    cannedConeVertices = [_coneStamp(index)];
    return super.mapGetLocationVertices(engine, dotOut, coneOut);
  }
}

// Degrees the scripted camera walks between one map_get_view read and the
// next -- far enough that a quad paired with the wrong read is unmistakable.
const double _viewStepDeg = 1.0;
// Half-width of the scripted quad about its own read's pose centre, degrees.
const double _quadHalfSpanDeg = 0.25;

// The scripted quad for [pose]: north-up and centred on it, the shape the
// engine's own corners take at bearing 0.
MapViewQuad _quadAround(MapPose pose) => MapViewQuad(
  topLeftLng: pose.lng - _quadHalfSpanDeg,
  topLeftLat: pose.lat + _quadHalfSpanDeg,
  topRightLng: pose.lng + _quadHalfSpanDeg,
  topRightLat: pose.lat + _quadHalfSpanDeg,
  bottomLeftLng: pose.lng - _quadHalfSpanDeg,
  bottomLeftLat: pose.lat - _quadHalfSpanDeg,
  bottomRightLng: pose.lng + _quadHalfSpanDeg,
  bottomRightLat: pose.lat - _quadHalfSpanDeg,
);

// Flat lng/lat pairs in map_get_view's own corner order -- one comparable
// value per quad, sized off the shared corner count.
List<double> _cornersOf(MapViewQuad quad) {
  final corners = [
    quad.topLeftLng,
    quad.topLeftLat,
    quad.topRightLng,
    quad.topRightLat,
    quad.bottomLeftLng,
    quad.bottomLeftLat,
    quad.bottomRightLng,
    quad.bottomRightLat,
  ];
  expect(corners, hasLength(kMapViewQuadCorners * 2));
  return corners;
}

// Moves the camera one step on every map_get_view read, keeping the quad
// centred on that read's own pose. A second camera read inside one tick
// would therefore hand the two channels values a whole step apart.
class _MovingViewBindings extends _ScriptedRenderBindings {
  _MovingViewBindings(super.statuses);

  int _reads = 0;

  @override
  int mapGetView(int engine, Pointer<Double> out) {
    final step = ++_reads * _viewStepDeg;
    cannedPose = MapPose(
      lng: step,
      lat: step,
      zoom: 14.5 + step,
      bearing: 0,
      pitch: 0,
    );
    cannedViewQuad = _quadAround(cannedPose);
    return super.mapGetView(engine, out);
  }
}
