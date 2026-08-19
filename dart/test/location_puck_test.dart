// Tests for LocationPuckDot/LocationPuckCone: LocationPuckDot's own
// attach/detach lifecycle switch (map_set_location_visible), and both
// painters against a live MapPatinaState. No geometry math lives in this
// package any more (map_core::puck owns it), so nothing here re-derives
// vertex positions -- pixel output isn't asserted either (no goldens); what's
// checked is that paint runs clean off locationPuckVertices' own publish,
// in both the "nothing to draw" and "vertices present" shapes.
library;

import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:map_patina/map_patina.dart';
import 'package:map_patina/testing.dart';

import 'pump_map_patina.dart';

Widget _stackedWithDotAndCone(GlobalKey<MapPatinaState> key) => MediaQuery(
  data: const MediaQueryData(),
  child: Directionality(
    textDirection: TextDirection.ltr,
    child: Stack(
      children: [
        MapPatina(key: key, cacheDir: 'cache', apiKey: 'key'),
        LocationPuckCone(mapState: key.currentState!),
        LocationPuckDot(mapState: key.currentState!),
      ],
    ),
  ),
);

Future<GlobalKey<MapPatinaState>> _attachedKey(
  WidgetTester tester,
  RecordingMapBindings bindings,
) async {
  final key = GlobalKey<MapPatinaState>();
  await pumpMapPatina(
    tester,
    MapPatina(key: key, cacheDir: 'cache', apiKey: 'key'),
    bindings: bindings,
  );
  return key;
}

void main() {
  group('LocationPuckDot lifecycle', () {
    testWidgets('mounting sets the engine visibility flag', (tester) async {
      final bindings = RecordingMapBindings();
      final key = await _attachedKey(tester, bindings);
      bindings.calls.clear();

      await tester.pumpWidget(_stackedWithDotAndCone(key));
      await tester.pump();

      final call = bindings.calls.lastWhere(
        (c) => c.method == 'mapSetLocationVisible',
      );
      expect(call.args['visible'], isTrue);
    });

    testWidgets('unmounting clears the engine visibility flag', (
      tester,
    ) async {
      final bindings = RecordingMapBindings();
      final key = await _attachedKey(tester, bindings);
      await tester.pumpWidget(_stackedWithDotAndCone(key));
      await tester.pump();
      bindings.calls.clear();

      // Rebuild without the dot/cone -- MapPatina keeps its key so the
      // engine survives; only the puck parts unmount.
      await tester.pumpWidget(
        MediaQuery(
          data: const MediaQueryData(),
          child: Directionality(
            textDirection: TextDirection.ltr,
            child: MapPatina(key: key, cacheDir: 'cache', apiKey: 'key'),
          ),
        ),
      );
      await tester.pump();

      final call = bindings.calls.lastWhere(
        (c) => c.method == 'mapSetLocationVisible',
      );
      expect(call.args['visible'], isFalse);
    });

    testWidgets('reapplies the flag against a recreated engine', (
      tester,
    ) async {
      final bindings = RecordingMapBindings();
      final key = await _attachedKey(tester, bindings);
      await tester.pumpWidget(_stackedWithDotAndCone(key));
      await tester.pump();
      bindings.calls.clear();

      await sendLifecycle(tester, 'surfaceDestroyed', const {});
      await sendLifecycle(tester, 'engineCreated', const {
        'enginePtr': 2,
        'textureId': 0,
      });
      await tester.pump();

      final call = bindings.calls.firstWhere(
        (c) => c.method == 'mapSetLocationVisible',
      );
      expect(call.args['engine'], 2);
      expect(call.args['visible'], isTrue);
    });
  });

  group('LocationPuckCone', () {
    testWidgets('mounting alone never touches the visibility flag', (
      tester,
    ) async {
      final bindings = RecordingMapBindings();
      final key = await _attachedKey(tester, bindings);
      bindings.calls.clear();

      await tester.pumpWidget(
        MediaQuery(
          data: const MediaQueryData(),
          child: Directionality(
            textDirection: TextDirection.ltr,
            child: Stack(
              children: [
                MapPatina(key: key, cacheDir: 'cache', apiKey: 'key'),
                LocationPuckCone(mapState: key.currentState!),
              ],
            ),
          ),
        ),
      );
      await tester.pump();

      expect(
        bindings.calls.where((c) => c.method == 'mapSetLocationVisible'),
        isEmpty,
      );
    });
  });

  group('painting', () {
    testWidgets('paints nothing before any fix', (tester) async {
      final bindings = RecordingMapBindings();
      final key = await _attachedKey(tester, bindings);

      await tester.pumpWidget(_stackedWithDotAndCone(key));
      await tester.pump();

      expect(tester.takeException(), isNull);
      expect(key.currentState!.locationPuckVertices.value, isNull);
    });

    testWidgets(
      'paints dot and cone without throwing once vertices land',
      (tester) async {
        final bindings = RecordingMapBindings(
          cannedDotVertices: const [10.0, 20.0],
          cannedConeVertices: const [10.0, 20.0],
        );
        final key = await _attachedKey(tester, bindings);
        await tester.pumpWidget(_stackedWithDotAndCone(key));

        key.currentState!.setLocation(
          lng: 1,
          lat: 2,
          accuracyM: 3,
          headingDeg: 45,
        );
        await tester.pump();

        expect(tester.takeException(), isNull);
        final vertices = key.currentState!.locationPuckVertices.value;
        expect(vertices, isNotNull);
        expect(vertices!.dotPoints.every((v) => v.isFinite), isTrue);
        expect(vertices.conePoints.every((v) => v.isFinite), isTrue);
      },
    );

    testWidgets(
      'a NaN-filled cone (no valid heading) still paints the dot without '
      'throwing',
      (tester) async {
        final bindings = RecordingMapBindings(
          cannedDotVertices: const [10.0, 20.0],
          cannedConeVertices: const [double.nan, double.nan],
        );
        final key = await _attachedKey(tester, bindings);
        await tester.pumpWidget(_stackedWithDotAndCone(key));

        key.currentState!.setLocation(lng: 1, lat: 2, accuracyM: 3);
        await tester.pump();

        expect(tester.takeException(), isNull);
        final vertices = key.currentState!.locationPuckVertices.value;
        expect(vertices!.dotPoints.every((v) => v.isFinite), isTrue);
        expect(vertices.conePoints.every((v) => v.isNaN), isTrue);
      },
    );
  });
}
