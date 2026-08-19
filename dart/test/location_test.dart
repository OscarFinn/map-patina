// Tests for MapPatinaState.setLocation/clearLocation/setLocationVisible
// (the map_set_location/map_set_location_visible FFI calls, mirrored across
// bindings.dart) and locationPuckVertices (the per-tick vertex-stream
// publish) -- no geometry math here, that's map_core::puck's; what's
// checked is that the app's arguments reach the boundary intact, the
// no-heading sentinel round-trips, and the queried vertices land on
// locationPuckVertices.
library;

import 'package:flutter_test/flutter_test.dart';
import 'package:map_patina/map_patina.dart';
import 'package:map_patina/testing.dart';

import 'pump_map_patina.dart';

void main() {
  group('setLocation', () {
    testWidgets('no live engine is a no-op', (tester) async {
      final bindings = RecordingMapBindings();
      await pumpMapPatina(
        tester,
        const MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
        attachEngine: false,
      );

      final state = tester.state<MapPatinaState>(find.byType(MapPatina));
      state.setLocation(lng: 1, lat: 2, accuracyM: 10);

      expect(
        bindings.calls.where((c) => c.method == 'mapSetLocation'),
        isEmpty,
      );
    });

    testWidgets('forwards lng/lat/accuracy and a given heading', (
      tester,
    ) async {
      final bindings = RecordingMapBindings();
      await pumpMapPatina(
        tester,
        const MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
        enginePtr: 5,
      );

      final state = tester.state<MapPatinaState>(find.byType(MapPatina));
      state.setLocation(
        lng: 12.5,
        lat: -3.25,
        accuracyM: 18.0,
        headingDeg: 88.0,
      );

      final call = bindings.calls.lastWhere(
        (c) => c.method == 'mapSetLocation',
      );
      expect(call.args['engine'], 5);
      expect(call.args['lng'], 12.5);
      expect(call.args['lat'], -3.25);
      expect(call.args['accuracyM'], 18.0);
      expect(call.args['headingDeg'], 88.0);
    });

    testWidgets('an omitted heading crosses as null, not a sentinel value', (
      tester,
    ) async {
      final bindings = RecordingMapBindings();
      await pumpMapPatina(
        tester,
        const MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
      );
      final state = tester.state<MapPatinaState>(find.byType(MapPatina));

      state.setLocation(lng: 0, lat: 0, accuracyM: 5);

      final call = bindings.calls.lastWhere(
        (c) => c.method == 'mapSetLocation',
      );
      expect(call.args['headingDeg'], isNull);
    });
  });

  group('clearLocation', () {
    testWidgets('calls mapClearLocation, never mapSetLocation', (
      tester,
    ) async {
      final bindings = RecordingMapBindings();
      await pumpMapPatina(
        tester,
        const MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
        enginePtr: 9,
      );
      final state = tester.state<MapPatinaState>(find.byType(MapPatina));
      state.setLocation(lng: 0, lat: 0, accuracyM: 5);
      bindings.calls.clear();

      state.clearLocation();

      expect(
        bindings.calls.where((c) => c.method == 'mapSetLocation'),
        isEmpty,
      );
      final call = bindings.calls.lastWhere(
        (c) => c.method == 'mapClearLocation',
      );
      expect(call.args['engine'], 9);
    });
  });

  group('setLocationVisible', () {
    testWidgets('no live engine is a no-op', (tester) async {
      final bindings = RecordingMapBindings();
      await pumpMapPatina(
        tester,
        const MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
        attachEngine: false,
      );

      final state = tester.state<MapPatinaState>(find.byType(MapPatina));
      state.setLocationVisible(true);

      expect(
        bindings.calls.where((c) => c.method == 'mapSetLocationVisible'),
        isEmpty,
      );
    });

    testWidgets('forwards the flag as given', (tester) async {
      final bindings = RecordingMapBindings();
      await pumpMapPatina(
        tester,
        const MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
        enginePtr: 3,
      );
      final state = tester.state<MapPatinaState>(find.byType(MapPatina));

      state.setLocationVisible(true);
      var call = bindings.calls.lastWhere(
        (c) => c.method == 'mapSetLocationVisible',
      );
      expect(call.args['engine'], 3);
      expect(call.args['visible'], isTrue);

      state.setLocationVisible(false);
      call = bindings.calls.lastWhere(
        (c) => c.method == 'mapSetLocationVisible',
      );
      expect(call.args['visible'], isFalse);
    });
  });

  group('reapply on engine recreation', () {
    testWidgets('the last setLocation call replays against the new engine', (
      tester,
    ) async {
      final bindings = RecordingMapBindings();
      await pumpMapPatina(
        tester,
        const MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
        enginePtr: 1,
      );
      final state = tester.state<MapPatinaState>(find.byType(MapPatina));
      state.setLocation(lng: 4, lat: 5, accuracyM: 6, headingDeg: 7);
      bindings.calls.clear();

      await sendLifecycle(tester, 'surfaceDestroyed', const {});
      await sendLifecycle(tester, 'engineCreated', const {
        'enginePtr': 2,
        'textureId': 0,
      });
      await tester.pump();

      final call = bindings.calls.firstWhere(
        (c) => c.method == 'mapSetLocation',
      );
      expect(call.args['engine'], 2);
      expect(call.args['lng'], 4.0);
      expect(call.args['lat'], 5.0);
      expect(call.args['accuracyM'], 6.0);
      expect(call.args['headingDeg'], 7.0);
    });

    testWidgets('a cleared location is never reapplied as a set call', (
      tester,
    ) async {
      final bindings = RecordingMapBindings();
      await pumpMapPatina(
        tester,
        const MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
        enginePtr: 1,
      );
      final state = tester.state<MapPatinaState>(find.byType(MapPatina));
      state.setLocation(lng: 4, lat: 5, accuracyM: 6);
      state.clearLocation();
      bindings.calls.clear();

      await sendLifecycle(tester, 'surfaceDestroyed', const {});
      await sendLifecycle(tester, 'engineCreated', const {
        'enginePtr': 2,
        'textureId': 0,
      });
      await tester.pump();

      expect(
        bindings.calls.where((c) => c.method == 'mapSetLocation'),
        isEmpty,
      );
    });

    testWidgets('the last setLocationVisible call replays against the new '
        'engine', (tester) async {
      final bindings = RecordingMapBindings();
      await pumpMapPatina(
        tester,
        const MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
        enginePtr: 1,
      );
      final state = tester.state<MapPatinaState>(find.byType(MapPatina));
      state.setLocationVisible(true);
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

  group('locationPuckVertices', () {
    testWidgets('is null before the first fix', (tester) async {
      final bindings = RecordingMapBindings();
      await pumpMapPatina(
        tester,
        const MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
      );
      final state = tester.state<MapPatinaState>(find.byType(MapPatina));
      expect(state.locationPuckVertices.value, isNull);
    });

    testWidgets('publishes the queried dot/cone vertices after setLocation', (
      tester,
    ) async {
      final bindings = RecordingMapBindings(
        cannedDotVertices: const [1.0, 2.0, 3.0, 4.0],
        cannedConeVertices: const [5.0, 6.0],
      );
      await pumpMapPatina(
        tester,
        const MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
      );
      final state = tester.state<MapPatinaState>(find.byType(MapPatina));

      state.setLocation(lng: 1, lat: 2, accuracyM: 3, headingDeg: 45);
      await tester.pump();

      final vertices = state.locationPuckVertices.value;
      expect(vertices, isNotNull);
      expect(vertices!.dotPoints[0], 1.0);
      expect(vertices.dotPoints[1], 2.0);
      expect(vertices.conePoints[0], 5.0);
      expect(vertices.conePoints[1], 6.0);
    });

    testWidgets('nothing is queried before the first setLocation call', (
      tester,
    ) async {
      final bindings = RecordingMapBindings();
      await pumpMapPatina(
        tester,
        const MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
      );
      bindings.calls.clear();

      await tester.pump();

      expect(
        bindings.calls.where((c) => c.method == 'mapGetLocationVertices'),
        isEmpty,
      );
    });

    testWidgets('queries mapGetLocationVertices every tick once a fix lands', (
      tester,
    ) async {
      final bindings = RecordingMapBindings();
      await pumpMapPatina(
        tester,
        const MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
      );
      final state = tester.state<MapPatinaState>(find.byType(MapPatina));

      state.setLocation(lng: 10, lat: 20, accuracyM: 3);
      await tester.pump();

      final call = bindings.calls.lastWhere(
        (c) => c.method == 'mapGetLocationVertices',
      );
      expect(call.args['engine'], isNotNull);
    });

    testWidgets('a later setLocation call updates the published vertices', (
      tester,
    ) async {
      final bindings = RecordingMapBindings(
        cannedDotVertices: const [1.0, 1.0],
      );
      await pumpMapPatina(
        tester,
        const MapPatina(cacheDir: 'cache', apiKey: 'key'),
        bindings: bindings,
      );
      final state = tester.state<MapPatinaState>(find.byType(MapPatina));

      state.setLocation(lng: 1, lat: 2, accuracyM: 3);
      await tester.pump();
      expect(state.locationPuckVertices.value!.dotPoints[0], 1.0);

      bindings.cannedDotVertices = const [9.0, 9.0];
      state.setLocation(lng: 5, lat: 6, accuracyM: 3, headingDeg: 200);
      await tester.pump();

      expect(state.locationPuckVertices.value!.dotPoints[0], 9.0);
    });
  });
}
