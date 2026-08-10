// Test-support helper for this package's OWN widget tests -- not shipped:
// flutter_test is a dev_dependency of map_patina, so nothing under lib/ may
// import it (see package:map_patina/src/testing.dart's doc comment). Host
// apps copy that file's documented recipe into their own test support
// instead of importing a helper from here.
library;

import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:map_patina/map_patina.dart';
import 'package:map_patina/testing.dart';

// Mirrors map_view.dart's private _lifecycleChannelName by hand -- same
// convention package:map_patina/src/testing.dart documents.
const String _lifecycleChannelName = 'patina-map/lifecycle';

// Non-null sentinel engine handle [pumpMapPatina] sends by default -- an
// address a real engine would never occupy.
const int _sentinelEnginePtr = 0x5A5A5A5A;

/// Pumps [widget] via [tester] inside a bare Directionality/MediaQuery tree,
/// installs [bindings] (default a fresh [RecordingMapBindings]) as
/// [MapBindings.instance], and -- unless [attachEngine] is false -- sends
/// `engineCreated` on the lifecycle channel per
/// package:map_patina/src/testing.dart's doc comment, with
/// [enginePtr]/[textureId] as the sentinel handle/surface id. Settles with
/// one extra pump before returning.
Future<void> pumpMapPatina(
  WidgetTester tester,
  MapPatina widget, {
  MapBindings? bindings,
  bool attachEngine = true,
  int enginePtr = _sentinelEnginePtr,
  int textureId = 0,
}) async {
  MapBindings.instance = bindings ?? RecordingMapBindings();
  await tester.pumpWidget(
    MediaQuery(
      data: MediaQueryData.fromView(tester.view),
      child: Directionality(textDirection: TextDirection.ltr, child: widget),
    ),
  );
  if (!attachEngine) return;
  await sendLifecycle(tester, 'engineCreated', {
    'enginePtr': enginePtr,
    'textureId': textureId,
  });
  await tester.pump();
}

/// Sends [method]/[args] on the lifecycle channel -- the same recipe
/// [pumpMapPatina] uses for `engineCreated`, exposed separately for tests
/// that need to drive a second lifecycle event (e.g. `surfaceDestroyed`
/// then a recreate) after the initial pump.
Future<void> sendLifecycle(
  WidgetTester tester,
  String method,
  Map<String, Object?> args,
) async {
  await tester.binding.defaultBinaryMessenger.handlePlatformMessage(
    _lifecycleChannelName,
    const StandardMethodCodec().encodeMethodCall(MethodCall(method, args)),
    (_) {},
  );
}
