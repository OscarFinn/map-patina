/// Minimal widget hosting the map engine's texture.
/// Owns the lifecycle channel + frame ticker; every per-frame call is
/// dart:ffi, the channel carries only cold-path lifecycle messages.
library;

import 'dart:async';
// dart:ffi's Size (its size_t-representing native type) collides with
// dart:ui's Size (via widgets.dart) -- this file only ever needs the latter.
import 'dart:ffi' hide Size;

import 'package:flutter/scheduler.dart';
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import 'bindings.dart';

/// Cold-path only: engine handoff and surface lifecycle. Never per-frame.
const String _lifecycleChannelName = 'patina-map/lifecycle';

/// Displays the native map engine's render output.
/// Hosts a [Texture] once the host platform has handed back a texture id;
/// an empty box before that (first-frame gap only).
class MapPatina extends StatefulWidget {
  const MapPatina({super.key, required this.cacheDir, required this.apiKey});

  /// Tile cache directory -- resolved and owned by the host app.
  final String cacheDir;

  /// Tile provider API key -- owned by the host app, never hardcoded here.
  final String apiKey;

  @override
  State<MapPatina> createState() => _MapPatinaState();
}

class _MapPatinaState extends State<MapPatina>
    with SingleTickerProviderStateMixin {
  late final MethodChannel _channel;
  Ticker? _ticker;

  // Engine handle as the raw address Kotlin sent; converted to a Pointer
  // only at each ffi call edge (locked boundary style).
  int? _enginePtr;
  int? _textureId;

  int? _lastSentWidth;
  int? _lastSentHeight;
  double? _lastSentDpr;

  // One auto-recreate allowed per render failure; any successful render
  // (status >= 0) clears it. A second consecutive failure stops for good.
  bool _recreatePending = false;

  @override
  void initState() {
    super.initState();
    _channel = MethodChannel(_lifecycleChannelName)
      ..setMethodCallHandler(_onLifecycleCall);
    // Hot-restart recovery: a hot restart wipes this Dart state, but the
    // Kotlin/Swift host and the native engine survive it -- ask the host to
    // re-announce the live engine so this fresh widget can re-attach.
    unawaited(_channel.invokeMethod('attach'));
  }

  Future<void> _onLifecycleCall(MethodCall call) async {
    switch (call.method) {
      case 'engineCreated':
        // Fires again after surface recreation, same textureId reused.
        final args = (call.arguments as Map).cast<String, Object?>();
        final enginePtr = args['enginePtr']! as int;
        _enginePtr = enginePtr;
        setState(() => _textureId = args['textureId']! as int);
        _sendTileSource(enginePtr);
        _startTicker();
      case 'surfaceDestroyed':
        // TEARDOWN CONTRACT: stop the ticker and drop the handle before
        // returning -- Kotlin frees the native engine on this reply.
        _stopTicker();
        _enginePtr = null;
    }
  }

  void _startTicker() {
    _ticker?.dispose();
    _ticker = createTicker(_onTick)..start();
  }

  void _stopTicker() {
    _ticker?.dispose();
    _ticker = null;
  }

  // A fresh engine (first init or after recreation) knows no tile source.
  // Non-Ok is a degraded map (no tiles), not a fatal error -- log and continue.
  void _sendTileSource(int enginePtr) {
    final engine = Pointer<Void>.fromAddress(enginePtr);
    final status = MapBindings.instance.mapSetTileSource(
      engine,
      widget.cacheDir,
      widget.apiKey,
    );
    if (status != MapStatus.ok) {
      debugPrint(
        'MapPatina: map_set_tile_source failed: '
        '${MapBindings.instance.lastError()}',
      );
    }
  }

  void _onTick(Duration elapsed) {
    final address = _enginePtr;
    if (address == null) return;
    final engine = Pointer<Void>.fromAddress(address);
    final status = MapBindings.instance.mapRender(engine);
    if (status >= 0) {
      _recreatePending = false;
      if (status == 1) return;
      _stopTicker();
      return;
    }
    debugPrint(
      'MapPatina: map_render failed: ${MapBindings.instance.lastError()}',
    );
    _stopTicker();
    _enginePtr = null;
    if (_recreatePending) return; // second consecutive failure: stop for good
    _recreatePending = true;
    unawaited(_channel.invokeMethod('recreateEngine'));
  }

  // Hot path: raw pointer events cross straight to Rust via dart:ffi's
  // map_touch (see build()'s Listener) -- map-core::input::TouchController
  // owns all gesture recognition, Dart just forwards id/phase/position.
  // event.localPosition is logical px, already widget-local (the Listener
  // sits directly above the Texture, no ancestor transform) -- matches the
  // camera's logical-native pass-through (locked; no dpr conversion here).
  void _sendTouch(int phase, PointerEvent event) {
    final address = _enginePtr;
    if (address == null) return; // no queueing while the engine is absent
    final engine = Pointer<Void>.fromAddress(address);
    final status = MapBindings.instance.mapTouch(
      engine,
      event.pointer,
      phase,
      event.localPosition.dx,
      event.localPosition.dy,
    );
    if (status != MapStatus.ok) {
      debugPrint(
        'MapPatina: map_touch failed: ${MapBindings.instance.lastError()}',
      );
    }
  }

  void _onPointerDown(PointerDownEvent event) {
    // Third restart path alongside engineCreated and resize (see
    // _maybeSendSetSize) -- a touch on an idle, engine-live map must wake
    // the ticker back up.
    if (_enginePtr != null && _ticker == null) {
      _startTicker();
    }
    _sendTouch(TouchPhase.down, event);
  }

  void _onPointerMove(PointerMoveEvent event) =>
      _sendTouch(TouchPhase.move, event);

  void _onPointerUp(PointerUpEvent event) => _sendTouch(TouchPhase.up, event);

  void _onPointerCancel(PointerCancelEvent event) =>
      _sendTouch(TouchPhase.cancel, event);

  void _maybeSendSetSize(BuildContext context, Size logicalSize) {
    final dpr = MediaQuery.devicePixelRatioOf(context);
    final width = (logicalSize.width * dpr).round();
    final height = (logicalSize.height * dpr).round();
    if (width <= 0 || height <= 0) return;
    if (width == _lastSentWidth &&
        height == _lastSentHeight &&
        dpr == _lastSentDpr) {
      return;
    }
    _lastSentWidth = width;
    _lastSentHeight = height;
    _lastSentDpr = dpr;
    unawaited(
      _channel.invokeMethod('setSize', {
        'width': width,
        'height': height,
        'dpr': dpr,
      }),
    );
    // A stopped ticker restarts only via engineCreated, a resize, or a
    // pointer-down (see _onPointerDown); tiles landing while idle do not
    // wake it.
    if (_enginePtr != null && _ticker == null) {
      _startTicker();
    }
  }

  @override
  void dispose() {
    _stopTicker();
    unawaited(_channel.invokeMethod('dispose'));
    _channel.setMethodCallHandler(null);
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Listener(
      onPointerDown: _onPointerDown,
      onPointerMove: _onPointerMove,
      onPointerUp: _onPointerUp,
      onPointerCancel: _onPointerCancel,
      child: LayoutBuilder(
        builder: (context, constraints) {
          _maybeSendSetSize(context, constraints.biggest);
          final textureId = _textureId;
          return textureId == null
              ? const SizedBox.expand()
              : Texture(textureId: textureId);
        },
      ),
    );
  }
}
