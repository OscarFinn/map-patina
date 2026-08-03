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
  const MapPatina({super.key});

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

  @override
  void initState() {
    super.initState();
    _channel = MethodChannel(_lifecycleChannelName)
      ..setMethodCallHandler(_onLifecycleCall);
  }

  Future<void> _onLifecycleCall(MethodCall call) async {
    switch (call.method) {
      case 'engineCreated':
        // Fires again after surface recreation, same textureId reused.
        final args = (call.arguments as Map).cast<String, Object?>();
        _enginePtr = args['enginePtr']! as int;
        setState(() => _textureId = args['textureId']! as int);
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

  void _onTick(Duration elapsed) {
    final address = _enginePtr;
    if (address == null) return;
    final engine = Pointer<Void>.fromAddress(address);
    final status = MapBindings.instance.mapRender(engine);
    if (status == 1) return;
    if (status < 0) {
      debugPrint(
        'MapPatina: map_render failed: ${MapBindings.instance.lastError()}',
      );
    }
    _stopTicker();
  }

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
    // Point-3 seam: this run's only restart paths are engineCreated and a
    // resize; demand-driven wake (e.g. tiles landing while idle) is point 3.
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
    return LayoutBuilder(
      builder: (context, constraints) {
        _maybeSendSetSize(context, constraints.biggest);
        final textureId = _textureId;
        return textureId == null
            ? const SizedBox.expand()
            : Texture(textureId: textureId);
      },
    );
  }
}
