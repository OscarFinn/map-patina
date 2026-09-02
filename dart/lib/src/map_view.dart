/// Minimal widget hosting the map engine's texture.
/// Owns the lifecycle channel + frame ticker; every per-frame call is
/// dart:ffi, the channel carries only cold-path lifecycle messages.
library;

import 'dart:async';
// dart:ffi's Size (its size_t-representing native type) collides with
// dart:ui's Size (via widgets.dart) -- this file only ever needs the latter.
import 'dart:ffi' hide Size;
import 'dart:io' show Platform;
import 'dart:typed_data' show Float64List;

import 'package:ffi/ffi.dart' show malloc;
import 'package:flutter/foundation.dart' show ValueListenable;
import 'package:flutter/scheduler.dart';
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import 'bindings.dart';
import 'fit.dart';
import 'hulls.dart';
import 'location.dart';
import 'patina.dart';
import 'shape_buffer.dart';
import 'shapes.dart';
import 'style.dart';

/// Cold-path only: engine handoff and surface lifecycle. Never per-frame.
const String _lifecycleChannelName = 'patina-map/lifecycle';

/// Displays the native map engine's render output.
/// Hosts a [Texture] once the host platform has handed back a texture id;
/// an empty box before that (first-frame gap only).
class MapPatina extends StatefulWidget {
  const MapPatina({
    super.key,
    required this.cacheDir,
    required this.apiKey,
    this.markerPoints,
    this.initialPose,
    this.onTap,
    this.onLongPress,
  });

  /// Tile cache directory -- resolved and owned by the host app.
  final String cacheDir;

  /// Tile provider API key -- owned by the host app, never hardcoded here.
  final String apiKey;

  /// lng/lat pairs to project every tick, flat `[lng0, lat0, lng1, lat1,
  /// ...]`. Null or empty -- feature off, zero overhead. See
  /// [MapPatinaState.projections] for the projected result.
  final Float64List? markerPoints;

  /// Pose applied on a truly fresh first engine only -- a recreated engine
  /// instead resumes the last pose the dead one published. Null means the
  /// engine boots with no pose write from this widget (see
  /// [MapPatinaState._writeCamera]'s callers).
  final MapPose? initialPose;

  /// Fires on pointer-up when the episode was single-pointer throughout and
  /// stayed within [MapPatinaState._tapTravelPx] of the down position. No
  /// upper time bound of its own: [onLongPress] claims every still episode
  /// that reaches [MapPatinaState._longPressDuration], so a still episode
  /// released before that is exactly a tap. `localPosition` is the DOWN
  /// position -- what the user aimed at. Never fires after [onLongPress] has
  /// fired for the same episode. Detection only -- every pointer event still
  /// forwards to `map_touch` unchanged.
  final void Function(Offset localPosition)? onTap;

  /// Fires once, at [MapPatinaState._longPressDuration], if the pointer is
  /// still down and the episode has stayed within
  /// [MapPatinaState._tapTravelPx] of the down position. `localPosition` is
  /// the down position, same convention as [onTap]. Swallows the episode's
  /// subsequent [onTap].
  final void Function(Offset localPosition)? onLongPress;

  @override
  MapPatinaState createState() => MapPatinaState();
}

/// One [MapPatinaState.projections] publish: [positions] paired with the
/// exact [source] list ([MapPatina.markerPoints]) they were computed from.
/// The token travels with the positions it was computed alongside -- never
/// substitute "the current [MapPatina.markerPoints]" for [source].
final class MarkerProjection {
  const MarkerProjection(this.positions, this.source);

  /// Flat x/y pairs in logical px (NaN pair = behind camera).
  final Float64List positions;

  /// Identity token: the exact list [positions] was projected from.
  /// Compare with `identical()`/`==` on the list reference, never by value.
  final Float64List source;
}

/// Public so the host can reach [projections] via a `GlobalKey<MapPatinaState>`
/// -- the widget itself takes no controller/callback param for this.
class MapPatinaState extends State<MapPatina> with TickerProviderStateMixin {
  // Tap/long-press stillness gate: total pointer travel from the down
  // position, logical px -- past this the episode is a drag, not a tap.
  // Matches Flutter's kTouchSlop.
  static const double _tapTravelPx = 18.0;
  // Long-press fire delay: held this long, still within [_tapTravelPx],
  // fires onLongPress and swallows the episode's tap.
  static const Duration _longPressDuration = Duration(milliseconds: 500);

  late final MethodChannel _channel;

  // Ticker is disposed and created across sleep/wake cycles therefore
  // TickerProviderStateMixin rather than Single variant
  Ticker? _ticker;

  // Observability only (see [onDiagnostics]): how many times
  // widget.markerPoints has changed identity this widget's lifetime. Stamped
  // onto each projection publish so a deferred one can be read against how
  // many further lists arrived between building it and delivering it.
  int _markerPointsGeneration = 0;

  // Set by every wake path, cleared at each tick's start. A wake landing
  // mid-tick (e.g. a settle listener writing an eased camera move) arrives
  // after map_render already reported idle, so the sleep decision must
  // consult this or it stops the ticker with that work still queued.
  bool _wakeRequested = false;

  // One-shot wake for idle-with-a-pending-tile-retry (see _onTick's idle
  // path); any other wake path cancels it via _startTicker/_stopTicker.
  Timer? _wakeTimer;

  // Engine handle as the raw address Kotlin sent -- carried as this int
  // end to end, MapBindings converts it to a Pointer only at the FFI call
  // edge (locked boundary style).
  int? _enginePtr;
  int? _textureId;

  // Tap/long-press episode state -- see _onPointerDown/_armLongPressTimer.
  // _gesturePointerId null means no episode is in flight.
  int? _gesturePointerId;
  Offset? _gestureDownPosition;
  double _gestureMaxTravel = 0.0;
  bool _gestureCancelled = false;
  bool _gestureLongPressFired = false;
  Timer? _longPressTimer;

  int? _lastSentWidth;
  int? _lastSentHeight;
  double? _lastSentDpr;

  // One auto-recreate allowed per render failure; any successful render
  // (status >= 0) clears it. A second consecutive failure stops for good.
  bool _recreatePending = false;

  final MarkerProjectionBuffers _markerBuffers = MarkerProjectionBuffers();
  final MapViewBuffer _viewBuffer = MapViewBuffer();

  // Two-slot delay buffer: ping-ponged each tick so the notifier can publish
  // the PREVIOUS tick's write without allocating a new list once both slots
  // have grown to the marker count (see _projectMarkers).
  Float64List? _slotA;
  Float64List? _slotB;
  // Each slot's own token, published alongside it -- must travel with the
  // SLOT, not with "now". On Android a tick publishes the slot written on
  // the PREVIOUS tick, so its token is that tick's markerPoints, not the
  // current one (see _projectMarkers).
  Float64List? _slotASource;
  Float64List? _slotBSource;
  bool _writeToA = true;

  // Off-tick reprojection target (didUpdateWidget) -- its own buffer, never
  // touching the tick cadence's _slotA/_slotB ping-pong.
  Float64List? _offTickBuffer;

  // Identity token of the last projection actually published, null when that
  // publish carried nothing. The one piece of state that tells a delivered
  // marker list from one a tick computed and no tick ever published -- see
  // [_unpublishedMarkers].
  Float64List? _publishedSource;

  final ValueNotifier<MarkerProjection?> _projections =
      ValueNotifier<MarkerProjection?>(null);

  // The location puck's own reused-buffer vertex query -- independent of
  // _markerBuffers/_slotA/_slotB, which stay scoped to widget.markerPoints
  // (mounting the puck must never perturb the marker overlay's own
  // identity-token pairing).
  final LocationVertexBuffers _locationVertexBuffers = LocationVertexBuffers();
  // The puck's two-slot delay buffer: each tick fills one pair while the
  // other holds last tick's vertices (see _projectLocationVertices). Copies,
  // not views -- every query refills the native buffers behind them.
  Float64List? _puckDotA;
  Float64List? _puckConeA;
  Float64List? _puckDotB;
  Float64List? _puckConeB;
  bool _puckWriteToA = true;
  final ValueNotifier<LocationPuckVertices?> _puckVertices =
      ValueNotifier<LocationPuckVertices?>(null);

  final ValueNotifier<MapPose?> _pose = ValueNotifier<MapPose?>(null);
  final ValueNotifier<MapPose?> _settledPose = ValueNotifier<MapPose?>(null);
  final ValueNotifier<MapView?> _view = ValueNotifier<MapView?>(null);

  // Previous tick's pose-activity (map_render status == 1), for the
  // active-to-stable edge that fires a settle. Starts true so a fresh or
  // recreated engine fires one settle the first time it comes to rest.
  bool _wasPoseActive = true;

  // Previous tick's map_render status, for onDiagnostics' render_status
  // transitions -- null before any tick or right after engine recreation,
  // so the first tick of a fresh engine never counts as a transition.
  int? _lastStatus;

  // Last pose a live engine published, captured in _resetFrameOutputs before
  // it nulls _pose -- so a recreated engine resumes where the dead one was.
  // Only a truly fresh first engine (this still null) falls back to
  // widget.initialPose.
  MapPose? _restorePose;

  // Last insets the app set, reapplied on engineCreated -- a recreated
  // engine boots with zero insets, but the app's own panel state hasn't
  // changed. Null means the app has never called setInsets: zero is correct.
  EdgeInsets? _lastSetInsets;

  // Last style the app set, reapplied on engineCreated -- a recreated
  // engine boots with the built-in default palette. Null means the app has
  // never called setStyle: the default is correct. Mutually exclusive with
  // _lastSetBaseColor (see setStyle/setBaseColor) -- at most one is non-null.
  MapStyle? _lastSetStyle;

  // Last base colour the app set, reapplied on engineCreated -- a recreated
  // engine boots with the built-in default base. Null means the app has
  // never called setBaseColor: the default is correct. Mutually exclusive
  // with _lastSetStyle (see setStyle/setBaseColor).
  Color? _lastSetBaseColor;

  // Last theme the app set, reapplied on engineCreated -- a recreated
  // engine boots with the built-in default theme. Null means the app has
  // never called setTheme: the default is correct.
  MapTheme? _lastSetTheme;

  // Last patina cell set the app set, reapplied on engineCreated -- a
  // recreated engine boots with an empty (cleared) field. Null means the
  // app has never called setPatinaCells: empty is correct.
  List<PatinaCell>? _lastSetCells;

  // Last hull set the app set, reapplied on engineCreated -- a recreated
  // engine boots with an empty (cleared) set. Null means the app has never
  // called setHulls: empty is correct. Independent lifetime from
  // _lastSetCells (see setHulls/setPatinaCells).
  List<Hull>? _lastSetHulls;

  // Last hull style table the app set, reapplied on engineCreated -- a
  // recreated engine boots with the built-in default table. Null means the
  // app has never called setHullStyles: the default is correct.
  List<HullStyle>? _lastSetHullStyles;

  // Last shape set the app set, reapplied on engineCreated -- a recreated
  // engine boots with an empty set. Null means the app has never called
  // setShapes: empty is correct.
  List<MapShape>? _lastSetShapes;

  // Last location fix the app set, reapplied on engineCreated -- a
  // recreated engine boots with no fix (matching how an unset field is
  // already correct across every other cached setter here). Null means no
  // fix is currently set, whether because setLocation was never called or
  // clearLocation cleared it -- a fresh engine's default is the same
  // either way, so the two collapse to one representation.
  ({double lng, double lat, double accuracyM, double? headingDeg})?
  _lastSetLocation;

  // Last location-visibility flag the app set, reapplied on engineCreated --
  // a recreated engine boots with the circle off (see set_location_visible's
  // default), the same "unset field is correct" reasoning as every other
  // cached setter here. Null means never called.
  bool? _lastLocationVisible;

  /// Previous tick's projected marker points, paired with the exact
  /// [MapPatina.markerPoints] list they were computed from -- see
  /// [MarkerProjection]. Null while there's no previous tick yet (fresh
  /// engine) or [MapPatina.markerPoints] is off.
  ValueListenable<MarkerProjection?> get projections => _projections;

  /// This tick's location-puck vertices -- see [LocationPuckVertices].
  /// Consumed by the package's own `LocationPuckDot`/`LocationPuckCone`
  /// widgets, each constructed with a handle to this state; the app itself
  /// has no reason to read this directly, only [setLocation]/
  /// [clearLocation]/[setLocationVisible].
  ValueListenable<LocationPuckVertices?> get locationPuckVertices =>
      _puckVertices;

  /// Current tick's camera pose -- live, no delay buffer (unlike
  /// [projections], which is pixel-locked to the compositor). Null while
  /// there's no engine.
  ValueListenable<MapPose?> get pose => _pose;

  /// Current tick's pose together with the ground [MapViewQuad] the viewport
  /// covers, from one engine read -- selection input, so it publishes live on
  /// both platforms like [pose] rather than through [projections]' delay
  /// buffer. Fires only when the camera or viewport actually moved. Null
  /// while there's no engine.
  ValueListenable<MapView?> get view => _view;

  /// Pose at the most recent settle -- the camera coming to rest, from a
  /// gesture ending, a fling decaying, or a programmatic write landing.
  /// Tiles may still be loading when a settle fires; this is pose
  /// stability, not full idle. A new value is published per settle event --
  /// the listener notification IS the signal, not the value alone. Null
  /// until the first settle and after engine death.
  ValueListenable<MapPose?> get settledPose => _settledPose;

  /// Whether the frame ticker is currently running (false = engine asleep).
  /// Debug/diagnostic read for dev tooling; not a change signal.
  bool get isTicking => _ticker != null;

  /// Opt-in: also report a `projection_publish` event through [onDiagnostics]
  /// for every route a projections publish can take, including the routes
  /// that publish nothing pairable (an empty marker list, a tick-suppressed
  /// content swap, a parity slot with no previous write). Off by default, so
  /// the lifecycle event stream stays exactly what it was for anything
  /// already reading it; a host chasing "markers stopped tracking the ground"
  /// turns it on. Observability only, like [onDiagnostics] itself — the event
  /// and field shapes are not an API promise.
  static bool debugEmitProjectionPublishes = false;

  /// Diagnostics seam into the tick lifecycle -- wake/sleep decisions and
  /// render status transitions, fired as `(event, fields)`. Null is a no-op:
  /// every emit site guards on this before building the fields map, so an
  /// unwired hook costs nothing. Event/field shapes are observability only,
  /// not an API promise.
  void Function(String event, Map<String, Object?> fields)? onDiagnostics;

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
        // Fires again after surface recreation, same textureId reused. Reset
        // the delay buffer -- stale projections from the dead engine must
        // never publish against the fresh one's pose.
        _resetFrameOutputs();
        _clearView();
        _clearPuckSlots();
        // The old engine's last status has nothing to do with the new
        // engine's first tick -- unlike _wasPoseActive/_resetFrameOutputs,
        // this must NOT also reset on every no-markerPoints tick
        // (_projectMarkers), so it lives here rather than there.
        _lastStatus = null;
        final args = (call.arguments as Map).cast<String, Object?>();
        final enginePtr = args['enginePtr']! as int;
        _enginePtr = enginePtr;
        setState(() => _textureId = args['textureId']! as int);
        _sendTileSource(enginePtr);
        // Hot-restart guard: engineCreated before this widget ever sent
        // setSize means the engine predates the widget (attach re-announce)
        // and its live pose must not be stomped with initialPose. A cold
        // engine can only exist after a setSize.
        final pose = _lastSentWidth == null
            ? _restorePose
            : (_restorePose ?? widget.initialPose);
        if (pose != null) {
          _writeCamera(
            lng: pose.lng,
            lat: pose.lat,
            zoom: pose.zoom,
            bearing: pose.bearing,
            pitch: pose.pitch,
            durationS: 0.0,
          );
        }
        final insets = _lastSetInsets;
        if (insets != null) _writeInsets(insets);
        // setStyle and setBaseColor both write the palette -- mutual
        // exclusion (see their doc) means at most one of these is non-null.
        final style = _lastSetStyle;
        final baseColor = _lastSetBaseColor;
        if (style != null) {
          _writeStyle(style);
        } else if (baseColor != null) {
          _writeBaseColor(baseColor);
        }
        final theme = _lastSetTheme;
        if (theme != null) _writeTheme(theme);
        final cells = _lastSetCells;
        if (cells != null) _writePatinaCells(cells);
        final hulls = _lastSetHulls;
        if (hulls != null) _writeHulls(hulls);
        final hullStyles = _lastSetHullStyles;
        if (hullStyles != null) _writeHullStyles(hullStyles);
        final shapes = _lastSetShapes;
        if (shapes != null) _writeShapes(shapes);
        final location = _lastSetLocation;
        if (location != null) {
          _writeLocation(
            lng: location.lng,
            lat: location.lat,
            accuracyM: location.accuracyM,
            headingDeg: location.headingDeg,
          );
        }
        final locationVisible = _lastLocationVisible;
        if (locationVisible != null) _writeLocationVisible(locationVisible);
        _startTicker();
        _emitDiagnostics('wake', () => const {'source': 'surface_created'});
      case 'surfaceDestroyed':
        // TEARDOWN CONTRACT: stop the ticker and drop the handle before
        // returning -- Kotlin frees the native engine on this reply.
        _stopTicker();
        _enginePtr = null;
        _resetFrameOutputs();
        _clearView();
        _clearPuckSlots();
        _lastStatus = null;
    }
  }

  // Engine-lifetime reset for the view channel, deliberately apart from
  // [_resetFrameOutputs]: that one also runs per tick whenever there are no
  // markers to project, and a live engine's view must survive those.
  void _clearView() => _view.value = null;

  void _resetFrameOutputs() {
    if (_pose.value != null) _restorePose = _pose.value;
    _publish(null);
    _slotA = null;
    _slotB = null;
    _slotASource = null;
    _slotBSource = null;
    _writeToA = true;
    _pose.value = null;
    _settledPose.value = null;
    _wasPoseActive = true;
    _puckVertices.value = null;
  }

  void _startTicker() {
    _wakeTimer?.cancel();
    _wakeTimer = null;
    _ticker?.dispose();
    _ticker = createTicker(_onTick)..start();
  }

  /// Every wake path funnels here: starts the ticker when asleep, and
  /// vetoes the current tick's sleep decision when the map is mid-tick --
  /// see [_wakeRequested]. [source] names the wake path, for onDiagnostics.
  void _requestWake(String source) {
    _wakeRequested = true;
    if (_ticker == null) {
      _startTicker();
      _emitDiagnostics('wake', () => {'source': source});
    }
  }

  void _stopTicker() {
    _wakeTimer?.cancel();
    _wakeTimer = null;
    _ticker?.dispose();
    _ticker = null;
  }

  // Guarded so an unwired onDiagnostics never builds a fields map: the
  // callback is read once, and [fields] only runs inside that non-null
  // branch.
  void _emitDiagnostics(String event, Map<String, Object?> Function() fields) {
    final cb = onDiagnostics;
    if (cb != null) cb(event, fields());
  }

  // A fresh engine (first init or after recreation) knows no tile source.
  // Non-Ok is a degraded map (no tiles), not a fatal error -- log and continue.
  void _sendTileSource(int engine) {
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

  // Null fields keep their current value at the FFI edge (see
  // MapBindings.mapSetCamera). No engine returns null; callers already
  // guard on _enginePtr where that distinction matters. durationS is
  // required at every call site -- no default instant/eased choice.
  int? _writeCamera({
    double? lng,
    double? lat,
    double? zoom,
    double? bearing,
    double? pitch,
    required double durationS,
  }) {
    final engine = _enginePtr;
    if (engine == null) return null;
    final status = MapBindings.instance.mapSetCamera(
      engine,
      lng: lng,
      lat: lat,
      zoom: zoom,
      bearing: bearing,
      pitch: pitch,
      durationS: durationS,
    );
    if (status != MapStatus.ok) {
      debugPrint(
        'MapPatina: map_set_camera failed: ${MapBindings.instance.lastError()}',
      );
    }
    return status;
  }

  /// Writes a partial camera pose: null fields keep their current value.
  /// [ease] null is instant, otherwise eases over that duration -- the
  /// write path for dial streams and programmatic moves (centre-on-user,
  /// drill-to-fit) alike. Returns the write's [MapStatus], null with no
  /// live engine.
  int? setCamera({
    double? lng,
    double? lat,
    double? zoom,
    double? bearing,
    double? pitch,
    required Duration? ease,
  }) {
    if (_enginePtr == null) return null;
    final durationS = ease == null
        ? 0.0
        : ease.inMicroseconds / Duration.microsecondsPerSecond;
    final status = _writeCamera(
      lng: lng,
      lat: lat,
      zoom: zoom,
      bearing: bearing,
      pitch: pitch,
      durationS: durationS,
    );
    // A camera write is a wake path like any other -- same guard as touch.
    _requestWake('camera_write');
    return status;
  }

  // No engine, no-op -- callers already guard on _enginePtr where that
  // distinction matters (matches _writeCamera).
  int? _writeFling({
    required double panX,
    required double panY,
    required double bearing,
    required double zoom,
    required double pitch,
  }) {
    final engine = _enginePtr;
    if (engine == null) return null;
    final status = MapBindings.instance.mapFling(
      engine,
      panX: panX,
      panY: panY,
      bearing: bearing,
      zoom: zoom,
      pitch: pitch,
    );
    if (status != MapStatus.ok) {
      debugPrint(
        'MapPatina: map_fling failed: ${MapBindings.instance.lastError()}',
      );
    }
    return status;
  }

  /// Starts a fling on the camera from explicit per-axis velocities, no
  /// touch gesture involved -- deterministic scripted motion.
  /// [panX]/[panY] screen px/s, [bearing]/[pitch] deg/s, [zoom] zoom-levels/s
  /// -- same units [setCamera] reports/accepts in. Zero on an axis starts no
  /// fling there. Returns the write's [MapStatus], null with no live engine.
  int? fling({
    double panX = 0.0,
    double panY = 0.0,
    double bearing = 0.0,
    double zoom = 0.0,
    double pitch = 0.0,
  }) {
    if (_enginePtr == null) return null;
    final status = _writeFling(
      panX: panX,
      panY: panY,
      bearing: bearing,
      zoom: zoom,
      pitch: pitch,
    );
    // A fling write is a wake path like any other -- same guard as touch.
    _requestWake('fling');
    return status;
  }

  // No engine, no-op -- callers already guard on _enginePtr where that
  // distinction matters (matches _writeCamera).
  void _writeInsets(EdgeInsets insets) {
    final engine = _enginePtr;
    if (engine == null) return;
    final status = MapBindings.instance.mapSetInsets(
      engine,
      top: insets.top,
      right: insets.right,
      bottom: insets.bottom,
      left: insets.left,
    );
    if (status != MapStatus.ok) {
      debugPrint(
        'MapPatina: map_set_insets failed: ${MapBindings.instance.lastError()}',
      );
    }
  }

  /// Sets the map's content insets (logical px, matching [EdgeInsets]'
  /// units): the app's panel/overlay chrome, expressed so the camera centre
  /// moves off the surface centre rather than the widget shrinking. Remembered
  /// and reapplied across engine recreation.
  void setInsets(EdgeInsets insets) {
    _lastSetInsets = insets;
    if (_enginePtr == null) return;
    _writeInsets(insets);
    // An inset change moves the rendered centre -- same wake guard as
    // setCamera; the engine's pose/viewport snapshot keeps ticking through it.
    _requestWake('insets');
  }

  // No engine, no-op -- callers already guard on _enginePtr where that
  // distinction matters (matches _writeCamera/_writeInsets).
  void _writeStyle(MapStyle style) {
    final engine = _enginePtr;
    if (engine == null) return;
    final status = MapBindings.instance.mapSetStyle(engine, style.pack());
    if (status != MapStatus.ok) {
      debugPrint(
        'MapPatina: map_set_style failed: ${MapBindings.instance.lastError()}',
      );
    }
  }

  /// Replaces the map's whole palette. Remembered and reapplied across
  /// engine recreation -- see [_lastSetStyle]. Mutually exclusive with
  /// [setBaseColor]: both write the palette, last call wins.
  void setStyle(MapStyle style) {
    _lastSetStyle = style;
    _lastSetBaseColor = null;
    if (_enginePtr == null) return;
    _writeStyle(style);
    // A palette write only shows once a frame renders -- same wake guard as
    // setCamera/setInsets.
    _requestWake('style');
  }

  // No engine, no-op -- callers already guard on _enginePtr where that
  // distinction matters (matches _writeStyle).
  void _writeBaseColor(Color color) {
    final engine = _enginePtr;
    if (engine == null) return;
    final status = MapBindings.instance.mapSetBaseColor(engine, color);
    if (status != MapStatus.ok) {
      debugPrint(
        'MapPatina: map_set_base_color failed: '
        '${MapBindings.instance.lastError()}',
      );
    }
  }

  /// Sets the map's whole base palette from one colour -- the engine
  /// re-resolves its embedded derivation with the root base swapped to
  /// [color], every chained base/row following with authored offsets
  /// intact. Remembered and reapplied across engine recreation -- see
  /// [_lastSetBaseColor]. Mutually exclusive with [setStyle]: both write
  /// the palette, last call wins.
  void setBaseColor(Color color) {
    _lastSetBaseColor = color;
    _lastSetStyle = null;
    if (_enginePtr == null) return;
    _writeBaseColor(color);
    // A palette write only shows once a frame renders -- same wake guard as
    // setStyle/setCamera/setInsets.
    _requestWake('base_color');
  }

  // No engine, no-op -- callers already guard on _enginePtr where that
  // distinction matters (matches _writeStyle).
  void _writeTheme(MapTheme theme) {
    final engine = _enginePtr;
    if (engine == null) return;
    final status = MapBindings.instance.mapSetTheme(engine, theme);
    if (status != MapStatus.ok) {
      debugPrint(
        'MapPatina: map_set_theme failed: ${MapBindings.instance.lastError()}',
      );
    }
  }

  /// Replaces the map's theme. Remembered and reapplied across engine
  /// recreation -- see [_lastSetTheme].
  void setTheme(MapTheme theme) {
    _lastSetTheme = theme;
    if (_enginePtr == null) return;
    _writeTheme(theme);
    // A theme write only shows once a frame renders -- same wake guard as
    // setStyle/setCamera/setInsets.
    _requestWake('theme');
  }

  // No engine, no-op -- callers already guard on _enginePtr where that
  // distinction matters (matches _writeStyle).
  void _writePatinaCells(List<PatinaCell> cells) {
    final engine = _enginePtr;
    if (engine == null) return;
    final status = MapBindings.instance.mapSetPatinaCells(engine, cells);
    if (status != MapStatus.ok) {
      debugPrint(
        'MapPatina: map_set_patina_cells failed: '
        '${MapBindings.instance.lastError()}',
      );
    }
  }

  /// Replaces the map's patina strength field wholesale. Remembered and
  /// reapplied across engine recreation -- see [_lastSetCells]. An empty
  /// list clears the field.
  void setPatinaCells(List<PatinaCell> cells) {
    _lastSetCells = cells;
    if (_enginePtr == null) return;
    _writePatinaCells(cells);
    // A field write only shows once a frame renders -- same wake guard as
    // setStyle/setCamera/setInsets.
    _requestWake('patina_cells');
  }

  // No engine, no-op -- callers already guard on _enginePtr where that
  // distinction matters (matches _writeStyle).
  void _writeHulls(List<Hull> hulls) {
    final engine = _enginePtr;
    if (engine == null) return;
    final status = MapBindings.instance.mapSetHulls(engine, hulls);
    if (status != MapStatus.ok) {
      debugPrint(
        'MapPatina: map_set_hulls failed: ${MapBindings.instance.lastError()}',
      );
    }
  }

  /// Replaces the map's hull set wholesale. Remembered and reapplied across
  /// engine recreation -- see [_lastSetHulls]. An empty list clears the
  /// set. Independent lifetime from [setPatinaCells].
  void setHulls(List<Hull> hulls) {
    _lastSetHulls = hulls;
    if (_enginePtr == null) return;
    _writeHulls(hulls);
    // A hull-set write only shows once a frame renders -- same wake guard
    // as setStyle/setCamera/setInsets.
    _requestWake('hulls');
  }

  // No engine, no-op -- callers already guard on _enginePtr where that
  // distinction matters (matches _writeStyle).
  void _writeHullStyles(List<HullStyle> styles) {
    final engine = _enginePtr;
    if (engine == null) return;
    final status = MapBindings.instance.mapSetHullStyles(engine, styles);
    if (status != MapStatus.ok) {
      debugPrint(
        'MapPatina: map_set_hull_styles failed: '
        '${MapBindings.instance.lastError()}',
      );
    }
  }

  // No engine, no-op -- callers already guard on _enginePtr where that
  // distinction matters (matches _writeStyle).
  void _writeShapes(List<MapShape> shapes) {
    final engine = _enginePtr;
    if (engine == null) return;
    final status = MapBindings.instance.mapSetShapes(
      engine,
      encodeShapes(shapes),
    );
    if (status != MapStatus.ok) {
      debugPrint(
        'MapPatina: map_set_shapes failed: ${MapBindings.instance.lastError()}',
      );
    }
  }

  /// Replaces the map's shape set wholesale -- see [MapShape]. Remembered and
  /// reapplied across engine recreation, like [setHulls]. An empty list clears
  /// the set.
  void setShapes(List<MapShape> shapes) {
    _lastSetShapes = shapes;
    if (_enginePtr == null) return;
    _writeShapes(shapes);
    // A shape-set write only shows once a frame renders -- same wake guard
    // as setStyle/setCamera/setInsets.
    _requestWake('shapes');
  }

  /// Replaces the map's hull style table wholesale. Each [HullStyle] carries
  /// an edge colour (also the style's master opacity), an interior colour,
  /// and a gradient curve -- see [HullStyle]. Remembered and reapplied
  /// across engine recreation -- see [_lastSetHullStyles]. An empty list
  /// resets to the engine's built-in default.
  void setHullStyles(List<HullStyle> styles) {
    _lastSetHullStyles = styles;
    if (_enginePtr == null) return;
    _writeHullStyles(styles);
    // A style-table write only shows once a frame renders -- same wake
    // guard as setStyle/setCamera/setInsets.
    _requestWake('hull_styles');
  }

  // No engine, no-op -- callers already guard on _enginePtr where that
  // distinction matters (matches _writeStyle).
  void _writeLocation({
    required double lng,
    required double lat,
    required double accuracyM,
    double? headingDeg,
  }) {
    final engine = _enginePtr;
    if (engine == null) return;
    final status = MapBindings.instance.mapSetLocation(
      engine,
      lng: lng,
      lat: lat,
      accuracyM: accuracyM,
      headingDeg: headingDeg,
    );
    if (status != MapStatus.ok) {
      debugPrint(
        'MapPatina: map_set_location failed: ${MapBindings.instance.lastError()}',
      );
    }
  }

  /// Sets the map's current location fix: the accuracy circle the engine
  /// draws (ground-space, subject to [setLocationVisible]), plus the dot/
  /// cone vertices [locationPuckVertices] publishes for the package's own
  /// puck widgets. [accuracyM] is the fix's accuracy radius in metres;
  /// [headingDeg] null means no valid heading. Remembered and reapplied
  /// across engine recreation -- see [_lastSetLocation].
  void setLocation({
    required double lng,
    required double lat,
    required double accuracyM,
    double? headingDeg,
  }) {
    _lastSetLocation = (
      lng: lng,
      lat: lat,
      accuracyM: accuracyM,
      headingDeg: headingDeg,
    );
    if (_enginePtr == null) return;
    _writeLocation(
      lng: lng,
      lat: lat,
      accuracyM: accuracyM,
      headingDeg: headingDeg,
    );
    // A location write only shows once a frame renders -- same wake guard
    // as setStyle/setCamera/setInsets.
    _requestWake('location');
  }

  // No engine, no-op -- callers already guard on _enginePtr where that
  // distinction matters (matches _writeLocation).
  void _writeClearLocation() {
    final engine = _enginePtr;
    if (engine == null) return;
    final status = MapBindings.instance.mapClearLocation(engine);
    if (status != MapStatus.ok) {
      debugPrint(
        'MapPatina: map_clear_location failed: '
        '${MapBindings.instance.lastError()}',
      );
    }
  }

  /// Clears the map's location fix: the accuracy circle stops drawing and
  /// [locationPuckVertices] publishes an every-point-NaN snapshot from the
  /// next tick. Remembered (as "no fix") and reapplied across engine
  /// recreation, same as [setLocation].
  void clearLocation() {
    _lastSetLocation = null;
    if (_enginePtr == null) return;
    _writeClearLocation();
    _requestWake('location');
  }

  // No engine, no-op -- callers already guard on _enginePtr where that
  // distinction matters (matches _writeLocation).
  void _writeLocationVisible(bool visible) {
    final engine = _enginePtr;
    if (engine == null) return;
    final status = MapBindings.instance.mapSetLocationVisible(engine, visible);
    if (status != MapStatus.ok) {
      debugPrint(
        'MapPatina: map_set_location_visible failed: '
        '${MapBindings.instance.lastError()}',
      );
    }
  }

  /// Toggles whether the engine draws the accuracy circle: the
  /// location-puck dot widget's own lifecycle switch, on while it's mounted
  /// and off once it isn't -- an app has no reason to call this directly.
  /// Independent of [setLocation]/[clearLocation]: the circle draws only
  /// while this is `true` AND a location is set. Remembered and reapplied
  /// across engine recreation, same as every other cached setter here.
  void setLocationVisible(bool visible) {
    _lastLocationVisible = visible;
    if (_enginePtr == null) return;
    _writeLocationVisible(visible);
    // A visibility write only shows once a frame renders -- same wake guard
    // as setLocation/setStyle/setCamera/setInsets.
    _requestWake('location_visible');
  }

  /// Unprojects [screenXy] (flat logical-px `[x0, y0, x1, y1, ...]`, same
  /// unit as pointer events) to lng/lat degree pairs at the camera's
  /// current pose, or null with no live engine -- mirrors [setCamera]'s
  /// guard. Not a hot path (view-quad corners, tap-to-ground, pin
  /// placement): mallocs native buffers per call, like [mapSetStyle].
  Float64List? unprojectPoints(Float64List screenXy) {
    final engine = _enginePtr;
    if (engine == null) return null;
    final count = screenXy.length ~/ 2;
    if (count == 0) return Float64List(0);

    final inBuf = malloc<Double>(count * 2);
    final outBuf = malloc<Double>(count * 2);
    try {
      inBuf.asTypedList(count * 2).setAll(0, screenXy);
      final status = MapBindings.instance.mapUnprojectPoints(
        engine,
        inBuf,
        count,
        outBuf,
      );
      if (status != MapStatus.ok) {
        debugPrint(
          'MapPatina: map_unproject_points failed: '
          '${MapBindings.instance.lastError()}',
        );
        return null;
      }
      return Float64List.fromList(outBuf.asTypedList(count * 2));
    } finally {
      malloc.free(inBuf);
      malloc.free(outBuf);
    }
  }

  /// Solves the pose that frames [bounds] plus [cards], applying nothing --
  /// the caller decides whether to write it and over what duration. Null
  /// with no live engine or a rejected request. [padding] is uniform
  /// breathing room in px; [insets]/[bearing]/[pitch] default to the
  /// engine's current values when null, except pitch, which only accepts 0
  /// -- a caller mid-flatten must pass it explicitly, not rely on the
  /// in-flight value being read.
  ({double lng, double lat, double zoom})? cameraToFit({
    required FitBounds bounds,
    List<FitCardBox> cards = const [],
    double padding = 0,
    EdgeInsets? insets,
    double? bearing,
    double? pitch,
  }) {
    final engine = _enginePtr;
    if (engine == null) return null;

    final cardBuf = cards.isEmpty ? nullptr : malloc<Double>(cards.length * 4);
    final outBuf = malloc<Double>(3);
    try {
      if (cards.isNotEmpty) {
        final flat = cardBuf.asTypedList(cards.length * 4);
        for (var i = 0; i < cards.length; i++) {
          final card = cards[i];
          flat[i * 4] = card.lng;
          flat[i * 4 + 1] = card.lat;
          flat[i * 4 + 2] = card.width;
          flat[i * 4 + 3] = card.height;
        }
      }
      final status = MapBindings.instance.mapCameraToFit(
        engine,
        bounds.minLng,
        bounds.minLat,
        bounds.maxLng,
        bounds.maxLat,
        cardBuf,
        cards.length,
        padding,
        insets?.top ?? double.nan,
        insets?.right ?? double.nan,
        insets?.bottom ?? double.nan,
        insets?.left ?? double.nan,
        bearing ?? double.nan,
        pitch ?? double.nan,
        outBuf,
      );
      if (status != MapStatus.ok) {
        debugPrint(
          'MapPatina: map_camera_to_fit failed: '
          '${MapBindings.instance.lastError()}',
        );
        return null;
      }
      final out = outBuf.asTypedList(3);
      return (lng: out[0], lat: out[1], zoom: out[2]);
    } finally {
      if (cards.isNotEmpty) malloc.free(cardBuf);
      malloc.free(outBuf);
    }
  }

  /// Turns the engine's own per-frame `PATINA_PERF` logging on/off -- see
  /// map-ffi's `map_set_perf_logging`. A no-op with no live engine, and not
  /// remembered across engine recreation: unlike the setters above, this is
  /// a diagnostic session concern a harness drives once the engine it wants
  /// to profile already exists, not app content the engine should restore
  /// on its own after dying.
  void setPerfLogging(bool enabled) {
    final engine = _enginePtr;
    if (engine == null) return;
    final status = MapBindings.instance.mapSetPerfLogging(engine, enabled);
    if (status != MapStatus.ok) {
      debugPrint(
        'MapPatina: map_set_perf_logging failed: '
        '${MapBindings.instance.lastError()}',
      );
    }
  }

  /// Points the engine's `PATINA_PERF` sink at [path] (truncating any file
  /// already there) -- see map-ffi's `map_set_perf_log_path`. Call before
  /// [setPerfLogging] so no frame logs before the sink exists. A no-op with
  /// no live engine, not remembered across engine recreation -- same as
  /// [setPerfLogging].
  void setPerfLogPath(String path) {
    final engine = _enginePtr;
    if (engine == null) return;
    final status = MapBindings.instance.mapSetPerfLogPath(engine, path);
    if (status != MapStatus.ok) {
      debugPrint(
        'MapPatina: map_set_perf_log_path failed: '
        '${MapBindings.instance.lastError()}',
      );
    }
  }

  void _onTick(Duration elapsed) {
    final engine = _enginePtr;
    if (engine == null) return;
    _wakeRequested = false;
    final status = MapBindings.instance.mapRender(engine);
    if (status >= 0) {
      _recreatePending = false;
      final lastStatus = _lastStatus;
      if (lastStatus != null && lastStatus != status) {
        _emitDiagnostics(
          'render_status',
          () => {'from': lastStatus, 'to': status},
        );
      }
      _lastStatus = status;
      // Same synchronous tick, immediately after map_render -- the
      // frame-sync lock: render and projection see the exact same pose,
      // since Dart's single-threaded callback ordering guarantees no
      // map_touch call can land in between.
      _projectMarkers(engine);
      _projectLocationVertices(engine, status);
      // One read feeds all three camera channels, so the quad a consumer
      // reads alongside a pose is always that pose's own tick. Published
      // ahead of them: a pose listener that also reads [view] then sees this
      // tick's, never the last one's.
      final view = _viewBuffer.read(engine, _view.value);
      if (view != null) {
        // A wake with nothing to move (e.g. a hull push) still re-reads an
        // unchanged camera; the buffer hands back the previous value
        // untouched then, so listeners don't fire with no movement. The
        // settled channel below is exempt -- each settle must fire even at
        // identical numbers.
        if (!identical(view, _view.value)) _view.value = view;
        final pose = view.pose;
        if (!_poseEquals(pose, _pose.value)) _pose.value = pose;
        // Settle edge: active (1) last tick, pose-stable (2 or 0) this tick.
        // No re-fire on 2 -> 0 -- tiles finishing is not a settle.
        if (_wasPoseActive && status != 1) _publishSettle(pose);
      }
      _wasPoseActive = status == 1;
      // 1 = pose active, 2 = pose stable, tiles loading -- keep ticking.
      if (status != 0) return;
      // The pose/settle publishes above run app listeners that may write
      // the camera; the idle status predates those writes, so a wake
      // requested during this tick vetoes its sleep (see _wakeRequested).
      if (_wakeRequested) {
        _emitDiagnostics('sleep_veto', () => const {});
        return;
      }
      _stopTicker();
      _emitDiagnostics('sleep', () => const {});
      _armSleepFlush();
      // Idle. If tile retries are still backed off, wake when the earliest
      // one is due; the fire-time guard makes a stale timer a no-op.
      final wakeMs = MapBindings.instance.mapNextWakeMs(engine);
      if (wakeMs >= 0) {
        _wakeTimer = Timer(Duration(milliseconds: wakeMs), () {
          if (_enginePtr != null) _requestWake('retry_timer');
        });
      }
      return;
    }
    debugPrint(
      'MapPatina: map_render failed: ${MapBindings.instance.lastError()}',
    );
    _stopTicker();
    _enginePtr = null;
    _resetFrameOutputs(); // the engine is poisoned -- nothing more to publish
    _clearView();
    _clearPuckSlots();
    if (_recreatePending) return; // second consecutive failure: stop for good
    _recreatePending = true;
    unawaited(_channel.invokeMethod('recreateEngine'));
  }

  // Every settle notifies, even one whose camera never moved: an unmoved
  // tick reuses the previous [MapPose] instance, and [ValueNotifier] would
  // read that as an unchanged value and swallow the publish. Republishing
  // the same numbers in a fresh instance is what makes the edge observable.
  void _publishSettle(MapPose pose) {
    _settledPose.value = identical(pose, _settledPose.value)
        ? MapPose(
            lng: pose.lng,
            lat: pose.lat,
            zoom: pose.zoom,
            bearing: pose.bearing,
            pitch: pose.pitch,
          )
        : pose;
  }

  /// True when [a] and [b] carry the same five pose fields. [MapPose] has
  /// no value equality by design (see its doc comment), so the per-tick
  /// publish compares fields explicitly instead.
  bool _poseEquals(MapPose a, MapPose? b) {
    if (b == null) return false;
    return a.lng == b.lng &&
        a.lat == b.lat &&
        a.zoom == b.zoom &&
        a.bearing == b.bearing &&
        a.pitch == b.pitch;
  }

  // Marker timing is per-platform, baked in (frame-sync-research.md's locked
  // design) -- a structural consequence of each pipeline, not a runtime flag:
  // - Android: the compositor's queued external texture shows the PREVIOUS
  //   tick's map frame, so publishing the other slot (last tick's write) is
  //   what lines up with what's on screen.
  // - iOS: its texture path (copyPixelBuffer) has no queue stage -- it
  //   samples latest-at-raster, so the slot just written (CURRENT tick) is
  //   the one that lines up.
  void _projectMarkers(int engine) {
    final points = widget.markerPoints;
    if (points == null || points.isEmpty) {
      _resetFrameOutputs();
      // A tick that published null: the engine ran, but there was nothing to
      // project, so the overlay gets no positions this frame either.
      _emitProjectionPublish('in_tick_empty', paired: false);
      return;
    }

    _markerBuffers.project(engine, points);
    final projected = _markerBuffers.output(); // reused native-backed view

    final writeToA = _writeToA;
    Float64List target;
    if (writeToA) {
      target = (_slotA?.length == projected.length)
          ? _slotA!
          : (_slotA = Float64List(projected.length));
      _slotASource = points;
    } else {
      target = (_slotB?.length == projected.length)
          ? _slotB!
          : (_slotB = Float64List(projected.length));
      _slotBSource = points;
    }
    target.setAll(0, projected); // copy out before the buffer's next overwrite

    if (Platform.isIOS) {
      _publish(MarkerProjection(target, points));
      _emitProjectionPublish('in_tick', paired: true);
    } else {
      // Publish the OTHER slot -- last tick's write -- paired with THAT
      // slot's own token, never the list just projected above.
      final publishPositions = writeToA ? _slotB : _slotA;
      final publishSource = writeToA ? _slotBSource : _slotASource;
      _publish(
        publishPositions == null
            ? null
            : MarkerProjection(publishPositions, publishSource!),
      );
      // The parity route's own reading: a null here is the delay buffer
      // having nothing from last tick to pair with, which is a publish the
      // overlay cannot use however fresh the pose behind it is.
      _emitProjectionPublish(
        'in_tick_parity',
        paired: publishPositions != null,
        stale: publishSource != null && !identical(publishSource, points),
      );
    }
    _writeToA = !writeToA;
  }

  // Observability only -- see [onDiagnostics]. Names which of the three
  // publish routes emitted, whether it carried positions at all, and the
  // marker-list generation it was built against, so a consumer can tell a
  // publish the overlay could pair from one it structurally could not.
  void _emitProjectionPublish(
    String path, {
    required bool paired,
    bool stale = false,
    int? builtAtGeneration,
  }) {
    if (!debugEmitProjectionPublishes) return;
    _emitDiagnostics(
      'projection_publish',
      () => {
        'path': path,
        'paired': paired,
        'stale': stale,
        'generation': _markerPointsGeneration,
        if (builtAtGeneration != null) 'builtAtGeneration': builtAtGeneration,
        if (builtAtGeneration != null)
          'turnover': _markerPointsGeneration - builtAtGeneration,
        'ticking': _ticker != null,
      },
    );
  }

  // The single write point for [projections]: every route publishes through
  // here so [_publishedSource] stays exact, which is what makes an
  // undelivered marker list identifiable at all.
  void _publish(MarkerProjection? value) {
    _projections.value = value;
    _publishedSource = value?.source;
  }

  // The current marker list if nothing has ever published it, else null. A
  // list computed into a delay slot but published by no route is exactly the
  // one the sleep flush owes -- both when the pairing slot was empty and
  // when the tick published an older list's positions instead.
  Float64List? get _unpublishedMarkers {
    final points = widget.markerPoints;
    if (points == null || points.isEmpty) return null;
    return identical(points, _publishedSource) ? null : points;
  }

  /// Publishes this tick's location-puck vertices from the engine. While the
  /// camera moves, Android publishes the previous tick's -- the surface is
  /// still showing that frame -- so the puck stays glued to the map image.
  void _projectLocationVertices(int engine, int renderStatus) {
    if (_lastSetLocation == null) {
      _puckVertices.value = null;
      _clearPuckSlots();
      return;
    }
    _locationVertexBuffers.query(engine);

    final writeToA = _puckWriteToA;
    final dot = writeToA
        ? (_puckDotA ??= Float64List(kLocationDotVertexCount * 2))
        : (_puckDotB ??= Float64List(kLocationDotVertexCount * 2));
    final cone = writeToA
        ? (_puckConeA ??= Float64List(kLocationConeVertexCount * 2))
        : (_puckConeB ??= Float64List(kLocationConeVertexCount * 2));
    dot.setAll(0, _locationVertexBuffers.dotPoints);
    cone.setAll(0, _locationVertexBuffers.conePoints);
    _puckWriteToA = !writeToA; // next tick fills the other pair

    // The wait only applies while the camera moves: a fix landing on a
    // resting map would otherwise sit in a slot no tick ever publishes.
    if (Platform.isIOS || renderStatus != 1) {
      _puckVertices.value = LocationPuckVertices(
        dotPoints: dot,
        conePoints: cone,
      );
      return;
    }
    // Publish the other pair -- last tick's vertices, and nothing at all
    // until a second tick has filled it: the puck appears one tick late.
    final delayedDot = writeToA ? _puckDotB : _puckDotA;
    final delayedCone = writeToA ? _puckConeB : _puckConeA;
    _puckVertices.value = delayedDot == null
        ? null
        : LocationPuckVertices(dotPoints: delayedDot, conePoints: delayedCone!);
  }

  // Drops both slot pairs so vertices projected against a dead pose can
  // never publish.
  void _clearPuckSlots() {
    _puckDotA = null;
    _puckConeA = null;
    _puckDotB = null;
    _puckConeB = null;
    _puckWriteToA = true;
  }

  /// Reprojects [MapPatina.markerPoints] outside the tick cadence -- content
  /// changing (recluster/cull) while idle, or any rebuild carrying a new
  /// list. Own buffer, own publish: does not touch `_slotA`/`_slotB`/
  /// `_writeToA`, which only make sense inside a tick's parity flip.
  @override
  void didUpdateWidget(MapPatina oldWidget) {
    super.didUpdateWidget(oldWidget);
    final points = widget.markerPoints;
    if (identical(points, oldWidget.markerPoints)) return;
    _markerPointsGeneration++;
    final engine = _enginePtr;
    if (engine == null) {
      _emitProjectionPublish('no_engine', paired: false);
      return;
    }

    if (points == null || points.isEmpty) {
      _publishAfterBuild(null);
      _emitProjectionPublish('off_tick_cleared', paired: false);
      return;
    }

    // Guarded to idle (_ticker == null): a live tick cadence means the
    // compositor hasn't caught up to the last render yet (Android's
    // structural one-frame delay), so publishing here would mispair with
    // what's still on screen. Left alone, the next in-tick call picks the
    // new list up on its own cadence -- a held frame, not a fix (see
    // frame-sync-research.md's off-tick section) -- which is what the
    // identity token is for: the overlay holds rather than mispaints.
    if (_ticker != null) {
      // Not a publish: the new list is deliberately left for the next tick to
      // pick up. Counted because a run of these is exactly the overlay
      // holding its last positions while fresh lists keep arriving.
      _emitProjectionPublish('suppressed_ticking', paired: false);
      return;
    }

    final builtAt = _markerPointsGeneration;
    _publishAfterBuild(
      _projectAtRest(engine, points),
      onDelivered: () => _emitProjectionPublish(
        'off_tick_deferred',
        paired: true,
        builtAtGeneration: builtAt,
      ),
    );
  }

  // Off-tick projection: no render has happened since the last tick, so the
  // pose hasn't moved -- projecting now is exact, the same guarantee as the
  // in-tick call, and the result is the correct publish immediately (no
  // delay slot to pair with, nothing pending). Own buffer, never the slots.
  MarkerProjection _projectAtRest(int engine, Float64List points) {
    _markerBuffers.project(engine, points);
    final projected = _markerBuffers.output();
    final target = (_offTickBuffer?.length == projected.length)
        ? _offTickBuffer!
        : (_offTickBuffer = Float64List(projected.length));
    target.setAll(0, projected);
    return MarkerProjection(target, points);
  }

  // A list that arrives mid-cadence is left to the tick that follows it; when
  // that tick is the last one, its positions are computed and never
  // published. Delivery waits one scheduled frame -- the compositor pass that
  // dequeues the final render -- so it pairs with the image left on screen.
  void _armSleepFlush() {
    final points = _unpublishedMarkers;
    if (points == null) return;
    final builtAt = _markerPointsGeneration;
    SchedulerBinding.instance.scheduleFrameCallback((_) {
      SchedulerBinding.instance.addPostFrameCallback(
        (_) => _deliverSleepFlush(points, builtAt),
      );
    });
  }

  // Publishes straight out: the post-frame phase is past build/layout/paint
  // already, the same window [_publishAfterBuild] defers into.
  void _deliverSleepFlush(Float64List armed, int builtAt) {
    final engine = _enginePtr;
    if (!mounted || engine == null) return;
    // A resumed cadence owns delivery again, and a newer list has its own
    // idle-path publish -- either way this flush is no longer the route.
    if (_ticker != null || !identical(armed, _unpublishedMarkers)) return;
    _publish(_projectAtRest(engine, armed));
    _emitProjectionPublish(
      'sleep_flush',
      paired: true,
      builtAtGeneration: builtAt,
    );
  }

  // didUpdateWidget runs during the build phase: publishing straight into
  // _projections here would notify listeners synchronously, and a listener
  // that calls setState in response can hit "setState() called during
  // build" if its element already built this frame. Deferring to a
  // post-frame callback publishes once build/layout/paint are done, when no
  // such phase is in progress -- safe regardless of listener/tree order.
  // [onDelivered] fires after the value actually lands, for observability
  // only -- the gap between building a deferred publish and delivering it is
  // the window further marker lists can arrive in.
  void _publishAfterBuild(
    MarkerProjection? value, {
    VoidCallback? onDelivered,
  }) {
    SchedulerBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      _publish(value);
      onDelivered?.call();
    });
  }

  // Hot path: pointer events cross straight to Rust's TouchController, which
  // owns all gesture recognition. localPosition is logical px, no dpr
  // conversion (locked; the camera is logical-native). timeStamp rides along:
  // arrival-time stamping lies when a stalled frame delivers a batch.
  void _sendTouch(int phase, PointerEvent event) {
    final engine = _enginePtr;
    if (engine == null) return; // no queueing while the engine is absent
    final status = MapBindings.instance.mapTouch(
      engine,
      event.pointer,
      phase,
      event.localPosition.dx,
      event.localPosition.dy,
      event.timeStamp.inMicroseconds / 1e6,
    );
    if (status != MapStatus.ok) {
      debugPrint(
        'MapPatina: map_touch failed: ${MapBindings.instance.lastError()}',
      );
    }
  }

  void _onPointerDown(PointerDownEvent event) {
    // A touch on an idle, engine-live map must wake the ticker back up.
    if (_enginePtr != null) _requestWake('touch_down');
    _sendTouch(TouchPhase.down, event);

    if (_gesturePointerId == null) {
      // First pointer of a fresh episode: arm tap/long-press detection.
      _gesturePointerId = event.pointer;
      _gestureDownPosition = event.localPosition;
      _gestureMaxTravel = 0.0;
      _gestureCancelled = false;
      _gestureLongPressFired = false;
      _armLongPressTimer();
    } else if (event.pointer != _gesturePointerId) {
      // A second pointer touching down cancels both for the episode.
      _cancelGesture();
    }
  }

  void _armLongPressTimer() {
    _longPressTimer?.cancel();
    _longPressTimer = Timer(_longPressDuration, () {
      final downPosition = _gestureDownPosition;
      if (_gestureCancelled || downPosition == null) return;
      _gestureLongPressFired = true;
      widget.onLongPress?.call(downPosition);
    });
  }

  void _cancelGesture() {
    _gestureCancelled = true;
    _longPressTimer?.cancel();
    _longPressTimer = null;
  }

  void _onPointerMove(PointerMoveEvent event) {
    // Not just down: idle can set in under a resting finger (pose stable,
    // tiles settled), and the next move must resume rendering.
    if (_enginePtr != null) _requestWake('touch_move');
    _sendTouch(TouchPhase.move, event);

    final downPosition = _gestureDownPosition;
    if (!_gestureCancelled &&
        event.pointer == _gesturePointerId &&
        downPosition != null) {
      final travel = (event.localPosition - downPosition).distance;
      if (travel > _gestureMaxTravel) _gestureMaxTravel = travel;
      if (_gestureMaxTravel > _tapTravelPx) _cancelGesture();
    }
  }

  void _onPointerUp(PointerUpEvent event) {
    _sendTouch(TouchPhase.up, event);

    if (event.pointer != _gesturePointerId) return;
    _longPressTimer?.cancel();
    _longPressTimer = null;
    final cancelled = _gestureCancelled;
    final longPressFired = _gestureLongPressFired;
    final downPosition = _gestureDownPosition;
    _gesturePointerId = null;
    if (cancelled || longPressFired || downPosition == null) return;
    widget.onTap?.call(downPosition);
  }

  void _onPointerCancel(PointerCancelEvent event) {
    _sendTouch(TouchPhase.cancel, event);
    if (event.pointer == _gesturePointerId) {
      _cancelGesture();
      _gesturePointerId = null;
    }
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
    // A stopped ticker restarts via engineCreated, a touch, the retry wake
    // timer, or this resize path.
    if (_enginePtr != null) _requestWake('resize');
  }

  @override
  void dispose() {
    _stopTicker();
    _longPressTimer?.cancel();
    unawaited(_channel.invokeMethod('dispose'));
    _channel.setMethodCallHandler(null);
    _markerBuffers.dispose();
    _projections.dispose();
    _locationVertexBuffers.dispose();
    _puckVertices.dispose();
    _viewBuffer.dispose();
    _pose.dispose();
    _settledPose.dispose();
    _view.dispose();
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
