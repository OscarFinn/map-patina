/// The location puck: two separately mountable dumb painters,
/// `LocationPuckDot` and `LocationPuckCone`, each drawing its own slice of
/// the engine-supplied vertex stream -- see `location.dart`'s
/// `LocationPuckVertices`. No geometry math here: the dot's ground-plane
/// ellipse and the cone's world-space fan are both `map_core::puck`'s work,
/// already projected to screen-space vertices by the time they reach Dart.
library;

import 'dart:typed_data' show Float64List;

import 'package:flutter/foundation.dart' show ValueListenable;
import 'package:flutter/widgets.dart';

import 'location.dart';
import 'map_view.dart';

/// Dot fill colour -- provisional blue-purple, distinct from the map's own
/// orange/green palette so the puck never reads as map content. Oscar
/// retunes on device.
const Color kLocationPuckDotColor = Color(0xFF5B5BE0);

/// Dot ring (outline) colour: a near-white edge so the dot reads against
/// both dark and light map content. Provisional.
const Color kLocationPuckDotRingColor = Color(0xFFF0F0FF);

/// Dot ring stroke width, logical px.
const double kLocationPuckDotRingWidthPx = 2.0;

/// Heading cone fill colour, translucent -- same family as the dot.
const Color kLocationPuckConeColor = Color(0x555B5BE0);

/// Blur sigma softening the cone's edges into the dot rather than a hard
/// wedge.
const double kLocationPuckConeBlurSigma = 6.0;

/// `flat` (screen-space xy pairs) as a closed [Path] -- `null` if `flat` is
/// empty or carries a NaN pair anywhere, `map_core::puck`'s "nothing to draw
/// here" convention (see `LocationPuckVertices`'s doc). A single shared
/// reader so the dot's ring and the cone's fan can never disagree on what
/// "nothing to draw" means.
Path? _closedPathFrom(Float64List flat) {
  if (flat.isEmpty) return null;
  final path = Path();
  for (var i = 0; i < flat.length; i += 2) {
    final x = flat[i];
    final y = flat[i + 1];
    if (x.isNaN || y.isNaN) return null;
    if (i == 0) {
      path.moveTo(x, y);
    } else {
      path.lineTo(x, y);
    }
  }
  path.close();
  return path;
}

/// The dot: a ground-plane ring at the current location fix, engine-sized
/// to a constant apparent screen radius (an ellipse once projected under
/// pitch -- see `map_core::puck::dot_vertices`). This widget is also the
/// location puck's own lifecycle switch: mounting it turns on the engine's
/// accuracy-circle draw (`MapPatinaState.setLocationVisible`), unmounting it
/// turns it back off, independent of whether `setLocation` keeps landing.
/// Draws nothing until the first fix lands. Repaints off the vertex stream,
/// no per-tick rebuild.
class LocationPuckDot extends StatefulWidget {
  const LocationPuckDot({super.key, required this.mapState});

  /// The live map state this puck tracks -- reached however the app
  /// already reaches other [MapPatinaState] methods (typically a
  /// `GlobalKey<MapPatinaState>.currentState`).
  final MapPatinaState mapState;

  @override
  State<LocationPuckDot> createState() => _LocationPuckDotState();
}

class _LocationPuckDotState extends State<LocationPuckDot> {
  @override
  void initState() {
    super.initState();
    widget.mapState.setLocationVisible(true);
  }

  @override
  void didUpdateWidget(covariant LocationPuckDot oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (identical(oldWidget.mapState, widget.mapState)) return;
    // mounted-guarded, same reason as dispose(): a swap can race the old
    // map state's own teardown.
    if (oldWidget.mapState.mounted) oldWidget.mapState.setLocationVisible(false);
    widget.mapState.setLocationVisible(true);
  }

  @override
  void dispose() {
    // Guarded: a whole-tree teardown can unmount the map state before this
    // widget's own dispose runs, and setLocationVisible's wake path needs a
    // live State to touch its ticker.
    if (widget.mapState.mounted) widget.mapState.setLocationVisible(false);
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return IgnorePointer(
      child: CustomPaint(
        size: Size.infinite,
        painter: _LocationDotPainter(
          vertices: widget.mapState.locationPuckVertices,
        ),
      ),
    );
  }
}

class _LocationDotPainter extends CustomPainter {
  _LocationDotPainter({required this.vertices}) : super(repaint: vertices);

  final ValueListenable<LocationPuckVertices?> vertices;

  @override
  void paint(Canvas canvas, Size size) {
    final ring = vertices.value?.dotPoints;
    if (ring == null) return;
    final path = _closedPathFrom(ring);
    if (path == null) return;
    canvas.drawPath(path, Paint()..color = kLocationPuckDotColor);
    canvas.drawPath(
      path,
      Paint()
        ..color = kLocationPuckDotRingColor
        ..style = PaintingStyle.stroke
        ..strokeWidth = kLocationPuckDotRingWidthPx,
    );
  }

  @override
  bool shouldRepaint(covariant _LocationDotPainter oldDelegate) =>
      oldDelegate.vertices != vertices;
}

/// The heading cone: a world-space sector fanned out from the current
/// location fix, rotated by its heading and engine-sized to a constant
/// apparent screen length (see `map_core::puck::cone_vertices`) -- counter-
/// rotates against bearing and foreshortens under pitch for free, the same
/// projection pipeline the dot rides. A dumb painter with no lifecycle
/// side effect of its own (unlike [LocationPuckDot]); draws nothing while
/// the fix carries no valid heading. Repaints off the vertex stream, no
/// per-tick rebuild.
class LocationPuckCone extends StatelessWidget {
  const LocationPuckCone({super.key, required this.mapState});

  /// The live map state this puck tracks -- see [LocationPuckDot.mapState].
  final MapPatinaState mapState;

  @override
  Widget build(BuildContext context) {
    return IgnorePointer(
      child: CustomPaint(
        size: Size.infinite,
        painter: _LocationConePainter(vertices: mapState.locationPuckVertices),
      ),
    );
  }
}

class _LocationConePainter extends CustomPainter {
  _LocationConePainter({required this.vertices}) : super(repaint: vertices);

  final ValueListenable<LocationPuckVertices?> vertices;

  @override
  void paint(Canvas canvas, Size size) {
    final fan = vertices.value?.conePoints;
    if (fan == null) return;
    final path = _closedPathFrom(fan);
    if (path == null) return;
    canvas.drawPath(
      path,
      Paint()
        ..color = kLocationPuckConeColor
        ..maskFilter = const MaskFilter.blur(
          BlurStyle.normal,
          kLocationPuckConeBlurSigma,
        ),
    );
  }

  @override
  bool shouldRepaint(covariant _LocationConePainter oldDelegate) =>
      oldDelegate.vertices != vertices;
}
