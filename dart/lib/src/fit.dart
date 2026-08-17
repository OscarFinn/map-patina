/// Input types for `map_camera_to_fit` -- see [MapPatinaState.cameraToFit].
library;

import 'dart:math' as math;

/// A lng/lat box to frame. Ground geometry, so it shrinks as the camera zooms
/// out, unlike a [FitCardBox].
final class FitBounds {
  const FitBounds({
    required this.minLng,
    required this.minLat,
    required this.maxLng,
    required this.maxLat,
  }) : assert(maxLng > minLng, 'bounds need a span in lng'),
       assert(maxLat > minLat, 'bounds need a span in lat');

  /// The box around [points] (flat `[lng, lat, ...]` degree pairs), or null
  /// when they have no span on either axis -- the caller owns whatever floor
  /// policy a degenerate set deserves.
  static FitBounds? around(Iterable<double> points) {
    var minLng = double.infinity;
    var minLat = double.infinity;
    var maxLng = double.negativeInfinity;
    var maxLat = double.negativeInfinity;
    final flat = points.toList(growable: false);
    for (var i = 0; i + 1 < flat.length; i += 2) {
      final lng = flat[i];
      final lat = flat[i + 1];
      if (lng < minLng) minLng = lng;
      if (lng > maxLng) maxLng = lng;
      if (lat < minLat) minLat = lat;
      if (lat > maxLat) maxLat = lat;
    }
    if (maxLng <= minLng || maxLat <= minLat) return null;
    return FitBounds(
      minLng: minLng,
      minLat: minLat,
      maxLng: maxLng,
      maxLat: maxLat,
    );
  }

  final double minLng;
  final double minLat;
  final double maxLng;
  final double maxLat;

  /// This box grown by [metres] on all sides, at [maxLat]'s own scale so the
  /// growth never under-covers the box's colder edge.
  FitBounds expandedByMetres(double metres) {
    assert(metres >= 0, 'expansion must not be negative');
    if (metres == 0) return this;
    const metresPerLatDegree = 111320.0;
    final dLat = metres / metresPerLatDegree;
    final worstLat = maxLat.abs() > minLat.abs() ? maxLat : minLat;
    final cosLat = math.cos(worstLat * math.pi / 180.0);
    // A pole-adjacent box degenerates rather than growing without bound; this
    // app never gets near it, but an unguarded divide would be a NaN.
    final dLng = cosLat.abs() < 1e-6 ? dLat : dLat / cosLat.abs();
    return FitBounds(
      minLng: minLng - dLng,
      minLat: minLat - dLat,
      maxLng: maxLng + dLng,
      maxLat: maxLat + dLat,
    );
  }

  @override
  String toString() =>
      'FitBounds($minLng, $minLat -> $maxLng, $maxLat)';
}

/// One fixed-size screen box anchored to a ground position, its
/// **bottom-middle** at that position -- a marker card floating above its
/// anchor. Logical px, unaffected by zoom.
final class FitCardBox {
  const FitCardBox({
    required this.lng,
    required this.lat,
    required this.width,
    required this.height,
  }) : assert(width >= 0, 'width must not be negative'),
       assert(height >= 0, 'height must not be negative');

  final double lng;
  final double lat;

  /// Logical px, centred on the anchor.
  final double width;

  /// Logical px, entirely above the anchor.
  final double height;

  @override
  String toString() => 'FitCardBox($lng, $lat, ${width}x$height)';
}
