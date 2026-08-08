/// Hull type crossing to `map_set_hulls`.
library;

import 'dart:typed_data' show Float64List;

/// One hull: a convex boundary ring (flat lng/lat degree pairs, canonical
/// order, matching the pose boundary convention) plus a fractional ring
/// count and a style-table index. Mirrors map-core's `Hull` -- the engine
/// doesn't know what a hull represents app-side, so neither does this type.
final class Hull {
  Hull({required this.ring, required this.rings, required this.style})
    : assert(ring.length >= 6, 'ring needs at least 3 (lng,lat) pairs'),
      assert(ring.length.isEven, 'ring must be flat (lng,lat) pairs'),
      assert(rings >= 0 && rings.isFinite, 'rings must be finite and >= 0'),
      assert(style >= 0 && style <= 255, 'style must be 0-255');

  /// Flat (lng, lat) degree pairs, convex hull boundary ring.
  final Float64List ring;

  /// Fractional ring count this hull bakes into its edge-distance field.
  final double rings;

  /// 0-255 index into the hull style table (see `setHullStyles`).
  final int style;
}
