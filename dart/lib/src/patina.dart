/// Patina strength-field cell type crossing to `map_set_patina_cells`.
library;

import 'dart:typed_data' show Float64List;

/// One patina strength-field cell: a boundary ring (flat lng/lat degree
/// pairs, canonical order, matching the pose boundary convention) plus a
/// 0-255 strength. Mirrors map-core's `PatinaCell` -- the engine doesn't
/// know these are H3 cells, so neither does this type.
final class PatinaCell {
  PatinaCell({required this.ring, required this.strength})
    : assert(ring.length >= 6, 'ring needs at least 3 (lng,lat) pairs'),
      assert(ring.length.isEven, 'ring must be flat (lng,lat) pairs'),
      assert(strength >= 0 && strength <= 255, 'strength must be 0-255');

  /// Flat (lng, lat) degree pairs, cell boundary ring.
  final Float64List ring;

  /// 0-255 patina strength for this cell.
  final int strength;
}
