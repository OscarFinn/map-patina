/// Hull and hull-style types crossing to `map_set_hulls` /
/// `map_set_hull_styles`.
library;

import 'dart:typed_data' show Float64List;
import 'dart:ui' show Color;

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

/// Edge-to-interior gradient shape a [HullStyle] bakes. Mirrors
/// `map_set_hull_styles`'s curve-ID table (map-ffi/src/hulls.rs) -- that doc
/// comment is the numbering's source of truth; these values are pinned by
/// construction here.
enum HullCurve {
  linear(0),
  pow(1),
  smoothstep(2);

  const HullCurve(this.wire);

  /// The byte `map_set_hull_styles` reads as this curve's ID.
  final int wire;
}

/// Hue travel direction a [HullStyle]'s OKLCH bake takes from [HullStyle.edge]
/// to [HullStyle.interior]. Mirrors `map_set_hull_styles`'s hue-direction
/// byte (map-ffi/src/hulls.rs) -- that doc comment is the numbering's source
/// of truth; these values are pinned by construction here. On the hue-degree
/// circle, anticlockwise means increasing degrees (the standard maths angle
/// direction) and clockwise means decreasing -- stated once, here.
enum HueDirection {
  shortest(0),
  anticlockwise(1),
  clockwise(2),
  longest(3);

  const HueDirection(this.wire);

  /// The byte `map_set_hull_styles` reads as this direction's ID.
  final int wire;
}

/// One hull style-table entry, crossing to `map_set_hull_styles`.
/// The engine interpolates [edge] to [interior] in OKLCH, shaped by [curve]
/// over [span] of the strip, travelling hue in [hueDirection].
final class HullStyle {
  HullStyle({
    required this.edge,
    Color? interior,
    this.curve = HullCurve.linear,
    this.hueDirection = HueDirection.shortest,
    this.span = 1.0,
  }) : interior = interior ?? edge.withAlpha(0),
       assert(span > 0 && span <= 1, 'span must be > 0 and <= 1');

  /// Colour + opacity at the hull rim (d=0). Alpha doubles as the style's
  /// master opacity -- rings and border scale by it.
  final Color edge;

  /// Colour + opacity at full strip depth (d=1), the deep-interior tint.
  /// Defaults to [edge] at alpha 0: fade to nothing.
  final Color interior;

  /// Gradient shape between [edge] and [interior].
  final HullCurve curve;

  /// Hue travel direction the OKLCH interpolation takes between [edge] and
  /// [interior]'s hues. Defaults to shortest arc.
  final HueDirection hueDirection;

  /// Fraction of the strip the gradient runs over, `(0, 1]`. Past it, the
  /// interior colour/alpha holds. Defaults to 1.0: the gradient spans the
  /// full strip.
  final double span;
}
