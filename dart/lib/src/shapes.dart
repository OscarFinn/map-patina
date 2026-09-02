/// Layered shapes crossing to `map_set_shapes`: a ring of lng/lat points, the
/// morphology dials that thicken it into a painted area, and the stack of
/// fills and strokes that paints it. Every type here is an immutable value, so
/// two shapes built the same way carry equal stacks and share one style index
/// on the wire.
library;

import 'dart:ui' show Color;

/// One point, longitude and latitude in degrees -- the order the engine reads
/// everywhere.
final class LngLat {
  const LngLat(this.lng, this.lat);

  final double lng;
  final double lat;

  @override
  bool operator ==(Object other) =>
      other is LngLat && other.lng == lng && other.lat == lat;

  @override
  int get hashCode => Object.hash(lng, lat);

  @override
  String toString() => 'LngLat($lng, $lat)';
}

/// Unit a [Length] is measured in. The wire byte is `map_set_shapes`'s
/// length unit: 0 pixels, 1 metres.
enum LengthUnit {
  pixels(0),
  metres(1);

  const LengthUnit(this.wire);

  /// The byte `map_set_shapes` reads as this unit's id.
  final int wire;
}

/// A distance in one of the two units the engine resolves: screen pixels,
/// fixed however far the camera is zoomed, or ground metres, growing and
/// shrinking with the map.
final class Length {
  const Length.pixels(this.value)
    : unit = LengthUnit.pixels,
      assert(value >= 0, 'a length must be >= 0');

  const Length.metres(this.value)
    : unit = LengthUnit.metres,
      assert(value >= 0, 'a length must be >= 0');

  final double value;
  final LengthUnit unit;

  @override
  bool operator ==(Object other) =>
      other is Length && other.unit == unit && other.value == value;

  @override
  int get hashCode => Object.hash(unit, value);

  @override
  String toString() => 'Length.${unit.name}($value)';
}

/// Where a shape's brush runs against its ring.
enum ShapeAlign {
  /// The ink's outer edge sits on the ring.
  inside(0),

  /// The brush straddles the ring.
  centre(1),

  /// The ink's inner edge sits on the ring.
  outside(2);

  const ShapeAlign(this.wire);

  /// The byte `map_set_shapes` reads as this align's id.
  final int wire;
}

/// How a shape's brush sizes itself along the ring.
enum ShapeFit {
  /// The brush shrinks to what fits at each point -- corners inscribed.
  adjusting(0),

  /// One radius everywhere, thin parts showing the full width.
  consistent(1);

  const ShapeFit(this.wire);

  /// The byte `map_set_shapes` reads as this fit's id.
  final int wire;
}

/// Shape a gradient fill takes from the rim inwards.
enum GradientCurve {
  linear(0),
  pow(1),
  smoothstep(2);

  const GradientCurve(this.wire);

  /// The byte `map_set_shapes` reads as this curve's id.
  final int wire;
}

/// Direction the OKLCH interpolation travels round the hue circle between a
/// gradient's two colours. Anticlockwise means increasing hue degrees.
enum GradientHue {
  shortest(0),
  anticlockwise(1),
  clockwise(2),
  longest(3);

  const GradientHue(this.wire);

  /// The byte `map_set_shapes` reads as this direction's id.
  final int wire;
}

/// Where a stroke's width sits against the contour it traces.
enum StrokeAlign {
  inside(0),
  centre(1),
  outside(2);

  const StrokeAlign(this.wire);

  /// The byte `map_set_shapes` reads as this align's id.
  final int wire;
}

/// One fill layer in a [StyleStack], painted under the strokes in the order
/// the stack lists it.
sealed class Fill {
  const Fill();

  /// One flat colour over the whole shape.
  const factory Fill.solid(Color color) = SolidFill;

  /// A contour gradient: [edge] at the rim shading to [interior] by [span] of
  /// the shape's depth, held from there inwards.
  factory Fill.gradient({
    required Color edge,
    Color? interior,
    GradientCurve curve,
    double span,
    GradientHue hue,
  }) = GradientFill;
}

/// A [Fill] of one flat colour.
final class SolidFill extends Fill {
  const SolidFill(this.color);

  final Color color;

  @override
  bool operator ==(Object other) => other is SolidFill && other.color == color;

  @override
  int get hashCode => color.hashCode;
}

/// A [Fill] shading from the rim inwards.
final class GradientFill extends Fill {
  GradientFill({
    required this.edge,
    Color? interior,
    this.curve = GradientCurve.linear,
    this.span = 1.0,
    this.hue = GradientHue.shortest,
  }) : interior = interior ?? edge.withAlpha(0),
       assert(span > 0 && span <= 1, 'span must be in (0, 1]');

  /// Colour at the shape's rim.
  final Color edge;

  /// Colour reached at [span] depth and held inwards. Defaults to [edge] at
  /// alpha 0: fade to nothing.
  final Color interior;

  /// Shape of the travel between [edge] and [interior].
  final GradientCurve curve;

  /// Depth fraction the gradient runs over, `(0, 1]`.
  final double span;

  /// Direction the hue travels between the two colours.
  final GradientHue hue;

  @override
  bool operator ==(Object other) =>
      other is GradientFill &&
      other.edge == edge &&
      other.interior == interior &&
      other.curve == curve &&
      other.span == span &&
      other.hue == hue;

  @override
  int get hashCode => Object.hash(edge, interior, curve, span, hue);
}

/// One stroke layer in a [StyleStack]: a line traced at a fixed depth into the
/// shape. An [offset] of 0 rides the rim; 0.25 is a ring a quarter of the way
/// in.
final class Stroke {
  const Stroke({
    required this.width,
    required this.color,
    this.offset = 0.0,
    this.align = StrokeAlign.centre,
  }) : assert(offset >= 0 && offset <= 1, 'offset must be in [0, 1]');

  /// Line width, in either unit.
  final Length width;

  /// Line colour.
  final Color color;

  /// Depth fraction the line traces, `[0, 1]`.
  final double offset;

  /// Which side of the contour the width falls on.
  final StrokeAlign align;

  @override
  bool operator ==(Object other) =>
      other is Stroke &&
      other.width == width &&
      other.color == color &&
      other.offset == offset &&
      other.align == align;

  @override
  int get hashCode => Object.hash(width, color, offset, align);
}

/// The layers one shape paints with, fills under strokes, each half in paint
/// order. Equal stacks share a single style index on the wire.
final class StyleStack {
  StyleStack({List<Fill> fills = const [], List<Stroke> strokes = const []})
    : fills = List.unmodifiable(fills),
      strokes = List.unmodifiable(strokes);

  /// An empty stack: the shape carries geometry but paints nothing.
  static final StyleStack empty = StyleStack();

  final List<Fill> fills;
  final List<Stroke> strokes;

  @override
  bool operator ==(Object other) {
    if (other is! StyleStack) return false;
    if (other.fills.length != fills.length) return false;
    if (other.strokes.length != strokes.length) return false;
    for (var i = 0; i < fills.length; i++) {
      if (other.fills[i] != fills[i]) return false;
    }
    for (var i = 0; i < strokes.length; i++) {
      if (other.strokes[i] != strokes[i]) return false;
    }
    return true;
  }

  @override
  int get hashCode =>
      Object.hash(Object.hashAll(fills), Object.hashAll(strokes));
}

/// One shape on the map: a ring of points, the brush and dials that give it
/// area, and the [StyleStack] that paints it. One point is a circle, two a
/// capsule, three or more a rounded convex polygon; the first two need a
/// brush above zero. Every builder step returns a fresh shape.
final class MapShape {
  const MapShape._({
    required this.points,
    required this.brush,
    required this.align,
    required this.fit,
    required this.spread,
    required this.style,
    required this.alpha,
  });

  /// A ring taken as given. The engine requires it to be convex -- use
  /// [MapShape.hull] for a scattered set of points.
  factory MapShape.polygon(List<LngLat> points) =>
      MapShape._plain(List.unmodifiable(points));

  /// The convex boundary of [points], interior and duplicate points dropped.
  factory MapShape.hull(List<LngLat> points) =>
      MapShape._plain(List.unmodifiable(_convexHull(points)));

  /// A capsule: the segment [start] to [end], thickened by [radius].
  factory MapShape.capsule({
    required LngLat start,
    required LngLat end,
    required Length radius,
  }) => MapShape._plain(List.unmodifiable([start, end])).adjust(brush: radius);

  /// A circle of [radius] around [centre].
  factory MapShape.circle(LngLat centre, Length radius) =>
      MapShape._plain(List.unmodifiable([centre])).adjust(brush: radius);

  factory MapShape._plain(List<LngLat> points) => MapShape._(
    points: points,
    brush: const Length.metres(0),
    align: ShapeAlign.inside,
    fit: ShapeFit.adjusting,
    spread: 1.0,
    style: StyleStack.empty,
    alpha: 1.0,
  );

  /// The ring, in the order it is traced.
  final List<LngLat> points;

  /// Brush radius. Always a metre length -- the bake resolves brushes in
  /// metres, so a pixel one is rejected at the builder.
  final Length brush;

  /// Where the brush runs against [points].
  final ShapeAlign align;

  /// How the brush sizes itself along [points].
  final ShapeFit fit;

  /// Multiplier on [brush]: above 1 rides as a margin on the fitted brush,
  /// below 1 eats in uniformly.
  final double spread;

  /// The layers this shape paints with.
  final StyleStack style;

  /// Master opacity over the whole stack, `[0, 1]`.
  final double alpha;

  /// The morphology dials, each left as it was when not given.
  MapShape adjust({
    Length? brush,
    ShapeAlign? align,
    ShapeFit? fit,
    double? spread,
  }) {
    if (brush != null && brush.unit != LengthUnit.metres) {
      throw ArgumentError.value(
        brush,
        'brush',
        'a brush is a metre length; the bake resolves brushes in metres',
      );
    }
    assert(
      spread == null || (spread >= 0 && spread.isFinite),
      'spread must be finite and >= 0',
    );
    return _with(
      brush: brush ?? this.brush,
      align: align ?? this.align,
      fit: fit ?? this.fit,
      spread: spread ?? this.spread,
    );
  }

  /// Replaces the fill layers, in paint order.
  MapShape fills(List<Fill> fills) => _with(
    style: StyleStack(fills: fills, strokes: style.strokes),
  );

  /// Replaces the stroke layers, in paint order.
  MapShape strokes(List<Stroke> strokes) => _with(
    style: StyleStack(fills: style.fills, strokes: strokes),
  );

  /// Sets the master opacity over the whole stack, `[0, 1]`.
  MapShape opacity(double alpha) {
    assert(alpha >= 0 && alpha <= 1, 'opacity must be in [0, 1]');
    return _with(alpha: alpha);
  }

  MapShape _with({
    Length? brush,
    ShapeAlign? align,
    ShapeFit? fit,
    double? spread,
    StyleStack? style,
    double? alpha,
  }) => MapShape._(
    points: points,
    brush: brush ?? this.brush,
    align: align ?? this.align,
    fit: fit ?? this.fit,
    spread: spread ?? this.spread,
    style: style ?? this.style,
    alpha: alpha ?? this.alpha,
  );

  @override
  bool operator ==(Object other) {
    if (other is! MapShape) return false;
    if (other.points.length != points.length) return false;
    for (var i = 0; i < points.length; i++) {
      if (other.points[i] != points[i]) return false;
    }
    return other.brush == brush &&
        other.align == align &&
        other.fit == fit &&
        other.spread == spread &&
        other.style == style &&
        other.alpha == alpha;
  }

  @override
  int get hashCode => Object.hash(
    Object.hashAll(points),
    brush,
    align,
    fit,
    spread,
    style,
    alpha,
  );
}

/// The convex boundary of [points] by monotone chain, in counter-clockwise
/// order. Collinear points fall away, so a straight run reduces to its two
/// ends and a single repeated point to one.
List<LngLat> _convexHull(List<LngLat> points) {
  final sorted = [...points]
    ..sort(
      (a, b) =>
          a.lng == b.lng ? a.lat.compareTo(b.lat) : a.lng.compareTo(b.lng),
    );
  final unique = <LngLat>[];
  for (final point in sorted) {
    if (unique.isEmpty || unique.last != point) unique.add(point);
  }
  if (unique.length < 3) return unique;

  double cross(LngLat o, LngLat a, LngLat b) =>
      (a.lng - o.lng) * (b.lat - o.lat) - (a.lat - o.lat) * (b.lng - o.lng);

  List<LngLat> half(Iterable<LngLat> walk) {
    final chain = <LngLat>[];
    for (final point in walk) {
      while (chain.length >= 2 &&
          cross(chain[chain.length - 2], chain.last, point) <= 0) {
        chain.removeLast();
      }
      chain.add(point);
    }
    chain.removeLast();
    return chain;
  }

  final hull = [...half(unique), ...half(unique.reversed)];
  return hull.isEmpty ? unique : hull;
}
