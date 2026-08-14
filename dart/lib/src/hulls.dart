/// Hull and hull-style types crossing to `map_set_hulls` /
/// `map_set_hull_styles`.
library;

import 'dart:typed_data' show Float64List;
import 'dart:ui' show Color;

/// One hull: a convex boundary ring (flat lng/lat degree pairs, canonical
/// order, matching the pose boundary convention) plus the four dials
/// ([penM], [align], [draw], [fit]), a fractional ring count, and a
/// style-table index. Mirrors map-core's `Hull` -- the engine doesn't know
/// what a hull represents app-side, so neither does this type. `ring`'s
/// point count (K) selects the primitive: K = 1 a circle (see
/// [Hull.circle]), K = 2 a capsule, K >= 3 a rounded convex polygon.
final class Hull {
  Hull({
    required this.ring,
    required this.rings,
    required this.style,
    this.penM = 0.0,
    this.align = HullAlign.inside,
    this.draw = 1.0,
    this.fit = HullFit.adjusting,
  }) : assert(ring.length >= 2, 'ring needs at least 1 (lng,lat) pair'),
       assert(ring.length.isEven, 'ring must be flat (lng,lat) pairs'),
       assert(rings >= 0 && rings.isFinite, 'rings must be finite and >= 0'),
       assert(style >= 0 && style <= 255, 'style must be 0-255'),
       assert(penM >= 0 && penM.isFinite, 'penM must be finite and >= 0'),
       assert(draw >= 0 && draw.isFinite, 'draw must be finite and >= 0'),
       assert(
         penM > 0 || ring.length >= 6,
         'penM must be > 0 when ring has fewer than 3 points',
       );

  /// Flat (lng, lat) degree pairs, convex hull boundary ring.
  final Float64List ring;

  /// Fractional ring count this hull bakes into its edge-distance field.
  final double rings;

  /// 0-255 index into the hull style table (see `setHullStyles`).
  final int style;

  /// Brush WIDTH, ground metres -- the pen's own radius is half this.
  /// Required > 0 when [ring] has fewer than 3 points (a bare point/segment
  /// has no area on its own).
  final double penM;

  /// Where the line runs against [ring] -- see [HullAlign].
  final HullAlign align;

  /// Multiplier on [penM]: excess over 1.0 rides as a flat margin on top of
  /// the fitted pen; under 1.0 eats in uniformly.
  final double draw;

  /// How the pen sizes itself along the line -- see [HullFit].
  final HullFit fit;

  /// [align] pinned to [HullAlign.inside] -- ink's outer edge on [ring], the
  /// default look. The daily-use factory when only the pen and (maybe) the
  /// fit need choosing.
  factory Hull.inside({
    required Float64List ring,
    required double rings,
    required int style,
    required double penM,
    double draw = 1.0,
    HullFit fit = HullFit.adjusting,
  }) => Hull(
    ring: ring,
    rings: rings,
    style: style,
    penM: penM,
    align: HullAlign.inside,
    draw: draw,
    fit: fit,
  );

  /// Centre align, consistent fit: the pen straddles [ring] at one size
  /// everywhere.
  factory Hull.regular({
    required Float64List ring,
    required double rings,
    required int style,
    required double penM,
    double draw = 1.0,
  }) => Hull(
    ring: ring,
    rings: rings,
    style: style,
    penM: penM,
    align: HullAlign.centre,
    draw: draw,
    fit: HullFit.consistent,
  );

  /// Inside align, adjusting fit: the pen shrinks to what fits at each
  /// point, corners inscribed.
  factory Hull.insideFit({
    required Float64List ring,
    required double rings,
    required int style,
    required double penM,
    double draw = 1.0,
  }) => Hull(
    ring: ring,
    rings: rings,
    style: style,
    penM: penM,
    align: HullAlign.inside,
    draw: draw,
    fit: HullFit.adjusting,
  );

  /// Exact circle: a 1-point ring plus [penM], no tessellation. Align/fit
  /// are meaningless for a circle (no interior to trace or fit against), so
  /// this carries no align/fit params -- both default.
  factory Hull.circle(
    double centreLng,
    double centreLat,
    double penM, {
    double rings = 0.0,
    int style = 0,
  }) {
    return Hull(
      ring: Float64List.fromList([centreLng, centreLat]),
      rings: rings,
      style: style,
      penM: penM,
    );
  }
}

/// Where a hull's line runs against [Hull.ring]. Mirrors `map_set_hulls`'s
/// align byte (map-ffi/src/hulls.rs) -- that doc comment is the numbering's
/// source of truth; these values are pinned by construction here. The
/// offset is always the pen's own radius -- there is no separate trace
/// length on this dial.
enum HullAlign {
  /// Ink's outer edge on the ring -- the default look.
  inside(0),

  /// The pen straddles the ring.
  centre(1),

  /// Ink's inner edge on the ring.
  outside(2);

  const HullAlign(this.wire);

  /// The byte `map_set_hulls` reads as this align's ID.
  final int wire;
}

/// How a hull's pen sizes itself along its line. Mirrors `map_set_hulls`'s
/// fit byte (map-ffi/src/hulls.rs) -- that doc comment is the numbering's
/// source of truth; these values are pinned by construction here.
enum HullFit {
  /// The pen shrinks to what fits at each point, never past its own size --
  /// corners inscribed.
  adjusting(0),

  /// One radius everywhere: the pen's own, thin parts show the full width.
  consistent(1);

  const HullFit(this.wire);

  /// The byte `map_set_hulls` reads as this fit's ID.
  final int wire;
}

/// One hull's capture diagnostic from the last `map_set_hulls` call -- see
/// [HullCaptureStats]. Dev/diagnostic surface, unrelated to [Hull]'s own
/// dials -- the old capture system this reports on stays live until its own
/// teardown.
final class HullCapture {
  const HullCapture({
    required this.captured,
    required this.effectiveTraceM,
    required this.worstMissM,
    required this.relaxedCount,
  });

  /// Every original ring vertex landed within the pen's own radius of the
  /// drawn core.
  final bool captured;

  /// Trace radius actually eroded at, ground metres -- the clamped request.
  final double effectiveTraceM;

  /// Worst vertex overshoot past the pen's own radius, ground metres -- 0
  /// when nothing missed.
  final double worstMissM;

  /// Pull points the old capture-relaxation pass added -- always 0 now that
  /// nothing on the wire turns it on.
  final int relaxedCount;
}

/// The last `map_set_hulls` call's capture diagnostics: [perHull] is
/// index-aligned with that call's submitted hull list, plus set-level
/// [captured]/[total] counts. Diagnostics only -- no product-API stability
/// guarantee; cluster-level grouping is the app's own job, joined onto
/// [perHull] by index. See `map_get_hull_capture_stats` (map-ffi/src/
/// hulls.rs).
final class HullCaptureStats {
  const HullCaptureStats({
    required this.perHull,
    required this.captured,
    required this.total,
  });

  /// Index-aligned with the hull list the diagnostics came from.
  final List<HullCapture> perHull;

  /// How many of [total] hulls came out [HullCapture.captured].
  final int captured;

  final int total;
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
