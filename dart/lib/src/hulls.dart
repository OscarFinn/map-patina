/// Hull and hull-style types crossing to `map_set_hulls` /
/// `map_set_hull_styles`.
library;

import 'dart:typed_data' show Float64List;
import 'dart:ui' show Color;

/// One hull: a convex boundary ring (flat lng/lat degree pairs, canonical
/// order, matching the pose boundary convention) plus trace/draw radii, a
/// trace side, an ensure-capture flag, a fractional ring count, and a
/// style-table index. Mirrors map-core's `Hull` -- the engine doesn't know
/// what a hull represents app-side, so neither does this type. `ring`'s
/// point count (K) selects the primitive: K = 1 a circle (see
/// [Hull.circle]), K = 2 a capsule, K >= 3 a rounded convex polygon.
final class Hull {
  Hull({
    required this.ring,
    required this.rings,
    required this.style,
    this.traceRadiusM = 0.0,
    this.traceSide = TraceSide.inside,
    this.drawRadiusM = 0.0,
    this.ensureCapture = false,
  }) : assert(ring.length >= 2, 'ring needs at least 1 (lng,lat) pair'),
       assert(ring.length.isEven, 'ring must be flat (lng,lat) pairs'),
       assert(rings >= 0 && rings.isFinite, 'rings must be finite and >= 0'),
       assert(style >= 0 && style <= 255, 'style must be 0-255'),
       assert(
         traceRadiusM >= 0 && traceRadiusM.isFinite,
         'traceRadiusM must be finite and >= 0',
       ),
       assert(
         drawRadiusM >= 0 && drawRadiusM.isFinite,
         'drawRadiusM must be finite and >= 0',
       ),
       assert(
         drawRadiusM > 0 || ring.length >= 6,
         'drawRadiusM must be > 0 when ring has fewer than 3 points',
       );

  /// Flat (lng, lat) degree pairs, convex hull boundary ring.
  final Float64List ring;

  /// Fractional ring count this hull bakes into its edge-distance field.
  final double rings;

  /// 0-255 index into the hull style table (see `setHullStyles`).
  final int style;

  /// Trace-circle radius, ground metres -- the radius of the circle traced
  /// along [ring] before drawing (see [TraceSide]). The engine clamps this
  /// to what [ring] supports (0 when it has fewer than 3 points -- a bare
  /// point/segment has no interior to trace); a non-zero request there is
  /// not rejected here, it self-clamps engine-side.
  final double traceRadiusM;

  /// Which line the trace circle generates the hull's core from -- see
  /// [TraceSide]. Ignored (documented) when [ring] has fewer than 3 points.
  final TraceSide traceSide;

  /// Outward dilation radius, ground metres, drawn around the traced core.
  /// The primitive's rounding radius for K >= 3; the shape's own radius for
  /// K = 1/2. Required > 0 when [ring] has fewer than 3 points (a bare
  /// point/segment has no area on its own).
  final double drawRadiusM;

  /// Widens the drawn core, per relaxed corner, so every [ring] vertex lands
  /// within [drawRadiusM] of it -- see map-core's `ensure_capture`. Inside
  /// trace only; inert (documented) for [TraceSide.outside].
  final bool ensureCapture;

  /// Exact circle: a 1-point ring plus [drawRadiusM], no tessellation. Trace
  /// is meaningless for a circle (no interior to trace against), so this
  /// carries no trace/[ensureCapture] params -- both default off.
  factory Hull.circle(
    double centreLng,
    double centreLat,
    double drawRadiusM, {
    double rings = 0.0,
    int style = 0,
  }) {
    return Hull(
      ring: Float64List.fromList([centreLng, centreLat]),
      rings: rings,
      style: style,
      drawRadiusM: drawRadiusM,
    );
  }
}

/// Which line a hull's trace circle generates its core from, relative to
/// [Hull.ring]. Mirrors `map_set_hulls`'s trace-side byte (map-ffi/src/
/// hulls.rs) -- that doc comment is the numbering's source of truth; these
/// values are pinned by construction here. Ignored when [Hull.ring] has
/// fewer than 3 points.
enum TraceSide {
  /// The sharp inner line: corners stay sharp, recede toward the centre
  /// (default).
  inside(0),

  /// The rounded outer line: an arc of the trace radius at every corner.
  outside(1);

  const TraceSide(this.wire);

  /// The byte `map_set_hulls` reads as this side's ID.
  final int wire;
}

/// One hull's capture diagnostic from the last `map_set_hulls` call -- see
/// [HullCaptureStats].
final class HullCapture {
  const HullCapture({
    required this.captured,
    required this.effectiveTraceM,
    required this.worstMissM,
    required this.relaxedCount,
  });

  /// Every original ring vertex landed within `drawRadiusM` of the drawn
  /// core -- post-relaxation when [Hull.ensureCapture] was on.
  final bool captured;

  /// Trace radius actually eroded at, ground metres -- the clamped request,
  /// unaffected by [Hull.ensureCapture] (which reshapes the core, not the
  /// trace amount).
  final double effectiveTraceM;

  /// Worst vertex overshoot past `drawRadiusM`, ground metres, measured
  /// BEFORE any [Hull.ensureCapture] relaxation -- 0 when nothing missed.
  final double worstMissM;

  /// Pull points [Hull.ensureCapture] added -- 0 when off or none needed.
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
