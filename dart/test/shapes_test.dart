// Builder-surface tests: every MapShape factory reduces to a ring plus a
// brush, the adjust/fills/strokes/opacity steps copy rather than mutate, and
// the enum wire bytes match the ids map_set_shapes reads.
library;

import 'dart:ui' show Color;

import 'package:flutter_test/flutter_test.dart';
import 'package:map_patina/map_patina.dart';

void main() {
  group('geometry factories', () {
    test('polygon keeps its ring, in order', () {
      const ring = [
        LngLat(0, 51.5),
        LngLat(0.001, 51.5),
        LngLat(0.001, 51.501),
      ];
      final shape = MapShape.polygon(ring);

      expect(shape.points, ring);
      expect(shape.brush.value, 0.0);
      expect(shape.brush.unit, LengthUnit.metres);
    });

    test('hull drops points inside the convex boundary', () {
      final shape = MapShape.hull(const [
        LngLat(0, 0),
        LngLat(2, 0),
        LngLat(2, 2),
        LngLat(0, 2),
        // Dead centre -- inside the square, so not on the boundary.
        LngLat(1, 1),
      ]);

      expect(shape.points.length, 4);
      expect(shape.points, isNot(contains(const LngLat(1, 1))));
      expect(shape.points.toSet(), {
        const LngLat(0, 0),
        const LngLat(2, 0),
        const LngLat(2, 2),
        const LngLat(0, 2),
      });
    });

    test('hull of collinear points keeps only the extremes', () {
      final shape = MapShape.hull(const [
        LngLat(0, 0),
        LngLat(1, 1),
        LngLat(2, 2),
      ]);

      expect(shape.points, const [LngLat(0, 0), LngLat(2, 2)]);
    });

    test('capsule is two points and the radius as its brush', () {
      final shape = MapShape.capsule(
        start: const LngLat(0.002, 51.5),
        end: const LngLat(0.003, 51.5),
        radius: Length.metres(20),
      );

      expect(shape.points, const [LngLat(0.002, 51.5), LngLat(0.003, 51.5)]);
      expect(shape.brush, Length.metres(20));
    });

    test('circle is one point and the radius as its brush', () {
      final shape = MapShape.circle(
        const LngLat(0.004, 51.502),
        Length.metres(30),
      );

      expect(shape.points, const [LngLat(0.004, 51.502)]);
      expect(shape.brush, Length.metres(30));
    });
  });

  group('brush units', () {
    test('a pixel brush throws on every path that takes one', () {
      expect(
        () => MapShape.circle(const LngLat(0, 0), Length.pixels(4)),
        throwsArgumentError,
      );
      expect(
        () => MapShape.capsule(
          start: const LngLat(0, 0),
          end: const LngLat(1, 0),
          radius: Length.pixels(4),
        ),
        throwsArgumentError,
      );
      expect(
        () => MapShape.polygon(const [
          LngLat(0, 0),
          LngLat(1, 0),
          LngLat(1, 1),
        ]).adjust(brush: Length.pixels(4)),
        throwsArgumentError,
      );
    });

    test('a stroke takes either unit', () {
      expect(
        Stroke(
          width: Length.pixels(2),
          color: const Color(0xFFFFFFFF),
        ).width.unit,
        LengthUnit.pixels,
      );
      expect(
        Stroke(
          width: Length.metres(12),
          color: const Color(0xFFFFFFFF),
        ).width.unit,
        LengthUnit.metres,
      );
    });
  });

  group('builder steps copy', () {
    final base = MapShape.polygon(const [
      LngLat(0, 51.5),
      LngLat(0.001, 51.5),
      LngLat(0.001, 51.501),
    ]);

    test('adjust changes only the dials it is given', () {
      final adjusted = base.adjust(
        brush: Length.metres(8),
        align: ShapeAlign.outside,
      );

      expect(adjusted.brush, Length.metres(8));
      expect(adjusted.align, ShapeAlign.outside);
      expect(adjusted.fit, base.fit);
      expect(adjusted.spread, base.spread);
      expect(base.brush, Length.metres(0));
      expect(base.align, ShapeAlign.inside);
    });

    test('fills and strokes build one stack, the source untouched', () {
      final painted = base
          .fills([Fill.solid(const Color(0xFFFF6020))])
          .strokes([
            Stroke(width: Length.pixels(2), color: const Color(0xFFFFFFFF)),
          ])
          .opacity(0.5);

      expect(painted.style.fills.length, 1);
      expect(painted.style.strokes.length, 1);
      expect(painted.alpha, 0.5);
      expect(base.style.fills, isEmpty);
      expect(base.style.strokes, isEmpty);
      expect(base.alpha, 1.0);
    });
  });

  group('value equality', () {
    test('identically built stacks are equal and hash alike', () {
      StyleStack build() => StyleStack(
        fills: [
          Fill.gradient(
            edge: const Color(0xFF102040),
            interior: const Color(0x00C8DCFF),
            curve: GradientCurve.smoothstep,
            span: 0.5,
            hue: GradientHue.anticlockwise,
          ),
        ],
        strokes: [
          Stroke(
            width: Length.metres(12),
            offset: 0.25,
            color: const Color(0x80000000),
            align: StrokeAlign.inside,
          ),
        ],
      );

      expect(build(), build());
      expect(build().hashCode, build().hashCode);
    });

    test('a changed layer breaks equality', () {
      final a = StyleStack(fills: [Fill.solid(const Color(0xFFFF6020))]);
      final b = StyleStack(fills: [Fill.solid(const Color(0xFFFF6021))]);

      expect(a, isNot(b));
    });
  });

  group('shape equality', () {
    MapShape build() =>
        MapShape.polygon(const [
              LngLat(0, 51.5),
              LngLat(0.001, 51.5),
              LngLat(0.001, 51.501),
            ])
            .adjust(brush: const Length.metres(30), align: ShapeAlign.centre)
            .fills([Fill.solid(const Color(0xFF3366CC))])
            .strokes([
              Stroke(
                width: const Length.pixels(2),
                color: const Color(0xFFFFFFFF),
              ),
            ])
            .opacity(0.5);

    test('two shapes built the same way are equal', () {
      expect(build(), build());
      expect(build().hashCode, build().hashCode);
    });

    test('a changed ring breaks equality', () {
      final moved = MapShape.polygon(const [
        LngLat(0, 51.5),
        LngLat(0.001, 51.5),
        LngLat(0.002, 51.501),
      ]);

      expect(
        MapShape.polygon(const [
          LngLat(0, 51.5),
          LngLat(0.001, 51.5),
          LngLat(0.001, 51.501),
        ]),
        isNot(moved),
      );
    });

    test('a changed dial, style or opacity each break equality', () {
      expect(build(), isNot(build().adjust(spread: 1.5)));
      expect(
        build(),
        isNot(build().fills([Fill.solid(const Color(0xFF000000))])),
      );
      expect(build(), isNot(build().opacity(0.25)));
    });
  });

  group('wire ids', () {
    test('every enum writes the byte map_set_shapes reads', () {
      expect(LengthUnit.values.map((v) => v.wire), [0, 1]);
      expect(ShapeAlign.values.map((v) => v.wire), [0, 1, 2]);
      expect(ShapeFit.values.map((v) => v.wire), [0, 1]);
      expect(GradientCurve.values.map((v) => v.wire), [0, 1, 2]);
      expect(GradientHue.values.map((v) => v.wire), [0, 1, 2, 3]);
      expect(StrokeAlign.values.map((v) => v.wire), [0, 1, 2]);
    });
  });
}
