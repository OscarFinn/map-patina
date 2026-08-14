// Unit tests for Hull's constructor asserts, its three named constructors,
// and HullAlign/HullFit's wire values -- no engine, no widget:
// package:map_patina/map_patina.dart's model types only.
library;

import 'dart:typed_data' show Float64List;

import 'package:flutter_test/flutter_test.dart';
import 'package:map_patina/map_patina.dart';

Float64List _ring(List<double> flatLngLat) => Float64List.fromList(flatLngLat);

// A plain 3-point convex triangle -- K >= 3, so penM's "> 0" rule doesn't
// bind and every other assert can be exercised in isolation.
final _triangle = _ring([0, 0, 1, 0, 0, 1]);

void main() {
  group('HullAlign', () {
    test('wire values are pinned', () {
      expect(HullAlign.inside.wire, 0);
      expect(HullAlign.centre.wire, 1);
      expect(HullAlign.outside.wire, 2);
    });
  });

  group('HullFit', () {
    test('wire values are pinned', () {
      expect(HullFit.adjusting.wire, 0);
      expect(HullFit.consistent.wire, 1);
    });
  });

  group('Hull', () {
    test('defaults: no pen, inside, plain draw, adjusting fit', () {
      final hull = Hull(ring: _triangle, rings: 1.0, style: 0);
      expect(hull.penM, 0.0);
      expect(hull.align, HullAlign.inside);
      expect(hull.draw, 1.0);
      expect(hull.fit, HullFit.adjusting);
    });

    test('every field round-trips through the constructor', () {
      final hull = Hull(
        ring: _triangle,
        rings: 2.5,
        style: 7,
        penM: 3.0,
        align: HullAlign.outside,
        draw: 1.5,
        fit: HullFit.consistent,
      );
      expect(hull.penM, 3.0);
      expect(hull.align, HullAlign.outside);
      expect(hull.draw, 1.5);
      expect(hull.fit, HullFit.consistent);
    });

    test('ring under 1 (lng,lat) pair is rejected', () {
      expect(
        () => Hull(ring: _ring([0]), rings: 1.0, style: 0, penM: 1.0),
        throwsAssertionError,
      );
    });

    test('odd-length ring is rejected', () {
      expect(
        () => Hull(ring: _ring([0, 0, 1]), rings: 1.0, style: 0, penM: 1.0),
        throwsAssertionError,
      );
    });

    test('negative rings is rejected', () {
      expect(
        () => Hull(ring: _triangle, rings: -1.0, style: 0),
        throwsAssertionError,
      );
    });

    test('non-finite rings is rejected', () {
      expect(
        () => Hull(ring: _triangle, rings: double.nan, style: 0),
        throwsAssertionError,
      );
    });

    test('style out of 0-255 is rejected', () {
      expect(
        () => Hull(ring: _triangle, rings: 1.0, style: 256),
        throwsAssertionError,
      );
      expect(
        () => Hull(ring: _triangle, rings: 1.0, style: -1),
        throwsAssertionError,
      );
    });

    test('negative penM is rejected', () {
      expect(
        () => Hull(ring: _triangle, rings: 1.0, style: 0, penM: -1.0),
        throwsAssertionError,
      );
    });

    test('non-finite penM is rejected', () {
      expect(
        () =>
            Hull(ring: _triangle, rings: 1.0, style: 0, penM: double.infinity),
        throwsAssertionError,
      );
    });

    test('negative draw is rejected', () {
      expect(
        () => Hull(ring: _triangle, rings: 1.0, style: 0, draw: -1.0),
        throwsAssertionError,
      );
    });

    test('non-finite draw is rejected', () {
      expect(
        () => Hull(ring: _triangle, rings: 1.0, style: 0, draw: double.nan),
        throwsAssertionError,
      );
    });

    test('zero penM on a K < 3 ring is rejected (circle skeleton)', () {
      expect(
        () => Hull(ring: _ring([0, 0]), rings: 1.0, style: 0),
        throwsAssertionError,
      );
    });

    test('zero penM on a K < 3 ring is rejected (capsule skeleton)', () {
      expect(
        () => Hull(ring: _ring([0, 0, 1, 0]), rings: 1.0, style: 0),
        throwsAssertionError,
      );
    });

    test('zero penM on a K >= 3 ring is accepted', () {
      final hull = Hull(ring: _triangle, rings: 1.0, style: 0);
      expect(hull.penM, 0.0);
    });
  });

  group('Hull.inside', () {
    test('pins inside align, defaults draw and fit', () {
      final hull = Hull.inside(
        ring: _triangle,
        rings: 1.0,
        style: 0,
        penM: 5.0,
      );
      expect(hull.align, HullAlign.inside);
      expect(hull.penM, 5.0);
      expect(hull.draw, 1.0);
      expect(hull.fit, HullFit.adjusting);
    });

    test('draw and fit round-trip', () {
      final hull = Hull.inside(
        ring: _triangle,
        rings: 1.0,
        style: 0,
        penM: 5.0,
        draw: 0.5,
        fit: HullFit.consistent,
      );
      expect(hull.draw, 0.5);
      expect(hull.fit, HullFit.consistent);
    });
  });

  group('Hull.regular', () {
    test('pins centre align and consistent fit', () {
      final hull = Hull.regular(
        ring: _triangle,
        rings: 1.0,
        style: 0,
        penM: 5.0,
      );
      expect(hull.align, HullAlign.centre);
      expect(hull.fit, HullFit.consistent);
      expect(hull.penM, 5.0);
      expect(hull.draw, 1.0);
    });
  });

  group('Hull.insideFit', () {
    test('pins inside align and adjusting fit', () {
      final hull = Hull.insideFit(
        ring: _triangle,
        rings: 1.0,
        style: 0,
        penM: 5.0,
      );
      expect(hull.align, HullAlign.inside);
      expect(hull.fit, HullFit.adjusting);
      expect(hull.penM, 5.0);
      expect(hull.draw, 1.0);
    });
  });

  group('Hull.circle', () {
    test('packs a 1-point ring and penM, align/fit at their defaults', () {
      final hull = Hull.circle(1.0, 2.0, 5.0, rings: 3.0, style: 9);
      expect(hull.ring, Float64List.fromList([1.0, 2.0]));
      expect(hull.penM, 5.0);
      expect(hull.rings, 3.0);
      expect(hull.style, 9);
      expect(hull.align, HullAlign.inside);
      expect(hull.fit, HullFit.adjusting);
    });

    test('defaults rings and style when omitted', () {
      final hull = Hull.circle(0, 0, 5.0);
      expect(hull.rings, 0.0);
      expect(hull.style, 0);
    });
  });
}
