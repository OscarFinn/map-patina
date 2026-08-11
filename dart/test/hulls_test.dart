// Unit tests for Hull's constructor asserts and TraceSide's wire values --
// no engine, no widget: package:map_patina/map_patina.dart's model types
// only.
library;

import 'dart:typed_data' show Float64List;

import 'package:flutter_test/flutter_test.dart';
import 'package:map_patina/map_patina.dart';

Float64List _ring(List<double> flatLngLat) =>
    Float64List.fromList(flatLngLat);

// A plain 3-point convex triangle -- K >= 3, so drawRadiusM's "> 0" rule
// doesn't bind and every other assert can be exercised in isolation.
final _triangle = _ring([0, 0, 1, 0, 0, 1]);

void main() {
  group('TraceSide', () {
    test('wire values are pinned', () {
      expect(TraceSide.inside.wire, 0);
      expect(TraceSide.outside.wire, 1);
    });
  });

  group('Hull', () {
    test('defaults: trace off, inside, zero draw, ensureCapture off', () {
      final hull = Hull(ring: _triangle, rings: 1.0, style: 0);
      expect(hull.traceRadiusM, 0.0);
      expect(hull.traceSide, TraceSide.inside);
      expect(hull.drawRadiusM, 0.0);
      expect(hull.ensureCapture, false);
    });

    test('every field round-trips through the constructor', () {
      final hull = Hull(
        ring: _triangle,
        rings: 2.5,
        style: 7,
        traceRadiusM: 3.0,
        traceSide: TraceSide.outside,
        drawRadiusM: 4.0,
        ensureCapture: true,
      );
      expect(hull.traceRadiusM, 3.0);
      expect(hull.traceSide, TraceSide.outside);
      expect(hull.drawRadiusM, 4.0);
      expect(hull.ensureCapture, true);
    });

    test('ring under 1 (lng,lat) pair is rejected', () {
      expect(
        () => Hull(ring: _ring([0]), rings: 1.0, style: 0, drawRadiusM: 1.0),
        throwsAssertionError,
      );
    });

    test('odd-length ring is rejected', () {
      expect(
        () => Hull(
          ring: _ring([0, 0, 1]),
          rings: 1.0,
          style: 0,
          drawRadiusM: 1.0,
        ),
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

    test('negative traceRadiusM is rejected', () {
      expect(
        () => Hull(
          ring: _triangle,
          rings: 1.0,
          style: 0,
          traceRadiusM: -1.0,
        ),
        throwsAssertionError,
      );
    });

    test('non-finite traceRadiusM is rejected', () {
      expect(
        () => Hull(
          ring: _triangle,
          rings: 1.0,
          style: 0,
          traceRadiusM: double.infinity,
        ),
        throwsAssertionError,
      );
    });

    test('negative drawRadiusM is rejected', () {
      expect(
        () => Hull(
          ring: _triangle,
          rings: 1.0,
          style: 0,
          drawRadiusM: -1.0,
        ),
        throwsAssertionError,
      );
    });

    test('non-finite drawRadiusM is rejected', () {
      expect(
        () => Hull(
          ring: _triangle,
          rings: 1.0,
          style: 0,
          drawRadiusM: double.nan,
        ),
        throwsAssertionError,
      );
    });

    test('zero drawRadiusM on a K < 3 ring is rejected (circle skeleton)', () {
      expect(
        () => Hull(ring: _ring([0, 0]), rings: 1.0, style: 0),
        throwsAssertionError,
      );
    });

    test('zero drawRadiusM on a K < 3 ring is rejected (capsule skeleton)', () {
      expect(
        () => Hull(ring: _ring([0, 0, 1, 0]), rings: 1.0, style: 0),
        throwsAssertionError,
      );
    });

    test('zero drawRadiusM on a K >= 3 ring is accepted', () {
      final hull = Hull(ring: _triangle, rings: 1.0, style: 0);
      expect(hull.drawRadiusM, 0.0);
    });

    test('non-zero traceRadiusM on a K < 3 ring is accepted (engine '
        'clamps it, not this constructor)', () {
      final hull = Hull(
        ring: _ring([0, 0]),
        rings: 1.0,
        style: 0,
        traceRadiusM: 5.0,
        drawRadiusM: 1.0,
      );
      expect(hull.traceRadiusM, 5.0);
    });
  });

  group('Hull.circle', () {
    test('packs a 1-point ring and drawRadiusM, trace/ensureCapture at '
        'their defaults', () {
      final hull = Hull.circle(1.0, 2.0, 5.0, rings: 3.0, style: 9);
      expect(hull.ring, Float64List.fromList([1.0, 2.0]));
      expect(hull.drawRadiusM, 5.0);
      expect(hull.rings, 3.0);
      expect(hull.style, 9);
      expect(hull.traceRadiusM, 0.0);
      expect(hull.traceSide, TraceSide.inside);
      expect(hull.ensureCapture, false);
    });

    test('defaults rings and style when omitted', () {
      final hull = Hull.circle(0, 0, 5.0);
      expect(hull.rings, 0.0);
      expect(hull.style, 0);
    });
  });
}
