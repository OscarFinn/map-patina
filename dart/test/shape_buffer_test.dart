// Writer tests: the bytes encodeShapes produces for the shared fixture scene
// are the bytes the engine's parser is pinned to, and identical style stacks
// collapse to one index.
//
// The fixture is read from the map-ffi crate rather than copied here, so one
// file stands between the writer and the parser. Paths are relative to the
// package root, which is the working directory `flutter test` runs in.
library;

import 'dart:io' show File;
import 'dart:typed_data' show ByteData, Endian, Uint8List;
import 'dart:ui' show Color;

import 'package:flutter_test/flutter_test.dart';
import 'package:map_patina/map_patina.dart';

const String _fixturePath = '../crates/map-ffi/tests/fixtures/shapes_v1.hex';

Uint8List _fixtureBytes() {
  final file = File(_fixturePath);
  expect(
    file.existsSync(),
    isTrue,
    reason: 'shared wire fixture missing at $_fixturePath',
  );
  return Uint8List.fromList([
    for (final byte in file.readAsStringSync().split(RegExp(r'\s+')))
      if (byte.isNotEmpty) int.parse(byte, radix: 16),
  ]);
}

/// Walks a buffer the way the engine's parser does, far enough to report the
/// style index each shape carries and to prove nothing trails the last one.
List<int> _styleIndices(Uint8List bytes) {
  final view = ByteData.sublistView(bytes);
  var at = 1;
  final stackCount = view.getUint32(at, Endian.little);
  at += 4;
  final shapeCount = view.getUint32(at, Endian.little);
  at += 4;

  for (var stack = 0; stack < stackCount; stack++) {
    // Fills, then strokes: a count byte and that many kind/length/payload
    // records.
    for (var half = 0; half < 2; half++) {
      final layers = view.getUint8(at);
      at += 1;
      for (var layer = 0; layer < layers; layer++) {
        at += 1;
        at += 2 + view.getUint16(at, Endian.little);
      }
    }
  }

  final indices = <int>[];
  for (var shape = 0; shape < shapeCount; shape++) {
    at += 2 + view.getUint16(at, Endian.little) * 16;
    // Brush length, align, fit, spread.
    at += 5 + 1 + 1 + 4;
    indices.add(view.getUint16(at, Endian.little));
    at += 2 + 4;
  }
  expect(at, bytes.length, reason: 'no trailing bytes');
  return indices;
}

/// The scene `crates/map-ffi/tests/fixtures/shapes_v1.md` describes.
List<MapShape> _fixtureScene() {
  final solid = [Fill.solid(const Color(0xC8FF6020))];
  final gradient = [
    Fill.gradient(
      edge: const Color(0xFF102040),
      interior: const Color(0x00C8DCFF),
      curve: GradientCurve.smoothstep,
      span: 0.5,
      hue: GradientHue.anticlockwise,
    ),
  ];
  final strokes = [
    Stroke(
      width: Length.pixels(2),
      color: const Color(0xFFFFFFFF),
      align: StrokeAlign.centre,
    ),
    Stroke(
      width: Length.metres(12),
      offset: 0.25,
      color: const Color(0x80000000),
      align: StrokeAlign.inside,
    ),
  ];

  return [
    MapShape.polygon(const [
      LngLat(0.0, 51.5),
      LngLat(0.001, 51.5),
      LngLat(0.001, 51.501),
    ]).adjust(brush: Length.metres(8)).fills(solid),
    MapShape.capsule(
          start: const LngLat(0.002, 51.5),
          end: const LngLat(0.003, 51.5),
          radius: Length.metres(20),
        )
        .adjust(
          align: ShapeAlign.centre,
          fit: ShapeFit.consistent,
          spread: 1.25,
        )
        .fills(gradient)
        .strokes(strokes)
        .opacity(0.75),
    MapShape.circle(const LngLat(0.004, 51.502), Length.metres(30))
        .adjust(align: ShapeAlign.outside)
        .fills(gradient)
        .strokes(strokes)
        .opacity(0.5),
  ];
}

void main() {
  test('an empty scene writes the zero-count header', () {
    final bytes = encodeShapes(const []);

    expect(bytes.length, 9);
    expect(bytes[0], shapeBufferVersion);
    final view = ByteData.sublistView(bytes);
    expect(view.getUint32(1, Endian.little), 0, reason: 'stack_count');
    expect(view.getUint32(5, Endian.little), 0, reason: 'shape_count');
  });

  test('the fixture scene writes the fixture bytes', () {
    expect(encodeShapes(_fixtureScene()), _fixtureBytes());
  });

  test('identical stacks share one index', () {
    final fills = [Fill.solid(const Color(0xFFFF6020))];
    final ring = const [
      LngLat(0, 51.5),
      LngLat(0.001, 51.5),
      LngLat(0.001, 51.501),
    ];
    final bytes = encodeShapes([
      MapShape.polygon(ring).fills(fills),
      MapShape.polygon(ring).fills([Fill.solid(const Color(0xFFFF6020))]),
    ]);

    final view = ByteData.sublistView(bytes);
    expect(view.getUint32(1, Endian.little), 1, reason: 'stack_count');
    expect(view.getUint32(5, Endian.little), 2, reason: 'shape_count');
    expect(_styleIndices(bytes), [0, 0]);
  });

  test('a differing stack gets its own index', () {
    final ring = const [
      LngLat(0, 51.5),
      LngLat(0.001, 51.5),
      LngLat(0.001, 51.501),
    ];
    final bytes = encodeShapes([
      MapShape.polygon(ring).fills([Fill.solid(const Color(0xFFFF6020))]),
      MapShape.polygon(ring).fills([Fill.solid(const Color(0xFF206020))]),
    ]);

    expect(ByteData.sublistView(bytes).getUint32(1, Endian.little), 2);
    expect(_styleIndices(bytes), [0, 1]);
  });
}
