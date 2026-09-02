/// Writer for `map_set_shapes`'s flat push buffer -- the mirror of the parser
/// in map-ffi's `shapes.rs`, whose module doc is the layout's source of truth.
/// Little-endian and byte-packed throughout:
///
/// ```text
/// Header      u8 version · u32 stack_count · u32 shape_count
/// Length      u8 unit · f32 value
/// Colour      u8 r · u8 g · u8 b · u8 a
/// Layer       u8 kind · u16 payload_len · payload
/// Stack       u8 fill_count · fills · u8 stroke_count · strokes
/// Shape       u16 point_count · (f64 lng · f64 lat)* · Length brush ·
///             u8 align · u8 fit · f32 spread · u16 style_index · f32 opacity
/// Buffer      Header · Stack* · Shape*
/// ```
library;

import 'dart:typed_data' show ByteData, Endian, Uint8List;
import 'dart:ui' show Color;

import 'shapes.dart';

/// Layout version this package writes. The engine rejects any other.
const int shapeBufferVersion = 1;

/// Layer kind bytes.
const int _layerSolid = 0;
const int _layerGradient = 1;
const int _layerStroke = 2;

/// Payload bytes each kind declares. The engine checks the declared length
/// against the kind, so a writer that drifts is caught at the first layer.
const int _solidPayloadBytes = 4;
const int _gradientPayloadBytes = 14;
const int _strokePayloadBytes = 14;

/// Packs [shapes] and their deduplicated style stacks into one push buffer.
/// An empty list writes a header with zero counts, which clears the scene.
Uint8List encodeShapes(List<MapShape> shapes) {
  final stacks = <StyleStack>[];
  final indexOf = <StyleStack, int>{};
  final styleIndices = <int>[];
  for (final shape in shapes) {
    styleIndices.add(
      indexOf.putIfAbsent(shape.style, () {
        stacks.add(shape.style);
        return stacks.length - 1;
      }),
    );
  }

  final out = _Writer()
    ..u8(shapeBufferVersion)
    ..u32(stacks.length)
    ..u32(shapes.length);
  for (final stack in stacks) {
    _writeStack(out, stack);
  }
  for (var i = 0; i < shapes.length; i++) {
    _writeShape(out, shapes[i], styleIndices[i]);
  }
  return out.take();
}

void _writeStack(_Writer out, StyleStack stack) {
  out.u8(stack.fills.length);
  for (final fill in stack.fills) {
    switch (fill) {
      case SolidFill(:final color):
        out
          ..u8(_layerSolid)
          ..u16(_solidPayloadBytes)
          ..colour(color);
      case GradientFill(
        :final edge,
        :final interior,
        :final curve,
        :final span,
        :final hue,
      ):
        out
          ..u8(_layerGradient)
          ..u16(_gradientPayloadBytes)
          ..colour(edge)
          ..colour(interior)
          ..u8(curve.wire)
          ..f32(span)
          ..u8(hue.wire);
    }
  }

  out.u8(stack.strokes.length);
  for (final stroke in stack.strokes) {
    out
      ..u8(_layerStroke)
      ..u16(_strokePayloadBytes)
      ..length(stroke.width)
      ..f32(stroke.offset)
      ..colour(stroke.color)
      ..u8(stroke.align.wire);
  }
}

void _writeShape(_Writer out, MapShape shape, int styleIndex) {
  out.u16(shape.points.length);
  for (final point in shape.points) {
    out
      ..f64(point.lng)
      ..f64(point.lat);
  }
  out
    ..length(shape.brush)
    ..u8(shape.align.wire)
    ..u8(shape.fit.wire)
    ..f32(shape.spread)
    ..u16(styleIndex)
    ..f32(shape.alpha);
}

/// Growing little-endian byte sink.
final class _Writer {
  Uint8List _bytes = Uint8List(_initialBytes);
  ByteData _view = ByteData(0);
  int _length = 0;

  static const int _initialBytes = 256;

  _Writer() {
    _view = ByteData.sublistView(_bytes);
  }

  void _room(int n) {
    if (_length + n <= _bytes.length) return;
    var capacity = _bytes.length * 2;
    while (capacity < _length + n) {
      capacity *= 2;
    }
    final grown = Uint8List(capacity)..setRange(0, _length, _bytes);
    _bytes = grown;
    _view = ByteData.sublistView(grown);
  }

  void u8(int value) {
    _room(1);
    _view.setUint8(_length, value);
    _length += 1;
  }

  void u16(int value) {
    _room(2);
    _view.setUint16(_length, value, Endian.little);
    _length += 2;
  }

  void u32(int value) {
    _room(4);
    _view.setUint32(_length, value, Endian.little);
    _length += 4;
  }

  void f32(double value) {
    _room(4);
    _view.setFloat32(_length, value, Endian.little);
    _length += 4;
  }

  void f64(double value) {
    _room(8);
    _view.setFloat64(_length, value, Endian.little);
    _length += 8;
  }

  /// Straight sRGB, one byte a channel.
  void colour(Color value) {
    u8((value.r * 255.0).round());
    u8((value.g * 255.0).round());
    u8((value.b * 255.0).round());
    u8((value.a * 255.0).round());
  }

  void length(Length value) {
    u8(value.unit.wire);
    f32(value.value);
  }

  Uint8List take() =>
      Uint8List.fromList(Uint8List.sublistView(_bytes, 0, _length));
}
