/// [MapPatinaState.locationPuckVertices]'s published value type and the
/// reused-buffer wrapper around `map_get_location_vertices`.
library;

import 'dart:ffi';
import 'dart:typed_data' show Float64List;

import 'package:ffi/ffi.dart' show malloc;

import 'bindings.dart';

/// Dot vertex count -- mirrors `map_core::puck::DOT_SEGMENTS` by hand (see
/// `bindings.dart`'s own mirror-by-hand convention for FFI-side constants).
const int kLocationDotVertexCount = 28;

/// Cone vertex count -- mirrors `map_core::puck::CONE_VERTEX_COUNT`.
const int kLocationConeVertexCount = 10;

/// One tick's location-puck vertices, screen-space logical px, flat xy
/// pairs straight off `map_get_location_vertices` -- see
/// [LocationVertexBuffers]. [dotPoints] is [kLocationDotVertexCount] pairs,
/// [conePoints] is [kLocationConeVertexCount] pairs; either can hold NaN
/// pairs throughout (never a mix) meaning "nothing to draw there" -- no
/// location set (both arrays), or a location with no valid heading (cone
/// alone). The package's `LocationPuckDot`/`LocationPuckCone` painters are
/// the only intended readers.
final class LocationPuckVertices {
  const LocationPuckVertices({required this.dotPoints, required this.conePoints});

  final Float64List dotPoints;
  final Float64List conePoints;
}

/// Reusable native buffers for `map_get_location_vertices`: fixed size
/// (the vertex counts are engine constants, never variable), allocated once
/// and never grown or shrunk -- simpler than [MarkerProjectionBuffers]'s
/// geometric growth, which exists only because a marker count varies.
///
/// Buffer-reuse contract, same as [MarkerProjectionBuffers]: [dotPoints]/
/// [conePoints] are zero-copy views over the reused native buffers, valid
/// only until the next [query] call. Callers needing values across ticks
/// must copy them out before calling [query] again.
class LocationVertexBuffers {
  LocationVertexBuffers()
    : _dotBuf = malloc<Double>(kLocationDotVertexCount * 2),
      _coneBuf = malloc<Double>(kLocationConeVertexCount * 2);

  final Pointer<Double> _dotBuf;
  final Pointer<Double> _coneBuf;

  /// Queries `engine` for this frame's vertices, written into the reused
  /// native buffers -- see [dotPoints]/[conePoints] for the result. Returns
  /// `map_get_location_vertices`'s status.
  int query(int engine) =>
      MapBindings.instance.mapGetLocationVertices(engine, _dotBuf, _coneBuf);

  /// The most recent [query] call's dot vertices, flat xy pairs. A view over
  /// the reused native buffer -- see this class's doc.
  Float64List get dotPoints => _dotBuf.asTypedList(kLocationDotVertexCount * 2);

  /// The most recent [query] call's cone vertices, flat xy pairs, same
  /// buffer-reuse rule as [dotPoints].
  Float64List get conePoints => _coneBuf.asTypedList(kLocationConeVertexCount * 2);

  /// Releases the native buffers. Call once, when the owner is torn down.
  void dispose() {
    malloc.free(_dotBuf);
    malloc.free(_coneBuf);
  }
}
