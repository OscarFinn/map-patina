/// Map palette: [PaintClass] and [MapStyle], the Dart-side mirror of
/// map-core's `Paint` row order.
library;

import 'dart:typed_data' show Float32List;
import 'dart:ui' show Color;

/// One palette row. Declaration order mirrors map-core's `Paint::ALL` --
/// the one other place (besides [MapStyle.pack]) that knows it.
enum PaintClass {
  motorway,
  trunk,
  primary,
  secondary,
  tertiary,
  minor,
  service,
  path,
  pathPedestrian,
  rail,
  waterway,
  land,
  water,
  landcover,
  landuse,
  park,
  building,
  bridge,
  pier,
  track,
  debug,
}

/// A full map palette: one colour per [PaintClass] row.
/// `debug` defaults to loud magenta -- the catch-all row for features no
/// rule classifies, never meant to be tuned by a normal style.
final class MapStyle {
  const MapStyle({
    required this.motorway,
    required this.trunk,
    required this.primary,
    required this.secondary,
    required this.tertiary,
    required this.minor,
    required this.service,
    required this.path,
    required this.pathPedestrian,
    required this.rail,
    required this.waterway,
    required this.land,
    required this.water,
    required this.landcover,
    required this.landuse,
    required this.park,
    required this.building,
    required this.bridge,
    required this.pier,
    required this.track,
    this.debug = const Color(0xFFFF00FF),
  });

  final Color motorway;
  final Color trunk;
  final Color primary;
  final Color secondary;
  final Color tertiary;
  final Color minor;
  final Color service;
  final Color path;
  final Color pathPedestrian;
  final Color rail;
  final Color waterway;
  final Color land;
  final Color water;
  final Color landcover;
  final Color landuse;
  final Color park;
  final Color building;
  final Color bridge;
  final Color pier;
  final Color track;
  final Color debug;

  /// This style's colour for [paintClass] -- the switch is the one other
  /// place (besides the enum's declaration order) that knows the mapping.
  Color _forRow(PaintClass paintClass) => switch (paintClass) {
    PaintClass.motorway => motorway,
    PaintClass.trunk => trunk,
    PaintClass.primary => primary,
    PaintClass.secondary => secondary,
    PaintClass.tertiary => tertiary,
    PaintClass.minor => minor,
    PaintClass.service => service,
    PaintClass.path => path,
    PaintClass.pathPedestrian => pathPedestrian,
    PaintClass.rail => rail,
    PaintClass.waterway => waterway,
    PaintClass.land => land,
    PaintClass.water => water,
    PaintClass.landcover => landcover,
    PaintClass.landuse => landuse,
    PaintClass.park => park,
    PaintClass.building => building,
    PaintClass.bridge => bridge,
    PaintClass.pier => pier,
    PaintClass.track => track,
    PaintClass.debug => debug,
  };

  /// Packs this style into `map_set_style`'s flat buffer: [PaintClass] row
  /// order, one RGB triple per row, channels already 0-1 ([Color.r]/`.g`/`.b`).
  Float32List pack() {
    final buf = Float32List(PaintClass.values.length * 3);
    for (final paintClass in PaintClass.values) {
      final color = _forRow(paintClass);
      final i = paintClass.index * 3;
      buf[i] = color.r;
      buf[i + 1] = color.g;
      buf[i + 2] = color.b;
    }
    return buf;
  }
}

/// The patina end-state target colour + offset-contrast multipliers -- 1
/// preserves a row's offset, 0 collapses it onto the anchor's path,
/// negative inverts it (the verdigris hue flip is `contrastH: -1.0`).
final class MapTheme {
  const MapTheme({
    required this.target,
    this.contrastL = 1.0,
    this.contrastC = 1.0,
    this.contrastH = 1.0,
  });

  final Color target;
  final double contrastL;
  final double contrastC;
  final double contrastH;
}
