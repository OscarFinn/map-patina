//! Proves the full tile path (gunzip -> MVT protobuf parse -> style match -> lyon
//! tessellate) without any licensed tile data on disk: hand-encodes a minimal
//! synthetic MVT tile via the same wire format `mvt-reader` decodes.
//!
//! `mvt-reader`'s own generated protobuf types are crate-private (it's a reader,
//! not a writer), so this mirrors just the handful of `vector_tile.proto` fields
//! needed, matching the standard Mapbox Vector Tile spec's field numbers exactly
//! (<https://github.com/mapbox/vector-tile-spec/blob/master/2.1/vector_tile.proto>).
//!
//! Real bundled tile coverage lives in `real_tiles.rs`, which skips cleanly when
//! the bundled directory isn't present on disk.

use std::io::Write;
use std::time::Duration;

use flate2::Compression;
use flate2::write::GzEncoder;
use map_core::tiles::{DiskTileSource, LoadOutcome, TileId, TileMesh, TileSource, colors};
use prost::Message;

mod common;
use common::wait_for_all;

/// Generous bound for one synthetic tile on the real worker pool: nowhere
/// near the expected decode time, just a backstop against a genuine hang.
const TILE_TIMEOUT: Duration = Duration::from_secs(10);

/// Requests `tile` from `source` and blocks (bounded, real worker threads
/// underneath) until it delivers.
fn load(source: &DiskTileSource, tile: TileId) -> LoadOutcome {
    source.request(tile);
    wait_for_all(source, &[tile], TILE_TIMEOUT)
        .remove(&tile)
        .expect("requested tile must deliver")
}

/// Unwraps a `Loaded` outcome, panicking with the outcome's debug form otherwise.
fn expect_loaded(outcome: LoadOutcome) -> TileMesh {
    match outcome {
        LoadOutcome::Loaded(mesh) => mesh,
        other => panic!("expected LoadOutcome::Loaded, got {other:?}"),
    }
}

// --- minimal mirror of vector_tile.proto ---

#[derive(Clone, PartialEq, prost::Message)]
struct Tile {
    #[prost(message, repeated, tag = "3")]
    layers: Vec<Layer>,
}

#[derive(Clone, PartialEq, prost::Message)]
struct Layer {
    #[prost(uint32, required, tag = "15", default = "1")]
    version: u32,
    #[prost(string, required, tag = "1")]
    name: String,
    #[prost(message, repeated, tag = "2")]
    features: Vec<Feature>,
    #[prost(string, repeated, tag = "3")]
    keys: Vec<String>,
    #[prost(message, repeated, tag = "4")]
    values: Vec<Value>,
    #[prost(uint32, optional, tag = "5", default = "4096")]
    extent: Option<u32>,
}

#[derive(Clone, PartialEq, prost::Message)]
struct Feature {
    #[prost(uint64, optional, tag = "1", default = "0")]
    id: Option<u64>,
    #[prost(uint32, repeated, tag = "2")]
    tags: Vec<u32>,
    /// Raw `GeomType` enum value (POINT=1, LINESTRING=2, POLYGON=3) — a plain
    /// int32 field is wire-compatible with mvt-reader's own protobuf enum.
    #[prost(int32, optional, tag = "3", default = "0")]
    r#type: Option<i32>,
    #[prost(uint32, repeated, tag = "4")]
    geometry: Vec<u32>,
}

#[derive(Clone, PartialEq, prost::Message)]
struct Value {
    #[prost(string, optional, tag = "1")]
    string_value: Option<String>,
}

const GEOM_TYPE_LINESTRING: i32 = 2;
const GEOM_TYPE_POLYGON: i32 = 3;

/// Zigzag-encodes a delta as MVT geometry commands require.
fn zigzag(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

fn command(id: u32, count: u32) -> u32 {
    (id & 0x7) | (count << 3)
}

/// Encodes a polygon feature's rings (exterior first, then holes) as one
/// geometry command stream: MoveTo + LineTo* + ClosePath per ring, cursor
/// threaded across rings (matching the MVT spec: the cursor is feature-local,
/// not ring-local — resets only between features). `points` should NOT repeat
/// the first point at the end.
fn encode_polygon_rings(rings: &[&[(i32, i32)]]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut cursor = (0i32, 0i32);

    for points in rings {
        assert!(points.len() >= 3);

        out.push(command(1, 1)); // MoveTo, 1 point
        let (dx, dy) = (points[0].0 - cursor.0, points[0].1 - cursor.1);
        out.push(zigzag(dx));
        out.push(zigzag(dy));
        cursor = points[0];

        out.push(command(2, (points.len() - 1) as u32)); // LineTo, n-1 points
        for &(x, y) in &points[1..] {
            let (dx, dy) = (x - cursor.0, y - cursor.1);
            out.push(zigzag(dx));
            out.push(zigzag(dy));
            cursor = (x, y);
        }

        out.push(command(7, 1)); // ClosePath
    }
    out
}

/// Encodes an open line (MoveTo + LineTo*), no ClosePath.
fn encode_line(points: &[(i32, i32)]) -> Vec<u32> {
    assert!(points.len() >= 2);
    let mut out = Vec::new();
    let mut cursor = (0i32, 0i32);

    out.push(command(1, 1));
    let (dx, dy) = (points[0].0 - cursor.0, points[0].1 - cursor.1);
    out.push(zigzag(dx));
    out.push(zigzag(dy));
    cursor = points[0];

    out.push(command(2, (points.len() - 1) as u32));
    for &(x, y) in &points[1..] {
        let (dx, dy) = (x - cursor.0, y - cursor.1);
        out.push(zigzag(dx));
        out.push(zigzag(dy));
        cursor = (x, y);
    }
    out
}

fn gzip(bytes: &[u8]) -> Vec<u8> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(bytes).unwrap();
    encoder.finish().unwrap()
}

/// A tile with one "water" layer (a square-with-a-square-hole polygon, matched
/// by the unconditional `water` fill rule) and one "transportation" layer (a
/// single `primary`-class line). Exercises gunzip, protobuf parse, style
/// matching, and both lyon tessellators, including a polygon interior ring.
fn build_synthetic_tile_bytes(extent: u32) -> Vec<u8> {
    // Exterior + hole share the same point-ordering pattern, so both have the
    // same shoelace-area sign: `mvt-reader` starts a new polygon only when a
    // ring's area is positive relative to that pattern, so the second ring
    // (smaller, same winding) is read as a hole of the first, not a new shape.
    let exterior: &[(i32, i32)] = &[(1000, 1000), (1000, 2000), (2000, 2000), (2000, 1000)];
    let hole: &[(i32, i32)] = &[(1300, 1300), (1300, 1700), (1700, 1700), (1700, 1300)];
    let water_geometry = encode_polygon_rings(&[exterior, hole]);

    let water_layer = Layer {
        version: 2,
        name: "water".to_string(),
        keys: vec![],
        values: vec![],
        features: vec![Feature {
            id: Some(1),
            tags: vec![],
            r#type: Some(GEOM_TYPE_POLYGON),
            geometry: water_geometry,
        }],
        extent: Some(extent),
    };

    let road_line = encode_line(&[(500, 3000), (3500, 3000)]);
    let road_layer = Layer {
        version: 2,
        name: "transportation".to_string(),
        keys: vec!["class".to_string()],
        values: vec![Value {
            string_value: Some("primary".to_string()),
        }],
        features: vec![Feature {
            id: Some(2),
            tags: vec![0, 0], // key index 0 ("class") -> value index 0 ("primary")
            r#type: Some(GEOM_TYPE_LINESTRING),
            geometry: road_line,
        }],
        extent: Some(extent),
    };

    let tile = Tile {
        layers: vec![water_layer, road_layer],
    };
    gzip(&tile.encode_to_vec())
}

/// Writes `bytes` to a scratch `DiskTileSource` directory as `tile`'s file, so
/// tests exercise the real (only) public loading path rather than a bytes-only
/// side door.
fn source_with_tile(name: &str, tile: TileId, bytes: &[u8]) -> DiskTileSource {
    let dir = std::env::temp_dir().join(format!(
        "map-core-synthetic-tile-test-{name}-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let z_dir = dir.join(map_core::tiles::TILE_Z.to_string());
    std::fs::create_dir_all(&z_dir).unwrap();
    std::fs::write(z_dir.join(format!("{}_{}.pbf", tile.x, tile.y)), bytes).unwrap();
    DiskTileSource::new(dir)
}

#[test]
fn fills_are_in_bounds_degenerate_free_and_per_class_coloured() {
    let extent = 4096;
    let tile = TileId::new(15, 100, 200);
    let bytes = build_synthetic_tile_bytes(extent);
    let source = source_with_tile("fills", tile, &bytes);

    let mesh = expect_loaded(load(&source, tile));
    let fill = mesh.fill;

    // Non-degenerate: background quad (4 verts / 6 idx) plus the water fill
    // (with its hole), so strictly more than just the background.
    assert!(
        fill.vertices.len() > 4,
        "expected more than just the background quad"
    );
    assert!(!fill.indices.is_empty());
    assert_eq!(
        fill.indices.len() % 3,
        0,
        "indices must form whole triangles"
    );

    for &i in &fill.indices {
        assert!((i as usize) < fill.vertices.len(), "index {i} out of range");
    }
    for tri in fill.indices.chunks(3) {
        let (a, b, c) = (tri[0], tri[1], tri[2]);
        assert!(a != b && b != c && a != c, "degenerate triangle {tri:?}");
    }

    // Tile-local bounds: the whole tile spans [0, span] on both axes (see
    // `TileFrame`), so every fill vertex — background and water alike — must
    // land inside it.
    let rect = tile.rect();
    let span = (rect.max.x - rect.min.x) as f32;
    for v in &fill.vertices {
        assert!(
            (0.0..=span).contains(&v.pos[0]),
            "x {} outside [0, {span}]",
            v.pos[0]
        );
        assert!(
            (0.0..=span).contains(&v.pos[1]),
            "y {} outside [0, {span}]",
            v.pos[1]
        );
    }

    // Per-class colours: only land (background) and water are present.
    assert!(fill.vertices.iter().any(|v| v.color == colors::LAND));
    assert!(fill.vertices.iter().any(|v| v.color == colors::WATER));
    assert!(
        fill.vertices
            .iter()
            .all(|v| v.color == colors::LAND || v.color == colors::WATER),
        "every fill vertex should be land- or water-coloured"
    );
}

#[test]
fn line_vertices_sit_on_the_centreline_with_unit_perpendicular_normals() {
    let extent = 4096;
    let tile = TileId::new(15, 101, 200);
    let bytes = build_synthetic_tile_bytes(extent);
    let source = source_with_tile("lines", tile, &bytes);

    let mesh = expect_loaded(load(&source, tile));
    let line = mesh.line;

    assert!(!line.vertices.is_empty());
    assert!(!line.indices.is_empty());
    assert_eq!(
        line.indices.len() % 3,
        0,
        "indices must form whole triangles"
    );
    for &i in &line.indices {
        assert!((i as usize) < line.vertices.len(), "index {i} out of range");
    }
    for tri in line.indices.chunks(3) {
        let (a, b, c) = (tri[0], tri[1], tri[2]);
        assert!(a != b && b != c && a != c, "degenerate triangle {tri:?}");
    }

    // The one road feature is class "primary" — every line vertex should carry
    // its colour and width class.
    let primary = map_core::tiles::LineClass::Primary;
    for v in &line.vertices {
        assert_eq!(v.color, primary.color());
        assert_eq!(v.width_class, primary.width_class_index());
    }

    // The road is a perfectly horizontal segment, so every normal must be a
    // unit vector perpendicular to the (local) +X tangent, i.e. (0, +-1).
    for v in &line.vertices {
        let n = v.normal;
        let len = (n[0] * n[0] + n[1] * n[1]).sqrt();
        assert!(
            (len - 1.0).abs() < 1e-4,
            "normal {n:?} is not unit length (len={len})"
        );
        assert!(
            n[0].abs() < 1e-4,
            "normal {n:?} is not perpendicular to a horizontal segment"
        );
        assert!(
            (n[1].abs() - 1.0).abs() < 1e-4,
            "normal {n:?} is not perpendicular to a horizontal segment"
        );
    }

    // Extruding by +-w is symmetric: every centreline point that has more than
    // one vertex is host to both a `+n` and a `-n` extrusion.
    let mut by_pos: std::collections::HashMap<(i32, i32), Vec<[f32; 2]>> =
        std::collections::HashMap::new();
    for v in &line.vertices {
        let key = (
            (v.pos[0] * 1000.0).round() as i32,
            (v.pos[1] * 1000.0).round() as i32,
        );
        by_pos.entry(key).or_default().push(v.normal);
    }
    let mut found_opposite_pair = false;
    for normals in by_pos.values() {
        for i in 0..normals.len() {
            for j in (i + 1)..normals.len() {
                let dot = normals[i][0] * normals[j][0] + normals[i][1] * normals[j][1];
                if dot < -0.999 {
                    found_opposite_pair = true;
                }
            }
        }
    }
    assert!(
        found_opposite_pair,
        "expected at least one centreline point extruded symmetrically in both directions"
    );
}

/// A tile with a "waterway" layer (one untagged linestring — the layer isn't
/// class-filtered) alongside the same "transportation" primary road
/// `build_synthetic_tile_bytes` uses.
fn build_synthetic_tile_with_waterway(extent: u32) -> Vec<u8> {
    let river_line = encode_line(&[(0, 500), (4000, 500)]);
    let waterway_layer = Layer {
        version: 2,
        name: "waterway".to_string(),
        keys: vec![],
        values: vec![],
        features: vec![Feature {
            id: Some(1),
            tags: vec![],
            r#type: Some(GEOM_TYPE_LINESTRING),
            geometry: river_line,
        }],
        extent: Some(extent),
    };

    let road_line = encode_line(&[(500, 3000), (3500, 3000)]);
    let road_layer = Layer {
        version: 2,
        name: "transportation".to_string(),
        keys: vec!["class".to_string()],
        values: vec![Value {
            string_value: Some("primary".to_string()),
        }],
        features: vec![Feature {
            id: Some(2),
            tags: vec![0, 0],
            r#type: Some(GEOM_TYPE_LINESTRING),
            geometry: road_line,
        }],
        extent: Some(extent),
    };

    let tile = Tile {
        layers: vec![waterway_layer, road_layer],
    };
    gzip(&tile.encode_to_vec())
}

#[test]
fn waterway_lines_are_classified_water_coloured_and_drawn_under_roads() {
    let extent = 4096;
    let tile = TileId::new(15, 104, 200);
    let bytes = build_synthetic_tile_with_waterway(extent);
    let source = source_with_tile("waterway", tile, &bytes);

    let mesh = expect_loaded(load(&source, tile));
    let line = mesh.line;

    let waterway = map_core::tiles::LineClass::Waterway;
    let primary = map_core::tiles::LineClass::Primary;

    assert!(
        line.vertices
            .iter()
            .any(|v| v.width_class == waterway.width_class_index()),
        "expected at least one waterway-classed line vertex"
    );
    for v in line
        .vertices
        .iter()
        .filter(|v| v.width_class == waterway.width_class_index())
    {
        assert_eq!(
            v.color,
            colors::WATER,
            "waterway lines should be water-coloured"
        );
    }

    // `LINE_DRAW_ORDER` puts `Waterway` first (drawn under every road class), and
    // vertex-buffer order is exactly draw order (see `tessellate`'s doc) — so the
    // first waterway vertex must precede the first primary-road vertex.
    let first_waterway = line
        .vertices
        .iter()
        .position(|v| v.width_class == waterway.width_class_index())
        .expect("waterway vertex present");
    let first_primary = line
        .vertices
        .iter()
        .position(|v| v.width_class == primary.width_class_index())
        .expect("primary road vertex present");
    assert!(
        first_waterway < first_primary,
        "waterway should be drawn (and therefore appear in the buffer) before roads"
    );
}

#[test]
fn unstyled_layer_is_dropped_leaving_only_the_background() {
    // A layer name that appears nowhere in the fill/line style tables must not
    // panic and must not contribute geometry beyond the background quad.
    let layer = Layer {
        version: 2,
        name: "some_layer_not_in_the_style_table".to_string(),
        keys: vec![],
        values: vec![],
        features: vec![Feature {
            id: Some(1),
            tags: vec![],
            r#type: Some(GEOM_TYPE_POLYGON),
            geometry: encode_polygon_rings(&[&[(0, 0), (0, 100), (100, 100), (100, 0)]]),
        }],
        extent: Some(4096),
    };
    let bytes = gzip(
        &Tile {
            layers: vec![layer],
        }
        .encode_to_vec(),
    );
    let tile = TileId::new(15, 102, 200);
    let source = source_with_tile("unstyled", tile, &bytes);

    let mesh = expect_loaded(load(&source, tile));

    // Exactly the background quad: 4 vertices, 6 indices (2 triangles); no lines.
    assert_eq!(mesh.fill.vertices.len(), 4);
    assert_eq!(mesh.fill.indices.len(), 6);
    assert!(mesh.line.vertices.is_empty());
    assert!(mesh.line.indices.is_empty());
}

#[test]
fn garbage_bytes_are_absent_not_a_panic() {
    let tile = TileId::new(15, 103, 200);
    let source = source_with_tile("garbage", tile, b"not a gzip stream");
    assert!(matches!(load(&source, tile), LoadOutcome::Absent));
}
