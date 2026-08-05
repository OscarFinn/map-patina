//! Decoded MVT features -> `TileMesh`, styled and draw-ordered by `style`.
//!
//! Fills go through lyon's fill tessellator (flat colour per vertex). Lines go
//! through its stroke tessellator too, but only to get correctly-jointed
//! per-vertex centreline positions and extrusion normals out of it — the actual
//! stroke outline it computes is discarded (`width_class` travels with the
//! vertex instead; see `mesh`'s doc for why).
//!
//! Tessellation itself happens in raw MVT local coordinates (`0..extent`, a
//! low-thousands scale lyon's default tolerances are tuned for); the scale down
//! to a tile's local frame (a normalized-mercator tile span, ~1e-5) happens only
//! at the vertex constructors, on lyon's *output* points. Scaling the *input*
//! path before tessellating would shrink it below lyon's flattening tolerance,
//! collapsing the whole path to nothing.

use std::collections::HashMap;

use lyon::math::point;
use lyon::path::{Builder as LyonPathBuilder, Path};
use lyon::tessellation::{
    BuffersBuilder, FillOptions, FillTessellator, FillVertex as LyonFillVertex,
    FillVertexConstructor, StrokeOptions, StrokeTessellator, StrokeVertex as LyonStrokeVertex,
    StrokeVertexConstructor, VertexBuffers,
};
use mvt_reader::Reader;
use mvt_reader::feature::Value;
use mvt_reader::layer::Layer;

use super::id::{Rect, TileId};
use super::mesh::{FillMesh, FillVertex, LineMesh, LineVertex, TileMesh};
use super::style::{self, LineClass};

/// MVT tile extent (local coordinate resolution) assumed when a layer's own
/// extent is unavailable — per the MVT spec, extent defaults to 4096 when a
/// layer omits it.
const DEFAULT_EXTENT: u32 = 4096;

/// Nominal stroke width lyon tessellates with, in raw MVT local units. Arbitrary:
/// only the extracted centreline position and extrusion normal are kept (see the
/// module doc), and neither depends on this value, so it never needs retuning.
const NOMINAL_STROKE_WIDTH: f32 = 1.0;

/// Debug aid: when `true`, transportation-layer line features no `LineClass`
/// covers (track, transit, pier, construction, ...) tessellate anyway, painted
/// `Paint::Debug` (magenta) and drawn on top, so coverage gaps are visible on
/// the live map. Keep `false` for real builds — absence of a class is normally
/// a deliberate style decision, not an error.
const DEBUG_UNCLASSIFIED_LINES: bool = false;

/// Linear map from a tile's raw MVT local coordinates (`0..extent`, origin at the
/// tile's north-west corner) to that tile's local frame: same origin, scaled to
/// span the tile's world-rect size. This is the coordinate space `TileMesh`
/// vertices are expressed in — placement in the wider world is a per-tile
/// translation applied at render time, not done here. Applied only to lyon's
/// *output* points (see the module doc on why).
#[derive(Clone, Copy)]
struct TileFrame {
    scale: f32,
}

impl TileFrame {
    fn new(rect: Rect, extent: u32) -> Self {
        let span = (rect.max.x - rect.min.x) as f32;
        TileFrame {
            scale: span / extent as f32,
        }
    }

    fn to_local(self, x: f32, y: f32) -> [f32; 2] {
        [x * self.scale, y * self.scale]
    }
}

struct FillCtor {
    paint: u32,
    frame: TileFrame,
}

impl FillVertexConstructor<FillVertex> for FillCtor {
    fn new_vertex(&mut self, vertex: LyonFillVertex) -> FillVertex {
        let p = vertex.position();
        FillVertex {
            pos: self.frame.to_local(p.x, p.y),
            paint: self.paint,
        }
    }
}

struct LineCtor {
    paint: u32,
    frame: TileFrame,
}

impl StrokeVertexConstructor<LineVertex> for LineCtor {
    fn new_vertex(&mut self, vertex: LyonStrokeVertex) -> LineVertex {
        // `position_on_path()`, not `position()`: we want the vertex ON the
        // centreline, not lyon's own (fixed, miter-jointed) stroke outline.
        let p = vertex.position_on_path();
        // lyon's raw `normal()` is scaled to compensate miter-join angle (its
        // length isn't 1 at a join), which would break the "unit, perpendicular"
        // contract the vertex shader relies on to extrude by an independently
        // evaluated width — normalize it back to a plain unit sideways vector.
        // A direction, not a position: `frame`'s uniform scale would cancel out
        // of normalizing it anyway, so it's used as lyon computed it.
        let n = vertex.normal().normalize();
        LineVertex {
            pos: self.frame.to_local(p.x, p.y),
            normal: [n.x, n.y],
            paint: self.paint,
        }
    }
}

/// Reads a feature's string-typed tag `key`, if present.
fn feature_tag<'a>(
    properties: Option<&'a std::collections::HashMap<String, Value>>,
    key: &str,
) -> Option<&'a str> {
    match properties?.get(key)? {
        Value::String(s) => Some(s.as_str()),
        _ => None,
    }
}

/// Adds one polygon ring (exterior or hole) to `builder` as a closed sub-path, in
/// raw MVT local coordinates.
fn add_ring(ring: &geo_types::LineString<f32>, builder: &mut LyonPathBuilder) {
    let mut coords = ring.coords();
    let Some(first) = coords.next() else {
        return;
    };
    builder.begin(point(first.x, first.y));
    for c in coords {
        builder.line_to(point(c.x, c.y));
    }
    builder.end(true);
}

fn add_fill_geometry(geometry: &geo_types::Geometry<f32>, builder: &mut LyonPathBuilder) {
    match geometry {
        geo_types::Geometry::Polygon(polygon) => {
            add_ring(polygon.exterior(), builder);
            for interior in polygon.interiors() {
                add_ring(interior, builder);
            }
        }
        geo_types::Geometry::MultiPolygon(multi) => {
            for polygon in multi {
                add_ring(polygon.exterior(), builder);
                for interior in polygon.interiors() {
                    add_ring(interior, builder);
                }
            }
        }
        // Other geometry kinds never match a fill rule in practice, but guard
        // rather than assume the schema.
        _ => {}
    }
}

fn add_line(line: &geo_types::LineString<f32>, builder: &mut LyonPathBuilder) {
    let mut coords = line.coords();
    let Some(first) = coords.next() else {
        return;
    };
    builder.begin(point(first.x, first.y));
    for c in coords {
        builder.line_to(point(c.x, c.y));
    }
    builder.end(false);
}

fn add_line_geometry(geometry: &geo_types::Geometry<f32>, builder: &mut LyonPathBuilder) {
    match geometry {
        geo_types::Geometry::LineString(line) => add_line(line, builder),
        geo_types::Geometry::MultiLineString(multi) => {
            for line in multi {
                add_line(line, builder);
            }
        }
        _ => {}
    }
}

/// Appends the background/land quad covering the whole tile — always drawn
/// first, underneath every styled fill.
fn push_background(buffers: &mut VertexBuffers<FillVertex, u32>, frame: &TileFrame, extent: u32) {
    let paint = style::Paint::Land as u32;
    let base = buffers.vertices.len() as u32;
    let tl = frame.to_local(0.0, 0.0);
    let tr = frame.to_local(extent as f32, 0.0);
    let bl = frame.to_local(0.0, extent as f32);
    let br = frame.to_local(extent as f32, extent as f32);
    buffers.vertices.extend([
        FillVertex { pos: tl, paint },
        FillVertex { pos: tr, paint },
        FillVertex { pos: bl, paint },
        FillVertex { pos: br, paint },
    ]);
    buffers
        .indices
        .extend([base, base + 1, base + 2, base + 1, base + 3, base + 2]);
}

fn tessellate_fills(reader: &Reader, layer_metadata: &[Layer], rect: Rect) -> FillMesh {
    let background_extent = layer_metadata
        .first()
        .map(|l| l.extent)
        .unwrap_or(DEFAULT_EXTENT);
    let mut buffers: VertexBuffers<FillVertex, u32> = VertexBuffers::new();
    push_background(
        &mut buffers,
        &TileFrame::new(rect, background_extent),
        background_extent,
    );

    let mut fill_tess = FillTessellator::new();
    for rule in style::FILL_DRAW_ORDER {
        let Some(layer) = layer_metadata.iter().find(|l| l.name == rule.layer) else {
            continue;
        };
        let Ok(features) = reader.get_features_as::<f32>(layer.layer_index) else {
            continue;
        };

        let mut builder = Path::builder();
        let mut matched_any = false;
        for feature in &features {
            let class = feature_tag(feature.properties.as_ref(), "class");
            if !rule.matches(rule.layer, class) {
                continue;
            }
            add_fill_geometry(&feature.geometry, &mut builder);
            matched_any = true;
        }
        if !matched_any {
            continue;
        }

        let path = builder.build();
        let frame = TileFrame::new(rect, layer.extent);
        let _ = fill_tess.tessellate_path(
            &path,
            &FillOptions::default(),
            &mut BuffersBuilder::new(
                &mut buffers,
                FillCtor {
                    paint: rule.paint as u32,
                    frame,
                },
            ),
        );
    }

    FillMesh {
        vertices: buffers.vertices,
        indices: buffers.indices,
    }
}

/// A line-drawing MVT layer, and how to turn one of its features' tags into the
/// `LineClass` (width curve + colour) it draws as.
///
/// `waterway` has no class-based filter — every feature in the layer is a
/// waterway, unlike `transportation`'s per-class match — so its classifier
/// ignores the tags and always returns `Waterway`.
struct LineLayerRule {
    layer: &'static str,
    classify: fn(Option<&str>, Option<&str>) -> Option<LineClass>,
}

const LINE_SOURCE_LAYERS: &[LineLayerRule] = &[
    LineLayerRule {
        layer: "transportation",
        classify: |class, subclass| LineClass::classify(class?, subclass),
    },
    LineLayerRule {
        layer: "waterway",
        classify: |_class, _subclass| Some(LineClass::Waterway),
    },
];

fn tessellate_lines(reader: &Reader, layer_metadata: &[Layer], rect: Rect) -> LineMesh {
    let mut buffers: VertexBuffers<LineVertex, u32> = VertexBuffers::new();

    // Bucket by paint row first (one pass over each source layer's features)
    // rather than one full scan per `LINE_DRAW_ORDER` entry: these layers can
    // carry a lot of features and this is on the hot per-tile-load path. Each
    // row maps to exactly one source layer, so a shared map keyed by paint row
    // (paired with that layer's own extent/frame) is safe across layers.
    let mut paths: HashMap<u32, (LyonPathBuilder, TileFrame)> = HashMap::new();
    for rule in LINE_SOURCE_LAYERS {
        let Some(layer) = layer_metadata.iter().find(|l| l.name == rule.layer) else {
            continue;
        };
        let Ok(features) = reader.get_features_as::<f32>(layer.layer_index) else {
            continue;
        };
        let frame = TileFrame::new(rect, layer.extent);

        for feature in &features {
            let class = feature_tag(feature.properties.as_ref(), "class");
            let subclass = feature_tag(feature.properties.as_ref(), "subclass");
            let paint = match (rule.classify)(class, subclass) {
                Some(road_class) => road_class.paint(),
                None if DEBUG_UNCLASSIFIED_LINES => style::Paint::Debug,
                None => continue,
            };
            let (builder, _) = paths
                .entry(paint as u32)
                .or_insert_with(|| (Path::builder(), frame));
            add_line_geometry(&feature.geometry, builder);
        }
    }

    let mut stroke_tess = StrokeTessellator::new();
    let options = StrokeOptions::default().with_line_width(NOMINAL_STROKE_WIDTH);
    // Debug bucket last: unclassified features draw over every real class.
    let draw_order = style::LINE_DRAW_ORDER
        .iter()
        .map(|&class| class.paint())
        .chain(std::iter::once(style::Paint::Debug));
    for paint in draw_order {
        let Some((builder, frame)) = paths.remove(&(paint as u32)) else {
            continue;
        };
        let path = builder.build();
        let ctor = LineCtor {
            paint: paint as u32,
            frame,
        };
        let _ = stroke_tess.tessellate_path(
            &path,
            &options,
            &mut BuffersBuilder::new(&mut buffers, ctor),
        );
    }

    LineMesh {
        vertices: buffers.vertices,
        indices: buffers.indices,
    }
}

/// Decodes and tessellates one tile's parsed MVT reader into a styled,
/// draw-ordered mesh, placed local to `tile`'s own world-rect origin.
pub(super) fn tessellate_tile(reader: &Reader, tile: TileId) -> TileMesh {
    let rect = tile.rect();
    let layer_metadata = reader.get_layer_metadata().unwrap_or_default();

    TileMesh {
        fill: tessellate_fills(reader, &layer_metadata, rect),
        line: tessellate_lines(reader, &layer_metadata, rect),
    }
}
