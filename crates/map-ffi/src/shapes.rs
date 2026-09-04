//! Shape entry point crossing the FFI boundary: one flat buffer holding the
//! style stacks and the shapes that paint with them.
//!
//! Version 1 of the layout, little-endian and byte-packed throughout:
//!
//! ```text
//! Header      u8 version · u32 stack_count · u32 shape_count
//! Length      u8 unit (0 px, 1 m) · f32 value
//! Colour      u8 r · u8 g · u8 b · u8 a        straight sRGB
//! Layer       u8 kind · u16 payload_len · payload
//!   kind 0 solid     Colour
//!   kind 1 gradient  Colour edge · Colour interior · u8 curve · f32 span · u8 hue
//!   kind 2 stroke    Length width · f32 offset · Colour · u8 align
//! Stack       u8 fill_count · fills · u8 stroke_count · strokes
//! Shape       u16 point_count · (f64 lng · f64 lat)* · Length brush · u8 align ·
//!             u8 fit · f32 spread · u16 style_index · f32 opacity
//! Buffer      Header · Stack* · Shape*
//! ```
//!
//! One fault rejects the whole push, so the engine only ever sees a buffer
//! that validated end to end.

use map_core::camera::{lng_lat_to_world, world_units_per_metre};
use map_core::render::{
    Fill, HullAlign, HullCurve, HullFit, HullHueDirection, Length, Shape, ShapeGeometry,
    ShapePushStats, Stroke, StrokeAlign, StyleStack,
};

use crate::MapEngine;
use crate::error::MapStatus;
use crate::perf;

/// Layout version this build reads. A buffer written to any other rejects.
const SHAPE_BUFFER_VERSION: u8 = 1;

/// Longitude validation bound (deg): the full range.
const LNG_MAX_DEG: f64 = 180.0;
/// Latitude validation bound (deg): Web Mercator's own span.
const LAT_MAX_DEG: f64 = 85.06;

/// Sign of a ring's edge-to-edge turn at one vertex, for the convexity scan
/// below. `Straight` (near-zero cross product) never breaks a run of turns
/// the same way.
#[derive(Clone, Copy, PartialEq)]
enum Turn {
    Left,
    Right,
    Straight,
}

/// Cross-product sign of consecutive edges `p1->p2` and `p2->p3`.
fn turn(p1: [f64; 2], p2: [f64; 2], p3: [f64; 2]) -> Turn {
    let (ax, ay) = (p2[0] - p1[0], p2[1] - p1[1]);
    let (bx, by) = (p3[0] - p2[0], p3[1] - p2[1]);
    let cross = ax * by - ay * bx;
    if cross > 0.0 {
        Turn::Left
    } else if cross < 0.0 {
        Turn::Right
    } else {
        Turn::Straight
    }
}

/// Every consecutive-edge cross product one sign (zero/collinear allowed) —
/// a convex ring never turns both left and right.
fn is_convex(ring: &[[f64; 2]]) -> bool {
    let n = ring.len();
    let mut seen: Option<Turn> = None;
    for i in 0..n {
        let t = turn(ring[i], ring[(i + 1) % n], ring[(i + 2) % n]);
        if t == Turn::Straight {
            continue;
        }
        match seen {
            None => seen = Some(t),
            Some(prev) if prev != t => return false,
            Some(_) => {}
        }
    }
    true
}

/// World units per metre at `ring_deg`'s own centroid latitude — Web
/// Mercator's scale varies with latitude, so a shape's brush converts
/// against where it actually sits. `ring_deg` is the boundary in lng/lat
/// degrees, before world conversion.
fn ring_metre_factor(ring_deg: &[[f64; 2]]) -> f64 {
    let centroid_lat: f64 =
        ring_deg.iter().map(|&[_, lat]| lat).sum::<f64>() / ring_deg.len() as f64;
    world_units_per_metre(centroid_lat)
}

/// Points one shape's ring may carry, the shape path's own cap: the bake's
/// per-texel scan walks every outline element, so this bounds it.
const MAX_SHAPE_POINTS: u16 = 64;

/// Style layer kinds.
const LAYER_SOLID: u8 = 0;
const LAYER_GRADIENT: u8 = 1;
const LAYER_STROKE: u8 = 2;

/// Payload bytes each kind declares, checked against the wire's own count so
/// a Dart writer that drifts is caught at the first layer.
const SOLID_PAYLOAD_BYTES: u16 = 4;
const GRADIENT_PAYLOAD_BYTES: u16 = 14;
const STROKE_PAYLOAD_BYTES: u16 = 14;

/// Length units.
const LENGTH_UNIT_PX: u8 = 0;
const LENGTH_UNIT_M: u8 = 1;

/// Highest known gradient curve and hue-direction ids (`HullCurve`,
/// `HullHueDirection`). The engine folds an unknown id to a default; the wire
/// rejects one, since it can only mean the `.so` and the Dart package differ.
const MAX_CURVE_ID: u8 = HullCurve::Smoothstep as u8;
const MAX_HUE_ID: u8 = HullHueDirection::Longest as u8;

/// Bytes a stack and a shape occupy before any layer or point: the floor the
/// header's counts are checked against, so a bogus count can never ask for a
/// huge `Vec` before the records themselves are read.
const MIN_STACK_BYTES: usize = 2;
const MIN_SHAPE_BYTES: usize = 2 + 5 + 1 + 1 + 4 + 2 + 4;

/// One parsed push: the stacks, and the shapes indexing into them.
#[derive(Debug)]
struct ShapePush {
    shapes: Vec<Shape>,
    stacks: Vec<StyleStack>,
}

/// Cursor over the push buffer. Every read is bounds-checked; running out is
/// a fault in itself, since nothing past a truncated record can be trusted.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at + n;
        if end > self.bytes.len() {
            return Err(format!(
                "map_set_shapes: buffer ends early — {n} bytes wanted at offset {}, buffer \
                 holds {}",
                self.at,
                self.bytes.len()
            ));
        }
        let slice = &self.bytes[self.at..end];
        self.at = end;
        Ok(slice)
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.at
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn rgba(&mut self) -> Result<[u8; 4], String> {
        Ok(self.take(4)?.try_into().unwrap())
    }
}

/// A gradient's span as the engine's byte: 1-255 of the strip, the wire's
/// `(0, 1]` fraction scaled. The engine reads 0 as "unset", which the wire's
/// exclusive lower bound never produces.
fn span_byte(span: f32) -> u8 {
    (span * 255.0).round().clamp(1.0, 255.0) as u8
}

/// Validates and unpacks a whole push buffer. Pure (no engine), so every
/// branch unit-tests standalone; `Err` carries the `map_set_shapes: ...`
/// message naming the first fault found.
fn parse_shapes(bytes: &[u8]) -> Result<ShapePush, String> {
    let mut r = Reader::new(bytes);
    let version = r.u8()?;
    if version != SHAPE_BUFFER_VERSION {
        return Err(format!(
            "map_set_shapes: unsupported version {version} (this build reads version \
             {SHAPE_BUFFER_VERSION})"
        ));
    }
    let stack_count = r.u32()? as usize;
    let shape_count = r.u32()? as usize;

    let floor = stack_count
        .saturating_mul(MIN_STACK_BYTES)
        .saturating_add(shape_count.saturating_mul(MIN_SHAPE_BYTES));
    if r.remaining() < floor {
        return Err(format!(
            "map_set_shapes: {} bytes cannot hold stack_count {stack_count} and shape_count \
             {shape_count}",
            bytes.len()
        ));
    }

    let mut stacks = Vec::with_capacity(stack_count);
    for index in 0..stack_count {
        stacks.push(parse_stack(&mut r, index)?);
    }

    let mut shapes = Vec::with_capacity(shape_count);
    for index in 0..shape_count {
        shapes.push(parse_shape(&mut r, index, stack_count)?);
    }

    if r.remaining() > 0 {
        return Err(format!(
            "map_set_shapes: {} trailing bytes after the last shape",
            r.remaining()
        ));
    }
    Ok(ShapePush { shapes, stacks })
}

/// One stack: its fills, then its strokes, each a layer record whose kind
/// must belong to the half it sits in.
fn parse_stack(r: &mut Reader, index: usize) -> Result<StyleStack, String> {
    let fill_count = r.u8()? as usize;
    let mut fills = Vec::with_capacity(fill_count);
    for slot in 0..fill_count {
        let (kind, payload) = layer_header(r, index)?;
        if kind == LAYER_STROKE {
            return Err(format!(
                "map_set_shapes: fill {slot} in stack {index} is a stroke layer (kind \
                 {LAYER_STROKE})"
            ));
        }
        expect_payload(kind, payload, index)?;
        fills.push(parse_fill(r, kind, index)?);
    }

    let stroke_count = r.u8()? as usize;
    let mut strokes = Vec::with_capacity(stroke_count);
    for slot in 0..stroke_count {
        let (kind, payload) = layer_header(r, index)?;
        if kind != LAYER_STROKE {
            return Err(format!(
                "map_set_shapes: stroke {slot} in stack {index} is a fill layer (kind {kind})"
            ));
        }
        expect_payload(kind, payload, index)?;
        strokes.push(parse_stroke(r, slot, index)?);
    }

    Ok(StyleStack { fills, strokes })
}

/// A layer's kind byte and declared payload length, the kind checked against
/// what this version knows.
fn layer_header(r: &mut Reader, index: usize) -> Result<(u8, u16), String> {
    let kind = r.u8()?;
    if kind > LAYER_STROKE {
        return Err(format!(
            "map_set_shapes: unknown layer kind {kind} in stack {index}"
        ));
    }
    Ok((kind, r.u16()?))
}

fn expect_payload(kind: u8, payload: u16, index: usize) -> Result<(), String> {
    let want = match kind {
        LAYER_SOLID => SOLID_PAYLOAD_BYTES,
        LAYER_GRADIENT => GRADIENT_PAYLOAD_BYTES,
        _ => STROKE_PAYLOAD_BYTES,
    };
    if payload != want {
        return Err(format!(
            "map_set_shapes: layer kind {kind} in stack {index} declares payload_len {payload} \
             (expected {want})"
        ));
    }
    Ok(())
}

fn parse_fill(r: &mut Reader, kind: u8, index: usize) -> Result<Fill, String> {
    if kind == LAYER_SOLID {
        return Ok(Fill::Solid { rgba: r.rgba()? });
    }
    let edge = r.rgba()?;
    let interior = r.rgba()?;
    let curve = r.u8()?;
    let span = r.f32()?;
    let hue = r.u8()?;
    if curve > MAX_CURVE_ID {
        return Err(format!(
            "map_set_shapes: unknown gradient curve {curve} in stack {index}"
        ));
    }
    if hue > MAX_HUE_ID {
        return Err(format!(
            "map_set_shapes: unknown gradient hue direction {hue} in stack {index}"
        ));
    }
    if !span.is_finite() || span <= 0.0 || span > 1.0 {
        return Err(format!(
            "map_set_shapes: gradient span in stack {index} must be finite and in (0, 1] \
             (got {span})"
        ));
    }
    Ok(Fill::Gradient {
        edge,
        interior,
        curve: HullCurve::from_u8(curve),
        span: span_byte(span),
        hue: HullHueDirection::from_u8(hue),
    })
}

fn parse_stroke(r: &mut Reader, slot: usize, index: usize) -> Result<Stroke, String> {
    let unit = r.u8()?;
    let width = r.f32()?;
    let offset = r.f32()?;
    let rgba = r.rgba()?;
    let align = r.u8()?;

    if unit > LENGTH_UNIT_M {
        return Err(format!(
            "map_set_shapes: stroke {slot} width in stack {index} has unknown length unit {unit}"
        ));
    }
    if !width.is_finite() || width < 0.0 {
        return Err(format!(
            "map_set_shapes: stroke {slot} width in stack {index} must be finite and >= 0 \
             (got {width})"
        ));
    }
    if !offset.is_finite() || !(0.0..=1.0).contains(&offset) {
        return Err(format!(
            "map_set_shapes: stroke {slot} offset in stack {index} must be finite and in \
             [0, 1] (got {offset})"
        ));
    }
    Ok(Stroke {
        offset,
        width: if unit == LENGTH_UNIT_PX {
            Length::Px(width)
        } else {
            Length::M(width)
        },
        rgba,
        align: match align {
            0 => StrokeAlign::Inside,
            1 => StrokeAlign::Centre,
            2 => StrokeAlign::Outside,
            _ => {
                return Err(format!(
                    "map_set_shapes: stroke {slot} align in stack {index} must be 0 (inside), \
                     1 (centre), or 2 (outside) (got {align})"
                ));
            }
        },
    })
}

/// One shape: a ring in lng/lat degrees converted to world units, and the
/// dials the bake reads. Rules match the hull validator's: a ring inside the
/// point cap, convex from three points up, and a brush a bare point or
/// segment can actually paint with.
fn parse_shape(r: &mut Reader, index: usize, stack_count: usize) -> Result<Shape, String> {
    let point_count = r.u16()?;
    if point_count < 1 {
        return Err(format!(
            "map_set_shapes: point_count at shape {index} < 1 (got {point_count})"
        ));
    }
    if point_count > MAX_SHAPE_POINTS {
        return Err(format!(
            "map_set_shapes: point_count at shape {index} exceeds the {MAX_SHAPE_POINTS}-point \
             cap (got {point_count})"
        ));
    }

    let mut ring = Vec::with_capacity(point_count as usize);
    for point in 0..point_count as usize {
        let (lng, lat) = (r.f64()?, r.f64()?);
        if !lng.is_finite() || !lat.is_finite() {
            return Err(format!(
                "map_set_shapes: non-finite lng/lat at shape {index} point {point}"
            ));
        }
        if !(-LNG_MAX_DEG..=LNG_MAX_DEG).contains(&lng) {
            return Err(format!(
                "map_set_shapes: lng out of range at shape {index} point {point}: {lng}"
            ));
        }
        if !(-LAT_MAX_DEG..=LAT_MAX_DEG).contains(&lat) {
            return Err(format!(
                "map_set_shapes: lat out of range at shape {index} point {point}: {lat}"
            ));
        }
        ring.push([lng, lat]);
    }
    if ring.len() >= 3 && !is_convex(&ring) {
        return Err(format!(
            "map_set_shapes: ring at shape {index} is not convex"
        ));
    }

    let brush_unit = r.u8()?;
    let brush = r.f32()?;
    let align = r.u8()?;
    let fit = r.u8()?;
    let spread = r.f32()?;
    let style = r.u16()?;
    let opacity = r.f32()?;

    if brush_unit == LENGTH_UNIT_PX {
        return Err(format!(
            "map_set_shapes: brush at shape {index} is in pixels; the bake resolves brushes in \
             metres"
        ));
    }
    if brush_unit != LENGTH_UNIT_M {
        return Err(format!(
            "map_set_shapes: brush at shape {index} has unknown length unit {brush_unit}"
        ));
    }
    if !brush.is_finite() || brush < 0.0 {
        return Err(format!(
            "map_set_shapes: brush at shape {index} must be finite and >= 0 (got {brush})"
        ));
    }
    if ring.len() < 3 && brush <= 0.0 {
        return Err(format!(
            "map_set_shapes: brush at shape {index} must be > 0 (got {brush}) — a shape of {} \
             points has no area without one",
            ring.len()
        ));
    }
    if !spread.is_finite() || spread < 0.0 {
        return Err(format!(
            "map_set_shapes: spread at shape {index} must be finite and >= 0 (got {spread})"
        ));
    }
    if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
        return Err(format!(
            "map_set_shapes: opacity at shape {index} must be finite and in [0, 1] (got \
             {opacity})"
        ));
    }
    if style as usize >= stack_count {
        return Err(format!(
            "map_set_shapes: style_index at shape {index} is {style}, past the {stack_count} \
             stack{} in the buffer",
            if stack_count == 1 { "" } else { "s" }
        ));
    }

    let align = match align {
        0 => HullAlign::Inside,
        1 => HullAlign::Centre,
        2 => HullAlign::Outside,
        _ => {
            return Err(format!(
                "map_set_shapes: align at shape {index} must be 0 (inside), 1 (centre), or 2 \
                 (outside) (got {align})"
            ));
        }
    };
    let fit = match fit {
        0 => HullFit::Adjusting,
        1 => HullFit::Consistent,
        _ => {
            return Err(format!(
                "map_set_shapes: fit at shape {index} must be 0 (adjusting) or 1 (consistent) \
                 (got {fit})"
            ));
        }
    };

    let factor = ring_metre_factor(&ring);
    Ok(Shape {
        geometry: ShapeGeometry {
            ring: ring
                .into_iter()
                .map(|[lng, lat]| lng_lat_to_world(lng, lat).to_array())
                .collect(),
            brush: f64::from(brush) * factor,
            align,
            fit,
            spread: f64::from(spread),
        },
        style: u32::from(style),
        opacity,
    })
}

/// Replaces the engine's shape set wholesale from one flat little-endian
/// buffer, laid out as this module's doc comment describes. `len == 0` clears
/// the scene (any `bytes` pointer accepted). Any fault rejects the whole push
/// with `InvalidArgument`, leaving what is on screen untouched; the message
/// names the first fault found. Takes effect next frame.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by an init fn and
/// not yet passed to `map_destroy`. If `len > 0`, `bytes` must be non-null and
/// readable for `len` contiguous u8s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn map_set_shapes(
    engine: *mut MapEngine,
    bytes: *const u8,
    len: usize,
) -> i32 {
    crate::error::ffi_guard(|| {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return MapStatus::NullPointer.fail("map_set_shapes: null engine pointer");
        };

        if len == 0 {
            let stats = e.engine.set_shapes(&[], &[]);
            log_shape_push(e, &stats);
            return MapStatus::Ok as i32;
        }

        if bytes.is_null() {
            return MapStatus::InvalidArgument.fail("map_set_shapes: null bytes pointer");
        }

        // Safety: the caller contract in `# Safety` guarantees this is
        // readable for `len` contiguous bytes.
        let buffer = unsafe { std::slice::from_raw_parts(bytes, len) };
        let push = match parse_shapes(buffer) {
            Ok(push) => push,
            Err(msg) => return MapStatus::InvalidArgument.fail(&msg),
        };

        let stats = e.engine.set_shapes(&push.shapes, &push.stacks);
        log_shape_push(e, &stats);
        MapStatus::Ok as i32
    })
}

/// One push's cost and holdings as the perf sink's `shape_push` line.
/// `arrivals` counts the bakes this push queued; `build_total_us` /
/// `build_max_us` and `upload_bytes` cover what landed since the previous
/// line; `instances` is the set actually drawing, which may still be the
/// previous push's. `frame` names the frame it landed on without stepping
/// the counter — a record, not a render.
pub(crate) fn shape_push_line(frame: u64, s: &ShapePushStats) -> String {
    format!(
        r#"{{"metric":"shape_push","frame":{},"shapes":{},"arrivals":{},"build_total_us":{},"build_max_us":{},"upload_bytes":{},"atlas_regions":{},"atlas_content_texels":{},"atlas_slot_texels":{},"atlas_capacity_texels":{},"unplaced":{},"retained_shapes":{},"retained_grid_texels":{},"child_blocks":{},"arcs":{},"rows_baked":{},"row_bake_us":{},"rows_in_use":{},"unstyled":{},"strokes":{},"strokes_dropped":{},"fills_dropped":{},"instances":{},"clock":"rust_instant"}}"#,
        frame,
        s.shapes,
        s.arrivals,
        s.build_total.as_micros(),
        s.build_max.as_micros(),
        s.upload_bytes,
        s.atlas.regions,
        s.atlas.content_texels,
        s.atlas.slot_texels,
        s.atlas.capacity_texels,
        s.unplaced,
        s.retained.shapes,
        s.retained.grid_texels,
        s.child_blocks,
        s.arcs,
        s.rows_baked,
        s.row_bake.as_micros(),
        s.rows_in_use,
        s.unstyled,
        s.strokes,
        s.strokes_dropped,
        s.fills_dropped,
        s.instances,
    )
}

/// The `shape_push_dropped` warning line, or `None` on a push where every
/// cap held: a style that silently lost layers is worth its own line, and an
/// absent one means nothing was lost.
pub(crate) fn shape_push_dropped_line(frame: u64, s: &ShapePushStats) -> Option<String> {
    (s.fills_dropped > 0 || s.strokes_dropped > 0 || s.unstyled > 0).then(|| {
        format!(
            r#"{{"metric":"shape_push_dropped","frame":{},"fills_dropped":{},"strokes_dropped":{},"unstyled":{},"clock":"rust_instant"}}"#,
            frame, s.fills_dropped, s.strokes_dropped, s.unstyled,
        )
    })
}

/// The checked-in fixture buffer, for the crate's end-to-end perf-line test.
#[cfg(test)]
pub(crate) fn perf_test_buffer() -> Vec<u8> {
    include_str!("../tests/fixtures/shapes_v1.hex")
        .split_whitespace()
        .map(|byte| u8::from_str_radix(byte, 16).expect("fixture is hex bytes"))
        .collect()
}

/// Writes one push's perf lines, gated on `engine.perf_logging`.
fn log_shape_push(engine: &MapEngine, stats: &ShapePushStats) {
    if !engine.perf_logging {
        return;
    }
    let frame = engine.frame_counter;
    perf::perf_line(format_args!("{}", shape_push_line(frame, stats)));
    if let Some(line) = shape_push_dropped_line(frame, stats) {
        perf::perf_line(format_args!("{line}"));
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

    use map_core::camera::{lng_lat_to_world, world_units_per_metre};
    use map_core::render::{
        Fill, HullAlign, HullCurve, HullFit, HullHueDirection, Length, Stroke, StrokeAlign,
    };

    use super::*;

    use super::perf_test_buffer as fixture_bytes;

    /// Little-endian wire writer, the mirror of the parser under test.
    #[derive(Default)]
    struct Wire(Vec<u8>);

    impl Wire {
        fn u8(&mut self, v: u8) -> &mut Self {
            self.0.push(v);
            self
        }
        fn u16(&mut self, v: u16) -> &mut Self {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn u32(&mut self, v: u32) -> &mut Self {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn f32(&mut self, v: f32) -> &mut Self {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn f64(&mut self, v: f64) -> &mut Self {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn rgba(&mut self, rgba: [u8; 4]) -> &mut Self {
            self.0.extend_from_slice(&rgba);
            self
        }
        fn length(&mut self, unit: u8, value: f32) -> &mut Self {
            self.u8(unit).f32(value)
        }
        fn bytes(&mut self, bytes: &[u8]) -> &mut Self {
            self.0.extend_from_slice(bytes);
            self
        }
        fn take(&mut self) -> Vec<u8> {
            std::mem::take(&mut self.0)
        }
    }

    fn solid_layer(rgba: [u8; 4]) -> Vec<u8> {
        Wire::default()
            .u8(LAYER_SOLID)
            .u16(SOLID_PAYLOAD_BYTES)
            .rgba(rgba)
            .take()
    }

    fn gradient_layer(edge: [u8; 4], interior: [u8; 4], curve: u8, span: f32, hue: u8) -> Vec<u8> {
        Wire::default()
            .u8(LAYER_GRADIENT)
            .u16(GRADIENT_PAYLOAD_BYTES)
            .rgba(edge)
            .rgba(interior)
            .u8(curve)
            .f32(span)
            .u8(hue)
            .take()
    }

    fn stroke_layer(unit: u8, width: f32, offset: f32, rgba: [u8; 4], align: u8) -> Vec<u8> {
        Wire::default()
            .u8(LAYER_STROKE)
            .u16(STROKE_PAYLOAD_BYTES)
            .length(unit, width)
            .f32(offset)
            .rgba(rgba)
            .u8(align)
            .take()
    }

    fn stack_bytes(fills: &[Vec<u8>], strokes: &[Vec<u8>]) -> Vec<u8> {
        let mut wire = Wire::default();
        wire.u8(fills.len() as u8);
        for fill in fills {
            wire.bytes(fill);
        }
        wire.u8(strokes.len() as u8);
        for stroke in strokes {
            wire.bytes(stroke);
        }
        wire.take()
    }

    /// One shape's wire fields, defaulting to a valid triangle so a test
    /// overrides only the field it is about.
    #[derive(Clone)]
    struct WireShape {
        points: Vec<[f64; 2]>,
        brush_unit: u8,
        brush: f32,
        align: u8,
        fit: u8,
        spread: f32,
        style: u16,
        opacity: f32,
    }

    impl Default for WireShape {
        fn default() -> Self {
            Self {
                points: vec![[0.0, 51.5], [0.001, 51.5], [0.001, 51.501]],
                brush_unit: LENGTH_UNIT_M,
                brush: 8.0,
                align: 0,
                fit: 0,
                spread: 1.0,
                style: 0,
                opacity: 1.0,
            }
        }
    }

    impl WireShape {
        fn bytes(&self) -> Vec<u8> {
            let mut wire = Wire::default();
            wire.u16(self.points.len() as u16);
            for [lng, lat] in &self.points {
                wire.f64(*lng).f64(*lat);
            }
            wire.length(self.brush_unit, self.brush)
                .u8(self.align)
                .u8(self.fit)
                .f32(self.spread)
                .u16(self.style)
                .f32(self.opacity)
                .take()
        }
    }

    /// A whole push buffer: header, then the stacks, then the shapes.
    fn buffer(stacks: &[Vec<u8>], shapes: &[WireShape]) -> Vec<u8> {
        let mut wire = Wire::default();
        wire.u8(SHAPE_BUFFER_VERSION)
            .u32(stacks.len() as u32)
            .u32(shapes.len() as u32);
        for stack in stacks {
            wire.bytes(stack);
        }
        for shape in shapes {
            wire.bytes(&shape.bytes());
        }
        wire.take()
    }

    /// One solid-filled stack and one default triangle painting with it.
    fn plain_buffer() -> Vec<u8> {
        buffer(
            &[stack_bytes(&[solid_layer([255, 96, 32, 200])], &[])],
            &[WireShape::default()],
        )
    }

    fn reject(bytes: &[u8]) -> String {
        parse_shapes(bytes).expect_err("expected a rejection")
    }

    #[test]
    fn a_plain_buffer_parses() {
        let push = parse_shapes(&plain_buffer()).expect("valid");
        assert_eq!(push.stacks.len(), 1);
        assert_eq!(push.shapes.len(), 1);
    }

    #[test]
    fn an_unknown_version_is_rejected() {
        let mut bytes = plain_buffer();
        bytes[0] = SHAPE_BUFFER_VERSION + 1;
        assert_eq!(
            reject(&bytes),
            format!(
                "map_set_shapes: unsupported version {} (this build reads version {})",
                SHAPE_BUFFER_VERSION + 1,
                SHAPE_BUFFER_VERSION
            )
        );
    }

    #[test]
    fn counts_that_cannot_fit_in_the_buffer_are_rejected() {
        let mut bytes = plain_buffer();
        bytes[5..9].copy_from_slice(&9u32.to_le_bytes());
        let len = bytes.len();
        assert_eq!(
            reject(&bytes),
            format!("map_set_shapes: {len} bytes cannot hold stack_count 1 and shape_count 9")
        );
    }

    #[test]
    fn a_record_running_past_the_end_is_rejected() {
        // A stack promising one solid fill, its colour cut in half.
        let mut wire = Wire::default();
        let bytes = wire
            .u8(SHAPE_BUFFER_VERSION)
            .u32(1)
            .u32(0)
            .u8(1)
            .u8(LAYER_SOLID)
            .u16(SOLID_PAYLOAD_BYTES)
            .u8(1)
            .u8(2)
            .take();
        assert_eq!(
            reject(&bytes),
            "map_set_shapes: buffer ends early — 4 bytes wanted at offset 13, buffer holds 15"
        );
    }

    #[test]
    fn trailing_bytes_are_rejected() {
        let mut bytes = plain_buffer();
        bytes.extend_from_slice(&[0, 0, 0]);
        assert_eq!(
            reject(&bytes),
            "map_set_shapes: 3 trailing bytes after the last shape"
        );
    }

    #[test]
    fn an_unknown_layer_kind_is_rejected() {
        let mut layer = solid_layer([1, 2, 3, 4]);
        layer[0] = 7;
        let bytes = buffer(&[stack_bytes(&[layer], &[])], &[]);
        assert_eq!(
            reject(&bytes),
            "map_set_shapes: unknown layer kind 7 in stack 0"
        );
    }

    #[test]
    fn a_payload_length_that_disagrees_with_the_kind_is_rejected() {
        let mut layer = solid_layer([1, 2, 3, 4]);
        layer[1..3].copy_from_slice(&5u16.to_le_bytes());
        let bytes = buffer(&[stack_bytes(&[layer], &[])], &[]);
        assert_eq!(
            reject(&bytes),
            format!(
                "map_set_shapes: layer kind {LAYER_SOLID} in stack 0 declares payload_len 5 \
                 (expected {SOLID_PAYLOAD_BYTES})"
            )
        );
    }

    #[test]
    fn a_stroke_in_a_fill_slot_is_rejected() {
        let stroke = stroke_layer(LENGTH_UNIT_PX, 2.0, 0.0, [1, 1, 1, 255], 1);
        let bytes = buffer(&[stack_bytes(&[stroke], &[])], &[]);
        assert_eq!(
            reject(&bytes),
            format!("map_set_shapes: fill 0 in stack 0 is a stroke layer (kind {LAYER_STROKE})")
        );
    }

    #[test]
    fn a_fill_in_a_stroke_slot_is_rejected() {
        let fill = solid_layer([1, 2, 3, 4]);
        let bytes = buffer(&[stack_bytes(&[], &[fill])], &[]);
        assert_eq!(
            reject(&bytes),
            format!("map_set_shapes: stroke 0 in stack 0 is a fill layer (kind {LAYER_SOLID})")
        );
    }

    #[test]
    fn an_unknown_gradient_curve_is_rejected() {
        let layer = gradient_layer([1, 2, 3, 4], [5, 6, 7, 8], MAX_CURVE_ID + 1, 1.0, 0);
        let bytes = buffer(&[stack_bytes(&[layer], &[])], &[]);
        assert_eq!(
            reject(&bytes),
            format!(
                "map_set_shapes: unknown gradient curve {} in stack 0",
                MAX_CURVE_ID + 1
            )
        );
    }

    #[test]
    fn an_unknown_hue_direction_is_rejected() {
        let layer = gradient_layer([1, 2, 3, 4], [5, 6, 7, 8], 0, 1.0, MAX_HUE_ID + 1);
        let bytes = buffer(&[stack_bytes(&[layer], &[])], &[]);
        assert_eq!(
            reject(&bytes),
            format!(
                "map_set_shapes: unknown gradient hue direction {} in stack 0",
                MAX_HUE_ID + 1
            )
        );
    }

    #[test]
    fn a_gradient_span_outside_zero_to_one_is_rejected() {
        for span in [0.0f32, 1.5, f32::NAN] {
            let layer = gradient_layer([1, 2, 3, 4], [5, 6, 7, 8], 0, span, 0);
            let bytes = buffer(&[stack_bytes(&[layer], &[])], &[]);
            assert_eq!(
                reject(&bytes),
                format!(
                    "map_set_shapes: gradient span in stack 0 must be finite and in (0, 1] \
                     (got {span})"
                )
            );
        }
    }

    #[test]
    fn a_stroke_offset_outside_zero_to_one_is_rejected() {
        let layer = stroke_layer(LENGTH_UNIT_PX, 2.0, 1.5, [1, 1, 1, 255], 1);
        let bytes = buffer(&[stack_bytes(&[], &[layer])], &[]);
        assert_eq!(
            reject(&bytes),
            "map_set_shapes: stroke 0 offset in stack 0 must be finite and in [0, 1] (got 1.5)"
        );
    }

    #[test]
    fn a_negative_stroke_width_is_rejected() {
        let layer = stroke_layer(LENGTH_UNIT_M, -1.0, 0.0, [1, 1, 1, 255], 1);
        let bytes = buffer(&[stack_bytes(&[], &[layer])], &[]);
        assert_eq!(
            reject(&bytes),
            "map_set_shapes: stroke 0 width in stack 0 must be finite and >= 0 (got -1)"
        );
    }

    #[test]
    fn an_unknown_length_unit_is_rejected() {
        let layer = stroke_layer(9, 1.0, 0.0, [1, 1, 1, 255], 1);
        let bytes = buffer(&[stack_bytes(&[], &[layer])], &[]);
        assert_eq!(
            reject(&bytes),
            "map_set_shapes: stroke 0 width in stack 0 has unknown length unit 9"
        );
    }

    #[test]
    fn an_unknown_stroke_align_is_rejected() {
        let layer = stroke_layer(LENGTH_UNIT_PX, 1.0, 0.0, [1, 1, 1, 255], 3);
        let bytes = buffer(&[stack_bytes(&[], &[layer])], &[]);
        assert_eq!(
            reject(&bytes),
            "map_set_shapes: stroke 0 align in stack 0 must be 0 (inside), 1 (centre), or 2 \
             (outside) (got 3)"
        );
    }

    #[test]
    fn a_zero_point_shape_is_rejected() {
        let shape = WireShape {
            points: Vec::new(),
            ..Default::default()
        };
        assert_eq!(
            reject(&buffer(&[stack_bytes(&[], &[])], &[shape])),
            "map_set_shapes: point_count at shape 0 < 1 (got 0)"
        );
    }

    #[test]
    fn a_shape_past_the_point_cap_is_rejected() {
        let over = MAX_SHAPE_POINTS + 1;
        let shape = WireShape {
            points: (0..over).map(|i| [f64::from(i) * 1e-4, 51.5]).collect(),
            ..Default::default()
        };
        assert_eq!(
            reject(&buffer(&[stack_bytes(&[], &[])], &[shape])),
            format!(
                "map_set_shapes: point_count at shape 0 exceeds the {MAX_SHAPE_POINTS}-point \
                 cap (got {over})"
            )
        );
    }

    #[test]
    fn a_non_finite_point_is_rejected() {
        let shape = WireShape {
            points: vec![[0.0, 51.5], [f64::NAN, 51.5], [0.001, 51.501]],
            ..Default::default()
        };
        assert_eq!(
            reject(&buffer(&[stack_bytes(&[], &[])], &[shape])),
            "map_set_shapes: non-finite lng/lat at shape 0 point 1"
        );
    }

    #[test]
    fn an_out_of_range_point_is_rejected() {
        let lng = WireShape {
            points: vec![[181.0, 51.5], [0.001, 51.5], [0.001, 51.501]],
            ..Default::default()
        };
        assert_eq!(
            reject(&buffer(&[stack_bytes(&[], &[])], &[lng])),
            "map_set_shapes: lng out of range at shape 0 point 0: 181"
        );

        let lat = WireShape {
            points: vec![[0.0, 90.0], [0.001, 51.5], [0.001, 51.501]],
            ..Default::default()
        };
        assert_eq!(
            reject(&buffer(&[stack_bytes(&[], &[])], &[lat])),
            "map_set_shapes: lat out of range at shape 0 point 0: 90"
        );
    }

    #[test]
    fn a_non_convex_ring_is_rejected() {
        let shape = WireShape {
            points: vec![
                [0.0, 51.5],
                [0.002, 51.5],
                [0.001, 51.5005],
                [0.002, 51.502],
                [0.0, 51.502],
            ],
            ..Default::default()
        };
        assert_eq!(
            reject(&buffer(&[stack_bytes(&[], &[])], &[shape])),
            "map_set_shapes: ring at shape 0 is not convex"
        );
    }

    #[test]
    fn a_pixel_brush_is_rejected() {
        let shape = WireShape {
            brush_unit: LENGTH_UNIT_PX,
            ..Default::default()
        };
        assert_eq!(
            reject(&buffer(&[stack_bytes(&[], &[])], &[shape])),
            "map_set_shapes: brush at shape 0 is in pixels; the bake resolves brushes in metres"
        );
    }

    #[test]
    fn a_negative_brush_is_rejected() {
        let shape = WireShape {
            brush: -1.0,
            ..Default::default()
        };
        assert_eq!(
            reject(&buffer(&[stack_bytes(&[], &[])], &[shape])),
            "map_set_shapes: brush at shape 0 must be finite and >= 0 (got -1)"
        );
    }

    #[test]
    fn a_brushless_capsule_is_rejected() {
        let shape = WireShape {
            points: vec![[0.0, 51.5], [0.001, 51.5]],
            brush: 0.0,
            ..Default::default()
        };
        assert_eq!(
            reject(&buffer(&[stack_bytes(&[], &[])], &[shape])),
            "map_set_shapes: brush at shape 0 must be > 0 (got 0) — a shape of 2 points has no \
             area without one"
        );
    }

    #[test]
    fn an_unknown_shape_align_or_fit_is_rejected() {
        let align = WireShape {
            align: 3,
            ..Default::default()
        };
        assert_eq!(
            reject(&buffer(&[stack_bytes(&[], &[])], &[align])),
            "map_set_shapes: align at shape 0 must be 0 (inside), 1 (centre), or 2 (outside) \
             (got 3)"
        );

        let fit = WireShape {
            fit: 2,
            ..Default::default()
        };
        assert_eq!(
            reject(&buffer(&[stack_bytes(&[], &[])], &[fit])),
            "map_set_shapes: fit at shape 0 must be 0 (adjusting) or 1 (consistent) (got 2)"
        );
    }

    #[test]
    fn a_negative_spread_is_rejected() {
        let shape = WireShape {
            spread: -0.5,
            ..Default::default()
        };
        assert_eq!(
            reject(&buffer(&[stack_bytes(&[], &[])], &[shape])),
            "map_set_shapes: spread at shape 0 must be finite and >= 0 (got -0.5)"
        );
    }

    #[test]
    fn an_opacity_outside_zero_to_one_is_rejected() {
        let shape = WireShape {
            opacity: 1.5,
            ..Default::default()
        };
        assert_eq!(
            reject(&buffer(&[stack_bytes(&[], &[])], &[shape])),
            "map_set_shapes: opacity at shape 0 must be finite and in [0, 1] (got 1.5)"
        );
    }

    #[test]
    fn a_style_index_past_the_stacks_is_rejected() {
        let shape = WireShape {
            style: 1,
            ..Default::default()
        };
        let bytes = buffer(&[stack_bytes(&[], &[])], &[shape]);
        assert_eq!(
            reject(&bytes),
            "map_set_shapes: style_index at shape 0 is 1, past the 1 stack in the buffer"
        );
    }

    #[test]
    fn the_fixture_is_the_scene_its_doc_describes() {
        let push = parse_shapes(&fixture_bytes()).expect("the fixture is valid");

        assert_eq!(push.stacks.len(), 2);
        assert_eq!(
            push.stacks[0].fills,
            vec![Fill::Solid {
                rgba: [255, 96, 32, 200]
            }]
        );
        assert!(push.stacks[0].strokes.is_empty());
        assert_eq!(
            push.stacks[1].fills,
            vec![Fill::Gradient {
                edge: [16, 32, 64, 255],
                interior: [200, 220, 255, 0],
                curve: HullCurve::Smoothstep,
                span: span_byte(0.5),
                hue: HullHueDirection::Anticlockwise,
            }]
        );
        assert_eq!(
            push.stacks[1].strokes,
            vec![
                Stroke {
                    offset: 0.0,
                    width: Length::Px(2.0),
                    rgba: [255, 255, 255, 255],
                    align: StrokeAlign::Centre,
                },
                Stroke {
                    offset: 0.25,
                    width: Length::M(12.0),
                    rgba: [0, 0, 0, 128],
                    align: StrokeAlign::Inside,
                },
            ]
        );

        assert_eq!(push.shapes.len(), 3);
        let counts: Vec<usize> = push
            .shapes
            .iter()
            .map(|shape| shape.geometry.ring.len())
            .collect();
        assert_eq!(counts, vec![3, 2, 1], "triangle, capsule, circle");
        assert_eq!(
            push.shapes.iter().map(|s| s.style).collect::<Vec<_>>(),
            vec![0, 1, 1]
        );
        assert_eq!(
            push.shapes.iter().map(|s| s.opacity).collect::<Vec<_>>(),
            vec![1.0, 0.75, 0.5]
        );
        assert_eq!(push.shapes[1].geometry.align, HullAlign::Centre);
        assert_eq!(push.shapes[1].geometry.fit, HullFit::Consistent);
        assert_eq!(push.shapes[1].geometry.spread, 1.25);
        assert_eq!(push.shapes[2].geometry.align, HullAlign::Outside);

        // The circle's single point converts at its own latitude.
        let centre = [0.004, 51.502];
        assert_eq!(
            push.shapes[2].geometry.ring[0],
            lng_lat_to_world(centre[0], centre[1]).to_array()
        );
        assert_eq!(
            push.shapes[2].geometry.brush,
            30.0 * world_units_per_metre(centre[1])
        );
    }

    /// The scene `tests/fixtures/shapes_v1.md` describes, in wire terms.
    fn fixture_scene() -> (Vec<Vec<u8>>, Vec<WireShape>) {
        let stacks = vec![
            stack_bytes(&[solid_layer([255, 96, 32, 200])], &[]),
            stack_bytes(
                &[gradient_layer(
                    [16, 32, 64, 255],
                    [200, 220, 255, 0],
                    2,
                    0.5,
                    1,
                )],
                &[
                    stroke_layer(LENGTH_UNIT_PX, 2.0, 0.0, [255, 255, 255, 255], 1),
                    stroke_layer(LENGTH_UNIT_M, 12.0, 0.25, [0, 0, 0, 128], 0),
                ],
            ),
        ];
        let shapes = vec![
            WireShape::default(),
            WireShape {
                points: vec![[0.002, 51.5], [0.003, 51.5]],
                brush: 20.0,
                align: 1,
                fit: 1,
                spread: 1.25,
                style: 1,
                opacity: 0.75,
                ..Default::default()
            },
            WireShape {
                points: vec![[0.004, 51.502]],
                brush: 30.0,
                align: 2,
                style: 1,
                opacity: 0.5,
                ..Default::default()
            },
        ];
        (stacks, shapes)
    }

    #[test]
    fn the_fixture_file_is_the_bytes_the_layout_describes() {
        let (stacks, shapes) = fixture_scene();
        assert_eq!(buffer(&stacks, &shapes), fixture_bytes());
    }

    fn test_engine() -> MapEngine {
        crate::test_engine(
            map_core::camera::Pose {
                centre: glam::DVec2::new(0.5, 0.5),
                zoom: 10.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            map_core::camera::Viewport::new(400.0, 800.0),
        )
    }

    fn last_error() -> String {
        unsafe {
            CStr::from_ptr(crate::error::map_last_error())
                .to_str()
                .unwrap()
                .to_owned()
        }
    }

    #[test]
    fn set_shapes_null_engine_fails() {
        let status = unsafe { map_set_shapes(std::ptr::null_mut(), std::ptr::null(), 0) };
        assert_eq!(status, MapStatus::NullPointer as i32);
        assert_eq!(last_error(), "map_set_shapes: null engine pointer");
    }

    #[test]
    fn set_shapes_null_buffer_fails() {
        let mut e = test_engine();
        let status = unsafe { map_set_shapes(&mut e, std::ptr::null(), 9) };
        assert_eq!(status, MapStatus::InvalidArgument as i32);
        assert_eq!(last_error(), "map_set_shapes: null bytes pointer");
    }

    #[test]
    fn a_rejected_push_leaves_the_previous_scene_standing() {
        let mut e = test_engine();
        let good = fixture_bytes();
        let status = unsafe { map_set_shapes(&mut e, good.as_ptr(), good.len()) };
        assert_eq!(status, MapStatus::Ok as i32);
        let (shapes, stacks) = e.engine.shapes();
        let (before_shapes, before_stacks) = (shapes.to_vec(), stacks.to_vec());

        let mut bad = good.clone();
        bad[0] = SHAPE_BUFFER_VERSION + 1;
        let status = unsafe { map_set_shapes(&mut e, bad.as_ptr(), bad.len()) };
        assert_eq!(status, MapStatus::InvalidArgument as i32);
        let (shapes, stacks) = e.engine.shapes();
        assert_eq!(shapes, before_shapes.as_slice());
        assert_eq!(stacks, before_stacks.as_slice());
    }

    #[test]
    fn a_zero_length_call_clears_the_scene() {
        let mut e = test_engine();
        let good = fixture_bytes();
        unsafe { map_set_shapes(&mut e, good.as_ptr(), good.len()) };
        let status = unsafe { map_set_shapes(&mut e, std::ptr::null(), 0) };
        assert_eq!(status, MapStatus::Ok as i32);
        assert!(e.engine.shapes().0.is_empty());
    }

    #[test]
    fn the_push_line_carries_every_stat_field() {
        let stats = map_core::render::ShapePushStats {
            shapes: 3,
            ..Default::default()
        };
        let line = shape_push_line(7, &stats);
        for key in [
            "shapes",
            "arrivals",
            "build_total_us",
            "build_max_us",
            "upload_bytes",
            "atlas_regions",
            "atlas_content_texels",
            "atlas_slot_texels",
            "atlas_capacity_texels",
            "unplaced",
            "retained_shapes",
            "retained_grid_texels",
            "child_blocks",
            "arcs",
            "rows_baked",
            "row_bake_us",
            "rows_in_use",
            "unstyled",
            "strokes",
            "strokes_dropped",
            "fills_dropped",
            "instances",
        ] {
            assert!(
                line.contains(&format!(r#""{key}":"#)),
                "{key} missing: {line}"
            );
        }
        assert!(line.starts_with(r#"{"metric":"shape_push","frame":7,"#));
        assert!(line.ends_with(r#""clock":"rust_instant"}"#));
    }

    #[test]
    fn the_dropped_line_appears_only_when_a_cap_bit() {
        let quiet = map_core::render::ShapePushStats {
            shapes: 2,
            ..Default::default()
        };
        assert_eq!(shape_push_dropped_line(1, &quiet), None);

        let dropped = map_core::render::ShapePushStats {
            fills_dropped: 2,
            strokes_dropped: 1,
            unstyled: 4,
            ..Default::default()
        };
        assert_eq!(
            shape_push_dropped_line(1, &dropped).unwrap(),
            r#"{"metric":"shape_push_dropped","frame":1,"fills_dropped":2,"strokes_dropped":1,"unstyled":4,"clock":"rust_instant"}"#
        );
    }
}
