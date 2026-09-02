//! What a caller pushes at the shape path: a geometry the bake understands,
//! and a stack of fills and strokes describing how it is painted. Fills bake
//! into a style row, strokes stay live records the shader walks per pixel.
//! Positions inside a style are fractions of the shape's own depth, so one
//! stack reads the same on a large shape and a small one.

use super::ramp::{HullCurve, HullHueDirection};
use super::shape_outline::HullFit;

/// Where a shape's brush runs against its data ring. The offset is always the
/// brush's own radius — there is no separate trace length on this dial:
/// `Inside` puts the ink's outer edge on the ring (the default look),
/// `Centre` straddles it, `Outside` puts the ink's inner edge on it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HullAlign {
    #[default]
    Inside,
    Centre,
    Outside,
}

/// A length a style asks for: screen pixels, resolved against the camera at
/// draw time, or ground metres, resolved against the reference latitude.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Length {
    Px(f32),
    M(f32),
}

/// Where a stroke's band sits about its centre line: entirely deeper than
/// it, straddling it, or entirely shallower.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StrokeAlign {
    Inside,
    #[default]
    Centre,
    Outside,
}

/// One live stroke: a band `width` wide about the depth fraction `offset`
/// (0 the rim, 1 the deepest point), in sRGB bytes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stroke {
    pub offset: f32,
    pub width: Length,
    pub rgba: [u8; 4],
    pub align: StrokeAlign,
}

/// One baked layer of a style: a flat colour, or a rim-inward gradient
/// between two endpoints interpolated in OKLCH.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fill {
    Solid {
        rgba: [u8; 4],
    },
    Gradient {
        edge: [u8; 4],
        interior: [u8; 4],
        curve: HullCurve,
        span: u8,
        hue: HullHueDirection,
    },
}

/// One style: fills composited bottom to top into a single row, then strokes
/// drawn over them in list order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StyleStack {
    pub fills: Vec<Fill>,
    pub strokes: Vec<Stroke>,
}

/// A shape's boundary and the dials that turn it into ink. These are the only
/// inputs the distance bake reads, so two shapes agreeing here share one bake.
/// `ring.len()` (K) selects the primitive: K = 1 a circle, K = 2 a capsule,
/// K >= 3 a rounded convex polygon (FFI-validated convex).
#[derive(Clone, Debug, PartialEq)]
pub struct ShapeGeometry {
    pub ring: Vec<[f64; 2]>,
    /// The brush's own radius, world units.
    pub brush: f64,
    /// Where the brush's line runs against the ring.
    pub align: HullAlign,
    /// How the brush sizes itself along the line.
    pub fit: HullFit,
    /// Multiplier on the brush: excess rides flat, under 1.0 eats in.
    pub spread: f64,
}

/// One pushed shape: its geometry, the stack it paints with, and a master
/// opacity that fades it without touching anything baked.
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    pub geometry: ShapeGeometry,
    pub style: u32,
    pub opacity: f32,
}
