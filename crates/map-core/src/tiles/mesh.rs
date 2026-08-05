//! Tile mesh output types: separate fill and line vertex kinds, since line width
//! is applied per frame rather than baked at tessellation time (see `style`).

/// Fill vertex: tile-local position + palette row. Tile-local means relative to
/// the tile's own north-west corner, in the same normalized-mercator world units
/// `crate::tiles::id::Rect` uses — placement is a per-tile f64 translation applied
/// at render time, not baked here.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FillVertex {
    pub pos: [f32; 2],
    /// `style::Paint` discriminant: this vertex's palette row
    pub paint: u32,
}

/// A tile's fill geometry (ground/water/parks/buildings), ready for a vertex/index
/// buffer. Draw order is baked into vertex order: earlier vertices/indices are
/// drawn first, per `style::FILL_DRAW_ORDER`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FillMesh {
    pub vertices: Vec<FillVertex>,
    pub indices: Vec<u32>,
}

/// Line vertex: sits ON the road centreline, not offset by any width. `normal` is
/// the unit sideways extrusion direction; the actual on-screen width is applied
/// in the vertex shader as `normal * half_width_px / scale`, evaluated per frame
/// from `style::width_px(class, zoom)` — see the module doc on why width
/// isn't baked here.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LineVertex {
    pub pos: [f32; 2],
    pub normal: [f32; 2],
    /// `style::Paint` discriminant: palette row, and — line rows 0-10
    /// coinciding with `LineClass` by construction — the width-curve index.
    pub paint: u32,
}

/// A tile's line geometry (roads, rail), ready for a vertex/index buffer. Draw
/// order is baked into vertex order, per `style::LINE_DRAW_ORDER`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LineMesh {
    pub vertices: Vec<LineVertex>,
    pub indices: Vec<u32>,
}

/// One tile's full tessellated geometry: fills drawn first, then lines, matching
/// the product draw order (land/water/parks/buildings under roads).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TileMesh {
    pub fill: FillMesh,
    pub line: LineMesh,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_vertex_layout_is_pinned() {
        assert_eq!(
            size_of::<FillVertex>(),
            12,
            "pos: [f32;2] (8B) + paint: u32 (4B)"
        );
        assert_eq!(std::mem::offset_of!(FillVertex, pos), 0);
        assert_eq!(std::mem::offset_of!(FillVertex, paint), 8);
    }

    #[test]
    fn line_vertex_layout_is_pinned() {
        assert_eq!(
            size_of::<LineVertex>(),
            20,
            "pos: [f32;2] (8B) + normal: [f32;2] (8B) + paint: u32 (4B)"
        );
        assert_eq!(std::mem::offset_of!(LineVertex, pos), 0);
        assert_eq!(std::mem::offset_of!(LineVertex, normal), 8);
        assert_eq!(std::mem::offset_of!(LineVertex, paint), 16);
    }
}
