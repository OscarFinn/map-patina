//! Tile ids and world-rect conversion across zoom levels, the camera's
//! visible-coverage resident-tile computation, and turning one tile's raw MVT
//! bytes into a styled, tessellated `TileMesh`.

mod decode;
mod http_source;
mod id;
mod load;
mod mesh;
mod resident;
mod style;
mod tessellate;
mod worker_pool;

pub use http_source::HttpTileSource;
pub use id::{Rect, TILE_Z, TileId};
pub use load::{DiskTileSource, LoadOutcome, TileSource};
pub use mesh::{FillMesh, FillVertex, LineMesh, LineVertex, TileMesh};
#[cfg(test)]
pub(crate) use resident::RESIDENT_SET_CAP;
pub use resident::resident_set;
pub(crate) use resident::{LOD_BIAS, effective_zoom};
pub use style::{LINE_DRAW_ORDER, LineClass, Paint, Stratum, WidthStop, colors, width_px};
