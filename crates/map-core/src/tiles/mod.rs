//! Tile ids and world-rect conversion at the renderer's single fixed zoom, the
//! camera's visible-coverage resident-tile computation, and turning one tile's
//! raw MVT bytes into a styled, tessellated `TileMesh`.

mod decode;
mod id;
mod load;
mod mesh;
mod resident;
mod style;
mod tessellate;
mod worker_pool;

pub use id::{Rect, TILE_Z, TileId};
pub use load::{DiskTileSource, TileSource};
pub use mesh::{FillMesh, FillVertex, LineMesh, LineVertex, TileMesh};
pub use resident::resident_set;
pub use style::{LINE_DRAW_ORDER, LineClass, WidthStop, colors, width_px};
