//! Tile ids and world-rect conversion at the renderer's single fixed zoom, plus
//! the camera's visible-coverage resident-tile computation.

mod id;
mod resident;

pub use id::{Rect, TILE_Z, TileId};
pub use resident::resident_set;
