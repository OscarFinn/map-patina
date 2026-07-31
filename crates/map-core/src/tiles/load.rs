//! Synchronous tile loading: disk read (gzip-aware) -> decode -> tessellate.
//! `TileSource` is the seam a later network fetch source replaces without any
//! caller-side rework.

use std::path::PathBuf;

use super::decode;
use super::id::{TILE_Z, TileId};
use super::mesh::TileMesh;
use super::tessellate::tessellate_tile;

/// Produces a tile's mesh on demand. Implementations may fail (missing file,
/// corrupt data, network error, ...) — failure is reported as `None`, never a
/// panic, so a bad tile never takes down the resident set around it.
pub trait TileSource {
    fn load(&self, tile: TileId) -> Option<TileMesh>;
}

/// Reads gzip-compressed MVT tiles from a `<dir>/<z>/<x>_<y>.pbf` layout on disk.
pub struct DiskTileSource {
    pub dir: PathBuf,
}

impl DiskTileSource {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        DiskTileSource { dir: dir.into() }
    }

    fn tile_path(&self, tile: TileId) -> PathBuf {
        self.dir
            .join(TILE_Z.to_string())
            .join(format!("{}_{}.pbf", tile.x, tile.y))
    }
}

impl TileSource for DiskTileSource {
    fn load(&self, tile: TileId) -> Option<TileMesh> {
        let path = self.tile_path(tile);
        let bytes = std::fs::read(&path)
            .inspect_err(|e| log_load_failure(tile, &path, e))
            .ok()?;
        let reader = decode::decode(&bytes)
            .inspect_err(|e| log_load_failure(tile, &path, e))
            .ok()?;
        Some(tessellate_tile(&reader, tile))
    }
}

/// One log line per failed tile load/decode, so a bad tile is visible in the log
/// rather than a silent void where it should have rendered. Stays a single line
/// per tile in practice (not a flood) because the render loop's tile cache
/// tombstones a tile the first time `load` returns `None` for it and never
/// calls `load` for that tile again — see `render::tile_cache`'s doc.
fn log_load_failure(tile: TileId, path: &std::path::Path, error: impl std::fmt::Display) {
    log::warn!("tile {tile:?} at {path:?} failed to load: {error}");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unique scratch directory under the system temp dir for one test, so
    /// parallel test runs never collide on the same files.
    fn scratch_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "map-core-tile-load-test-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(dir.join(TILE_Z.to_string())).unwrap();
        dir
    }

    #[test]
    fn missing_file_is_none_not_a_panic() {
        let dir = scratch_dir("missing");
        let source = DiskTileSource::new(dir);
        assert!(source.load(TileId::new(1, 1)).is_none());
    }

    #[test]
    fn corrupt_file_is_none_not_a_panic() {
        let dir = scratch_dir("corrupt");
        let tile = TileId::new(2, 2);
        let source = DiskTileSource::new(&dir);
        std::fs::write(source.tile_path(tile), b"not a gzip stream").unwrap();
        assert!(source.load(tile).is_none());
    }
}
