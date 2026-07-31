//! Non-blocking tile loading: disk read (gzip-aware) -> decode -> tessellate,
//! off the render thread. `TileSource` is the seam a later network fetch
//! source replaces without any caller-side rework.

use std::path::{Path, PathBuf};

use super::decode;
use super::id::{TILE_Z, TileId};
use super::mesh::TileMesh;
use super::tessellate::tessellate_tile;
use super::worker_pool::WorkerPool;

/// Requests a tile's mesh and, later, delivers it. Implementations may fail
/// (missing file, corrupt data, network error, ...) — failure is reported as
/// `None` in the delivered pair, never a panic, so a bad tile never takes down
/// the resident set around it. `request` never blocks: the actual load runs
/// off the render thread, and its result surfaces via `drain_completed`.
pub trait TileSource {
    /// Starts loading `tile`. Fire-and-forget — does not itself guarantee
    /// delivery arrives on any particular future frame, only that it will
    /// arrive via `drain_completed` once the load finishes.
    fn request(&self, tile: TileId);

    /// Every load that has finished since the last call, in delivery order.
    /// Never blocks: an empty `Vec` means nothing has finished yet.
    fn drain_completed(&self) -> Vec<(TileId, Option<TileMesh>)>;
}

/// Worker threads a `DiskTileSource` decodes/tessellates on. Plain
/// `std::thread`, no async runtime: file I/O + gunzip + protobuf decode +
/// lyon tessellation are all synchronous work that just needs to happen
/// somewhere other than the render thread.
const WORKER_THREAD_COUNT: usize = 3;

/// Reads gzip-compressed MVT tiles from a `<dir>/<z>/<x>_<y>.pbf` layout on
/// disk, decoding and tessellating on a `WorkerPool` rather than the caller's
/// thread.
pub struct DiskTileSource {
    pub dir: PathBuf,
    pool: WorkerPool,
}

impl DiskTileSource {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        let dir = dir.into();
        let job_dir = dir.clone();
        let pool = WorkerPool::new(WORKER_THREAD_COUNT, move |tile| {
            load_from_disk(&job_dir, tile)
        });
        DiskTileSource { dir, pool }
    }

    pub fn tile_path(&self, tile: TileId) -> PathBuf {
        tile_path(&self.dir, tile)
    }
}

impl TileSource for DiskTileSource {
    fn request(&self, tile: TileId) {
        self.pool.request(tile);
    }

    fn drain_completed(&self) -> Vec<(TileId, Option<TileMesh>)> {
        self.pool.drain_completed()
    }
}

fn tile_path(dir: &Path, tile: TileId) -> PathBuf {
    dir.join(TILE_Z.to_string())
        .join(format!("{}_{}.pbf", tile.x, tile.y))
}

/// One tile's full load, run on a worker thread: file read, gunzip + protobuf
/// decode, then lyon tessellation.
fn load_from_disk(dir: &Path, tile: TileId) -> Option<TileMesh> {
    let path = tile_path(dir, tile);
    let bytes = std::fs::read(&path)
        .inspect_err(|e| log_load_failure(tile, &path, e))
        .ok()?;
    let reader = decode::decode(&bytes)
        .inspect_err(|e| log_load_failure(tile, &path, e))
        .ok()?;
    Some(tessellate_tile(&reader, tile))
}

/// One log line per failed tile load/decode, so a bad tile is visible in the
/// log rather than a silent void where it should have rendered. Logged here,
/// on the worker thread that hit the failure, since that's where the specific
/// I/O/decode error lives — the completion channel carries only
/// `Option<TileMesh>` back to the render thread, no error detail.
/// Stays a single line per tile in practice (not a flood) because the render
/// loop's tile cache tombstones a tile on its first `None` delivery and never
/// requests it again — see `render::tile_cache`'s doc.
fn log_load_failure(tile: TileId, path: &Path, error: impl std::fmt::Display) {
    log::warn!("tile {tile:?} at {path:?} failed to load: {error}");
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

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

    /// Polls `source` until `tile` delivers or `timeout` elapses. Real worker
    /// threads underneath, so a bounded poll — not a fixed sleep — is the
    /// correct way to wait; used only by tests exercising the real pool.
    fn wait_for(source: &DiskTileSource, tile: TileId, timeout: Duration) -> Option<TileMesh> {
        let deadline = Instant::now() + timeout;
        loop {
            for (id, mesh) in source.drain_completed() {
                if id == tile {
                    return mesh;
                }
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {tile:?} to deliver"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn missing_file_is_none_not_a_panic() {
        let dir = scratch_dir("missing");
        let source = DiskTileSource::new(dir);
        let tile = TileId::new(1, 1);
        source.request(tile);
        assert!(wait_for(&source, tile, Duration::from_secs(5)).is_none());
    }

    #[test]
    fn corrupt_file_is_none_not_a_panic() {
        let dir = scratch_dir("corrupt");
        let tile = TileId::new(2, 2);
        let source = DiskTileSource::new(&dir);
        std::fs::write(source.tile_path(tile), b"not a gzip stream").unwrap();
        source.request(tile);
        assert!(wait_for(&source, tile, Duration::from_secs(5)).is_none());
    }
}
