//! Non-blocking tile loading: disk read (gzip-aware) -> decode -> tessellate,
//! off the render thread.

use std::path::{Path, PathBuf};

use super::decode;
use super::id::{TILE_Z, TileId};
use super::mesh::TileMesh;
use super::tessellate::tessellate_tile;
use super::worker_pool::WorkerPool;

/// How one tile load resolved. Never a panic, whatever goes wrong.
#[derive(Debug)]
pub enum LoadOutcome {
    /// Decoded and tessellated, ready to upload.
    Loaded(TileMesh),
    /// Permanently missing: a 404/204 from the server, or a locally absent/corrupt
    /// file. Callers tombstone — never retried this session.
    Absent,
    /// Temporarily unavailable: a timeout, connect failure, or 5xx. Callers retry
    /// with backoff rather than tombstoning.
    Transient,
}

/// Requests a tile's mesh and later delivers it via a `LoadOutcome`.
/// `request` never blocks: the load runs off the render thread and its result
/// surfaces via `drain_completed`.
pub trait TileSource {
    /// Starts loading `tile`. Fire-and-forget: the result arrives via some
    /// later `drain_completed` call, on no particular frame.
    fn request(&self, tile: TileId);

    /// Every load that has finished since the last call, in delivery order.
    /// Never blocks: an empty `Vec` means nothing has finished yet.
    fn drain_completed(&self) -> Vec<(TileId, LoadOutcome)>;
}

/// Worker threads a `DiskTileSource` loads on. Plain `std::thread`: the work
/// (file I/O, gunzip, decode, tessellation) is all synchronous.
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

    fn drain_completed(&self) -> Vec<(TileId, LoadOutcome)> {
        self.pool.drain_completed()
    }
}

fn tile_path(dir: &Path, tile: TileId) -> PathBuf {
    dir.join(TILE_Z.to_string())
        .join(format!("{}_{}.pbf", tile.x, tile.y))
}

/// One tile's full load, run on a worker thread: file read, gunzip + protobuf
/// decode, then lyon tessellation. A missing or corrupt file is `Absent`, same
/// as a server 404 — this source never produces `Transient`.
fn load_from_disk(dir: &Path, tile: TileId) -> LoadOutcome {
    let path = tile_path(dir, tile);
    match std::fs::read(&path) {
        Ok(bytes) => decode_and_tessellate(tile, &path, &bytes),
        Err(e) => {
            log_load_failure(tile, &path, &e);
            LoadOutcome::Absent
        }
    }
}

/// Gunzip + protobuf decode + tessellate `bytes` (a tile's raw gzipped body,
/// whether read from disk or freshly fetched over the network). A decode
/// failure is `Absent`, never a panic.
pub(super) fn decode_and_tessellate(tile: TileId, path: &Path, bytes: &[u8]) -> LoadOutcome {
    match decode::decode(bytes) {
        Ok(reader) => LoadOutcome::Loaded(tessellate_tile(&reader, tile)),
        Err(e) => {
            log_load_failure(tile, path, &e);
            LoadOutcome::Absent
        }
    }
}

/// One warn per failed tile load, so a bad tile is visible rather than a
/// silent void. Logged on the worker thread because the error detail lives
/// here — the completion channel only carries a `LoadOutcome`. Once per tile
/// in practice: the first `Absent` delivery tombstones it.
pub(super) fn log_load_failure(tile: TileId, path: &Path, error: impl std::fmt::Display) {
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
    fn wait_for(source: &DiskTileSource, tile: TileId, timeout: Duration) -> LoadOutcome {
        let deadline = Instant::now() + timeout;
        loop {
            for (id, outcome) in source.drain_completed() {
                if id == tile {
                    return outcome;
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
    fn missing_file_is_absent_not_a_panic() {
        let dir = scratch_dir("missing");
        let source = DiskTileSource::new(dir);
        let tile = TileId::new(1, 1);
        source.request(tile);
        assert!(matches!(
            wait_for(&source, tile, Duration::from_secs(5)),
            LoadOutcome::Absent
        ));
    }

    #[test]
    fn corrupt_file_is_absent_not_a_panic() {
        let dir = scratch_dir("corrupt");
        let tile = TileId::new(2, 2);
        let source = DiskTileSource::new(&dir);
        std::fs::write(source.tile_path(tile), b"not a gzip stream").unwrap();
        source.request(tile);
        assert!(matches!(
            wait_for(&source, tile, Duration::from_secs(5)),
            LoadOutcome::Absent
        ));
    }
}
