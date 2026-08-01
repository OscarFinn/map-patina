//! Network tile fetch behind a byte-capped LRU disk cache: a cache hit decodes
//! locally, skipping the network; a miss fetches over HTTPS, caches the raw
//! body, then decodes it the same way. Retry timing and tombstoning live in
//! `TileCache` — this module only decides what one fetch attempt returns.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use super::id::TileId;
use super::load::{LoadOutcome, TileSource, decode_and_tessellate};
use super::worker_pool::WorkerPool;

/// Worker threads an `HttpTileSource` loads on — HTTP, file I/O, gunzip,
/// decode, and tessellation are all synchronous, same as `DiskTileSource`.
const WORKER_THREAD_COUNT: usize = 3;

/// One blocking HTTP GET, abstracted so tests can supply canned responses
/// instead of a real network stack. Called from a worker thread.
trait Transport: Send + Sync {
    fn get(&self, url: &str) -> TransportResult;
}

/// Outcome of one `Transport::get` call.
#[derive(Clone, Debug)]
enum TransportResult {
    /// Any HTTP response received, successful or not: status plus raw body.
    Response { status: u16, body: Vec<u8> },
    /// No response at all: connect failure or timeout.
    Failed,
}

/// End-to-end timeout for one tile or TileJSON request (DNS through body).
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

/// Blocking `ureq` agent, rustls-backed. The crate's `gzip` feature is
/// deliberately off (see Cargo.toml) so responses arrive undecompressed: the
/// raw gzipped body is exactly what gets cached and what `decode` expects.
struct UreqTransport {
    agent: ureq::Agent,
}

impl UreqTransport {
    fn new() -> Self {
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(REQUEST_TIMEOUT))
            .build();
        UreqTransport {
            agent: config.into(),
        }
    }
}

impl Transport for UreqTransport {
    fn get(&self, url: &str) -> TransportResult {
        match self.agent.get(url).header("Accept-Encoding", "gzip").call() {
            Ok(mut response) => {
                let status = response.status().as_u16();
                let body = response.body_mut().read_to_vec().unwrap_or_default();
                TransportResult::Response { status, body }
            }
            Err(ureq::Error::StatusCode(status)) => TransportResult::Response {
                status,
                body: Vec::new(),
            },
            Err(_) => TransportResult::Failed,
        }
    }
}

/// MapTiler's v3 vector tileset — the same tileset the bundled disk set holds.
const TILESET_URL_BASE: &str = "https://api.maptiler.com/tiles/v3";

fn tile_url(tile: TileId, key: &str) -> String {
    format!(
        "{TILESET_URL_BASE}/{}/{}/{}.pbf?key={key}",
        tile.z, tile.x, tile.y
    )
}

/// One fetch attempt's result, before caching/decoding.
enum FetchOutcome {
    Loaded(Vec<u8>),
    Absent,
    Transient,
}

/// Owns the MapTiler key and the shared network-disabled flag.
struct Network {
    transport: Arc<dyn Transport>,
    key: String,
    disabled: AtomicBool,
}

impl Network {
    fn new(transport: Arc<dyn Transport>, key: String) -> Self {
        Network {
            transport,
            key,
            disabled: AtomicBool::new(false),
        }
    }

    /// Fetches `tile`'s raw body. Delivers `Absent` without a network call
    /// once the session has been disabled by a prior 401/403.
    fn fetch_tile(&self, tile: TileId) -> FetchOutcome {
        if self.disabled.load(Ordering::Relaxed) {
            return FetchOutcome::Absent;
        }

        let url = tile_url(tile, &self.key);
        match self.transport.get(&url) {
            TransportResult::Response { status: 200, body } => FetchOutcome::Loaded(body),
            TransportResult::Response {
                status: 404 | 204, ..
            } => FetchOutcome::Absent,
            TransportResult::Response {
                status: 401 | 403, ..
            } => {
                self.disable_once();
                FetchOutcome::Absent
            }
            TransportResult::Response { .. } | TransportResult::Failed => FetchOutcome::Transient,
        }
    }

    fn disable_once(&self) {
        if !self.disabled.swap(true, Ordering::Relaxed) {
            log::warn!("MapTiler key rejected (401/403); network disabled for this session");
        }
    }
}

/// Cache-format version: bumping this clears every previously cached tile.
const CACHE_FORMAT_VERSION: u32 = 1;

/// Byte cap the on-disk cache is kept under: ~950 dense-urban z15 tiles,
/// roughly 23x23 km of city at ~52 deg N.
const CACHE_CAP_BYTES: u64 = 64 * 1024 * 1024;

/// Read-through, byte-capped LRU disk cache for raw gzipped tile bodies, laid
/// out `<cache_dir>/tiles/<z>/<x>_<y>.pbf`. A file's mtime is its last-access
/// record: set on write, bumped on every cache-hit read; eviction removes the
/// oldest mtime first. `evict_lock` serialises eviction so concurrent worker
/// threads never race scanning/deleting the same directory.
struct DiskCache {
    tiles_dir: PathBuf,
    evict_lock: Mutex<()>,
}

impl DiskCache {
    /// Checks the version stamp (clearing the cache on mismatch) and evicts
    /// down to `CACHE_CAP_BYTES` if construction finds it already over cap.
    fn new(cache_dir: &Path) -> Self {
        let tiles_dir = cache_dir.join("tiles");
        ensure_version(&tiles_dir);
        let cache = DiskCache {
            tiles_dir,
            evict_lock: Mutex::new(()),
        };
        cache.evict_if_over_cap();
        cache
    }

    fn tile_path(&self, tile: TileId) -> PathBuf {
        self.tiles_dir
            .join(tile.z.to_string())
            .join(format!("{}_{}.pbf", tile.x, tile.y))
    }

    /// Cache hit: returns the stored bytes and bumps the file's mtime to now.
    fn read_and_touch(&self, tile: TileId) -> Option<Vec<u8>> {
        let path = self.tile_path(tile);
        let bytes = std::fs::read(&path).ok()?;
        if let Ok(file) = std::fs::File::open(&path) {
            let _ = file.set_modified(SystemTime::now());
        }
        Some(bytes)
    }

    /// Deletes `tile`'s cached file.
    fn remove(&self, tile: TileId) {
        let _ = std::fs::remove_file(self.tile_path(tile));
    }

    /// Stores `bytes` under `tile` (mtime = now, from the write itself), then
    /// evicts if this store pushed the cache over cap.
    fn store(&self, tile: TileId, bytes: &[u8]) {
        let path = self.tile_path(tile);
        let Some(dir) = path.parent() else { return };
        if std::fs::create_dir_all(dir).is_err() {
            return;
        }
        if std::fs::write(&path, bytes).is_ok() {
            self.evict_if_over_cap();
        }
    }

    fn evict_if_over_cap(&self) {
        self.evict_to(CACHE_CAP_BYTES);
    }

    /// Evicts oldest-mtime-first until the cache is at or under `cap` bytes.
    /// A separate `cap` parameter (rather than always `CACHE_CAP_BYTES`) only
    /// exists so tests can exercise eviction without 64MB of fixtures.
    fn evict_to(&self, cap: u64) {
        let _guard = self.evict_lock.lock().unwrap();
        let Ok(entries) = std::fs::read_dir(&self.tiles_dir) else {
            return;
        };
        let mut files: Vec<(PathBuf, u64, SystemTime)> = Vec::new();

        for entry in entries.filter_map(|e| e.ok()) {
            if !entry.file_type().is_ok_and(|t| t.is_dir()) {
                continue;
            }
            let Ok(tiles) = std::fs::read_dir(entry.path()) else {
                continue;
            };
            files.extend(tiles.filter_map(|e| e.ok()).filter_map(|e| {
                let meta = e.metadata().ok()?;
                Some((e.path(), meta.len(), meta.modified().ok()?))
            }));
        }

        let mut total: u64 = files.iter().map(|(_, len, _)| len).sum();
        if total <= cap {
            return;
        }
        files.sort_by_key(|(_, _, mtime)| *mtime);
        for (path, len, _) in files {
            if total <= cap {
                break;
            }
            if std::fs::remove_file(&path).is_ok() {
                total = total.saturating_sub(len);
            }
        }
    }
}

/// Clears the cached tile directory if the version stamp is missing or
/// doesn't match `CACHE_FORMAT_VERSION`, then (re)writes the stamp.
fn ensure_version(tiles_dir: &Path) {
    let stamp_path = tiles_dir.join(".cache-version");
    let current = std::fs::read_to_string(&stamp_path)
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok());
    if current != Some(CACHE_FORMAT_VERSION) {
        let _ = std::fs::remove_dir_all(tiles_dir);
    }
    let _ = std::fs::create_dir_all(tiles_dir);
    let _ = std::fs::write(&stamp_path, CACHE_FORMAT_VERSION.to_string());
}

/// Fetches tiles from MapTiler behind a byte-capped LRU disk cache, on a
/// `WorkerPool`. Cache hit decodes locally, skipping the network entirely;
/// a miss fetches, stores the raw body, then decodes — see `Network` and
/// `DiskCache` for the failure and eviction policy.
pub struct HttpTileSource {
    pool: WorkerPool,
}

impl HttpTileSource {
    /// `cache_dir`: base directory the read-through cache lives under (see
    /// `DiskCache`'s layout doc). `key`: the caller's MapTiler API key, read
    /// from the environment by the caller — never here, never logged.
    pub fn new(cache_dir: impl Into<PathBuf>, key: String) -> Self {
        Self::with_transport(cache_dir, key, Arc::new(UreqTransport::new()))
    }

    /// Same as `new`, with a caller-supplied `Transport` — the seam tests use
    /// to drive canned responses instead of a real HTTP client.
    fn with_transport(
        cache_dir: impl Into<PathBuf>,
        key: String,
        transport: Arc<dyn Transport>,
    ) -> Self {
        let cache = Arc::new(DiskCache::new(&cache_dir.into()));
        let net = Arc::new(Network::new(transport, key));
        let pool = WorkerPool::new(WORKER_THREAD_COUNT, move |tile| {
            fetch_tile(&cache, &net, tile)
        });
        HttpTileSource { pool }
    }
}

impl TileSource for HttpTileSource {
    fn request(&self, tile: TileId) {
        self.pool.request(tile);
    }

    fn drain_completed(&self) -> Vec<(TileId, LoadOutcome)> {
        self.pool.drain_completed()
    }
}

/// One tile's read-through fetch: a cache hit decodes locally; a miss goes to
/// `Network`, caching a freshly fetched body before decoding it the same way.
fn fetch_tile(cache: &DiskCache, net: &Network, tile: TileId) -> LoadOutcome {
    if let Some(bytes) = cache.read_and_touch(tile) {
        return decode_cached(cache, tile, &bytes);
    }
    match net.fetch_tile(tile) {
        FetchOutcome::Loaded(bytes) => {
            cache.store(tile, &bytes);
            decode_cached(cache, tile, &bytes)
        }
        FetchOutcome::Absent => LoadOutcome::Absent,
        FetchOutcome::Transient => LoadOutcome::Transient,
    }
}

/// Decodes a cached body, deleting the file on failure — a body that won't
/// decode must be refetched in a later session, not hit as a permanent
/// cache entry that can never load.
fn decode_cached(cache: &DiskCache, tile: TileId, bytes: &[u8]) -> LoadOutcome {
    let outcome = decode_and_tessellate(tile, &cache.tile_path(tile), bytes);
    if matches!(outcome, LoadOutcome::Absent) {
        cache.remove(tile);
    }
    outcome
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::sync::Mutex as StdMutex;
    use std::time::Instant;

    use flate2::Compression;
    use flate2::write::GzEncoder;

    use super::*;

    /// A unique scratch directory under the system temp dir for one test, so
    /// parallel test runs never collide on the same files.
    fn scratch_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "map-core-http-source-test-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    /// A valid gzip-compressed, empty MVT tile (zero layers): enough to prove
    /// the decode path runs without the full synthetic-tile encoder.
    fn valid_tile_bytes() -> Vec<u8> {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(&[]).unwrap();
        encoder.finish().unwrap()
    }

    fn set_mtime(path: &Path, t: SystemTime) {
        std::fs::File::open(path).unwrap().set_modified(t).unwrap();
    }

    #[test]
    fn write_then_read_round_trips_the_stored_bytes() {
        let cache = DiskCache::new(&scratch_dir("round-trip"));
        let tile = TileId::new(15, 4, 4);
        let bytes = vec![0x1f, 0x8b, 1, 2, 3];

        cache.store(tile, &bytes);
        assert_eq!(cache.read_and_touch(tile).unwrap(), bytes);
    }

    #[test]
    fn a_miss_is_none() {
        let cache = DiskCache::new(&scratch_dir("miss"));
        assert!(cache.read_and_touch(TileId::new(15, 1, 1)).is_none());
    }

    #[test]
    fn lru_eviction_respects_the_byte_cap_and_last_access_order_across_zooms() {
        let dir = scratch_dir("lru");
        let cache = DiskCache::new(&dir);
        // Three zoom levels: eviction is one budget over the whole pyramid.
        let (old, mid, newest) = (
            TileId::new(13, 1, 1),
            TileId::new(14, 2, 2),
            TileId::new(15, 3, 3),
        );

        cache.store(old, &[0u8; 100]);
        cache.store(mid, &[0u8; 100]);
        cache.store(newest, &[0u8; 100]);

        // Fabricated, strictly increasing mtimes rather than real-clock
        // ordering: `old` is stamped as most-recently-accessed despite being
        // written first, so `mid` is the true least-recently-accessed entry.
        let base = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000);
        set_mtime(&cache.tile_path(mid), base);
        set_mtime(&cache.tile_path(newest), base + Duration::from_secs(1));
        set_mtime(&cache.tile_path(old), base + Duration::from_secs(2));

        // Cap fits two of the three 100-byte files.
        cache.evict_to(200);

        assert!(
            cache.read_and_touch(mid).is_none(),
            "least-recently-accessed entry must be evicted"
        );
        assert!(cache.read_and_touch(old).is_some());
        assert!(cache.read_and_touch(newest).is_some());

        // The version stamp sits beside the z-dirs and must survive eviction:
        // a reopened cache keeps its entries rather than clearing itself.
        let reopened = DiskCache::new(&dir);
        assert!(reopened.read_and_touch(old).is_some());
    }

    #[test]
    fn cache_paths_and_urls_segment_by_the_tiles_own_zoom() {
        let cache = DiskCache::new(&scratch_dir("z-paths"));
        let (fine, coarse) = (TileId::new(15, 4, 4), TileId::new(14, 4, 4));

        cache.store(fine, b"fine");
        cache.store(coarse, b"coarse");
        assert!(cache.tile_path(fine).ends_with("15/4_4.pbf"));
        assert!(cache.tile_path(coarse).ends_with("14/4_4.pbf"));
        assert_eq!(cache.read_and_touch(fine).unwrap(), b"fine");
        assert_eq!(cache.read_and_touch(coarse).unwrap(), b"coarse");

        assert!(tile_url(TileId::new(14, 3, 7), "KEY").contains("/14/3/7.pbf"));
    }

    #[test]
    fn version_stamp_mismatch_clears_the_cache() {
        let dir = scratch_dir("version-mismatch");
        let tile = TileId::new(15, 5, 5);
        {
            let cache = DiskCache::new(&dir);
            cache.store(tile, b"stale-format-bytes");
            assert!(cache.read_and_touch(tile).is_some());
        }

        // A later run with a bumped format version: the stamp on disk no
        // longer matches `CACHE_FORMAT_VERSION`.
        std::fs::write(dir.join("tiles").join(".cache-version"), "999").unwrap();

        let cache = DiskCache::new(&dir);
        assert!(
            cache.read_and_touch(tile).is_none(),
            "a mismatched stamp must clear previously cached entries"
        );
    }

    /// A canned response, recording how many times it was requested — enough
    /// to drive every fetch policy case by hand, with no real network.
    struct FakeTransport {
        tile_response: StdMutex<TransportResult>,
        tile_calls: StdMutex<u32>,
    }

    impl FakeTransport {
        fn new(tile_response: TransportResult) -> Self {
            FakeTransport {
                tile_response: StdMutex::new(tile_response),
                tile_calls: StdMutex::new(0),
            }
        }

        fn tile_call_count(&self) -> u32 {
            *self.tile_calls.lock().unwrap()
        }
    }

    impl Transport for FakeTransport {
        fn get(&self, _url: &str) -> TransportResult {
            *self.tile_calls.lock().unwrap() += 1;
            self.tile_response.lock().unwrap().clone()
        }
    }

    #[test]
    fn a_404_response_is_absent() {
        let cache = DiskCache::new(&scratch_dir("404"));
        let transport = FakeTransport::new(TransportResult::Response {
            status: 404,
            body: vec![],
        });
        let net = Network::new(Arc::new(transport), "key".into());

        let tile = TileId::new(15, 1, 1);
        assert!(matches!(
            fetch_tile(&cache, &net, tile),
            LoadOutcome::Absent
        ));
        assert!(
            cache.read_and_touch(tile).is_none(),
            "a 404 must never be written to the cache"
        );
    }

    #[test]
    fn a_204_response_is_absent() {
        let cache = DiskCache::new(&scratch_dir("204"));
        let transport = FakeTransport::new(TransportResult::Response {
            status: 204,
            body: vec![],
        });
        let net = Network::new(Arc::new(transport), "key".into());

        assert!(matches!(
            fetch_tile(&cache, &net, TileId::new(15, 1, 1)),
            LoadOutcome::Absent
        ));
    }

    #[test]
    fn a_5xx_response_is_transient() {
        let cache = DiskCache::new(&scratch_dir("5xx"));
        let transport = FakeTransport::new(TransportResult::Response {
            status: 503,
            body: vec![],
        });
        let net = Network::new(Arc::new(transport), "key".into());

        assert!(matches!(
            fetch_tile(&cache, &net, TileId::new(15, 1, 1)),
            LoadOutcome::Transient
        ));
    }

    #[test]
    fn a_timeout_or_connect_failure_is_transient() {
        let cache = DiskCache::new(&scratch_dir("timeout"));
        let transport = FakeTransport::new(TransportResult::Failed);
        let net = Network::new(Arc::new(transport), "key".into());

        assert!(matches!(
            fetch_tile(&cache, &net, TileId::new(15, 1, 1)),
            LoadOutcome::Transient
        ));
    }

    #[test]
    fn a_401_disables_network_for_the_session() {
        let cache = DiskCache::new(&scratch_dir("401"));
        let transport = Arc::new(FakeTransport::new(TransportResult::Response {
            status: 401,
            body: vec![],
        }));
        let net = Network::new(transport.clone(), "key".into());
        let (first, second) = (TileId::new(15, 1, 1), TileId::new(15, 2, 2));

        assert!(matches!(
            fetch_tile(&cache, &net, first),
            LoadOutcome::Absent
        ));
        assert!(matches!(
            fetch_tile(&cache, &net, second),
            LoadOutcome::Absent
        ));
        assert_eq!(
            transport.tile_call_count(),
            1,
            "the session must go offline after the first 401 — no second network call"
        );
    }

    #[test]
    fn cache_hit_skips_transport_entirely() {
        let cache = DiskCache::new(&scratch_dir("cache-hit"));
        let tile = TileId::new(15, 3, 3);
        cache.store(tile, &valid_tile_bytes());

        let transport = Arc::new(FakeTransport::new(TransportResult::Failed));
        let net = Network::new(transport.clone(), "key".into());

        let outcome = fetch_tile(&cache, &net, tile);
        assert!(matches!(outcome, LoadOutcome::Loaded(_)));
        assert_eq!(transport.tile_call_count(), 0);
    }

    #[test]
    fn a_network_success_stores_the_raw_body_and_decodes_it() {
        let cache = DiskCache::new(&scratch_dir("store-on-success"));
        let tile = TileId::new(15, 7, 7);
        let bytes = valid_tile_bytes();
        let transport = FakeTransport::new(TransportResult::Response {
            status: 200,
            body: bytes.clone(),
        });
        let net = Network::new(Arc::new(transport), "key".into());

        assert!(matches!(
            fetch_tile(&cache, &net, tile),
            LoadOutcome::Loaded(_)
        ));
        assert_eq!(
            cache.read_and_touch(tile).unwrap(),
            bytes,
            "the raw fetched body must be cached verbatim"
        );
    }

    #[test]
    fn a_cached_body_that_fails_decode_is_deleted_so_it_can_refetch() {
        let cache = DiskCache::new(&scratch_dir("corrupt-purge"));
        let tile = TileId::new(15, 8, 8);
        cache.store(tile, b"not a gzip stream");

        let transport = Arc::new(FakeTransport::new(TransportResult::Response {
            status: 200,
            body: valid_tile_bytes(),
        }));
        let net = Network::new(transport.clone(), "key".into());

        assert!(matches!(
            fetch_tile(&cache, &net, tile),
            LoadOutcome::Absent
        ));
        assert!(
            cache.read_and_touch(tile).is_none(),
            "an undecodable cached body must be deleted, not kept"
        );

        // With the corrupt entry gone, the next attempt reaches the network.
        assert!(matches!(
            fetch_tile(&cache, &net, tile),
            LoadOutcome::Loaded(_)
        ));
        assert_eq!(transport.tile_call_count(), 1);
    }

    #[test]
    fn http_tile_source_delivers_through_the_real_worker_pool() {
        let dir = scratch_dir("pool-integration");
        let transport = Arc::new(FakeTransport::new(TransportResult::Response {
            status: 200,
            body: valid_tile_bytes(),
        }));
        let source = HttpTileSource::with_transport(dir, "key".into(), transport);
        let tile = TileId::new(15, 6, 6);
        source.request(tile);

        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            for (id, outcome) in source.drain_completed() {
                if id == tile {
                    assert!(matches!(outcome, LoadOutcome::Loaded(_)));
                    return;
                }
            }
            assert!(Instant::now() < deadline, "timed out waiting for delivery");
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}
