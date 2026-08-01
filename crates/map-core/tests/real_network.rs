//! Manual, real-network verification of `HttpTileSource` against MapTiler.
//! Never runs in CI: `#[ignore]`, and it requires a real `MAPTILER_KEY`.
//! Run by hand with `cargo test -p map-core --test real_network -- --ignored
//! --nocapture` (add `RUST_LOG=info` to see the logged TileJSON maxzoom).

use std::time::Duration;

use map_core::tiles::{HttpTileSource, LoadOutcome, TileId, TileSource};

mod common;
use common::wait_for_all;

const FETCH_TIMEOUT: Duration = Duration::from_secs(30);

#[test]
#[ignore = "hits the real MapTiler API; run manually with MAPTILER_KEY set"]
fn fetches_a_real_tile_and_logs_the_tileset_maxzoom() {
    let key = std::env::var("MAPTILER_KEY")
        .expect("set MAPTILER_KEY to run this test (cargo test -- --ignored)");

    let cache_dir =
        std::env::temp_dir().join(format!("map-core-real-network-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);

    let source = HttpTileSource::new(cache_dir, key);
    // Central London at z15 — inside the bundled sample zone's coverage.
    let tile = TileId::new(15, 16372, 10898);
    source.request(tile);

    let results = wait_for_all(&source, &[tile], FETCH_TIMEOUT);
    match results.get(&tile).expect("tile must deliver") {
        LoadOutcome::Loaded(_) => {}
        other => panic!("expected the tile to load, got {other:?}"),
    }
}
