//! Shared test-only helper for polling a real, threaded `TileSource`.
//! Not itself a test binary: pulled in via `mod common;` from files that need it.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use map_core::tiles::{TileId, TileMesh, TileSource};

/// Polls `source.drain_completed()` until every id in `ids` has delivered, or
/// `timeout` elapses overall. Buffers every delivery seen (not just whichever
/// id is currently awaited), so this stays correct with several requests in
/// flight at once, where completions can land in any order — a poll that only
/// looked for one id at a time would silently drop the others it saw along
/// the way.
pub fn wait_for_all(
    source: &dyn TileSource,
    ids: &[TileId],
    timeout: Duration,
) -> HashMap<TileId, Option<TileMesh>> {
    let deadline = Instant::now() + timeout;
    let mut results = HashMap::new();
    while results.len() < ids.len() {
        for (id, mesh) in source.drain_completed() {
            results.insert(id, mesh);
        }
        if results.len() < ids.len() {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {} of {} tile(s) to deliver",
                ids.len() - results.len(),
                ids.len()
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    results
}
