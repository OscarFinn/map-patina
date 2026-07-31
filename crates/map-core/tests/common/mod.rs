//! Shared test-only helper for polling a real, threaded `TileSource`.
//! Not itself a test binary: pulled in via `mod common;` from files that need it.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use map_core::tiles::{LoadOutcome, TileId, TileSource};

/// Polls `source.drain_completed()` until every id in `ids` has delivered or
/// `timeout` elapses. Buffers every delivery seen, so completions landing in
/// any order are never dropped.
pub fn wait_for_all(
    source: &dyn TileSource,
    ids: &[TileId],
    timeout: Duration,
) -> HashMap<TileId, LoadOutcome> {
    let deadline = Instant::now() + timeout;
    let mut results = HashMap::new();
    while results.len() < ids.len() {
        for (id, outcome) in source.drain_completed() {
            results.insert(id, outcome);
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
