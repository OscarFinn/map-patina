//! Tile cache bookkeeping: which tiles are loaded, which are missing and should
//! be loaded this frame, and which have gone stale enough to evict. Generic over
//! the stored value so this is testable with no GPU device — `Engine` is the only
//! caller that ever instantiates it with a real GPU-buffer payload.

use std::collections::{HashMap, HashSet};

use crate::tiles::TileId;

struct Entry<V> {
    value: V,
    /// The cache's own `tick` as of the last frame this tile was resident.
    /// Eviction removes the lowest values first — least-recently-resident.
    last_resident: u64,
}

/// Keyed by `TileId`. One frame is one `begin_frame` call: it advances the tick
/// and refreshes every currently-cached, currently-resident entry's recency, so
/// `evict_above_cap` afterwards has an accurate least-recently-resident ordering.
///
/// `absent` is a set of tombstones: tiles a load attempt already failed for.
/// `missing` skips them permanently, so a tile past the edge of the bundled
/// data doesn't re-consume the per-frame load budget (or re-attempt the load,
/// or re-warn) every single frame it stays nearest-first in the resident set.
/// No expiry policy for now — the bundled tile set is static within a session,
/// so a tile that failed once will always fail again; a future network source
/// wanting a retry-after-N-seconds policy can add that check inside
/// `missing`/`mark_absent` without callers reshaping anything.
///
/// Unbounded growth isn't a practical concern: only tiles that actually entered
/// a resident set during this session are ever attempted, and the resident set
/// itself is coverage-quad-bounded and hard-capped per frame (see
/// `tiles::resident_set`) — even a long session of continuous panning along the
/// bundled data's edge accumulates at most a few thousand tombstoned `TileId`s
/// (8 bytes each), nowhere near the full z15 tile universe. No active pruning:
/// forgetting a tombstone only to immediately re-fail and re-warn for it would
/// reintroduce exactly the thrash this exists to prevent, for a memory saving
/// this small a session would never need.
pub(crate) struct TileCache<V> {
    entries: HashMap<TileId, Entry<V>>,
    absent: HashSet<TileId>,
    tick: u64,
}

impl<V> TileCache<V> {
    pub fn new() -> Self {
        TileCache {
            entries: HashMap::new(),
            absent: HashSet::new(),
            tick: 0,
        }
    }

    pub fn contains(&self, id: TileId) -> bool {
        self.entries.contains_key(&id)
    }

    /// Has a load attempt for `id` already failed this session (see the struct
    /// doc on why that's permanent for now)?
    pub fn is_absent(&self, id: TileId) -> bool {
        self.absent.contains(&id)
    }

    /// Records `id` as a tombstone: a load attempt for it failed, and `missing`
    /// should never offer it again. Idempotent — safe to call more than once
    /// for the same tile.
    pub fn mark_absent(&mut self, id: TileId) {
        self.absent.insert(id);
    }

    pub fn get(&self, id: TileId) -> Option<&V> {
        self.entries.get(&id).map(|e| &e.value)
    }

    /// Starts a new frame: bumps the recency clock and marks every `resident`
    /// tile already in the cache as freshly used. Call once per frame, before
    /// `missing`/`insert`/`evict_above_cap`.
    pub fn begin_frame(&mut self, resident: &[TileId]) {
        self.tick += 1;
        for id in resident {
            if let Some(entry) = self.entries.get_mut(id) {
                entry.last_resident = self.tick;
            }
        }
    }

    /// `resident` tiles not yet cached and not tombstoned as failed, in
    /// `resident`'s own order (nearest-first, by the resident set's own
    /// contract), capped to `budget` entries. Skipping tombstones here — not
    /// just deduplicating cached ones — is what keeps the budget flowing to
    /// genuinely loadable tiles instead of being spent every frame on ones
    /// already known to fail.
    pub fn missing(&self, resident: &[TileId], budget: usize) -> Vec<TileId> {
        resident
            .iter()
            .copied()
            .filter(|id| !self.contains(*id) && !self.is_absent(*id))
            .take(budget)
            .collect()
    }

    /// Records a freshly loaded tile as resident as of the current frame.
    pub fn insert(&mut self, id: TileId, value: V) {
        self.entries.insert(
            id,
            Entry {
                value,
                last_resident: self.tick,
            },
        );
    }

    /// Evicts least-recently-resident entries until at most `cap` remain, never
    /// touching anything in `resident` (this frame's resident set) even if that
    /// leaves the cache over `cap` — the resident set is always kept. Returns the
    /// evicted values so the caller can free whatever they own (e.g. GPU buffers).
    pub fn evict_above_cap(&mut self, cap: usize, resident: &[TileId]) -> Vec<V> {
        let resident: HashSet<TileId> = resident.iter().copied().collect();
        let mut evicted = Vec::new();

        while self.entries.len() > cap {
            let victim = self
                .entries
                .iter()
                .filter(|(id, _)| !resident.contains(id))
                .min_by_key(|(_, e)| e.last_resident)
                .map(|(id, _)| *id);
            let Some(id) = victim else {
                break; // Everything left is resident this frame; nothing evictable.
            };
            if let Some(entry) = self.entries.remove(&id) {
                evicted.push(entry.value);
            }
        }
        evicted
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tile(x: u32, y: u32) -> TileId {
        TileId::new(x, y)
    }

    #[test]
    fn missing_respects_the_budget_and_preserves_resident_order() {
        let cache: TileCache<u32> = TileCache::new();
        let resident = vec![tile(1, 1), tile(2, 2), tile(3, 3), tile(4, 4)];

        let batch = cache.missing(&resident, 2);
        assert_eq!(batch, vec![tile(1, 1), tile(2, 2)]);

        let all = cache.missing(&resident, 100);
        assert_eq!(all, resident);
    }

    #[test]
    fn missing_excludes_already_cached_tiles() {
        let mut cache: TileCache<u32> = TileCache::new();
        let resident = vec![tile(1, 1), tile(2, 2), tile(3, 3)];
        cache.begin_frame(&resident);
        cache.insert(tile(2, 2), 42);

        let batch = cache.missing(&resident, 10);
        assert_eq!(batch, vec![tile(1, 1), tile(3, 3)]);
    }

    #[test]
    fn eviction_only_bites_above_the_cap() {
        let mut cache: TileCache<u32> = TileCache::new();
        for i in 0..5u32 {
            cache.begin_frame(&[]);
            cache.insert(tile(i, 0), i);
        }
        assert_eq!(cache.len(), 5);

        let evicted = cache.evict_above_cap(10, &[]);
        assert!(evicted.is_empty(), "cap not exceeded, nothing should evict");
        assert_eq!(cache.len(), 5);
    }

    #[test]
    fn eviction_removes_least_recently_resident_first_and_never_touches_resident() {
        let mut cache: TileCache<u32> = TileCache::new();
        // Load tiles 0..5 across separate frames, oldest first.
        for i in 0..5u32 {
            cache.begin_frame(&[]);
            cache.insert(tile(i, 0), i);
        }
        // A later frame keeps tile 0 (the oldest) resident, refreshing its recency,
        // so eviction should prefer tile 1 (now the least-recently-resident) even
        // though tile 0 was inserted first.
        cache.begin_frame(&[tile(0, 0)]);

        let resident_now = [tile(0, 0)];
        let evicted = cache.evict_above_cap(4, &resident_now);
        assert_eq!(evicted.len(), 1);
        assert_eq!(
            evicted[0], 1,
            "expected tile 1, the least-recently-resident"
        );
        assert!(cache.contains(tile(0, 0)), "resident tile must survive");
        assert_eq!(cache.len(), 4);
    }

    #[test]
    fn eviction_never_drops_below_cap_by_touching_the_resident_set() {
        let mut cache: TileCache<u32> = TileCache::new();
        let resident: Vec<TileId> = (0..6u32).map(|i| tile(i, 0)).collect();
        cache.begin_frame(&resident);
        for (i, id) in resident.iter().enumerate() {
            cache.insert(*id, i as u32);
        }

        // Cap below the resident count: nothing can be evicted since every
        // cached tile is currently resident.
        let evicted = cache.evict_above_cap(3, &resident);
        assert!(evicted.is_empty());
        assert_eq!(cache.len(), 6);
    }

    #[test]
    fn a_tile_that_failed_to_load_stops_consuming_budget_on_later_frames() {
        let mut cache: TileCache<u32> = TileCache::new();
        let bad = tile(9, 9);
        let resident = vec![bad];

        cache.begin_frame(&resident);
        assert_eq!(cache.missing(&resident, 3), vec![bad]);
        cache.mark_absent(bad); // simulates `TileSource::load` returning `None`

        // Same tile, still nearest-first every frame — it must never come back.
        for _ in 0..5 {
            cache.begin_frame(&resident);
            assert!(
                cache.missing(&resident, 3).is_empty(),
                "a tombstoned tile must not keep consuming the load budget"
            );
        }
    }

    #[test]
    fn loadable_tiles_behind_a_wall_of_failed_ones_load_within_the_budget_across_frames() {
        let mut cache: TileCache<u32> = TileCache::new();
        let (fail_a, fail_b) = (tile(0, 0), tile(1, 0));
        let (good_c, good_d) = (tile(2, 0), tile(3, 0));
        let resident = vec![fail_a, fail_b, good_c, good_d];
        let budget = 2;

        // Frame 1: the nearest two are the ones that fail; both get tombstoned.
        cache.begin_frame(&resident);
        let batch = cache.missing(&resident, budget);
        assert_eq!(batch, vec![fail_a, fail_b]);
        for id in batch {
            cache.mark_absent(id);
        }

        // Frame 2: with the failed pair tombstoned, the budget now reaches the
        // genuinely loadable tiles behind them, instead of being spent again on
        // the same two failures.
        cache.begin_frame(&resident);
        let batch = cache.missing(&resident, budget);
        assert_eq!(batch, vec![good_c, good_d]);
    }

    #[test]
    fn a_tombstoned_tile_is_never_retried_even_after_many_frames() {
        let mut cache: TileCache<u32> = TileCache::new();
        let bad = tile(5, 5);

        cache.begin_frame(&[bad]);
        cache.mark_absent(bad);
        assert!(cache.is_absent(bad));

        for _ in 0..10 {
            cache.begin_frame(&[bad]);
            assert!(cache.is_absent(bad), "tombstone must not expire");
            assert!(!cache.missing(&[bad], 10).contains(&bad));
        }
    }

    #[test]
    fn marking_absent_twice_is_a_no_op() {
        let mut cache: TileCache<u32> = TileCache::new();
        let bad = tile(6, 6);
        cache.mark_absent(bad);
        cache.mark_absent(bad);
        assert!(cache.is_absent(bad));
    }

    #[test]
    fn an_evicted_tile_shows_up_as_missing_again() {
        let mut cache: TileCache<u32> = TileCache::new();
        for i in 0..5u32 {
            cache.begin_frame(&[]);
            cache.insert(tile(i, 0), i);
        }
        cache.begin_frame(&[]);
        let evicted = cache.evict_above_cap(4, &[]);
        assert_eq!(evicted.len(), 1);

        let resident: Vec<TileId> = (0..5u32).map(|i| tile(i, 0)).collect();
        let missing = cache.missing(&resident, 10);
        assert_eq!(missing.len(), 1, "the evicted tile should be reloadable");
    }
}
