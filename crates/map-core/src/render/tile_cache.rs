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
pub(crate) struct TileCache<V> {
    entries: HashMap<TileId, Entry<V>>,
    tick: u64,
}

impl<V> TileCache<V> {
    pub fn new() -> Self {
        TileCache {
            entries: HashMap::new(),
            tick: 0,
        }
    }

    pub fn contains(&self, id: TileId) -> bool {
        self.entries.contains_key(&id)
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

    /// `resident` tiles not yet cached, in `resident`'s own order (nearest-first,
    /// by the resident set's own contract), capped to `budget` entries.
    pub fn missing(&self, resident: &[TileId], budget: usize) -> Vec<TileId> {
        resident
            .iter()
            .copied()
            .filter(|id| !self.contains(*id))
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
