//! Tile cache bookkeeping: which tiles are loaded, which are missing and should
//! be requested this frame, which are already in flight, and which have gone
//! stale enough to evict. Generic over the stored value so this is testable
//! with no GPU device — `Engine` is the only caller that ever instantiates it
//! with a real GPU-buffer payload.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use crate::tiles::TileId;

/// Backoff base for a `Transient` delivery: not-before = now + base * 2^attempts.
const RETRY_BACKOFF_BASE: Duration = Duration::from_secs(1);
/// No tile waits longer than this between retries.
const RETRY_BACKOFF_CAP: Duration = Duration::from_secs(60);

/// Exponential-backoff bookkeeping for a tile that has delivered `Transient`.
struct Retry {
    attempts: u32,
    not_before: Instant,
}

/// Tile-load activity over a resident set — whether anything is worth staying
/// awake for. Computed per frame by `activity`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activity {
    /// Every resident tile is cached or tombstoned; nothing left to wait for.
    Settled,
    /// At least one tile is in flight or requestable right now.
    Loading,
    /// Only backed-off tiles remain; the earliest `not_before` among them.
    RetryAt(Instant),
}

struct Entry<V> {
    value: V,
    /// The cache's own `tick` as of the last frame this tile was resident.
    /// Eviction removes the lowest values first — least-recently-resident.
    last_resident: u64,
}

/// Keyed by `TileId`. One frame is one `begin_frame` call: it advances the tick
/// and refreshes every cached, currently-resident entry's recency, giving
/// `evict_above_cap` its least-recently-resident ordering.
///
/// `absent` is the tombstone set: tiles whose load attempt failed permanently.
/// `missing` skips them for good — no expiry, the tile set is static within a
/// session. `retry` is the transient counterpart: tiles due another attempt only
/// after their backoff's not-before instant passes. Neither set is ever pruned:
/// only tiles that entered a resident set are ever attempted, so each stays a
/// few thousand ids at most.
pub(crate) struct TileCache<V> {
    entries: HashMap<TileId, Entry<V>>,
    absent: HashSet<TileId>,
    /// Tiles requested but not yet delivered. Excluded from `missing` and
    /// counted against the in-flight cap it enforces.
    in_flight: HashSet<TileId>,
    /// Backoff state for tiles that have delivered `Transient` at least once.
    /// Cleared on a `Loaded` delivery; absent tiles don't need it (permanent).
    retry: HashMap<TileId, Retry>,
    tick: u64,
}

impl<V> TileCache<V> {
    pub fn new() -> Self {
        TileCache {
            entries: HashMap::new(),
            absent: HashSet::new(),
            in_flight: HashSet::new(),
            retry: HashMap::new(),
            tick: 0,
        }
    }

    pub fn contains(&self, id: TileId) -> bool {
        self.entries.contains_key(&id)
    }

    /// Has a load attempt for `id` already failed this session?
    pub fn is_absent(&self, id: TileId) -> bool {
        self.absent.contains(&id)
    }

    /// Has `id` been requested and not yet delivered?
    pub fn is_in_flight(&self, id: TileId) -> bool {
        self.in_flight.contains(&id)
    }

    /// Tombstones `id`: `missing` never offers it again. Idempotent. Ends any
    /// in-flight state, even if `id` has left residency — late deliveries are
    /// recorded; eviction owns cleanup.
    pub fn mark_absent(&mut self, id: TileId) {
        self.absent.insert(id);
        self.in_flight.remove(&id);
        self.retry.remove(&id);
    }

    /// Records `id` as requested: excluded from `missing` and counted against
    /// the in-flight cap until delivery (`insert`, `mark_absent`, or
    /// `mark_transient`). Callers mark it right after issuing the request.
    pub fn mark_in_flight(&mut self, id: TileId) {
        self.in_flight.insert(id);
    }

    /// Records a `Transient` delivery: bumps `id`'s attempt count and schedules
    /// when it re-enters `missing`, doubling the backoff each attempt up to
    /// `RETRY_BACKOFF_CAP`. Ends in-flight state, same as `insert`/`mark_absent`.
    pub fn mark_transient(&mut self, id: TileId, now: Instant) {
        let attempts = self.retry.get(&id).map_or(0, |r| r.attempts) + 1;
        let backoff = RETRY_BACKOFF_BASE
            .saturating_mul(1u32.checked_shl(attempts).unwrap_or(u32::MAX))
            .min(RETRY_BACKOFF_CAP);
        self.retry.insert(
            id,
            Retry {
                attempts,
                not_before: now + backoff,
            },
        );
        self.in_flight.remove(&id);
    }

    pub fn get(&self, id: TileId) -> Option<&V> {
        self.entries.get(&id).map(|e| &e.value)
    }

    /// Starts a new frame: bumps the recency clock and refreshes every cached
    /// `resident` tile — and each one's cached ancestors up to z0 — as freshly
    /// used, so `evict_above_cap` sheds unrelated tiles before a fallback
    /// ancestor. At most 15 parent hops per tile. Call once per frame, before
    /// `missing`/`insert`/`evict_above_cap`.
    pub fn begin_frame(&mut self, resident: &[TileId]) {
        self.tick += 1;
        for id in resident {
            let mut cur = Some(*id);
            while let Some(t) = cur {
                if let Some(entry) = self.entries.get_mut(&t) {
                    entry.last_resident = self.tick;
                }
                cur = t.parent();
            }
        }
    }

    /// `resident` tiles not yet cached, tombstoned, in flight, or backed off
    /// past `now`, in `resident`'s own nearest-first order, capped to the room
    /// left under `in_flight_cap`. No memory of prior calls beyond retry state:
    /// a camera move that reshuffles `resident` is reflected immediately.
    pub fn missing(&self, resident: &[TileId], in_flight_cap: usize, now: Instant) -> Vec<TileId> {
        let room = in_flight_cap.saturating_sub(self.in_flight.len());
        resident
            .iter()
            .copied()
            .filter(|id| {
                !self.contains(*id)
                    && !self.is_absent(*id)
                    && !self.is_in_flight(*id)
                    && self.retry.get(id).is_none_or(|r| now >= r.not_before)
            })
            .take(room)
            .collect()
    }

    /// Records a freshly loaded tile as resident as of the current frame and
    /// ends any in-flight/retry state (unconditionally, as `mark_absent` does).
    pub fn insert(&mut self, id: TileId, value: V) {
        self.entries.insert(
            id,
            Entry {
                value,
                last_resident: self.tick,
            },
        );
        self.in_flight.remove(&id);
        self.retry.remove(&id);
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

    /// Per-frame load activity over `resident`: loading now, quiet until a
    /// backoff expires, or fully settled.
    /// A retry whose backoff has already passed counts as `Loading` — only
    /// strictly-future `not_before`s produce `RetryAt`.
    pub fn activity(&self, resident: &[TileId], now: Instant) -> Activity {
        let mut earliest: Option<Instant> = None;
        let unresolved_residents = resident
            .iter()
            .copied()
            .filter(|&id| !self.contains(id) && !self.is_absent(id));
        for id in unresolved_residents {
            if self.is_in_flight(id) {
                return Activity::Loading;
            }
            match self.retry.get(&id) {
                Some(r) if r.not_before > now => {
                    earliest = Some(earliest.map_or(r.not_before, |e| e.min(r.not_before)))
                }
                _ => return Activity::Loading,
            }
        }
        earliest.map_or(Activity::Settled, Activity::RetryAt)
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub fn in_flight_len(&self) -> usize {
        self.in_flight.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tile(x: u32, y: u32) -> TileId {
        TileId::new(15, x, y)
    }

    #[test]
    fn missing_respects_the_budget_and_preserves_resident_order() {
        let cache: TileCache<u32> = TileCache::new();
        let resident = vec![tile(1, 1), tile(2, 2), tile(3, 3), tile(4, 4)];

        let batch = cache.missing(&resident, 2, Instant::now());
        assert_eq!(batch, vec![tile(1, 1), tile(2, 2)]);

        let all = cache.missing(&resident, 100, Instant::now());
        assert_eq!(all, resident);
    }

    #[test]
    fn missing_excludes_already_cached_tiles() {
        let mut cache: TileCache<u32> = TileCache::new();
        let resident = vec![tile(1, 1), tile(2, 2), tile(3, 3)];
        cache.begin_frame(&resident);
        cache.insert(tile(2, 2), 42);

        let batch = cache.missing(&resident, 10, Instant::now());
        assert_eq!(batch, vec![tile(1, 1), tile(3, 3)]);
    }

    #[test]
    fn eviction_prefers_a_non_ancestor_over_a_cached_ancestor_of_a_resident_tile() {
        let mut cache: TileCache<u32> = TileCache::new();
        let resident_tile = TileId::new(15, 100, 100);
        let ancestor = resident_tile.parent().unwrap(); // z14, cached from an earlier frame.
        let unrelated = tile(50, 50); // z15, shares no ancestry with resident_tile.

        cache.begin_frame(&[]);
        cache.insert(ancestor, 1);
        cache.insert(unrelated, 2);

        // resident_tile becomes resident while still loading; its ancestor's
        // recency is refreshed even though resident_tile itself isn't cached.
        cache.begin_frame(&[resident_tile]);

        let evicted = cache.evict_above_cap(1, &[resident_tile]);

        assert_eq!(evicted, vec![2], "the unrelated tile must be evicted first");
        assert!(
            cache.contains(ancestor),
            "the resident tile's cached ancestor must survive"
        );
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
    fn a_tile_that_failed_to_load_stops_consuming_request_slots_on_later_frames() {
        let mut cache: TileCache<u32> = TileCache::new();
        let bad = tile(9, 9);
        let resident = vec![bad];

        cache.begin_frame(&resident);
        assert_eq!(cache.missing(&resident, 3, Instant::now()), vec![bad]);
        cache.mark_absent(bad); // simulates an `Absent` delivery

        // Same tile, still nearest-first every frame — it must never come back.
        for _ in 0..5 {
            cache.begin_frame(&resident);
            assert!(
                cache.missing(&resident, 3, Instant::now()).is_empty(),
                "a tombstoned tile must not keep consuming request slots"
            );
        }
    }

    #[test]
    fn loadable_tiles_behind_a_wall_of_failed_ones_load_within_the_cap_across_frames() {
        let mut cache: TileCache<u32> = TileCache::new();
        let (fail_a, fail_b) = (tile(0, 0), tile(1, 0));
        let (good_c, good_d) = (tile(2, 0), tile(3, 0));
        let resident = vec![fail_a, fail_b, good_c, good_d];
        let cap = 2;

        // Frame 1: the nearest two are the ones that fail; both get tombstoned.
        cache.begin_frame(&resident);
        let batch = cache.missing(&resident, cap, Instant::now());
        assert_eq!(batch, vec![fail_a, fail_b]);
        for id in batch {
            cache.mark_absent(id);
        }

        // Frame 2: the failed pair is tombstoned, so the cap reaches the
        // loadable tiles behind them.
        cache.begin_frame(&resident);
        let batch = cache.missing(&resident, cap, Instant::now());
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
            assert!(!cache.missing(&[bad], 10, Instant::now()).contains(&bad));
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
        let missing = cache.missing(&resident, 10, Instant::now());
        assert_eq!(missing.len(), 1, "the evicted tile should be reloadable");
    }

    #[test]
    fn a_transient_delivery_sets_not_before_and_is_retried_once_it_passes() {
        let mut cache: TileCache<u32> = TileCache::new();
        let flaky = tile(7, 7);
        let t0 = Instant::now();

        cache.begin_frame(&[flaky]);
        assert_eq!(cache.missing(&[flaky], 10, t0), vec![flaky]);
        cache.mark_transient(flaky, t0);

        // Immediately after: still backed off, must not be re-issued.
        assert!(
            cache.missing(&[flaky], 10, t0).is_empty(),
            "a freshly transient tile must not be retried before its backoff"
        );
        // Just before not-before (base backoff is 1s * 2^1 = 2s): still withheld.
        assert!(
            cache
                .missing(&[flaky], 10, t0 + Duration::from_millis(1999))
                .is_empty()
        );
        // Once not-before has passed: eligible again.
        assert_eq!(
            cache.missing(&[flaky], 10, t0 + Duration::from_secs(2)),
            vec![flaky],
            "backoff elapsed: the tile must re-enter eligibility"
        );
    }

    #[test]
    fn repeated_transient_deliveries_double_the_backoff_up_to_the_cap() {
        let mut cache: TileCache<u32> = TileCache::new();
        let flaky = tile(8, 8);
        let mut t = Instant::now();

        // Attempt 1: 2s backoff (base 1s * 2^1).
        cache.mark_transient(flaky, t);
        assert!(
            cache
                .missing(&[flaky], 10, t + Duration::from_millis(1999))
                .is_empty()
        );
        t += Duration::from_secs(2);
        assert_eq!(cache.missing(&[flaky], 10, t), vec![flaky]);

        // Attempt 2: 4s backoff (base 1s * 2^2).
        cache.mark_transient(flaky, t);
        assert!(
            cache
                .missing(&[flaky], 10, t + Duration::from_millis(3999))
                .is_empty()
        );
        t += Duration::from_secs(4);
        assert_eq!(cache.missing(&[flaky], 10, t), vec![flaky]);

        // Many more failures: backoff never exceeds the 60s cap.
        for _ in 0..10 {
            cache.mark_transient(flaky, t);
        }
        assert!(
            cache
                .missing(&[flaky], 10, t + Duration::from_secs(59))
                .is_empty()
        );
        assert_eq!(
            cache.missing(&[flaky], 10, t + Duration::from_secs(60)),
            vec![flaky],
            "backoff must be capped at 60s regardless of attempt count"
        );
    }

    #[test]
    fn a_loaded_delivery_clears_retry_state() {
        let mut cache: TileCache<u32> = TileCache::new();
        let id = tile(3, 3);
        let t0 = Instant::now();

        cache.mark_transient(id, t0);
        assert!(cache.missing(&[id], 10, t0).is_empty());

        cache.insert(id, 1);
        // Now cached, so `missing` would exclude it anyway; evict it and confirm
        // it's immediately eligible again rather than still backed off.
        cache.evict_above_cap(0, &[]);
        assert_eq!(
            cache.missing(&[id], 10, t0),
            vec![id],
            "insert must clear retry state, not just membership"
        );
    }

    #[test]
    fn activity_is_settled_when_every_resident_tile_is_cached_or_absent() {
        let mut cache: TileCache<u32> = TileCache::new();
        let resident = vec![tile(1, 1), tile(2, 2)];
        cache.begin_frame(&resident);
        cache.insert(tile(1, 1), 1);
        cache.mark_absent(tile(2, 2));

        assert_eq!(cache.activity(&resident, Instant::now()), Activity::Settled);
    }

    #[test]
    fn activity_is_loading_while_any_tile_is_unattempted_or_in_flight() {
        let mut cache: TileCache<u32> = TileCache::new();
        let resident = vec![tile(1, 1), tile(2, 2)];
        cache.begin_frame(&resident);
        cache.insert(tile(2, 2), 2);

        // Never attempted: requestable right now.
        assert_eq!(cache.activity(&resident, Instant::now()), Activity::Loading);

        cache.mark_in_flight(tile(1, 1));
        assert_eq!(cache.activity(&resident, Instant::now()), Activity::Loading);
    }

    #[test]
    fn activity_treats_a_due_retry_as_loading() {
        let mut cache: TileCache<u32> = TileCache::new();
        let flaky = tile(7, 7);
        let t0 = Instant::now();
        cache.begin_frame(&[flaky]);
        cache.mark_transient(flaky, t0);

        // First backoff is 2s (base 1s * 2^1): pending until then, due after.
        assert_eq!(
            cache.activity(&[flaky], t0 + Duration::from_secs(2)),
            Activity::Loading,
            "an expired backoff is requestable, not a future wake"
        );
    }

    #[test]
    fn activity_reports_the_earliest_pending_retry() {
        let mut cache: TileCache<u32> = TileCache::new();
        let sooner = tile(1, 1);
        let later = tile(2, 2);
        let t0 = Instant::now();
        cache.begin_frame(&[sooner, later]);
        cache.mark_transient(sooner, t0); // not_before = t0 + 2s
        cache.mark_transient(later, t0 + Duration::from_secs(1)); // not_before = t0 + 3s

        assert_eq!(
            cache.activity(&[later, sooner], t0),
            Activity::RetryAt(t0 + Duration::from_secs(2)),
            "the earliest not_before must win regardless of resident order"
        );
    }

    use std::cell::RefCell;
    use std::collections::VecDeque;

    use crate::tiles::{LoadOutcome, TileMesh, TileSource};

    /// A `TileSource` driven by hand: `request` records the id;
    /// `drain_completed` returns only what the test queued via `complete`.
    #[derive(Default)]
    struct FakeSource {
        requested: RefCell<Vec<TileId>>,
        pending: RefCell<VecDeque<(TileId, LoadOutcome)>>,
    }

    impl FakeSource {
        fn requested_ids(&self) -> Vec<TileId> {
            self.requested.borrow().clone()
        }

        /// Queues `id`'s delivery for the next `drain_completed` call.
        fn complete(&self, id: TileId, outcome: LoadOutcome) {
            self.pending.borrow_mut().push_back((id, outcome));
        }
    }

    impl TileSource for FakeSource {
        fn request(&self, tile: TileId) {
            self.requested.borrow_mut().push(tile);
        }

        fn drain_completed(&self) -> Vec<(TileId, LoadOutcome)> {
            self.pending.borrow_mut().drain(..).collect()
        }
    }

    /// One tile, loaded (as opposed to absent/transient).
    fn present() -> LoadOutcome {
        LoadOutcome::Loaded(TileMesh::default())
    }

    /// Mirrors `Engine::render`'s per-frame tile-load sequence: drain
    /// completions (insert/tombstone/back off), then issue requests up to the
    /// cap. No real threads — the test decides exactly when each tile delivers.
    fn drive_frame(
        cache: &mut TileCache<TileId>,
        source: &FakeSource,
        resident: &[TileId],
        in_flight_cap: usize,
        now: Instant,
    ) {
        cache.begin_frame(resident);
        for (id, outcome) in source.drain_completed() {
            match outcome {
                LoadOutcome::Loaded(_) => cache.insert(id, id),
                LoadOutcome::Absent => cache.mark_absent(id),
                LoadOutcome::Transient => cache.mark_transient(id, now),
            }
        }
        for id in cache.missing(resident, in_flight_cap, now) {
            source.request(id);
            cache.mark_in_flight(id);
        }
    }

    #[test]
    fn in_flight_cap_is_respected_across_frames() {
        let mut cache: TileCache<TileId> = TileCache::new();
        let source = FakeSource::default();
        let resident: Vec<TileId> = (0..10u32).map(|i| tile(i, 0)).collect();
        let cap = 3;
        let now = Instant::now();

        drive_frame(&mut cache, &source, &resident, cap, now);
        assert_eq!(source.requested_ids().len(), 3, "first frame fills the cap");
        assert_eq!(cache.in_flight_len(), 3);

        // Nothing has delivered yet: the cap is already full, so a second
        // frame must not issue any further requests.
        drive_frame(&mut cache, &source, &resident, cap, now);
        assert_eq!(
            source.requested_ids().len(),
            3,
            "cap already full: no room for more requests"
        );
        assert_eq!(cache.in_flight_len(), 3);
    }

    #[test]
    fn in_flight_tiles_are_never_re_requested() {
        let mut cache: TileCache<TileId> = TileCache::new();
        let source = FakeSource::default();
        let resident = vec![tile(0, 0), tile(1, 0)];
        let now = Instant::now();

        drive_frame(&mut cache, &source, &resident, 10, now);
        assert_eq!(source.requested_ids(), resident);

        // Same resident set, several more frames, still nothing delivered:
        // both tiles are in flight throughout, so they must never reappear in
        // `missing` or get requested a second time.
        for _ in 0..5 {
            drive_frame(&mut cache, &source, &resident, 10, now);
        }
        assert_eq!(
            source.requested_ids(),
            resident,
            "in-flight tiles must not be requested again"
        );
    }

    #[test]
    fn delivery_inserts_on_success_and_tombstones_on_failure() {
        let mut cache: TileCache<TileId> = TileCache::new();
        let source = FakeSource::default();
        let (good, bad) = (tile(0, 0), tile(1, 0));
        let resident = vec![good, bad];
        let now = Instant::now();

        drive_frame(&mut cache, &source, &resident, 10, now);
        assert!(cache.is_in_flight(good) && cache.is_in_flight(bad));

        source.complete(good, present());
        source.complete(bad, LoadOutcome::Absent);
        drive_frame(&mut cache, &source, &resident, 10, now);

        assert!(cache.contains(good), "successful delivery must insert");
        assert!(!cache.is_in_flight(good), "delivery clears in-flight");
        assert!(cache.is_absent(bad), "failed delivery must tombstone");
        assert!(!cache.is_in_flight(bad), "delivery clears in-flight");
    }

    #[test]
    fn issuance_follows_the_current_resident_order_after_reprioritisation() {
        let mut cache: TileCache<TileId> = TileCache::new();
        let source = FakeSource::default();
        let (near_a, near_b, far_c) = (tile(0, 0), tile(1, 0), tile(2, 0));
        let now = Instant::now();

        // Frame 1: cap only reaches the nearest tile.
        drive_frame(&mut cache, &source, &[near_a, near_b, far_c], 1, now);
        assert_eq!(source.requested_ids(), vec![near_a]);

        // The in-flight tile delivers, freeing a cap slot; the camera has also
        // moved, reordering the resident list so `far_c` is now nearest. The
        // very next frame must follow that new order, not remember the old one.
        source.complete(near_a, present());
        drive_frame(&mut cache, &source, &[far_c, near_b], 1, now);
        assert_eq!(
            source.requested_ids(),
            vec![near_a, far_c],
            "reprioritised order must be honoured on the next issuance"
        );
    }

    #[test]
    fn a_tile_that_left_residency_before_issuance_is_never_requested() {
        let mut cache: TileCache<TileId> = TileCache::new();
        let source = FakeSource::default();
        let (near, never_reached) = (tile(0, 0), tile(1, 0));
        let now = Instant::now();

        // Cap of 1: `never_reached` is missing but not issued this frame.
        drive_frame(&mut cache, &source, &[near, never_reached], 1, now);
        assert_eq!(source.requested_ids(), vec![near]);

        // Camera moves on: `never_reached` drops out of residency before ever
        // being requested. `near` (already cached once its delivery lands)
        // stays resident, so this frame has nothing new to issue.
        source.complete(near, present());
        drive_frame(&mut cache, &source, &[near], 1, now);

        assert_eq!(
            source.requested_ids(),
            vec![near],
            "a tile that left residency before issuance must never be requested"
        );
    }

    #[test]
    fn late_delivery_after_leaving_residency_still_inserts() {
        let mut cache: TileCache<TileId> = TileCache::new();
        let source = FakeSource::default();
        let id = tile(0, 0);
        let now = Instant::now();

        drive_frame(&mut cache, &source, &[id], 10, now);
        assert!(cache.is_in_flight(id));

        // The camera moves away before the delivery arrives.
        cache.begin_frame(&[tile(9, 9)]);
        assert!(!cache.contains(id));

        // The now-stale delivery still arrives and must still be recorded —
        // eviction (driven by residency) owns cleaning it back up later, not
        // the delivery path.
        source.complete(id, present());
        for (delivered_id, outcome) in source.drain_completed() {
            match outcome {
                LoadOutcome::Loaded(_) => cache.insert(delivered_id, delivered_id),
                LoadOutcome::Absent => cache.mark_absent(delivered_id),
                LoadOutcome::Transient => cache.mark_transient(delivered_id, now),
            }
        }
        assert!(cache.contains(id), "late delivery must still be inserted");
    }

    #[test]
    fn same_xy_at_different_zooms_are_distinct_tiles() {
        let mut cache: TileCache<u32> = TileCache::new();
        let (fine, coarse) = (TileId::new(15, 5, 5), TileId::new(14, 5, 5));
        let resident = vec![fine, coarse];
        cache.begin_frame(&resident);

        cache.mark_absent(fine);
        assert!(cache.is_absent(fine));
        assert!(!cache.is_absent(coarse), "tombstone must not leak across z");

        cache.insert(coarse, 7);
        assert!(cache.contains(coarse));
        assert!(!cache.contains(fine), "entry must not leak across z");

        // Both accounted for: nothing left to request.
        assert!(cache.missing(&resident, 10, Instant::now()).is_empty());
    }
}
