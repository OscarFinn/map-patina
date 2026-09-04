//! Retained shape build products, keyed by a shape's own geometry: outline,
//! bake grid, atlas region, depth and bbox. A shape absent from a push stays
//! held rather than evicted, so a shape that returns costs nothing; only a
//! failed allocation frees the oldest held-but-departed entry of the size it
//! needs. Arrivals are traced and baked, and a rebase only translates what is
//! already built — distances do not move with a shape, so a bake is never
//! redone for one.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use glam::DVec2;

use crate::camera::{world_units_per_metre, world_y_to_lat};

use super::shape_atlas::{
    ATLAS_GUTTER, ATLAS_SLOT_GRANULARITY, AtlasAllocator, AtlasRegion, child_strip_size,
};
use super::shape_bake::{BAKE_TEXELS_ACROSS, BakeGrid, bake, bbox, resolve};
use super::shape_outline::{HullFit, OutlineElement};
use super::shapes::{HullAlign, ShapeGeometry};

/// Centroid of every ring point across `shapes` — the shared f64 reference
/// the retained set's coordinates are built relative to. `DVec2::ZERO` for an
/// empty set (meaningless there: nothing is built). Mirrors
/// `strength_field`'s cell-set centroid.
fn centroid(shapes: &[ShapeGeometry]) -> DVec2 {
    let mut sum = DVec2::ZERO;
    let mut count = 0usize;
    for shape in shapes {
        for &[x, y] in &shape.ring {
            sum += DVec2::new(x, y);
            count += 1;
        }
    }
    if count == 0 {
        DVec2::ZERO
    } else {
        sum / count as f64
    }
}

/// Real ground distance (metres) the retained set's reference rebases past.
/// f32 keeps about 24 bits of mantissa, so a coordinate this far out rounds
/// by 1000.0 * 6e-8 ≈ 0.06mm — invisible at any zoom this engine draws.
const SHAPE_REBASE_DISTANCE_M: f64 = 1_000.0;

/// `SHAPE_REBASE_DISTANCE_M` in world units at `reference`'s own latitude —
/// Web Mercator's scale is not uniform, so the same ground distance spans
/// more world units nearer the poles.
fn rebase_threshold(reference: DVec2) -> f64 {
    SHAPE_REBASE_DISTANCE_M * world_units_per_metre(world_y_to_lat(reference.y))
}

/// Bit-exact content key for one shape's geometry: the ring and the
/// morphology dials, floats compared by bit pattern. Style is absent by
/// design — nothing in a style changes the distance field.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(super) struct ShapeKey {
    ring: Vec<(u64, u64)>,
    brush: u64,
    align: u8,
    fit: u8,
    spread: u64,
}

impl From<&ShapeGeometry> for ShapeKey {
    fn from(geometry: &ShapeGeometry) -> Self {
        ShapeKey {
            ring: geometry
                .ring
                .iter()
                .map(|&[x, y]| (x.to_bits(), y.to_bits()))
                .collect(),
            brush: geometry.brush.to_bits(),
            align: match geometry.align {
                HullAlign::Inside => 0,
                HullAlign::Centre => 1,
                HullAlign::Outside => 2,
            },
            fit: match geometry.fit {
                HullFit::Adjusting => 0,
                HullFit::Consistent => 1,
            },
            spread: geometry.spread.to_bits(),
        }
    }
}

/// One retained shape's build products, every coordinate relative to
/// `ShapeCache`'s current reference. `build_id` only matters to tests: it
/// steps whenever this entry is built, so reuse across a push is checkable.
#[derive(Clone)]
pub(super) struct CachedShape {
    /// Traced boundary. Released once this entry's bake is queued for
    /// upload — nothing later needs it off the CPU.
    pub outline: Vec<OutlineElement>,
    pub bbox_min: DVec2,
    pub bbox_max: DVec2,
    pub depth: f64,
    pub grid: BakeGrid,
    pub region: AtlasRegion,
    /// Where the grid's child blocks sit, absent for a shape that has none.
    pub strip: Option<AtlasRegion>,
    /// The push counter this entry was last wanted by. Behind the cache's
    /// current counter means held-but-departed: drawn by nothing, but kept
    /// until an allocation needs its slot.
    last_wanted: u64,
    #[cfg(test)]
    build_id: u64,
    /// Set once this entry's CPU-only build data has been released. The
    /// data itself stays intact under `#[cfg(test)]` so bake and readback
    /// tests can still read it; this flag is what a test checks instead.
    #[cfg(test)]
    pub(super) released: bool,
}

impl CachedShape {
    /// Every atlas region this entry holds.
    fn regions(&self) -> impl Iterator<Item = &AtlasRegion> {
        std::iter::once(&self.region).chain(self.strip.as_ref())
    }
}

/// Shifts one entry's stored geometry by `delta`. The grid's values are
/// untouched: a bake measures distance to the shape's own outline, which a
/// translation cannot change — only where the grid sits moves.
fn translate(cached: &mut CachedShape, delta: DVec2) {
    for element in &mut cached.outline {
        match element {
            OutlineElement::Seg { a, b } => {
                a[0] += delta.x;
                a[1] += delta.y;
                b[0] += delta.x;
                b[1] += delta.y;
            }
            OutlineElement::Arc { centre, .. } => {
                centre[0] += delta.x;
                centre[1] += delta.y;
            }
        }
    }
    cached.bbox_min += delta;
    cached.bbox_max += delta;
    cached.grid.origin += delta;
}

/// What the last `reconcile` spent building: how many shapes arrived, the
/// trace/outline/bake time they cost together, and the worst single one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ShapeBuildStats {
    pub arrivals: usize,
    pub total: Duration,
    pub max: Duration,
}

/// How much bake the retained set is holding — every entry the cache holds,
/// drawn this push or not.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShapeCacheStats {
    pub shapes: usize,
    pub grid_texels: u64,
}

/// Per-shape build products retained across pushes: an unchanged shape is
/// never re-traced or re-baked, a shape absent from a push stays held until
/// the atlas needs its slot, and the shared reference only moves once
/// incoming content has travelled past `SHAPE_REBASE_DISTANCE_M`.
pub(super) struct ShapeCache {
    reference: Option<DVec2>,
    cache: HashMap<ShapeKey, CachedShape>,
    pending: Vec<ShapeKey>,
    unplaced: usize,
    build: ShapeBuildStats,
    /// The count every retained entry was baked at — `set_texels_across`
    /// changes it and clears the cache, so nothing is ever a mix of counts.
    texels_across: u32,
    /// Steps once per `reconcile`. An entry wanted by that push is stamped
    /// with the new value, so its distance behind this counter is how long
    /// it has gone unwanted.
    push_counter: u64,
    #[cfg(test)]
    next_build_id: u64,
}

impl ShapeCache {
    pub fn new() -> Self {
        Self {
            reference: None,
            cache: HashMap::new(),
            pending: Vec::new(),
            unplaced: 0,
            build: ShapeBuildStats::default(),
            texels_across: BAKE_TEXELS_ACROSS,
            push_counter: 0,
            #[cfg(test)]
            next_build_id: 0,
        }
    }

    /// What the last `reconcile` spent tracing, outlining and baking.
    pub fn build(&self) -> ShapeBuildStats {
        self.build
    }

    /// The reference every retained entry's geometry sits relative to —
    /// `DVec2::ZERO` before the first non-empty push.
    pub fn reference(&self) -> DVec2 {
        self.reference.unwrap_or(DVec2::ZERO)
    }

    /// This push's entry for `key`, if it is retained.
    pub fn get(&self, key: &ShapeKey) -> Option<&CachedShape> {
        self.cache.get(key)
    }

    /// Shapes this push could not place: the atlas had no slot for them even
    /// after evicting what it could, so they are not retained and are
    /// retried on the next push.
    pub fn unplaced(&self) -> usize {
        self.unplaced
    }

    /// The count every retained entry is currently baked at.
    pub fn texels_across(&self) -> u32 {
        self.texels_across
    }

    /// Changes the count, dropping every retained entry and freeing its
    /// atlas regions (the child strip included) — the next `reconcile`
    /// rebakes everything at the new count.
    pub fn set_texels_across(&mut self, texels_across: u32, allocator: &mut AtlasAllocator) {
        self.texels_across = texels_across;
        for (_, cached) in self.cache.drain() {
            cached.regions().for_each(|region| allocator.free(region));
        }
        self.pending.clear();
    }

    /// What the retained set costs the atlas — every entry held, drawn this
    /// push or not.
    pub fn stats(&self) -> ShapeCacheStats {
        ShapeCacheStats {
            shapes: self.cache.len(),
            grid_texels: self
                .cache
                .values()
                .map(|c| c.grid.width as u64 * c.grid.height as u64)
                .sum(),
        }
    }

    /// Updates the retained set for `shapes` and returns their keys in the
    /// pushed order (the paint order) — the shapes to draw. A shape absent
    /// from this push stays held rather than freed. An empty push drops
    /// every entry and frees every region; the reference stays warm.
    pub fn reconcile(
        &mut self,
        shapes: &[ShapeGeometry],
        allocator: &mut AtlasAllocator,
    ) -> Vec<ShapeKey> {
        self.unplaced = 0;
        self.build = ShapeBuildStats::default();
        self.push_counter += 1;
        if shapes.is_empty() {
            for (_, cached) in self.cache.drain() {
                cached.regions().for_each(|region| allocator.free(region));
            }
            return Vec::new();
        }

        let keys: Vec<ShapeKey> = shapes.iter().map(ShapeKey::from).collect();
        for key in &keys {
            if let Some(cached) = self.cache.get_mut(key) {
                cached.last_wanted = self.push_counter;
            }
        }
        self.rebase_if_past_threshold(shapes);
        self.build_arrivals(shapes, &keys, allocator);
        keys.into_iter()
            .filter(|k| self.cache.contains_key(k))
            .collect()
    }

    /// Entries baked since the last `clear_pending` — the atlas regions still
    /// holding stale texels, the grid's and its child strip's alike.
    pub fn pending_uploads(
        &self,
    ) -> impl Iterator<Item = (AtlasRegion, Option<AtlasRegion>, &BakeGrid)> {
        self.pending
            .iter()
            .filter_map(|key| self.cache.get(key).map(|c| (c.region, c.strip, &c.grid)))
    }

    /// Marks every entry named by `pending` as uploaded. Outside tests this
    /// also releases its CPU-only build data — `outline`, `grid.values` and
    /// `grid.children` — since nothing after an upload reads it off the CPU;
    /// kept intact under `#[cfg(test)]` so bake and readback tests can still
    /// read what a real build produced.
    pub fn clear_pending(&mut self) {
        for key in &self.pending {
            let Some(cached) = self.cache.get_mut(key) else {
                continue;
            };
            #[cfg(not(test))]
            {
                cached.grid.values = Vec::new();
                cached.grid.children = Vec::new();
                cached.outline = Vec::new();
            }
            #[cfg(test)]
            {
                cached.released = true;
            }
        }
        self.pending.clear();
    }

    /// Frees the held-but-departed entry with the smallest `last_wanted`
    /// whose slot rounds to `(slot_w, slot_h)`, returning whether one was
    /// found. Evicting an entry frees every region it holds, its child strip
    /// included.
    fn evict_departed(&mut self, slot_w: u32, slot_h: u32, allocator: &mut AtlasAllocator) -> bool {
        let push_counter = self.push_counter;
        let oldest = self
            .cache
            .iter()
            .filter(|(_, cached)| cached.last_wanted != push_counter)
            .filter(|(_, cached)| {
                cached.regions().any(|region| {
                    let (_, _, w, h) = region.slot();
                    w == slot_w && h == slot_h
                })
            })
            .min_by_key(|(_, cached)| cached.last_wanted)
            .map(|(key, _)| key.clone());
        let Some(key) = oldest else {
            return false;
        };
        if let Some(cached) = self.cache.remove(&key) {
            cached.regions().for_each(|region| allocator.free(region));
        }
        true
    }

    /// First non-empty push: adopts the content's own centroid. Afterwards:
    /// translates every retained entry by the delta, but only once the
    /// centroid has drifted past `rebase_threshold`.
    fn rebase_if_past_threshold(&mut self, shapes: &[ShapeGeometry]) {
        let candidate = centroid(shapes);
        let Some(current) = self.reference else {
            self.reference = Some(candidate);
            return;
        };
        if candidate.distance(current) > rebase_threshold(current) {
            let delta = current - candidate;
            for cached in self.cache.values_mut() {
                translate(cached, delta);
            }
            self.reference = Some(candidate);
        }
    }

    /// Places a `width` x `height` content region, evicting held-but-departed
    /// entries of the size it rounds to — oldest `last_wanted` first — until
    /// it fits or none remain.
    fn allocate_with_eviction(
        &mut self,
        allocator: &mut AtlasAllocator,
        width: u32,
        height: u32,
    ) -> Option<AtlasRegion> {
        loop {
            if let Some(region) = allocator.allocate(width, height) {
                return Some(region);
            }
            let (slot_w, slot_h) = slot_size(width, height);
            if !self.evict_departed(slot_w, slot_h, allocator) {
                return None;
            }
        }
    }

    /// Traces, bakes and places exactly the shapes whose key is not already
    /// retained. A shape with no ink is skipped; one still unplaced once
    /// eviction has run its course is counted in `unplaced` and left
    /// uncached.
    fn build_arrivals(
        &mut self,
        shapes: &[ShapeGeometry],
        keys: &[ShapeKey],
        allocator: &mut AtlasAllocator,
    ) {
        let reference = self.reference();
        for (shape, key) in shapes.iter().zip(keys) {
            if self.cache.contains_key(key) {
                continue;
            }
            let started = Instant::now();
            let local = ShapeGeometry {
                ring: shape
                    .ring
                    .iter()
                    .map(|&[x, y]| [x - reference.x, y - reference.y])
                    .collect(),
                ..shape.clone()
            };
            let (pieces, outline) = resolve(&local);
            let built = (bbox(&pieces), bake(&pieces, &outline, self.texels_across));
            let elapsed = started.elapsed();
            self.build.arrivals += 1;
            self.build.total += elapsed;
            self.build.max = self.build.max.max(elapsed);
            let (Some((bbox_min, bbox_max)), Some(grid)) = built else {
                continue;
            };
            let Some(region) = self.allocate_with_eviction(allocator, grid.width, grid.height)
            else {
                self.unplaced += 1;
                continue;
            };
            // The child strip is part of the same shape: without it the read
            // cannot follow a split texel, so both regions land or neither.
            let mut strip = None;
            if !grid.children.is_empty() {
                let (width, height) = child_strip_size(&grid);
                match self.allocate_with_eviction(allocator, width, height) {
                    Some(region) => strip = Some(region),
                    None => {
                        allocator.free(&region);
                        self.unplaced += 1;
                        continue;
                    }
                }
            }
            #[cfg(test)]
            {
                self.next_build_id += 1;
            }
            self.cache.insert(
                key.clone(),
                CachedShape {
                    outline,
                    bbox_min,
                    bbox_max,
                    depth: grid.depth,
                    grid,
                    region,
                    strip,
                    last_wanted: self.push_counter,
                    #[cfg(test)]
                    build_id: self.next_build_id,
                    #[cfg(test)]
                    released: false,
                },
            );
            self.pending.push(key.clone());
        }
    }
}

/// The slot size a `width` x `height` content request rounds to — mirrors
/// `AtlasAllocator::allocate`'s own rounding, so a held-but-departed entry's
/// region can be matched against a request that has not been placed yet.
fn slot_size(width: u32, height: u32) -> (u32, u32) {
    let gutter = 2 * ATLAS_GUTTER;
    let round = |value: u32| value.div_ceil(ATLAS_SLOT_GRANULARITY) * ATLAS_SLOT_GRANULARITY;
    (round(width + gutter), round(height + gutter))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::shape_test_shapes::{hull_with, square_at};

    fn build_id_of(cache: &ShapeCache, shape: &ShapeGeometry) -> u64 {
        cache.cache[&ShapeKey::from(shape)].build_id
    }

    /// A square with one corner cut into two corners closer together than a
    /// texel, so its bake splits there and carries a child strip. `half` is
    /// the square's half-side, so its bbox area is `(2*half)²` — the same
    /// area-based estimate `resolution` uses for its own texel size.
    fn beveled_square_at(cx: f64, cy: f64, half: f64) -> ShapeGeometry {
        let texel = 2.0 * half / BAKE_TEXELS_ACROSS as f64;
        let bevel = texel / 3.0;
        let brush = bevel / 3.0;
        hull_with(
            vec![
                [cx - half, cy - half],
                [cx + half, cy - half],
                [cx + half, cy + half - bevel],
                [cx + half - bevel, cy + half],
                [cx - half, cy + half],
            ],
            brush,
        )
    }

    /// Every stored half of a grid — depth, footpoint, arc index and block
    /// pointer, the child blocks included — plus the arc table's own bytes:
    /// what a translation must leave alone.
    fn bits(grid: &BakeGrid) -> (Vec<u16>, Vec<u8>) {
        (
            grid.values
                .iter()
                .chain(grid.children.iter().flatten())
                .flat_map(|v| v.channels().map(|channel| channel.to_bits()))
                .collect(),
            bytemuck::cast_slice(&grid.arcs).to_vec(),
        )
    }

    #[test]
    fn only_arrivals_are_traced_and_baked() {
        let a = square_at(0.0, 0.0, 1.0, 0.2);
        let b = square_at(5.0, 0.0, 1.0, 0.2);
        let mut allocator = AtlasAllocator::new();
        let mut cache = ShapeCache::new();
        cache.reconcile(&[a.clone(), b.clone()], &mut allocator);
        let (a_build, b_build) = (build_id_of(&cache, &a), build_id_of(&cache, &b));
        assert_ne!(a_build, b_build, "each shape gets its own build");

        let c = square_at(-5.0, 0.0, 1.0, 0.2);
        cache.reconcile(&[a.clone(), b.clone(), c.clone()], &mut allocator);
        assert_eq!(build_id_of(&cache, &a), a_build, "a reused, not rebuilt");
        assert_eq!(build_id_of(&cache, &b), b_build, "b reused, not rebuilt");
        assert!(cache.cache.contains_key(&ShapeKey::from(&c)), "c is new");
    }

    #[test]
    fn a_departed_shape_stays_held_and_is_not_rebuilt() {
        let a = square_at(0.0, 0.0, 1.0, 0.2);
        let b = square_at(5.0, 0.0, 1.0, 0.2);
        let mut allocator = AtlasAllocator::new();
        let mut cache = ShapeCache::new();
        cache.reconcile(&[a.clone(), b.clone()], &mut allocator);
        cache.clear_pending();
        let b_region = cache.cache[&ShapeKey::from(&b)].region;
        let b_build = build_id_of(&cache, &b);

        let drawn = cache.reconcile(std::slice::from_ref(&a), &mut allocator);
        assert_eq!(drawn, vec![ShapeKey::from(&a)], "b is not drawn");
        assert_eq!(cache.cache.len(), 2, "b is still held, not dropped");
        assert_eq!(
            cache.cache[&ShapeKey::from(&b)].region,
            b_region,
            "held while departed: its region is untouched"
        );
        assert_eq!(
            cache.pending_uploads().count(),
            0,
            "nothing changed, so nothing needs (re)uploading"
        );

        // Pushed a third time: still the same build, still nothing to upload.
        let returned = cache.reconcile(&[a, b.clone()], &mut allocator);
        assert_eq!(returned.len(), 2);
        assert_eq!(build_id_of(&cache, &b), b_build, "b reused, not rebuilt");
        assert_eq!(cache.cache[&ShapeKey::from(&b)].region, b_region);
        assert_eq!(cache.pending_uploads().count(), 0, "b was already in place");
    }

    /// A square's own slot size and content size, measured from a real bake
    /// rather than typed in.
    fn probe_square_sizes() -> (u32, u32, u32, u32) {
        let probe = square_at(0.0, 0.0, 1.0, 0.2);
        let mut allocator = AtlasAllocator::new();
        let mut cache = ShapeCache::new();
        cache.reconcile(std::slice::from_ref(&probe), &mut allocator);
        let cached = &cache.cache[&ShapeKey::from(&probe)];
        let (_, _, slot_w, slot_h) = cached.region.slot();
        (cached.grid.width, cached.grid.height, slot_w, slot_h)
    }

    /// How many `width` x `height` content regions a fresh allocator of
    /// `side` actually holds — the shelf layout's own answer, not a formula
    /// repeated in the test.
    fn measure_capacity(side: u32, width: u32, height: u32) -> usize {
        let mut allocator = AtlasAllocator::new_with_side(side);
        let mut n = 0usize;
        while allocator.allocate(width, height).is_some() {
            n += 1;
        }
        n
    }

    #[test]
    fn eviction_frees_the_oldest_departed_entry_of_the_matching_size_first() {
        let (content_w, content_h, _, slot_h) = probe_square_sizes();
        // A different aspect, so its slot rounds to a different size and the
        // eviction search must skip it.
        let other_size = hull_with(
            vec![[1000.0, 0.0], [1000.3, 0.0], [1000.3, 6.0], [1000.0, 6.0]],
            0.03,
        );
        let mut probe_allocator = AtlasAllocator::new();
        let mut probe_cache = ShapeCache::new();
        probe_cache.reconcile(std::slice::from_ref(&other_size), &mut probe_allocator);
        let other_cached = &probe_cache.cache[&ShapeKey::from(&other_size)];
        let (other_content_w, other_content_h) =
            (other_cached.grid.width, other_cached.grid.height);
        let other_slot_h = other_cached.region.slot().3;

        // A side that fits `other_size`'s own shelf plus exactly one shelf
        // of same-size squares, and no room for a second square shelf.
        let side = other_slot_h + slot_h;
        let capacity = {
            let mut allocator = AtlasAllocator::new_with_side(side);
            allocator
                .allocate(other_content_w, other_content_h)
                .expect("other_size seeds its own shelf");
            let mut n = 0usize;
            while allocator.allocate(content_w, content_h).is_some() {
                n += 1;
            }
            n
        };
        assert!(
            capacity >= 2,
            "need room for at least two same-size squares"
        );

        let mut allocator = AtlasAllocator::new_with_side(side);
        let mut cache = ShapeCache::new();
        let squares: Vec<ShapeGeometry> = (0..capacity)
            .map(|i| square_at(10.0 * i as f64, 0.0, 1.0, 0.2))
            .collect();

        // `other_size` first, so it claims its own shelf; the squares then
        // fill their own shelf to exactly the measured capacity.
        let mut push = vec![other_size.clone()];
        push.extend(squares.iter().cloned());
        let placed = cache.reconcile(&push, &mut allocator);
        assert_eq!(placed.len(), push.len(), "everything fit on the first push");
        let other_size_region = cache.cache[&ShapeKey::from(&other_size)].region;

        // squares[0] departs, then squares[1], so squares[0] is the oldest
        // departed entry of the matching size once a new shape needs room.
        let mut push = vec![other_size.clone()];
        push.extend(squares[1..].iter().cloned());
        cache.reconcile(&push, &mut allocator);
        let mut push = vec![other_size.clone()];
        push.extend(squares[2..].iter().cloned());
        cache.reconcile(&push, &mut allocator);
        assert_eq!(
            cache.cache.len(),
            capacity + 1,
            "nothing evicted yet: no allocation has failed"
        );

        let new_shape = square_at(10.0 * capacity as f64, 0.0, 1.0, 0.2);
        let mut push = vec![other_size.clone(), new_shape.clone()];
        push.extend(squares[2..].iter().cloned());
        let drawn = cache.reconcile(&push, &mut allocator);
        assert!(
            drawn.contains(&ShapeKey::from(&new_shape)),
            "the new shape was placed by evicting squares[0]"
        );
        assert!(
            !cache.cache.contains_key(&ShapeKey::from(&squares[0])),
            "squares[0], the oldest departed of the matching size, was evicted"
        );
        assert!(
            cache.cache.contains_key(&ShapeKey::from(&squares[1])),
            "squares[1], departed but not the oldest, is untouched"
        );
        assert_eq!(
            cache.cache[&ShapeKey::from(&other_size)].region,
            other_size_region,
            "a departed entry of a different slot size is untouched"
        );
    }

    #[test]
    fn wanted_shapes_are_never_evicted() {
        let (content_w, content_h, slot_w, slot_h) = probe_square_sizes();
        let side = slot_w.max(slot_h) * 4;
        let capacity = measure_capacity(side, content_w, content_h);

        let mut allocator = AtlasAllocator::new_with_side(side);
        let mut cache = ShapeCache::new();
        let squares: Vec<ShapeGeometry> = (0..capacity)
            .map(|i| square_at(10.0 * i as f64, 0.0, 1.0, 0.2))
            .collect();

        // Every square is wanted every push, filling the bucket exactly:
        // there is no departed entry of the matching size to evict.
        let extra = square_at(10.0 * capacity as f64, 0.0, 1.0, 0.2);
        let mut push = squares.clone();
        push.push(extra.clone());
        let drawn = cache.reconcile(&push, &mut allocator);
        assert!(
            !drawn.contains(&ShapeKey::from(&extra)),
            "the bucket is full of wanted entries, so the extra has nowhere to go"
        );
        assert_eq!(cache.unplaced(), 1);
        for square in &squares {
            assert!(
                cache.cache.contains_key(&ShapeKey::from(square)),
                "every wanted square stays held"
            );
        }
    }

    #[test]
    fn an_empty_push_drops_everything_and_frees_every_region() {
        let a = square_at(0.0, 0.0, 1.0, 0.2);
        let mut allocator = AtlasAllocator::new();
        let mut cache = ShapeCache::new();
        cache.reconcile(std::slice::from_ref(&a), &mut allocator);
        let slot = cache.cache[&ShapeKey::from(&a)].region.slot();

        assert!(cache.reconcile(&[], &mut allocator).is_empty());
        assert!(cache.cache.is_empty());
        cache.reconcile(std::slice::from_ref(&a), &mut allocator);
        assert_eq!(cache.cache[&ShapeKey::from(&a)].region.slot(), slot);
    }

    #[test]
    fn changed_geometry_reads_as_a_departure_then_an_arrival() {
        let a = square_at(0.0, 0.0, 1.0, 0.2);
        let mut allocator = AtlasAllocator::new();
        let mut cache = ShapeCache::new();
        cache.reconcile(std::slice::from_ref(&a), &mut allocator);
        let old_key = ShapeKey::from(&a);
        let old_build = build_id_of(&cache, &a);

        let changed = square_at(0.0, 0.0, 1.0, 0.3);
        let drawn = cache.reconcile(std::slice::from_ref(&changed), &mut allocator);
        assert!(!drawn.contains(&old_key), "old content is not drawn");
        assert!(
            cache.cache.contains_key(&old_key),
            "held rather than freed, like any other departure"
        );
        assert_ne!(build_id_of(&cache, &changed), old_build, "a fresh build");
    }

    #[test]
    fn rebase_fires_past_the_threshold_and_not_before() {
        let base_y = 0.5;
        let mut allocator = AtlasAllocator::new();
        let mut cache = ShapeCache::new();
        cache.reconcile(&[square_at(0.0, base_y, 1e-6, 1e-7)], &mut allocator);
        let reference = cache.reference();
        let threshold = rebase_threshold(reference);

        cache.reconcile(
            &[square_at(threshold * 0.9, base_y, 1e-6, 1e-7)],
            &mut allocator,
        );
        assert_eq!(cache.reference(), reference, "under threshold: no rebase");

        cache.reconcile(
            &[square_at(threshold * 2.0, base_y, 1e-6, 1e-7)],
            &mut allocator,
        );
        assert_ne!(cache.reference(), reference, "past threshold: rebase fires");
    }

    #[test]
    fn a_rebase_translates_the_grid_and_leaves_its_bytes_identical() {
        // A beveled square, small enough to sit in one map region, whose cut
        // corner forces a split so the rebase carries the child strip too.
        let background = beveled_square_at(0.5, 0.5, 200.0 * 1e-5);
        let mut allocator = AtlasAllocator::new();
        let mut cache = ShapeCache::new();
        cache.reconcile(std::slice::from_ref(&background), &mut allocator);

        let key = ShapeKey::from(&background);
        let before = cache.cache[&key].clone();
        let old_reference = cache.reference();
        let threshold = rebase_threshold(old_reference);

        let moved = square_at(threshold * 3.0, 0.5, 1e-6, 1e-7);
        cache.reconcile(&[background.clone(), moved], &mut allocator);
        let new_reference = cache.reference();
        assert_ne!(new_reference, old_reference, "the push must rebase");

        let after = &cache.cache[&key];
        assert_eq!(after.build_id, before.build_id, "translated, not rebuilt");
        assert!(
            !before.grid.arcs.is_empty(),
            "the shape has rounded corners for the table to carry"
        );
        assert!(
            !before.grid.children.is_empty(),
            "and corners refined into blocks for the pointers to carry"
        );
        assert_eq!(after.strip, before.strip, "the child strip is untouched");
        assert_eq!(
            bits(&after.grid),
            bits(&before.grid),
            "bake bytes untouched"
        );
        assert_eq!(after.region, before.region, "the atlas region is untouched");
        assert_eq!(after.grid.texel, before.grid.texel);
        assert_eq!(after.depth, before.depth);

        // Every translated coordinate names the same world position it did.
        let world = |local: DVec2, reference: DVec2| local + reference;
        assert!(
            world(before.grid.origin, old_reference)
                .distance(world(after.grid.origin, new_reference))
                < 1e-12,
            "the grid stayed where the shape is"
        );
        assert!(
            world(before.bbox_min, old_reference).distance(world(after.bbox_min, new_reference))
                < 1e-12
        );
        for (a, b) in before.outline.iter().zip(&after.outline) {
            let anchor = |e: &OutlineElement| match *e {
                OutlineElement::Seg { a, .. } => DVec2::from(a),
                OutlineElement::Arc { centre, .. } => DVec2::from(centre),
            };
            assert!(
                world(anchor(a), old_reference).distance(world(anchor(b), new_reference)) < 1e-12,
                "an outline element drifted"
            );
        }
    }

    #[test]
    fn stats_count_the_retained_shapes_and_their_texels() {
        // Beveled squares, their cut corners forced into a split, so the
        // strip texels the occupancy check counts actually exist.
        let a = beveled_square_at(0.0, 0.0, 1.0);
        let b = beveled_square_at(5.0, 0.0, 1.0);
        let mut allocator = AtlasAllocator::new();
        let mut cache = ShapeCache::new();
        cache.reconcile(&[a.clone(), b.clone()], &mut allocator);

        let stats = cache.stats();
        assert_eq!(stats.shapes, 2);
        let expected: u64 = [&a, &b]
            .iter()
            .map(|shape| {
                let grid = &cache.cache[&ShapeKey::from(*shape)].grid;
                grid.width as u64 * grid.height as u64
            })
            .sum();
        assert_eq!(stats.grid_texels, expected);

        // The atlas's own count is the same content, gutter aside — plus the
        // child strips, which the stats leave out because they are not grid.
        let strips: u64 = [&a, &b]
            .iter()
            .map(|shape| {
                let grid = &cache.cache[&ShapeKey::from(*shape)].grid;
                let (width, height) = child_strip_size(grid);
                width as u64 * height as u64
            })
            .sum();
        assert!(strips > 0, "these squares have corners to refine");
        assert_eq!(allocator.occupancy().content_texels, expected + strips);

        cache.reconcile(&[], &mut allocator);
        assert_eq!(cache.stats(), ShapeCacheStats::default());
    }

    #[test]
    fn pending_uploads_cover_arrivals_only() {
        let a = square_at(0.0, 0.0, 1.0, 0.2);
        let b = square_at(5.0, 0.0, 1.0, 0.2);
        let mut allocator = AtlasAllocator::new();
        let mut cache = ShapeCache::new();
        cache.reconcile(std::slice::from_ref(&a), &mut allocator);
        assert_eq!(cache.pending_uploads().count(), 1);
        cache.clear_pending();

        cache.reconcile(&[a, b.clone()], &mut allocator);
        let pending: Vec<AtlasRegion> = cache.pending_uploads().map(|(r, _, _)| r).collect();
        assert_eq!(pending.len(), 1, "only the arrival needs writing");
        assert_eq!(pending[0], cache.cache[&ShapeKey::from(&b)].region);
    }

    #[test]
    fn set_texels_across_clears_the_cache_and_a_same_count_reconcile_rebuilds_nothing() {
        let a = beveled_square_at(0.0, 0.0, 1.0);
        let b = beveled_square_at(5.0, 0.0, 1.0);
        let mut allocator = AtlasAllocator::new();
        let mut cache = ShapeCache::new();
        cache.reconcile(&[a.clone(), b.clone()], &mut allocator);
        let (a_before, b_before) = (build_id_of(&cache, &a), build_id_of(&cache, &b));

        let new_count = cache.texels_across() * 2;
        cache.set_texels_across(new_count, &mut allocator);
        assert_eq!(cache.texels_across(), new_count);
        assert_eq!(cache.stats().shapes, 0, "every entry dropped");
        assert_eq!(allocator.occupancy().regions, 0, "every region freed");

        cache.reconcile(&[a.clone(), b.clone()], &mut allocator);
        assert_ne!(
            build_id_of(&cache, &a),
            a_before,
            "a rebuilt at the new count"
        );
        assert_ne!(
            build_id_of(&cache, &b),
            b_before,
            "b rebuilt at the new count"
        );
        let (a_after, b_after) = (build_id_of(&cache, &a), build_id_of(&cache, &b));

        cache.reconcile(&[a.clone(), b.clone()], &mut allocator);
        assert_eq!(
            build_id_of(&cache, &a),
            a_after,
            "same count: reused, not rebuilt"
        );
        assert_eq!(
            build_id_of(&cache, &b),
            b_after,
            "same count: reused, not rebuilt"
        );
    }
}
