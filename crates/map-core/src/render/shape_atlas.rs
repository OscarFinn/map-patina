//! Bake atlas: one shared RGBA16Float texture holding every shape's footpoint
//! grid at its own resolution, channels as `BakeTexel` lays them out. A
//! shape's child blocks go in a second region, a strip two texels high. The
//! allocator hands out gutter-ringed slots and takes them back on eviction;
//! `ShapeAtlas` owns the texture the slots live in.

use std::collections::HashMap;

use glam::DVec2;
use half::f16;
use wgpu::{
    Device, Extent3d, Origin3d, Queue, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture,
    TextureAspect, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
};

use super::shape_bake::BakeGrid;

/// Texels per side of the shared bake atlas.
pub(super) const ATLAS_SIZE: u32 = 2048;

/// Texels of gutter around every region, replicating the content edge. The
/// read loads the four texels around a pixel, so one ring covers every load
/// a pixel inside the region can make.
pub(super) const ATLAS_GUTTER: u32 = 1;

/// Slot sizes round up to a multiple of this, so a freed slot is reusable by
/// any region of the same rounded size instead of only an identical one.
pub(super) const ATLAS_SLOT_GRANULARITY: u32 = 8;

/// Longest content axis the atlas can place: the texture's own side, less the
/// gutter each edge needs. The bake's axis ceiling, so a grid is never sized
/// past what `allocate` would take.
pub(super) const ATLAS_MAX_REGION_AXIS: u32 = ATLAS_SIZE - 2 * ATLAS_GUTTER;

/// Atlas texel format: four half floats, matching what the bake stores.
pub(super) const BAKE_ATLAS_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

/// Bytes one atlas texel occupies — four halves.
const ATLAS_TEXEL_BYTES: u32 = 8;

/// One shape's placed bake: `x`/`y`/`width`/`height` are the content itself,
/// gutter excluded; the slot it sits in carries the gutter on every side and
/// is what returns to the allocator when the shape is evicted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AtlasRegion {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    slot_x: u32,
    slot_y: u32,
    slot_w: u32,
    slot_h: u32,
}

impl AtlasRegion {
    /// The slot's own rect — content plus gutter — as
    /// `(x, y, width, height)`.
    pub fn slot(&self) -> (u32, u32, u32, u32) {
        (self.slot_x, self.slot_y, self.slot_w, self.slot_h)
    }

    /// The region's content rect in atlas texel coordinates, as the shader
    /// receives it.
    pub fn placement(&self) -> BakePlacement {
        BakePlacement {
            origin_x: self.x,
            origin_y: self.y,
            width: self.width,
            height: self.height,
        }
    }
}

/// A region's atlas placement as the shader reads it: the content rect in
/// atlas texels, for integer loads rather than a sampler. A load may stray one
/// texel outside this rect and still read the region's own field — that is
/// what the gutter is. Flat scalars, matching the WGSL mirror byte-for-byte.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct BakePlacement {
    pub origin_x: u32,
    pub origin_y: u32,
    pub width: u32,
    pub height: u32,
}

/// One shelf of equal-height slots, filled left to right.
#[derive(Clone, Copy, Debug)]
struct Shelf {
    y: u32,
    height: u32,
    cursor: u32,
}

/// Shelf allocator over the shared atlas: slot sizes round up to
/// `ATLAS_SLOT_GRANULARITY`, shelves hold one rounded height each, and a
/// freed slot goes back on its own size's list for the next region that
/// rounds to it.
pub(super) struct AtlasAllocator {
    shelves: Vec<Shelf>,
    free: HashMap<(u32, u32), Vec<(u32, u32)>>,
    live: AtlasOccupancy,
    /// Texels per side this allocator places into — `ATLAS_SIZE` outside
    /// tests, a smaller stand-in for a test that needs to fill an atlas
    /// quickly.
    side: u32,
}

/// What the atlas currently holds: regions live, the content texels in them,
/// the texels their slots reserve once gutter and rounding are counted, and
/// the whole texture's capacity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AtlasOccupancy {
    pub regions: usize,
    pub content_texels: u64,
    pub slot_texels: u64,
    pub capacity_texels: u64,
}

impl AtlasAllocator {
    pub fn new() -> Self {
        Self::with_side(ATLAS_SIZE)
    }

    /// An allocator with a side shorter than `ATLAS_SIZE`, so a test can
    /// fill it with a handful of regions instead of thousands.
    #[cfg(test)]
    pub(super) fn new_with_side(side: u32) -> Self {
        Self::with_side(side)
    }

    fn with_side(side: u32) -> Self {
        Self {
            shelves: Vec::new(),
            free: HashMap::new(),
            live: AtlasOccupancy {
                capacity_texels: side as u64 * side as u64,
                ..Default::default()
            },
            side,
        }
    }

    /// What the allocator has handed out and not taken back.
    pub fn occupancy(&self) -> AtlasOccupancy {
        self.live
    }

    /// Places a `width` x `height` content region, gutter included in what it
    /// reserves. `None` once the atlas cannot fit another slot of that size.
    pub fn allocate(&mut self, width: u32, height: u32) -> Option<AtlasRegion> {
        let gutter = 2 * ATLAS_GUTTER;
        let slot_w = round_up(width + gutter);
        let slot_h = round_up(height + gutter);
        if slot_w > self.side || slot_h > self.side {
            return None;
        }

        let origin = self
            .free
            .get_mut(&(slot_w, slot_h))
            .and_then(Vec::pop)
            .or_else(|| self.place_on_a_shelf(slot_w, slot_h))?;

        self.live.regions += 1;
        self.live.content_texels += width as u64 * height as u64;
        self.live.slot_texels += slot_w as u64 * slot_h as u64;

        Some(AtlasRegion {
            x: origin.0 + ATLAS_GUTTER,
            y: origin.1 + ATLAS_GUTTER,
            width,
            height,
            slot_x: origin.0,
            slot_y: origin.1,
            slot_w,
            slot_h,
        })
    }

    /// Returns `region`'s slot to the allocator, reusable whole.
    pub fn free(&mut self, region: &AtlasRegion) {
        self.free
            .entry((region.slot_w, region.slot_h))
            .or_default()
            .push((region.slot_x, region.slot_y));
        self.live.regions -= 1;
        self.live.content_texels -= region.width as u64 * region.height as u64;
        self.live.slot_texels -= region.slot_w as u64 * region.slot_h as u64;
    }

    /// Advances an existing shelf of matching height, or opens a new one
    /// above the topmost.
    fn place_on_a_shelf(&mut self, slot_w: u32, slot_h: u32) -> Option<(u32, u32)> {
        for shelf in &mut self.shelves {
            if shelf.height == slot_h && shelf.cursor + slot_w <= self.side {
                let origin = (shelf.cursor, shelf.y);
                shelf.cursor += slot_w;
                return Some(origin);
            }
        }
        let y = self
            .shelves
            .last()
            .map_or(0, |shelf| shelf.y + shelf.height);
        if y + slot_h > self.side {
            return None;
        }
        self.shelves.push(Shelf {
            y,
            height: slot_h,
            cursor: slot_w,
        });
        Some((0, y))
    }
}

fn round_up(value: u32) -> u32 {
    value.div_ceil(ATLAS_SLOT_GRANULARITY) * ATLAS_SLOT_GRANULARITY
}

/// `grid`'s texels as the block written to the atlas: the content ringed by
/// `ATLAS_GUTTER` texels repeating the nearest edge texel. A gutter texel
/// keeps its source's depth and arc index but re-expresses the footpoint
/// against its own centre, so every atlas texel reads the same way: own
/// centre plus offset. Arc indices are grid-local, so a copy stays valid.
pub(super) fn padded_block(grid: &BakeGrid) -> Vec<[f16; 4]> {
    let gutter = ATLAS_GUTTER as i64;
    let (w, h) = (grid.width as i64, grid.height as i64);
    let mut block = Vec::with_capacity(((w + 2 * gutter) * (h + 2 * gutter)) as usize);
    for row in 0..h + 2 * gutter {
        for column in 0..w + 2 * gutter {
            let (want_i, want_j) = (column - gutter, row - gutter);
            let (i, j) = (want_i.clamp(0, w - 1), want_j.clamp(0, h - 1));
            let shift = DVec2::new((want_i - i) as f64, (want_j - j) as f64);
            block.push(grid.value(i as u32, j as u32).shifted(shift).channels());
        }
    }
    block
}

/// One shape's child blocks as a strip two texels high, block `b` in columns
/// `2b` and `2b+1`. No gutter: a read follows a pointer straight to one
/// child and never loads its neighbour.
pub(super) fn child_strip(grid: &BakeGrid) -> Vec<[f16; 4]> {
    let blocks = grid.children.len();
    let mut strip = vec![[f16::ZERO; 4]; blocks * 4];
    for (b, block) in grid.children.iter().enumerate() {
        for (k, child) in block.iter().enumerate() {
            strip[(k / 2) * 2 * blocks + 2 * b + k % 2] = child.channels();
        }
    }
    strip
}

/// Bytes `grid` writes into the atlas: its gutter-ringed block, plus its
/// child strip where it has one.
pub(super) fn upload_bytes(grid: &BakeGrid, with_children: bool) -> u64 {
    let gutter = 2 * ATLAS_GUTTER;
    let block = (grid.width + gutter) as u64 * (grid.height + gutter) as u64;
    let strip = if with_children {
        let (width, height) = child_strip_size(grid);
        width as u64 * height as u64
    } else {
        0
    };
    (block + strip) * ATLAS_TEXEL_BYTES as u64
}

/// The region a shape's child strip needs, as `(width, height)`.
pub(super) fn child_strip_size(grid: &BakeGrid) -> (u32, u32) {
    (2 * grid.children.len() as u32, 2)
}

/// The shared bake texture and the allocator placing regions in it.
pub(super) struct ShapeAtlas {
    allocator: AtlasAllocator,
    // Held so the texture outlives the view bound each frame — the same
    // belt-and-braces pairing the offscreen targets use.
    #[allow(dead_code)]
    texture: Texture,
    pub view: TextureView,
}

impl ShapeAtlas {
    pub fn new(device: &Device) -> Self {
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("Shape Bake Atlas"),
            size: Extent3d {
                width: ATLAS_SIZE,
                height: ATLAS_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: BAKE_ATLAS_FORMAT,
            usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        Self {
            allocator: AtlasAllocator::new(),
            texture,
            view,
        }
    }

    /// The allocator placing regions in this texture — what a retained set
    /// reconciles against.
    pub fn allocator(&mut self) -> &mut AtlasAllocator {
        &mut self.allocator
    }

    pub fn occupancy(&self) -> AtlasOccupancy {
        self.allocator.occupancy()
    }

    /// Writes `grid` into `region`, gutter and all — the whole slot.
    pub fn upload(&self, queue: &Queue, region: &AtlasRegion, grid: &BakeGrid) {
        let (slot_x, slot_y, _, _) = region.slot();
        self.write(
            queue,
            (slot_x, slot_y),
            &padded_block(grid),
            grid.width + 2 * ATLAS_GUTTER,
            grid.height + 2 * ATLAS_GUTTER,
        );
    }

    /// Writes `grid`'s child blocks into `region`. The strip carries no
    /// gutter of its own, so only the content rect is written.
    pub fn upload_children(&self, queue: &Queue, region: &AtlasRegion, grid: &BakeGrid) {
        let (width, height) = child_strip_size(grid);
        self.write(
            queue,
            (region.x, region.y),
            &child_strip(grid),
            width,
            height,
        );
    }

    /// One rectangle of texels into the atlas at `origin`.
    fn write(&self, queue: &Queue, origin: (u32, u32), texels: &[[f16; 4]], w: u32, h: u32) {
        let bytes: Vec<u8> = texels
            .iter()
            .flat_map(|texel| texel.map(|channel| channel.to_bits().to_le_bytes()))
            .flatten()
            .collect();
        queue.write_texture(
            TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: Origin3d {
                    x: origin.0,
                    y: origin.1,
                    z: 0,
                },
                aspect: TextureAspect::All,
            },
            &bytes,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * ATLAS_TEXEL_BYTES),
                rows_per_image: Some(h),
            },
            Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::shape_bake::{BakeTexel, NO_ARC, SPLIT};

    /// A grid of made-up values, every third texel pointed at a different
    /// entry of a two-arc table so the gutter's arc handling is visible.
    fn grid(width: u32, height: u32) -> BakeGrid {
        let values = (0..width * height)
            .map(|i| BakeTexel {
                depth: f16::from_f32(i as f32 / 16.0),
                foot: [
                    f16::from_f32(i as f32 / 8.0 - 1.0),
                    f16::from_f32(2.0 - i as f32 / 4.0),
                ],
                arc: match i % 3 {
                    0 => NO_ARC,
                    other => f16::from_f32(other as f32 - 1.0),
                },
            })
            .collect();
        BakeGrid {
            width,
            height,
            origin: DVec2::ZERO,
            texel: 1.0,
            depth: 1.0,
            values,
            arcs: Vec::new(),
            children: Vec::new(),
        }
    }

    fn overlaps(a: (u32, u32, u32, u32), b: (u32, u32, u32, u32)) -> bool {
        a.0 < b.0 + b.2 && b.0 < a.0 + a.2 && a.1 < b.1 + b.3 && b.1 < a.1 + a.3
    }

    #[test]
    fn slots_never_overlap_and_every_region_keeps_its_gutter() {
        let mut allocator = AtlasAllocator::new();
        let mut placed = Vec::new();
        for i in 0..200u32 {
            let (w, h) = (17 + i % 53, 9 + (i * 7) % 61);
            placed.push(allocator.allocate(w, h).expect("atlas has room"));
        }

        for (index, region) in placed.iter().enumerate() {
            let slot = region.slot();
            assert!(slot.0 + slot.2 <= ATLAS_SIZE && slot.1 + slot.3 <= ATLAS_SIZE);
            assert_eq!(
                region.x,
                slot.0 + ATLAS_GUTTER,
                "content sits past the gutter"
            );
            assert_eq!(region.y, slot.1 + ATLAS_GUTTER);
            assert!(
                region.x + region.width + ATLAS_GUTTER <= slot.0 + slot.2,
                "gutter on the far side too"
            );
            assert!(region.y + region.height + ATLAS_GUTTER <= slot.1 + slot.3);
            for other in &placed[index + 1..] {
                assert!(
                    !overlaps(slot, other.slot()),
                    "slot {slot:?} overlaps {:?}",
                    other.slot()
                );
            }
        }
    }

    #[test]
    fn a_gutter_ring_separates_every_pair_of_content_rects() {
        // Content rects grown by the gutter on all sides are still disjoint,
        // so a load that strays a texel off one region's content can only
        // land in that region's own gutter.
        let mut allocator = AtlasAllocator::new();
        let placed: Vec<AtlasRegion> = (0..64u32)
            .map(|i| allocator.allocate(8 + i % 24, 8 + (i * 5) % 24).unwrap())
            .collect();
        let grown = |r: &AtlasRegion| {
            (
                r.x - ATLAS_GUTTER,
                r.y - ATLAS_GUTTER,
                r.width + 2 * ATLAS_GUTTER,
                r.height + 2 * ATLAS_GUTTER,
            )
        };
        for (index, region) in placed.iter().enumerate() {
            for other in &placed[index + 1..] {
                assert!(!overlaps(grown(region), grown(other)));
            }
        }
    }

    #[test]
    fn a_freed_slot_is_handed_out_again_instead_of_growing_the_atlas() {
        let mut allocator = AtlasAllocator::new();
        let (width, height) = (5 * ATLAS_SLOT_GRANULARITY, 3 * ATLAS_SLOT_GRANULARITY);
        let first = allocator.allocate(width, height).unwrap();
        let second = allocator.allocate(width, height).unwrap();
        allocator.free(&first);

        let reused = allocator.allocate(width, height).unwrap();
        assert_eq!(reused.slot(), first.slot(), "the freed slot came back");
        assert_ne!(reused.slot(), second.slot());

        // A slimmer region that still rounds to the same slot takes it too —
        // the granularity, not the exact size, is what the free list keys on.
        allocator.free(&reused);
        let rounded = allocator.allocate(width - 1, height).unwrap();
        assert_eq!(rounded.slot(), first.slot());
    }

    #[test]
    fn an_oversized_region_is_refused_rather_than_clipped() {
        let mut allocator = AtlasAllocator::new();
        assert!(allocator.allocate(ATLAS_SIZE, 8).is_none());
        assert!(allocator.allocate(8, ATLAS_SIZE).is_none());
        assert!(allocator.allocate(ATLAS_MAX_REGION_AXIS, 8).is_some());
    }

    #[test]
    fn the_axis_ceiling_is_the_longest_region_the_atlas_takes() {
        // What the bake sizes against: one texel more on either axis and the
        // slot no longer fits, gutter and rounding included.
        let fresh = |w, h| AtlasAllocator::new().allocate(w, h).is_some();
        assert!(fresh(ATLAS_MAX_REGION_AXIS, 8));
        assert!(fresh(8, ATLAS_MAX_REGION_AXIS));
        assert!(!fresh(ATLAS_MAX_REGION_AXIS + 1, 8));
        assert!(!fresh(8, ATLAS_MAX_REGION_AXIS + 1));
    }

    #[test]
    fn the_padded_block_repeats_the_content_edge_into_the_gutter() {
        let grid = grid(5, 3);
        let block = padded_block(&grid);
        let width = grid.width + 2 * ATLAS_GUTTER;
        let height = grid.height + 2 * ATLAS_GUTTER;
        assert_eq!(block.len(), (width * height) as usize);

        let at = |i: u32, j: u32| block[(j * width + i) as usize];
        for j in 0..height {
            for i in 0..width {
                let ci = (i as i64 - ATLAS_GUTTER as i64).clamp(0, grid.width as i64 - 1) as u32;
                let cj = (j as i64 - ATLAS_GUTTER as i64).clamp(0, grid.height as i64 - 1) as u32;
                let source = grid.value(ci, cj);
                assert_eq!(
                    at(i, j)[0],
                    source.depth,
                    "padded ({i},{j}) takes the depth of content ({ci},{cj})"
                );
                assert_eq!(
                    at(i, j)[3],
                    source.arc,
                    "padded ({i},{j}) keeps content ({ci},{cj})'s arc index"
                );
            }
        }
    }

    #[test]
    fn a_gutter_texel_still_names_its_sources_boundary_point() {
        // A replicated offset is rebased to the gutter texel's own centre, so
        // reconstructing from there lands on the source texel's boundary point.
        let grid = grid(5, 3);
        let block = padded_block(&grid);
        let width = grid.width + 2 * ATLAS_GUTTER;
        let height = grid.height + 2 * ATLAS_GUTTER;
        let gutter = ATLAS_GUTTER as i64;

        for j in 0..height as i64 {
            for i in 0..width as i64 {
                let (ci, cj) = (
                    (i - gutter).clamp(0, grid.width as i64 - 1),
                    (j - gutter).clamp(0, grid.height as i64 - 1),
                );
                let texel = block[(j * width as i64 + i) as usize];
                let centre = grid.origin
                    + DVec2::new((i - gutter) as f64 + 0.5, (j - gutter) as f64 + 0.5) * grid.texel;
                let foot = centre + DVec2::new(texel[1].to_f64(), texel[2].to_f64()) * grid.texel;
                assert!(
                    foot.distance(grid.footpoint(ci as u32, cj as u32)) < 1e-2,
                    "padded ({i},{j}) points at {foot}, not content ({ci},{cj})'s footpoint"
                );
            }
        }
    }

    /// The same grid with two of its texels pointed at child blocks, each
    /// child carrying values nothing else in the grid has.
    fn grid_with_children(width: u32, height: u32) -> BakeGrid {
        let mut grid = grid(width, height);
        grid.children = (0..2)
            .map(|block| {
                std::array::from_fn(|k| BakeTexel {
                    depth: f16::from_f32(100.0 + (4 * block + k) as f32),
                    foot: [
                        f16::from_f32(200.0 + (4 * block + k) as f32),
                        f16::from_f32(300.0 + (4 * block + k) as f32),
                    ],
                    arc: NO_ARC,
                })
            })
            .collect();
        for (block, texel) in [0usize, 7].into_iter().enumerate() {
            grid.values[texel] = BakeTexel {
                depth: grid.values[texel].depth,
                foot: [f16::from_f32(block as f32), f16::ZERO],
                arc: SPLIT,
            };
        }
        grid
    }

    #[test]
    fn the_child_strip_holds_two_texels_per_block_side_by_side() {
        let grid = grid_with_children(5, 3);
        let (width, height) = child_strip_size(&grid);
        assert_eq!((width, height), (2 * grid.children.len() as u32, 2));

        let strip = child_strip(&grid);
        assert_eq!(strip.len(), (width * height) as usize);
        for (block, children) in grid.children.iter().enumerate() {
            for (k, child) in children.iter().enumerate() {
                let (row, column) = (k / 2, k % 2);
                let at = row * width as usize + 2 * block + column;
                assert_eq!(
                    strip[at],
                    child.channels(),
                    "child {k} of block {block} is not at strip texel {at}"
                );
            }
        }
    }

    #[test]
    fn a_split_texels_pointer_rides_into_the_gutter_whole() {
        // Block indices are grid-local, and the offset channels hold one
        // rather than a direction, so replication copies the texel verbatim.
        let grid = grid_with_children(5, 3);
        let block = padded_block(&grid);
        let width = grid.width + 2 * ATLAS_GUTTER;

        let source = grid.value(0, 0);
        assert_eq!(source.arc, SPLIT, "the fixture's corner texel is split");
        for (i, j) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            assert_eq!(
                block[(j * width + i) as usize],
                source.channels(),
                "padded ({i},{j}) rewrote the pointer it replicated"
            );
        }
    }

    #[test]
    fn the_placement_names_the_regions_own_texels() {
        let mut allocator = AtlasAllocator::new();
        let region = allocator.allocate(32, 16).unwrap();
        let placement = region.placement();

        assert_eq!(placement.origin_x, region.x);
        assert_eq!(placement.origin_y, region.y);
        assert_eq!(placement.width, region.width);
        assert_eq!(placement.height, region.height);
        // One texel outside the content rect is still this region's gutter.
        assert!(placement.origin_x >= ATLAS_GUTTER && placement.origin_y >= ATLAS_GUTTER);
        assert!(placement.origin_x + placement.width + ATLAS_GUTTER <= ATLAS_SIZE);
        assert!(placement.origin_y + placement.height + ATLAS_GUTTER <= ATLAS_SIZE);
    }

    #[test]
    fn occupancy_tracks_what_is_placed_and_what_is_returned() {
        let mut allocator = AtlasAllocator::new();
        assert_eq!(
            allocator.occupancy().capacity_texels,
            ATLAS_SIZE as u64 * ATLAS_SIZE as u64
        );

        let (w, h) = (30u32, 12u32);
        let first = allocator.allocate(w, h).unwrap();
        let second = allocator.allocate(w, h).unwrap();
        let live = allocator.occupancy();
        assert_eq!(live.regions, 2);
        assert_eq!(live.content_texels, 2 * (w as u64 * h as u64));
        let slot = first.slot();
        assert_eq!(live.slot_texels, 2 * (slot.2 as u64 * slot.3 as u64));
        assert!(
            live.slot_texels > live.content_texels,
            "gutter and rounding are what the slots cost over the content"
        );

        allocator.free(&first);
        allocator.free(&second);
        let empty = allocator.occupancy();
        assert_eq!(empty.regions, 0);
        assert_eq!(empty.content_texels, 0);
        assert_eq!(empty.slot_texels, 0);
    }

    #[test]
    fn atlas_layouts_are_pinned() {
        assert_eq!(size_of::<BakePlacement>(), 16, "origin (8B) + size (8B)");
        assert_eq!(std::mem::offset_of!(BakePlacement, origin_x), 0);
        assert_eq!(std::mem::offset_of!(BakePlacement, origin_y), 4);
        assert_eq!(std::mem::offset_of!(BakePlacement, width), 8);
        assert_eq!(std::mem::offset_of!(BakePlacement, height), 12);

        assert_eq!(
            BAKE_ATLAS_FORMAT.target_pixel_byte_cost(),
            Some(ATLAS_TEXEL_BYTES),
            "four f16 channels per texel: depth, footpoint x/y, arc index"
        );
    }
}
