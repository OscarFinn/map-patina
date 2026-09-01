//! Bake atlas: one shared f16 texture holding every shape's distance grid at
//! its own resolution. The allocator hands out gutter-ringed slots and takes
//! them back on eviction; `ShapeAtlas` owns the texture the slots live in.

use std::collections::HashMap;

use half::f16;
use wgpu::{
    Device, Extent3d, Origin3d, Queue, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture,
    TextureAspect, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
};

use super::shape_bake::BakeGrid;

/// Texels per side of the shared bake atlas.
pub(super) const ATLAS_SIZE: u32 = 2048;

/// Texels of gutter around every region, each replicating the content edge
/// beside it. A linear tap reaches at most half a texel past the coordinate
/// it is given, so one ring keeps a neighbour's values out of every tap.
pub(super) const ATLAS_GUTTER: u32 = 1;

/// Slot sizes round up to a multiple of this, so a freed slot is reusable by
/// any region of the same rounded size instead of only an identical one.
pub(super) const ATLAS_SLOT_GRANULARITY: u32 = 8;

/// Atlas texel format: half floats, matching what the bake stores.
pub(super) const BAKE_ATLAS_FORMAT: TextureFormat = TextureFormat::R16Float;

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

    /// The region as normalised atlas coordinates: sampling at
    /// `origin + t * size` for `t` in 0..1 walks the content's first texel
    /// centre to its last, so a filtered tap never leaves the region.
    pub fn uv(&self) -> BakeUv {
        let size = ATLAS_SIZE as f32;
        BakeUv {
            origin_u: (self.x as f32 + 0.5) / size,
            origin_v: (self.y as f32 + 0.5) / size,
            size_u: self.width.saturating_sub(1) as f32 / size,
            size_v: self.height.saturating_sub(1) as f32 / size,
        }
    }
}

/// A region's atlas placement as the shader reads it. Flat scalars, matching
/// the WGSL mirror byte-for-byte.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct BakeUv {
    pub origin_u: f32,
    pub origin_v: f32,
    pub size_u: f32,
    pub size_v: f32,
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
}

impl AtlasAllocator {
    pub fn new() -> Self {
        Self {
            shelves: Vec::new(),
            free: HashMap::new(),
        }
    }

    /// Places a `width` x `height` content region, gutter included in what it
    /// reserves. `None` once the atlas cannot fit another slot of that size.
    pub fn allocate(&mut self, width: u32, height: u32) -> Option<AtlasRegion> {
        let gutter = 2 * ATLAS_GUTTER;
        let slot_w = round_up(width + gutter);
        let slot_h = round_up(height + gutter);
        if slot_w > ATLAS_SIZE || slot_h > ATLAS_SIZE {
            return None;
        }

        let origin = self
            .free
            .get_mut(&(slot_w, slot_h))
            .and_then(Vec::pop)
            .or_else(|| self.place_on_a_shelf(slot_w, slot_h))?;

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
    }

    /// Advances an existing shelf of matching height, or opens a new one
    /// above the topmost.
    fn place_on_a_shelf(&mut self, slot_w: u32, slot_h: u32) -> Option<(u32, u32)> {
        for shelf in &mut self.shelves {
            if shelf.height == slot_h && shelf.cursor + slot_w <= ATLAS_SIZE {
                let origin = (shelf.cursor, shelf.y);
                shelf.cursor += slot_w;
                return Some(origin);
            }
        }
        let y = self
            .shelves
            .last()
            .map_or(0, |shelf| shelf.y + shelf.height);
        if y + slot_h > ATLAS_SIZE {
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

/// `grid`'s values as the block actually written to the atlas: the content
/// ringed by `ATLAS_GUTTER` texels repeating the nearest edge value, so a tap
/// straying off the content's edge still reads the region's own field.
pub(super) fn padded_block(grid: &BakeGrid) -> Vec<f16> {
    let gutter = ATLAS_GUTTER as i64;
    let (w, h) = (grid.width as i64, grid.height as i64);
    let mut block = Vec::with_capacity(((w + 2 * gutter) * (h + 2 * gutter)) as usize);
    for row in 0..h + 2 * gutter {
        for column in 0..w + 2 * gutter {
            let i = (column - gutter).clamp(0, w - 1) as u32;
            let j = (row - gutter).clamp(0, h - 1) as u32;
            block.push(grid.value(i, j));
        }
    }
    block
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

    pub fn allocate(&mut self, width: u32, height: u32) -> Option<AtlasRegion> {
        self.allocator.allocate(width, height)
    }

    pub fn free(&mut self, region: &AtlasRegion) {
        self.allocator.free(region);
    }

    /// Writes `grid` into `region`, gutter and all.
    pub fn upload(&self, queue: &Queue, region: &AtlasRegion, grid: &BakeGrid) {
        let bytes: Vec<u8> = padded_block(grid)
            .iter()
            .flat_map(|value| value.to_bits().to_le_bytes())
            .collect();
        let (slot_x, slot_y, _, _) = region.slot();
        let width = grid.width + 2 * ATLAS_GUTTER;
        let height = grid.height + 2 * ATLAS_GUTTER;
        queue.write_texture(
            TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: Origin3d {
                    x: slot_x,
                    y: slot_y,
                    z: 0,
                },
                aspect: TextureAspect::All,
            },
            &bytes,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 2),
                rows_per_image: Some(height),
            },
            Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec2;

    fn grid(width: u32, height: u32) -> BakeGrid {
        let values = (0..width * height)
            .map(|i| f16::from_f32(i as f32 / 16.0))
            .collect();
        BakeGrid {
            width,
            height,
            origin: DVec2::ZERO,
            texel: 1.0,
            depth: 1.0,
            values,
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
        // so a filtered tap that strays a texel off one region's content can
        // only land in that region's own gutter.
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
        assert!(
            allocator
                .allocate(ATLAS_SIZE - 2 * ATLAS_GUTTER, 8)
                .is_some()
        );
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
                assert_eq!(
                    at(i, j),
                    grid.value(ci, cj),
                    "padded ({i},{j}) mirrors content ({ci},{cj})"
                );
            }
        }
    }

    #[test]
    fn the_uv_rect_stays_inside_the_regions_own_texels() {
        let mut allocator = AtlasAllocator::new();
        let region = allocator.allocate(32, 16).unwrap();
        let uv = region.uv();
        let size = ATLAS_SIZE as f32;

        // t = 0 and t = 1 land on the first and last content texel centres.
        assert!((uv.origin_u * size - (region.x as f32 + 0.5)).abs() < 1e-3);
        assert!(
            ((uv.origin_u + uv.size_u) * size - (region.x + region.width - 1) as f32 - 0.5).abs()
                < 1e-3
        );
        assert!((uv.origin_v * size - (region.y as f32 + 0.5)).abs() < 1e-3);
        assert!(
            ((uv.origin_v + uv.size_v) * size - (region.y + region.height - 1) as f32 - 0.5).abs()
                < 1e-3
        );
    }

    #[test]
    fn atlas_layouts_are_pinned() {
        assert_eq!(size_of::<BakeUv>(), 16, "origin (8B) + size (8B)");
        assert_eq!(std::mem::offset_of!(BakeUv, origin_u), 0);
        assert_eq!(std::mem::offset_of!(BakeUv, origin_v), 4);
        assert_eq!(std::mem::offset_of!(BakeUv, size_u), 8);
        assert_eq!(std::mem::offset_of!(BakeUv, size_v), 12);

        assert_eq!(
            BAKE_ATLAS_FORMAT.target_pixel_byte_cost(),
            Some(2),
            "one f16 per texel, matching what the bake stores"
        );
    }
}
