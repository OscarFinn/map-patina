//! Slippy tile ids across zoom levels, and the world-rect conversion tile
//! enumeration/placement is built on.

use glam::DVec2;

/// Base (finest) tile zoom: the only level selection requests until LOD lands.
pub const TILE_Z: u32 = 15;

/// Slippy-map tile id: zoom level plus x/y on that zoom's grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileId {
    pub z: u32,
    pub x: u32,
    pub y: u32,
}

impl TileId {
    pub fn new(z: u32, x: u32, y: u32) -> Self {
        TileId { z, x, y }
    }

    /// The tile one level coarser whose area contains this one; `None` at z0.
    pub fn parent(&self) -> Option<TileId> {
        (self.z > 0).then(|| TileId::new(self.z - 1, self.x >> 1, self.y >> 1))
    }

    /// The four tiles one level finer that exactly tile this one's area.
    pub fn children(&self) -> [TileId; 4] {
        let (z, x, y) = (self.z + 1, self.x << 1, self.y << 1);
        [
            TileId::new(z, x, y),
            TileId::new(z, x + 1, y),
            TileId::new(z, x, y + 1),
            TileId::new(z, x + 1, y + 1),
        ]
    }

    /// The tile containing normalized-mercator world point `world`.
    /// Out-of-`[0, 1)` inputs clamp to the grid edge rather than wrapping.
    pub fn containing(world: DVec2, z: u32) -> Self {
        let n = (1u32 << z) as f64;
        let last = n - 1.0;
        let x = (world.x * n).floor().clamp(0.0, last) as u32;
        let y = (world.y * n).floor().clamp(0.0, last) as u32;
        TileId { z, x, y }
    }

    /// World-space rect this tile occupies: `[x/n, (x+1)/n] x [y/n, (y+1)/n]`.
    pub fn rect(&self) -> Rect {
        let n = (1u32 << self.z) as f64;
        Rect {
            min: DVec2::new(self.x as f64 / n, self.y as f64 / n),
            max: DVec2::new((self.x + 1) as f64 / n, (self.y + 1) as f64 / n),
        }
    }

    /// The tiles sharing an edge or corner with this one (up to 8; fewer at the
    /// grid edge, where out-of-range neighbours are simply omitted).
    pub fn ring(&self) -> impl Iterator<Item = TileId> {
        let z = self.z;
        let n = 1i64 << z;
        let (x, y) = (self.x as i64, self.y as i64);
        (-1..=1).flat_map(move |dy| {
            (-1..=1).filter_map(move |dx| {
                if dx == 0 && dy == 0 {
                    return None;
                }
                let (nx, ny) = (x + dx, y + dy);
                (nx >= 0 && ny >= 0 && nx < n && ny < n)
                    .then(|| TileId::new(z, nx as u32, ny as u32))
            })
        })
    }
}

/// Axis-aligned world rect: `min` is the north-west corner, `max` the south-east.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub min: DVec2,
    pub max: DVec2,
}

impl Rect {
    /// The four corners, winding order north-west, north-east, south-east,
    /// south-west (matches `Camera::visible_ground_quad`'s corner order).
    pub fn corners(&self) -> [DVec2; 4] {
        [
            self.min,
            DVec2::new(self.max.x, self.min.y),
            self.max,
            DVec2::new(self.min.x, self.max.y),
        ]
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn rect_round_trips_and_neighbours_are_adjacent() {
        // Deliberately not TILE_Z: these behaviours must hold on any grid.
        let tile = TileId::new(12, 2046, 1362);
        let rect = tile.rect();

        // A point in the middle of the rect maps back to the same tile.
        let mid = (rect.min + rect.max) * 0.5;
        assert_eq!(TileId::containing(mid, 12), tile);

        // A point just inside the rect's near corner also round-trips.
        let just_inside = rect.min + DVec2::splat(1e-9);
        assert_eq!(TileId::containing(just_inside, 12), tile);

        // The east neighbour's rect starts exactly where this tile's rect ends.
        let east = TileId::new(tile.z, tile.x + 1, tile.y);
        assert!((east.rect().min.x - rect.max.x).abs() < 1e-12);
        assert_eq!(east.rect().min.y, rect.min.y);

        let neighbours: HashSet<TileId> = tile.ring().collect();
        assert_eq!(neighbours.len(), 8);
        assert!(neighbours.contains(&east));
        assert!(neighbours.contains(&TileId::new(tile.z, tile.x, tile.y + 1)));
        assert!(neighbours.contains(&TileId::new(tile.z, tile.x - 1, tile.y - 1)));
        assert!(!neighbours.contains(&tile));
    }

    #[test]
    fn ring_at_grid_corner_omits_out_of_range_neighbours() {
        // z1 is a 2x2 grid: the corner's 3 in-range neighbours are the whole rest.
        let corner = TileId::new(1, 0, 0);
        let neighbours: HashSet<TileId> = corner.ring().collect();
        assert_eq!(
            neighbours,
            HashSet::from([
                TileId::new(1, 1, 0),
                TileId::new(1, 0, 1),
                TileId::new(1, 1, 1)
            ])
        );
    }

    #[test]
    fn every_child_round_trips_to_its_parent() {
        let tile = TileId::new(13, 4093, 2724);
        for child in tile.children() {
            assert_eq!(child.z, tile.z + 1);
            assert_eq!(child.parent(), Some(tile));
        }
    }

    #[test]
    fn children_rects_tile_the_parent_exactly() {
        let tile = TileId::new(14, 8186, 5448);
        let rect = tile.rect();
        let mid = (rect.min + rect.max) * 0.5;
        let [nw, ne, sw, se] = tile.children().map(|c| c.rect());

        // Powers-of-two coordinates are exact in f64: no epsilon, any
        // mismatch is a logic bug (a gap or overlap at a tile seam).
        assert_eq!(nw.min, rect.min);
        assert_eq!(se.max, rect.max);
        assert_eq!(nw.max, mid);
        assert_eq!(se.min, mid);
        assert_eq!(ne.min, DVec2::new(mid.x, rect.min.y));
        assert_eq!(ne.max, DVec2::new(rect.max.x, mid.y));
        assert_eq!(sw.min, DVec2::new(rect.min.x, mid.y));
        assert_eq!(sw.max, DVec2::new(mid.x, rect.max.y));
    }

    #[test]
    fn the_root_tile_has_no_parent() {
        assert_eq!(TileId::new(0, 0, 0).parent(), None);
        assert!(TileId::new(1, 0, 0).parent().is_some());
    }

    #[test]
    fn containing_at_coarser_zoom_halves_the_indices_per_level() {
        let p = DVec2::new(0.4996, 0.33253);

        let fine = TileId::containing(p, 15);
        let coarse = TileId::containing(p, 14);

        assert_eq!(coarse.z, 14);
        assert_eq!(coarse.x, fine.x >> 1);
        assert_eq!(coarse.y, fine.y >> 1);

        // Same relationship compounds across multiple levels.
        let coarser = TileId::containing(p, 12);
        assert_eq!(coarser.x, fine.x >> 3);
        assert_eq!(coarser.y, fine.y >> 3);
    }
}
