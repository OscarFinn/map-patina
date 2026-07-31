//! Slippy tile ids at the renderer's single fixed zoom, and the world-rect
//! conversion tile enumeration/placement is built on.

use glam::DVec2;

/// The renderer's single fixed zoom level: no LOD, no multi-z tiles.
pub const TILE_Z: u32 = 15;

/// Tiles per axis at `TILE_Z`.
const TILE_GRID_SIZE: u32 = 1 << TILE_Z;

/// Slippy-map tile id `(x, y)` at the fixed `TILE_Z` (z implicit).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileId {
    pub x: u32,
    pub y: u32,
}

impl TileId {
    pub fn new(x: u32, y: u32) -> Self {
        TileId { x, y }
    }

    /// The tile containing normalized-mercator world point `world`.
    /// Out-of-`[0, 1)` inputs clamp to the grid edge rather than wrapping.
    pub fn containing(world: DVec2) -> Self {
        let n = TILE_GRID_SIZE as f64;
        let last = (TILE_GRID_SIZE - 1) as f64;
        let x = (world.x * n).floor().clamp(0.0, last) as u32;
        let y = (world.y * n).floor().clamp(0.0, last) as u32;
        TileId { x, y }
    }

    /// World-space rect this tile occupies: `[x/n, (x+1)/n] x [y/n, (y+1)/n]`.
    pub fn rect(&self) -> Rect {
        let n = TILE_GRID_SIZE as f64;
        Rect {
            min: DVec2::new(self.x as f64 / n, self.y as f64 / n),
            max: DVec2::new((self.x + 1) as f64 / n, (self.y + 1) as f64 / n),
        }
    }

    /// The tiles sharing an edge or corner with this one (up to 8; fewer at the
    /// grid edge, where out-of-range neighbours are simply omitted).
    pub fn ring(&self) -> impl Iterator<Item = TileId> {
        let n = TILE_GRID_SIZE as i64;
        let (x, y) = (self.x as i64, self.y as i64);
        (-1..=1).flat_map(move |dy| {
            (-1..=1).filter_map(move |dx| {
                if dx == 0 && dy == 0 {
                    return None;
                }
                let (nx, ny) = (x + dx, y + dy);
                (nx >= 0 && ny >= 0 && nx < n && ny < n).then(|| TileId::new(nx as u32, ny as u32))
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
        let tile = TileId::new(16372, 10896);
        let rect = tile.rect();

        // A point in the middle of the rect maps back to the same tile.
        let mid = (rect.min + rect.max) * 0.5;
        assert_eq!(TileId::containing(mid), tile);

        // A point just inside the rect's near corner also round-trips.
        let just_inside = rect.min + DVec2::splat(1e-9);
        assert_eq!(TileId::containing(just_inside), tile);

        // The east neighbour's rect starts exactly where this tile's rect ends.
        let east = TileId::new(tile.x + 1, tile.y);
        assert!((east.rect().min.x - rect.max.x).abs() < 1e-12);
        assert_eq!(east.rect().min.y, rect.min.y);

        let neighbours: HashSet<TileId> = tile.ring().collect();
        assert_eq!(neighbours.len(), 8);
        assert!(neighbours.contains(&east));
        assert!(neighbours.contains(&TileId::new(tile.x, tile.y + 1)));
        assert!(neighbours.contains(&TileId::new(tile.x - 1, tile.y - 1)));
        assert!(!neighbours.contains(&tile));
    }

    #[test]
    fn ring_at_grid_corner_omits_out_of_range_neighbours() {
        let corner = TileId::new(0, 0);
        let neighbours: HashSet<TileId> = corner.ring().collect();
        assert_eq!(
            neighbours,
            HashSet::from([TileId::new(1, 0), TileId::new(0, 1), TileId::new(1, 1)])
        );
    }
}
