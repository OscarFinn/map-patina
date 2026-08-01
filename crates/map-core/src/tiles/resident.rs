//! Resident-tile computation: which tiles the camera's current view should have
//! loaded this frame.

use std::collections::HashSet;
use std::ops::RangeInclusive;

use glam::DVec2;

use crate::camera::Camera;

use super::id::{Rect, TILE_Z, TileId};

/// Hard cap on resident tile count: bounds worst-case per-frame tile load/draw
/// work regardless of how far coverage reaches at high pitch.
pub(crate) const RESIDENT_SET_CAP: usize = 96;

/// Rings of neighbour padding applied around every tile the coverage quad
/// actually overlaps, so a tile a fraction of a pixel outside the guarded quad
/// is already resident rather than popping in a frame later.
const DILATION_RINGS: u32 = 1;

/// The tiles the camera should have resident this frame: coverage-quad
/// membership, dilation padding, then a nearest-to-camera-centre hard cap.
pub fn resident_set(camera: &Camera) -> Vec<TileId> {
    let candidates = coverage_candidates(camera);
    let padded = dilate(&candidates, DILATION_RINGS);

    let centre = camera.pose().centre;
    let mut tiles: Vec<TileId> = padded.into_iter().collect();
    tiles.sort_by(|a, b| {
        dist2_to_centre(*a, centre)
            .partial_cmp(&dist2_to_centre(*b, centre))
            .unwrap()
    });
    tiles.truncate(RESIDENT_SET_CAP);
    tiles
}

/// Every tile whose world rect overlaps the coverage quad. The quad's AABB only
/// bounds which tiles get tested; membership is the rect-vs-quad overlap test.
fn coverage_candidates(camera: &Camera) -> HashSet<TileId> {
    let quad = camera.visible_ground_quad();
    let aabb = quad_aabb(&quad);
    let (x_range, y_range) = tile_index_range(aabb);

    let mut set = HashSet::new();
    for y in y_range {
        for x in x_range.clone() {
            let tile = TileId::new(TILE_Z, x, y);
            if rect_overlaps_quad(tile.rect(), &quad) {
                set.insert(tile);
            }
        }
    }
    set
}

/// Bounding box of the four quad points.
fn quad_aabb(quad: &[DVec2; 4]) -> Rect {
    let mut min = DVec2::splat(f64::INFINITY);
    let mut max = DVec2::splat(f64::NEG_INFINITY);
    for &p in quad {
        min = min.min(p);
        max = max.max(p);
    }
    Rect { min, max }
}

/// `2^TILE_Z` as an `f64`, for scaling normalized world coordinates to tile
/// indices.
const TILE_GRID_SIZE_F: f64 = (1u32 << TILE_Z) as f64;

/// Tile x/y index range at `TILE_Z` covering `aabb`, clamped to the valid grid.
fn tile_index_range(aabb: Rect) -> (RangeInclusive<u32>, RangeInclusive<u32>) {
    let n = TILE_GRID_SIZE_F;
    let last = (1u32 << TILE_Z) - 1;
    let clamp_index = |v: f64| (v * n).floor().clamp(0.0, last as f64) as u32;

    let x_range = clamp_index(aabb.min.x)..=clamp_index(aabb.max.x);
    let y_range = clamp_index(aabb.min.y)..=clamp_index(aabb.max.y);
    (x_range, y_range)
}

/// Separating-axis overlap test: `rect` (axis-aligned) against `quad` (convex,
/// any winding) — the rect's own x/y axes plus each of the quad's edge normals,
/// a handful of dot products rather than a general polygon clipper.
fn rect_overlaps_quad(rect: Rect, quad: &[DVec2; 4]) -> bool {
    let rect_corners = rect.corners();

    for axis in [DVec2::X, DVec2::Y]
        .into_iter()
        .chain(quad_edge_normals(quad))
    {
        let (r_min, r_max) = project(&rect_corners, axis);
        let (q_min, q_max) = project(quad, axis);
        if r_max < q_min || q_max < r_min {
            return false;
        }
    }
    true
}

/// Outward normals of `quad`'s four edges — the candidate separating axes a
/// convex quad contributes to the SAT test.
fn quad_edge_normals(quad: &[DVec2; 4]) -> impl Iterator<Item = DVec2> + '_ {
    (0..4).map(move |i| {
        let edge = quad[(i + 1) % 4] - quad[i];
        DVec2::new(-edge.y, edge.x)
    })
}

/// Min/max dot product of `points` against `axis`.
fn project(points: &[DVec2], axis: DVec2) -> (f64, f64) {
    points
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), &p| {
            let d = p.dot(axis);
            (min.min(d), max.max(d))
        })
}

/// Expands `set` by `rings` rounds of Moore-neighbourhood padding.
fn dilate(set: &HashSet<TileId>, rings: u32) -> HashSet<TileId> {
    let mut current = set.clone();
    for _ in 0..rings {
        let mut next = current.clone();
        next.extend(current.iter().flat_map(|t| t.ring()));
        current = next;
    }
    current
}

/// Squared world distance from `tile`'s rect centre to `centre` — cheap
/// ordering key for the nearest-first hard cap.
fn dist2_to_centre(tile: TileId, centre: DVec2) -> f64 {
    let r = tile.rect();
    let mid = (r.min + r.max) * 0.5;
    (mid - centre).length_squared()
}

#[cfg(test)]
mod tests {
    use glam::DVec2;

    use crate::camera::{Camera, Pose, Viewport};

    use super::*;

    fn camera_at(
        centre: DVec2,
        zoom: f64,
        bearing_deg: f64,
        pitch_deg: f64,
        w: f64,
        h: f64,
    ) -> Camera {
        Camera::new(
            Pose {
                centre,
                zoom,
                bearing: bearing_deg.to_radians(),
                pitch: pitch_deg.to_radians(),
            },
            Viewport::new(w, h),
        )
    }

    #[test]
    fn coverage_at_pitch_zero_contains_centre_tile_and_is_tight() {
        let camera = camera_at(DVec2::new(0.5, 0.5), 15.0, 0.0, 0.0, 1600.0, 900.0);
        let centre_tile = TileId::containing(camera.pose().centre, TILE_Z);
        let tiles = resident_set(&camera);

        assert!(tiles.contains(&centre_tile));
        assert!(
            tiles.len() < 40,
            "expected a tight neighbourhood at pitch 0, got {} tiles",
            tiles.len()
        );
    }

    #[test]
    fn bearing_rotation_does_not_balloon_resident_count_like_an_aabb_would() {
        let centre = DVec2::new(0.5, 0.5);
        let (w, h) = (1600.0, 900.0);
        let zoom = 15.0;

        let count0 = resident_set(&camera_at(centre, zoom, 0.0, 0.0, w, h)).len();
        let count45 = resident_set(&camera_at(centre, zoom, 45.0, 0.0, w, h)).len();

        assert!(
            count0 < RESIDENT_SET_CAP && count45 < RESIDENT_SET_CAP,
            "test needs headroom under the cap to compare counts: count0={count0} count45={count45}"
        );

        // An axis-aligned bounding box of a w x h rect rotated 45 degrees grows by
        // close to 2x in area for an elongated (non-square) viewport; quad
        // membership should stay well under that.
        let ratio = count45 as f64 / count0 as f64;
        assert!(
            ratio < 1.6,
            "resident count ballooned like a raw AABB would: count0={count0} count45={count45} ratio={ratio}"
        );
    }

    #[test]
    fn coverage_at_max_pitch_is_within_cap_and_contains_centre_tile() {
        let mut camera = camera_at(DVec2::new(0.5, 0.5), 15.0, 0.0, 0.0, 1600.0, 900.0);
        camera.pitch_by(-1e12); // saturate to MAX_PITCH_DEG via the public API

        let centre_tile = TileId::containing(camera.pose().centre, TILE_Z);
        let tiles = resident_set(&camera);

        assert!(!tiles.is_empty());
        assert!(tiles.len() <= RESIDENT_SET_CAP);
        assert!(tiles.contains(&centre_tile));
    }

    #[test]
    fn dilation_padding_grows_the_candidate_set() {
        let camera = camera_at(DVec2::new(0.5, 0.5), 15.0, 0.0, 0.0, 1600.0, 900.0);
        let candidates = coverage_candidates(&camera);
        let padded = dilate(&candidates, DILATION_RINGS);

        assert!(padded.len() > candidates.len());
        assert!(candidates.iter().all(|t| padded.contains(t)));
    }

    #[test]
    fn nearest_first_truncation_keeps_centre_tile_when_cap_bites() {
        let mut camera = camera_at(DVec2::new(0.5, 0.5), 15.0, 0.0, 0.0, 1600.0, 900.0);
        camera.pitch_by(-1e12); // saturate pitch: pushes coverage well past the cap

        let candidates = coverage_candidates(&camera);
        let padded = dilate(&candidates, DILATION_RINGS);
        assert!(
            padded.len() > RESIDENT_SET_CAP,
            "test needs the cap to actually bite: padded set is only {} tiles",
            padded.len()
        );

        let centre_tile = TileId::containing(camera.pose().centre, TILE_Z);
        let tiles = resident_set(&camera);

        assert_eq!(tiles.len(), RESIDENT_SET_CAP);
        assert!(tiles.contains(&centre_tile));
    }
}
