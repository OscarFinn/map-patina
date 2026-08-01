//! Resident-tile computation: which tiles, across zoom levels, the camera's
//! current view should have loaded this frame.

use std::collections::HashSet;
use std::ops::RangeInclusive;

use glam::DVec2;

use crate::camera::Camera;

use super::id::{Rect, TILE_Z, TileId};

/// Hard cap on resident tile count: bounds worst-case per-frame tile load/draw
/// work regardless of how far coverage reaches at high pitch. Bounds the view
/// cover only; the always-resident padding block (see `PADDING_Z`) rides on
/// top, adding at most 9 more.
pub(crate) const RESIDENT_SET_CAP: usize = 96;

/// Zoom level of the always-resident padding block. Coarse enough that a
/// cached tile here (16k x 16k world subdivisions) is a plausible fallback
/// under any view, so the streaming-fallback ancestor chain is never empty.
const PADDING_Z: u32 = 11;

/// The tiles the camera should have resident this frame: a root cover at the
/// coarsest zoom the view needs, refined per child where distance demands
/// finer, then a nearest-to-camera-centre hard cap, plus an always-resident
/// coarse padding block.
pub fn resident_set(camera: &Camera) -> Vec<TileId> {
    let quad = camera.visible_ground_quad();
    let quad_depth = quad
        .iter()
        .map(|&corner| camera.ground_point_depth(corner))
        .fold(f64::NEG_INFINITY, f64::max);

    let z = zoom_for_depth(camera, quad_depth);

    let candidates = coverage_candidates(quad, z);

    let mut tiles: Vec<TileId> = candidates.iter().copied().collect();
    for &root in &candidates {
        additive_descent(camera, quad, root, &mut tiles);
    }

    let centre = camera.pose().centre;
    tiles.sort_by(|a, b| {
        dist2_to_centre(*a, centre)
            .partial_cmp(&dist2_to_centre(*b, centre))
            .unwrap()
    });
    tiles.truncate(RESIDENT_SET_CAP);

    let mut present: HashSet<TileId> = tiles.iter().copied().collect();
    for padding in padding_block(centre) {
        if present.insert(padding) {
            tiles.push(padding);
        }
    }
    tiles
}

/// The `PADDING_Z` tile containing `centre` plus its up to 8 neighbours (a
/// 3x3 block). Neighbours past the grid edge are omitted, not wrapped.
fn padding_block(centre: DVec2) -> Vec<TileId> {
    let mid = TileId::containing(centre, PADDING_Z);
    let last = (1i64 << PADDING_Z) - 1;

    let mut block = Vec::with_capacity(9);
    for dy in -1..=1i64 {
        for dx in -1..=1i64 {
            let x = mid.x as i64 + dx;
            let y = mid.y as i64 + dy;
            if (0..=last).contains(&x) && (0..=last).contains(&y) {
                block.push(TileId::new(PADDING_Z, x as u32, y as u32));
            }
        }
    }
    block
}

/// Adds to `out` the children of `tile` (recursively) whose own area needs
/// finer detail than `tile` provides. Additive: `tile` stays covered as drawn;
/// a child enters only on its own account, so fine tiles appear exactly where
/// distance demands them and nowhere else.
fn additive_descent(camera: &Camera, quad: [DVec2; 4], tile: TileId, out: &mut Vec<TileId>) {
    for child in tile.children() {
        if !rect_overlaps_quad(child.rect(), &quad) {
            continue;
        }
        let child_required_z = required_z(camera, child);
        if child_required_z > tile.z {
            out.push(child);
        }
        if child_required_z > child.z {
            additive_descent(camera, quad, child, out);
        }
    }
}

/// The finest zoom any part of `tile`'s area needs: decided by its nearest
/// corner (depth is linear over the ground plane, so the rect's minimum depth
/// is at a corner).
fn required_z(camera: &Camera, tile: TileId) -> u32 {
    let corners = tile.rect().corners();
    let depth = corners
        .iter()
        .map(|&corner| camera.ground_point_depth(corner))
        .fold(f64::INFINITY, f64::min);

    zoom_for_depth(camera, depth)
}

/// Band feel knob: added to effective zoom before flooring. 0.5 rounds to the
/// nearest level; toward 1.0 the far field runs finer, toward 0.0 cheaper.
/// `pub(crate)`: the desktop LOD readout prints it alongside the effective
/// zoom it's added to.
pub(crate) const LOD_BIAS: f64 = 0.7;
/// Depth floor as a fraction of centre depth: keeps the log finite for ground
/// points at or behind the eye plane (they resolve to the finest zoom).
const DEPTH_FLOOR_FRAC: f64 = 1e-3;

/// Fractional zoom the world at `depth` deserves, before the band bias and
/// flooring: camera zoom minus one level per depth doubling past the screen
/// centre. `pub(crate)`: shared with the desktop LOD readout so it reports the
/// exact value `zoom_for_depth` bands on, not a reimplementation of it.
pub(crate) fn effective_zoom(camera: &Camera, depth: f64) -> f64 {
    let depth = depth.max(DEPTH_FLOOR_FRAC * camera.centre_depth());
    camera.pose().zoom - (depth / camera.centre_depth()).log2()
}

/// Zoom level the world at `depth` deserves: `effective_zoom` plus the band
/// bias, floored and clamped to the tile pyramid.
fn zoom_for_depth(camera: &Camera, depth: f64) -> u32 {
    (effective_zoom(camera, depth) + LOD_BIAS)
        .floor()
        .clamp(0.0, TILE_Z as f64) as u32
}

/// Every `z`-level tile whose world rect overlaps the coverage quad. The
/// quad's AABB only bounds which tiles get tested; membership is the
/// rect-vs-quad overlap test.
fn coverage_candidates(quad: [DVec2; 4], z: u32) -> HashSet<TileId> {
    let aabb = quad_aabb(&quad);
    let (x_range, y_range) = tile_index_range(aabb, z);

    let mut set = HashSet::new();
    for y in y_range {
        for x in x_range.clone() {
            let tile = TileId::new(z, x, y);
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

/// Tile x/y index range at `z` covering `aabb`, clamped to the valid grid.
fn tile_index_range(aabb: Rect, z: u32) -> (RangeInclusive<u32>, RangeInclusive<u32>) {
    let n = (1u32 << z) as f64;
    let last = (1u32 << z) - 1;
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

/// Squared world distance from `tile`'s rect centre to `centre` — cheap
/// ordering key for the nearest-first hard cap.
fn dist2_to_centre(tile: TileId, centre: DVec2) -> f64 {
    let r = tile.rect();
    let mid = (r.min + r.max) * 0.5;
    (mid - centre).length_squared()
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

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

    fn max_pitch(camera: &mut Camera) {
        camera.pitch_by(-1e12); // saturate to MAX_PITCH_DEG via the public API
    }

    #[test]
    fn pitch_zero_cover_is_uniformly_finest_and_matches_plain_coverage() {
        let camera = camera_at(DVec2::new(0.5, 0.5), 14.5, 0.0, 0.0, 400.0, 800.0);
        let tiles = resident_set(&camera);
        let cover: HashSet<TileId> = tiles.iter().copied().collect();

        let padding: HashSet<TileId> = padding_block(camera.pose().centre).into_iter().collect();
        assert!(cover.difference(&padding).all(|t| t.z == TILE_Z));

        // With no pitch there is nothing to band: the cover must be exactly
        // the finest-level coverage of the view quad plus the padding block,
        // nothing else added.
        let plain = coverage_candidates(camera.visible_ground_quad(), TILE_Z);
        let expected: HashSet<TileId> = plain.union(&padding).copied().collect();
        assert_eq!(cover, expected);
        assert_eq!(tiles.len(), cover.len(), "no duplicates");
    }

    #[test]
    fn max_pitch_cover_spans_the_expected_bands() {
        let mut camera = camera_at(DVec2::new(0.5, 0.5), 14.5, 0.0, 0.0, 400.0, 800.0);
        max_pitch(&mut camera);
        let tiles = resident_set(&camera);

        let zs: HashSet<u32> = tiles.iter().map(|t| t.z).collect();
        for z in [13, 14, 15] {
            assert!(zs.contains(&z), "band z{z} missing: bands present {zs:?}");
        }
        assert!(zs.iter().all(|&z| z <= TILE_Z));
    }

    #[test]
    fn every_fine_tile_is_individually_justified_and_inside_the_cover() {
        let mut camera = camera_at(DVec2::new(0.5, 0.5), 14.5, 0.0, 30.0, 400.0, 800.0);
        max_pitch(&mut camera);
        let tiles = resident_set(&camera);

        let cover: HashSet<TileId> = tiles.iter().copied().collect();
        assert_eq!(tiles.len(), cover.len(), "no duplicates");

        // The view-cover invariants below exclude the padding block: padding
        // rides outside the cover by design (beyond-screen, unchained).
        let padding: HashSet<TileId> = padding_block(camera.pose().centre).into_iter().collect();
        let root_z = tiles
            .iter()
            .filter(|t| !padding.contains(t))
            .map(|t| t.z)
            .min()
            .unwrap();
        let quad = camera.visible_ground_quad();
        for &tile in &tiles {
            if padding.contains(&tile) {
                continue;
            }
            assert!(
                rect_overlaps_quad(tile.rect(), &quad),
                "{tile:?} does not overlap the view"
            );
            if tile.z > root_z {
                // Emitted on its own account: its area needs at least its
                // own level, and its parent is in the cover beneath it.
                assert!(required_z(&camera, tile) >= tile.z, "{tile:?} unjustified");
                assert!(
                    cover.contains(&tile.parent().unwrap()),
                    "{tile:?} has no parent in the cover"
                );
            }
        }
    }

    #[test]
    fn overzoomed_camera_stays_uniformly_at_the_data_ceiling() {
        let mut camera = camera_at(DVec2::new(0.5, 0.5), 18.0, 0.0, 0.0, 400.0, 800.0);
        max_pitch(&mut camera);
        let tiles = resident_set(&camera);

        assert!(!tiles.is_empty());
        let padding: HashSet<TileId> = padding_block(camera.pose().centre).into_iter().collect();
        assert!(
            tiles
                .iter()
                .filter(|t| !padding.contains(t))
                .all(|t| t.z == TILE_Z)
        );
    }

    #[test]
    fn bearing_rotation_does_not_balloon_resident_count_like_an_aabb_would() {
        let centre = DVec2::new(0.5, 0.5);
        // Large viewport so counts are big enough that the ratio measures
        // membership shape rather than per-tile quantisation noise.
        let (w, h) = (3200.0, 1800.0);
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
    fn cover_respects_the_cap_and_keeps_the_centre_tile() {
        // A very wide viewport at max pitch is the worst case the cap guards.
        let mut camera = camera_at(DVec2::new(0.5, 0.5), 14.5, 0.0, 0.0, 4000.0, 800.0);
        max_pitch(&mut camera);
        let tiles = resident_set(&camera);

        assert!(!tiles.is_empty());
        // The cap bounds the view cover; the padding block rides on top.
        let padding_len = padding_block(camera.pose().centre).len();
        assert!(tiles.len() <= RESIDENT_SET_CAP + padding_len);
        assert!(tiles.contains(&TileId::containing(camera.pose().centre, TILE_Z)));
    }

    #[test]
    fn padding_block_is_always_resident_at_pitch_zero_and_max_pitch() {
        let centre = DVec2::new(0.5, 0.5);
        let mut pitched = camera_at(centre, 14.5, 0.0, 0.0, 400.0, 800.0);
        max_pitch(&mut pitched);

        for camera in [camera_at(centre, 14.5, 0.0, 0.0, 400.0, 800.0), pitched] {
            let tiles: HashSet<TileId> = resident_set(&camera).into_iter().collect();
            let expected: HashSet<TileId> =
                padding_block(camera.pose().centre).into_iter().collect();
            assert!(
                expected.is_subset(&tiles),
                "padding block missing from resident set at pitch {}",
                camera.pose().pitch
            );
        }
    }

    #[test]
    fn padding_block_is_the_clamped_3x3_neighbourhood_of_the_centre() {
        let centre = DVec2::new(0.5, 0.5);
        let mid = TileId::containing(centre, PADDING_Z);
        let interior: HashSet<TileId> = padding_block(centre).into_iter().collect();
        let expected: HashSet<TileId> = (-1..=1i64)
            .flat_map(|dy| (-1..=1i64).map(move |dx| (dx, dy)))
            .map(|(dx, dy)| {
                TileId::new(
                    PADDING_Z,
                    (mid.x as i64 + dx) as u32,
                    (mid.y as i64 + dy) as u32,
                )
            })
            .collect();
        assert_eq!(interior, expected);
        assert_eq!(interior.len(), 9);

        // Near the world origin the block clamps: fewer tiles, none wrapped
        // to the opposite edge.
        let corner = padding_block(DVec2::new(0.0, 0.0));
        assert_eq!(corner.len(), 4);
        assert!(corner.iter().all(|t| t.x <= 1 && t.y <= 1));
    }

    #[test]
    fn padding_dedups_when_it_coincides_with_the_view_cover() {
        // Zoom chosen so the coarse root lands exactly at PADDING_Z: the view
        // cover and the padding block are drawn from the same grid around
        // the same centre, so they are expected to overlap.
        let camera = camera_at(DVec2::new(0.5, 0.5), 10.5, 0.0, 0.0, 400.0, 300.0);
        let quad = camera.visible_ground_quad();
        let quad_depth = quad
            .iter()
            .map(|&corner| camera.ground_point_depth(corner))
            .fold(f64::NEG_INFINITY, f64::max);
        let z = zoom_for_depth(&camera, quad_depth);
        assert_eq!(
            z, PADDING_Z,
            "test setup expects the cover root at PADDING_Z"
        );

        let plain = coverage_candidates(quad, PADDING_Z);
        let padding: HashSet<TileId> = padding_block(camera.pose().centre).into_iter().collect();
        assert!(
            plain.intersection(&padding).next().is_some(),
            "test setup expects the cover and padding block to overlap"
        );

        let tiles = resident_set(&camera);
        let cover: HashSet<TileId> = tiles.iter().copied().collect();
        assert_eq!(tiles.len(), cover.len(), "no duplicates");
    }

    #[test]
    fn nearest_cached_ancestor_finds_a_padding_tile_when_nothing_else_is_cached() {
        // Mirrors render::nearest_cached_ancestor's parent walk, reproduced
        // locally: that fn is private to render/mod.rs, which is out of
        // scope for this change.
        fn nearest_cached_ancestor(
            id: TileId,
            is_cached: &impl Fn(TileId) -> bool,
        ) -> Option<TileId> {
            let mut cur = id.parent();
            while let Some(ancestor) = cur {
                if is_cached(ancestor) {
                    return Some(ancestor);
                }
                cur = ancestor.parent();
            }
            None
        }

        let centre = DVec2::new(0.5, 0.5);
        let fine = TileId::containing(centre, TILE_Z);
        let mid = TileId::containing(centre, PADDING_Z);
        assert!(padding_block(centre).contains(&mid));

        let found = nearest_cached_ancestor(fine, &|id| id == mid);
        assert_eq!(found, Some(mid));
    }
}
