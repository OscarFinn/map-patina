//! Checkerboard test mesh: flat-shaded quads standing in for real map content.
//!
//! Vertex positions are mesh-local: offsets from `ANCHOR_LON_DEG`/`ANCHOR_LAT_DEG` in
//! the same normalized Web Mercator units as world space, so placing the mesh is a
//! translation, no scale.

use std::f64::consts::PI;

use glam::DVec2;

use crate::camera::lng_lat_to_world;

/// Checkerboard anchor (WGS84 degrees): central London.
pub const ANCHOR_LON_DEG: f64 = -0.1276;
pub const ANCHOR_LAT_DEG: f64 = 51.5072;

/// Grid side length, metres (grid is square).
pub const EXTENT_M: f64 = 10_000.0;
/// Cell side length, metres.
pub const CELL_SIZE_M: f64 = 100.0;

/// Web Mercator sphere radius (WGS84 semi-major axis), metres.
const EARTH_RADIUS_M: f64 = 6_378_137.0;

/// Checkerboard tones.
pub const COLOR_A: [f32; 3] = [50.0 / 255.0, 160.0 / 255.0, 120.0 / 255.0];
pub const COLOR_B: [f32; 3] = [125.0 / 225.0, 63.0 / 255.0, 43.0 / 255.0];

/// Cells per side of the grid.
pub fn cells_per_side() -> usize {
    (EXTENT_M / CELL_SIZE_M).round() as usize
}

/// Web Mercator's local scale at `lat_deg`: normalized world units per metre of ground
/// distance. Conformal projection, so this is uniform in x and y at a given latitude.
fn world_units_per_metre(lat_deg: f64) -> f64 {
    1.0 / (2.0 * PI * EARTH_RADIUS_M * lat_deg.to_radians().cos())
}

/// Cell side length in world units, at the anchor's latitude.
fn cell_size_world() -> f64 {
    CELL_SIZE_M * world_units_per_metre(ANCHOR_LAT_DEG)
}

/// Half the grid's side length in world units.
fn half_extent_world() -> f64 {
    cells_per_side() as f64 * cell_size_world() / 2.0
}

/// Anchor world position (normalized Web Mercator).
pub fn anchor_world() -> DVec2 {
    lng_lat_to_world(ANCHOR_LON_DEG, ANCHOR_LAT_DEG)
}

/// Checkerboard vertex: mesh-local position + a flat per-cell colour.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub pos: [f32; 2],
    pub color: [f32; 3],
}

/// Checkerboard geometry, ready for a vertex/index buffer.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

/// Builds the checkerboard: `cells_per_side() x cells_per_side()` grid, centred on the
/// anchor. Each cell is an independent quad (no vertices shared across cells), so
/// adjacent cells never blend colour across their shared edge.
pub fn generate() -> Mesh {
    let n = cells_per_side();
    let cell = cell_size_world();
    let half = half_extent_world();

    let mut vertices = Vec::with_capacity(n * n * 4);
    let mut indices = Vec::with_capacity(n * n * 6);

    for j in 0..n {
        for i in 0..n {
            let color = if (i + j) % 2 == 0 { COLOR_A } else { COLOR_B };
            let x0 = -half + i as f64 * cell;
            let y0 = -half + j as f64 * cell;
            let x1 = x0 + cell;
            let y1 = y0 + cell;

            let base = vertices.len() as u32;
            vertices.push(Vertex {
                pos: [x0 as f32, y0 as f32],
                color,
            });
            vertices.push(Vertex {
                pos: [x1 as f32, y0 as f32],
                color,
            });
            vertices.push(Vertex {
                pos: [x1 as f32, y1 as f32],
                color,
            });
            vertices.push(Vertex {
                pos: [x0 as f32, y1 as f32],
                color,
            });

            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    Mesh { vertices, indices }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_and_index_counts_match_grid_size() {
        let mesh = generate();
        let n = cells_per_side();
        assert_eq!(mesh.vertices.len(), n * n * 4);
        assert_eq!(mesh.indices.len(), n * n * 6);
    }

    #[test]
    fn local_coords_are_centred_on_anchor_and_bounded_by_extent() {
        let mesh = generate();
        let half = half_extent_world();

        let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
        for v in &mesh.vertices {
            min_x = min_x.min(v.pos[0] as f64);
            max_x = max_x.max(v.pos[0] as f64);
            min_y = min_y.min(v.pos[1] as f64);
            max_y = max_y.max(v.pos[1] as f64);
        }

        let eps = half * 1e-5;
        assert!((min_x + half).abs() < eps, "min_x={min_x} half={half}");
        assert!((max_x - half).abs() < eps, "max_x={max_x} half={half}");
        assert!((min_y + half).abs() < eps, "min_y={min_y} half={half}");
        assert!((max_y - half).abs() < eps, "max_y={max_y} half={half}");

        // Symmetric about the anchor (mesh-local origin), not shifted to one side.
        assert!((min_x + max_x).abs() < eps);
        assert!((min_y + max_y).abs() < eps);
    }

    #[test]
    fn cells_alternate_between_the_two_configured_tones() {
        let mesh = generate();
        let n = cells_per_side();
        let cell_color = |i: usize, j: usize| mesh.vertices[(j * n + i) * 4].color;

        for j in 0..n {
            for i in 0..n {
                let start = (j * n + i) * 4;
                let expected = if (i + j) % 2 == 0 { COLOR_A } else { COLOR_B };
                assert!(
                    mesh.vertices[start..start + 4]
                        .iter()
                        .all(|v| v.color == expected),
                    "cell ({i},{j}) is not flat-shaded {expected:?}"
                );

                if i + 1 < n {
                    assert_ne!(
                        cell_color(i, j),
                        cell_color(i + 1, j),
                        "({i},{j}) vs right neighbour"
                    );
                }
                if j + 1 < n {
                    assert_ne!(
                        cell_color(i, j),
                        cell_color(i, j + 1),
                        "({i},{j}) vs below neighbour"
                    );
                }
            }
        }
    }

    #[test]
    fn indices_are_in_range_and_triangle_count_matches_quad_count() {
        let mesh = generate();
        let n = cells_per_side();
        assert_eq!(mesh.indices.len() / 3, n * n * 2);
        for &idx in &mesh.indices {
            assert!((idx as usize) < mesh.vertices.len());
        }
        for tri in mesh.indices.chunks(3) {
            let (a, b, c) = (tri[0], tri[1], tri[2]);
            assert!(a != b && b != c && a != c, "degenerate triangle {tri:?}");
        }
    }
}
