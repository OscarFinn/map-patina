//! Harness-only synthetic patina field: a hex lattice around the camera
//! centre, cycled by the `C` keybind (`app.rs`) via `Engine::set_patina_cells`
//! directly — no FFI involved, this never crosses the boundary the app does.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use glam::DVec2;

use map_core::camera::{Camera, world_units_per_metre, world_y_to_lat};
use map_core::render::{Engine, PatinaCell};

/// Lattice coverage radius, ground metres: cells whose centre falls outside
/// this are skipped, giving a roughly circular field around the camera.
const COVERAGE_RADIUS_M: f64 = 3_000.0;
/// Hex edge length (== circumradius for a regular hexagon), ground metres.
const HEX_EDGE_M: f64 = 180.0;
/// Noise mode's per-cell strength is `hash(row, col) % this`, capped under
/// 256 so it fits a u8.
const NOISE_MODULUS: u64 = 256;

/// `C` keybind cycle state: off -> gradient -> noise -> off.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Mode {
    #[default]
    Off,
    Gradient,
    Noise,
}

impl Mode {
    fn next(self) -> Self {
        match self {
            Mode::Off => Mode::Gradient,
            Mode::Gradient => Mode::Noise,
            Mode::Noise => Mode::Off,
        }
    }
}

/// Advances `mode` to its next state and applies the corresponding field to
/// `engine` — off clears, gradient/noise rebuild the lattice fresh (the
/// lattice is centred on `camera`'s current pose, so a press after panning
/// recentres it). Logs the new mode.
pub fn cycle(mode: &mut Mode, engine: &mut Engine, camera: &Camera) {
    *mode = mode.next();
    log::info!("patina demo field: {mode:?}");
    let cells = match *mode {
        Mode::Off => Vec::new(),
        Mode::Gradient => build_lattice(camera, gradient_strength),
        Mode::Noise => build_lattice(camera, noise_strength),
    };
    engine.set_patina_cells(&cells);
}

/// Strength 255 at the lattice centre, falling linearly to 0 at
/// `COVERAGE_RADIUS_M`.
fn gradient_strength(_row: i64, _col: i64, dist_m: f64) -> u8 {
    let t = (1.0 - dist_m / COVERAGE_RADIUS_M).clamp(0.0, 1.0);
    (t * 255.0).round() as u8
}

/// Stable per-cell hash of its lattice indices -> 0-255. Not meant to
/// resemble real noise, just a repeatable, uncorrelated-looking value per
/// cell so a redraw and a mode-cycle-back-to-noise look the same.
fn noise_strength(row: i64, col: i64, _dist_m: f64) -> u8 {
    let mut hasher = DefaultHasher::new();
    (row, col).hash(&mut hasher);
    (hasher.finish() % NOISE_MODULUS) as u8
}

/// Builds a regular pointy-top hex lattice covering `COVERAGE_RADIUS_M`
/// around `camera`'s current centre, each cell's strength from
/// `strength_fn(row, col, dist_m)`. Ground metres convert to world units via
/// `world_units_per_metre` at the centre's latitude (locally flat at this
/// scale — no per-cell reprojection needed).
fn build_lattice(camera: &Camera, strength_fn: impl Fn(i64, i64, f64) -> u8) -> Vec<PatinaCell> {
    let centre = camera.pose().centre;
    let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));

    // Pointy-top axial spacing: `sqrt(3) * edge` between columns in the same
    // row, `1.5 * edge` between rows, alternate rows offset half a column.
    let col_spacing_m = 3f64.sqrt() * HEX_EDGE_M;
    let row_spacing_m = 1.5 * HEX_EDGE_M;

    let max_row = (COVERAGE_RADIUS_M / row_spacing_m).ceil() as i64;
    let max_col = (COVERAGE_RADIUS_M / col_spacing_m).ceil() as i64 + 1;

    let mut cells = Vec::new();
    for row in -max_row..=max_row {
        let row_offset_m = if row.rem_euclid(2) != 0 {
            col_spacing_m / 2.0
        } else {
            0.0
        };
        for col in -max_col..=max_col {
            let x_m = col as f64 * col_spacing_m + row_offset_m;
            let y_m = row as f64 * row_spacing_m;
            let dist_m = x_m.hypot(y_m);
            if dist_m > COVERAGE_RADIUS_M {
                continue;
            }
            cells.push(PatinaCell {
                ring: hex_ring(centre, world_per_m, x_m, y_m),
                strength: strength_fn(row, col, dist_m),
            });
        }
    }
    cells
}

/// One pointy-top hexagon's boundary ring (world coords) centred `x_m`/`y_m`
/// ground metres (east/north) from `centre`.
fn hex_ring(centre: DVec2, world_per_m: f64, x_m: f64, y_m: f64) -> Vec<[f64; 2]> {
    (0..6)
        .map(|i| {
            let angle = (90.0 - 60.0 * i as f64).to_radians(); // first vertex due north
            let vx_m = x_m + HEX_EDGE_M * angle.cos();
            let vy_m = y_m + HEX_EDGE_M * angle.sin();
            // World Y increases south; `vy_m` is north-positive, so it
            // subtracts rather than adds.
            [centre.x + vx_m * world_per_m, centre.y - vy_m * world_per_m]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use map_core::camera::{Pose, Viewport};

    fn test_camera() -> Camera {
        Camera::new(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 15.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            Viewport::new(400.0, 800.0),
        )
    }

    #[test]
    fn lattice_cell_count_is_in_the_intended_range() {
        let cells = build_lattice(&test_camera(), gradient_strength);
        assert!(
            (200..=400).contains(&cells.len()),
            "expected 200-400 cells, got {}",
            cells.len()
        );
    }

    #[test]
    fn gradient_is_max_at_centre_and_zero_at_the_rim() {
        assert_eq!(gradient_strength(0, 0, 0.0), 255);
        assert_eq!(gradient_strength(0, 0, COVERAGE_RADIUS_M), 0);
    }

    #[test]
    fn noise_is_stable_for_the_same_cell() {
        assert_eq!(noise_strength(3, -2, 0.0), noise_strength(3, -2, 999.0));
    }

    #[test]
    fn every_cell_ring_has_six_points_and_the_lattice_is_centred_on_the_camera() {
        let camera = test_camera();
        let cells = build_lattice(&camera, gradient_strength);
        assert!(cells.iter().all(|c| c.ring.len() == 6));

        // The centre cell (row 0, col 0) is included and sits at the camera's
        // own centre.
        let centre = camera.pose().centre;
        let centre_cell_present = cells.iter().any(|c| {
            let cx: f64 = c.ring.iter().map(|p| p[0]).sum::<f64>() / 6.0;
            let cy: f64 = c.ring.iter().map(|p| p[1]).sum::<f64>() / 6.0;
            (cx - centre.x).abs() < 1e-9 && (cy - centre.y).abs() < 1e-9
        });
        assert!(centre_cell_present, "no cell centred exactly on the camera");
    }
}
