//! Integration coverage over the real bundled tile set, when it's present on
//! this machine. Skips cleanly (prints and returns, doesn't fail) when it
//! isn't — CI has no tiles.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use map_core::tiles::{DiskTileSource, LoadOutcome, TileId, TileSource};

mod common;
use common::wait_for_all;

/// Generous bound for the whole sample on the real worker pool: nowhere near
/// the expected total decode time, just a backstop against a genuine hang.
const SAMPLE_TIMEOUT: Duration = Duration::from_secs(30);

/// `PATINA_TILE_DIR` if set, else the bundled tile directory the desktop
/// harness also defaults to.
fn tile_dir() -> PathBuf {
    std::env::var("PATINA_TILE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../patina-map-spike/tiles-data")
        })
}

/// How many tiles to sample: enough to be a meaningful timing/count signal
/// without the test taking noticeably longer than the rest of the suite.
const SAMPLE_SIZE: usize = 24;

#[test]
fn decodes_a_sample_of_the_bundled_zoom_15_set() {
    let dir = tile_dir();
    let z_dir = dir.join(map_core::tiles::TILE_Z.to_string());
    let Ok(entries) = std::fs::read_dir(&z_dir) else {
        eprintln!(
            "skipping: bundled tile dir not found at {z_dir:?} \
             (set PATINA_TILE_DIR, or run from a checkout with patina-map-spike alongside map-patina)"
        );
        return;
    };

    let mut tiles: Vec<TileId> = entries
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let stem = name.strip_suffix(".pbf")?;
            let (x, y) = stem.split_once('_')?;
            Some(TileId::new(
                map_core::tiles::TILE_Z,
                x.parse().ok()?,
                y.parse().ok()?,
            ))
        })
        .collect();
    tiles.sort();
    assert!(
        !tiles.is_empty(),
        "tile dir {z_dir:?} exists but has no .pbf files"
    );

    let source = DiskTileSource::new(dir);
    let sample: Vec<TileId> = tiles.into_iter().take(SAMPLE_SIZE).collect();

    let mut decoded = 0usize;
    let mut fill_vertices = 0usize;
    let mut fill_indices = 0usize;
    let mut line_vertices = 0usize;
    let mut line_indices = 0usize;
    let mut failed = Vec::new();

    let start = Instant::now();
    // Issue every request up front — this is exactly the concurrency the real
    // pool exists for — then wait for the whole batch, however completions
    // happen to land across the worker threads.
    for tile in &sample {
        source.request(*tile);
    }
    let results = wait_for_all(&source, &sample, SAMPLE_TIMEOUT);
    for tile in &sample {
        match results
            .get(tile)
            .expect("every requested tile must deliver")
        {
            LoadOutcome::Loaded(mesh) => {
                decoded += 1;
                fill_vertices += mesh.fill.vertices.len();
                fill_indices += mesh.fill.indices.len();
                line_vertices += mesh.line.vertices.len();
                line_indices += mesh.line.indices.len();
            }
            LoadOutcome::Absent => failed.push(*tile),
            LoadOutcome::Transient => {
                panic!("DiskTileSource must never produce Transient (tile {tile:?})")
            }
        }
    }
    let elapsed = start.elapsed();

    println!("--- real bundled tile sample stats ---");
    println!("tiles sampled:          {}", sample.len());
    println!("decoded ok:             {decoded}");
    println!("decode failures:        {}", failed.len());
    println!("fill vertices/indices:  {fill_vertices}/{fill_indices}");
    println!("line vertices/indices:  {line_vertices}/{line_indices}");
    println!(
        "wall time:              {:.3}s ({:.3}ms/tile avg)",
        elapsed.as_secs_f64(),
        elapsed.as_secs_f64() * 1000.0 / decoded.max(1) as f64
    );

    assert!(
        failed.is_empty(),
        "tiles that failed to decode/tessellate: {failed:?}"
    );
    assert_eq!(decoded, sample.len());
}
