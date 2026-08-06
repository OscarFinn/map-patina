//! Harness palette file: reads `palette.txt` from disk and delegates
//! grammar/resolution to `map_core::style_file`, so P-reload sees live edits
//! against the same file the engine embeds at compile time.

pub use map_core::style_file::LoadedPalette;
use map_core::tiles::Paint;

/// Palette file, reloaded on P — the engine's own copy in map-core.
const PALETTE_FILE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../map-core/palette.txt");

/// The built-in defaults overlaid with whatever `PALETTE_FILE` holds; missing
/// file or unparsable lines warn and fall back per row. `theme` is `None`
/// with no `theme` line — the caller then leaves the engine's current theme
/// untouched rather than resetting it.
pub fn load() -> LoadedPalette {
    let mut colors = Paint::ALL.map(|paint| paint.color());
    let mut theme = None;
    let mut theme_contrast = None;
    match std::fs::read_to_string(PALETTE_FILE) {
        Ok(text) => {
            map_core::style_file::parse(&text, &mut colors, &mut theme, &mut theme_contrast)
        }
        Err(_) => log::warn!("{PALETTE_FILE} not found - using built in palette"),
    }
    LoadedPalette {
        colors,
        theme,
        theme_contrast,
    }
}
