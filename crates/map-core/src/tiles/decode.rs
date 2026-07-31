//! Gunzip + MVT protobuf parse. Pure: takes bytes, returns a parsed reader or an
//! error — no I/O.

use std::io::Read;

use flate2::read::GzDecoder;
use mvt_reader::Reader;

/// What can go wrong turning raw tile bytes into a parsed MVT reader.
#[derive(Debug)]
pub(super) enum TileError {
    Gunzip(std::io::Error),
    Parse(mvt_reader::error::ParserError),
}

impl std::fmt::Display for TileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TileError::Gunzip(e) => write!(f, "failed to gunzip tile: {e}"),
            TileError::Parse(e) => write!(f, "failed to parse MVT tile: {e}"),
        }
    }
}

/// Gunzips `bytes` (tiles are served gzip-compressed) and parses the result as a
/// Mapbox Vector Tile.
pub(super) fn decode(bytes: &[u8]) -> Result<Reader, TileError> {
    let mut gunzipped = Vec::new();
    GzDecoder::new(bytes)
        .read_to_end(&mut gunzipped)
        .map_err(TileError::Gunzip)?;
    Reader::new(gunzipped).map_err(TileError::Parse)
}
