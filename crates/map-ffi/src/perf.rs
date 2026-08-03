//! File-only sink for per-frame `PATINA_PERF` lines. Global rather than
//! per-`MapEngine`: one process runs one sink, and it must survive an
//! engine destroy/recreate cycle (engine-death recovery) unbroken.
//! Never falls back to the logger — Oscar's standing rule: per-frame
//! console prints are unusable volume, only a file is analysable.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::sync::Mutex;

static PERF_LOG: Mutex<Option<BufWriter<File>>> = Mutex::new(None);

/// Opens (truncating) `path` as the perf sink, replacing any previous one.
pub(crate) fn set_perf_log_path(path: &str) -> io::Result<()> {
    let file = File::create(path)?;
    *PERF_LOG.lock().unwrap() = Some(BufWriter::new(file));
    Ok(())
}

/// Writes one line to the perf sink; a silent no-op until a path is set.
pub(crate) fn perf_line(args: std::fmt::Arguments) {
    let mut guard = PERF_LOG.lock().unwrap();
    if let Some(w) = guard.as_mut() {
        let _ = writeln!(w, "{args}");
        let _ = w.flush();
    }
}
