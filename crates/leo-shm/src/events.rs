//! Where the holder's and the sender's JSON events go: stdout (the default, `leo lease-hold` over ssh), or a file
//! that a holder inside `leoctl hold` appends to. One sink per process.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;

static SINK: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Sends the events that follow to `path` (appended, one JSON object per line); `None`: stdout.
pub(crate) fn set(path: Option<PathBuf>) {
    *SINK.lock().expect("event sink") = path;
}

/// One JSON object per line.
pub(crate) fn emit(v: serde_json::Value) {
    let sink = SINK.lock().expect("event sink").clone();
    let Some(path) = sink else {
        leo_obs::data_line(v);
        return;
    };
    let line = format!("{v}\n");
    let written = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut f| f.write_all(line.as_bytes()));
    if let Err(e) = written {
        tracing::warn!("events: {}: {e}", path.display());
    }
}
