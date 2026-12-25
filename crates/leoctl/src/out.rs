//! Machine-readable `--json` output for `leoctl` (schema v1, `docs/ops.md` §11).
//!
//! When `--json` is enabled, result events are emitted as single-line JSON objects on stdout via
//! [`leo_obs::data_line`]. Without `--json`, [`event`] is a no-op and nothing is written to stdout.

use serde_json::{Map, Value};
use std::sync::atomic::{AtomicBool, Ordering};

/// Current schema version stamped into every `--json` event envelope.
pub(crate) const SCHEMA_VERSION: u32 = 1;

static JSON: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_json(enabled: bool) {
    JSON.store(enabled, Ordering::Relaxed);
}

pub(crate) fn json() -> bool {
    JSON.load(Ordering::Relaxed)
}

/// Wraps a JSON object of event fields with `"schema": 1` and `"event": event`.
pub(crate) fn envelope(event: &str, fields: Value) -> Value {
    let mut map = match fields {
        Value::Object(m) => m,
        other => {
            debug_assert!(false, "out::envelope expects a JSON object, got {other}");
            Map::new()
        }
    };
    map.insert("schema".into(), Value::from(SCHEMA_VERSION));
    map.insert("event".into(), Value::from(event));
    Value::Object(map)
}

/// Emit one NDJSON result event on stdout when `--json` is enabled; no-op otherwise.
pub(crate) fn event(event: &str, fields: Value) {
    if json() {
        leo_obs::data_line(envelope(event, fields));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn envelope_merges_fields_and_sets_schema_and_event() {
        let v = envelope(
            "ready",
            json!({"url": "http://127.0.0.1:18080/v1", "mode": "exclusive"}),
        );
        assert_eq!(v["schema"], json!(1));
        assert_eq!(v["event"], json!("ready"));
        assert_eq!(v["url"], json!("http://127.0.0.1:18080/v1"));
        assert_eq!(v["mode"], json!("exclusive"));
        // Single-line compact JSON when displayed.
        let s = v.to_string();
        assert!(!s.contains('\n'));
    }

    #[test]
    fn envelope_overrides_schema_and_event() {
        let v = envelope(
            "synced",
            json!({"schema": 99, "event": "wrong", "files": 3}),
        );
        assert_eq!(v["schema"], json!(1));
        assert_eq!(v["event"], json!("synced"));
        assert_eq!(v["files"], json!(3));
    }
}
