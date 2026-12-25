//! A source guard for leo-model's probes. It needs the workspace path at run time, and leo-check's audit keeps an
//! executable that holds it on the build host. So it lives here, in a CPU crate, not in leo-model's GPU test executable.

use std::path::Path;

/// Outside the `probe` modules no source can arm the tap or the stage marks, name a control kernel, change MLX's buffer
/// limits, split an encoder or toggle what the timeline records. The passive marks (`tap::stage`, `tap::half`) are
/// imported one by one: a group could hide `arm`.
#[test]
fn probe_only() {
    const PROBE_ONLY: [&str; 17] = [
        "tap::arm",
        "tap::{",
        "tap::*",
        "tap::Tap",
        "leo_mlx::stage",
        "stage::Marks",
        "stage_arm",
        "probe::arms",
        "probe::controls",
        "probe::touch",
        "probe::lagged",
        "probe::retention",
        "kernels/leo/probe",
        "set_buffer_limits",
        "set_recording",
        "set_packets",
        "encoder_split",
    ];
    fn walk(dir: &Path, seen: &mut Vec<String>) {
        for e in dir.read_dir().unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                if p.file_name().unwrap() != "probe" {
                    walk(&p, seen);
                }
            } else if p.extension().is_some_and(|s| s == "rs") {
                let t = std::fs::read_to_string(&p).unwrap();
                let name = p.to_string_lossy().into_owned();
                // The wrapper crate re-exports the switches and wraps the stage marks for the probes.
                let wrappers = ["leo-mlx/src/ops.rs", "leo-mlx/src/stage.rs"];
                if !wrappers.iter().any(|w| name.ends_with(w)) {
                    for word in PROBE_ONLY {
                        assert!(!t.contains(word), "{name} uses {word}");
                    }
                }
                seen.push(name);
            }
        }
    }
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut seen = Vec::new();
    for e in crates.read_dir().unwrap() {
        let p = e.unwrap().path();
        // leo-mlx-sys declares the bindings themselves.
        if p.join("src").is_dir() && !p.ends_with("leo-mlx-sys") {
            walk(&p.join("src"), &mut seen);
        }
    }
    for file in [
        "leo-engine/src/engine.rs",
        "leo-server/src/lib.rs",
        "leo-rank/src/serve.rs",
        "leo-rank/src/rank.rs",
        "leo-model/src/dspark/mod.rs",
    ] {
        assert!(seen.iter().any(|s| s.ends_with(file)), "{file} not checked");
    }
}
