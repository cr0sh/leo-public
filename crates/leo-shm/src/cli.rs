//! The `leo-shmd` command line: manifests and conversions of a rank's weights. (A segment is held by
//! [`crate::scoped`].)
//!
//! ```text
//!     leo-shmd repack --shard DIR --out MANIFEST
//!     leo-shmd hf-plan --hf SNAP --rank R [--size N] [--layout F] [--check]
//!     leo-shmd hf-manifest --hf SNAP --rank R [--size N] [--layout F] --model-dir-name NAME --out (F | -)
//!     leo-shmd hf-digest --hf SNAP --rank R [--size N] [--layout F] [--only P,...] [--threads T] --out TSV
//!     leo-shmd hf-meta --hf SNAP [--size N] --out DIR [--expect CONFIG]
//! ```
//!
//! Exit codes: 0 done, 1 failed (bad arguments included).

use crate::{hf, repack};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "leo-shmd",
    about = "Plans the manifests of a model's weight segments (KSHMW01) and converts HF snapshots"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Plan a manifest from a rank's model dir (safetensors headers only)
    Repack(repack::RepackArgs),
    /// Plan a rank's conversion from an HF snapshot (headers only) and log its summary
    HfPlan(hf::HfPlanArgs),
    /// Write a rank's manifest for a segment converted from an HF snapshot
    HfManifest(hf::HfManifestArgs),
    /// Per-tensor SHA-256 of a rank converted from an HF snapshot
    HfDigest(hf::HfDigestArgs),
    /// Write the metadata dir (config.json, tokenizer files, provenance.json) of an HF snapshot
    HfMeta(hf::HfMetaArgs),
}

/// Runs `leo-shmd` with `args` (`args[0]` is the program name clap shows); returns the exit code.
pub fn run(args: impl IntoIterator<Item = std::ffi::OsString>) -> i32 {
    let cli = match Cli::try_parse_from(args) {
        Ok(c) => c,
        Err(e) => {
            let code = if e.use_stderr() { 1 } else { 0 };
            let _ = e.print();
            return code;
        }
    };
    // logs to stderr (stdout carries `--out -`); traces when leo.toml has [observability]
    leo_obs::init("leo-shmd", None);
    let (name, r) = match cli.cmd {
        Cmd::Repack(a) => ("repack", repack::repack(&a)),
        Cmd::HfPlan(a) => ("hf-plan", hf::hf_plan(&a)),
        Cmd::HfManifest(a) => ("hf-manifest", hf::hf_manifest(&a)),
        Cmd::HfDigest(a) => ("hf-digest", hf::hf_digest(&a)),
        Cmd::HfMeta(a) => ("hf-meta", hf::hf_meta(&a)),
    };
    let code = match r {
        Ok(()) => 0,
        Err(e) => {
            tracing::error!(target: "leo_shmd", "leo-shmd {name}: {e:#}");
            1
        }
    };
    leo_obs::shutdown(std::time::Duration::from_secs(2));
    code
}
