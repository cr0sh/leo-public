//! Whether a serve launch takes image input, and where rank 0 loads the vision encoder from. Both ranks decide it
//! alike, from what they share: the flags (`leoctl serve -- ARGS` gives both the same), leo.toml (synced, so the same
//! text) and the model dir's `provenance.json` (each host's copy, both checked against the same segment). [`choose`]
//! reads no file; only rank 0 then checks its source ([`VisionChoice::check_rank0`]) and loads it. The ranks confirm
//! they agree with [`VisionChoice::agreement_digest`], which holds no path (the hosts' homes may differ).
//!
//! | flags | model dir | vision |
//! |---|---|---|
//! | `--no-vision` | any | off |
//! | none | no `provenance.json` (file mode) | off |
//! | none | another repo (e.g. 1017) | off |
//! | none | the pinned repo at another revision | error |
//! | none | the pinned checkpoint, leo.toml without `hf_snapshot` | error |
//! | none | the pinned checkpoint | on, from leo.toml's `hf_snapshot` |
//! | `--vision-weights DIR` | file mode or the pinned checkpoint | on, from DIR |
//! | `--vision-weights DIR` | any other checkpoint | error |
//!
//! The pinned checkpoint is `leo_weights::vision`'s [`CHECKPOINT_REPO`] at [`CHECKPOINT_REVISION`]. leo.toml's
//! `hf_snapshot` is read as `leoctl hold` reads it ([`crate::env::snapshot_on_this_host`]); one that does not lie under
//! the lock host's home is an error only when vision needs it. A leading `~` of `--vision-weights` is this rank's home
//! (rank 0's is the one used); the path must then be absolute. `--vision-cache-mib` with
//! vision off is an error. These are startup errors (exit 1); a snapshot that does not pair with the model dir's
//! provenance, or weights that fail the layout check, are refused (exit 7, `leo_weights::Refused`).

use std::path::{Path, PathBuf};

use anyhow::{Result, bail, ensure};
use leo_shm::hf::Provenance;
use leo_weights::Refused;
use leo_weights::vision::{CHECKPOINT_REPO, CHECKPOINT_REVISION, check_snapshot, inspect};
use sha2::{Digest, Sha256};

use crate::chat::DeepseekV41Chat;
use crate::env::expand;

/// Why vision is off.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Off {
    /// `--no-vision`.
    NoVision,
    /// The model dir has no `provenance.json`: legacy file mode (the reduced test model too).
    FileMode,
    /// The model dir is another checkpoint (repo, revision).
    Checkpoint(String, String),
}

/// A serve launch's vision: off, or on with the directory rank 0 loads it from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VisionChoice {
    Off(Off),
    /// On by default: leo.toml's `hf_snapshot`, on this host.
    Snapshot(PathBuf),
    /// On by `--vision-weights DIR` (expanded): an extracted bundle or an HF snapshot.
    Weights(PathBuf),
}

/// The launch's vision from the flags (`--no-vision`, `--vision-weights`, `--vision-cache-mib`), the model dir's
/// provenance (None: file mode), leo.toml's `hf_snapshot` on this host (`RankEnv::hf_snapshot`: Err when it is not
/// under the lock host's home) and this rank's `home` (for
/// `--vision-weights`). Reads no file. See the module doc's table.
pub fn choose(
    no_vision: bool,
    weights: Option<&Path>,
    cache_mib: Option<u64>,
    provenance: Option<&Provenance>,
    hf_snapshot: Option<std::result::Result<&Path, &str>>,
    home: &Path,
) -> Result<VisionChoice> {
    ensure!(
        !(no_vision && (weights.is_some() || cache_mib.is_some())),
        "--no-vision cannot be combined with --vision-weights or --vision-cache-mib"
    );
    let pin = format!("{CHECKPOINT_REPO}@{CHECKPOINT_REVISION}");
    let choice = if no_vision {
        VisionChoice::Off(Off::NoVision)
    } else if let Some(dir) = weights {
        let dir = expand(&dir.to_string_lossy(), home);
        ensure!(
            dir.is_absolute(),
            "--vision-weights {}: give an absolute path or one starting with ~/ (rank 0's home)",
            dir.display()
        );
        if let Some(p) = provenance
            && !leo_weights::vision::is_pinned(p)
        {
            bail!(
                "--vision-weights: the vision encoder is {pin}'s, but the model dir is {}@{}; serve that \
                 checkpoint's model dir, or pass --no-vision for text only",
                p.repo,
                p.revision
            );
        }
        VisionChoice::Weights(dir)
    } else {
        match provenance {
            None => VisionChoice::Off(Off::FileMode),
            Some(p) if p.repo != CHECKPOINT_REPO => {
                VisionChoice::Off(Off::Checkpoint(p.repo.clone(), p.revision.clone()))
            }
            Some(p) if p.revision != CHECKPOINT_REVISION => bail!(
                "vision: the model dir is {}@{}, but the vision encoder is pinned to {pin}; pass --no-vision for \
                 text only, or serve the pinned checkpoint's model dir",
                p.repo,
                p.revision
            ),
            Some(_) => {
                let snapshot = match hf_snapshot {
                    Some(Ok(s)) => s,
                    Some(Err(e)) => bail!(
                        "vision: {e}; write hf_snapshot as ~/... (rank 0's home), or pass --no-vision for text only, \
                         or --vision-weights DIR"
                    ),
                    None => bail!(
                        "vision: the model dir is {pin}, which serves images by default, but leo.toml has no \
                         hf_snapshot to load the vision encoder from; set hf_snapshot to rank 0's HF snapshot of \
                         it, or pass --no-vision for text only, or --vision-weights DIR"
                    ),
                };
                VisionChoice::Snapshot(snapshot.to_path_buf())
            }
        }
    };
    if let VisionChoice::Off(off) = &choice {
        ensure!(
            cache_mib.is_none(),
            "--vision-cache-mib needs vision, which is off here ({}); drop the flag",
            off
        );
    }
    Ok(choice)
}

impl std::fmt::Display for Off {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Off::NoVision => f.write_str("--no-vision"),
            Off::FileMode => f.write_str("file-mode model dir"),
            Off::Checkpoint(repo, rev) => write!(f, "model dir is {repo}@{rev}"),
        }
    }
}

/// The startup log line, the same on both ranks (no path).
impl std::fmt::Display for VisionChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VisionChoice::Off(off) => write!(f, "vision off ({off})"),
            VisionChoice::Snapshot(_) => {
                f.write_str("vision on (leo.toml hf_snapshot; rank 0 loads it)")
            }
            VisionChoice::Weights(_) => {
                f.write_str("vision on (--vision-weights; rank 0 loads it)")
            }
        }
    }
}

impl VisionChoice {
    pub fn enabled(&self) -> bool {
        !matches!(self, VisionChoice::Off(_))
    }

    /// The directory rank 0 loads the vision weights from; None when off.
    pub fn dir(&self) -> Option<&Path> {
        match self {
            VisionChoice::Off(_) => None,
            VisionChoice::Snapshot(d) | VisionChoice::Weights(d) => Some(d),
        }
    }

    /// What both ranks must agree on: on or off, and the source's kind (default or `--vision-weights`). Never a
    /// path, which differs between the hosts' homes.
    pub fn agreement_digest(&self) -> [u8; 32] {
        let kind = match self {
            VisionChoice::Off(_) => "off",
            VisionChoice::Snapshot(_) => "on hf_snapshot",
            VisionChoice::Weights(_) => "on vision-weights",
        };
        Sha256::digest(format!("leo vision choice v1: {kind}")).into()
    }

    /// Rank 0's checks before the model loads, so broken vision weights fail in seconds: a snapshot (the default's,
    /// or a `--vision-weights` DIR with `model.safetensors.index.json`) must be the model dir's checkpoint
    /// (`provenance`; skipped for a file-mode model dir), every source must pass the vision layout check (headers
    /// only), and the tokenizer must have the image token. Rank 1 never calls it. Nothing to check when off.
    pub fn check_rank0(
        &self,
        provenance: Option<&Provenance>,
        chat: &DeepseekV41Chat,
    ) -> Result<()> {
        let (dir, fix) = match self {
            VisionChoice::Off(_) => return Ok(()),
            VisionChoice::Snapshot(d) => (
                d,
                format!(
                    "fix: point leo.toml hf_snapshot at rank 0's HF snapshot of {CHECKPOINT_REPO}@{CHECKPOINT_REVISION} \
                     (or rewrite the model dir with leo-shmd hf-meta), or pass --no-vision for text only"
                ),
            ),
            VisionChoice::Weights(d) => (
                d,
                format!(
                    "fix: pass --vision-weights a bundle or HF snapshot of {CHECKPOINT_REPO}@{CHECKPOINT_REVISION}, \
                     or --no-vision for text only"
                ),
            ),
        };
        let pair = matches!(self, VisionChoice::Snapshot(_))
            || dir.join("model.safetensors.index.json").exists();
        if pair && let Some(want) = provenance {
            check_snapshot(dir, want).map_err(|e| Refused(format!("vision: {e:#}; {fix}")))?;
        }
        inspect(dir).map_err(|e| {
            Refused(format!(
                "vision: the weights in {} fail the vision layout check: {e:#}; {fix}",
                dir.display()
            ))
        })?;
        ensure!(
            chat.supports_images(),
            "vision: the tokenizer has no image token; pass --no-vision for text only"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn prov(repo: &str, revision: &str) -> Provenance {
        Provenance {
            repo: repo.into(),
            revision: revision.into(),
            conversion: 1,
            files: BTreeMap::from([("model-00001.safetensors".into(), "a".repeat(64))]),
        }
    }

    fn pinned() -> Provenance {
        prov(CHECKPOINT_REPO, CHECKPOINT_REVISION)
    }

    fn other() -> Provenance {
        prov("deepseek-ai/DeepSeek-V4.1-Flash-1017", &"1".repeat(40))
    }

    const H0: &str = "/h0";
    const SNAP: &str =
        "/h0/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/x";

    /// No flags: the defaults.
    fn auto(p: Option<&Provenance>, snap: Option<&str>) -> Result<VisionChoice> {
        choose(
            false,
            None,
            None,
            p,
            snap.map(|s| Ok(Path::new(s))),
            Path::new(H0),
        )
    }

    fn err(r: Result<VisionChoice>) -> String {
        format!("{:#}", r.unwrap_err())
    }

    #[test]
    fn vision_defaults_on_for_the_pinned_1214_model_dir() {
        let c = auto(Some(&pinned()), Some(SNAP)).unwrap();
        assert_eq!(c, VisionChoice::Snapshot(SNAP.into()));
        assert!(c.enabled());
        assert_eq!(c.dir(), Some(Path::new(SNAP)));
        assert_eq!(
            c.to_string(),
            "vision on (leo.toml hf_snapshot; rank 0 loads it)"
        );
        // The cache size is allowed on the default path.
        let c = choose(
            false,
            None,
            Some(0),
            Some(&pinned()),
            Some(Ok(Path::new(SNAP))),
            Path::new(H0),
        );
        assert_eq!(c.unwrap(), VisionChoice::Snapshot(SNAP.into()));
    }

    /// leo.toml's `hf_snapshot` is read as `leoctl hold` reads it on the lock host, then taken under rank 0's own
    /// home, with distinct homes on the two hosts: `~/...`, an absolute path under the lock host's home and a path
    /// relative to the launcher's directory all name the same snapshot below rank 0's home. A path outside the lock
    /// host's home is an error only when vision needs it.
    #[test]
    fn vision_snapshot_path_is_rank_zeros_home() {
        use crate::env::snapshot_on_this_host;
        let lock = (Path::new("/Users/b"), Path::new("/Users/b/hub"));
        let (rank0, rank1) = (Path::new("/Users/a"), Path::new("/Users/c"));
        let want = Path::new("/Users/a/hub/models--o--n/snapshots/r");
        for text in [
            "~/hub/models--o--n/snapshots/r",
            "/Users/b/hub/models--o--n/snapshots/r",
            "models--o--n/snapshots/r",
        ] {
            let snap = snapshot_on_this_host(text, rank0, lock);
            assert_eq!(snap.as_deref(), Ok(want), "{text}");
            let c = auto(Some(&pinned()), snap.as_ref().ok().and_then(|p| p.to_str())).unwrap();
            assert_eq!(c.dir(), Some(want), "{text}");
            // Rank 1 takes the same part under its own home, which it never reads; the ranks agree.
            let other = snapshot_on_this_host(text, rank1, lock).unwrap();
            assert!(other.starts_with(rank1), "{text}");
            let c1 = auto(Some(&pinned()), other.to_str()).unwrap();
            assert_eq!(c1.agreement_digest(), c.agreement_digest());
        }
        let outside = snapshot_on_this_host("/data/snap", rank0, lock);
        let why = outside.clone().unwrap_err();
        assert!(
            why.contains("leo.toml hf_snapshot /data/snap is not under $HOME"),
            "{why}"
        );
        let bad = |p: Option<&Provenance>| {
            choose(false, None, None, p, Some(Err(why.as_str())), Path::new(H0))
        };
        let e = err(bad(Some(&pinned())));
        assert!(
            e.contains(&why) && e.contains("~/") && e.contains("--no-vision"),
            "{e}"
        );
        // Not needed when vision is off.
        assert!(!bad(Some(&other())).unwrap().enabled());
        assert!(!bad(None).unwrap().enabled());
    }

    /// `choose` reads no file: a snapshot that does not exist on this host (rank 1's) still gives the same choice,
    /// and only `check_rank0` (rank 0) looks at it.
    #[test]
    fn vision_rank_one_never_reads_the_snapshot() {
        let missing = "/no/such/host-a/snapshot";
        assert!(!Path::new(missing).exists());
        let c = auto(Some(&pinned()), Some(missing)).unwrap();
        assert_eq!(c, VisionChoice::Snapshot(missing.into()));
        assert_eq!(
            c.agreement_digest(),
            auto(Some(&pinned()), Some(SNAP))
                .unwrap()
                .agreement_digest()
        );
    }

    #[test]
    fn vision_off_for_file_mode_and_other_checkpoints() {
        let c = auto(None, Some(SNAP)).unwrap();
        assert_eq!(c, VisionChoice::Off(Off::FileMode));
        assert_eq!(c.to_string(), "vision off (file-mode model dir)");
        assert_eq!(c.dir(), None);
        let o = other();
        let c = auto(Some(&o), Some(SNAP)).unwrap();
        assert_eq!(
            c,
            VisionChoice::Off(Off::Checkpoint(o.repo.clone(), o.revision.clone()))
        );
        assert_eq!(
            c.to_string(),
            format!("vision off (model dir is {}@{})", o.repo, o.revision)
        );
        // No hf_snapshot needed when off.
        assert!(!auto(Some(&o), None).unwrap().enabled());
        assert!(!auto(None, None).unwrap().enabled());
    }

    #[test]
    fn vision_pinned_repo_at_another_revision_is_refused() {
        let p = prov(CHECKPOINT_REPO, &"2".repeat(40));
        let e = err(auto(Some(&p), Some(SNAP)));
        assert!(
            e.contains(&format!("{CHECKPOINT_REPO}@{}", "2".repeat(40)))
                && e.contains(CHECKPOINT_REVISION)
                && e.contains("--no-vision")
                && e.contains("serve the pinned checkpoint's model dir")
                && !e.contains("--vision-weights"),
            "{e}"
        );
    }

    #[test]
    fn vision_default_without_hf_snapshot_is_refused() {
        let e = err(auto(Some(&pinned()), None));
        assert!(
            e.contains("no hf_snapshot")
                && e.contains("--no-vision")
                && e.contains("--vision-weights DIR"),
            "{e}"
        );
    }

    #[test]
    fn vision_no_vision_opts_out() {
        for p in [Some(pinned()), Some(other()), None] {
            let c = choose(true, None, None, p.as_ref(), None, Path::new(H0)).unwrap();
            assert_eq!(c, VisionChoice::Off(Off::NoVision));
            assert_eq!(c.to_string(), "vision off (--no-vision)");
        }
        // clap refuses these first; the choice refuses them too.
        let both = choose(true, Some(Path::new("/w")), None, None, None, Path::new(H0));
        assert!(err(both).contains("--no-vision cannot be combined"));
        let both = choose(true, None, Some(0), None, None, Path::new(H0));
        assert!(err(both).contains("--no-vision cannot be combined"));
    }

    #[test]
    fn vision_explicit_weights_override() {
        let w = |dir: &str, p: Option<&Provenance>| {
            choose(
                false,
                Some(Path::new(dir)),
                Some(64),
                p,
                None,
                Path::new(H0),
            )
        };
        let c = w("/bundle", Some(&pinned())).unwrap();
        assert_eq!(c, VisionChoice::Weights("/bundle".into()));
        assert_eq!(
            c.to_string(),
            "vision on (--vision-weights; rank 0 loads it)"
        );
        // Overrides leo.toml's hf_snapshot.
        let c = choose(
            false,
            Some(Path::new("/bundle")),
            None,
            Some(&pinned()),
            Some(Ok(Path::new(SNAP))),
            Path::new(H0),
        );
        assert_eq!(c.unwrap().dir(), Some(Path::new("/bundle")));
        // A file-mode model dir keeps the legacy override.
        assert_eq!(
            w("/bundle", None).unwrap(),
            VisionChoice::Weights("/bundle".into())
        );
        assert_eq!(
            w("~/bundle", None).unwrap(),
            VisionChoice::Weights("/h0/bundle".into())
        );
        let e = err(w("bundle", None));
        assert!(
            e.contains("--vision-weights bundle") && e.contains("~/"),
            "{e}"
        );
        let e = err(w("/bundle", Some(&other())));
        assert!(
            e.contains("deepseek-ai/DeepSeek-V4.1-Flash-1017@") && e.contains("--no-vision"),
            "{e}"
        );
        let e = err(w("/bundle", Some(&prov(CHECKPOINT_REPO, &"2".repeat(40)))));
        assert!(e.contains("--vision-weights:"), "{e}");
    }

    #[test]
    fn vision_cache_mib_needs_vision_on() {
        for (p, why) in [
            (None, "file-mode model dir"),
            (Some(other()), "model dir is deepseek-ai"),
        ] {
            let e = err(choose(
                false,
                None,
                Some(128),
                p.as_ref(),
                Some(Ok(Path::new(SNAP))),
                Path::new(H0),
            ));
            assert!(
                e.contains("--vision-cache-mib needs vision") && e.contains(why),
                "{e}"
            );
        }
        let on = choose(
            false,
            None,
            Some(256),
            Some(&pinned()),
            Some(Ok(Path::new(SNAP))),
            Path::new(H0),
        );
        assert!(on.unwrap().enabled());
    }

    /// The ranks compare kinds, never paths: two homes give the same digest; on and off, and the default and the
    /// override, differ. Off reasons are one kind.
    #[test]
    fn vision_agreement_digest_ignores_paths() {
        let on = |home: &str| {
            let snap = expand("~/snap", Path::new(home));
            choose(
                false,
                None,
                None,
                Some(&pinned()),
                Some(Ok(snap.as_path())),
                Path::new(home),
            )
            .unwrap()
        };
        let (a, b) = (on("/h0"), on("/home/other"));
        assert_ne!(a, b);
        assert_eq!(a.agreement_digest(), b.agreement_digest());
        let weights = |home: &str| {
            choose(
                false,
                Some(Path::new("~/w")),
                None,
                None,
                None,
                Path::new(home),
            )
            .unwrap()
        };
        assert_eq!(
            weights("/h0").agreement_digest(),
            weights("/h1").agreement_digest()
        );
        let off = VisionChoice::Off(Off::NoVision).agreement_digest();
        assert_eq!(off, VisionChoice::Off(Off::FileMode).agreement_digest());
        assert_ne!(off, a.agreement_digest());
        assert_ne!(off, weights("/h0").agreement_digest());
        assert_ne!(a.agreement_digest(), weights("/h0").agreement_digest());
        assert_ne!(off, [0; 32]);
    }

    /// Rank 0's pre-check refuses (exit 7) a snapshot of another checkpoint than the model dir's, with the fix; a
    /// paired snapshot reaches the layout check. Off checks nothing.
    #[test]
    fn vision_check_rank0_refuses_a_mismatched_snapshot() {
        use leo_shm::hf::fixture::{FxTensor, write_snapshot};
        let chat =
            DeepseekV41Chat::from_file(&leo_paths::reduced_model().join("tokenizer.json"), 1)
                .unwrap();
        let root = tempfile::tempdir().unwrap();
        let snap = write_snapshot(
            root.path(),
            CHECKPOINT_REPO,
            &serde_json::json!({"model_type": "fixture"}),
            &[(
                "model.safetensors",
                vec![FxTensor::new("a.weight", "BF16", &[2], vec![0; 4])],
            )],
        )
        .unwrap();
        let mut want = leo_shm::hf::Checkpoint::open(&snap)
            .unwrap()
            .snapshot_provenance()
            .unwrap();
        VisionChoice::Off(Off::FileMode)
            .check_rank0(Some(&want), &chat)
            .unwrap();
        let exit = |c: &VisionChoice, p: &Provenance| {
            let e = c.check_rank0(Some(p), &chat).unwrap_err();
            (crate::rank::exit_code(&e), format!("{e:#}"))
        };
        // Paired: the fixture has no vision tensors, so the layout check refuses it.
        let auto = VisionChoice::Snapshot(snap.clone());
        let (code, e) = exit(&auto, &want);
        assert_eq!(code, 7, "{e}");
        assert!(
            e.contains("fail the vision layout check") && e.contains("--no-vision"),
            "{e}"
        );
        // Another revision, and a changed file: refused before the layout check.
        let mut moved = want.clone();
        moved.revision = CHECKPOINT_REVISION.into();
        let (code, e) = exit(&auto, &moved);
        assert_eq!(code, 7, "{e}");
        assert!(
            e.contains("vision: the HF snapshot")
                && e.contains("hf_snapshot")
                && e.contains("--no-vision"),
            "{e}"
        );
        want.files
            .insert("model.safetensors".into(), "0".repeat(64));
        let (code, e) = exit(&auto, &want);
        assert_eq!(code, 7, "{e}");
        assert!(e.contains("model.safetensors of the HF snapshot"), "{e}");
        // --vision-weights pairs a snapshot DIR too; a missing snapshot is refused as well.
        let (code, e) = exit(&VisionChoice::Weights(snap), &want);
        assert_eq!(code, 7, "{e}");
        assert!(
            e.contains("model.safetensors of the HF snapshot")
                && e.contains("--vision-weights a bundle"),
            "{e}"
        );
        let (code, e) = exit(&VisionChoice::Snapshot(root.path().join("missing")), &want);
        assert_eq!(code, 7, "{e}");
        assert!(e.contains("reading the HF snapshot"), "{e}");
    }
}
