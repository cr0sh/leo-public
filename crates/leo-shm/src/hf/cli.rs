//! The `leo-shmd` subcommands of the conversion: `hf-plan`, `hf-manifest`, `hf-digest` and `hf-meta`.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};

use super::{
    Checkpoint, HashSink, LayoutRow, Recipe, check_files, layout, layout_from, layout_sha,
    manifest_text, plan, sources, write_atomic, write_meta,
};
use crate::format::Manifest;

/// The snapshot and the rank to convert.
#[derive(clap::Args, Clone, Debug)]
pub struct HfSource {
    /// The HF snapshot dir (.../models--ORG--NAME/snapshots/<commit>)
    #[arg(long)]
    pub hf: PathBuf,
    /// The rank
    #[arg(long)]
    pub rank: usize,
    /// The number of ranks
    #[arg(long, default_value_t = 2)]
    pub size: usize,
    /// A layout file (default: the committed TP=2 layout of DeepSeek-V4.1-Flash)
    #[arg(long)]
    pub layout: Option<PathBuf>,
}

impl HfSource {
    /// Opens the snapshot and plans the rank.
    pub fn open(&self) -> Result<(Checkpoint, Vec<LayoutRow>, Vec<Recipe>)> {
        let ck = Checkpoint::open(&self.hf)?;
        let lay = match &self.layout {
            Some(p) => layout_from(
                &std::fs::read_to_string(p).with_context(|| format!("read {}", p.display()))?,
            )
            .with_context(|| p.display().to_string())?,
            None => layout().to_vec(),
        };
        let recipes = plan(&ck, &lay, self.rank, self.size)?;
        Ok((ck, lay, recipes))
    }
}

/// `leo-shmd hf-plan`
#[derive(clap::Args, Clone, Debug)]
pub struct HfPlanArgs {
    #[command(flatten)]
    pub src: HfSource,
    /// Also check that every source file is as long as its header says (catches partial downloads)
    #[arg(long)]
    pub check: bool,
}

/// `leo-shmd hf-manifest`
#[derive(clap::Args, Clone, Debug)]
pub struct HfManifestArgs {
    #[command(flatten)]
    pub src: HfSource,
    /// The manifest's model_dir (the metadata dir's basename)
    #[arg(long)]
    pub model_dir_name: String,
    /// The manifest to write (atomically), or - for stdout
    #[arg(long)]
    pub out: PathBuf,
}

/// `leo-shmd hf-digest`
#[derive(clap::Args, Clone, Debug)]
pub struct HfDigestArgs {
    #[command(flatten)]
    pub src: HfSource,
    /// Only tensors whose names start with one of these (comma separated)
    #[arg(long, value_delimiter = ',')]
    pub only: Vec<String>,
    #[arg(long, default_value_t = 8)]
    pub threads: usize,
    /// The `name \t sha256` TSV to write, in layout order
    #[arg(long)]
    pub out: PathBuf,
}

/// `leo-shmd hf-meta`
#[derive(clap::Args, Clone, Debug)]
pub struct HfMetaArgs {
    /// The HF snapshot dir
    #[arg(long)]
    pub hf: PathBuf,
    /// The number of ranks (config.json's tensor_shard size)
    #[arg(long, default_value_t = 2)]
    pub size: usize,
    /// The metadata dir to write (config.json, tokenizer files, LICENSE, provenance.json)
    #[arg(long)]
    pub out: PathBuf,
    /// Refuse unless config.json equals this one (as JSON)
    #[arg(long)]
    pub expect: Option<PathBuf>,
}

/// `hf-plan`: plans the rank and logs its summary (recipes per kind, bytes, files, layout hash).
pub fn hf_plan(a: &HfPlanArgs) -> Result<()> {
    let t0 = Instant::now();
    let (ck, lay, recipes) = a.src.open()?;
    let files = sources(&recipes);
    if a.check {
        check_files(&ck, &files)?;
    }
    let mut kinds: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    for r in &recipes {
        let e = kinds.entry(format!("{:?}", r.kind())).or_default();
        e.0 += 1;
        e.1 += r.nbytes;
    }
    let mut o = String::new();
    o.push_str(&format!(
        "{} rank {}/{}: {} tensors, {:.3} GB, from {} files; layout_sha256 {}\n",
        ck.dir.display(),
        a.src.rank,
        a.src.size,
        recipes.len(),
        recipes.iter().map(|r| r.nbytes).sum::<u64>() as f64 / 1e9,
        files.len(),
        hex::encode(layout_sha(&lay))
    ));
    for (k, (n, b)) in kinds {
        o.push_str(&format!(
            "  {k:<16} {n:>5} tensors {:>10.3} GB\n",
            b as f64 / 1e9
        ));
    }
    o.push_str(&format!(
        "  provenance: {}@{} conversion {}{}\n",
        ck.repo,
        ck.revision,
        super::CONVERSION_VERSION,
        if a.check { "; files complete" } else { "" }
    ));
    o.push_str(&format!("  planned in {:.2} s", t0.elapsed().as_secs_f64()));
    tracing::info!("{o}");
    Ok(())
}

/// `hf-manifest`: writes the rank's manifest (with its provenance).
pub fn hf_manifest(a: &HfManifestArgs) -> Result<()> {
    let (ck, lay, recipes) = a.src.open()?;
    let prov = ck.provenance(sources(&recipes))?;
    let text = manifest_text(
        &lay,
        &recipes,
        a.src.rank,
        a.src.size,
        &a.model_dir_name,
        &prov,
    )?;
    Manifest::parse(text.as_bytes()).context("the converted manifest does not parse")?;
    if a.out.as_os_str() == "-" {
        std::io::stdout().write_all(text.as_bytes())?;
        return Ok(());
    }
    write_atomic(&a.out, text.as_bytes())
}

/// Runs `job(i)` for each i in `idx` on `threads` threads (stopping at the first error); returns the results by i.
fn par<T: Send>(
    idx: &[usize],
    threads: usize,
    job: &(dyn Fn(usize) -> Result<T> + Sync),
) -> Result<BTreeMap<usize, T>> {
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    let out: Mutex<BTreeMap<usize, T>> = Mutex::new(BTreeMap::new());
    std::thread::scope(|s| {
        for _ in 0..threads.clamp(1, 64) {
            s.spawn(|| {
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= idx.len() || failed.load(Ordering::Relaxed) {
                        break;
                    }
                    match job(idx[k]) {
                        Ok(v) => {
                            out.lock().expect("results").insert(idx[k], v);
                        }
                        Err(e) => {
                            failed.store(true, Ordering::Relaxed);
                            err.lock().expect("error").get_or_insert(e);
                        }
                    }
                }
            });
        }
    });
    if let Some(e) = err.into_inner().expect("error") {
        return Err(e);
    }
    Ok(out.into_inner().expect("results"))
}

fn selected(names: &[&str], only: &[String]) -> Vec<usize> {
    (0..names.len())
        .filter(|&i| only.is_empty() || only.iter().any(|p| names[i].starts_with(p.as_str())))
        .collect()
}

/// Writes the digest TSV; prints content_sha256 (when nothing was filtered out) and the rate.
fn finish_digest(
    names: &[&str],
    dig: &BTreeMap<usize, [u8; 32]>,
    all: bool,
    out: &Path,
    bytes: u64,
    t0: Instant,
) -> Result<()> {
    let mut text = String::new();
    let mut content = Sha256::new();
    for (&i, d) in dig {
        text.push_str(&format!("{}\t{}\n", names[i], hex::encode(d)));
        content.update(d);
    }
    write_atomic(out, text.as_bytes())?;
    let secs = t0.elapsed().as_secs_f64();
    if all {
        leo_obs::data_line(format_args!(
            "content_sha256={}",
            hex::encode(content.finalize())
        ));
    }
    tracing::info!(
        "{} tensors, {:.3} GB in {secs:.1} s ({:.2} GB/s)",
        dig.len(),
        bytes as f64 / 1e9,
        bytes as f64 / 1e9 / secs.max(1e-9)
    );
    Ok(())
}

/// `hf-digest`: the SHA-256 of every converted tensor, as the segment would hold it.
pub fn hf_digest(a: &HfDigestArgs) -> Result<()> {
    let (ck, _, recipes) = a.src.open()?;
    let names: Vec<&str> = recipes.iter().map(|r| r.name.as_str()).collect();
    let idx = selected(&names, &a.only);
    ensure!(!idx.is_empty(), "no tensor matches --only");
    let t0 = Instant::now();
    let dig = par(&idx, a.threads, &|i| {
        let mut h = HashSink::new();
        recipes[i].write(&ck, &mut h)?;
        Ok(h.finish())
    })?;
    let bytes = idx.iter().map(|&i| recipes[i].nbytes).sum();
    finish_digest(&names, &dig, a.only.is_empty(), &a.out, bytes, t0)
}

/// `hf-meta`: writes the metadata dir.
pub fn hf_meta(a: &HfMetaArgs) -> Result<()> {
    let ck = Checkpoint::open(&a.hf)?;
    write_meta(&ck, a.size, &a.out, a.expect.as_deref())?;
    tracing::info!(
        "{}: config.json{}, tokenizer files, provenance.json ({}@{})",
        a.out.display(),
        if a.expect.is_some() {
            " (as expected)"
        } else {
            ""
        },
        ck.repo,
        ck.revision
    );
    Ok(())
}
