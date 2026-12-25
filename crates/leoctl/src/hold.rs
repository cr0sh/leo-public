//! `hold`, `request-release` and `segment` on the lock host (docs/leases.md section 12).
//!
//! `leoctl hold [--replace] [--model-dir D] [--ttl S] [--timeout S]` fills a new generation of the resident segment on
//! every host and holds it. In order:
//!
//! 1. The TTL is checked (exit 2), and this must be the lock host.
//! 2. Preflight (every host's sync record, the model dir and the snapshot, [`preflight`]),
//!    then the fill's key ([`leo_shm::scoped::segment_key`]): the HF fill's from the model dir's `provenance.json`,
//!    file mode's from the planned layout. A rank recomputes it from its own model dir.
//! 3. Admission of a fill (`Scope{every host, timed exclusive, shm fill}`) through host-a's anchor, until `--timeout`
//!    (default 0: refuse at once, 75, naming the blocker and the live leases' owners). A live generation is exit 1
//!    naming `--replace`. `--replace` asks the advertised generation's holders to release and fills after them; it
//!    waits at least 300 s, since the old holder drains first.
//! 4. Under the grant: both manifests (`<data>/shm/manifest-<md>.tsv`), checked against each other and the key.
//! 5. An offer of host-a's part; `leo lease-hold` started there over a pinned batch ssh with the capability on its
//!    standard input, which stays open for the hold (its end is host-a's release). Once the claim is acknowledged
//!    the grant becomes this host's part ([`leo_lock::Grant::into_residents`]), held in this process
//!    ([`leo_shm::scoped::hold_part`], on a thread; HF fill: received from host-a's in-process sender).
//! 6. Once both hosts advertise the generation: `ready resident <bytes> <expires_unix> <manifest_sha256> <pid>
//!    generation <G>` and the `ready` event.
//! 7. The release. Each part drains at its own TTL (passed to both), and a release request of the generation
//!    (`leoctl request-release`, on either host) drains the part it reaches; then the other part is asked to release
//!    too. Such a drain sends BYE and waits for the part's users without bound (it never kills them, fail closed):
//!    exit 0 once both parts reclaimed. A stop instead, on SIGINT/TERM/HUP to this process (also while it waits for a
//!    drain), a part that fails, or host-a's ssh ending: this host's part stops and host-a's input is closed, and a
//!    stopped part gives its users a grace, then abandons (nothing reclaimed; the next fill or the epoch's end
//!    proves the segment free). Exit 128+n after signal n, 1 failed, 75 not admitted or a claim that did not
//!    complete.
//!
//! A part's holder dying at any step leaves a stale advertisement: an attach finds it gone, the next fill reclaims it,
//! and the epoch's end fences it.
//!
//! `request-release [T]` asks every advertised generation's holder on every host to release and waits up to T s for
//! the advertisements to go (75 when they do not). `segment [--model-dir D]` says `resident`, `other` or `none` with
//! the generation.

use serde::Deserialize;
use std::fs::{self, File};
use std::io::Write;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{JoinHandle, sleep};
use std::time::{Duration, Instant};

use leo_lock::{
    Admission, AdmissionError, Handoff, Scope, SegmentRequest, SegmentRoots, Shm, Timed,
};
use leo_shm::scoped::{KeySource, ScopedHold, Source, hold_part, segment_key};
use serde_json::{Value, json};

use crate::launch::{Cluster, Config, Res, fail, unix_now};
use crate::lease::{EXIT_TRANSITION, admission_fail, connect_anchors, layout, reap};
use leo_paths::host::{
    Ssh, install_signals, sh_quote, signal_pending, status_code, utc_iso, utc_stamp, write_atomic,
};
use leo_paths::install::{Install, LEO};

/// Seconds until the release when `leoctl hold --ttl` is not given. A hold `leoctl serve`
/// starts takes leo.toml's `[hold] serve_ttl_s` instead ([`config_serve_ttl`]).
const DEFAULT_TTL: u64 = 7200;
const MAX_TTL: u64 = 10_000_000_000;
const TICK: Duration = Duration::from_millis(200);
/// The bound on both fills.
pub(crate) const READY_LIMIT: Duration = Duration::from_secs(1800);
/// How long each holder gets to release before SIGTERM.
const HOLDER_WAIT: Duration = Duration::from_secs(150);
const KILL_GRACE: Duration = Duration::from_secs(10);
/// HF fill: the bound on the sender's start (open the snapshot, plan the rank: headers only).
const SENDER_LIMIT: Duration = Duration::from_secs(300);

#[derive(clap::Args)]
pub struct HoldArgs {
    /// Hold this pre-sliced rank model dir's files (file mode; under $HOME) instead of converting from the HF
    /// snapshot (the default).
    #[arg(long, value_name = "D")]
    model_dir: Option<PathBuf>,
    /// Seconds until the release (1 to 10 billion).
    #[arg(long, value_name = "S", default_value_t = DEFAULT_TTL)]
    ttl: u64,
    /// Request release of a resident generation, then wait for its users to finish before filling.
    #[arg(long)]
    replace: bool,
    /// Seconds to wait for admission (default: refuse at once; replacement waits at least 300 s).
    #[arg(long, value_name = "S", default_value_t = 0)]
    timeout: u64,
}

fn check_ttl(ttl: u64) -> Result<(), String> {
    if ttl == 0 || ttl > MAX_TTL {
        return Err(format!("--ttl must be 1..={MAX_TTL} s (got {ttl})"));
    }
    Ok(())
}

// ---------------------------------------------------------------- model dir and fill

/// A path under `$HOME`: absolute, relative to `$HOME`, and its basename. host-a gets the same `rel` under its own home.
#[derive(Clone, Debug, PartialEq)]
struct HomePath {
    abs: PathBuf,
    rel: String,
    base: String,
}

impl HomePath {
    /// The same path under the remote shell's `$HOME`, as a shell word.
    fn remote(&self) -> String {
        home_word(&self.rel)
    }
}

/// `"$HOME"/'<rel>'`: a path under the remote host's home, as a shell word.
fn home_word(rel: &str) -> String {
    format!("\"$HOME\"/{}", sh_quote(rel))
}

/// How the two segments are filled.
#[derive(Debug, PartialEq)]
enum Fill {
    /// `--model-dir D`: each Mac copies the files of its rank's pre-sliced dir D.
    Files,
    /// The default: host-a converts both ranks from the HF snapshot, streaming host-b's rank over en4.
    Hf {
        /// leo.toml's `hf_snapshot` (on host-a only).
        snap: HomePath,
        /// leo.toml's `engram_dir` (on both Macs; preflight checks it).
        engram: HomePath,
        /// leo.toml's `[ports] fill`: the sender's port on host-a's en4 address.
        port: u16,
    },
}

/// The keys of leo.toml hold reads.
#[derive(Deserialize)]
struct TomlHold {
    model_dir: String,
    hf_snapshot: Option<String>,
    engram_dir: Option<String>,
    ports: TomlPorts,
}

#[derive(Deserialize)]
struct TomlPorts {
    fill: Option<u16>,
}

/// `p` (`~` expanded, relative to the cwd), which must lie under `home`; `what` names it in errors
/// ([`leo_paths::under_home`], which rank 0 shares for its vision encoder's `hf_snapshot`).
fn under_home(p: &Path, home: &Path, what: &str) -> Result<HomePath, String> {
    // A cwd that cannot be read only matters to a relative path, which then is not under home.
    let cwd = std::env::current_dir().unwrap_or_default();
    let (abs, rel) = leo_paths::under_home(p, home, &cwd, what)?;
    let base = abs
        .file_name()
        .map(|b| b.to_string_lossy().into_owned())
        .unwrap_or_default();
    Ok(HomePath { abs, rel, base })
}

/// The model dir and the fill: `--model-dir D` is file mode; without it, the HF fill of leo.toml's `model_dir`
/// (the metadata dir), `hf_snapshot`, `engram_dir` and `[ports] fill`.
fn resolve(arg: Option<&Path>, home: &Path, leo_toml: &str) -> Result<(HomePath, Fill), String> {
    if let Some(p) = arg {
        return Ok((under_home(p, home, "--model-dir")?, Fill::Files));
    }
    let t: TomlHold = toml::from_str(leo_toml).map_err(|e| format!("leo.toml: {e}"))?;
    let hint = "the HF hold needs it; or hold a dir: --model-dir D";
    let need =
        |v: Option<String>, k: &str| v.ok_or_else(|| format!("leo.toml has no {k} ({hint})"));
    let engram = need(t.engram_dir, "engram_dir")?;
    let snap = need(t.hf_snapshot, "hf_snapshot")?;
    let md = under_home(Path::new(&t.model_dir), home, "leo.toml model_dir")?;
    let port = t
        .ports
        .fill
        .ok_or_else(|| format!("leo.toml has no [ports] fill ({hint})"))?;
    let fill = Fill::Hf {
        snap: under_home(Path::new(&snap), home, "leo.toml hf_snapshot")?,
        engram: under_home(Path::new(&engram), home, "leo.toml engram_dir")?,
        port,
    };
    Ok((md, fill))
}

/// leo.toml's `[hold] serve_ttl_s`: the TTL of a weight hold `leoctl serve` starts (required, no default). The
/// service reads it once, when it starts.
pub(crate) fn config_serve_ttl() -> Res<u64> {
    let path = leo_paths::config_file();
    fs::read_to_string(&path)
        .map_err(|e| e.to_string())
        .and_then(|s| serve_ttl(&s))
        .map_err(|e| fail(1, format!("{}: {e}", path.display())))
}

/// [`config_serve_ttl`] of a leo.toml's text.
fn serve_ttl(leo_toml: &str) -> Result<u64, String> {
    #[derive(Deserialize)]
    struct Toml {
        hold: Option<TomlServeTtl>,
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct TomlServeTtl {
        serve_ttl_s: Option<u64>,
    }
    let t: Toml = toml::from_str(leo_toml).map_err(|e| e.to_string())?;
    let ttl = t.hold.and_then(|h| h.serve_ttl_s).ok_or(
        "leo.toml has no [hold] serve_ttl_s (the seconds a weight hold started by `leoctl serve` lasts; \
         leo.example.toml)",
    )?;
    if ttl == 0 || ttl > MAX_TTL {
        return Err(format!(
            "[hold] serve_ttl_s must be 1..={MAX_TTL} s (got {ttl})"
        ));
    }
    Ok(ttl)
}

// ---------------------------------------------------------------- manifests and events

/// What hold checks of a manifest's header line.
#[derive(Debug, PartialEq)]
struct ManifestHead {
    layout: String,
    rank: String,
    tp: String,
}

/// `# shmw-manifest v1 ... layout_sha256=<hex> rank=<r> tp=<n> ...`.
fn parse_head(line: &str) -> Result<ManifestHead, String> {
    if !line.starts_with("# shmw-manifest v1 ") {
        return Err(format!("not a manifest v1 header: {line:?}"));
    }
    let field = |k: &str| {
        line.split_whitespace()
            .find_map(|w| w.strip_prefix(k)?.strip_prefix('='))
            .map(String::from)
            .ok_or_else(|| format!("manifest header without {k}=: {line:?}"))
    };
    Ok(ManifestHead {
        layout: field("layout_sha256")?,
        rank: field("rank")?,
        tp: field("tp")?,
    })
}

/// The first JSONL line of `text` whose `event` is `ev` (other lines and garbage are skipped).
fn find_event(text: &str, ev: &str) -> Option<serde_json::Value> {
    text.lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .find(|v| v["event"] == ev)
}

// ---------------------------------------------------------------- each host's paths

/// A host's leo-shmd and Leo dirs, from its sync record (absolute, as that host resolves them).
#[derive(Clone, Debug, PartialEq)]
struct Dirs {
    shmd: PathBuf,
    data: PathBuf,
}

impl Dirs {
    fn of(rec: &Install) -> Dirs {
        Dirs {
            shmd: rec.alias("leo-shmd"),
            data: rec.data.clone(),
        }
    }

    /// A manifest of the segment (`leo_paths` `shm_data_dir`).
    fn manifest(&self, name: &str) -> PathBuf {
        self.data.join("shm").join(name)
    }
}

/// `p` as a shell word.
fn word(p: &Path) -> String {
    sh_quote(&p.to_string_lossy())
}

/// `mkdir -p` of each path's parent.
fn mkdir_parents(paths: &[&Path]) -> String {
    let dirs: Vec<String> = paths
        .iter()
        .map(|p| word(p.parent().unwrap_or(Path::new("/"))))
        .collect();
    format!("mkdir -p {}\n", dirs.join(" "))
}

// ---------------------------------------------------------------- host-a scripts

/// host-a: plans its manifest; prints the manifest's header line.
fn repack_script(d: &Dirs, md: &HomePath, manifest: &str) -> String {
    let m = d.manifest(manifest);
    format!(
        "set -e\n{}{} repack --shard {} --out {} >&2\nhead -n 1 {}\n",
        mkdir_parents(&[&m]),
        word(&d.shmd),
        md.remote(),
        word(&m),
        word(&m)
    )
}

/// host-a, HF fill: plans both ranks' manifests from the snapshot (headers only; `layout`: a layout file instead of
/// the compiled one, the `LEO_HF_LAYOUT` test hook) into `manifests[r]` (rank r's, file names in the data dir's
/// `shm`); prints the header line of rank `hi_rank`'s manifest, then the whole manifest of rank `lo_rank` (host-b
/// has no snapshot: hold writes that text there).
fn hf_manifests_script(
    d: &Dirs,
    md: &HomePath,
    snap: &HomePath,
    layout: Option<&str>,
    manifests: &[String],
    hi_rank: usize,
    lo_rank: usize,
) -> String {
    let layout = layout.map_or(String::new(), |l| format!(" --layout {}", sh_quote(l)));
    let paths: Vec<PathBuf> = manifests.iter().map(|m| d.manifest(m)).collect();
    let mut s = format!("set -e\n{}", mkdir_parents(&[&paths[0]]));
    for (r, m) in paths.iter().enumerate() {
        s += &format!(
            "{} hf-manifest --hf {} --rank {r} --size {} --model-dir-name {}{layout} --out {} >&2\n",
            word(&d.shmd),
            snap.remote(),
            manifests.len(),
            sh_quote(&md.base),
            word(m)
        );
    }
    s + &format!(
        "head -n 1 {}\ncat {}\n",
        word(&paths[hi_rank]),
        word(&paths[lo_rank])
    )
}

/// The ssh client running host-a's part and, for HF, its sender.
struct Holder {
    child: Child,
    stdin: Option<ChildStdin>,
    jsonl: PathBuf,
    err: PathBuf,
    code: Option<i32>,
}

impl Holder {
    /// Starts `cmd` with a stdin pipe and both output streams logged in the run dir.
    fn spawn(cmd: &mut Command, rd: &Path) -> Res<Holder> {
        let jsonl = rd.join("holder-hi.jsonl");
        let err = rd.join("holder-hi.err");
        let files = File::create(&jsonl).and_then(|o| Ok((o, File::create(&err)?)));
        let (out, errf) = files.map_err(|e| fail(1, format!("{}: {e}", rd.display())))?;
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(out)
            .stderr(errf)
            .process_group(0)
            .spawn()
            .map_err(|e| fail(1, format!("cannot start the hi holder: {e}")))?;
        let stdin = child.stdin.take();
        Ok(Holder {
            child,
            stdin,
            jsonl,
            err,
            code: None,
        })
    }

    fn exited(&mut self) -> Option<i32> {
        if self.code.is_none()
            && let Ok(Some(s)) = self.child.try_wait()
        {
            self.code = Some(status_code(s));
        }
        self.code
    }

    fn log(&self) -> String {
        fs::read_to_string(&self.jsonl).unwrap_or_default()
    }

    /// A holder's `released` reason, or a sender's `done` one.
    fn released_reason(&self) -> String {
        let log = self.log();
        find_event(&log, "released")
            .and_then(|v| v["reason"].as_str().map(String::from))
            .or_else(|| find_event(&log, "done").and_then(|v| v["why"].as_str().map(String::from)))
            .unwrap_or_default()
    }

    fn err_tail(&self) -> String {
        let t = fs::read_to_string(&self.err).unwrap_or_default();
        let lines: Vec<&str> = t.lines().filter(|l| !l.trim().is_empty()).collect();
        lines[lines.len().saturating_sub(4)..].join(" | ")
    }
}

fn released_event(reason: &str, code: i32, rd: &Path) {
    crate::out::event(
        "released",
        serde_json::json!({ "reason": reason, "exit_code": code, "run_dir": rd }),
    );
}

/// Every host's sync record is current and they agree (`install::check`: the same leo-shmd, leo-rank and config,
/// unchanged since the sync); file mode: both have `D/model.safetensors.index.json`; HF fill:
/// both have `config.json` and `provenance.json` in the metadata dir and the Engram dir, host-a has the snapshot's
/// index, and each Mac's `provenance.json` names the repo and revision of leo.toml's `hf_snapshot` (so the
/// metadata clients check a segment against is the snapshot's).
fn preflight(cl: &Cluster, remote: usize, home: &Path, md: &HomePath, fill: &Fill) -> Res<()> {
    crate::install::check(cl)?;
    // (the path under $HOME, a file or a dir, on both Macs or host-a only)
    let mut need: Vec<(String, bool, bool)> = Vec::new();
    match fill {
        Fill::Files => need.push((
            format!("{}/model.safetensors.index.json", md.rel),
            true,
            true,
        )),
        Fill::Hf { snap, engram, .. } => {
            need.push((format!("{}/config.json", md.rel), true, true));
            need.push((
                format!("{}/{}", md.rel, leo_shm::hf::PROVENANCE_FILE),
                true,
                true,
            ));
            need.push((engram.rel.clone(), false, true));
            need.push((
                format!("{}/model.safetensors.index.json", snap.rel),
                true,
                false,
            ));
        }
    }
    for (rel, file, _) in need.iter().filter(|n| n.2) {
        let p = home.join(rel);
        if !(if *file { p.is_file() } else { p.is_dir() }) {
            return Err(fail(1, format!("no {}", p.display())));
        }
    }
    let tests: String = need
        .iter()
        .map(|(rel, file, _)| {
            format!(
                "test {} {} || {{ echo {} >&2; exit 1; }}\n",
                if *file { "-f" } else { "-d" },
                home_word(rel),
                sh_quote(&format!("no ~/{rel}"))
            )
        })
        .collect();
    let h = &cl.cfg.hosts[remote];
    cl.sh_out(remote, &tests)
        .map_err(|e| fail(1, format!("{} preflight: {}", h.name, e.msg)))?;
    if let Fill::Hf { snap, .. } = fill {
        // Check all three configs before --replace can release the standing segment.
        let local = fs::read_to_string(md.abs.join("config.json"))
            .map_err(|e| fail(1, format!("{}/config.json: {e}", md.abs.display())))?;
        let configs = [
            (
                cl.cfg.hosts[cl.local].name.clone(),
                format!("~/{}/config.json", md.rel),
                local,
            ),
            (
                h.name.clone(),
                format!("~/{}/config.json", md.rel),
                cl.sh_out(remote, &format!("cat {}/config.json", md.remote()))
                    .map_err(|e| fail(1, format!("{} preflight: {}", h.name, e.msg)))?,
            ),
            (
                h.name.clone(),
                format!("~/{}/config.json (the snapshot)", snap.rel),
                cl.sh_out(remote, &format!("cat {}/config.json", snap.remote()))
                    .map_err(|e| fail(1, format!("{} preflight: {}", h.name, e.msg)))?,
            ),
        ];
        for (host, what, text) in &configs {
            check_config_json(text).map_err(|e| fail(1, format!("{host}: {what} {e}")))?;
        }
        let (repo, rev) = snapshot_id(&snap.abs)?;
        let theirs = cl
            .sh_out(
                remote,
                &format!("cat {}/{}", md.remote(), leo_shm::hf::PROVENANCE_FILE),
            )
            .map_err(|e| fail(1, format!("{} preflight: {}", h.name, e.msg)))?;
        let theirs = serde_json::from_str::<serde_json::Value>(&theirs)
            .map_err(|e| e.to_string())
            .and_then(|v| leo_shm::hf::Provenance::from_json(&v).map_err(|e| format!("{e:#}")));
        let ours = match leo_shm::hf::Provenance::read_meta(&md.abs) {
            Ok(Some(p)) => Ok(p),
            Ok(None) => Err("missing".to_string()),
            Err(e) => Err(format!("{e:#}")),
        };
        for (host, p) in [(&cl.cfg.hosts[cl.local].name, ours), (&h.name, theirs)] {
            let p = p.map_err(|e| {
                fail(
                    1,
                    format!("{host}: ~/{}/{}: {e}", md.rel, leo_shm::hf::PROVENANCE_FILE),
                )
            })?;
            if (p.repo.as_str(), p.revision.as_str()) != (repo.as_str(), rev.as_str()) {
                return Err(fail(
                    1,
                    format!(
                        "{host}: ~/{}/{} names {}@{}, but leo.toml's hf_snapshot is {repo}@{rev}; \
                         rewrite the metadata dir (leo-shmd hf-meta) or fix hf_snapshot",
                        md.rel,
                        leo_shm::hf::PROVENANCE_FILE,
                        p.repo,
                        p.revision
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn check_config_json(text: &str) -> Result<(), String> {
    serde_json::from_str::<serde_json::Value>(text)
        .map(|_| ())
        .map_err(|e| format!("is not JSON: {e}"))
}

/// The repo (`ORG/NAME`) and revision of an HF cache snapshot path `.../models--ORG--NAME/snapshots/<commit>`, as
/// `hf::Checkpoint::open` derives them.
fn snapshot_id(snap: &Path) -> Res<(String, String)> {
    let name = |p: Option<&Path>| {
        p.and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    };
    let rev = name(Some(snap));
    let snaps = snap.parent();
    let repo = name(snaps.and_then(Path::parent));
    match repo
        .strip_prefix("models--")
        .and_then(|r| r.split_once("--"))
    {
        Some((org, n)) if name(snaps) == "snapshots" && !rev.is_empty() => {
            Ok((format!("{org}/{n}"), rev))
        }
        _ => Err(fail(
            2,
            format!(
                "leo.toml hf_snapshot {}: not an HF cache snapshot (.../models--ORG--NAME/snapshots/<commit>)",
                snap.display()
            ),
        )),
    }
}

/// How long host-a's `lease-hold` gets to claim its offer (ssh start included).
const CLAIM: Duration = Duration::from_secs(60);
/// The least a `--replace` waits for the old generation to drain.
const REPLACE_WAIT: Duration = Duration::from_secs(300);
/// How long a release request waits by default for host-a's answer over ssh.
const POLL: Duration = Duration::from_secs(1);

/// The scoped `leoctl hold`.
pub(crate) fn hold(a: HoldArgs) -> i32 {
    match start(a) {
        Ok(code) => code,
        Err(f) => {
            tracing::error!(code = f.code, "[hold] {}", f.msg);
            f.code
        }
    }
}

/// A fill's key: the HF fill's from the model dir's provenance, file mode's from the planned layout's sha256.
fn fill_key(md: &HomePath, fill: &Fill, plan: Option<&str>) -> Res<String> {
    let key = match (fill, plan) {
        (Fill::Hf { .. }, _) => segment_key(KeySource::Hf {
            provenance: &md.abs.join(leo_shm::hf::PROVENANCE_FILE),
        }),
        (Fill::Files, Some(text)) => {
            let head =
                parse_head(text.lines().next().unwrap_or_default()).map_err(|e| fail(1, e))?;
            segment_key(KeySource::Files {
                layout_sha: &head.layout,
            })
        }
        (Fill::Files, None) => unreachable!("file mode plans first"),
    };
    key.map_err(|e| fail(1, format!("the segment key of {}: {e:#}", md.abs.display())))
}

/// Check the TTL and host before planning the fill.
fn check_args(a: &HoldArgs) -> Res<()> {
    check_ttl(a.ttl).map_err(|e| fail(2, e))?;
    crate::launch::on_lock_host("hold runs")
}

/// The two hosts of a scoped hold: this (the lock) host and the other one.
fn pair(cl: &Cluster) -> Res<usize> {
    if cl.n() != 2 {
        return Err(fail(
            crate::launch::EXIT_REFUSED,
            format!("hold pairs two hosts; leo.toml has {}", cl.n()),
        ));
    }
    Ok(1 - cl.local)
}

/// What a fill request asks for: `--replace` replaces the generation advertised on the lock host (else on the other
/// host); without one, or without `--replace`, it is a plain fill (a live generation then refuses it).
fn request(
    cl: &Cluster,
    adm: &Admission,
    remote: usize,
    replace: bool,
    key: String,
) -> SegmentRequest {
    if replace {
        let local = adm
            .roots()
            .segment(cl.local as u32)
            .ok()
            .and_then(|r| leo_lock::read_advert(&r).ok().flatten())
            .map(|ad| ad.generation);
        let found = local.or_else(|| {
            remote_segment(cl, remote)
                .ok()
                .and_then(|v| v["advert"]["generation"].as_str().map(String::from))
        });
        if let Some(generation) = found {
            tracing::info!("[hold] --replace: generation {generation} is released first");
            return SegmentRequest::Replace { generation, key };
        }
    }
    SegmentRequest::Fill { key }
}

/// The live leases' owners, for a refusal: `purpose (pid P)` each.
fn owners(layout: &leo_lock::Layout, adm: &Admission) -> String {
    let live: Vec<String> = adm
        .grants_snapshot()
        .map(|g| g.into_iter().filter(|g| g.live).map(|g| g.id).collect())
        .unwrap_or_default();
    let named: Vec<String> = crate::lease::owner_files(layout)
        .unwrap_or_default()
        .into_iter()
        .filter(|(id, _)| live.contains(id))
        .filter_map(|(_, o)| o.ok())
        .map(|o| format!("{} (pid {})", o.purpose, o.pid))
        .collect();
    if named.is_empty() {
        String::new()
    } else {
        format!("; live leases: {}", named.join(", "))
    }
}

/// The admission's refusal, with the hold's own hints.
fn not_admitted(
    e: &AdmissionError,
    layout: &leo_lock::Layout,
    adm: &Admission,
) -> crate::launch::Fail {
    let mut f = admission_fail(e);
    match e {
        AdmissionError::Timeout { .. } => {
            f.msg += &format!(
                "{}; nothing was started (give --timeout S to wait)",
                owners(layout, adm)
            );
        }
        AdmissionError::Resident { .. } => {
            f.msg += "; to replace it: leoctl hold --replace [--model-dir D] [--ttl S]";
        }
        _ => {}
    }
    f
}

/// What the hold runs with once admitted.
struct Session {
    cl: Cluster,
    remote: usize,
    lo: Dirs,
    hi: Dirs,
    md: HomePath,
    fill: Fill,
    /// File mode: this host's planned manifest.
    plan: Option<String>,
    manifest: String,
    sender_manifest: String,
    fill_addr: String,
    fill_ephemeral: bool,
    layout: Option<String>,
    rd: PathBuf,
    deadline: Instant,
    deadline_unix: i64,
    ttl_s: u64,
    hold_id: String,
}

fn start(a: HoldArgs) -> Res<i32> {
    check_args(&a)?;
    let home = crate::launch::home();
    let cl = Cluster::installed()?;
    let remote = pair(&cl)?;
    let toml_path = leo_paths::config_file();
    let toml = fs::read_to_string(&toml_path)
        .map_err(|e| fail(1, format!("{}: {e}", toml_path.display())))?;
    let (md, fill) = resolve(a.model_dir.as_deref(), &home, &toml).map_err(|e| fail(2, e))?;
    preflight(&cl, remote, &home, &md, &fill)?;
    let plan = match fill {
        Fill::Files => Some(
            leo_shm::repack::plan(&md.abs)
                .map_err(|e| fail(1, format!("repack {}: {e:#}", md.abs.display())))?
                .text,
        ),
        Fill::Hf { .. } => None,
    };
    let key = fill_key(&md, &fill, plan.as_deref())?;

    let layout = layout().map_err(|e| fail(EXIT_TRANSITION, e))?;
    let cfg = &cl.cfg;
    let (n, lock_host) = (cfg.hosts.len() as u32, cfg.lock_index() as u32);
    let adm = layout.admission(n, lock_host).map_err(|e| {
        fail(
            EXIT_TRANSITION,
            format!("the lease epoch does not admit: {e}"),
        )
    })?;
    let req = request(&cl, &adm, remote, a.replace, key);
    let wait = match req {
        SegmentRequest::Replace { .. } => Duration::from_secs(a.timeout).max(REPLACE_WAIT),
        _ => Duration::from_secs(a.timeout),
    };
    let mut anchors = Vec::new();
    let links = match connect_anchors(cfg, &[remote as u32], &mut anchors) {
        Ok(l) => l,
        Err(f) => {
            reap(&mut anchors);
            return Err(f);
        }
    };
    install_signals();
    let signalled = || signal_pending() != 0;
    crate::lease::sweep_owners(&layout, &adm);
    let scope = Scope {
        hosts: leo_lock::HostSet::new((1u32 << n) - 1).expect("at least one host"),
        timed: Timed::Exclusive,
        shm: Shm::Fill,
    };
    tracing::info!(
        "[hold] {} ttl {}s: admitting a fill of every host{}",
        md.abs.display(),
        a.ttl,
        if wait > Duration::ZERO {
            format!(" (waiting up to {} s)", wait.as_secs())
        } else {
            String::new()
        }
    );
    let grant = match adm.admit_segment_remote(scope, &req, Instant::now() + wait, signalled, links)
    {
        Ok(g) => g,
        Err(e) => {
            reap(&mut anchors);
            return Err(not_admitted(&e, &layout, &adm));
        }
    };
    let generation = grant
        .generation()
        .expect("a fill has a generation")
        .to_owned();
    let hold_id = format!("{}-hold-{}", utc_stamp(unix_now()), md.base);
    let rd = crate::launch::run_dir_on(&cl.installs[cl.local].rec, &hold_id);
    let ttl = Duration::from_secs(a.ttl);
    let Some(deadline) = Instant::now().checked_add(ttl) else {
        reap(&mut anchors);
        return Err(fail(2, "--ttl past the clock's range"));
    };
    let purpose = format!(
        "leoctl hold: segment generation {generation} of {}, ttl {}s; release: leoctl request-release",
        md.base, a.ttl
    );
    let owner = crate::lease::write_owner(&layout, cfg, &grant, &purpose, ttl);
    let grant_id = grant.id().to_owned();
    tracing::info!(
        "[hold] generation {generation} admitted (lease {grant_id}); run dir {}",
        rd.display()
    );
    let (fill_addr, fill_ephemeral) = match &fill {
        Fill::Hf { port, .. } => match std::env::var("LEO_FILL_ADDR") {
            Ok(addr) => {
                let ephemeral = addr == "127.0.0.1:0";
                (addr, ephemeral)
            }
            Err(_) => (format!("{}:{port}", cfg.hosts[remote].addr), false),
        },
        Fill::Files => (String::new(), false),
    };
    let s = Session {
        lo: Dirs::of(&cl.installs[cl.local].rec),
        hi: Dirs::of(&cl.installs[remote].rec),
        manifest: format!("manifest-{}.tsv", md.base),
        sender_manifest: format!("manifest-{}.rank{}.tsv", md.base, cl.local),
        layout: std::env::var("LEO_HF_LAYOUT").ok(),
        deadline_unix: unix_now().saturating_add(a.ttl as i64),
        ttl_s: a.ttl,
        cl,
        remote,
        md,
        fill,
        plan,
        fill_addr,
        fill_ephemeral,
        rd,
        deadline,
        hold_id,
    };
    // the fill's grant ends once it became the parts: its owner file goes then (status shows the segments)
    let mut owner = owner;
    let mut ended = || {
        if let Some(p) = owner.take() {
            crate::lease::release_owner(&adm, &grant_id, &p);
        }
    };
    let (code, why) = s.run(grant, &generation, &mut anchors, &mut ended);
    reap(&mut anchors);
    ended();
    tracing::info!(
        code,
        "[hold] done ({why}), exit {code}; logs in {}",
        s.rd.display()
    );
    released_event(&why, code, &s.rd);
    Ok(code)
}

/// This host's part, held on a thread.
struct Local {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<i32>>,
    code: Option<i32>,
    log: PathBuf,
}

impl Local {
    fn ended(&mut self) -> Option<i32> {
        if self.code.is_none() && self.thread.as_ref().is_some_and(|t| t.is_finished()) {
            self.code = Some(self.thread.take().expect("checked").join().unwrap_or(1));
        }
        self.code
    }

    fn reason(&self) -> String {
        find_event(
            &fs::read_to_string(&self.log).unwrap_or_default(),
            "released",
        )
        .and_then(|v| v["reason"].as_str().map(String::from))
        .unwrap_or_default()
    }
}

impl Session {
    fn host(&self, i: usize) -> &str {
        &self.cl.cfg.hosts[i].name
    }

    /// Admitted: everything up to the release, then the release. Returns (exit code, reason).
    fn run(
        &self,
        mut grant: leo_lock::Grant,
        generation: &str,
        anchors: &mut Vec<Child>,
        resident: &mut dyn FnMut(),
    ) -> (i32, String) {
        if let Err(e) = fs::create_dir_all(&self.rd).and_then(|()| self.write_command(generation)) {
            return (1, format!("the run dir {}: {e}", self.rd.display()));
        }
        if let Err(f) = self.manifests() {
            tracing::error!("[hold] {}", f.msg);
            return (f.code, "failure".into());
        }
        // host-a's part: an offer, claimed by `leo lease-hold` there
        let offer = match grant.offer(self.remote as u32, CLAIM) {
            Ok(o) => o,
            Err(e) => {
                tracing::error!("[hold] no offer for {}: {e}", self.host(self.remote));
                return (EXIT_TRANSITION, "failure".into());
            }
        };
        let mut hi = match self.spawn_hi() {
            Ok(h) => h,
            Err(f) => {
                tracing::error!("[hold] {}", f.msg);
                let _ = grant.cancel(self.remote as u32, offer.token_id);
                return (f.code, "failure".into());
            }
        };
        let written = hi
            .stdin
            .as_mut()
            .expect("piped stdin")
            .write_all(offer.capability.to_line().as_bytes());
        drop(offer.capability);
        let handoff = match written {
            Ok(()) => {
                grant.wait_handoff(self.remote as u32, offer.token_id, Instant::now() + CLAIM)
            }
            Err(e) => Handoff::Unknown(format!("writing the capability: {e}")),
        };
        if handoff != Handoff::Acked {
            let _ = grant.cancel(self.remote as u32, offer.token_id);
            tracing::error!(
                "[hold] {}'s part was not claimed ({handoff:?}): {}; nothing is held",
                self.host(self.remote),
                hi.err_tail()
            );
            drop(grant);
            end_holder(&mut hi);
            return (EXIT_TRANSITION, "failure".into());
        }
        // every remote part is claimed: the grant becomes this host's part (its anchor ends with it)
        let part = match grant.into_residents() {
            Ok(mut parts) if parts.len() == 1 => parts.remove(0),
            Ok(parts) => {
                tracing::error!("[hold] {} local parts, expected 1", parts.len());
                end_holder(&mut hi);
                return (1, "failure".into());
            }
            Err(e) => {
                tracing::error!("[hold] the fill's parts: {e}");
                end_holder(&mut hi);
                return (1, "failure".into());
            }
        };
        reap(anchors);
        resident();
        let (code, why) = self.hold(part, generation, &mut hi);
        let stopped = Instant::now();
        end_holder(&mut hi);
        tracing::info!(
            "[hold] {}'s holder exited {} (released: {}) {:.1} s after the release",
            self.host(self.remote),
            hi.code.unwrap_or(-1),
            or_no(&hi.released_reason()),
            stopped.elapsed().as_secs_f64()
        );
        (code, why)
    }

    /// The run dir's `command.txt`.
    fn write_command(&self, generation: &str) -> std::io::Result<()> {
        let argv: Vec<String> = std::env::args().map(|a| sh_quote(&a)).collect();
        fs::write(
            self.rd.join("command.txt"),
            format!(
                "argv: {}\nmodel_dir: {}\ngeneration: {generation}\nfill: {}\npid: {}\n",
                argv.join(" "),
                self.md.abs.display(),
                match &self.fill {
                    Fill::Files => "files".to_string(),
                    Fill::Hf { snap, .. } => format!("hf ~/{}", snap.rel),
                },
                std::process::id()
            ),
        )
    }

    /// Both manifests, checked against each other and the hosts' ranks.
    fn manifests(&self) -> Res<()> {
        let (lo_text, out) = match &self.fill {
            Fill::Files => {
                let out = self
                    .cl
                    .sh_out(
                        self.remote,
                        &repack_script(&self.hi, &self.md, &self.manifest),
                    )
                    .map_err(|e| {
                        fail(
                            1,
                            format!("repack on {}: {}", self.host(self.remote), e.msg),
                        )
                    })?;
                (self.plan.clone().expect("file mode plans first"), out)
            }
            Fill::Hf { snap, .. } => {
                let mut names = vec![String::new(); self.cl.n()];
                names[self.remote] = self.manifest.clone();
                names[self.cl.local] = self.sender_manifest.clone();
                let script = hf_manifests_script(
                    &self.hi,
                    &self.md,
                    snap,
                    self.layout.as_deref(),
                    &names,
                    self.remote,
                    self.cl.local,
                );
                let out = self.cl.sh_out(self.remote, &script).map_err(|e| {
                    fail(
                        1,
                        format!("hf-manifest on {}: {}", self.host(self.remote), e.msg),
                    )
                })?;
                let (head, text) = out.split_once('\n').unwrap_or((&out, ""));
                (text.to_string(), format!("{head}\n"))
            }
        };
        let path = self.lo.manifest(&self.manifest);
        write_atomic(&path, lo_text.as_bytes())
            .map_err(|e| fail(1, format!("{}: {e}", path.display())))?;
        let lo = parse_head(lo_text.lines().next().unwrap_or_default()).map_err(|e| fail(1, e))?;
        let hi = parse_head(out.lines().next().unwrap_or_default()).map_err(|e| fail(1, e))?;
        if lo.layout != hi.layout {
            return Err(fail(
                1,
                format!("layout_sha256 differs: lo {} hi {}", lo.layout, hi.layout),
            ));
        }
        let n = self.cl.n().to_string();
        for (head, i) in [(&lo, self.cl.local), (&hi, self.remote)] {
            if head.rank != i.to_string() || head.tp != n {
                return Err(fail(
                    1,
                    format!(
                        "{}'s manifest says rank {} of tp {}; leo.toml has rank {i} of {n}",
                        self.host(i),
                        head.rank,
                        head.tp
                    ),
                ));
            }
        }
        tracing::info!(
            "[hold] manifests: layout {}",
            &lo.layout[..lo.layout.len().min(16)]
        );
        Ok(())
    }

    /// `leo lease-hold` on host-a over ssh (pinned batch ssh, keep-alives, no pty), its standard input a pipe.
    fn spawn_hi(&self) -> Res<Holder> {
        let rec = &self.cl.installs[self.remote].rec;
        let leo = &rec.file(LEO).path;
        let ttl = self
            .deadline
            .saturating_duration_since(Instant::now())
            .as_secs_f64()
            .max(0.001);
        let mut words = format!(
            "exec {} lease-hold --host {} --manifest {} --ttl {ttl:.3}",
            sh_quote(&leo.to_string_lossy()),
            self.remote,
            word(&self.hi.manifest(&self.manifest)),
        );
        if let Fill::Hf { snap, .. } = &self.fill {
            let snap = format!("\"$HOME\"/{}", sh_quote(&snap.rel));
            words += &format!(
                " --hf {snap} --send-manifest {} --listen {}",
                word(&self.hi.manifest(&self.sender_manifest)),
                sh_quote(&self.fill_addr)
            );
        }
        let argv = lease_hold_argv(&self.cl.cfg.hosts[self.remote].ssh, &words);
        let mut c = Command::new(&argv[0]);
        c.args(&argv[1..]);
        Holder::spawn(&mut c, &self.rd)
    }

    /// This host's part on a thread (HF fill: once host-a's sender listens), both parts ready, then the hold until a
    /// reason to release, then this host's release. Returns (exit code, reason).
    fn hold(
        &self,
        part: leo_lock::ResidentPart,
        generation: &str,
        hi: &mut Holder,
    ) -> (i32, String) {
        let source = match &self.fill {
            Fill::Files => Source::Files,
            Fill::Hf { .. } => match self.sender_addr(hi) {
                Ok(addr) => Source::Net(addr),
                Err(r) => return r,
            },
        };
        let log = self.rd.join("holder-lo.jsonl");
        let args = ScopedHold {
            manifest: self.lo.manifest(&self.manifest),
            ttl: self
                .deadline
                .saturating_duration_since(Instant::now())
                .as_secs_f64()
                .max(0.001),
            threads: 16,
            free_wait: 30.0,
            min_free_gb: leo_shm::holder::MIN_FREE_GB,
            fill_floor_gb: leo_shm::holder::FILL_FLOOR_GB,
            source,
            events: Some(log.clone()),
        };
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let thread = std::thread::spawn(move || {
            hold_part(part, &args, &move || flag.load(Ordering::SeqCst))
        });
        let mut lo = Local {
            stop,
            thread: Some(thread),
            code: None,
            log,
        };
        let mut r = self.until_release(&mut lo, generation, hi);
        // a part released on its own (its TTL, or a release request of the generation): the other drains the same
        // way, waiting for its users without bound; only a signal or a failure meanwhile turns it into a stop
        if r.0 == 0
            && let Some(stop) = self.drain_rest(&mut lo, hi, generation, &r.1)
        {
            r = stop;
        }
        // a stop (a signal, a failure, or both parts already ended): this host's part stops (a stop drain gives its
        // users a grace, then abandons: nothing is reclaimed); closing host-a's input does the same there
        lo.stop.store(true, Ordering::SeqCst);
        drop(hi.stdin.take());
        if let Some(t) = lo.thread.take() {
            let code = t.join().unwrap_or(1);
            lo.code.get_or_insert(code);
        }
        tracing::info!(
            "[hold] {}'s part ended {} (released: {})",
            self.host(self.cl.local),
            lo.code.unwrap_or(-1),
            or_no(&lo.reason())
        );
        r
    }

    /// HF fill: host-a's sender's address, once it listens (at most [`SENDER_LIMIT`]).
    fn sender_addr(&self, hi: &mut Holder) -> Result<String, (i32, String)> {
        let t0 = Instant::now();
        loop {
            if let Some(r) = self.signalled() {
                return Err(r);
            }
            if let Some(v) = find_event(&hi.log(), "listening") {
                let addr = v["addr"].as_str().unwrap_or_default().to_string();
                if !self.fill_ephemeral {
                    return Ok(self.fill_addr.clone());
                }
                return match addr.parse::<std::net::SocketAddrV4>() {
                    Ok(a) if *a.ip() == std::net::Ipv4Addr::LOCALHOST && a.port() != 0 => Ok(addr),
                    _ => Err(failed(format!(
                        "the sender reported an invalid listening address: {addr:?}"
                    ))),
                };
            }
            if let Some(code) = hi.exited() {
                return Err(failed(format!(
                    "{}'s holder exited {code} before its sender listened: {}",
                    self.host(self.remote),
                    hi.err_tail()
                )));
            }
            if t0.elapsed() > SENDER_LIMIT {
                return Err(failed(format!(
                    "the sender on {} was not listening within {} s",
                    self.host(self.remote),
                    SENDER_LIMIT.as_secs()
                )));
            }
            sleep(TICK);
        }
    }

    /// A signal to this process: the only reason to stop the parts besides a failure.
    fn signalled(&self) -> Option<(i32, String)> {
        let sig = signal_pending();
        (sig != 0).then(|| (128 + sig, format!("signal {sig}")))
    }

    /// A reason to release now: a signal, or either part's end. A part that ended releasing (its own TTL, or a
    /// release request) is exit 0 and the other part drains the same way ([`Session::drain_rest`]); anything else is
    /// a failure. The TTL is the parts' own: each drains at it without bound.
    fn stop_reason(&self, lo: &mut Local, hi: &mut Holder) -> Option<(i32, String)> {
        if let Some(r) = self.signalled() {
            return Some(r);
        }
        if let Some(code) = lo.ended() {
            let why = lo.reason();
            return Some(match (code, why.as_str()) {
                (0, "release-request" | "ttl") => (0, why),
                _ => failed(format!(
                    "{}'s part ended {code} (released: {})",
                    self.host(self.cl.local),
                    or_no(&why)
                )),
            });
        }
        if let Some(code) = hi.exited() {
            let why = hi.released_reason();
            return Some(match (code, why.as_str()) {
                (0, "release-request" | "ttl") => (0, why),
                _ => failed(format!(
                    "{}'s holder exited {code} (released: {}): {}",
                    self.host(self.remote),
                    or_no(&why),
                    hi.err_tail()
                )),
            });
        }
        None
    }

    /// Waits for both parts to advertise `generation`, reports ready, then holds until a reason to release.
    fn until_release(&self, lo: &mut Local, generation: &str, hi: &mut Holder) -> (i32, String) {
        let t0 = Instant::now();
        let lo_roots = match self.lo_roots() {
            Ok(r) => r,
            Err(f) => return (f.code, f.msg),
        };
        let (lo_ready, hi_ready) = loop {
            if let Some(r) = self.stop_reason(lo, hi) {
                return r;
            }
            let lo_ready = advertised(&lo_roots, generation)
                .then(|| find_event(&fs::read_to_string(&lo.log).unwrap_or_default(), "ready"))
                .flatten();
            let hi_ready = find_event(&hi.log(), "ready").filter(|v| v["generation"] == generation);
            if let (Some(l), Some(h)) = (lo_ready, hi_ready) {
                break (l, h);
            }
            if t0.elapsed() > READY_LIMIT {
                return failed(format!(
                    "the parts were not both ready within {} s",
                    READY_LIMIT.as_secs()
                ));
            }
            sleep(TICK);
        };
        if lo_ready["layout_sha256"] != hi_ready["layout_sha256"] {
            return failed(format!(
                "the parts' layouts differ: lo {} hi {}",
                lo_ready["layout_sha256"], hi_ready["layout_sha256"]
            ));
        }
        let bytes = lo_ready["total_bytes"].as_u64().unwrap_or(0);
        let sha = lo_ready["manifest_sha256"].as_str().unwrap_or("?");
        let pid = std::process::id();
        tracing::info!(
            "ready resident {bytes} {} {sha} {pid} generation {generation}",
            self.deadline_unix
        );
        let part = |i: usize, v: &Value| {
            json!({
                "host": self.host(i),
                "pid": v["pid"],
                "bytes": v["total_bytes"],
                "fill_s": v["fill_ms"].as_f64().map(|ms| ms / 1e3),
                "gbps": v["fill_gbps"],
                "source": v["source"],
            })
        };
        crate::out::event(
            "ready",
            json!({
                "hold_id": self.hold_id,
                "run_dir": self.rd,
                "model_dir": self.md.base,
                "generation": generation,
                "segment": {"state": "resident", "bytes": bytes, "expires": self.deadline_unix,
                    "manifest_sha256": sha, "holder_pid": pid},
                "ttl_s": self.ttl_s,
                "expires": self.deadline_unix,
                "ready_s": t0.elapsed().as_secs_f64(),
                "holders": [part(self.cl.local, &lo_ready), part(self.remote, &hi_ready)],
            }),
        );
        tracing::info!(
            "[hold] generation {generation} ready on {} and {} in {:.1} s; model_dir {}; expires {}",
            self.host(self.cl.local),
            self.host(self.remote),
            t0.elapsed().as_secs_f64(),
            self.md.base,
            utc_iso(self.deadline_unix)
        );
        loop {
            if let Some(r) = self.stop_reason(lo, hi) {
                return r;
            }
            sleep(TICK);
        }
    }

    /// One part released on its own (`why`: `ttl` or `release-request`): asks the other to release the generation
    /// too (a request; its TTL is its own), then waits without bound until both parts have drained. `None`: both
    /// ended releasing; `Some`: a signal or a failure meanwhile, to be turned into a stop by the caller.
    fn drain_rest(
        &self,
        lo: &mut Local,
        hi: &mut Holder,
        generation: &str,
        why: &str,
    ) -> Option<(i32, String)> {
        if why == "release-request" {
            if lo.ended().is_none() {
                match self.lo_roots().and_then(|r| {
                    leo_lock::request_release(&r, generation).map_err(|e| fail(1, e.to_string()))
                }) {
                    Ok(o) => tracing::info!("[hold] {}: release {o:?}", self.host(self.cl.local)),
                    Err(f) => {
                        return Some(failed(format!(
                            "asking this host's part to release: {}",
                            f.msg
                        )));
                    }
                }
            }
            if hi.exited().is_none() {
                match self.release_remote(generation) {
                    Ok(o) => tracing::info!("[hold] {}: release {o}", self.host(self.remote)),
                    Err(f) => {
                        return Some(failed(format!(
                            "asking {}'s part to release: {}",
                            self.host(self.remote),
                            f.msg
                        )));
                    }
                }
            }
        }
        tracing::info!(
            "[hold] {why}: both parts drain, each waiting for its users to end (no deadline)"
        );
        let clean =
            |code: i32, reason: &str| code == 0 && matches!(reason, "release-request" | "ttl");
        loop {
            if let Some(r) = self.signalled() {
                return Some(r);
            }
            if let Some(code) = lo.ended() {
                let reason = lo.reason();
                if !clean(code, &reason) {
                    return Some(failed(format!(
                        "{}'s part ended {code} (released: {})",
                        self.host(self.cl.local),
                        or_no(&reason)
                    )));
                }
            }
            if let Some(code) = hi.exited() {
                let reason = hi.released_reason();
                if !clean(code, &reason) {
                    return Some(failed(format!(
                        "{}'s holder exited {code} (released: {}): {}",
                        self.host(self.remote),
                        or_no(&reason),
                        hi.err_tail()
                    )));
                }
            }
            if lo.code.is_some() && hi.code.is_some() {
                return None;
            }
            sleep(TICK);
        }
    }

    /// Asks host-a's holder of `generation` to release it (`leo lease-segment release` over ssh).
    fn release_remote(&self, generation: &str) -> Res<String> {
        let leo = &self.cl.installs[self.remote].rec.file(LEO).path;
        self.cl
            .sh_out(
                self.remote,
                &format!(
                    "exec {} lease-segment --host {} release --generation {}",
                    sh_quote(&leo.to_string_lossy()),
                    self.remote,
                    sh_quote(generation)
                ),
            )
            .map(|o| o.trim().to_string())
    }

    fn lo_roots(&self) -> Res<SegmentRoots> {
        segment_roots(&self.cl.cfg)
    }
}

/// A failure's (exit code, reason), logged.
fn failed(msg: String) -> (i32, String) {
    tracing::error!("[hold] {msg}");
    (1, "failure".into())
}

fn or_no(s: &str) -> &str {
    if s.is_empty() { "no" } else { s }
}

/// Closes host-a's input (its part drains), waits for its ssh (bounded), then SIGTERM, then SIGKILL of that ssh
/// client (this process's own child): the session's end is host-a's release either way.
fn end_holder(h: &mut Holder) {
    drop(h.stdin.take());
    for (limit, sig) in [(HOLDER_WAIT, libc::SIGTERM), (KILL_GRACE, libc::SIGKILL)] {
        let end = Instant::now() + limit;
        while h.exited().is_none() && Instant::now() < end {
            sleep(Duration::from_millis(50));
        }
        if h.code.is_some() {
            return;
        }
        tracing::warn!("[hold] the hi holder's ssh is still running: signal {sig}");
        crate::launch::signal(h.child.id() as i32, sig);
    }
    let _ = h.child.wait();
    h.code.get_or_insert(137);
}

/// Whether `roots` advertise `generation`.
fn advertised(roots: &SegmentRoots, generation: &str) -> bool {
    matches!(leo_lock::read_advert(roots), Ok(Some(ad)) if ad.generation == generation)
}

/// The ssh of `leo lease-hold` (or another `leo` applet with standard input) on a remote host: batch mode, the host
/// key pinned, keep-alives so a dead link ends the session, no pty (a pty would echo the capability).
fn lease_hold_argv(alias: &str, words: &str) -> Vec<String> {
    Ssh::SESSION.argv(&[], alias, Some(words))
}

/// The lock host's segment roots.
fn segment_roots(cfg: &Config) -> Res<SegmentRoots> {
    let layout = layout().map_err(|e| fail(EXIT_TRANSITION, e))?;
    let lock_host = cfg.lock_index() as u32;
    layout
        .admission(cfg.hosts.len() as u32, lock_host)
        .map_err(|e| fail(EXIT_TRANSITION, format!("the lease epoch: {e}")))?
        .roots()
        .segment(lock_host)
        .map_err(|e| fail(EXIT_TRANSITION, format!("the segment directory: {e}")))
}

/// Host `i`'s segment as `leo lease-segment status` reports it there (one JSON object).
fn remote_segment(cl: &Cluster, i: usize) -> Res<Value> {
    let leo = &cl.installs[i].rec.file(LEO).path;
    let out = cl.sh_out(
        i,
        &format!(
            "exec {} lease-segment --host {i} status",
            sh_quote(&leo.to_string_lossy())
        ),
    )?;
    serde_json::from_str(out.trim()).map_err(|e| {
        fail(
            1,
            format!(
                "{}: lease-segment status: {e}: {out:?}",
                cl.cfg.hosts[i].name
            ),
        )
    })
}

/// One host's segment: (host name, its report). The report is `{"advert": {...} | null, "live": bool | null,
/// "error": null | why}`; a read that fails is never reported as no segment.
fn segments(cl: &Cluster) -> Vec<(String, Value)> {
    let mut v = Vec::new();
    for i in 0..cl.n() {
        let name = cl.cfg.hosts[i].name.clone();
        let report = if cl.is_local(i) {
            match segment_roots(&cl.cfg) {
                Ok(r) => crate::lease_applets::segment_report(&r),
                Err(f) => json!({"advert": null, "live": null, "error": f.msg}),
            }
        } else {
            remote_segment(cl, i)
                .unwrap_or_else(|f| json!({"advert": null, "live": null, "error": f.msg}))
        };
        v.push((name, report));
    }
    v
}

/// The scoped `leoctl request-release [T]`: every advertised generation's holder on every host is asked to release
/// (here directly, on the other host through `leo lease-segment`); then waits up to `t` s for the advertisements to
/// go. 0 released (or nothing resident), 75 still advertised at the end or a host that cannot be read, 1 a failure.
pub(crate) fn request_release(t: u64) -> i32 {
    report(request_release_res(t), "request-release")
}

fn report(r: Res<i32>, what: &str) -> i32 {
    match r {
        Ok(c) => c,
        Err(f) => {
            tracing::error!(code = f.code, "[{what}] {}", f.msg);
            f.code
        }
    }
}

/// The generations advertised on every host: (host index, generation), or the first host that cannot be read.
fn advertised_generations(cl: &Cluster) -> Res<Vec<(usize, String)>> {
    let mut v = Vec::new();
    for (i, (name, r)) in segments(cl).into_iter().enumerate() {
        if let Some(e) = r["error"].as_str() {
            return Err(fail(
                EXIT_TRANSITION,
                format!("{name}'s segment cannot be read: {e}"),
            ));
        }
        if let Some(g) = r["advert"]["generation"].as_str() {
            v.push((i, g.to_string()));
        }
    }
    Ok(v)
}

fn request_release_res(t: u64) -> Res<i32> {
    crate::launch::on_lock_host("request-release runs")?;
    let cl = Cluster::installed()?;
    let found = advertised_generations(&cl)?;
    if found.is_empty() {
        tracing::info!("[request-release] no segment generation is advertised on any host");
        return Ok(0);
    }
    for (i, g) in &found {
        let name = &cl.cfg.hosts[*i].name;
        let outcome = if cl.is_local(*i) {
            segment_roots(&cl.cfg).and_then(|r| {
                leo_lock::request_release(&r, g)
                    .map(|o| format!("{o:?}"))
                    .map_err(|e| fail(1, e.to_string()))
            })
        } else {
            let leo = &cl.installs[*i].rec.file(LEO).path;
            cl.sh_out(
                *i,
                &format!(
                    "exec {} lease-segment --host {i} release --generation {}",
                    sh_quote(&leo.to_string_lossy()),
                    sh_quote(g)
                ),
            )
            .map(|o| o.trim().to_string())
        };
        match outcome {
            Ok(o) => tracing::info!("[request-release] {name}: generation {g}: {o}"),
            Err(f) => tracing::warn!("[request-release] {name}: generation {g}: {}", f.msg),
        }
    }
    let deadline = Instant::now() + Duration::from_secs(t);
    loop {
        let left = advertised_generations(&cl)?;
        if !left.iter().any(|l| found.contains(l)) {
            tracing::info!("[request-release] released");
            return Ok(0);
        }
        if Instant::now() >= deadline {
            let names: Vec<String> = left
                .iter()
                .map(|(i, g)| format!("{} {g}", cl.cfg.hosts[*i].name))
                .collect();
            return Err(fail(
                EXIT_TRANSITION,
                format!(
                    "still advertised after {t} s: {} (a holder drains until its users end; `leoctl status` lists them)",
                    names.join(", ")
                ),
            ));
        }
        sleep(POLL);
    }
}

/// The scoped `leoctl segment [--model-dir D]`: `resident <generation> ...` when every host advertises the same live
/// generation (of D's key, when given), `none` when no host advertises one, else `other`; the `segment` event with
/// each host's report. A host that cannot be read is `unknown` (exit 75), never none.
pub(crate) fn segment(model_dir: Option<&Path>) -> i32 {
    report(segment_res(model_dir), "segment")
}

fn segment_res(model_dir: Option<&Path>) -> Res<i32> {
    crate::launch::on_lock_host("segment runs")?;
    let cl = Cluster::installed()?;
    let want = match model_dir {
        Some(d) => Some(dir_key(d)?),
        None => None,
    };
    let hosts = segments(&cl);
    let unreadable = hosts.iter().any(|(_, r)| !r["error"].is_null());
    let ads: Vec<&Value> = hosts.iter().map(|(_, r)| &r["advert"]).collect();
    let first = ads[0];
    let same = !first.is_null()
        && ads
            .iter()
            .all(|a| a["generation"] == first["generation"] && a["epoch"] == first["epoch"]);
    let live = hosts.iter().all(|(_, r)| r["live"] == true);
    let keyed = want.as_ref().is_none_or(|k| first["key"] == k.as_str());
    let state = if unreadable {
        "unknown"
    } else if ads.iter().all(|a| a.is_null()) {
        "none"
    } else if same && live && keyed {
        "resident"
    } else {
        "other"
    };
    let line = match state {
        "resident" => format!(
            "resident generation {} epoch {} key {} since {}",
            first["generation"].as_str().unwrap_or("?"),
            first["epoch"].as_str().unwrap_or("?"),
            first["key"].as_str().unwrap_or("?"),
            first["since"]
        ),
        s => s.to_string(),
    };
    tracing::info!("{line}");
    let per: Vec<Value> = hosts
        .iter()
        .map(|(name, r)| {
            let mut r = r.clone();
            r["host"] = json!(name);
            r
        })
        .collect();
    crate::out::event(
        "segment",
        json!({"state": state, "generation": (state == "resident").then(|| first["generation"].clone()), "hosts": per}),
    );
    Ok(if unreadable { EXIT_TRANSITION } else { 0 })
}

/// The segment key of model dir `d`: its `provenance.json`'s (an HF metadata dir), else its planned layout's.
fn dir_key(d: &Path) -> Res<String> {
    let prov = d.join(leo_shm::hf::PROVENANCE_FILE);
    let key = if prov.is_file() {
        segment_key(KeySource::Hf { provenance: &prov })
    } else {
        let plan =
            leo_shm::repack::plan(d).map_err(|e| fail(1, format!("{}: {e:#}", d.display())))?;
        let head =
            parse_head(plan.text.lines().next().unwrap_or_default()).map_err(|e| fail(1, e))?;
        segment_key(KeySource::Files {
            layout_sha: &head.layout,
        })
    };
    key.map_err(|e| fail(1, format!("the segment key of {}: {e:#}", d.display())))
}

/// The `segments` of `leoctl status` under a committed epoch: one entry per host (`host`, `generation`, `epoch`,
/// `key`, `since`, `live`, `error`); a host that cannot be read has null fields and its `error`, never "none".
pub(crate) fn status_segments() -> Value {
    let cl = match Cluster::installed() {
        Ok(c) => c,
        Err(f) => return json!([{"host": null, "generation": null, "live": null, "error": f.msg}]),
    };
    Value::Array(
        segments(&cl)
            .into_iter()
            .map(|(name, r)| {
                json!({
                    "host": name,
                    "generation": r["advert"]["generation"],
                    "epoch": r["advert"]["epoch"],
                    "key": r["advert"]["key"],
                    "since": r["advert"]["since"],
                    "live": r["live"],
                    "error": r["error"],
                })
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOML: &str = "model_dir = \"~/models/flash-1017\"\nrdma_dev = \"x\"\n\
        hf_snapshot = \"~/hub/models--o--n/snapshots/abc\"\nengram_dir = \"~/models/engram\"\n\
        [ports]\nhttp = 1\nfill = 18083\n";

    #[test]
    fn ttl_bounds() {
        assert!(check_ttl(0).is_err());
        assert!(check_ttl(1).is_ok());
        assert!(check_ttl(30 * 24 * 3600).is_ok());
        assert!(check_ttl(1_000_000_000).is_ok());
        assert!(check_ttl(MAX_TTL).is_ok());
        assert!(check_ttl(MAX_TTL + 1).is_err());
    }

    #[test]
    fn serve_ttl_is_required_and_checked() {
        let example = include_str!("../../../leo.example.toml");
        assert_eq!(serve_ttl(example), Ok(43200));
        let missing = serve_ttl(TOML).unwrap_err();
        assert!(missing.contains("no [hold] serve_ttl_s"), "{missing}");
        let empty = serve_ttl(&format!("{TOML}[hold]\n")).unwrap_err();
        assert!(empty.contains("no [hold] serve_ttl_s"), "{empty}");
        assert_eq!(
            serve_ttl(&format!("{TOML}[hold]\nserve_ttl_s = 60\n")),
            Ok(60)
        );
        for bad in [
            "serve_ttl_s = 0",
            "serve_ttl_s = 10000000001",
            "serve_ttl = 60",
        ] {
            let e = serve_ttl(&format!("{TOML}[hold]\n{bad}\n")).unwrap_err();
            assert!(e.contains("serve_ttl"), "{bad}: {e}");
        }
    }

    #[test]
    fn model_dir_default_and_args() {
        let home = Path::new("/Users/u");
        let hp = |rel: &str| HomePath {
            abs: home.join(rel),
            rel: rel.into(),
            base: Path::new(rel)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned(),
        };
        // the default: the HF fill of leo.toml's metadata dir
        let (d, fill) = resolve(None, home, TOML).unwrap();
        assert_eq!(d, hp("models/flash-1017"));
        assert_eq!(
            fill,
            Fill::Hf {
                snap: hp("hub/models--o--n/snapshots/abc"),
                engram: hp("models/engram"),
                port: 18083,
            }
        );
        assert_eq!(d.remote(), "\"$HOME\"/'models/flash-1017'");
        // --model-dir: file mode, leo.toml not needed
        let (d, fill) = resolve(Some(Path::new("~/m/tp2/")), home, "").unwrap();
        assert_eq!((d.rel.as_str(), d.base.as_str()), ("m/tp2", "tp2"));
        assert_eq!(fill, Fill::Files);
        let (d, _) = resolve(Some(Path::new("/Users/u/a b/x")), home, TOML).unwrap();
        assert_eq!(d.remote(), "\"$HOME\"/'a b/x'");
        for bad in [
            "/opt/models/tp2",
            "/Users/u",
            "~",
            "/Users/u/../v/tp2",
            "/Users/uu/tp2",
        ] {
            assert!(resolve(Some(Path::new(bad)), home, TOML).is_err(), "{bad}");
        }
        // the HF fill needs every key
        for k in ["hf_snapshot", "engram_dir", "fill"] {
            let t: String = TOML
                .lines()
                .filter(|l| !l.starts_with(k))
                .map(|l| format!("{l}\n"))
                .collect();
            let e = resolve(None, home, &t).unwrap_err();
            assert!(e.contains(k) && e.contains("--model-dir D"), "{e}");
        }
        let outside = TOML.replace("~/hub", "/opt/hub");
        assert!(
            resolve(None, home, &outside)
                .unwrap_err()
                .contains("hf_snapshot /opt/hub")
        );
        assert!(resolve(None, home, "rdma_dev = \"x\"\n").is_err());
    }

    #[test]
    fn undeclared_top_level_keys_are_ignored() {
        let home = Path::new("/h");
        let toml = format!(
            r#"dfly2_snapshot = "~/hub/s"
dfly2_dir = "~/models/other"
dfly2_prefilter = "~/models/filter"
dfly2_prefilter_k = 64
{TOML}"#
        );
        assert_eq!(
            resolve(None, home, &toml).unwrap(),
            resolve(None, home, TOML).unwrap()
        );
    }

    #[test]
    fn dirs_name_the_hosts_manifests() {
        let d = dirs(Path::new("/h"));
        for name in ["manifest-flash-1017.tsv", "manifest-flash-1017.rank1.tsv"] {
            assert_eq!(
                d.manifest(name),
                Path::new("/h/.local/share/leo/shm").join(name)
            );
        }
    }

    #[test]
    fn hf_manifests_use_the_default_layout() {
        let home = Path::new("/h");
        let (md, Fill::Hf { snap, .. }) = resolve(None, home, TOML).unwrap() else {
            panic!("expected HF fill");
        };
        let manifests = [
            "manifest-flash-1017.tsv".into(),
            "manifest-flash-1017.rank1.tsv".into(),
        ];
        let m = hf_manifests_script(&dirs(home), &md, &snap, None, &manifests, 0, 1);
        assert!(
            m.contains(
                "hf-manifest --hf \"$HOME\"/'hub/models--o--n/snapshots/abc' --rank 0 --size 2 --model-dir-name 'flash-1017'"
            ),
            "{m}"
        );
        assert!(!m.contains("--layout"), "{m}");
    }

    #[test]
    fn preflight_refuses_malformed_config() {
        assert!(check_config_json("{").unwrap_err().contains("is not JSON:"));
        check_config_json("{}").unwrap();
    }

    #[test]
    fn snapshot_id_as_checkpoint_open() {
        let p = Path::new(
            "/Users/u/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/08c8657f",
        );
        let (repo, rev) = snapshot_id(p).unwrap();
        assert_eq!(
            (repo.as_str(), rev.as_str()),
            ("deepseek-ai/DeepSeek-V4.1-Flash-1017", "08c8657f")
        );
        for bad in [
            "/u/hub/models--x/snapshots/r",
            "/u/hub/models--a--b/other/r",
            "/u/r",
        ] {
            assert!(snapshot_id(Path::new(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn ready_from_mixed_jsonl() {
        let text = "garbage\n{\"event\":\"evict\",\"gb\":1}\n{not json\n\
            {\"event\":\"ready\",\"pid\":42,\"name\":\"/leo-shmd.42\",\"mode\":\"fd\",\"total_bytes\":16384,\
            \"socket\":\"/s\",\"manifest_sha256\":\"m\",\"layout_sha256\":\"l\",\"content_sha256\":\"c\",\"fill_ms\":1.5}\n\
            {\"event\":\"released\",\"reason\":\"ttl\"}\n";
        let r = find_event(text, "ready").unwrap();
        assert_eq!(r["pid"], 42);
        assert_eq!(r["total_bytes"], 16384);
        assert_eq!(r["layout_sha256"], "l");
        assert_eq!(find_event(text, "released").unwrap()["reason"], "ttl");
        assert!(find_event("{\"event\":\"evict\"}\n", "ready").is_none());
    }

    #[test]
    fn manifest_head_from_repack() {
        let d = tempfile::tempdir().unwrap();
        let shard = d.path().join("tp2");
        fs::create_dir(&shard).unwrap();
        let header = serde_json::json!({
            "__metadata__": {"omlx_tensor_rank": "1", "omlx_tensor_size": "2"},
            "a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
        })
        .to_string();
        let mut b = (header.len() as u64).to_le_bytes().to_vec();
        b.extend(header.as_bytes());
        b.extend([1, 2, 3, 4]);
        fs::write(shard.join("model-00001-of-00001.safetensors"), b).unwrap();
        fs::write(
            shard.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"model-00001-of-00001.safetensors"}}"#,
        )
        .unwrap();
        let plan = leo_shm::repack::plan(&shard).unwrap();
        let h = parse_head(plan.text.lines().next().unwrap()).unwrap();
        assert_eq!(h.layout, hex::encode(plan.layout_sha));
        assert_eq!((h.rank.as_str(), h.tp.as_str()), ("1", "2"));
        assert!(parse_head("# other header").is_err());
        assert!(parse_head("# shmw-manifest v1 page=1 rank=0 tp=2").is_err());
    }

    fn dirs(home: &Path) -> Dirs {
        Dirs {
            shmd: home.join("x bin/leo-shmd"),
            data: home.join(".local/share/leo"),
        }
    }
    #[test]
    fn the_lease_hold_ssh_is_pinned_batch_with_keep_alives_and_no_pty() {
        let v = lease_hold_argv("host-a", "exec '/x/leo' lease-hold --host 0");
        assert_eq!(v[0], "ssh");
        for o in [
            "BatchMode=yes",
            "StrictHostKeyChecking=yes",
            "ConnectTimeout=10",
            "ServerAliveInterval=15",
            "ServerAliveCountMax=3",
        ] {
            assert!(v.windows(2).any(|w| w == ["-o", o]), "{o}: {v:?}");
        }
        assert!(!v.iter().any(|a| a == "-tt" || a == "-t"));
        assert_eq!(v[v.len() - 3..v.len() - 1], ["--", "host-a"]);
        assert_eq!(v[v.len() - 1], "exec '/x/leo' lease-hold --host 0");
    }
}
