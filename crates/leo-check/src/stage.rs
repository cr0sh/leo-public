//! This host's side of staging: the source tree and its manifest, the fixtures and their ids, the peer probe over
//! batch ssh (its sync record and state dir), the bootstrap of leo-check itself onto the remote host (verified there
//! with `shasum` before its rename), and the calls of the remote subcommands ([`crate::remote`]), with transfers as
//! a tar on ssh's standard input.

pub(crate) mod cache;
use crate::capture::{self, Capture, Phase, StageError};
use crate::remote::{Inventory, dir_id};
use crate::tar::Writer;
use crate::util::{HashCache, sha256_hex, ssh_argv};
use leo_paths::config::Host;
use leo_paths::host::{sh_quote, status_code};
use leo_paths::install::{Install, LEO, RecordError};
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// One file of the staged tree. Git provenance is deliberately not part of its identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TreeFile {
    File {
        rel: String,
        exec: bool,
        sha256: String,
    },
    Link {
        rel: String,
        target: String,
    },
}

impl TreeFile {
    pub(crate) fn rel(&self) -> &str {
        match self {
            Self::File { rel, .. } | Self::Link { rel, .. } => rel,
        }
    }
    /// Its MANIFEST line under `tree/`.
    pub fn line(&self) -> String {
        match self {
            TreeFile::File { rel, exec, sha256 } => {
                format!("{sha256} {} tree/{rel}", if *exec { "x" } else { "-" })
            }
            TreeFile::Link { rel, target } => {
                format!("{} l tree/{rel}", sha256_hex(target.as_bytes()))
            }
        }
    }
}

const NEW_FILE_LIMIT: u64 = 16 << 20;
const NEW_TOTAL_LIMIT: u64 = 64 << 20;

/// One read of the index and working tree. `-t` marks untracked entries with `?`.
fn tree_names(ws: &Path, focused: bool) -> Result<BTreeMap<String, bool>, String> {
    let mut git = Command::new("git");
    git.args([
        "--no-optional-locks",
        "-c",
        "core.fsmonitor=false",
        "ls-files",
        "-z",
        "-t",
        "--cached",
    ]);
    if focused {
        git.args(["--others", "--exclude-standard"]);
    }
    let o = git
        .current_dir(ws)
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| format!("git: {e}"))?;
    if !o.status.success() {
        return Err(format!("git ls-files exited {:?}", o.status.code()));
    }
    let mut names = BTreeMap::new();
    for entry in o.stdout.split(|&b| b == 0).filter(|e| !e.is_empty()) {
        let [tag, b' ', name @ ..] = entry else {
            return Err("git ls-files returned an untagged path".into());
        };
        if name.starts_with(b"target/") {
            continue;
        }
        let rel = std::str::from_utf8(name)
            .map_err(|_| format!("non-UTF-8 path: {:?}", String::from_utf8_lossy(name)))?;
        if rel.contains(['\r', '\n']) {
            return Err(format!(
                "cannot stage a path containing a line break: {rel:?}"
            ));
        }
        names.insert(rel.to_owned(), *tag == b'?');
    }
    Ok(names)
}

/// Keep relative links as links. Only leading `..` components are safe to count:
/// in `dir/../...`, `dir` may itself be a link to a shallower directory.
fn local_link(rel: &str, target: &Path) -> bool {
    use std::path::Component;
    let mut parents = Path::new(rel).parent().unwrap().components().count();
    for c in target.components() {
        match c {
            Component::CurDir => (),
            Component::ParentDir if parents > 0 => parents -= 1,
            Component::Normal(_) => parents = 0,
            _ => return false,
        }
    }
    true
}

/// Tracked files as they are on disk (absent files omitted). Focused tests also get
/// new non-ignored files, bounded before hashing; the long check stays tracked-only.
pub(crate) fn tree(
    ws: &Path,
    cache: &mut HashCache,
    focused: bool,
) -> Result<Vec<TreeFile>, StageError> {
    let names = tree_names(ws, focused)?;
    inventory_tree(ws, cache, focused, names)
}

fn inventory_tree(
    ws: &Path,
    cache: &mut HashCache,
    focused: bool,
    names: BTreeMap<String, bool>,
) -> Result<Vec<TreeFile>, StageError> {
    let mut v = Vec::new();
    let mut total = 0;
    for (rel, untracked) in names {
        let p = ws.join(&rel);
        // An indexed directory can have been replaced by a link in the working tree.
        if focused
            && Path::new(&rel)
                .ancestors()
                .skip(1)
                .any(|dir| !dir.as_os_str().is_empty() && ws.join(dir).is_symlink())
        {
            return Err(format!("cannot stage {rel} through a symlink").into());
        }
        let m = match fs::symlink_metadata(&p) {
            Ok(m) => m,
            // A tracked path that was already absent is simply not part of the working tree.
            Err(e) if capture::disappeared(&e) && !untracked => continue,
            Err(e) if capture::disappeared(&e) => {
                return Err(capture::changed(Phase::Inventory, &p, e));
            }
            Err(e) => return Err(format!("inventory {}: {e}", p.display()).into()),
        };
        if untracked {
            let size = m.len();
            if size > NEW_FILE_LIMIT {
                return Err(format!(
                    "untracked {rel}: {size} bytes, over the staging limit of {NEW_FILE_LIMIT} bytes per file"
                ).into());
            }
            total += size;
            if total > NEW_TOTAL_LIMIT {
                return Err(format!(
                    "untracked {rel} ({size} bytes) brings the total to {total} bytes, \
                     over the untracked staging limit of {NEW_TOTAL_LIMIT} bytes"
                )
                .into());
            }
        }
        let read_error = |e: std::io::Error| {
            if capture::disappeared(&e)
                || matches!(
                    e.kind(),
                    std::io::ErrorKind::InvalidInput | std::io::ErrorKind::IsADirectory
                )
            {
                capture::changed(Phase::Inventory, &p, e)
            } else {
                format!("inventory {}: {e}", p.display()).into()
            }
        };
        if m.file_type().is_symlink() {
            let target = fs::read_link(&p).map_err(read_error)?;
            tree_file_still_at(&p, &m, read_error)?;
            if focused && !local_link(&rel, &target) {
                return Err(
                    format!("cannot verify link {rel} stays in the workspace: {target:?}").into(),
                );
            }
            let target = target
                .into_os_string()
                .into_string()
                .map_err(|_| format!("non-UTF-8 link target for {rel}"))?;
            if focused && target.contains(['\r', '\n']) {
                return Err(format!("cannot stage link {rel}: line break in its target").into());
            }
            v.push(TreeFile::Link { rel, target });
        } else if m.is_file() {
            let sha256 = cache.sha256(&p).map_err(read_error)?;
            tree_file_still_at(&p, &m, read_error)?;
            v.push(TreeFile::File {
                rel,
                exec: m.permissions().mode() & 0o111 != 0,
                sha256,
            });
        } else if focused {
            return Err(format!("cannot stage {rel}: not a regular file or a symlink").into());
        }
    }
    Ok(v)
}

fn tree_file_still_at(
    p: &Path,
    before: &fs::Metadata,
    read_error: impl FnOnce(std::io::Error) -> StageError,
) -> Result<(), StageError> {
    let after = fs::symlink_metadata(p).map_err(read_error)?;
    let stamp = |m: &fs::Metadata| {
        (
            m.dev(),
            m.ino(),
            m.len(),
            m.mode(),
            m.mtime(),
            m.mtime_nsec(),
            m.ctime(),
            m.ctime_nsec(),
        )
    };
    if stamp(before) != stamp(&after) {
        return Err(capture::changed(
            Phase::Inventory,
            p,
            "changed while it was inventoried",
        ));
    }
    Ok(())
}
/// The tree's id: the sha256 of its manifest lines.
pub fn tree_id(t: &[TreeFile]) -> String {
    sha256_hex(
        t.iter()
            .map(|f| f.line() + "\n")
            .collect::<String>()
            .as_bytes(),
    )
}

/// Counts and validation use the same listing. Keep the totals even on a size refusal.
#[derive(Default)]
pub(crate) struct Census {
    pub tracked: usize,
    pub untracked: usize,
    pub untracked_bytes: u64,
    pub problem: Option<String>,
}

pub(crate) fn census(ws: &Path, hashes: &mut HashCache) -> Result<Census, String> {
    let names = tree_names(ws, true)?;
    let mut stats = Census::default();
    for (rel, untracked) in &names {
        let md = match fs::symlink_metadata(ws.join(rel)) {
            Ok(md) => md,
            Err(e) if !untracked && capture::disappeared(&e) => continue,
            Err(e) => return Err(format!("inventory {rel}: {e}")),
        };
        if *untracked {
            stats.untracked += 1;
            stats.untracked_bytes = stats.untracked_bytes.saturating_add(md.len());
        } else {
            stats.tracked += 1;
        }
    }
    stats.problem = inventory_tree(ws, hashes, true, names)
        .err()
        .map(|e| e.to_string());
    Ok(stats)
}

/// A fixture the staged tests read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fixture {
    /// Its path below the data dir.
    pub rel: String,
    pub id: String,
    pub dir: PathBuf,
    pub bundle: bool,
}

const MODEL_META: &str = "models/flash-1017";
const MODEL_META_FILES: &[&str] = &["config.json", "provenance.json", "tokenizer.json"];

/// The same selection for directory ids and seed payloads. Only these files are read by the model metadata tests;
/// the dir may also link to Engram weights, which the tests do not read from here.
fn directory_fixture_files(rel: &str, dir: &Path) -> Result<Vec<(String, u64, PathBuf)>, String> {
    if rel != MODEL_META {
        return walk(dir);
    }
    MODEL_META_FILES
        .iter()
        .map(|&name| {
            let p = dir.join(name);
            let m = fs::metadata(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            if !m.is_file() {
                return Err(format!("{}: not a regular file", p.display()));
            }
            Ok((name.to_string(), m.len(), p))
        })
        .collect()
}

/// The files below `dir` (links followed), as (relpath, size, path), sorted.
fn walk(dir: &Path) -> Result<Vec<(String, u64, PathBuf)>, String> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in fs::read_dir(&d).map_err(|e| format!("{}: {e}", d.display()))? {
            let p = e.map_err(|e| e.to_string())?.path();
            let m = fs::metadata(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            if m.is_dir() {
                stack.push(p);
            } else {
                let rel = p.strip_prefix(dir).unwrap().to_string_lossy().into_owned();
                out.push((rel, m.len(), p));
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Verify an in-repo baseline. Require literal paths below tests/regression, with no symlinks.
fn verify_baseline_pin(
    ws: &Path,
    sha: &str,
    rel: &str,
    cache: &mut HashCache,
) -> Result<(), String> {
    let error = |why: &str| format!("tests/refs.lock: regression baseline {rel:?}: {why}");
    if !crate::util::is_sha(sha) {
        return Err(error("expected 64 lowercase hexadecimal SHA-256 digits"));
    }
    if !rel.starts_with("tests/regression/")
        || rel.split('/').any(|c| {
            matches!(c, "" | "." | "..")
                || !c
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        })
    {
        return Err(error(
            "expected a relative file path below tests/regression/",
        ));
    }
    let mut path = ws.to_path_buf();
    let mut parts = rel.split('/').peekable();
    while let Some(part) = parts.next() {
        path.push(part);
        let m = fs::symlink_metadata(&path).map_err(|e| error(&e.to_string()))?;
        if if parts.peek().is_some() {
            !m.is_dir()
        } else {
            !m.is_file()
        } {
            return Err(error("expected a regular file with no symlink components"));
        }
    }
    let got = cache.sha256(&path).map_err(|e| error(&e.to_string()))?;
    if got != sha {
        return Err(error(&format!(
            "SHA-256 mismatch: expected {sha}, got {got}"
        )));
    }
    Ok(())
}

/// The fixtures of the tree's tests: the bundles of `tests/refs.lock` (id: sha of their manifests) and every dir
/// of `leo_paths::TEST_FIXTURES` (id: [`dir_id`]). In-repo regression baseline pins are verified but travel with
/// the tracked tree, not as fixtures. Err: an input is missing or does not verify on this host.
pub fn fixtures(ws: &Path, data: &Path, cache: &mut HashCache) -> Result<Vec<Fixture>, String> {
    let lock = fs::read_to_string(ws.join("tests/refs.lock"))
        .map_err(|e| format!("tests/refs.lock: {e}"))?;
    let mut v = Vec::new();
    for line in lock
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
    {
        let fields = line.split_whitespace().collect::<Vec<_>>();
        let (kind, sha) = match fields.as_slice() {
            ["regression-baseline", sha, rel] => {
                verify_baseline_pin(ws, sha, rel, cache)?;
                continue;
            }
            [kind, sha] if *kind != "regression-baseline" => (*kind, *sha),
            _ => return Err(format!("tests/refs.lock: a bad line {line:?}")),
        };
        let rel = format!("{kind}/{sha}");
        let dir = data.join(&rel);
        let got = cache
            .sha256(&dir.join("MANIFEST.sha256"))
            .map_err(|e| format!("fixture {rel}: {e}"))?;
        if got != sha {
            return Err(format!(
                "fixture {rel}: its MANIFEST.sha256 does not hash to its id here"
            ));
        }
        // the payload too, not only its manifest: a remote copy must never stand in for data this host lacks
        let text = fs::read_to_string(dir.join("MANIFEST.sha256"))
            .map_err(|e| format!("fixture {rel}: {e}"))?;
        let listed =
            crate::remote::bundle_manifest(&text).map_err(|e| format!("fixture {rel}: {e}"))?;
        if listed.is_empty() {
            return Err(format!("fixture {rel}: its MANIFEST.sha256 lists no file"));
        }
        for (path, want) in &listed {
            match cache.sha256(&dir.join(path)) {
                Ok(s) if s == *want => {}
                Ok(_) => {
                    return Err(format!(
                        "fixture {rel}: {path} does not match its MANIFEST.sha256 here"
                    ));
                }
                Err(e) => return Err(format!("fixture {rel}: {path}: {e}")),
            }
        }
        v.push(Fixture {
            rel,
            id: sha.to_string(),
            dir,
            bundle: true,
        });
    }
    for rel in leo_paths::TEST_FIXTURES {
        let dir = data.join(rel);
        let mut files = Vec::new();
        for (r, size, p) in
            directory_fixture_files(rel, &dir).map_err(|e| format!("fixture {rel}: {e}"))?
        {
            files.push((
                r,
                size,
                cache
                    .sha256(&p)
                    .map_err(|e| format!("fixture {rel}: {e}"))?,
            ));
        }
        v.push(Fixture {
            rel: rel.to_string(),
            id: dir_id(&files),
            dir,
            bundle: false,
        });
    }
    Ok(v)
}

/// What streams a command's standard input.
pub type Feed = Box<dyn FnOnce(&mut dyn Write) -> std::io::Result<()> + Send>;

/// The output of a command run over ssh, bounded by `limit` (killed then).
#[derive(Debug)]
pub struct Out {
    pub code: i32,
    pub stdout: String,
    pub stderr: String,
}

/// Runs `argv` with `input` on its stdin (streamed by `feed`, then closed) for at most `limit`.
pub fn run_bounded(argv: &[String], feed: Option<Feed>, limit: Duration) -> Result<Out, String> {
    let mut c = Command::new(&argv[0]);
    c.args(&argv[1..])
        .stdin(if feed.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = c.spawn().map_err(|e| format!("{}: {e}", argv[0]))?;
    let writer = feed.map(|f| {
        let mut stdin = child.stdin.take().unwrap();
        std::thread::spawn(move || f(&mut stdin))
    });
    let mut so = child.stdout.take().unwrap();
    let mut se = child.stderr.take().unwrap();
    let ro = std::thread::spawn(move || {
        let mut s = Vec::new();
        let _ = so.read_to_end(&mut s);
        s
    });
    let re = std::thread::spawn(move || {
        let mut s = Vec::new();
        let _ = se.read_to_end(&mut s);
        s
    });
    let t0 = Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait().map_err(|e| e.to_string())? {
            break Some(s);
        }
        if t0.elapsed() > limit {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let fed = writer.map(|w| {
        w.join()
            .unwrap_or_else(|_| Err(std::io::Error::other("the writer panicked")))
    });
    let mut out = Out {
        code: status.map_or(124, status_code),
        stdout: String::from_utf8_lossy(&ro.join().unwrap_or_default()).into_owned(),
        stderr: String::from_utf8_lossy(&re.join().unwrap_or_default()).into_owned(),
    };
    if status.is_none() {
        return Err(format!(
            "{} did not end within {} s",
            argv[0],
            limit.as_secs()
        ));
    }
    if let Some(Err(e)) = fed {
        let error = format!("sending to {}: {e}", argv[0]);
        if out.code == 0 {
            return Err(error);
        }
        if !out.stderr.is_empty() && !out.stderr.ends_with('\n') {
            out.stderr.push('\n');
        }
        out.stderr.push_str(&error);
    }
    Ok(out)
}

/// What the peer probe found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Peer {
    pub name: String,
    pub rank: u32,
    pub alias: String,
    pub record: Install,
    /// leo-check's root there (`<cache>/check`, absolute).
    pub root: PathBuf,
    /// Whether `bin/<this leo-check's sha>` is there.
    pub has_self: bool,
}

/// The probe's verdict.
#[derive(Debug)]
pub enum PeerCheck {
    Ok(Peer),
    /// Certainly not in step with this host: run here only.
    Fallback(String),
    /// Unknown: fail closed.
    Fail(String),
}

/// The probe script: the state dir and leo-check's root as the remote host resolves them, whether this leo-check is
/// there with its content (its sha256 checked, not only its name), the sha256 of the `leo` its sync record names as
/// installed there now (`missing` when there is none; nothing when it cannot be read), and its sync record.
pub fn probe_script(self_sha: &str) -> String {
    format!(
        "s={state}; c={cache}\nprintf 'state %s\\n' \"$s\"; printf 'root %s\\n' \"$c\"\n\
         if [ -x \"$c/bin/{self_sha}\" ] && [ \"$(shasum -a 256 \"$c/bin/{self_sha}\" | cut -c1-64)\" = {self_sha} ]; \
         then echo 'self yes'; else echo 'self no'; fi\n\
         l=$(sed -n 's/^file leo [^ ]* [^ ]* [^ ]* //p' \"$s/install.txt\" 2>/dev/null)\n\
         if [ -z \"$l\" ] || [ ! -e \"$l\" ]; then echo 'leo missing'; \
         else printf 'leo %s\\n' \"$(shasum -a 256 \"$l\" | cut -c1-64)\"; fi\n\
         if [ -e \"$s/install.txt\" ]; then echo 'record:'; cat \"$s/install.txt\" || exit 3; else echo 'record absent'; fi\n",
        state = leo_paths::sh::STATE_DIR,
        cache = leo_paths::sh::join(leo_paths::sh::CACHE_DIR, "check"),
    )
}

/// Reads the probe's output against this host's record `local`.
pub fn read_probe(host: &Host, out: &str, local: &Install) -> PeerCheck {
    let n = &host.name;
    let mut lines = out.lines();
    let mut take = |k: &str| {
        lines
            .next()
            .and_then(|l| l.strip_prefix(k))
            .map(String::from)
    };
    let (Some(state), Some(root), Some(has), Some(installed)) =
        (take("state "), take("root "), take("self "), take("leo "))
    else {
        return PeerCheck::Fail(format!("{n}'s probe output does not read: {out:?}"));
    };
    let rest: Vec<&str> = lines.collect();
    let record = match rest.first() {
        Some(&"record absent") => {
            return PeerCheck::Fallback(format!("{n} has no sync record (run leoctl sync)"));
        }
        Some(&"record:") => rest[1..].join("\n"),
        _ => return PeerCheck::Fail(format!("{n}'s probe output does not read: {out:?}")),
    };
    let rec = match Install::parse(&record) {
        Ok(r) => r,
        Err(RecordError::Format(e)) => {
            return PeerCheck::Fallback(format!("{n}'s sync record is of another format: {e}"));
        }
        Err(RecordError::Malformed(e)) => {
            return PeerCheck::Fail(format!("{n}'s sync record does not read: {e}"));
        }
    };
    if rec.build_id() != local.build_id() {
        return PeerCheck::Fallback(format!(
            "{n}'s leo ({}) is not this host's ({}): run leoctl sync",
            &rec.build_id()[..12],
            &local.build_id()[..12]
        ));
    }
    // the installed executable itself, not only the record of it
    if installed == "missing" {
        return PeerCheck::Fallback(format!(
            "{n}'s recorded leo {} is not installed there",
            rec.file(LEO).path.display()
        ));
    }
    if !crate::util::is_sha(&installed) {
        return PeerCheck::Fail(format!(
            "{n}'s installed leo {} does not read",
            rec.file(LEO).path.display()
        ));
    }
    if installed != rec.build_id() {
        return PeerCheck::Fallback(format!(
            "{n}'s installed leo ({}) is not its sync record's ({}): run leoctl sync",
            &installed[..12],
            &rec.build_id()[..12]
        ));
    }
    if Path::new(&state) != rec.state {
        return PeerCheck::Fallback(format!(
            "{n}'s state dir {state} is not its sync record's {}: its tests would take another GPU lock",
            rec.state.display()
        ));
    }
    let root = PathBuf::from(root);
    if !root.is_absolute() || !rec.state.is_absolute() {
        return PeerCheck::Fail(format!("{n}'s paths are not absolute"));
    }
    PeerCheck::Ok(Peer {
        name: n.clone(),
        rank: host.rank,
        alias: host.ssh.clone(),
        record: rec,
        root,
        has_self: has == "yes",
    })
}

pub fn probe(host: &Host, self_sha: &str, local: &Install) -> PeerCheck {
    let argv = ssh_argv(&host.ssh, &probe_script(self_sha));
    match run_bounded(&argv, None, Duration::from_secs(60)) {
        Ok(o) if o.code == 0 => read_probe(host, &o.stdout, local),
        Ok(o) => PeerCheck::Fail(format!(
            "cannot probe {} over ssh (exit {}): {}",
            host.name,
            o.code,
            o.stderr.trim()
        )),
        Err(e) => PeerCheck::Fail(format!("cannot probe {} over ssh: {e}", host.name)),
    }
}

// Callers pin the expected identity before Cargo or peer preparation. Never pick up a different executable
// if the running program's path has since been replaced (for example by another Cargo build).
fn bootstrap_payload(ws: &Path, exe: &Path, sha: &str) -> Result<Feed, String> {
    let cap = Capture::new(ws)?;
    let copy = cap
        .file(exe, Path::new("leo-check"), sha, true)
        .map_err(|e| match e {
            StageError::Race(_) => format!("leo-check was replaced while running: {e}"),
            _ => e.to_string(),
        })?;
    Ok(Box::new(move |w| {
        let _cap = cap;
        let mut f = fs::File::open(&copy)
            .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", copy.display())))?;
        std::io::copy(&mut f, w)?;
        Ok(())
    }))
}
/// Copies this leo-check (`exe`, sha256 `sha`) to `bin/<sha>` there: written to `tmp/`, verified with `shasum -a
/// 256`, then renamed.
pub fn bootstrap(p: &Peer, ws: &Path, exe: &Path, sha: &str) -> Result<(), String> {
    let payload = bootstrap_payload(ws, exe, sha)
        .map_err(|e| format!("cannot capture leo-check for {}: {e}", p.name))?;
    let root = sh_quote(&p.root.to_string_lossy());
    let script = format!(
        "set -e; r={root}; mkdir -p \"$r/bin\" \"$r/tmp\"; t=\"$r/tmp/self.$$\"; cat > \"$t\"\n\
         s=$(shasum -a 256 \"$t\" | cut -c1-64)\n\
         if [ \"$s\" != {sha} ]; then rm -f \"$t\"; echo \"the copy of leo-check does not verify (expected SHA-256 {sha}, received $s)\" >&2; exit 3; fi\n\
         chmod 755 \"$t\"; mv -f \"$t\" \"$r/bin/{sha}\"\n"
    );
    let o = run_bounded(
        &ssh_argv(&p.alias, &script),
        Some(payload),
        Duration::from_secs(600),
    )?;
    if o.code != 0 {
        return Err(format!(
            "copying leo-check to {} (exit {}): {}",
            p.name,
            o.code,
            o.stderr.trim()
        ));
    }
    Ok(())
}

/// `<root>/bin/<self> <args>` there, as a remote shell command.
pub fn remote_cmd(p: &Peer, self_sha: &str, args: &[&str]) -> String {
    let mut s = format!(
        "exec {}",
        sh_quote(&p.root.join("bin").join(self_sha).to_string_lossy())
    );
    for a in args {
        s.push(' ');
        s.push_str(&sh_quote(a));
    }
    s
}

pub fn inventory(p: &Peer, self_sha: &str, fixtures: &[Fixture]) -> Result<Inventory, String> {
    cache::inventory(p, self_sha, fixtures, None, None, false)
}

/// A revision's transfer: the revision's `inputs` (whose sha256 is its key), the executables the remote host lacks
/// (sha and path), the tree unless the revision is staged there and verifies (its root and files), and the run's plan,
/// behind a `MANIFEST` of every entry.
pub struct Transfer {
    pub manifest: String,
    inputs: String,
    bins: Vec<(String, PathBuf)>,
    tree: Option<(PathBuf, Vec<TreeFile>)>,
    run_json: Vec<u8>,
    // Keep the private inputs alive through the feed thread's last read.
    _capture: Option<Capture>,
}

impl Transfer {
    pub fn new(
        inputs: String,
        bins: Vec<(String, PathBuf)>,
        tree: Option<(PathBuf, Vec<TreeFile>)>,
        run_json: Vec<u8>,
    ) -> Result<Transfer, String> {
        let mut manifest = format!("{} - inputs\n", sha256_hex(inputs.as_bytes()));
        for (sha, path) in &bins {
            let m = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let exec = m.permissions().mode() & 0o111 != 0;
            manifest += &format!("{sha} {} bin/{sha}\n", if exec { "x" } else { "-" });
        }
        if let Some((_, t)) = &tree {
            for f in t {
                manifest += &(f.line() + "\n");
            }
        }
        manifest += &format!("{} - run.json\n", sha256_hex(&run_json));
        Ok(Transfer {
            manifest,
            inputs,
            bins,
            tree,
            run_json,
            _capture: None,
        })
    }

    pub(crate) fn with_capture(mut self, capture: Capture) -> Self {
        self._capture = Some(capture);
        self
    }
    pub fn manifest_sha(&self) -> String {
        sha256_hex(self.manifest.as_bytes())
    }

    /// Writes the tar; the bytes of its entries.
    pub fn write(&self, w: &mut dyn Write) -> std::io::Result<u64> {
        let mut t = Writer::new(w);
        t.bytes("MANIFEST", self.manifest.as_bytes(), 0o644)?;
        t.bytes("inputs", self.inputs.as_bytes(), 0o644)?;
        for (sha, path) in &self.bins {
            t.file(&format!("bin/{sha}"), path)?;
        }
        if let Some((ws, files)) = &self.tree {
            for f in files {
                match f {
                    TreeFile::File { rel, .. } => t.file(&format!("tree/{rel}"), &ws.join(rel))?,
                    TreeFile::Link { rel, target } => t.symlink(&format!("tree/{rel}"), target)?,
                }
            }
        }
        t.bytes("run.json", &self.run_json, 0o644)?;
        let n = t.written;
        t.finish()?;
        Ok(n)
    }
}

/// Sends a revision's transfer and has it prepared there (`remote prepare`). Returns the bytes sent.
pub fn send(
    p: &Peer,
    self_sha: &str,
    key: &str,
    run_id: &str,
    tr: Transfer,
) -> Result<u64, String> {
    let msha = tr.manifest_sha();
    let sent = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let counter = sent.clone();
    let feed = move |w: &mut dyn Write| -> std::io::Result<()> {
        counter.store(tr.write(w)?, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    };
    let cmd = remote_cmd(
        p,
        self_sha,
        &[
            "remote",
            "prepare",
            "--key",
            key,
            "--run",
            run_id,
            "--manifest",
            &msha,
        ],
    );
    let o = run_bounded(
        &ssh_argv(&p.alias, &cmd),
        Some(Box::new(feed)),
        Duration::from_secs(1800),
    )?;
    if o.code != 0 || !o.stdout.contains("prepared") {
        return Err(format!(
            "staging on {} failed (exit {}): {}",
            p.name,
            o.code,
            o.stderr.trim()
        ));
    }
    Ok(sent.load(std::sync::atomic::Ordering::SeqCst))
}

/// `remote stop` of a chunk there over a fresh ssh: Ok on a confirmed stop, Err with what is left or why unknown.
pub fn stop(p: &Peer, self_sha: &str, key: &str, run_id: &str, chunk: usize) -> Result<(), String> {
    let n = chunk.to_string();
    let cmd = remote_cmd(
        p,
        self_sha,
        &[
            "remote", "stop", "--key", key, "--run", run_id, "--chunk", &n,
        ],
    );
    match run_bounded(&ssh_argv(&p.alias, &cmd), None, Duration::from_secs(60)) {
        Ok(o) if o.code == 0 && o.stdout.contains("stop confirmed") => Ok(()),
        Ok(o) => {
            let out = o.stdout.trim();
            Err(format!(
                "{} {}",
                out.strip_prefix("unconfirmed: ").unwrap_or(out),
                o.stderr.trim()
            )
            .trim()
            .to_string())
        }
        Err(e) => Err(e),
    }
}

/// `remote clean-run` of a run there: its own dir removed (nothing of another run, revision or executable), once
/// none of its recorded processes is alive. Err: why not (it is left in place).
pub fn clean_run(p: &Peer, self_sha: &str, key: &str, run_id: &str) -> Result<(), String> {
    let cmd = remote_cmd(
        p,
        self_sha,
        &["remote", "clean-run", "--key", key, "--run", run_id],
    );
    match run_bounded(&ssh_argv(&p.alias, &cmd), None, Duration::from_secs(60))? {
        o if o.code == 0 && o.stdout.contains("cleaned") => Ok(()),
        o => Err(format!("exit {}: {}", o.code, o.stderr.trim())),
    }
}

fn seed_files(f: &Fixture) -> Result<Vec<(String, PathBuf)>, String> {
    let files = if f.bundle {
        let m = crate::remote::bundle_manifest(
            &fs::read_to_string(f.dir.join("MANIFEST.sha256"))
                .map_err(|e| format!("{}: {e}", f.rel))?,
        )?;
        std::iter::once("MANIFEST.sha256".to_string())
            .chain(m.into_keys())
            .map(|r| (r.clone(), f.dir.join(r)))
            .collect()
    } else {
        directory_fixture_files(&f.rel, &f.dir)
            .map_err(|e| format!("fixture {}: {e}", f.rel))?
            .into_iter()
            .map(|(r, _, p)| (r, p))
            .collect()
    };
    Ok(files)
}

/// Seeds `f` there (`remote seed`), returning the bytes sent.
pub fn seed(p: &Peer, self_sha: &str, f: &Fixture) -> Result<u64, String> {
    let files = seed_files(f)?;
    let sent = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let counter = sent.clone();
    let feed = move |w: &mut dyn Write| -> std::io::Result<()> {
        let mut t = Writer::new(w);
        for (rel, path) in &files {
            t.file(rel, path)?;
        }
        counter.store(t.written, std::sync::atomic::Ordering::SeqCst);
        t.finish()?;
        Ok(())
    };
    let kind = if f.bundle { "--bundle" } else { "--dir" };
    let cmd = remote_cmd(p, self_sha, &["remote", "seed", "--id", &f.id, kind]);
    let o = run_bounded(
        &ssh_argv(&p.alias, &cmd),
        Some(Box::new(feed)),
        Duration::from_secs(7200),
    )?;
    if o.code != 0 {
        return Err(format!(
            "seeding {} on {} failed (exit {}): {}",
            f.rel,
            p.name,
            o.code,
            o.stderr.trim()
        ));
    }
    Ok(sent.load(std::sync::atomic::Ordering::SeqCst))
}

/// A revision's inputs: the tree id, the executables' shas and the fixtures; its key is their text's sha256.
pub fn rev_inputs(bin_shas: &[String], tree_id: &str, fx: &[Fixture]) -> crate::remote::Inputs {
    crate::remote::Inputs {
        tree: tree_id.to_string(),
        bins: bin_shas.to_vec(),
        fixtures: fx.iter().map(|f| (f.rel.clone(), f.id.clone())).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn local() -> Install {
        Install::parse(&rec("/h/.local/state/leo", &"a".repeat(64))).unwrap()
    }

    fn rec(state: &str, sha: &str) -> String {
        format!(
            "format: 3\nsynced: x\nby: host-b\ndata: /h/.local/share/leo\nstate: {state}\n\
             file leo {sha} 1 2 /h/.cargo/bin/leo\nfile config {sha} 1 2 /h/.config/leo/leo.toml\n"
        )
    }

    fn host() -> Host {
        Host {
            name: "host-a".into(),
            rank: 0,
            addr: "10.0.0.1".into(),
            ssh: "a".into(),
        }
    }

    #[test]
    fn local_bundle_payloads_are_verified_not_only_their_manifest() {
        let d = tempfile::tempdir().unwrap();
        let (ws, data) = (d.path().join("ws"), d.path().join("data"));
        let m = format!("{}  ref.bin\n", sha256_hex(b"ref"));
        let id = sha256_hex(m.as_bytes());
        let b = data.join("refs").join(&id);
        fs::create_dir_all(&b).unwrap();
        fs::write(b.join("MANIFEST.sha256"), &m).unwrap();
        fs::write(b.join("ref.bin"), "ref").unwrap();
        fs::create_dir_all(ws.join("tests")).unwrap();
        fs::write(ws.join("tests/refs.lock"), format!("refs {id}\n")).unwrap();
        for rel in leo_paths::TEST_FIXTURES {
            fs::create_dir_all(data.join(rel)).unwrap();
            fs::write(data.join(rel).join("f"), rel).unwrap();
        }
        for name in MODEL_META_FILES {
            fs::write(data.join(MODEL_META).join(name), name).unwrap();
        }
        let mut cache = HashCache::open(None);
        assert_eq!(fixtures(&ws, &data, &mut cache).unwrap()[0].id, id);
        // the manifest intact, its payload changed (same size) or gone: not a fixture this host has
        fs::write(b.join("ref.bin"), "REF").unwrap();
        let e = fixtures(&ws, &data, &mut cache).unwrap_err();
        assert!(
            e.contains("ref.bin does not match its MANIFEST.sha256 here"),
            "{e}"
        );
        fs::remove_file(b.join("ref.bin")).unwrap();
        let e = fixtures(&ws, &data, &mut cache).unwrap_err();
        assert!(e.contains("ref.bin"), "{e}");
    }

    const BASELINE_REL: &str = "tests/regression/baseline.json";

    #[test]
    fn regression_baseline_pin_is_verified_but_not_a_fixture() {
        let d = tempfile::tempdir().unwrap();
        let (ws, data) = (d.path().join("ws"), d.path().join("data"));
        let baseline = ws.join(BASELINE_REL);
        fs::create_dir_all(baseline.parent().unwrap()).unwrap();
        fs::write(&baseline, b"{}").unwrap();
        let sha = sha256_hex(b"{}");
        let lock = ws.join("tests/refs.lock");
        fs::write(&lock, format!("regression-baseline {sha} {BASELINE_REL}\n")).unwrap();
        for rel in leo_paths::TEST_FIXTURES {
            fs::create_dir_all(data.join(rel)).unwrap();
        }
        for name in MODEL_META_FILES {
            fs::write(data.join(MODEL_META).join(name), name).unwrap();
        }
        let mut cache = HashCache::open(None);
        let fx = fixtures(&ws, &data, &mut cache).unwrap();
        assert_eq!(fx.len(), leo_paths::TEST_FIXTURES.len());
        assert!(fx.iter().all(|f| !f.bundle));

        fs::write(&baseline, b"[]").unwrap();
        let e = fixtures(&ws, &data, &mut cache).unwrap_err();
        assert!(
            e.contains(BASELINE_REL) && e.contains("SHA-256 mismatch"),
            "{e}"
        );
        fs::remove_file(&baseline).unwrap();
        let e = fixtures(&ws, &data, &mut cache).unwrap_err();
        assert!(
            e.contains(BASELINE_REL) && e.contains("No such file"),
            "{e}"
        );
    }

    #[test]
    fn refs_lock_rejects_malformed_pins_and_unsafe_paths() {
        let d = tempfile::tempdir().unwrap();
        let ws = d.path().join("ws");
        let baseline = ws.join(BASELINE_REL);
        fs::create_dir_all(baseline.parent().unwrap()).unwrap();
        let target = d.path().join("baseline.json");
        fs::write(&target, b"{}").unwrap();
        std::os::unix::fs::symlink(&target, baseline).unwrap();
        let lock = ws.join("tests/refs.lock");
        let sha = sha256_hex(b"{}");
        let mut cache = HashCache::open(None);
        for (line, want) in [
            (format!("regression-baseline {sha}"), "bad line"),
            (format!("refs {sha} {BASELINE_REL}"), "bad line"),
            (
                format!("regression-baseline {sha} {BASELINE_REL} extra"),
                "bad line",
            ),
            (
                format!("regression-baseline not-a-sha {BASELINE_REL}"),
                "SHA-256 digits",
            ),
            (
                format!("regression-baseline {sha} /{BASELINE_REL}"),
                "relative file path",
            ),
            (
                format!("regression-baseline {sha} tests/regression/../baseline.json"),
                "relative file path",
            ),
            (
                format!("regression-baseline {sha} tests/other/baseline.json"),
                "relative file path",
            ),
            (
                format!("regression-baseline {sha} {BASELINE_REL}"),
                "no symlink components",
            ),
        ] {
            fs::write(&lock, &line).unwrap();
            let e = fixtures(&ws, d.path(), &mut cache).unwrap_err();
            assert!(e.contains(want), "{line}: {e}");
        }
        let link_rel = "tests/regression/link/baseline.json";
        std::os::unix::fs::symlink(d.path(), ws.join("tests/regression/link")).unwrap();
        fs::write(&lock, format!("regression-baseline {sha} {link_rel}")).unwrap();
        let e = fixtures(&ws, d.path(), &mut cache).unwrap_err();
        assert!(
            e.contains(link_rel) && e.contains("no symlink components"),
            "{e}"
        );
    }
    #[test]
    fn model_metadata_identity_and_payload_include_only_required_files() {
        use std::os::unix::fs::symlink;

        let d = tempfile::tempdir().unwrap();
        let (ws, data) = (d.path().join("ws"), d.path().join("data"));
        fs::create_dir_all(ws.join("tests")).unwrap();
        fs::write(ws.join("tests/refs.lock"), "").unwrap();

        let meta = d.path().join("meta");
        let weights = d.path().join("weights");
        fs::create_dir(&meta).unwrap();
        fs::create_dir(&weights).unwrap();
        fs::write(meta.join("config.json"), "config").unwrap();
        fs::write(meta.join("provenance.json"), "provenance").unwrap();
        fs::write(d.path().join("tokenizer"), "tokenizer").unwrap();
        symlink("../tokenizer", meta.join("tokenizer.json")).unwrap();
        fs::write(meta.join("backup.safetensors"), "backup").unwrap();
        fs::write(weights.join("weight.safetensors"), "weight").unwrap();
        symlink("../weights", meta.join("engram")).unwrap();
        fs::create_dir_all(data.join("models")).unwrap();
        symlink(&meta, data.join("models/flash-1017")).unwrap();

        // Other directory fixtures still walk linked subdirectories.
        for &rel in leo_paths::TEST_FIXTURES
            .iter()
            .filter(|&&r| r != MODEL_META)
        {
            let dir = data.join(rel);
            fs::create_dir_all(&dir).unwrap();
            symlink(&weights, dir.join("engram")).unwrap();
        }

        let mut cache = HashCache::open(None);
        let fixtures_here = fixtures(&ws, &data, &mut cache).unwrap();
        for f in fixtures_here {
            let expected: &[(&str, &str)] = if f.rel == "models/flash-1017" {
                &[
                    ("config.json", "config"),
                    ("provenance.json", "provenance"),
                    ("tokenizer.json", "tokenizer"),
                ]
            } else {
                &[("engram/weight.safetensors", "weight")]
            };
            let expected_files: Vec<_> = expected
                .iter()
                .map(|&(name, text)| {
                    (
                        name.to_string(),
                        text.len() as u64,
                        sha256_hex(text.as_bytes()),
                    )
                })
                .collect();
            assert_eq!(f.id, dir_id(&expected_files), "{}", f.rel);
            let mut tar = Writer::new(Vec::new());
            for (name, path) in seed_files(&f).unwrap() {
                tar.file(&name, &path).unwrap();
            }
            let out = tempfile::tempdir().unwrap();
            let archive = tar.finish().unwrap();
            let entries = crate::tar::extract(&archive[..], out.path()).unwrap();
            assert_eq!(entries.len(), expected.len(), "{}", f.rel);
            for &(name, text) in expected {
                assert_eq!(fs::read_to_string(out.path().join(name)).unwrap(), text);
            }
        }

        fs::remove_file(meta.join("tokenizer.json")).unwrap();
        let e = fixtures(&ws, &data, &mut cache).unwrap_err();
        assert!(e.contains("models/flash-1017/tokenizer.json"), "{e}");
    }

    #[test]
    fn the_peer_probe_decides_ok_fallback_or_fail() {
        let ok = format!(
            "state /h/.local/state/leo\nroot /h/.cache/leo/check\nself no\nleo {}\nrecord:\n{}",
            "a".repeat(64),
            rec("/h/.local/state/leo", &"a".repeat(64))
        );
        let PeerCheck::Ok(p) = read_probe(&host(), &ok, &local()) else {
            panic!()
        };
        assert_eq!(
            (p.root.as_path(), p.has_self, p.rank),
            (Path::new("/h/.cache/leo/check"), false, 0)
        );
        let differs = ok.replace(&"a".repeat(64), &"b".repeat(64));
        assert!(
            matches!(read_probe(&host(), &differs, &local()), PeerCheck::Fallback(m) if m.contains("run leoctl sync"))
        );
        let state = ok.replacen("state /h/.local/state/leo", "state /other", 1);
        assert!(
            matches!(read_probe(&host(), &state, &local()), PeerCheck::Fallback(m) if m.contains("another GPU lock"))
        );
        // the installed executable, not only its record: changed, missing, unreadable
        let changed = ok.replacen(
            &format!("leo {}", "a".repeat(64)),
            &format!("leo {}", "c".repeat(64)),
            1,
        );
        assert!(
            matches!(read_probe(&host(), &changed, &local()), PeerCheck::Fallback(m) if m.contains("installed leo (cccccccccccc) is not its sync record's"))
        );
        let missing = ok.replacen(&format!("leo {}", "a".repeat(64)), "leo missing", 1);
        assert!(
            matches!(read_probe(&host(), &missing, &local()), PeerCheck::Fallback(m) if m.contains("is not installed there"))
        );
        let unread = ok.replacen(&format!("leo {}", "a".repeat(64)), "leo ", 1);
        assert!(
            matches!(read_probe(&host(), &unread, &local()), PeerCheck::Fail(m) if m.contains("does not read"))
        );
        let absent = "state /s\nroot /r\nself yes\nleo missing\nrecord absent\n";
        assert!(matches!(
            read_probe(&host(), absent, &local()),
            PeerCheck::Fallback(_)
        ));
        let format = ok.replace("format: 3", "format: 4");
        assert!(matches!(
            read_probe(&host(), &format, &local()),
            PeerCheck::Fallback(_)
        ));
        let broken = ok.replace("by: host-b\n", "");
        assert!(matches!(
            read_probe(&host(), &broken, &local()),
            PeerCheck::Fail(_)
        ));
        assert!(matches!(
            read_probe(&host(), "garbage", &local()),
            PeerCheck::Fail(_)
        ));
    }

    #[test]
    fn the_probe_script_runs_in_a_shell() {
        let d = tempfile::tempdir().unwrap();
        let state = d.path().join("st/leo");
        fs::create_dir_all(&state).unwrap();
        let leo = d.path().join("bin/leo");
        fs::create_dir_all(leo.parent().unwrap()).unwrap();
        fs::write(&leo, "x").unwrap();
        let record = format!(
            "format: 3\nfile leo {} 1 2 {}\n",
            "a".repeat(64),
            leo.display()
        );
        fs::write(state.join("install.txt"), &record).unwrap();
        let o = Command::new("/bin/bash")
            .arg("-c")
            .arg(probe_script(&"c".repeat(64)))
            .env("HOME", d.path())
            .env("XDG_STATE_HOME", d.path().join("st"))
            .env_remove("XDG_CACHE_HOME")
            .output()
            .unwrap();
        let s = String::from_utf8(o.stdout).unwrap();
        assert_eq!(
            s,
            format!(
                "state {}\nroot {}\nself no\nleo {}\nrecord:\n{record}",
                state.display(),
                d.path().join(".cache/leo/check").display(),
                sha256_hex(b"x")
            )
        );
    }

    #[test]
    fn tree_manifest_and_key() {
        let a = TreeFile::File {
            rel: "x".into(),
            exec: true,
            sha256: "1".repeat(64),
        };
        let l = TreeFile::Link {
            rel: "l".into(),
            target: "x".into(),
        };
        assert_eq!(a.line(), format!("{} x tree/x", "1".repeat(64)));
        assert_eq!(l.line(), format!("{} l tree/l", sha256_hex(b"x")));
        assert_ne!(tree_id(std::slice::from_ref(&a)), tree_id(&[a.clone(), l]));
        let k1 = rev_inputs(&["b".repeat(64), "a".repeat(64)], &"t".repeat(64), &[]).key();
        assert_eq!(
            k1,
            rev_inputs(
                &["a".repeat(64), "b".repeat(64), "a".repeat(64)],
                &"t".repeat(64),
                &[]
            )
            .key()
        );
        assert_ne!(
            k1,
            rev_inputs(&["a".repeat(64)], &"t".repeat(64), &[]).key()
        );
        let i = rev_inputs(&["a".repeat(64)], &"c".repeat(64), &[]);
        assert_eq!(crate::remote::Inputs::parse(&i.text()).unwrap(), i);
    }

    #[test]
    fn the_tree_is_what_git_tracks() {
        let d = tempfile::tempdir().unwrap();
        let ws = d.path();
        let git = |args: &[&str]| {
            assert!(
                Command::new("git")
                    .args(args)
                    .current_dir(ws)
                    .output()
                    .unwrap()
                    .status
                    .success()
            )
        };
        git(&["init", "-q"]);
        fs::write(ws.join(".gitignore"), "ignored\ntarget/\n").unwrap();
        fs::write(ws.join("a"), "a").unwrap();
        fs::write(ws.join("ignored"), "i").unwrap();
        fs::create_dir_all(ws.join("target")).unwrap();
        fs::write(ws.join("target/t"), "t").unwrap();
        std::os::unix::fs::symlink("a", ws.join("l")).unwrap();
        fs::write(ws.join("untracked"), "u").unwrap();
        git(&["add", "a", ".gitignore", "l"]);
        // a tracked file goes as it is on disk (modified), an untracked one never
        fs::write(ws.join("a"), "modified").unwrap();
        let stats = census(ws, &mut HashCache::open(None)).unwrap();
        assert_eq!(
            (stats.tracked, stats.untracked, stats.untracked_bytes),
            (3, 1, 1)
        );
        assert!(stats.problem.is_none());
        fs::File::create(ws.join("big"))
            .unwrap()
            .set_len(NEW_FILE_LIMIT + 1)
            .unwrap();
        let stats = census(ws, &mut HashCache::open(None)).unwrap();
        assert_eq!(
            (stats.untracked, stats.untracked_bytes),
            (2, NEW_FILE_LIMIT + 2)
        );
        assert!(stats.problem.unwrap().contains("big"));
        let t = tree(ws, &mut HashCache::open(None), false).unwrap();
        let names: Vec<String> = t
            .iter()
            .map(|f| match f {
                TreeFile::File { rel, .. } | TreeFile::Link { rel, .. } => rel.clone(),
            })
            .collect();
        assert_eq!(names, [".gitignore", "a", "l"]);
        assert!(
            matches!(&t[1], TreeFile::File { sha256, .. } if *sha256 == sha256_hex(b"modified"))
        );
    }

    #[test]
    fn run_bounded_feeds_and_times_out() {
        let o = run_bounded(
            &["/bin/cat".into()],
            Some(Box::new(|w: &mut dyn Write| w.write_all(b"hi"))),
            Duration::from_secs(10),
        )
        .unwrap();
        assert_eq!((o.code, o.stdout.as_str()), (0, "hi"));
        let e = run_bounded(
            &["/bin/sleep".into(), "5".into()],
            None,
            Duration::from_millis(200),
        );
        assert!(e.unwrap_err().contains("did not end"));
    }

    #[test]
    fn bootstrap_payload_pins_bytes_and_refuses_a_replaced_executable() {
        let d = tempfile::tempdir().unwrap();
        let exe = d.path().join("leo-check");
        let write_exec = |path: &Path, bytes: &[u8]| {
            fs::write(path, bytes).unwrap();
            fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
        };
        write_exec(&exe, b"first");
        let sha = sha256_hex(b"first");
        let feed = bootstrap_payload(d.path(), &exe, &sha).unwrap();
        let new = d.path().join("rebuilt");
        write_exec(&new, b"other");
        fs::rename(new, &exe).unwrap();

        let mut payload = Vec::new();
        feed(&mut payload).unwrap();
        assert_eq!(sha256_hex(&payload), sha);

        let err = bootstrap_payload(d.path(), &exe, &sha)
            .err()
            .expect("must refuse different bytes");
        assert!(
            err.contains("leo-check was replaced while running"),
            "{err}"
        );
        assert!(
            err.contains(&format!(
                "expected SHA-256 {sha}, received {}",
                sha256_hex(b"other")
            )),
            "{err}"
        );
    }

    #[test]
    fn run_bounded_keeps_send_error_and_remote_failure() {
        let o = run_bounded(
            &[
                "/bin/sh".into(),
                "-c".into(),
                "cat >/dev/null; printf 'remote: unexpected EOF' >&2; exit 7".into(),
            ],
            Some(Box::new(|w| {
                Writer::new(w).bytes("bad-mode", b"", u32::MAX)
            })),
            Duration::from_secs(10),
        )
        .unwrap();
        assert_eq!(o.code, 7);
        assert!(o.stderr.starts_with("remote: unexpected EOF\n"), "{o:?}");
        assert!(o.stderr.contains("ustar mode 4294967295 exceeds"), "{o:?}");
    }
}
