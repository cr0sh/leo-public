//! The remote host's side. Everything lives under its own `<cache>/check` (leo_paths, its XDG rules), the root:
//!
//! - `bin/<sha256>`: content-addressed executables (test executables and leo-check itself), renamed into place only
//!   after their sha256 verified, and hashed again before every reuse;
//! - `bin/.verified.<sha256>`: this helper rechecks its executable under the publication lock; older unmarked
//!   helpers are left for manual maintenance;
//! - `fixtures/<id>/`: content-addressed test data, seeded explicitly (`leo-check seed-fixtures`), never during a
//!   check; `.leo-check-files` in each lists its kind and its files (sha256, size, path), and every check verifies the
//!   directory against it and the list against the id;
//! - `rev/<key>/`: one staged revision: `inputs` (the text whose sha256 is the key: the tree id, the executables, the
//!   fixtures), `tree.manifest` (whose sha256 is the tree id), `tree/` (tracked files plus eligible untracked files
//!   for focused runs), `xdg/leo/` (links into
//!   `fixtures/`, the data dir of its tests), `target-tmp/`, and `runs/<run>/` (`run.json`, `helper`, and per chunk `<n>/pids`,
//!   `<n>/stop` and `<n>/logs/`); a revision is reused only after all of that verifies again;
//! - `hashes.json`: the hash cache (a hash is reused only while the file's inode, size, mtime and ctime are unchanged);
//! - `tmp/`: transfers in progress and detached revisions being removed.
//!
//! Subcommands (the dispatcher runs them over batch ssh; only `run-share` runs under a lease, through `lease-exec`):
//! `remote inventory`, `remote prepare` (a tar on stdin, every file verified before any rename), `remote status`,
//! `remote stop` (a fence, then only recorded processes whose start time matches), `remote gc`, `remote seed`, and
//! `run-share`.

use crate::env::remote_base;
use crate::run::{self, Ran, Registry, Spec};
use crate::tar::{self, Entry};
use crate::util::{HashCache, ProcId, group_members, is_sha, sha256_hex};
use leo_paths::host::{install_signals, signal_pending};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

/// The memory that must stay available besides a share's tests (the tests' own floor, 24 GB).
pub const FLOOR_BYTES: u64 = leo_lock::test_gpu::FLOOR_BYTES;
/// Conservative peer estimate: no less than any declared GPU test peak.
/// Per-test peaks are not recorded in the plan; each test enforces its own floor again.
pub const SHARE_PEAK_BYTES: u64 = 48_000_000_000;
/// Name of a fixture's verified file list.
pub const FILES: &str = ".leo-check-files";
/// Name of a chunk's stop fence.
pub const STOP: &str = "stop";

/// One run's remote plan (`rev/<key>/runs/<run>/run.json`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunPlan {
    pub run: String,
    pub key: String,
    /// This host's leo.toml name.
    pub host: String,
    /// This host's recorded `leoctl` alias (its sync record).
    pub leoctl: PathBuf,
    /// Per chunk, its units; a unit's `program` is `bin/<sha>` (relative to the root) and its `env` only the
    /// plan's part (the runner adds its own base, [`remote_base`]).
    pub chunks: Vec<Vec<Spec>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) routine: Option<crate::routine::Inputs>,
}

/// What `remote inventory` reports. Only what verified is listed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Inventory {
    pub root: PathBuf,
    /// Executables whose content is their name.
    pub bins: BTreeSet<String>,
    /// Revisions that verify completely.
    pub revs: BTreeSet<String>,
    /// Per fixture id asked about: None when present and intact, else why not.
    pub fixtures: BTreeMap<String, Option<String>>,
    pub available_bytes: u64,
}

/// The id check of names that become paths.
pub fn valid_run(s: &str) -> bool {
    !s.is_empty() && s.len() <= 64 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

fn plain_rel(s: &str) -> bool {
    !s.is_empty()
        && Path::new(s)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
}

/// The available memory, or the test hook's value (`LEO_TEST_MEM_AVAILABLE_BYTES`, as the tests read it).
pub fn available_bytes() -> u64 {
    std::env::var(leo_lock::test_gpu::AVAILABLE_ENV)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(leo_lock::mem::available_bytes)
}

fn cache(root: &Path) -> HashCache {
    HashCache::open(Some(root.join("hashes.json")))
}

/// The files below `dir` (links followed; `skip` at the top left out), as (relpath, size, path), sorted.
pub fn walk(dir: &Path, skip: &str) -> Result<Vec<(String, u64, PathBuf)>, String> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in fs::read_dir(&d).map_err(|e| format!("{}: {e}", d.display()))? {
            let p = e.map_err(|e| e.to_string())?.path();
            let m = fs::metadata(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            let rel = p.strip_prefix(dir).unwrap().to_string_lossy().into_owned();
            if rel == skip {
                continue;
            }
            if m.is_dir() {
                stack.push(p);
            } else {
                out.push((rel, m.len(), p));
            }
        }
    }
    out.sort();
    Ok(out)
}

/// The id of a directory fixture: the sha256 of its sorted `<sha256> <size> <relpath>` lines.
pub fn dir_id(files: &[(String, u64, String)]) -> String {
    let mut v: Vec<&(String, u64, String)> = files.iter().collect();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    let text: String = v
        .iter()
        .map(|(rel, size, sha)| format!("{sha} {size} {rel}\n"))
        .collect();
    sha256_hex(text.as_bytes())
}

/// The entries of a bundle's `MANIFEST.sha256` (`shasum -a 256` lines: `<sha>  <path>` or `<sha> *<path>`).
pub fn bundle_manifest(text: &str) -> Result<BTreeMap<String, String>, String> {
    let mut m = BTreeMap::new();
    for line in text.lines().filter(|l| !l.is_empty()) {
        let (sha, rest) = line
            .split_at_checked(64)
            .ok_or_else(|| format!("a bad line {line:?}"))?;
        let path = rest
            .strip_prefix("  ")
            .or_else(|| rest.strip_prefix(" *"))
            .ok_or_else(|| format!("a bad line {line:?}"))?;
        let path = path.strip_prefix("./").unwrap_or(path);
        if !is_sha(sha) || m.insert(path.to_string(), sha.to_string()).is_some() {
            return Err(format!("a bad line {line:?}"));
        }
    }
    Ok(m)
}

/// Whether `files` ((relpath, size, sha256)) are a fixture whose id is `id`: a bundle's `MANIFEST.sha256` hashes to
/// `id` and lists exactly the other files; a directory's [`dir_id`] is `id`. An empty set is never one.
pub fn fixture_identity(
    files: &[(String, u64, String)],
    id: &str,
    bundle: bool,
    dir: &Path,
) -> Result<(), String> {
    if files.is_empty() {
        return Err("no files".into());
    }
    if !bundle {
        return if dir_id(files) == id {
            Ok(())
        } else {
            Err("its files do not hash to its id".into())
        };
    }
    let m = files
        .iter()
        .find(|f| f.0 == "MANIFEST.sha256")
        .ok_or("no MANIFEST.sha256")?;
    if m.2 != id {
        return Err("its MANIFEST.sha256 does not hash to its id".into());
    }
    let want = bundle_manifest(
        &fs::read_to_string(dir.join("MANIFEST.sha256")).map_err(|e| e.to_string())?,
    )?;
    let got: BTreeMap<String, String> = files
        .iter()
        .filter(|f| f.0 != "MANIFEST.sha256")
        .map(|f| (f.0.clone(), f.2.clone()))
        .collect();
    if want != got {
        return Err("its files do not match its MANIFEST.sha256".into());
    }
    Ok(())
}

/// Whether fixture `id` is present and intact: its list names its kind and files, the list is the fixture `id`
/// ([`fixture_identity`]), and the directory holds exactly those files with those contents (hashed, or a cached hash
/// of a provably unchanged file). None when it is; else why not.
pub fn fixture_state(root: &Path, id: &str, cache: &mut HashCache) -> Option<String> {
    let dir = root.join("fixtures").join(id);
    let list = match fs::read_to_string(dir.join(FILES)) {
        Ok(l) => l,
        Err(_) => return Some("missing".into()),
    };
    let mut lines = list.lines();
    let bundle = match lines.next() {
        Some("bundle") => true,
        Some("dir") => false,
        _ => return Some("its file list is corrupt".into()),
    };
    let mut files = Vec::new();
    for line in lines {
        let w: Vec<&str> = line.splitn(3, ' ').collect();
        let [sha, size, rel] = w[..] else {
            return Some(format!("its file list is corrupt ({line:?})"));
        };
        let Ok(size) = size.parse::<u64>() else {
            return Some(format!("its file list is corrupt ({line:?})"));
        };
        files.push((rel.to_string(), size, sha.to_string()));
    }
    if let Err(e) = fixture_identity(&files, id, bundle, &dir) {
        return Some(format!("its file list: {e}"));
    }
    let on_disk = match walk(&dir, FILES) {
        Ok(v) => v,
        Err(e) => return Some(e),
    };
    let names: BTreeSet<&str> = files.iter().map(|f| f.0.as_str()).collect();
    let disk: BTreeSet<&str> = on_disk.iter().map(|f| f.0.as_str()).collect();
    if names != disk {
        let d: Vec<_> = names.symmetric_difference(&disk).take(3).collect();
        return Some(format!("its files differ from its list: {d:?}"));
    }
    for (rel, size, sha) in &files {
        let p = dir.join(rel);
        match cache.sha256(&p) {
            Ok(s) if s == *sha && fs::metadata(&p).is_ok_and(|m| m.len() == *size) => {}
            Ok(_) => return Some(format!("{rel} changed since it was verified")),
            Err(e) => return Some(format!("{rel}: {e}")),
        }
    }
    None
}

/// Whether `bin/<sha>` holds what its name says.
fn bin_ok(root: &Path, sha: &str, cache: &mut HashCache) -> bool {
    let path = root.join("bin").join(sha);
    fs::symlink_metadata(&path).is_ok_and(|m| m.is_file())
        && cache.sha256(&path).is_ok_and(|s| s == sha)
}

/// A revision's inputs: the tree id, the executables, and the fixtures (rel, id).
#[derive(Debug, PartialEq, Eq)]
pub struct Inputs {
    pub tree: String,
    pub bins: Vec<String>,
    pub fixtures: Vec<(String, String)>,
}

impl Inputs {
    /// The text whose sha256 is the revision key.
    pub fn text(&self) -> String {
        let mut b = self.bins.clone();
        b.sort();
        b.dedup();
        let mut s = format!("tree {}\n", self.tree);
        for x in b {
            s += &format!("bin {x}\n");
        }
        for (rel, id) in &self.fixtures {
            s += &format!("fixture {rel} {id}\n");
        }
        s
    }

    pub fn key(&self) -> String {
        sha256_hex(self.text().as_bytes())
    }

    pub fn parse(text: &str) -> Result<Inputs, String> {
        let mut i = Inputs {
            tree: String::new(),
            bins: Vec::new(),
            fixtures: Vec::new(),
        };
        for line in text.lines() {
            let w: Vec<&str> = line.split(' ').collect();
            match w[..] {
                ["tree", t] if is_sha(t) && i.tree.is_empty() => i.tree = t.into(),
                ["bin", b] if is_sha(b) => i.bins.push(b.into()),
                ["fixture", rel, id] if plain_rel(rel) && is_sha(id) => {
                    i.fixtures.push((rel.into(), id.into()))
                }
                _ => return Err(format!("a bad inputs line {line:?}")),
            }
        }
        if i.tree.is_empty() {
            return Err("inputs without a tree".into());
        }
        Ok(i)
    }
}

fn read_inputs(rev: &Path, key: &str) -> Result<Inputs, String> {
    let path = rev.join("inputs");
    if !fs::symlink_metadata(&path).is_ok_and(|m| m.is_file()) {
        return Err(format!("{}: missing or not a regular file", path.display()));
    }
    let text = fs::read_to_string(path).map_err(|e| format!("inputs: {e}"))?;
    if sha256_hex(text.as_bytes()) != key {
        return Err("its inputs do not hash to its key".into());
    }
    Inputs::parse(&text)
}

/// Whether revision `key` verifies completely: its inputs hash to the key, its tree manifest to the tree id, its tree
/// holds exactly the manifest's files with their contents and modes, and its data dir links are the inputs' fixtures.
pub fn verify_rev(root: &Path, key: &str, cache: &mut HashCache) -> Result<Inputs, String> {
    let rev = root.join("rev").join(key);
    let inputs = read_inputs(&rev, key)?;
    let manifest =
        fs::read_to_string(rev.join("tree.manifest")).map_err(|e| format!("tree.manifest: {e}"))?;
    if sha256_hex(manifest.as_bytes()) != inputs.tree {
        return Err("its tree manifest does not hash to its tree id".into());
    }
    let tree = rev.join("tree");
    let mut want = BTreeSet::new();
    for line in manifest.lines() {
        let w: Vec<&str> = line.splitn(3, ' ').collect();
        let [sha, mode, name] = w[..] else {
            return Err(format!("a bad manifest line {line:?}"));
        };
        let rel = name
            .strip_prefix("tree/")
            .filter(|r| plain_rel(r))
            .ok_or(format!("a bad manifest line {line:?}"))?;
        let p = tree.join(rel);
        let m = fs::symlink_metadata(&p).map_err(|e| format!("{rel}: {e}"))?;
        let ok = match mode {
            "l" => {
                m.file_type().is_symlink()
                    && fs::read_link(&p)
                        .is_ok_and(|t| sha256_hex(t.as_os_str().as_encoded_bytes()) == sha)
            }
            "x" | "-" => {
                m.is_file()
                    && (m.permissions().mode() & 0o111 != 0) == (mode == "x")
                    && cache.sha256(&p).is_ok_and(|s| s == sha)
            }
            _ => false,
        };
        if !ok {
            return Err(format!("tree/{rel} does not match its manifest"));
        }
        want.insert(rel.to_string());
    }
    let mut have = BTreeSet::new();
    let mut stack = vec![tree.clone()];
    while let Some(d) = stack.pop() {
        for e in fs::read_dir(&d).map_err(|e| e.to_string())? {
            let p = e.map_err(|e| e.to_string())?.path();
            let m = fs::symlink_metadata(&p).map_err(|e| e.to_string())?;
            if m.is_dir() {
                stack.push(p);
            } else {
                have.insert(
                    p.strip_prefix(&tree)
                        .unwrap()
                        .to_string_lossy()
                        .into_owned(),
                );
            }
        }
    }
    if have != want {
        let d: Vec<_> = have.symmetric_difference(&want).take(3).cloned().collect();
        return Err(format!(
            "its tree holds other files than its manifest: {d:?}"
        ));
    }
    for (rel, id) in &inputs.fixtures {
        let at = rev.join("xdg/leo").join(rel);
        if fs::read_link(&at).ok() != Some(root.join("fixtures").join(id)) {
            return Err(format!("its data dir link {rel} is not fixture {id}"));
        }
    }
    Ok(inputs)
}

pub fn inventory(root: &Path, fixtures: &[String]) -> Result<Inventory, String> {
    selected_inventory(root, fixtures, None, None, false)
}

/// With either selector, an omitted entry is a miss, not a request to scan the rest of the cache.
/// `bin` may include several comma-separated hashes (the check's test and its helpers).
pub(crate) fn selected_inventory(
    root: &Path,
    fixtures: &[String],
    key: Option<&str>,
    bin: Option<&str>,
    read_only: bool,
) -> Result<Inventory, String> {
    let bins = bin.into_iter().flat_map(|s| s.split(','));
    if key.into_iter().chain(bins).any(|s| !is_sha(s)) || fixtures.iter().any(|s| !is_sha(s)) {
        return Err("bad inventory id".into());
    }
    let mut cache = cache(root);
    if !read_only {
        let helper = current_helper()?;
        if is_sha(&helper) {
            // A normal preflight can bootstrap a helper without going on to stage a run.
            let _publishing = publish_lock(root)?;
            verify_helper(root, &helper, &mut cache)?;
        }
    }
    let names = |d: &str, requested: Option<&str>| -> BTreeSet<String> {
        if read_only {
            return BTreeSet::new();
        }
        if key.is_some() || bin.is_some() {
            return requested
                .into_iter()
                .flat_map(|s| s.split(','))
                .map(String::from)
                .collect();
        }
        fs::read_dir(root.join(d))
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| is_sha(n))
            .collect()
    };
    let bins = names("bin", bin)
        .into_iter()
        .filter(|s| bin_ok(root, s, &mut cache))
        .collect();
    let revs = names("rev", key)
        .into_iter()
        .filter(|k| verify_rev(root, k, &mut cache).is_ok())
        .collect();
    let fixtures = fixtures
        .iter()
        .map(|id| (id.clone(), fixture_state(root, id, &mut cache)))
        .collect();
    if !read_only {
        cache.save();
    }
    Ok(Inventory {
        bins,
        revs,
        fixtures,
        available_bytes: available_bytes(),
        root: root.to_path_buf(),
    })
}

#[cfg(test)]
/// Unstaged stand-in for direct staging tests.
pub(crate) fn prepare(
    root: &Path,
    input: impl io::Read,
    key: &str,
    run_id: &str,
    manifest_sha: &str,
) -> Result<(), String> {
    prepare_with(root, input, key, run_id, manifest_sha, "")
}
/// `remote prepare`: reads a tar from `input` whose first entry `MANIFEST` (sha256 `manifest_sha`) lists every
/// other entry as `<sha256> <x|-|l> <name>`: `inputs` (always; it must hash to `key`), `bin/<sha>` (each its own sha),
/// the `tree/` (unless the revision is staged and verifies) and `run.json`. Everything is verified before any rename;
/// a reused executable or revision is verified again (one that does not is replaced by the transfer's, or refused).
pub(crate) fn prepare_with(
    root: &Path,
    input: impl io::Read,
    key: &str,
    run_id: &str,
    manifest_sha: &str,
    helper: &str,
) -> Result<(), String> {
    if !is_sha(key) || !is_sha(manifest_sha) || !valid_run(run_id) {
        return Err("bad arguments".into());
    }
    let tmp = root.join("tmp").join(format!("in.{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    let r = prepare_in(input, root, &tmp, key, run_id, manifest_sha, helper);
    let _ = fs::remove_dir_all(&tmp);
    r
}

fn prepare_in(
    input: impl io::Read,
    root: &Path,
    tmp: &Path,
    key: &str,
    run_id: &str,
    manifest_sha: &str,
    helper: &str,
) -> Result<(), String> {
    let entries = tar::extract(input, tmp).map_err(|e| format!("the transfer: {e}"))?;
    let (first, rest) = entries.split_first().ok_or("an empty transfer")?;
    match first {
        Entry::File { name, sha256, .. } if name == "MANIFEST" && sha256 == manifest_sha => {}
        _ => return Err("the transfer's MANIFEST is missing or does not verify".into()),
    }
    let manifest = fs::read_to_string(tmp.join("MANIFEST")).map_err(|e| e.to_string())?;
    let want: BTreeSet<String> = manifest.lines().map(String::from).collect();
    let mut got = BTreeSet::new();
    for e in rest {
        got.insert(match e {
            Entry::File { name, sha256, exec } => {
                format!("{sha256} {} {name}", if *exec { "x" } else { "-" })
            }
            Entry::Symlink { name, target } => {
                format!("{} l {name}", sha256_hex(target.as_bytes()))
            }
        });
    }
    if want != got || want.len() != manifest.lines().count() {
        let bad: Vec<_> = want.symmetric_difference(&got).take(5).cloned().collect();
        return Err(format!(
            "the transfer does not verify against its MANIFEST: {bad:?}"
        ));
    }
    for e in rest {
        if let Entry::File { name, sha256, .. } = e
            && let Some(b) = name.strip_prefix("bin/")
            && b != sha256
        {
            return Err(format!("{name} is not its own sha256"));
        }
    }
    let text = fs::read_to_string(tmp.join("inputs")).map_err(|e| format!("inputs: {e}"))?;
    if sha256_hex(text.as_bytes()) != key {
        return Err("the transfer's inputs do not hash to the key".into());
    }
    let inputs = Inputs::parse(&text)?;
    let plan: RunPlan = serde_json::from_slice(
        &fs::read(tmp.join("run.json")).map_err(|e| format!("run.json: {e}"))?,
    )
    .map_err(|e| format!("run.json: {e}"))?;
    if plan.key != key || plan.run != run_id {
        return Err("run.json names another key or run".into());
    }
    // publication is one at a time: a prepare of the same revision that lost the race reuses the winner's, and `gc`
    // never removes what is being published
    let _publishing = publish_lock(root)?;
    // A helper already executing can have lost its file during the transfer. Fail before
    // publication rather than queue a plan whose runner cannot start at the grant.
    let cache = &mut cache(root);
    if is_sha(helper) {
        verify_helper(root, helper, cache)?;
    }
    // every file verified: rename into place (an executable already there is kept only if it verifies)
    let bin = root.join("bin");
    fs::create_dir_all(&bin).map_err(|e| e.to_string())?;
    for e in rest {
        if let Some(b) = e.name().strip_prefix("bin/")
            && !bin_ok(root, b, cache)
        {
            let to = bin.join(b);
            fs::rename(tmp.join(e.name()), &to).map_err(|e| e.to_string())?;
            cache.record(&to, b).map_err(|e| e.to_string())?;
        }
    }
    let rev = root.join("rev").join(key);
    if verify_rev(root, key, cache).is_err() {
        if !tmp.join("tree").is_dir() {
            return Err(format!(
                "revision {key} is not staged here (or does not verify) and the transfer has no tree"
            ));
        }
        let new = root
            .join("rev")
            .join(format!(".in.{key}.{}", std::process::id()));
        let _ = fs::remove_dir_all(&new);
        fs::create_dir_all(new.join("xdg/leo")).map_err(|e| e.to_string())?;
        fs::create_dir_all(new.join("runs")).map_err(|e| e.to_string())?;
        fs::rename(tmp.join("tree"), new.join("tree")).map_err(|e| e.to_string())?;
        let tree_lines: String = manifest
            .lines()
            .filter(|l| l.split(' ').nth(2).is_some_and(|n| n.starts_with("tree/")))
            .map(|l| format!("{l}\n"))
            .collect();
        fs::write(new.join("tree.manifest"), &tree_lines).map_err(|e| e.to_string())?;
        fs::write(new.join("inputs"), &text).map_err(|e| e.to_string())?;
        for (rel, id) in &inputs.fixtures {
            let at = new.join("xdg/leo").join(rel);
            fs::create_dir_all(at.parent().unwrap()).map_err(|e| e.to_string())?;
            std::os::unix::fs::symlink(root.join("fixtures").join(id), &at)
                .map_err(|e| e.to_string())?;
        }
        if rev.exists() {
            // a staged revision that does not verify goes; one with live processes is never replaced, and the runs
            // staged on it (queued ones, of other worktrees too) move to its replacement
            if busy(&rev) {
                let _ = fs::remove_dir_all(&new);
                return Err(format!(
                    "revision {key} does not verify and has live processes"
                ));
            }
            let runs = rev.join("runs");
            if runs.is_dir() {
                fs::remove_dir(new.join("runs")).map_err(|e| e.to_string())?;
                fs::rename(&runs, new.join("runs"))
                    .map_err(|e| format!("{}: {e}", runs.display()))?;
            }
            fs::remove_dir_all(&rev).map_err(|e| format!("{}: {e}", rev.display()))?;
        }
        fs::rename(&new, &rev).map_err(|e| format!("{}: {e}", rev.display()))?;
        verify_rev(root, key, cache).map_err(|e| format!("the new revision {key}: {e}"))?;
    }
    for u in plan.chunks.iter().flatten() {
        let sha = u
            .program
            .strip_prefix("bin")
            .ok()
            .and_then(|p| p.to_str())
            .unwrap_or_default();
        if !is_sha(sha) || !inputs.bins.iter().any(|b| b == sha) || !bin_ok(root, sha, cache) {
            return Err(format!(
                "unit {} names {}, which is not a verified input",
                u.unit,
                u.program.display()
            ));
        }
    }
    let rd = rev.join("runs").join(run_id);
    fs::create_dir_all(rev.join("target-tmp")).map_err(|e| e.to_string())?;
    fs::create_dir_all(&rd).map_err(|e| e.to_string())?;
    // The plan doesn't carry the helper id. Record it before publishing the plan, under the same lock.
    // An unstaged caller (e.g. a direct library call) has no id: protect it like a legacy run.
    if is_sha(helper) {
        fs::File::create_new(tmp.join("helper"))
            .and_then(|mut f| f.write_all(helper.as_bytes()))
            .and_then(|()| fs::rename(tmp.join("helper"), rd.join("helper")))
            .map_err(|e| format!("recording the staged helper: {e}"))?;
    }
    fs::rename(tmp.join("run.json"), rd.join("run.json")).map_err(|e| e.to_string())?;
    // the revision was used now (gc keeps the newest)
    let _ = fs::File::open(&rev).and_then(|f| f.set_modified(std::time::SystemTime::now()));
    cache.save();
    Ok(())
}

/// The recorded processes of one chunk (`runs/<run>/<n>/pids`): JSON lines `{"role":..,"pid":..,"start":..}`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PidRec {
    /// `runner`, `test`, or `watch` (lease-exec, observed but never signalled: it stops its own group).
    pub role: String,
    pub pid: i32,
    pub start: u64,
}

fn chunk_dir(root: &Path, key: &str, run_id: &str, chunk: usize) -> Result<PathBuf, String> {
    if !is_sha(key) || !valid_run(run_id) {
        return Err("bad arguments".into());
    }
    Ok(root
        .join("rev")
        .join(key)
        .join("runs")
        .join(run_id)
        .join(chunk.to_string()))
}

fn append_pid(path: &Path, role: &str, id: ProcId) -> io::Result<()> {
    let mut f = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    let rec = PidRec {
        role: role.into(),
        pid: id.pid,
        start: id.start,
    };
    f.write_all(format!("{}\n", serde_json::to_string(&rec).unwrap()).as_bytes())?;
    f.sync_all()
}

fn read_pids(path: &Path) -> Result<Vec<PidRec>, String> {
    match fs::read_to_string(path) {
        Ok(t) => t
            .lines()
            .map(|l| serde_json::from_str(l).map_err(|e| format!("{}: {e}", path.display())))
            .collect(),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn live(recs: &[PidRec]) -> Vec<&PidRec> {
    recs.iter()
        .filter(|r| {
            ProcId {
                pid: r.pid,
                start: r.start,
            }
            .alive()
        })
        .collect()
}

/// How long [`publish_lock`] waits for another holder (a publication takes moments; a `gc` seconds).
pub const PUBLISH_WAIT: Duration = Duration::from_secs(60);

/// The root's publication lock (`rev/.publish.lock`, flock, exclusive; waited for up to [`PUBLISH_WAIT`], polled
/// without blocking, else Err and nothing done): held while a `prepare` verifies, publishes and registers its run, and
/// while `gc` removes. Released when the file is dropped.
fn publish_lock(root: &Path) -> Result<fs::File, String> {
    lock_publication(root, true)?.ok_or_else(|| "publication lock busy".to_owned())
}

fn lock_publication(root: &Path, wait: bool) -> Result<Option<fs::File>, String> {
    use std::os::fd::AsRawFd;
    let dir = root.join("rev");
    fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    check_dir(&dir)?;
    let p = dir.join(".publish.lock");
    let f = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&p)
        .map_err(|e| format!("{}: {e}", p.display()))?;
    let t0 = Instant::now();
    loop {
        // SAFETY: flock on a descriptor this function owns.
        if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            return Ok(Some(f));
        }
        let e = io::Error::last_os_error();
        if !matches!(
            e.kind(),
            io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock
        ) {
            return Err(format!("{}: {e}", p.display()));
        }
        if !wait {
            return Ok(None);
        }
        if t0.elapsed() > PUBLISH_WAIT {
            return Err(format!(
                "{} is still held after {} s (another prepare or gc)",
                p.display(),
                PUBLISH_WAIT.as_secs()
            ));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Whether a revision has a live recorded process (an unreadable record counts as live).
fn busy(rev: &Path) -> bool {
    let check = || -> Result<bool, String> {
        check_dir(rev)?;
        for r in entries_if_present(&rev.join("runs"))? {
            for c in entries(&r.path())? {
                let kind = c.file_type().map_err(|e| e.to_string())?;
                if kind.is_symlink() {
                    return Ok(true);
                }
                if kind.is_dir() {
                    let p = c.path().join("pids");
                    if fs::symlink_metadata(&p).is_ok_and(|m| !m.is_file())
                        || !live(&read_pids(&p)?).is_empty()
                        || crate::routine::peer::descendants(&c.path())?
                    {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    };
    check().unwrap_or(true)
}

/// `remote clean-run`: removes one run's own directory (`rev/<key>/runs/<run>`: its plan, process records, stop fences
/// and logs) once none of its recorded processes is alive (an unreadable record counts as alive: nothing is removed).
/// The revision, the executables and every other run stay: they may belong to runs of other worktrees, queued or
/// running. A runner that would start after this finds no plan and runs nothing. Ok also when the run is already gone.
pub fn clean_run(root: &Path, key: &str, run_id: &str) -> Result<(), String> {
    if !is_sha(key) || !valid_run(run_id) {
        return Err("bad arguments".into());
    }
    // not while a prepare moves the runs of a revision it replaces
    let _publishing = publish_lock(root)?;
    let dir = root.join("rev").join(key).join("runs").join(run_id);
    if !dir.exists() {
        return Ok(());
    }
    for c in fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let c = c.map_err(|e| e.to_string())?.path();
        if c.is_dir() {
            let alive: Vec<String> = live(&read_pids(&c.join("pids"))?)
                .iter()
                .map(|r| format!("{} {}", r.role, r.pid))
                .collect();
            if !alive.is_empty() {
                return Err(format!("still running: {}", alive.join(", ")));
            }
            if crate::routine::peer::descendants(&c)? {
                return Err("still running: nextest descendants".into());
            }
        }
    }
    fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))
}

/// `remote status`: the chunk's recorded processes that are still alive.
pub fn status(root: &Path, key: &str, run_id: &str, chunk: usize) -> Result<Vec<PidRec>, String> {
    let recs = read_pids(&chunk_dir(root, key, run_id, chunk)?.join("pids"))?;
    Ok(live(&recs).into_iter().cloned().collect())
}

/// Whether the chunk's stop fence stands.
fn stopped(dir: &Path) -> bool {
    fs::symlink_metadata(dir.join(STOP)).is_ok()
}

/// `remote stop`: first the fence (`<chunk>/stop`, synced): from then on no runner of the chunk starts a test, and one
/// that starts late exits at once (it records itself, then checks the fence; this records first, then reads the
/// record). Then, until the record is stable: SIGTERM to its live runner and tests, SIGKILL after `grace`. The stop
/// is confirmed when the record read twice is the same, none of it is alive (lease-exec included) and no process is
/// left in a recorded runner's process group or holding the chunk lock (nextest starts its own groups).
pub fn stop(
    root: &Path,
    key: &str,
    run_id: &str,
    chunk: usize,
    grace: Duration,
) -> Result<(), String> {
    stop_with_settle(root, key, run_id, chunk, grace, Duration::from_secs(2))
}

fn stop_with_settle(
    root: &Path,
    key: &str,
    run_id: &str,
    chunk: usize,
    grace: Duration,
    settle: Duration,
) -> Result<(), String> {
    let dir = chunk_dir(root, key, run_id, chunk)?;
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let fence = fs::File::create(dir.join(STOP)).and_then(|f| f.sync_all());
    fence.map_err(|e| format!("the stop fence: {e}"))?;
    let path = dir.join("pids");
    let wait = |recs: &[PidRec], d: Duration| {
        let t0 = Instant::now();
        while !live(recs).is_empty() && t0.elapsed() < d {
            std::thread::sleep(Duration::from_millis(100));
        }
    };
    let mut last: Option<Vec<PidRec>> = None;
    for _ in 0..5 {
        let recs = read_pids(&path)?;
        for sig in [libc::SIGTERM, libc::SIGKILL] {
            for r in recs.iter().filter(|r| r.role != "watch") {
                let p = ProcId {
                    pid: r.pid,
                    start: r.start,
                };
                // a live runner's group holds its tests (lease-exec started it as a group leader)
                // SAFETY: getpgid reads a process's group; the pid was checked against its start time.
                if r.role == "runner" && p.alive() && unsafe { libc::getpgid(r.pid) } == r.pid {
                    // SAFETY: a signal to the group of a process checked against its start time just now.
                    unsafe { libc::killpg(r.pid, sig) };
                }
                p.signal(sig);
            }
            wait(&recs, if sig == libc::SIGTERM { grace } else { settle });
        }
        // lease-exec ends after its command (it was told by the session's end)
        wait(&recs, grace + settle);
        if last.as_ref() == Some(&recs) {
            break;
        }
        last = Some(recs);
        // a runner that started just before the fence records itself within moments; read again after that
        std::thread::sleep(settle);
    }
    let recs = last.unwrap_or_default();
    if read_pids(&path)? != recs {
        return Err("the record kept changing".into());
    }
    let mut left: Vec<String> = live(&recs)
        .iter()
        .map(|r| format!("{} {}", r.role, r.pid))
        .collect();
    for r in recs.iter().filter(|r| r.role == "runner") {
        match group_members(r.pid) {
            Ok(m) if m.is_empty() => {}
            Ok(m) => left.push(format!("group {} ({m:?})", r.pid)),
            Err(e) => left.push(e),
        }
    }
    if crate::routine::peer::descendants(&dir)? {
        left.push("nextest descendants".into());
    }
    if left.is_empty() {
        Ok(())
    } else {
        Err(left.join(", "))
    }
}

fn current_helper() -> Result<String, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    Ok(exe
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned())
}

fn check_dir(path: &Path) -> Result<(), String> {
    if !fs::symlink_metadata(path).is_ok_and(|m| m.is_dir()) {
        return Err(format!("{}: missing or not a directory", path.display()));
    }
    Ok(())
}

/// Do not mistake a failed listing for an idle revision or a partial list of pins for a complete one.
fn entries(path: &Path) -> Result<Vec<fs::DirEntry>, String> {
    check_dir(path)?;
    fs::read_dir(path)
        .and_then(Iterator::collect)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Missing is safe only on ENOENT. A link (including a dangling one), unreadable directory or
/// interrupted listing is not proof of absence.
fn entries_if_present(path: &Path) -> Result<Vec<fs::DirEntry>, String> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
        _ => entries(path),
    }
}

/// Only a helper which rechecks its executable under the publication lock may mark itself.
/// Old helpers can begin a transfer even after gc inspected tmp/; never infer safety from age.
fn verify_helper(root: &Path, helper: &str, cache: &mut HashCache) -> Result<(), String> {
    let bin = root.join("bin");
    check_dir(&bin)?;
    if !bin_ok(root, helper, cache)
        || !fs::symlink_metadata(bin.join(helper))
            .is_ok_and(|m| m.permissions().mode() & 0o111 != 0)
    {
        return Err(format!(
            "staged helper bin/{helper} missing or failed verification"
        ));
    }
    let mark = bin.join(format!(".verified.{helper}"));
    match fs::File::create_new(&mark) {
        Ok(_) => Ok(()),
        Err(e)
            if e.kind() == io::ErrorKind::AlreadyExists
                && fs::symlink_metadata(&mark).is_ok_and(|m| m.is_file()) =>
        {
            Ok(())
        }
        Err(e) => Err(format!("{}: {e}", mark.display())),
    }
}

/// Signal zero probes the pid without sending a signal. Only ESRCH proves absence.
fn gone(pid: i32) -> bool {
    // SAFETY: callers pass only positive pids.
    unsafe {
        libc::kill(pid, 0) != 0 && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
    }
}

/// Both generations use tmp/in.<pid>. A reused pid, permission error or unknown suffix
/// defers collection. A gc.<pid>.<key> directory was detached under this very lock.
fn scan_tmp(
    root: &Path,
    stale: &mut Vec<(PathBuf, Option<i32>)>,
) -> Result<Option<String>, String> {
    for e in entries_if_present(&root.join("tmp"))? {
        let name = e.file_name().to_string_lossy().into_owned();
        let pid = |s: &str| s.parse::<i32>().ok().filter(|p| *p > 0);
        let owner = if let Some(suffix) = name.strip_prefix("in.") {
            let Some(pid) = pid(suffix) else {
                return Ok(Some("unknown transfer pid".into()));
            };
            if !gone(pid) {
                return Ok(Some(format!("transfer in flight: pid {pid}")));
            }
            Some(pid)
        } else if name
            .strip_prefix("gc.")
            .and_then(|s| s.split_once('.'))
            .is_some_and(|(p, key)| pid(p).is_some() && is_sha(key))
        {
            None
        } else {
            continue;
        };
        if e.file_type().map_err(|e| e.to_string())?.is_dir() {
            stale.push((e.path(), owner));
        }
    }
    Ok(None)
}

fn run_helper(run: &Path) -> Result<Option<String>, String> {
    check_dir(run)?;
    let path = run.join("helper");
    match fs::symlink_metadata(&path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Ok(m) if m.is_file() => {
            let id = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            if is_sha(&id) {
                return Ok(Some(id));
            }
        }
        _ => {}
    }
    Err(format!("invalid helper pin: {}", path.display()))
}

/// Manual maintenance only, with no preparers, queued or running work on either host. Can reclaim
/// unsettled leftovers: unlike automatic pruning, it retains only runs with live processes.
pub fn gc(root: &Path, keep: usize) -> Result<Vec<String>, String> {
    Ok(collect(root, keep, false, &current_helper()?)?.removed)
}

/// Resolve the id before reading the tar. Never treat a vanished staged executable as an
/// unstaged library caller, which has no helper to pin.
pub(crate) fn staged_helper() -> Result<String, String> {
    let helper = current_helper()?;
    if !is_sha(&helper) {
        return Err("expected a staged helper named by its sha256".into());
    }
    Ok(helper)
}

/// The build host holds check-stage.lock exclusively, so no new preparer depends on a warm inventory.
pub(crate) fn automatic_gc(root: &Path) -> Result<String, String> {
    Ok(collect(root, 2, true, &staged_helper()?)?.summary)
}

#[derive(Debug)]
struct Collection {
    removed: Vec<String>,
    summary: String,
}

impl Collection {
    fn skipped(reason: &str) -> Self {
        Self {
            removed: Vec::new(),
            summary: format!("skipped ({reason})"),
        }
    }
}

fn collect(root: &Path, keep: usize, automatic: bool, helper: &str) -> Result<Collection, String> {
    // Leave headroom below the 60 s ssh limit for startup and the last filesystem operation.
    let start = Instant::now();
    check_dir(root)?;
    let Some(lock) = lock_publication(root, !automatic)? else {
        return Ok(Collection::skipped("publication lock busy"));
    };
    collect_locked(root, keep, automatic, helper, lock, || {
        automatic && start.elapsed() >= Duration::from_secs(40)
    })
}

fn collect_locked(
    root: &Path,
    keep: usize,
    automatic: bool,
    helper: &str,
    _publishing: fs::File,
    expired: impl Fn() -> bool,
) -> Result<Collection, String> {
    if automatic && let Some(reason) = scan_tmp(root, &mut Vec::new())? {
        return Ok(Collection::skipped(&reason));
    }
    let rev = root.join("rev");
    let bin = root.join("bin");
    let mut revs = Vec::new();
    for e in entries(&rev)? {
        if expired() {
            return Ok(Collection::skipped("budget spent"));
        }
        let key = e.file_name().to_string_lossy().into_owned();
        if is_sha(&key) {
            check_dir(&e.path())?;
            let t = e
                .metadata()
                .and_then(|m| m.modified())
                .map_err(|e| e.to_string())?;
            revs.push((t, key));
        }
    }
    revs.sort_unstable_by(|a, b| b.cmp(a));
    let mut used = BTreeSet::from([helper.to_string()]);
    let mut legacy = false;
    let mut idle = 0;
    let mut retired = BTreeSet::new();
    let mut retained = BTreeSet::new();
    // Mark first. Every run entry pins, even between chunks, without a pid, or with just a stop fence.
    for (_, key) in revs {
        if expired() {
            return Ok(Collection::skipped("budget spent"));
        }
        let path = rev.join(&key);
        let runs = entries_if_present(&path.join("runs"))?;
        let pinned = if automatic {
            !runs.is_empty()
        } else {
            busy(&path)
        };
        if !pinned && idle >= keep {
            retired.insert(key);
            continue;
        }
        idle += usize::from(!pinned);
        used.extend(
            read_inputs(&path, &key)
                .map_err(|e| format!("rev/{key}: {e}; skipping pruning"))?
                .bins,
        );
        retained.insert(key);
        for r in runs {
            if let Some(id) = run_helper(&r.path())? {
                used.insert(id);
            } else {
                legacy = true;
            }
        }
    }
    // Only a retired input proves an unmarked executable cannot be an old helper. A damaged
    // retired revision proves nothing: leave its unidentified bins for manual maintenance.
    let mut retired_inputs = BTreeSet::new();
    if automatic {
        for key in &retired {
            if expired() {
                return Ok(Collection::skipped("budget spent"));
            }
            if let Ok(inputs) = read_inputs(&rev.join(key), key) {
                retired_inputs.extend(inputs.bins);
            }
        }
    }
    let mut spared = 0;
    let mut obsolete = BTreeSet::new();
    for e in entries(&bin)? {
        if expired() {
            return Ok(Collection::skipped("budget spent"));
        }
        let id = e.file_name().to_string_lossy().into_owned();
        if !is_sha(&id) {
            continue;
        }
        if !e.file_type().map_err(|e| e.to_string())?.is_file() {
            return Err(format!("bin/{id} is not a regular file"));
        }
        if used.contains(&id) {
            continue;
        }
        if automatic && !retired_inputs.contains(&id) {
            if !fs::symlink_metadata(bin.join(format!(".verified.{id}"))).is_ok_and(|m| m.is_file())
            {
                spared += 1;
                used.insert(id);
                continue;
            }
            if legacy {
                used.insert(id);
                continue;
            }
        }
        obsolete.insert(id);
    }
    let mut stale = Vec::new();
    if automatic && let Some(reason) = scan_tmp(root, &mut stale)? {
        return Ok(Collection::skipped(&reason));
    }
    let finish = |removed: Vec<String>, exhausted: bool| {
        let count = |prefix: &str| {
            removed
                .iter()
                .filter(|name| name.starts_with(prefix))
                .count()
        };
        let revisions = count("rev/");
        let kept = retained.len() + retired.len() - revisions;
        let pinned = retained.len() - idle;
        let suffix = if exhausted { "; budget spent" } else { "" };
        let summary = format!(
            "revisions removed {revisions}, kept {kept} ({pinned} pinned); executables removed {}; \
             unmarked helpers spared {spared}; stale transfers/trees removed {}{suffix}",
            count("bin/"),
            count("tmp/")
        );
        Collection { removed, summary }
    };
    let mut removed = Vec::new();
    // Unlink bins first. Unpublished, idle trees are independently reusable even without their
    // bins: inventory and prepare always check both. Never leave a half-deleted tree under rev/.
    for id in &obsolete {
        if expired() {
            return Ok(finish(removed, true));
        }
        fs::remove_file(bin.join(id)).map_err(|e| format!("bin/{id}: {e}"))?;
        if let Err(e) = fs::remove_file(bin.join(format!(".verified.{id}")))
            && e.kind() != io::ErrorKind::NotFound
        {
            return Err(e.to_string());
        }
        removed.push(format!("bin/{id}"));
    }
    for key in &retired {
        if expired() {
            return Ok(finish(removed, true));
        }
        let tmp = root.join("tmp");
        fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
        check_dir(&tmp)?;
        let trash = tmp.join(format!("gc.{}.{key}", std::process::id()));
        fs::rename(rev.join(key), &trash).map_err(|e| format!("rev/{key}: {e}"))?;
        fs::remove_dir_all(&trash).map_err(|e| format!("{}: {e}", trash.display()))?;
        removed.push(format!("rev/{key}"));
    }
    for (path, owner) in stale {
        if expired() {
            return Ok(finish(removed, true));
        }
        let name = path.file_name().unwrap().to_string_lossy();
        let trash = if let Some(pid) = owner {
            // Check again just before detaching. Never recursively delete at a name
            // which another preparer could reuse during removal.
            let trash = path.with_file_name(format!(
                "gc.{}.{}",
                std::process::id(),
                sha256_hex(name.as_bytes())
            ));
            if !gone(pid) {
                continue;
            }
            fs::rename(&path, &trash).map_err(|e| format!("{}: {e}", path.display()))?;
            trash
        } else {
            path.clone()
        };
        fs::remove_dir_all(&trash).map_err(|e| format!("{}: {e}", trash.display()))?;
        removed.push(format!("tmp/{name}"));
    }
    // A previous pass may have run out of time after removing files but before trimming.
    if !expired() && fs::symlink_metadata(root.join("hashes.json")).is_ok_and(|m| m.is_file()) {
        let mut hashes = cache(root);
        let removed_from = |p: &Path, dir: &Path, ids: &BTreeSet<String>| {
            p.strip_prefix(dir)
                .ok()
                .and_then(|rel| rel.iter().next())
                .and_then(|id| id.to_str())
                .is_some_and(|id| is_sha(id) && !ids.contains(id))
        };
        hashes.retain(|p| !removed_from(p, &rev, &retained) && !removed_from(p, &bin, &used));
        hashes.save();
    }
    if automatic || !fs::symlink_metadata(root.join("tmp")).is_ok_and(|m| m.is_dir()) {
        return Ok(finish(removed, expired()));
    }
    let day = std::time::SystemTime::now() - Duration::from_secs(86400);
    for e in fs::read_dir(root.join("tmp"))
        .into_iter()
        .flatten()
        .flatten()
    {
        if e.metadata()
            .and_then(|m| m.modified())
            .is_ok_and(|t| t < day)
        {
            let _ = fs::remove_dir_all(e.path()).or_else(|_| fs::remove_file(e.path()));
            removed.push(format!("tmp/{}", e.file_name().to_string_lossy()));
        }
    }
    Ok(finish(removed, false))
}

/// `remote seed`: a fixture's files as a tar on `input`, verified ([`fixture_identity`]), then renamed to
/// `fixtures/<id>` with its verified file list (kind, then `<sha256> <size> <path>` per file).
pub fn seed(root: &Path, input: impl io::Read, id: &str, bundle: bool) -> Result<(), String> {
    if !is_sha(id) {
        return Err("bad arguments".into());
    }
    let dest = root.join("fixtures").join(id);
    let tmp = root
        .join("tmp")
        .join(format!("seed.{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
    let mut cache = cache(root);
    let r = (|| {
        let entries = tar::extract(input, &tmp).map_err(|e| format!("the transfer: {e}"))?;
        let mut files = Vec::new();
        for e in &entries {
            match e {
                Entry::File { name, sha256, .. } => {
                    let size = fs::metadata(tmp.join(name))
                        .map_err(|e| e.to_string())?
                        .len();
                    files.push((name.clone(), size, sha256.clone()));
                }
                Entry::Symlink { name, .. } => return Err(format!("{name}: a link in a fixture")),
            }
        }
        fixture_identity(&files, id, bundle, &tmp)?;
        let mut list = String::from(if bundle { "bundle\n" } else { "dir\n" });
        for (rel, size, sha) in &files {
            list += &format!("{sha} {size} {rel}\n");
        }
        fs::write(tmp.join(FILES), list).map_err(|e| e.to_string())?;
        fs::create_dir_all(dest.parent().unwrap()).map_err(|e| e.to_string())?;
        if dest.exists() {
            fs::remove_dir_all(&dest).map_err(|e| format!("the old {}: {e}", dest.display()))?;
        }
        fs::rename(&tmp, &dest).map_err(|e| e.to_string())?;
        for (rel, _, sha) in &files {
            cache
                .record(&dest.join(rel), sha)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    })();
    cache.save();
    let _ = fs::remove_dir_all(&tmp);
    r
}

/// One NDJSON event on `out`.
pub(crate) fn emit(out: &mut dyn Write, v: serde_json::Value) {
    let _ = writeln!(out, "{v}");
    let _ = out.flush();
}

/// The `done` event's checksum: the sha256 of the results' JSON (structs only, so its field order is fixed).
pub fn results_sha(results: &[Ran]) -> String {
    sha256_hex(serde_json::to_string(results).unwrap().as_bytes())
}

/// `run-share`: runs chunk `chunk` of the staged run under the lease `lease-exec` gave it. It records itself (and
/// lease-exec) first, then honours the stop fence: none when it starts, none before each test starts, and a test that
/// started as the fence went up is killed at once. Events on stdout (one JSON line each): `started {pid}`,
/// `refused {why}`, `proc {ran}` per unit, then `done {results, sha256}`. Test output goes to stderr. Exit 0 after
/// `done`; 75 when the lease does not verify here or the chunk is stopped; 1 on another failure; 128+n on signal n
/// (the test processes are in its process group, which lease-exec signals). Unless stopped, it gives the cached
/// fixtures back here at its end ([`leo_lock::at_leased_run_end`]).
pub fn run_share(root: &Path, key: &str, run_id: &str, chunk: usize, out: &mut dyn Write) -> i32 {
    install_signals();
    let fail = |out: &mut dyn Write, code: i32, why: String| {
        eprintln!("leo-check run-share: {why}");
        emit(out, serde_json::json!({"event": "refused", "why": why}));
        code
    };
    let dir = match chunk_dir(root, key, run_id, chunk) {
        Ok(d) => d,
        Err(e) => return fail(out, 1, e),
    };
    let rd = dir.parent().unwrap().to_path_buf();
    let pids = dir.join("pids");
    if !rd.join("run.json").is_file() {
        return fail(out, 1, format!("run {run_id} is not staged here"));
    }
    if let Err(e) = fs::create_dir_all(&dir) {
        return fail(out, 1, e.to_string());
    }
    // first of all: the runner, and lease-exec above it (observed by `remote stop`, never signalled)
    // SAFETY: getppid has no preconditions.
    let parent = ProcId::of(unsafe { libc::getppid() });
    let me = ProcId::me();
    for (role, id) in [("watch", parent), ("runner", me)] {
        if let Some(id) = id
            && let Err(e) = append_pid(&pids, role, id)
        {
            return fail(out, 1, format!("{}: {e}", pids.display()));
        }
    }
    if stopped(&dir) {
        return fail(out, 75, "this chunk was stopped: nothing runs".into());
    }
    let plan: RunPlan = match fs::read(rd.join("run.json"))
        .map_err(|e| e.to_string())
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
    {
        Ok(p) => p,
        Err(e) => return fail(out, 1, format!("run.json: {e}")),
    };
    let Some(units) = plan.chunks.get(chunk) else {
        return fail(out, 1, format!("no chunk {chunk}"));
    };
    emit(
        out,
        serde_json::json!({"event": "started", "pid": std::process::id()}),
    );
    // the lease must verify here, for this host, before any test runs
    let verify = || {
        let o = std::process::Command::new(&plan.leoctl)
            .args(["--json", "lease", "verify", "--host", &plan.host])
            .stdin(std::process::Stdio::null())
            .output()
            .map_err(|e| format!("{}: {e}", plan.leoctl.display()))?;
        if !o.status.success() {
            return Err(format!(
                "the lease does not verify here (exit {:?}): {}",
                o.status.code(),
                String::from_utf8_lossy(&o.stderr).trim()
            ));
        }
        crate::share::check_verify(&String::from_utf8_lossy(&o.stdout), &plan.host, &plan.host)
            .map_err(|e| format!("the lease does not verify here: {e}"))
    };
    if let Some(inputs) = &plan.routine {
        if plan.key != key
            || plan.run != run_id
            || plan.chunks.len() != 1
            || me.is_none()
            || parent.is_none()
        {
            return fail(out, 1, "unidentified routine share or runner".into());
        }
        return match crate::routine::peer::supervise(&dir, out, |started| {
            verify().map_err(|why| (75, why))?;
            crate::routine::peer::run(root, &dir, units, inputs, key, run_id, started)
                .map_err(|why| (1, why))
        }) {
            Ok(()) => 0,
            Err((code, why)) => fail(out, code, why),
        };
    }
    if let Err(why) = verify() {
        return fail(out, 75, why);
    }
    let base = remote_base(std::env::vars());
    let reg = Registry::default();
    let mut results = Vec::new();
    for (i, u) in units.iter().enumerate() {
        if signal_pending() != 0 {
            break;
        }
        if stopped(&dir) {
            run::signal_all(&reg, libc::SIGKILL);
            return fail(out, 75, "this chunk was stopped".into());
        }
        let mut spec = u.clone();
        spec.program = root.join(&u.program);
        let mut env = base.clone();
        env.extend(u.env.clone().unwrap_or_default());
        spec.env = Some(env);
        let log = dir.join("logs").join(format!("{i}.log"));
        let mut rec_err = None;
        let ran = run::run(&spec, &log, true, &reg, &mut |id| {
            if let Err(e) = append_pid(&pids, "test", id) {
                rec_err = Some(e);
            }
            // recorded first, then the fence: a stop that read the record before this entry is seen here
            if rec_err.is_some() || stopped(&dir) {
                id.signal(libc::SIGKILL);
            }
        });
        if let Some(e) = rec_err {
            run::signal_all(&reg, libc::SIGKILL);
            return fail(out, 1, format!("{}: {e}", pids.display()));
        }
        if stopped(&dir) {
            return fail(out, 75, "this chunk was stopped".into());
        }
        match ran {
            Ok(r) => {
                emit(out, serde_json::json!({"event": "proc", "ran": r}));
                results.push(r);
            }
            Err(e) => {
                leo_lock::at_leased_run_end();
                return fail(out, 1, format!("{}: {e}", spec.program.display()));
            }
        }
    }
    let sig = signal_pending();
    if sig != 0 {
        run::signal_all(&reg, libc::SIGTERM);
        return 128 + sig;
    }
    // before `done`, which ends the session and with it this host's lease
    leo_lock::at_leased_run_end();
    emit(
        out,
        serde_json::json!({"event": "done", "sha256": results_sha(&results), "results": results}),
    );
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage::{Transfer, TreeFile, tree_id};
    use crate::util::sha256_file;

    const FIX: &str = "2222222222222222222222222222222222222222222222222222222222222222";

    struct Staged {
        _d: tempfile::TempDir,
        root: PathBuf,
        ws: PathBuf,
        bin_sha: String,
        fake: PathBuf,
        leoctl: PathBuf,
        files: Vec<TreeFile>,
        inputs: Inputs,
        key: String,
    }

    fn setup() -> Staged {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().join("root");
        let ws = d.path().join("ws");
        fs::create_dir_all(ws.join("crates/m")).unwrap();
        fs::write(ws.join("crates/m/data.txt"), "tracked").unwrap();
        let fake = crate::run::tests::fake_test(d.path());
        let bin_sha = sha256_file(&fake).unwrap();
        let leoctl = d.path().join("leoctl");
        fs::write(
            &leoctl,
            "#!/bin/bash\n[ \"$*\" = '--json lease verify --host host-a' ] || exit 75\n\
             echo '{\"schema\":1,\"event\":\"lease\",\"host\":\"host-a\",\"hosts\":[\"host-a\"],\"timed\":\"none\"}'\n",
        )
        .unwrap();
        fs::set_permissions(&leoctl, fs::Permissions::from_mode(0o755)).unwrap();
        let files = vec![TreeFile::File {
            rel: "crates/m/data.txt".into(),
            exec: false,
            sha256: sha256_hex(b"tracked"),
        }];
        let inputs = Inputs {
            tree: tree_id(&files),
            bins: vec![bin_sha.clone()],
            fixtures: vec![("models/x".into(), FIX.into())],
        };
        let key = inputs.key();
        Staged {
            _d: d,
            root,
            ws,
            bin_sha,
            fake,
            leoctl,
            files,
            inputs,
            key,
        }
    }

    fn plan(s: &Staged, run: &str, names: &[&str]) -> RunPlan {
        let rev = s.root.join("rev").join(&s.key);
        let names: Vec<String> = names.iter().map(|n| n.to_string()).collect();
        RunPlan {
            run: run.into(),
            key: s.key.clone(),
            host: "host-a".into(),
            leoctl: s.leoctl.clone(),
            routine: None,
            chunks: vec![vec![Spec {
                unit: "m/lib/m#a::b".into(),
                key: "m/lib/m".into(),
                program: PathBuf::from("bin").join(&s.bin_sha),
                args: crate::run::exact_args(Some(&names)),
                cwd: rev.join("tree/crates/m"),
                env: Some(BTreeMap::from([(
                    "XDG_DATA_HOME".to_string(),
                    rev.join("xdg").display().to_string(),
                )])),
                names,
                doc: false,
            }]],
        }
    }

    fn transfer(s: &Staged, p: &RunPlan, bin: bool, tree: bool) -> Transfer {
        Transfer::new(
            s.inputs.text(),
            if bin {
                vec![(s.bin_sha.clone(), s.fake.clone())]
            } else {
                vec![]
            },
            tree.then(|| (s.ws.clone(), s.files.clone())),
            serde_json::to_vec(p).unwrap(),
        )
        .unwrap()
    }

    fn tar_of(t: &Transfer) -> Vec<u8> {
        let mut v = Vec::new();
        t.write(&mut v).unwrap();
        v
    }

    fn prep(s: &Staged, run: &str, bin: bool, tree: bool) -> Result<(), String> {
        let p = plan(s, run, &["a::b::one"]);
        let t = transfer(s, &p, bin, tree);
        prepare(&s.root, &tar_of(&t)[..], &s.key, run, &t.manifest_sha())
    }

    fn helper(s: &Staged, bytes: &[u8]) -> String {
        let id = sha256_hex(bytes);
        fs::write(s.root.join("bin").join(&id), bytes).unwrap();
        fs::set_permissions(
            s.root.join("bin").join(&id),
            fs::Permissions::from_mode(0o755),
        )
        .unwrap();
        id
    }

    fn next_rev(s: &mut Staged, n: usize) {
        s.inputs.fixtures[0].0 = format!("models/{n}");
        s.key = s.inputs.key();
    }

    fn prepare_as(s: &Staged, helper: &str, midway: impl FnOnce()) -> Result<(), String> {
        use std::io::Read;
        struct Rest<'a, F>(&'a [u8], Option<F>);
        impl<F: FnOnce()> Read for Rest<'_, F> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if let Some(f) = self.1.take() {
                    f();
                }
                self.0.read(buf)
            }
        }
        let t = transfer(s, &plan(s, "pending", &["one"]), true, true);
        let tar = tar_of(&t);
        let input = tar[..1024].chain(Rest(&tar[1024..], Some(midway)));
        prepare_with(&s.root, input, &s.key, "pending", &t.manifest_sha(), helper)
    }

    // A child forked by a concurrent test may retain a descriptor until exec. Wait for
    // the actual lock here; dropping it and trying again would expose the same race.
    fn ready(root: &Path) -> fs::File {
        let deadline = Instant::now() + Duration::from_secs(1);
        loop {
            if let Some(lock) = lock_publication(root, false).unwrap() {
                return lock;
            }
            assert!(Instant::now() < deadline, "publication lock still held");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn collect_ready(
        root: &Path,
        keep: usize,
        automatic: bool,
        helper: &str,
    ) -> Result<Collection, String> {
        collect_locked(root, keep, automatic, helper, ready(root), || false)
    }
    #[test]
    fn automatic_gc_reclaims_only_proven_debris() {
        let s = setup();
        prep(&s, "queued", true, true).unwrap();
        let tmp = s.root.join("tmp");
        let current = helper(&s, b"current");
        let mut child = std::process::Command::new("/bin/sh")
            .args(["-c", "exit 0"])
            .spawn()
            .unwrap();
        let orphan = tmp.join(format!("in.{}", child.id()));
        child.wait().unwrap();
        let trash = tmp.join(format!("gc.1234.{}", s.key));
        let active = tmp.join(format!("in.{}", std::process::id()));
        let unknown = tmp.join("gc.1234.other");
        let seed = tmp.join("seed.1234");
        for path in [&orphan, &trash, &active, &unknown, &seed] {
            fs::create_dir(path).unwrap();
            fs::write(path.join("partial"), b"bytes").unwrap();
        }
        let skipped = collect_ready(&s.root, 0, true, &current).unwrap();
        assert!(skipped.removed.is_empty() && active.exists() && orphan.exists() && trash.exists());
        assert_eq!(
            skipped.summary,
            format!("skipped (transfer in flight: pid {})", std::process::id())
        );
        fs::remove_dir_all(&active).unwrap();
        let guard = ready(&s.root);
        let busy = collect(&s.root, 0, true, &current).unwrap();
        assert_eq!(busy.summary, "skipped (publication lock busy)");
        drop(guard);
        let pass = collect_ready(&s.root, 0, true, &current).unwrap();
        assert_eq!(
            pass.summary,
            "revisions removed 0, kept 1 (1 pinned); executables removed 0; unmarked helpers spared 0; stale transfers/trees removed 2"
        );
        assert!(
            !orphan.exists() && !trash.exists(),
            "stale transfers or trees remain"
        );
        assert!(unknown.exists() && seed.exists());
    }

    #[test]
    fn automatic_gc_skips_a_prepare_in_flight() {
        let s = setup();
        let bin = s.root.join("bin");
        fs::create_dir_all(&bin).unwrap();
        let a = helper(&s, b"preparing");
        let b = helper(&s, b"collecting");
        fs::write(bin.join(format!(".verified.{a}")), "").unwrap();
        prepare_as(&s, &a, || {
            let removed = collect_ready(&s.root, 0, true, &b).unwrap();
            assert!(
                removed.removed.is_empty(),
                "pruned mid-transfer: {removed:?}"
            );
        })
        .unwrap();
        assert!(bin.join(&a).is_file());
        assert_eq!(
            fs::read_to_string(s.root.join("rev").join(&s.key).join("runs/pending/helper"))
                .unwrap(),
            a
        );
    }

    #[test]
    fn a_lost_or_corrupt_helper_cannot_publish() {
        let s = setup();
        let bin = s.root.join("bin");
        fs::create_dir_all(&bin).unwrap();
        for delete in [true, false] {
            let a = helper(&s, b"preparing");
            fs::write(bin.join(format!(".verified.{a}")), "").unwrap();
            let result = prepare_as(&s, &a, || {
                if delete {
                    fs::remove_file(bin.join(&a)).unwrap();
                } else {
                    fs::write(bin.join(&a), "corrupted").unwrap();
                }
            });
            assert!(
                result.is_err(),
                "published a run without its verified helper"
            );
            assert!(
                !s.root
                    .join("rev")
                    .join(&s.key)
                    .join("runs/pending")
                    .exists()
            );
        }
    }

    #[test]
    fn only_manual_gc_sweeps_unknown_helpers() {
        let s = setup();
        prep(&s, "done", true, true).unwrap();
        clean_run(&s.root, &s.key, "done").unwrap();
        let bin = s.root.join("bin");
        let old = helper(&s, b"old");
        let new = helper(&s, b"new");
        let current = helper(&s, b"current");
        let marker = bin.join(format!(".verified.{new}"));
        verify_helper(&s.root, &new, &mut cache(&s.root)).unwrap();
        collect_ready(&s.root, 0, true, &current).unwrap();
        assert!(bin.join(&old).is_file(), "old preparer lost its helper");
        assert!(!bin.join(&new).exists() && !marker.exists());
        let marker = bin.join(format!(".verified.{current}"));
        fs::write(&marker, "").unwrap();
        gc(&s.root, 0).unwrap();
        assert!(!bin.join(&old).exists() && !bin.join(&current).exists() && !marker.exists());
    }

    #[test]
    fn automatic_gc_stops_between_removals_and_can_resume() {
        let s = setup();
        prep(&s, "idle", true, true).unwrap();
        clean_run(&s.root, &s.key, "idle").unwrap();
        let current = helper(&s, b"current");
        let bin = s.root.join("bin").join(&s.bin_sha);
        let rev = s.root.join("rev").join(&s.key);
        let removed =
            collect_locked(&s.root, 0, true, &current, ready(&s.root), || !bin.exists()).unwrap();
        assert!(removed.summary.ends_with("; budget spent"));
        assert!(!bin.exists() && rev.is_dir(), "budget overrun: {removed:?}");
        verify_rev(&s.root, &s.key, &mut cache(&s.root)).unwrap();
        collect_ready(&s.root, 0, true, &current).unwrap();
        assert!(!rev.exists());
    }

    fn without_runs() -> Staged {
        let s = setup();
        prep(&s, "done", true, true).unwrap();
        clean_run(&s.root, &s.key, "done").unwrap();
        fs::remove_dir(s.root.join("rev").join(&s.key).join("runs")).unwrap();
        s
    }

    #[test]
    fn gc_can_retire_a_revision_without_runs() {
        for automatic in [true, false] {
            let s = without_runs();
            collect_ready(&s.root, 0, automatic, &helper(&s, b"current")).unwrap();
            assert!(!s.root.join("rev").join(&s.key).exists());
        }
    }

    #[test]
    fn prepare_can_replace_a_revision_without_runs() {
        let s = without_runs();
        let rev = s.root.join("rev").join(&s.key);
        fs::remove_dir_all(rev.join("tree")).unwrap();
        prep(&s, "new", false, true).unwrap();
        assert!(rev.join("runs/new/run.json").is_file());
    }

    #[test]
    fn automatic_gc_pins_queued_helpers_until_settlement() {
        let s = setup();
        prep(&s, "queued", true, true).unwrap();
        prep(&s, "sibling", false, false).unwrap();
        let rev = s.root.join("rev").join(&s.key);
        let bin = s.root.join("bin");
        let current = helper(&s, b"current");
        let a = helper(&s, b"a");
        let b = helper(&s, b"b");
        let old = helper(&s, b"old");
        for id in [&a, &b, &old] {
            verify_helper(&s.root, id, &mut cache(&s.root)).unwrap();
        }
        fs::write(rev.join("runs/queued/helper"), &a).unwrap();
        fs::write(rev.join("runs/sibling/helper"), &b).unwrap();
        collect_ready(&s.root, 0, true, &current).unwrap();
        assert!(
            rev.join("runs/queued/run.json").is_file(),
            "lost queued plan"
        );
        for id in [&current, &a, &b, &s.bin_sha] {
            assert!(bin.join(id).is_file(), "lost {id}");
        }
        assert!(!bin.join(&old).exists());
        clean_run(&s.root, &s.key, "sibling").unwrap();
        collect_ready(&s.root, 0, true, &current).unwrap();
        assert!(!bin.join(&b).exists());
        assert_eq!(run_share(&s.root, &s.key, "queued", 0, &mut Vec::new()), 0);
        collect_ready(&s.root, 0, true, &current).unwrap();
        assert!(bin.join(&a).is_file());
        assert!(clean_run(&s.root, &s.key, "queued").is_err());
        // The test itself stands in for the runner. End its recorded lifetime.
        fs::remove_file(rev.join("runs/queued/0/pids")).unwrap();
        clean_run(&s.root, &s.key, "queued").unwrap();
        collect_ready(&s.root, 0, true, &current).unwrap();
        assert!(!rev.exists() && !bin.join(&s.bin_sha).exists() && !bin.join(&a).exists());
        assert!(bin.join(&current).is_file());
        let hashes = fs::read_to_string(s.root.join("hashes.json")).unwrap();
        assert!(!hashes.contains(&s.key) && !hashes.contains(&s.bin_sha));
    }

    #[test]
    fn automatic_gc_keeps_legacy_helpers_gaps_and_fences() {
        let mut s = setup();
        prep(&s, "gap", true, true).unwrap();
        let old = helper(&s, b"legacy");
        verify_helper(&s.root, &old, &mut cache(&s.root)).unwrap();
        let chunk = chunk_dir(&s.root, &s.key, "gap", 0).unwrap();
        fs::create_dir_all(&chunk).unwrap();
        fs::write(chunk.join("pids"), "").unwrap();
        let gap = s.key.clone();
        next_rev(&mut s, 1);
        prep(&s, "fenced", false, true).unwrap();
        let fence = chunk_dir(&s.root, &s.key, "fenced", 0).unwrap().join(STOP);
        fs::create_dir_all(fence.parent().unwrap()).unwrap();
        fs::write(&fence, "").unwrap();
        let fenced = s.key.clone();
        let unique = helper(&s, b"retired");
        s.inputs.bins.push(unique.clone());
        next_rev(&mut s, 2);
        prep(&s, "idle", false, true).unwrap();
        clean_run(&s.root, &s.key, "idle").unwrap();
        let current = helper(&s, b"current");
        collect_ready(&s.root, 0, true, &current).unwrap();
        assert!(fence.is_file() && chunk.is_dir(), "lost a fence or a gap");
        assert!(s.root.join("bin").join(&old).is_file());
        assert!(!s.root.join("bin").join(&unique).exists());
        assert!(!s.root.join("rev").join(&s.key).exists());
        assert!(s.root.join("bin").join(&s.bin_sha).is_file());
        clean_run(&s.root, &gap, "gap").unwrap();
        clean_run(&s.root, &fenced, "fenced").unwrap();
        collect_ready(&s.root, 0, true, &current).unwrap();
        assert!(!s.root.join("bin").join(&old).exists());
    }

    #[test]
    fn automatic_gc_bounds_idle_revisions_and_preserves_temporary_files() {
        let mut s = setup();
        prep(&s, "queued", true, true).unwrap();
        let queued = s.key.clone();
        let current = helper(&s, b"current");
        let tmp = s.root.join("tmp/transfer");
        fs::File::create(&tmp)
            .unwrap()
            .set_modified(std::time::UNIX_EPOCH)
            .unwrap();
        let mut keys = vec![];
        for n in 1..=5 {
            next_rev(&mut s, n);
            prep(&s, "settled", false, true).unwrap();
            clean_run(&s.root, &s.key, "settled").unwrap();
            fs::File::open(s.root.join("rev").join(&s.key))
                .unwrap()
                .set_modified(std::time::UNIX_EPOCH + Duration::from_secs(n as u64))
                .unwrap();
            keys.push(s.key.clone());
            collect_ready(&s.root, 2, true, &current).unwrap();
            assert!(tmp.is_file(), "pruned an active transfer");
            let mut want: BTreeSet<_> = keys.iter().rev().take(2).cloned().collect();
            want.insert(queued.clone());
            assert_eq!(inventory(&s.root, &[]).unwrap().revs, want);
        }
    }

    #[test]
    fn automatic_gc_needs_a_complete_safe_snapshot_before_removal() {
        let mut s = setup();
        prep(&s, "idle", true, true).unwrap();
        clean_run(&s.root, &s.key, "idle").unwrap();
        let idle = s.root.join("rev").join(&s.key);
        next_rev(&mut s, 1);
        prep(&s, "queued", false, true).unwrap();
        let current = helper(&s, b"current");
        let rev = s.root.join("rev").join(&s.key);
        let inputs = rev.join("inputs");
        let safe = || {
            assert!(
                collect_ready(&s.root, 0, true, &current).is_err(),
                "unsafe snapshot accepted"
            );
            assert!(idle.exists() && rev.exists() && s.root.join("bin").join(&s.bin_sha).exists());
        };
        fs::write(&inputs, "bad").unwrap();
        safe();
        fs::write(&inputs, format!("tree {FIX}\n")).unwrap();
        safe();
        fs::write(&inputs, s.inputs.text()).unwrap();
        fs::write(rev.join("runs/queued/helper"), "bad").unwrap();
        safe();
        fs::write(rev.join("runs/queued/helper"), &current).unwrap();
        // A symlink at a retained bin could depend on another, apparently unreferenced bin.
        let bin = s.root.join("bin").join(&s.bin_sha);
        let target = s.root.join("bin").join(FIX);
        fs::rename(&bin, &target).unwrap();
        std::os::unix::fs::symlink(&target, &bin).unwrap();
        safe();
        fs::rename(&target, &bin).unwrap();
        fs::rename(rev.join("runs"), rev.join("other")).unwrap();
        std::os::unix::fs::symlink("other", rev.join("runs")).unwrap();
        safe();
    }

    #[test]
    fn keyed_inventory_visits_only_requested_entries_and_rechecks_hits() {
        let mut s = setup();
        prep(&s, "other", true, true).unwrap();
        let other = s.key.clone();
        next_rev(&mut s, 1);
        prep(&s, "ours", false, true).unwrap();
        let extra = helper(&s, b"extra");
        let hashes = s.root.join("hashes.json");
        fs::remove_file(&hashes).unwrap();
        let probe =
            || selected_inventory(&s.root, &[], Some(&s.key), Some(&s.bin_sha), false).unwrap();
        let inv = probe();
        assert_eq!(inv.revs, BTreeSet::from([s.key.clone()]));
        assert_eq!(inv.bins, BTreeSet::from([s.bin_sha.clone()]));
        let seen = fs::read_to_string(&hashes).unwrap();
        assert!(!seen.contains(&other) && !seen.contains(&extra));
        let pair = format!("{},{}", s.bin_sha, extra);
        let inv = selected_inventory(&s.root, &[], None, Some(&pair), false).unwrap();
        assert_eq!(inv.bins, BTreeSet::from([s.bin_sha.clone(), extra]));
        assert!(selected_inventory(&s.root, &[], None, Some(&format!("{pair},")), false).is_err());
        let file = s
            .root
            .join("rev")
            .join(&s.key)
            .join("tree/crates/m/data.txt");
        fs::write(&file, "damaged").unwrap();
        fs::write(s.root.join("bin").join(&s.bin_sha), "damaged").unwrap();
        assert!(prep(&s, "new", false, false).is_err());
        let inv = probe();
        assert!(inv.revs.is_empty() && inv.bins.is_empty());
        prep(&s, "new", true, true).unwrap();
        assert_eq!(probe().revs, BTreeSet::from([s.key.clone()]));
        assert!(probe().bins.contains(&s.bin_sha));
        assert!(selected_inventory(&s.root, &[], Some(".."), None, false).is_err());
        assert!(selected_inventory(&s.root, &[], None, Some(".."), false).is_err());
    }

    #[test]
    fn read_only_inventory_checks_fixtures_without_writes() {
        let s = setup();
        prep(&s, "ours", true, true).unwrap();
        let mut w = tar::Writer::new(Vec::new());
        w.bytes("f", b"fixture", 0o644).unwrap();
        let id = dir_id(&[("f".into(), 7, sha256_hex(b"fixture"))]);
        seed(&s.root, &w.finish().unwrap()[..], &id, false).unwrap();
        let hashes = s.root.join("hashes.json");
        fs::remove_file(&hashes).unwrap();
        let inv = selected_inventory(&s.root, &[FIX.into(), id.clone()], None, None, true).unwrap();
        assert_eq!(inv.fixtures[&id], None);
        assert!(!hashes.exists(), "read-only probe wrote hashes");
        assert!(inv.bins.is_empty() && inv.revs.is_empty());
        assert_eq!(inv.fixtures[FIX].as_deref(), Some("missing"));
    }

    #[test]
    fn stage_run_share_stop_and_gc() {
        let s = setup();
        let p = plan(&s, "1-1", &["a::b::one", "a::b::bad", "a::b::ign"]);
        let t = transfer(&s, &p, true, true);
        prepare(&s.root, &tar_of(&t)[..], &s.key, "1-1", &t.manifest_sha()).unwrap();
        let rev = s.root.join("rev").join(&s.key);
        assert_eq!(
            fs::read_to_string(rev.join("tree/crates/m/data.txt")).unwrap(),
            "tracked"
        );
        assert_eq!(
            fs::read_link(rev.join("xdg/leo/models/x")).unwrap(),
            s.root.join("fixtures").join(FIX)
        );
        let inv = inventory(&s.root, &[FIX.to_string()]).unwrap();
        assert!(inv.bins.contains(&s.bin_sha) && inv.revs.contains(&s.key));
        assert_eq!(inv.fixtures[FIX].as_deref(), Some("missing"));
        // the same revision again: no tree and no executable needed
        prep(&s, "1-2", false, false).unwrap();

        let mut out = Vec::new();
        assert_eq!(run_share(&s.root, &s.key, "1-1", 0, &mut out), 0);
        let ev: Vec<serde_json::Value> = String::from_utf8(out)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let names: Vec<&str> = ev.iter().map(|e| e["event"].as_str().unwrap()).collect();
        assert_eq!(names, ["started", "proc", "done"]);
        let rans: Vec<Ran> = serde_json::from_value(ev[2]["results"].clone()).unwrap();
        assert_eq!(ev[2]["sha256"], results_sha(&rans));
        assert_eq!(rans[0].proc.code, 101);
        assert_eq!(rans[0].records.as_ref().unwrap().len(), 3);
        // recorded: lease-exec's stand-in (this test's parent), the runner (this test), the test process
        let recs = read_pids(&chunk_dir(&s.root, &s.key, "1-1", 0).unwrap().join("pids")).unwrap();
        assert_eq!(
            recs.iter().map(|r| r.role.as_str()).collect::<Vec<_>>(),
            ["watch", "runner", "test"]
        );

        // a run that is not staged refuses before it records anything
        let mut out = Vec::new();
        assert_eq!(run_share(&s.root, &s.key, "9-9", 0, &mut out), 1);
        assert!(String::from_utf8(out).unwrap().contains("not staged"));

        // a revision with a live recorded process (here: this test process as the runner) is kept
        let removed = gc(&s.root, 0).unwrap();
        assert!(removed.is_empty(), "{removed:?}");
        // with nothing live and keep 0: the revision and its executable go
        fs::remove_file(chunk_dir(&s.root, &s.key, "1-1", 0).unwrap().join("pids")).unwrap();
        let removed = gc(&s.root, 0).unwrap();
        assert!(removed.iter().any(|r| r.ends_with(&s.key)), "{removed:?}");
        assert!(!s.root.join("bin").join(&s.bin_sha).exists());
    }

    #[test]
    fn clean_run_removes_only_its_own_run() {
        let s = setup();
        prep(&s, "1-1", true, true).unwrap();
        // a sibling run queued on the same revision, an older queued revision and another helper's executable, as
        // other worktrees leave them
        prep(&s, "1-2", false, false).unwrap();
        let other_rev = s.root.join("rev").join("4".repeat(64));
        fs::create_dir_all(other_rev.join("runs/0-1")).unwrap();
        fs::write(other_rev.join("runs/0-1/run.json"), "{}").unwrap();
        let other_bin = s.root.join("bin").join("5".repeat(64));
        fs::write(&other_bin, "x").unwrap();
        let rev = s.root.join("rev").join(&s.key);
        // a run with a live recorded process is kept whole
        let dir = chunk_dir(&s.root, &s.key, "1-1", 0).unwrap();
        fs::create_dir_all(&dir).unwrap();
        let me = ProcId::me().unwrap();
        append_pid(&dir.join("pids"), "runner", me).unwrap();
        let e = clean_run(&s.root, &s.key, "1-1").unwrap_err();
        assert!(e.contains("still running: runner"), "{e}");
        assert!(rev.join("runs/1-1/run.json").exists());
        // once nothing recorded lives (a record of an ended process: another start time)
        fs::remove_file(dir.join("pids")).unwrap();
        let gone = ProcId {
            pid: me.pid,
            start: me.start + 1,
        };
        append_pid(&dir.join("pids"), "test", gone).unwrap();
        clean_run(&s.root, &s.key, "1-1").unwrap();
        assert!(!rev.join("runs/1-1").exists());
        for kept in [
            rev.join("runs/1-2/run.json"),
            rev.join("tree/crates/m/data.txt"),
            other_rev.join("runs/0-1/run.json"),
            other_bin,
            s.root.join("bin").join(&s.bin_sha),
        ] {
            assert!(kept.exists(), "{}", kept.display());
        }
        // already gone: fine; names that are not ids: refused
        clean_run(&s.root, &s.key, "1-1").unwrap();
        assert!(clean_run(&s.root, "x", "1-1").is_err());
        assert!(clean_run(&s.root, &s.key, "../1-2").is_err());
    }

    #[test]
    fn a_replaced_revision_keeps_the_runs_queued_on_it() {
        let s = setup();
        prep(&s, "1-1", true, true).unwrap();
        let rev = s.root.join("rev").join(&s.key);
        // the staged tree no longer verifies (a test wrote into it): the next prepare replaces the revision
        fs::write(rev.join("tree/crates/m/data.txt"), "changed").unwrap();
        prep(&s, "1-2", false, true).unwrap();
        assert_eq!(
            fs::read_to_string(rev.join("tree/crates/m/data.txt")).unwrap(),
            "tracked"
        );
        // the run queued on the old one is still staged, beside the new run
        assert!(rev.join("runs/1-1/run.json").exists());
        assert!(rev.join("runs/1-2/run.json").exists());
        let mut out = Vec::new();
        assert_eq!(run_share(&s.root, &s.key, "1-1", 0, &mut out), 0);
    }

    #[test]
    fn a_lease_that_does_not_verify_runs_nothing() {
        let s = setup();
        let mut p = plan(&s, "1-1", &["a::b::one"]);
        p.host = "host-c".into();
        let t = transfer(&s, &p, true, true);
        prepare(&s.root, &tar_of(&t)[..], &s.key, "1-1", &t.manifest_sha()).unwrap();
        let mut out = Vec::new();
        assert_eq!(run_share(&s.root, &s.key, "1-1", 0, &mut out), 75);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("refused") && !text.contains("proc"), "{text}");
    }

    #[test]
    fn a_corrupt_transfer_renames_nothing() {
        let s = setup();
        let p = plan(&s, "1-1", &["a::b::one"]);
        let t = transfer(&s, &p, true, true);
        let mut ar = tar_of(&t);
        // flip a byte of the executable's data
        let at = ar.windows(11).position(|w| w == b"#!/bin/bash").unwrap();
        ar[at + 2] = b'?';
        let e = prepare(&s.root, &ar[..], &s.key, "1-1", &t.manifest_sha()).unwrap_err();
        assert!(e.contains("does not verify"), "{e}");
        assert!(!s.root.join("bin").join(&s.bin_sha).exists());
        assert!(!s.root.join("rev").join(&s.key).exists());
        // a manifest sha that is not the transfer's; inputs that are not the key's
        let e = prepare(&s.root, &tar_of(&t)[..], &s.key, "1-1", &"0".repeat(64)).unwrap_err();
        assert!(e.contains("MANIFEST"), "{e}");
        let e = prepare(
            &s.root,
            &tar_of(&t)[..],
            &"3".repeat(64),
            "1-1",
            &t.manifest_sha(),
        )
        .unwrap_err();
        assert!(e.contains("inputs do not hash"), "{e}");
        // a unit needs its executable; a revision that is not staged needs its tree (a verified executable stays)
        assert!(
            prep(&s, "1-1", false, true)
                .unwrap_err()
                .contains("not a verified input")
        );
        fs::remove_dir_all(s.root.join("rev")).unwrap();
        assert!(
            prep(&s, "1-1", true, false)
                .unwrap_err()
                .contains("no tree")
        );
        // bad arguments
        assert!(prepare(&s.root, &[][..], "x", "1-1", &s.key).is_err());
        assert!(prepare(&s.root, &[][..], &s.key, "../x", &s.key).is_err());
    }

    #[test]
    fn warm_inputs_reject_same_stat_executable_corruption() {
        warm_inputs(false);
    }

    #[test]
    #[ignore = "check-long: repeats full revision verification and staging for every damaged input"]
    fn warm_inputs_are_verified_again_on_every_run_long() {
        warm_inputs(true);
    }

    fn warm_inputs(check_revisions: bool) {
        let s = setup();
        prep(&s, "1-1", true, true).unwrap();
        let bin = s.root.join("bin").join(&s.bin_sha);
        let rev = s.root.join("rev").join(&s.key);
        // wrong bytes under the right name, same size and mtime: not advertised, not reused, replaced by a transfer
        let m = fs::metadata(&bin).unwrap();
        let mut wrong = fs::read(&bin).unwrap();
        wrong[3] ^= 1;
        fs::write(&bin, &wrong).unwrap();
        fs::File::options()
            .write(true)
            .open(&bin)
            .unwrap()
            .set_modified(m.modified().unwrap())
            .unwrap();
        let inv = inventory(&s.root, &[]).unwrap();
        assert!(!inv.bins.contains(&s.bin_sha), "{inv:?}");
        assert!(
            prep(&s, "1-2", false, false)
                .unwrap_err()
                .contains("not a verified input")
        );
        prep(&s, "1-2", true, false).unwrap();
        assert_eq!(sha256_file(&bin).unwrap(), s.bin_sha);

        if !check_revisions {
            return;
        }
        // a changed tree file, an extra file, a moved data link: the revision does not verify and is staged anew
        for damage in 0..3 {
            match damage {
                0 => fs::write(rev.join("tree/crates/m/data.txt"), "TRACKED").unwrap(),
                1 => fs::write(rev.join("tree/extra.rs"), "x").unwrap(),
                _ => {
                    fs::remove_file(rev.join("xdg/leo/models/x")).unwrap();
                    std::os::unix::fs::symlink("/elsewhere", rev.join("xdg/leo/models/x")).unwrap();
                }
            }
            let mut cache = HashCache::open(None);
            assert!(
                verify_rev(&s.root, &s.key, &mut cache).is_err(),
                "damage {damage}"
            );
            assert!(
                !inventory(&s.root, &[]).unwrap().revs.contains(&s.key),
                "damage {damage}"
            );
            assert!(
                prep(&s, "1-3", true, false)
                    .unwrap_err()
                    .contains("no tree"),
                "damage {damage}"
            );
            prep(&s, "1-3", true, true).unwrap();
            verify_rev(&s.root, &s.key, &mut cache).unwrap();
        }
        // inputs that are not the key's
        fs::write(rev.join("inputs"), "tree 0\n").unwrap();
        assert!(
            verify_rev(&s.root, &s.key, &mut HashCache::open(None))
                .unwrap_err()
                .contains("inputs")
        );
    }

    #[test]
    fn an_unrecorded_nextest_process_prevents_stop_confirmation_and_cleanup() {
        let s = setup();
        prep(&s, "1-1", true, true).unwrap();
        let dir = chunk_dir(&s.root, &s.key, "1-1", 0).unwrap();
        fs::create_dir(&dir).unwrap();
        let hold = fs::File::create_new(dir.join("descendants.lock")).unwrap();
        hold.try_lock().unwrap();
        let e = stop_with_settle(&s.root, &s.key, "1-1", 0, Duration::ZERO, Duration::ZERO)
            .unwrap_err();
        assert!(e.contains("descendants"), "{e}");
        assert!(busy(&s.root.join("rev").join(&s.key)));
        assert!(clean_run(&s.root, &s.key, "1-1").is_err());
        assert!(dir.join(STOP).exists());
    }

    #[test]
    fn the_stop_fences_late_and_delayed_starts() {
        let s = setup();
        prep(&s, "1-1", true, true).unwrap();
        let dir = chunk_dir(&s.root, &s.key, "1-1", 0).unwrap();
        // the stop finds nothing recorded yet (a launch still on its way) and puts up the fence
        stop_with_settle(
            &s.root,
            &s.key,
            "1-1",
            0,
            Duration::from_millis(200),
            Duration::from_millis(150),
        )
        .unwrap();
        assert!(dir.join(STOP).exists());
        // the delayed start: it records itself, sees the fence and runs nothing
        let mut out = Vec::new();
        assert_eq!(run_share(&s.root, &s.key, "1-1", 0, &mut out), 75);
        let text = String::from_utf8(out).unwrap();
        assert!(
            text.contains("stopped") && !text.contains("\"proc\""),
            "{text}"
        );
        let recs = read_pids(&dir.join("pids")).unwrap();
        assert!(recs.iter().all(|r| r.role != "test"), "{recs:?}");
        assert!(!dir.join("logs").exists());
    }

    #[test]
    fn stop_kills_recorded_processes_and_reports_what_is_left() {
        let s = setup();
        let dir = chunk_dir(&s.root, &s.key, "1-1", 0).unwrap();
        fs::create_dir_all(&dir).unwrap();
        let settle = Duration::from_millis(150);
        let spawn = || {
            let mut c = std::process::Command::new("/bin/sleep")
                .arg("60")
                .spawn()
                .unwrap();
            let id = ProcId::of(c.id() as i32).unwrap();
            // reaped as soon as it ends, so a killed one is gone (not a zombie)
            (id, std::thread::spawn(move || c.wait().unwrap()))
        };
        let (test, reaped_test) = spawn();
        append_pid(&dir.join("pids"), "test", test).unwrap();
        // a reused pid (another start time) is never signalled
        append_pid(
            &dir.join("pids"),
            "test",
            ProcId {
                pid: ProcId::me().unwrap().pid,
                start: 1,
            },
        )
        .unwrap();
        stop_with_settle(
            &s.root,
            &s.key,
            "1-1",
            0,
            Duration::from_millis(500),
            settle,
        )
        .unwrap();
        let _ = reaped_test.join().unwrap();
        assert!(!test.alive());
        assert!(status(&s.root, &s.key, "1-1", 0).unwrap().is_empty());
        // a watched process that does not end leaves the stop unconfirmed
        let (watch, reaped_watch) = spawn();
        append_pid(&dir.join("pids"), "watch", watch).unwrap();
        let e = stop_with_settle(&s.root, &s.key, "1-1", 0, Duration::ZERO, settle).unwrap_err();
        assert_eq!(e, format!("watch {}", watch.pid));
        assert!(watch.signal(libc::SIGKILL));
        let _ = reaped_watch.join().unwrap();
    }

    #[test]
    fn seeded_fixtures_are_verified_by_content() {
        let s = setup();
        let mut cache = HashCache::open(None);
        // a directory fixture
        let mut w = tar::Writer::new(Vec::new());
        w.bytes("a/b.bin", b"weights", 0o644).unwrap();
        w.bytes("c.json", b"{}", 0o644).unwrap();
        let ar = w.finish().unwrap();
        let id = dir_id(&[
            ("a/b.bin".into(), 7, sha256_hex(b"weights")),
            ("c.json".into(), 2, sha256_hex(b"{}")),
        ]);
        assert!(
            seed(&s.root, &ar[..], FIX, false)
                .unwrap_err()
                .contains("do not hash")
        );
        seed(&s.root, &ar[..], &id, false).unwrap();
        assert_eq!(fixture_state(&s.root, &id, &mut cache), None);
        let dir = s.root.join("fixtures").join(&id);
        // the same size and mtime, other bytes
        let f = dir.join("c.json");
        let m = fs::metadata(&f).unwrap();
        fs::write(&f, "[]").unwrap();
        fs::File::options()
            .write(true)
            .open(&f)
            .unwrap()
            .set_modified(m.modified().unwrap())
            .unwrap();
        assert!(
            fixture_state(&s.root, &id, &mut cache)
                .unwrap()
                .contains("changed")
        );
        fs::write(&f, "{}").unwrap();
        assert_eq!(fixture_state(&s.root, &id, &mut cache), None);
        // an extra file; a list cut short; an empty list
        fs::write(dir.join("extra"), "x").unwrap();
        assert!(
            fixture_state(&s.root, &id, &mut cache)
                .unwrap()
                .contains("differ")
        );
        fs::remove_file(dir.join("extra")).unwrap();
        let list = fs::read_to_string(dir.join(FILES)).unwrap();
        fs::write(
            dir.join(FILES),
            list.lines()
                .take(2)
                .map(|l| format!("{l}\n"))
                .collect::<String>(),
        )
        .unwrap();
        assert!(
            fixture_state(&s.root, &id, &mut cache)
                .unwrap()
                .contains("do not hash")
        );
        fs::write(dir.join(FILES), "dir\n").unwrap();
        assert!(
            fixture_state(&s.root, &id, &mut cache)
                .unwrap()
                .contains("no files")
        );
        // a bundle: its MANIFEST.sha256 hashes to its id and lists exactly its files
        let m = format!("{}  ref.bin\n", sha256_hex(b"ref"));
        let bid = sha256_hex(m.as_bytes());
        let mut w = tar::Writer::new(Vec::new());
        w.bytes("MANIFEST.sha256", m.as_bytes(), 0o644).unwrap();
        w.bytes("ref.bin", b"ref", 0o644).unwrap();
        let ar = w.finish().unwrap();
        seed(&s.root, &ar[..], &bid, true).unwrap();
        assert_eq!(fixture_state(&s.root, &bid, &mut cache), None);
        let mut w = tar::Writer::new(Vec::new());
        w.bytes("MANIFEST.sha256", m.as_bytes(), 0o644).unwrap();
        w.bytes("ref.bin", b"bad", 0o644).unwrap();
        let ar = w.finish().unwrap();
        assert!(
            seed(&s.root, &ar[..], &bid, true)
                .unwrap_err()
                .contains("do not match")
        );
        // the failed seed left the verified one in place
        assert_eq!(fixture_state(&s.root, &bid, &mut cache), None);
        let empty = tar::Writer::new(Vec::new()).finish().unwrap();
        assert!(
            seed(&s.root, &empty[..], &bid, true)
                .unwrap_err()
                .contains("no files")
        );
    }

    #[test]
    fn ids_and_bundle_manifests() {
        assert!(valid_run("1765900000-123") && !valid_run("../x") && !valid_run(""));
        let s = "a".repeat(64);
        let m = bundle_manifest(&format!("{s}  ./x/y.bin\n{s} *z\n")).unwrap();
        assert_eq!(m.keys().collect::<Vec<_>>(), ["x/y.bin", "z"]);
        assert!(bundle_manifest(&format!("{s} x\n")).is_err());
        assert!(bundle_manifest(&format!("{s}  x\n{s}  x\n")).is_err());
        let a = dir_id(&[("b".into(), 1, "x".into()), ("a".into(), 2, "y".into())]);
        let b = dir_id(&[("a".into(), 2, "y".into()), ("b".into(), 1, "x".into())]);
        assert_eq!(a, b);
        assert!(Inputs::parse("tree x\n").is_err());
        assert!(Inputs::parse(&format!("tree {s}\nfixture ../x {s}\n")).is_err());
    }
}
