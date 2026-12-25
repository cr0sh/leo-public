use super::*;
use crate::remote;
use crate::util::sha256_file;
use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::sync::mpsc;

const DATA: &str = "crates/other/data.txt";
const SOURCE: &str = "crates/fx/src/lib.rs";
const KEY: &str = "fx/lib/fx";
const FAST_RETRY: &[Duration] = &[Duration::ZERO; 2];

struct LocalPeer {
    root: PathBuf,
    inventories: usize,
    sends: usize,
    fail: bool,
    manifest: String,
}

impl LocalPeer {
    fn new(root: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            inventories: 0,
            sends: 0,
            fail: false,
            manifest: String::new(),
        }
    }
}

impl RemoteStage for LocalPeer {
    fn inventory(&mut self) -> Result<Inventory, String> {
        self.inventories += 1;
        let mut inv = remote::inventory(&self.root, &[])?;
        inv.available_bytes = 80_000_000_000 + self.inventories as u64;
        Ok(inv)
    }

    fn send(&mut self, key: &str, run: &str, transfer: stage::Transfer) -> Result<u64, String> {
        self.sends += 1;
        self.manifest.clone_from(&transfer.manifest);
        let mut tar = Vec::new();
        let bytes = transfer.write(&mut tar).map_err(|e| e.to_string())?;
        remote::prepare(
            &self.root,
            tar.as_slice(),
            key,
            run,
            &transfer.manifest_sha(),
        )?;
        if self.fail {
            // The peer already published the plan: a dropped acknowledgement must not retry the transfer.
            return Err("lost prepare acknowledgement".into());
        }
        Ok(bytes)
    }

    fn clean_run(&self, key: &str, run: &str) -> Result<(), String> {
        remote::clean_run(&self.root, key, run)
    }
}

struct Fx {
    _tmp: tempfile::TempDir,
    ws: PathBuf,
    exe: PathBuf,
    base: Vec<stage::TreeFile>,
    focused: bool,
    routine: Option<crate::routine::Inputs>,
    inputs: BuildInputs,
    peer: Peer,
    manifest: Manifest,
    chunks: Vec<Vec<Spec>>,
}

impl Fx {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path().join("ws");
        let root = tmp.path().join("peer");
        for (rel, contents) in [(DATA, "old"), (SOURCE, "fn f() {}\n")] {
            let path = ws.join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, contents).unwrap();
        }
        symlink("data.txt", ws.join("crates/other/link")).unwrap();
        for args in [&["init", "-q"][..], &["add", "."]] {
            assert!(
                Command::new("git")
                    .args(args)
                    .current_dir(&ws)
                    .status()
                    .unwrap()
                    .success()
            );
        }
        let exe = crate::run::tests::fake_test(tmp.path());
        let sha = sha256_file(&exe).unwrap();
        let cwd = ws.join("crates/fx");
        let base = stage::tree(&ws, &mut HashCache::open(None), false).unwrap();
        let inputs = BuildInputs {
            scope: manifest::BuildScope {
                dirs: BTreeSet::from([cwd.canonicalize().unwrap()]),
                whole: false,
            },
            shas: BTreeMap::from([(KEY.to_owned(), Ok(sha.clone()))]),
        };
        let leo = tmp.path().join("leo");
        let ctl = tmp.path().join("leoctl");
        fs::write(&ctl, "#!/bin/sh\nprintf '%s\\n' '{\"schema\":1,\"event\":\"lease\",\"host\":\"host-a\",\"hosts\":[\"host-a\"],\"timed\":\"none\"}'\n").unwrap();
        fs::set_permissions(&ctl, fs::Permissions::from_mode(0o755)).unwrap();
        let peer = Peer {
            name: "host-a".into(),
            rank: 0,
            alias: "host-a".into(),
            root,
            record: Install {
                synced: "x".into(),
                by: "host-b".into(),
                state: tmp.path().join("state"),
                data: tmp.path().join("data"),
                files: vec![leo_paths::install::File {
                    key: LEO.into(),
                    sha256: sha,
                    size: 0,
                    mtime: 0,
                    path: leo,
                }],
            },
            has_self: true,
        };
        let names = vec!["a::one".into(), "a::two".into()];
        let manifest = Manifest {
            binaries: vec![manifest::Binary {
                key: KEY.into(),
                package: "fx".into(),
                exe: exe.clone(),
                cwd: cwd.clone(),
                env: BTreeMap::from([("CARGO_MANIFEST_DIR".into(), cwd.display().to_string())]),
                tests: names
                    .iter()
                    .map(|name: &String| manifest::Test {
                        name: name.clone(),
                        ignored: false,
                    })
                    .collect(),
            }],
            doctests: vec![],
        };
        let chunks = vec![vec![Spec {
            unit: KEY.into(),
            key: KEY.into(),
            program: exe.clone(),
            args: run::exact_args(Some(&names)),
            cwd,
            env: None,
            names,
            doc: false,
        }]];
        Self {
            _tmp: tmp,
            ws,
            exe,
            base,
            focused: false,
            routine: None,
            inputs,
            peer,
            manifest,
            chunks,
        }
    }

    fn focused_tree(&self) -> Result<Vec<stage::TreeFile>, StageError> {
        capture::before_build(
            &self.ws,
            &mut HashCache::open(None),
            "focused inventory",
            true,
        )
    }

    fn focus(&mut self) {
        self.base = self.focused_tree().unwrap();
        self.focused = true;
    }

    fn stage(
        &self,
        inv: &Inventory,
        remote: &mut LocalPeer,
        hook: &mut dyn FnMut(Point, &Path),
        notes: &mut Vec<String>,
    ) -> Result<Staged, StageError> {
        let peer = Peer {
            root: remote.root.clone(),
            ..self.peer.clone()
        };
        Staging {
            peer: &peer,
            inv,
            fixtures: &[],
            ws: &self.ws,
            manifest: &self.manifest,
            roots: std::slice::from_ref(&self.ws),
            base: &self.base,
            inputs: &self.inputs,
            routine: self.routine.as_ref(),
            focused: self.focused,
            self_sha: "unused",
        }
        .stage_with(
            &mut HashCache::open(None),
            &self.chunks,
            remote,
            hook,
            &mut |n| notes.push(n),
            FAST_RETRY,
        )
    }

    fn key_for(&self, tree: &[stage::TreeFile]) -> String {
        stage::rev_inputs(
            &[self.inputs.sha(KEY).unwrap().into()],
            &stage::tree_id(tree),
            &[],
        )
        .key()
    }

    fn captures(&self) -> PathBuf {
        self.ws.join("target/leo-check-stage")
    }
}

#[test]
fn routine_stages_the_plan_and_reverifies_every_warm_helper() {
    let mut f = Fx::new();
    f.focus();
    f.routine = Some(crate::routine::Inputs {
        cargo: "{}".into(),
        bins: "{}".into(),
        filter: "test(=a::one)".into(),
    });
    f.manifest.binaries[0].env = BTreeMap::from([
        ("LEO_CHECK_LOCK_FD".into(), "8".into()),
        ("LEO_TIMED_LOCK_FD".into(), "9".into()),
        ("LEO_LEASE".into(), "never send".into()),
    ]);
    let helpers = ["warm-test-gpu", "prepare-test-fixtures", "cargo-nextest"];
    for key in helpers {
        let exe = f._tmp.path().join(key);
        fs::write(&exe, key).unwrap();
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        f.inputs
            .shas
            .insert(key.into(), Ok(sha256_file(&exe).unwrap()));
        f.manifest.binaries.push(manifest::Binary {
            key: key.into(),
            exe: exe.clone(),
            ..f.manifest.binaries[0].clone()
        });
        let spec = Spec {
            key: key.into(),
            unit: key.into(),
            program: exe,
            ..f.chunks[0][0].clone()
        };
        f.chunks[0].push(spec);
    }
    let mut remote = LocalPeer::new(&f.peer.root);
    let inv = remote.inventory().unwrap();
    let stage =
        |inv: &Inventory, remote: &mut LocalPeer| f.stage(inv, remote, &mut |_, _| {}, &mut vec![]);
    let staged = stage(&inv, &mut remote).unwrap();
    let rev = remote.root.join("rev").join(&staged.key);
    let plan: RunPlan = serde_json::from_slice(
        &fs::read(rev.join("runs").join(staged.run_id).join("run.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(plan.routine, f.routine);
    assert_eq!(plan.chunks[0].len(), 4);
    for spec in &plan.chunks[0] {
        let env = spec.env.as_ref().unwrap();
        assert_eq!(env.len(), 2);
        assert_eq!(Path::new(&env["LEO_SOURCE_ROOT"]), rev.join("tree"));
        assert_eq!(Path::new(&env["XDG_DATA_HOME"]), rev.join("xdg"));
    }
    let bins = f.inputs.bins().unwrap().join(",");
    let inv = remote::selected_inventory(&remote.root, &[], Some(&staged.key), Some(&bins), false)
        .unwrap();
    assert_eq!(inv.bins.len(), 4);
    for key in helpers {
        let path = remote.root.join("bin").join(f.inputs.sha(key).unwrap());
        fs::write(&path, "corrupted after inventory").unwrap();
        assert!(
            matches!(stage(&inv, &mut remote), Err(e) if e.to_string().contains("not a verified input"))
        );
        fs::write(path, key).unwrap();
    }
}

#[test]
fn focused_test_reads_the_untracked_snapshot_only() {
    let mut f = Fx::new();
    let ws = &f.ws;
    fs::write(ws.join(".gitignore"), "ignored\n").unwrap();
    fs::write(ws.join("ignored"), "private").unwrap();
    fs::create_dir(ws.join("target")).unwrap();
    fs::write(ws.join("target/file"), "build output").unwrap();
    let input = ws.join("crates/fx/new input");
    fs::write(&input, b"a\0b\xff").unwrap();
    symlink("new input", ws.join("crates/fx/alias")).unwrap();
    // The fake test itself reads the new file in its staged working directory.
    let script = fs::read_to_string(&f.exe).unwrap();
    let (shell, body) = script.split_once('\n').unwrap();
    fs::write(
        &f.exe,
        format!("{shell}\nprintf 'a\\000b\\377' | cmp - alias || exit 101\n{body}"),
    )
    .unwrap();
    f.inputs
        .shas
        .insert(KEY.into(), Ok(sha256_file(&f.exe).unwrap()));
    let index = ws.join(".git/index");
    let original = fs::read(&index).unwrap();
    f.focus();
    let mut remote = LocalPeer::new(&f.peer.root);
    let inv = remote.inventory().unwrap();
    let staged = f
        .stage(
            &inv,
            &mut remote,
            &mut |point, _| {
                if matches!(point, Point::AfterCapture) {
                    fs::write(&input, "late").unwrap();
                }
            },
            &mut Vec::new(),
        )
        .unwrap();
    assert_eq!(fs::read(index).unwrap(), original);
    assert_eq!(staged.key, f.key_for(&f.base));
    let tree = remote.root.join("rev").join(&staged.key).join("tree");
    assert!(!tree.join("ignored").exists() && !tree.join("target").exists());
    assert_eq!(
        fs::read(tree.join("crates/fx/new input")).unwrap(),
        b"a\0b\xff"
    );
    assert_eq!(
        fs::read_link(tree.join("crates/fx/alias")).unwrap(),
        Path::new("new input")
    );
    let mut events = Vec::new();
    assert_eq!(
        remote::run_share(&remote.root, &staged.key, &staged.run_id, 0, &mut events),
        0
    );
    assert!(String::from_utf8(events).unwrap().contains("\"code\":0"));
}

#[test]
fn focused_key_tracks_content_mode_and_link_not_git_provenance() {
    let f = Fx::new();
    let key = || f.key_for(&f.focused_tree().unwrap());
    let mut keys = BTreeSet::from([key()]);
    let file = f.ws.join("new");
    fs::write(&file, "one").unwrap();
    assert!(keys.insert(key()));
    fs::write(&file, "two").unwrap();
    assert!(keys.insert(key()));
    fs::set_permissions(&file, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(keys.insert(key()));
    let link = f.ws.join("link");
    symlink("new", &link).unwrap();
    assert!(keys.insert(key()));
    fs::remove_file(&link).unwrap();
    symlink(DATA, &link).unwrap();
    let before = key();
    assert!(keys.insert(before.clone()));
    assert!(
        Command::new("git")
            .args(["add", "new", "link"])
            .current_dir(&f.ws)
            .status()
            .unwrap()
            .success()
    );
    assert_eq!(key(), before);
}

#[test]
fn focused_untracked_file_limit_names_the_file() {
    let f = Fx::new();
    fs::File::create(f.ws.join("oversized"))
        .unwrap()
        .set_len(16_777_217)
        .unwrap();
    let msg = f.focused_tree().unwrap_err().to_string();
    assert!(
        msg.contains("oversized") && msg.contains("16777217") && msg.contains("16777216"),
        "{msg}"
    );
}

#[test]
fn focused_untracked_total_limit_names_the_file() {
    let f = Fx::new();
    for i in 0..4 {
        fs::File::create(f.ws.join(format!("large-{i}")))
            .unwrap()
            .set_len(16_777_216)
            .unwrap();
    }
    fs::write(f.ws.join("large-4"), "x").unwrap();
    let msg = f.focused_tree().unwrap_err().to_string();
    assert!(
        msg.contains("large-4") && msg.contains("67108865") && msg.contains("67108864"),
        "{msg}"
    );
}

#[test]
fn focused_tree_rejects_escaping_links_and_unrepresentable_names() {
    let f = Fx::new();
    let link = f.ws.join("crates/unsafe");
    for target in ["/outside", "../../outside", "bad\ntarget", "bad\rtarget"] {
        symlink(target, &link).unwrap();
        assert!(
            f.focused_tree()
                .unwrap_err()
                .to_string()
                .contains("crates/unsafe")
        );
        fs::remove_file(&link).unwrap();
    }
    for name in ["bad\npath", "bad\rpath"] {
        let path = f.ws.join(name);
        fs::write(&path, "bad").unwrap();
        assert!(f.focused_tree().unwrap_err().to_string().contains("bad"));
        fs::remove_file(&path).unwrap();
    }
}

fn focused_mismatch(change: &str) {
    let mut f = Fx::new();
    let rel = "crates/fx/new-data";
    let path = f.ws.join(rel);
    if change != "add" {
        fs::write(&path, "old").unwrap();
    }
    f.focus();
    let mut remote = LocalPeer::new(&f.peer.root);
    let inv = remote.inventory().unwrap();
    let mut changed = false;
    let result = f.stage(
        &inv,
        &mut remote,
        &mut |point, src| {
            if !changed && matches!(point, Point::BeforeCapture) && (change == "add" || src == path)
            {
                changed = true;
                if change == "delete" {
                    fs::remove_file(&path).unwrap();
                } else {
                    fs::write(&path, "new").unwrap();
                }
            }
        },
        &mut Vec::new(),
    );
    assert_eq!(remote.sends, 0, "sent a revision despite {change}");
    assert!(changed && matches!(result, Err(StageError::Mismatch(msg)) if msg.contains(rel)));
}

#[test]
fn focused_unrelated_edits_stage_the_current_tree_after_a_retry() {
    let mut f = Fx::new();
    fs::create_dir(f.ws.join("docs")).unwrap();
    fs::write(f.ws.join("docs/notes.md"), "old").unwrap();
    fs::write(f.ws.join("docs/gone"), "gone").unwrap();
    f.focus();
    let old_key = f.key_for(&f.base);
    fs::write(f.ws.join(DATA), "new").unwrap();
    fs::write(f.ws.join("docs/notes.md"), "new").unwrap();
    fs::remove_file(f.ws.join("docs/gone")).unwrap();
    let mut remote = LocalPeer::new(&f.peer.root);
    let mut inv = remote.inventory().unwrap();
    inv.revs.insert(old_key.clone());
    let mut notes = Vec::new();
    let mut changed = false;
    let staged = f
        .stage(
            &inv,
            &mut remote,
            &mut |point, _| {
                if !changed && matches!(point, Point::BeforeCapture) {
                    changed = true;
                    fs::write(f.ws.join("docs/added"), "late").unwrap();
                }
            },
            &mut notes,
        )
        .unwrap();
    assert_eq!((remote.inventories, remote.sends), (2, 1));
    assert!(notes[0].contains("docs/added"), "{notes:?}");
    assert_ne!(staged.key, old_key);
    assert_eq!(staged.key, f.key_for(&f.focused_tree().unwrap()));
    let tree = remote.root.join("rev").join(staged.key).join("tree");
    assert_eq!(fs::read(tree.join(DATA)).unwrap(), b"new");
    assert_eq!(fs::read(tree.join("docs/notes.md")).unwrap(), b"new");
    assert_eq!(fs::read(tree.join("docs/added")).unwrap(), b"late");
    assert!(!tree.join("docs/gone").exists());
}

#[test]
fn focused_addition_during_capture_is_not_sent() {
    focused_mismatch("add");
}

#[test]
fn focused_deletion_during_capture_is_not_sent() {
    focused_mismatch("delete");
}

#[test]
fn focused_same_size_edit_during_capture_is_not_sent() {
    focused_mismatch("edit");
}

#[test]
fn focused_inventory_leaves_memory_to_placement() {
    let f = Fx::new();
    let mut inv = remote::inventory(&f.peer.root, &[]).unwrap();
    inv.available_bytes = FLOOR_BYTES - 1;
    let focused = Ready::Focus {
        base: &f.base,
        bins: &f.inputs.bins().unwrap(),
    };
    for ready in [focused, Ready::Explain] {
        assert!(matches!(check_inventory(&f.peer, &[], &inv, ready), Go(())));
    }
    inv.available_bytes = FLOOR_BYTES + SHARE_PEAK_BYTES - 1;
    assert!(matches!(
        check_inventory(&f.peer, &[], &inv, Ready::Long),
        Fallback(_)
    ));
    inv.available_bytes += 1;
    assert!(matches!(
        check_inventory(&f.peer, &[], &inv, Ready::Long),
        Go(())
    ));
}

#[test]
fn focused_install_checks_the_recorded_file_not_path() {
    let f = Fx::new();
    let mut hashes = HashCache::open(None);
    let record = &f.peer.record;
    let installed = &record.file(LEO).path;
    fs::copy(&f.exe, installed).unwrap();
    assert!(matches!(
        recorded_install_verdict(record, &mut hashes),
        Go(())
    ));
    fs::write(installed, "changed").unwrap();
    assert!(matches!(
        recorded_install_verdict(record, &mut hashes),
        Fallback(_)
    ));
    fs::remove_file(installed).unwrap();
    assert!(matches!(
        recorded_install_verdict(record, &mut hashes),
        Fail(_)
    ));
}

#[test]
fn focused_explain_neither_saves_hashes_nor_bootstraps() {
    let mut f = Fx::new();
    f.peer.has_self = false;
    let data = &f.peer.record.data;
    fs::create_dir(f.ws.join("tests")).unwrap();
    fs::write(f.ws.join("tests/refs.lock"), "").unwrap();
    for rel in leo_paths::TEST_FIXTURES {
        let dir = data.join(rel);
        fs::create_dir_all(&dir).unwrap();
        for name in ["config.json", "provenance.json", "tokenizer.json"] {
            fs::write(dir.join(name), name).unwrap();
        }
    }
    let cache = f.ws.join("hashes.json");
    let mut hashes = HashCache::open(Some(cache.clone()));
    // A bootstrap attempt would create a capture directory and fail locally.
    let verdict = peer_ready(
        &f.peer,
        &f.ws.join("missing"),
        "unused",
        &f.ws,
        data,
        &mut hashes,
        Ready::Explain,
    );
    assert!(!cache.exists() && !f.captures().exists());
    assert!(matches!(verdict, Fail(why) if why.contains("unknown")));
}

#[test]
fn deletion_race_recovers_before_sending_a_single_plan() {
    let f = Fx::new();
    let raced_key = f.key_for(&f.base);
    let mut remote = LocalPeer::new(&f.peer.root);
    let inv = remote.inventory().unwrap();
    let mut notes = Vec::new();
    let staged = f
        .stage(
            &inv,
            &mut remote,
            &mut |point, path| {
                if matches!(point, Point::BeforeCapture) && path.ends_with(DATA) {
                    fs::remove_file(path).unwrap();
                }
            },
            &mut notes,
        )
        .unwrap();
    assert_eq!((remote.inventories, remote.sends), (2, 1));
    assert_eq!(staged.available_bytes, 80_000_000_002);
    assert_eq!(notes.len(), 1);
    assert!(
        notes[0].contains("capture ")
            && notes[0].contains(DATA)
            && notes[0].contains("retrying with a fresh inventory"),
        "{notes:?}"
    );
    let rev = remote.root.join("rev").join(&staged.key);
    assert_ne!(staged.key, raced_key);
    assert!(!remote.root.join("rev").join(raced_key).exists());
    assert!(!rev.join("tree").join(DATA).exists());
    assert!(
        rev.join("runs")
            .join(&staged.run_id)
            .join("run.json")
            .is_file()
    );
    assert_eq!(fs::read_dir(rev.join("runs")).unwrap().count(), 1);
    let mut events = Vec::new();
    assert_eq!(
        remote::run_share(&remote.root, &staged.key, &staged.run_id, 0, &mut events),
        0
    );
    let procs: Vec<_> = String::from_utf8(events)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
        .filter(|e| e["event"] == "proc")
        .collect();
    assert_eq!(procs.len(), 1, "{procs:?}");
    assert_eq!(
        procs[0]["ran"]["records"]["Ok"].as_array().unwrap().len(),
        2,
        "{procs:?}"
    );
    assert_eq!(fs::read_dir(f.captures()).unwrap().count(), 0);
}

#[test]
fn persistent_same_size_churn_exhausts_the_budget_without_sending() {
    let f = Fx::new();
    let mut remote = LocalPeer::new(&f.peer.root);
    let inv = remote.inventory().unwrap();
    let mut edits = 0;
    let mut notes = Vec::new();
    let result = f.stage(
        &inv,
        &mut remote,
        &mut |point, path| {
            if matches!(point, Point::BeforeCapture) && path.ends_with(DATA) {
                edits += 1;
                let modified = fs::metadata(path).unwrap().modified().unwrap();
                fs::write(path, format!("{edits:03}")).unwrap();
                fs::File::open(path)
                    .unwrap()
                    .set_modified(modified)
                    .unwrap();
            }
        },
        &mut notes,
    );
    assert_eq!(
        (edits, notes.len(), remote.inventories, remote.sends),
        (3, 2, 3, 0)
    );
    let Err(e @ StageError::Raced { attempts: 3, .. }) = result else {
        panic!("expected exhaustion")
    };
    assert!(
        e.to_string()
            .contains(&format!("last: verify {}", f.ws.join(DATA).display())),
        "{e}"
    );
    for dir in [
        remote.root.join("rev"),
        remote.root.join("tmp"),
        f.captures(),
    ] {
        assert_eq!(fs::read_dir(dir).map_or(0, |entries| entries.count()), 0);
    }
}

#[test]
fn later_edits_cannot_change_captured_tree_links_or_executable() {
    let f = Fx::new();
    let mut remote = LocalPeer::new(&f.peer.root);
    let inv = remote.inventory().unwrap();
    let staged = f
        .stage(
            &inv,
            &mut remote,
            &mut |point, _| {
                if matches!(point, Point::AfterCapture) {
                    fs::write(f.ws.join(DATA), "new").unwrap();
                    fs::remove_file(f.ws.join("crates/other/link")).unwrap();
                    symlink("different.txt", f.ws.join("crates/other/link")).unwrap();
                    fs::remove_file(&f.exe).unwrap();
                }
            },
            &mut Vec::new(),
        )
        .unwrap();
    assert_eq!(staged.key, f.key_for(&f.base));
    let rev = remote.root.join("rev").join(staged.key);
    assert_eq!(
        fs::read_to_string(rev.join("tree").join(DATA)).unwrap(),
        "old"
    );
    assert_eq!(
        fs::read_link(rev.join("tree/crates/other/link")).unwrap(),
        Path::new("data.txt")
    );
    let sha = f.inputs.sha(KEY).unwrap();
    assert_eq!(
        sha256_file(&remote.root.join("bin").join(sha)).unwrap(),
        sha
    );
    assert_eq!((remote.inventories, remote.sends), (1, 1));
}

#[test]
fn send_error_does_not_retry_even_after_publish() {
    let f = Fx::new();
    let mut remote = LocalPeer::new(&f.peer.root);
    let inv = remote.inventory().unwrap();
    remote.fail = true;
    let result = f.stage(&inv, &mut remote, &mut |_, _| {}, &mut Vec::new());
    assert!(
        matches!(result, Err(StageError::Other(ref msg)) if msg == "lost prepare acknowledgement")
    );
    assert_eq!((remote.inventories, remote.sends), (1, 1));
    let runs = remote
        .root
        .join("rev")
        .join(f.key_for(&f.base))
        .join("runs");
    assert_eq!(
        fs::read_dir(runs).unwrap().count(),
        0,
        "unqueued plan still pins revision"
    );
    assert_eq!(fs::read_dir(f.captures()).unwrap().count(), 0);
}

#[test]
fn changed_build_inputs_and_rebuilt_executables_are_refused() {
    for (rel, payload) in [(Some(SOURCE), "fn g() {}"), (None, "different exe")] {
        let f = Fx::new();
        let changed = rel.map_or_else(|| f.exe.clone(), |rel| f.ws.join(rel));
        fs::write(&changed, payload).unwrap();
        let mut remote = LocalPeer::new(&f.peer.root);
        let inv = remote.inventory().unwrap();
        let result = f.stage(
            &inv,
            &mut remote,
            &mut |p, _| {
                assert!(!matches!(p, Point::BeforeCapture));
            },
            &mut Vec::new(),
        );
        assert!(
            matches!(result, Err(StageError::Mismatch(ref msg)) if msg.contains(rel.unwrap_or("fake-test")))
        );
        assert_eq!((remote.inventories, remote.sends), (1, 0));
    }
}

#[test]
fn unchanged_manifest_then_a_cache_hit_captures_nothing() {
    let f = Fx::new();
    let mut remote = LocalPeer::new(&f.peer.root);
    let inv = remote.inventory().unwrap();
    let staged = f
        .stage(&inv, &mut remote, &mut |_, _| {}, &mut Vec::new())
        .unwrap();
    let input = stage::rev_inputs(
        &[f.inputs.sha(KEY).unwrap().into()],
        &stage::tree_id(&f.base),
        &[],
    );
    let run = fs::read(
        remote
            .root
            .join("rev")
            .join(&staged.key)
            .join("runs")
            .join(&staged.run_id)
            .join("run.json"),
    )
    .unwrap();
    let live = stage::Transfer::new(
        input.text(),
        vec![(f.inputs.sha(KEY).unwrap().into(), f.exe.clone())],
        Some((f.ws.clone(), f.base.clone())),
        run,
    )
    .unwrap();
    assert_eq!(staged.key, input.key());
    assert_eq!(remote.manifest, live.manifest);
    let inv = remote.inventory().unwrap();
    let reused = f
        .stage(
            &inv,
            &mut remote,
            &mut |p, _| {
                assert!(!matches!(p, Point::BeforeCapture));
            },
            &mut Vec::new(),
        )
        .unwrap();
    assert_eq!(reused.key, staged.key);
    assert_ne!(reused.run_id, staged.run_id);
    assert_eq!((remote.inventories, remote.sends), (2, 2));
    assert!(!remote.manifest.contains(" tree/") && !remote.manifest.contains(" bin/"));
}

#[test]
fn sweeping_a_shared_workspace_preserves_both_live_captures() {
    let f = Fx::new();
    let timeout = Duration::from_secs(10);
    std::thread::scope(|scope| {
        let (ready, captured) = mpsc::channel();
        let mut releases = Vec::new();
        for i in 0..2 {
            let f = &f;
            let ready = ready.clone();
            let (release, swept) = mpsc::channel();
            releases.push(release);
            scope.spawn(move || {
                // Separate peer roots, since remote::prepare is normally a separate SSH process per send.
                let mut remote = LocalPeer::new(&f.peer.root.with_extension(i.to_string()));
                let inv = remote.inventory().unwrap();
                f.stage(
                    &inv,
                    &mut remote,
                    &mut |point, _| {
                        if matches!(point, Point::AfterCapture) {
                            ready.send(()).unwrap();
                            swept.recv_timeout(timeout).unwrap();
                        }
                    },
                    &mut Vec::new(),
                )
                .unwrap();
                assert_eq!(remote.sends, 1);
            });
        }
        drop(ready);
        for _ in 0..2 {
            captured.recv_timeout(timeout).unwrap();
        }
        let mut child = Command::new("cat").stdin(Stdio::piped()).spawn().unwrap();
        let owner = ProcId::of(child.id() as i32).unwrap();
        drop(child.stdin.take());
        assert!(child.wait().unwrap().success());
        let old = f
            .captures()
            .join(format!("{}.{}.0", owner.pid, owner.start));
        fs::create_dir(&old).unwrap();
        let third = capture::Capture::new(&f.ws).unwrap();
        assert!(!old.exists());
        assert_eq!(fs::read_dir(f.captures()).unwrap().count(), 3);
        drop(third);
        for release in releases {
            release.send(()).unwrap();
        }
    });
    assert_eq!(fs::read_dir(f.captures()).unwrap().count(), 0);
}
