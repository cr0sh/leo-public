//! ShmWeights and FileWeights against a scoped segment holder (`leo_shm::scoped`) on a small synthetic tp2 shard (one
//! Mac, about 10 MB):
//! - every tensor served from the segment is bitwise equal to the file load and to the file's bytes, without a
//!   copy, and both sources report the segment's layout hash;
//! - a tp2-dspark segment serves tp2 (tensors found by name);
//! - a mismatched manifest and a tensor the segment does not have are refused;
//! - a segment's provenance (HF repo, commit, LFS sha256s, conversion version) is checked against the model dir's
//!   provenance.json: a match attaches, another commit, another file sha or a legacy segment is refused;
//! - holder kill -9 (EOF) and TTL (BYE) end an attached process with exit 3;
//! - `open_leased` refuses a segment that was never held, is draining or whose holder died.
//!
//! This test process never starts the watcher; exits are tested in child processes. Holders and clients are this
//! binary re-run as `child`, the holders in a scratch lease epoch each. The layout and content goldens were captured on
//! 2026-12-03 from this synthetic set, where Leo's holder and the reference runtime's (an independent implementation of
//! segment format v1, `KSHMW01`) agreed.

use std::collections::{BTreeMap, HashMap};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::Duration;

use leo_lock::{LeaseFd, ReleaseOutcome, SegmentRoots, request_release};
use leo_mlx::{Array, Dtype, ops};
use leo_shm::format::Manifest;
use leo_shm::repack;
use leo_shm::scoped::{KeySource, segment_key};
use leo_weights::{FileWeights, Refused, SegmentLease, ShmWeights, WeightSource, open_leased};
use serde_json::{Value, json};

#[path = "../../leo-shm/tests/common/mod.rs"]
mod scoped;

use scoped::{KEY, Proc, Scratch};

/// The tp2 segment's `layout_sha256` and `content_sha256`.
const GOLDEN_TP2: (&str, &str) = (
    "283b2d2c11859955e2f2f8d0f9be5745ba7943be1a8a2444e437f5ab65f9a36a",
    "f34da8e8c88abd92915fb3411989e182f1d7122aef8b7db0508a48e53aef7e2a",
);
/// The tp2-dspark segment's `layout_sha256` and `content_sha256`.
const GOLDEN_DSPARK: (&str, &str) = (
    "78dde774bc33333849acfe8d4572d9b7d72b70a043f1ac0e813158e62c545cc3",
    "35e3c5d08efa68e23809cd331ccde69299517de3a757fc7d2595b60641f54c57",
);

/// Deterministic bytes (xorshift).
fn bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect()
}

/// (name, dtype, shape) of a synthetic tensor.
type Spec = (&'static str, &'static str, &'static [u64]);

/// Writes safetensors files of `specs` into `dir` and an index naming them plus `extra` (name, file) entries.
fn write_files(dir: &Path, specs: &[(&str, &[Spec])], extra: &[(&str, &str)]) {
    let size = |dt: &str| match dt {
        "U8" | "F8_E4M3" => 1,
        "BF16" => 2,
        _ => 4,
    };
    let mut wm = serde_json::Map::new();
    for (k, (file, tensors)) in specs.iter().enumerate() {
        // keys in sorted order whatever serde_json's features (the workspace enables `preserve_order`): repack
        // orders tensors that share a data offset (`z.empty`, zero bytes) by their order in the header
        let mut header = BTreeMap::new();
        header.insert(
            "__metadata__".into(),
            serde_json::json!({"omlx_tensor_rank": "0", "omlx_tensor_size": "2"}),
        );
        let mut data = Vec::new();
        for (i, (name, dt, shape)) in tensors.iter().enumerate() {
            let nb = shape.iter().product::<u64>() as usize * size(dt);
            header.insert(
                name.to_string(),
                serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [data.len(), data.len() + nb]}),
            );
            data.extend(bytes((k * 10 + i) as u64 + 1, nb));
            wm.insert(name.to_string(), Value::String(file.to_string()));
        }
        let h = serde_json::to_vec(&header).unwrap();
        let mut b = (h.len() as u64).to_le_bytes().to_vec();
        b.extend(h);
        b.extend(data);
        std::fs::write(dir.join(file), b).unwrap();
    }
    for (name, file) in extra {
        wm.insert(name.to_string(), Value::String(file.to_string()));
    }
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::json!({"weight_map": wm}).to_string(),
    )
    .unwrap();
}

const MODEL: [(&str, &[Spec]); 2] = [
    (
        "model-00001-of-00002.safetensors",
        &[
            ("a.weight", "BF16", &[3, 5]),
            // larger than the holder's 8 MiB bounce buffer
            ("b.weight", "U8", &[9 << 20]),
            ("c.weight", "F8_E4M3", &[7, 3]),
            ("s.scale", "F32", &[]),
        ],
    ),
    (
        "model-00002-of-00002.safetensors",
        &[
            ("d.weight", "F32", &[100, 33]),
            ("z.empty", "U8", &[0]),
            ("e.idx", "U32", &[16384]),
        ],
    ),
];
const DSPARK: (&str, &[Spec]) = ("dspark-00001.safetensors", &[("f.weight", "BF16", &[4, 4])]);
const ENGRAM: (&str, &str) = ("engram.table", "engram/engram-00001.safetensors");

/// `tp2` (two model-* files and an engram entry) and `tp2-dspark` (the model-* files as symlinks into tp2, a
/// dspark file), with each dir's planned manifest: (tempdir, tp2, tp2-dspark, tp2 manifest, tp2-dspark manifest).
struct Set {
    _d: tempfile::TempDir,
    root: PathBuf,
    tp2: PathBuf,
    dspark: PathBuf,
    m_tp2: PathBuf,
    m_dspark: PathBuf,
}

fn set() -> Set {
    let d = tempfile::tempdir().unwrap();
    let root = std::fs::canonicalize(d.path()).unwrap();
    let tp2 = root.join("tp2");
    let dspark = root.join("tp2-dspark");
    std::fs::create_dir(&tp2).unwrap();
    std::fs::create_dir(&dspark).unwrap();
    write_files(&tp2, &MODEL, &[ENGRAM]);
    write_files(&dspark, &[DSPARK], &[ENGRAM]);
    // the dspark dir's index names the model files too, which are symlinks into tp2
    let idx = dspark.join("model.safetensors.index.json");
    let mut v: Value = serde_json::from_slice(&std::fs::read(&idx).unwrap()).unwrap();
    for (file, tensors) in MODEL {
        std::os::unix::fs::symlink(tp2.join(file), dspark.join(file)).unwrap();
        for (name, _, _) in tensors {
            v["weight_map"][name] = Value::String(file.into());
        }
    }
    std::fs::write(&idx, v.to_string()).unwrap();
    let (m_tp2, m_dspark) = (root.join("tp2.tsv"), root.join("tp2-dspark.tsv"));
    std::fs::write(&m_tp2, repack::plan(&tp2).unwrap().text).unwrap();
    std::fs::write(&m_dspark, repack::plan(&dspark).unwrap().text).unwrap();
    Set {
        _d: d,
        root,
        tp2,
        dspark,
        m_tp2,
        m_dspark,
    }
}

/// A held segment in a scratch epoch of its own, and this process's attach lease on it.
struct Seg {
    h: Proc,
    roots: SegmentRoots,
    generation: String,
    users: LeaseFd,
    dir: scoped::TempDir,
}

impl Seg {
    fn attach(&self, manifest: &Path, model_dir: &Path) -> anyhow::Result<ShmWeights> {
        ShmWeights::attach_leased(
            &self.roots,
            &self.generation,
            self.users.as_raw_fd(),
            manifest,
            model_dir,
        )
    }

    /// The `child` that attaches to serve `model_dir` and lives until the holder ends it, once it is attached.
    fn attached_child(&self, manifest: &Path, model_dir: &Path) -> Proc {
        let mut c = Proc::child(&json!({
            "mode": "attach", "root": self.dir.path(), "generation": self.generation,
            "manifest": manifest, "model_dir": model_dir,
        }));
        c.event("attached", Duration::from_secs(8));
        c
    }
}

/// A holder of `manifest` in a child, and its ready event. Without a TTL of the test's it ends by SIGKILL.
fn hold(manifest: &Path, ttl: &str, key: &str) -> (Seg, Value) {
    let dir = scoped::tempdir();
    let roots = Scratch::begin(dir.path()).segment();
    let mut h = Proc::hold(dir.path(), manifest, json!({"ttl": ttl, "key": key}));
    let ready = h.event("ready", Duration::from_secs(30));
    let seg = Seg {
        h,
        generation: ready["generation"].as_str().unwrap().into(),
        users: scoped::users(&roots),
        roots,
        dir,
    };
    (seg, ready)
}

/// Child mode (a no-op in a normal test run): `hold` is [`scoped::hold`]; `attach` attaches, starts the watcher and
/// waits (bounded) for it to end the process.
#[test]
fn child() {
    let Some(spec) = scoped::spec() else {
        return;
    };
    if spec["mode"] == "hold" {
        scoped::hold(&spec);
    }
    let roots = Scratch::open(&scoped::path(&spec, "root")).segment();
    let users = scoped::users(&roots);
    let w = ShmWeights::attach_leased(
        &roots,
        spec["generation"].as_str().unwrap(),
        users.as_raw_fd(),
        &scoped::path(&spec, "manifest"),
        &scoped::path(&spec, "model_dir"),
    )
    .unwrap();
    w.client().exit_on_bye();
    println!("{}", json!({"event": "attached"}));
    std::thread::sleep(Duration::from_secs(60));
    panic!("still alive after 60 s");
}

/// The array's bytes (row-major).
fn array_bytes(a: &Array) -> Vec<u8> {
    let n: i32 = a.shape().iter().product();
    if n == 0 {
        return Vec::new();
    }
    let flat = ops::reshape(a, &[n]).unwrap();
    ops::view(&flat, Dtype::U8).unwrap().to_vec::<u8>().unwrap()
}

/// name -> (source file, file offset, bytes) from a manifest.
fn rows(manifest: &Path) -> HashMap<String, (PathBuf, usize, usize)> {
    let m = Manifest::parse(&std::fs::read(manifest).unwrap()).unwrap();
    m.tensors
        .into_iter()
        .map(|t| (t.name, (t.src, t.src_offset as usize, t.nbytes as usize)))
        .collect()
}

/// Every tensor of `names`: shm and file agree on dtype, shape and bytes, which are the file's bytes; the shm
/// array is the segment's memory (no copy).
fn assert_bitwise(shm: &ShmWeights, files: &FileWeights, names: &[&str], manifest: &Path) {
    let rows = rows(manifest);
    for &name in names {
        let (s, f) = (shm.get(name).unwrap(), files.get(name).unwrap());
        assert_eq!((s.dtype(), s.shape()), (f.dtype(), f.shape()), "{name}");
        let (src, at, nb) = &rows[name];
        let raw = std::fs::read(src).unwrap();
        let want = &raw[*at..at + nb];
        assert_eq!(array_bytes(&s), want, "{name}: shm bytes");
        assert_eq!(array_bytes(&f), want, "{name}: file bytes");
        if *nb > 0 {
            let t = shm.client().tensor(name).unwrap();
            assert_eq!(s.data_ptr().unwrap(), t.ptr, "{name}: copied");
        }
    }
    // the Engram tables are never weights of either source
    let e = format!("{:#}", shm.get(ENGRAM.0).unwrap_err());
    assert!(e.contains("engram.table is not in the segment"), "{e}");
    let e = format!("{:#}", files.get(ENGRAM.0).unwrap_err());
    assert!(e.contains("not a weight"), "{e}");
}

fn names(specs: &[(&str, &[Spec])]) -> Vec<&'static str> {
    specs
        .iter()
        .flat_map(|(_, ts)| ts.iter().map(|t| t.0))
        .collect()
}

#[test]
fn shm_bitwise_equals_file_load() {
    let _g = leo_mlx::test::gpu_lock();
    let s = set();
    let (seg, ready) = hold(&s.m_tp2, "600", KEY);
    assert_eq!(ready["layout_sha256"], GOLDEN_TP2.0);
    assert_eq!(ready["content_sha256"], GOLDEN_TP2.1);
    let shm = seg.attach(&s.m_tp2, &s.tp2).unwrap();
    let files = FileWeights::open(&s.tp2).unwrap();
    assert_bitwise(&shm, &files, &names(&MODEL), &s.m_tp2);
    let plan = repack::plan(&s.tp2).unwrap().layout_sha;
    assert_eq!(shm.layout_sha(), plan);
    assert_eq!(files.layout_sha(), plan);
    // the segment lists its own names (the model load checks them); files leave that to the dir's index
    let m = Manifest::parse(&std::fs::read(&s.m_tp2).unwrap()).unwrap();
    let want: Vec<String> = m.tensors.into_iter().map(|t| t.name).collect();
    assert_eq!(shm.names(), Some(want));
    assert_eq!(files.names(), None);
    assert_eq!(ready["layout_sha256"], hex::encode(plan).as_str());
}

#[test]
fn dspark_segment_serves_tp2() {
    let _g = leo_mlx::test::gpu_lock();
    let s = set();
    let (seg, ready) = hold(&s.m_dspark, "600", KEY);
    assert_eq!(ready["layout_sha256"], GOLDEN_DSPARK.0);
    assert_eq!(ready["content_sha256"], GOLDEN_DSPARK.1);
    let shm = seg.attach(&s.m_dspark, &s.tp2).unwrap();
    let files = FileWeights::open(&s.tp2).unwrap();
    assert_bitwise(&shm, &files, &names(&MODEL), &s.m_dspark);
    // the segment's layout is tp2-dspark's, not tp2's
    assert_eq!(
        shm.layout_sha(),
        repack::plan(&s.dspark).unwrap().layout_sha
    );
    assert_ne!(shm.layout_sha(), files.layout_sha());
    // and through the dspark dir: its own file too
    let shm = seg.attach(&s.m_dspark, &s.dspark).unwrap();
    let files = FileWeights::open(&s.dspark).unwrap();
    let mut all = names(&MODEL);
    all.extend(names(&[DSPARK]));
    assert_bitwise(&shm, &files, &all, &s.m_dspark);
    assert_eq!(shm.layout_sha(), files.layout_sha());
}

#[test]
fn mismatched_manifest_refused() {
    let s = set();
    let (seg, _) = hold(&s.m_dspark, "600", KEY);
    // a one-line Refused naming the cause, the segment (model dir, holder's pid) and the fix
    let refused = |e: anyhow::Error, cause: &str| {
        assert!(e.downcast_ref::<Refused>().is_some(), "not Refused: {e:#}");
        assert_eq!(leo_weights::EXIT_REFUSED, 7);
        let m = format!("{e}");
        assert!(!m.contains('\n') && m.starts_with("refused: "), "{m}");
        let pid = format!("holder pid {}", seg.h.child.id());
        for want in [
            cause,
            "segment model_dir tp2-dspark,",
            &pid,
            "fix: leoctl hold --replace",
        ] {
            assert!(m.contains(want), "{want:?} missing in {m}");
        }
    };
    let err = |r: anyhow::Result<ShmWeights>| r.err().expect("attach succeeded");
    let sha = |p: &Path| hex::encode(Manifest::parse(&std::fs::read(p).unwrap()).unwrap().sha);

    // another dir's manifest, and the right one with a byte appended
    let seg_sha = format!("segment manifest_sha256 {}", sha(&s.m_dspark));
    let e = err(seg.attach(&s.m_tp2, &s.tp2));
    let cause = format!(
        "manifest file {} sha256 {}, {seg_sha}",
        s.m_tp2.display(),
        sha(&s.m_tp2)
    );
    refused(e, &cause);
    let longer = s.root.join("longer.tsv");
    let mut text = std::fs::read(&s.m_dspark).unwrap();
    text.push(b'\n');
    std::fs::write(&longer, text).unwrap();
    let e = err(seg.attach(&longer, &s.dspark));
    let cause = format!(
        "manifest file {} sha256 {}, {seg_sha}",
        longer.display(),
        sha(&longer)
    );
    refused(e, &cause);

    // a tensor the segment does not have
    let shm = seg.attach(&s.m_dspark, &s.dspark).unwrap();
    refused(
        shm.get("nope.weight").unwrap_err(),
        "nope.weight is not in the segment",
    );
    // a tensor of the segment the model dir does not have (tp2 has no draft)
    let shm = seg.attach(&s.m_dspark, &s.tp2).unwrap();
    refused(
        shm.get(DSPARK.1[0].0).unwrap_err(),
        &format!("f.weight is not in the segment for {}", s.tp2.display()),
    );

    // legacy (file-mode) segments serve only the model dir whose files they hold: another dir with the same name
    // (copies, not links) is refused, naming the first tensor and both files
    let other = s.root.join("elsewhere/tp2-dspark");
    std::fs::create_dir_all(&other).unwrap();
    for f in [
        "model.safetensors.index.json",
        MODEL[0].0,
        MODEL[1].0,
        DSPARK.0,
    ] {
        std::fs::copy(s.dspark.join(f), other.join(f)).unwrap();
    }
    let cause = format!(
        "a.weight: {} has it in {}, the segment's source is {}",
        other.display(),
        other.join(MODEL[0].0).display(),
        s.tp2.join(MODEL[0].0).display()
    );
    refused(err(seg.attach(&s.m_dspark, &other)), &cause);

    // a source rewritten after the fill (another shape in its header) is refused at attach
    write_files(
        &s.dspark,
        &[("dspark-00001.safetensors", &[("f.weight", "BF16", &[2, 8])])],
        &[],
    );
    let e = err(seg.attach(&s.m_dspark, &s.dspark));
    let f = s.dspark.join(DSPARK.0);
    refused(
        e,
        &format!(
            "f.weight: the file {} has BF16 [2,8] (32 B) at offset ",
            f.display()
        ),
    );
    let e = err(seg.attach(&s.m_dspark, &s.dspark));
    assert!(
        format!("{e}").contains(", the segment BF16 [4,4] (32 B) at offset "),
        "{e}"
    );
    // tp2 does not read the draft file: still served
    seg.attach(&s.m_dspark, &s.tp2).unwrap();
}

const REPO: &str = "deepseek-ai/DeepSeek-V4.1-Flash-1017";
const REV: &str = "08c8657f02291e11b6f6b63e0e16014f8e748518";

/// A metadata dir `root/<name>` whose provenance.json names `REPO`@`rev`, this build's conversion and `files`.
fn meta_dir(root: &Path, name: &str, rev: &str, files: &[(&str, String)]) -> PathBuf {
    let d = root.join(name);
    std::fs::create_dir(&d).unwrap();
    let files: serde_json::Map<String, Value> = files
        .iter()
        .map(|(f, s)| (f.to_string(), Value::String(s.clone())))
        .collect();
    std::fs::write(
        d.join("provenance.json"),
        serde_json::json!({
            "hf_repo": REPO,
            "hf_revision": rev,
            "leo_conversion": leo_shm::hf::CONVERSION_VERSION,
            "files": files,
        })
        .to_string(),
    )
    .unwrap();
    d
}

#[test]
fn provenance_checked_on_attach() {
    let _g = leo_mlx::test::gpu_lock();
    let s = set();
    let (fa, fb) = (MODEL[0].0, MODEL[1].0);
    let (sa, sb, sx) = ("a".repeat(64), "b".repeat(64), "f".repeat(64));
    // the tp2 manifest with provenance at the end of its header line (the rows and their layout hash unchanged)
    let text = std::fs::read_to_string(&s.m_tp2).unwrap();
    let (head, body) = text.split_once('\n').unwrap();
    let hf = s.root.join("hf.tsv");
    std::fs::write(
        &hf,
        format!(
            "{head} hf_repo={REPO} hf_revision={REV} leo_conversion={} hf_files={fa}:{sa},{fb}:{sb}\n{body}",
            leo_shm::hf::CONVERSION_VERSION
        ),
    )
    .unwrap();
    let (seg, _) = hold(&hf, "600", KEY);
    let refused = |r: anyhow::Result<ShmWeights>, cause: &str| {
        let e = r.err().expect("attach succeeded");
        assert!(e.downcast_ref::<Refused>().is_some(), "not Refused: {e:#}");
        let m = format!("{e}");
        assert!(!m.contains('\n') && m.starts_with("refused: "), "{m}");
        for want in [
            cause,
            "segment model_dir tp2,",
            &format!("holder pid {}", seg.h.child.id()),
            "fix: leoctl hold --replace",
        ] {
            assert!(m.contains(want), "{want:?} missing in {m}");
        }
    };

    // the expected checkpoint (the snapshot also has files the segment did not use): attached, served by name
    let ok = meta_dir(
        &s.root,
        "flash",
        REV,
        &[
            (fa, sa.clone()),
            (fb, sb.clone()),
            ("config.json", sx.clone()),
        ],
    );
    let shm = seg.attach(&hf, &ok).unwrap();
    let files = FileWeights::open(&s.tp2).unwrap();
    assert_bitwise(&shm, &files, &names(&MODEL), &hf);

    // another commit
    let other = "1111111111111111111111111111111111111111";
    let d = meta_dir(
        &s.root,
        "other-rev",
        other,
        &[(fa, sa.clone()), (fb, sb.clone())],
    );
    let meta = d.join("provenance.json");
    refused(
        seg.attach(&hf, &d),
        &format!("segment hf_revision {REV}, {} {other}", meta.display()),
    );
    // another LFS sha256 for one file
    let d = meta_dir(
        &s.root,
        "other-sha",
        REV,
        &[(fa, sa.clone()), (fb, sx.clone())],
    );
    let meta = d.join("provenance.json");
    refused(
        seg.attach(&hf, &d),
        &format!(
            "segment source {fb} lfs sha256 {sb}, {} {sx}",
            meta.display()
        ),
    );
    // an HF segment for a model dir without provenance (files): refused, not served silently
    refused(
        seg.attach(&hf, &s.tp2),
        &format!(
            "segment converted from hf {REPO}@{REV}, {} has no provenance.json",
            s.tp2.display()
        ),
    );
    // a malformed provenance.json (cut short, or a sha256 that is not one) is refused, naming the file's fix
    for (dir, text) in [
        ("cut", "{\"hf_repo\": ".to_string()),
        (
            "bad-sha",
            serde_json::json!({"hf_repo": REPO, "hf_revision": REV, "leo_conversion": 1, "files": {(fa): "xyz"}})
                .to_string(),
        ),
    ] {
        let d = s.root.join(dir);
        std::fs::create_dir(&d).unwrap();
        std::fs::write(d.join("provenance.json"), text).unwrap();
        let e = seg.attach(&hf, &d).err().expect("attached");
        let r = e
            .downcast_ref::<Refused>()
            .unwrap_or_else(|| panic!("not Refused: {e:#}"));
        for want in [
            format!("provenance of {} unreadable: ", d.display()),
            format!("fix: rewrite {}/provenance.json", d.display()),
        ] {
            assert!(r.0.contains(&want), "{want:?} missing in {}", r.0);
        }
        assert!(!r.0.contains('\n'), "{}", r.0);
    }

    // a legacy file-mode segment (no provenance): served to a model dir with files, refused for a metadata dir
    let (seg, _) = hold(&s.m_tp2, "600", KEY);
    seg.attach(&s.m_tp2, &s.tp2).unwrap();
    let e = seg.attach(&s.m_tp2, &ok).err().expect("attached");
    let m = format!("{e}");
    for want in [
        format!(
            "segment has no provenance (a file-mode segment), {} names hf {REPO}@{REV}",
            ok.join("provenance.json").display()
        ),
        format!("holder pid {}", seg.h.child.id()),
    ] {
        assert!(m.contains(&want), "{want:?} missing in {m}");
    }
    assert!(e.downcast_ref::<Refused>().is_some(), "not Refused: {e:#}");

    // a manifest whose provenance is malformed (a revision that is not a commit): the holder refuses to fill it, so
    // no segment carries one
    let bad = s.root.join("bad.tsv");
    std::fs::write(
        &bad,
        format!(
            "{head} hf_repo={REPO} hf_revision=main leo_conversion={} hf_files={fa}:{sa},{fb}:{sb}\n{body}",
            leo_shm::hf::CONVERSION_VERSION
        ),
    )
    .unwrap();
    let dir = scoped::tempdir();
    Scratch::begin(dir.path());
    let mut h = Proc::hold(dir.path(), &bad, json!({}));
    assert_eq!(
        h.event("released", Duration::from_secs(30))["reason"],
        "error"
    );
    assert_eq!(h.wait(Duration::from_secs(10)).0, 1);
}

#[test]
fn holder_kill9_client_exits_3() {
    let s = set();
    let (mut seg, _) = hold(&s.m_tp2, "600", KEY);
    let mut c = seg.attached_child(&s.m_tp2, &s.tp2);
    seg.h.child.kill().unwrap();
    let (code, err) = c.wait(Duration::from_secs(10));
    assert_eq!(code, 3, "{err}");
    assert!(
        err.contains(r#""event":"leo_shm_exit","reason":"eof""#),
        "{err}"
    );
}

#[test]
fn holder_ttl_bye_client_exits_3() {
    // Same real expiry, BYE and watcher exit as the ten-second long test.
    ttl_bye("2");
}

#[test]
#[ignore = "check-long: ten-second holder TTL before BYE"]
fn holder_ttl_bye_client_exits_3_long() {
    ttl_bye("10");
}

fn ttl_bye(ttl: &str) {
    let s = set();
    let (seg, _) = hold(&s.m_tp2, ttl, KEY);
    let mut c = seg.attached_child(&s.m_tp2, &s.tp2);
    // the drain waits for every user: this process is none
    let Seg { mut h, users, .. } = seg;
    drop(users);
    let (code, err) = c.wait(Duration::from_secs(20));
    assert_eq!(code, 3, "{err}");
    assert!(err.contains(r#""reason":"bye""#), "{err}");
    h.event("released", Duration::from_secs(20));
    let (code, err) = h.wait(Duration::from_secs(10));
    assert_eq!(code, 0, "holder: {err}");
}

/// The states in which `open_leased` cannot attach (attaching, another generation and another model dir: `leased.rs`).
#[test]
fn open_leased_needs_a_live_segment() {
    let s = set();
    let layout = hex::encode(repack::plan(&s.tp2).unwrap().layout_sha);
    let key = segment_key(KeySource::Files {
        layout_sha: &layout,
    })
    .unwrap();
    let open = |seg: &Seg| {
        let lease = SegmentLease {
            generation: seg.generation.clone(),
            roots: seg.roots.clone(),
            users_fd: seg.users.as_raw_fd(),
            manifest: s.m_tp2.clone(),
        };
        open_leased(&s.tp2, &lease).err().expect("opened")
    };
    let refused = |e: anyhow::Error| {
        let r = e.downcast_ref::<Refused>().expect("not Refused");
        assert!(
            r.0.contains("no segment is advertised on this host; fix: leoctl hold"),
            "{}",
            r.0
        );
    };

    // released, its holder waiting for this process's users lock
    let (mut seg, _) = hold(&s.m_tp2, "600", &key);
    assert_eq!(
        request_release(&seg.roots, &seg.generation).unwrap(),
        ReleaseOutcome::Requested
    );
    seg.h.event("release_start", Duration::from_secs(10));
    refused(open(&seg));

    // held by nobody: the holder died, its advertisement stays (not a refusal: the weights may be right)
    let (mut seg, _) = hold(&s.m_tp2, "600", &key);
    seg.h.child.kill().unwrap();
    seg.h.child.wait().unwrap();
    let e = open(&seg);
    assert!(e.downcast_ref::<Refused>().is_none(), "Refused: {e:#}");
    assert!(
        format!("{e:#}").contains("attach to the segment holder at"),
        "{e:#}"
    );

    // never held in this epoch
    let dir = scoped::tempdir();
    seg.roots = Scratch::begin(dir.path()).segment();
    refused(open(&seg));
}
