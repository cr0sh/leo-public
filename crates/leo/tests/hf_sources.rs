//! The scoped holder's HF and net fill sources (`leo_shm::scoped`) on a tiny synthetic HF snapshot (one Mac, loopback,
//! about 21 MB):
//! - a fill from the snapshot and a fill over the net (fed by `send_part`) hold the same bytes, and their
//!   content_sha256 is the one the expected converted bytes hash to (what a files fill of those bytes gives);
//! - the two ranks differ only in the sliced tensor;
//! - the sender refuses a holder of another rank, a holder whose manifest names another snapshot revision is
//!   refused, and an HF fill refuses a snapshot that is not its manifest's source;
//! - a stopped sender that served nobody ends well.
//!
//! The manifests are `leo-shmd hf-manifest`'s.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use leo_shm::scoped::{ScopedSend, send_part};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

mod common;
#[path = "../../leo-shm/tests/common/mod.rs"]
mod scoped;

use scoped::{Proc, Scratch};

/// Use an empty config so the children export no observability data.
fn shmd() -> Command {
    let mut c = Command::new(common::alias("leo-shmd"));
    c.env("LEO_CONFIG", "/dev/null");
    c
}

const REV: &str = "08c8657f02291e11b6f6b63e0e16014f8e748518";
const REV2: &str = "1111111111111111111111111111111111111111";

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

/// (HF name, dtype, shape) of the fixture's tensors; plain (no `.weight`) tensors convert as a copy, and
/// `attn.attn_sink` is sliced on axis 0 per rank.
const TENSORS: [(&str, &str, &[u64]); 4] = [
    ("norm.gamma", "F32", &[1000]),
    ("layers.0.big.gamma", "BF16", &[5_000_000]),
    ("layers.0.attn.attn_sink", "F32", &[8]),
    ("mtp.0.norm.gamma", "BF16", &[16]),
];

fn nbytes(dtype: &str, shape: &[u64]) -> usize {
    shape.iter().product::<u64>() as usize * if dtype == "F32" { 4 } else { 2 }
}

/// A tensor's source bytes.
fn src_bytes(i: usize) -> Vec<u8> {
    let (_, dt, shape) = TENSORS[i];
    bytes(i as u64 * 31 + 5, nbytes(dt, shape))
}

/// An HF cache snapshot `<root>/hub/models--test--tiny/snapshots/<rev>` of the fixture, in two safetensors files
/// (symlinks to `blobs/<sha256>`).
fn snapshot(root: &Path, rev: &str) -> PathBuf {
    let repo = root.join("hub/models--test--tiny");
    let snap = repo.join("snapshots").join(rev);
    std::fs::create_dir_all(&snap).unwrap();
    std::fs::create_dir_all(repo.join("blobs")).unwrap();
    let mut wm = serde_json::Map::new();
    for (f, idx) in [
        ("model-00001-of-00002.safetensors", &[0usize, 1][..]),
        ("model-00002-of-00002.safetensors", &[2, 3][..]),
    ] {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for &i in idx {
            let (name, dt, shape) = TENSORS[i];
            let b = src_bytes(i);
            header.insert(
                name.into(),
                serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [data.len(), data.len() + b.len()]}),
            );
            data.extend(b);
            wm.insert(name.into(), Value::String(f.into()));
        }
        let h = serde_json::to_vec(&header).unwrap();
        let mut file = (h.len() as u64).to_le_bytes().to_vec();
        file.extend(h);
        file.extend(data);
        let sha = hex::encode(Sha256::digest(&file));
        std::fs::write(repo.join("blobs").join(&sha), &file).unwrap();
        std::os::unix::fs::symlink(format!("../../blobs/{sha}"), snap.join(f)).unwrap();
    }
    std::fs::write(snap.join("config.json"), "{}").unwrap();
    std::fs::write(
        snap.join("model.safetensors.index.json"),
        serde_json::json!({ "weight_map": wm }).to_string(),
    )
    .unwrap();
    snap
}

/// The layout file: the converted names, in an order that is not the HF one.
fn layout(dir: &Path) -> PathBuf {
    let mut text = String::from("# test layout\n");
    for i in [1usize, 3, 0, 2] {
        let (name, dt, shape) = TENSORS[i];
        let shape: Vec<u64> = if i == 2 {
            vec![shape[0] / 2]
        } else {
            shape.to_vec()
        };
        text += &format!(
            "language_model.{name}\t{dt}\t{}\t{}\n",
            shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(","),
            nbytes(dt, &shape)
        );
    }
    let p = dir.join("layout.tsv");
    std::fs::write(&p, text).unwrap();
    p
}

/// The content_sha256 rank `rank` of 2 must have: SHA-256 over the per-tensor SHA-256 of the converted bytes, in
/// layout order (what a files fill of those bytes gives).
fn want_content_sha(rank: usize) -> String {
    let mut cat = Vec::new();
    for i in [1usize, 3, 0, 2] {
        let b = src_bytes(i);
        let b = if i == 2 {
            b[rank * b.len() / 2..(rank + 1) * b.len() / 2].to_vec()
        } else {
            b
        };
        cat.extend(Sha256::digest(&b));
    }
    hex::encode(Sha256::digest(&cat))
}

/// `leo-shmd hf-manifest` of `snap` for `rank` of 2 into `out`.
fn manifest(snap: &Path, lay: &Path, rank: usize, out: &Path) {
    let o = shmd()
        .arg("hf-manifest")
        .arg("--hf")
        .arg(snap)
        .args(["--rank", &rank.to_string(), "--size", "2"])
        .arg("--layout")
        .arg(lay)
        .args(["--model-dir-name", "tiny"])
        .arg("--out")
        .arg(out)
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
}

/// Child mode (a no-op in a normal test run): `hold` is [`scoped::hold`]; `send` runs the in-process sender until its
/// sessions end or SIGTERM. The diagnostics go to standard error.
#[test]
fn child() {
    let Some(spec) = scoped::spec() else {
        return;
    };
    leo_obs::init("leo-shmd", None);
    if spec["mode"] == "hold" {
        scoped::hold(&spec);
    }
    let stop = scoped::stop_on_term();
    let args = ScopedSend {
        manifest: scoped::path(&spec, "manifest"),
        hf: scoped::path(&spec, "hf"),
        listen: spec["listen"].as_str().unwrap().into(),
        events: None,
    };
    std::process::exit(send_part(&args, &stop));
}

/// Stops a ready holder: it releases and exits 0.
fn release(h: &mut Proc) {
    h.term();
    let (code, err) = h.wait(Duration::from_secs(30));
    assert_eq!(code, 0, "{err}");
}

/// The in-process sender of `manifest` on a free loopback port, in a child; returns it and its address once it
/// listens.
fn send(manifest: &Path, snap: &Path) -> (Proc, String) {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let addr = format!("127.0.0.1:{port}");
    let mut p = Proc::child(&json!({
        "mode": "send", "manifest": manifest, "hf": snap, "listen": addr,
    }));
    let l = p.event("listening", Duration::from_secs(30));
    assert_eq!(l["addr"], addr.as_str());
    (p, addr)
}

/// The snapshot, its manifests and a scratch epoch, all under `dir`.
struct Fixture {
    _d: scoped::TempDir,
    dir: PathBuf,
    snap: PathBuf,
    /// The manifests of rank 0 and 1.
    m: [PathBuf; 2],
}

fn fixture() -> Fixture {
    let d = scoped::tempdir();
    let dir = d.path().canonicalize().unwrap();
    Scratch::begin(&dir);
    let snap = snapshot(&dir, REV);
    let lay = layout(&dir);
    let m = [dir.join("m0.tsv"), dir.join("m1.tsv")];
    for (r, p) in m.iter().enumerate() {
        manifest(&snap, &lay, r, p);
    }
    Fixture {
        _d: d,
        dir,
        snap,
        m,
    }
}

#[test]
fn hf_and_net_fill_the_converted_bytes() {
    let f = fixture();
    assert_ne!(want_content_sha(0), want_content_sha(1));
    let head = std::fs::read_to_string(&f.m[1]).unwrap();
    assert!(
        head.lines()
            .next()
            .unwrap()
            .contains(&format!(" hf_revision={REV} ")),
        "{head}"
    );

    // rank 1 over the net: three connections, each ends with BYE, the sender exits by itself
    let (mut s, addr) = send(&f.m[1], &f.snap);
    let mut h = Proc::hold(&f.dir, &f.m[1], json!({"from": addr}));
    let r = h.event("ready", Duration::from_secs(60));
    assert_eq!(r["content_sha256"], want_content_sha(1).as_str(), "{r}");
    assert_eq!(r["source"], "net");
    assert_eq!(r["source_from"], addr.as_str());
    assert_eq!(r["source_id"], format!("test/tiny@{REV}").as_str());
    assert!(r["fill_gbps"].as_f64().unwrap() > 0.0, "{r}");
    let done = s.event("done", Duration::from_secs(30));
    assert_eq!(
        (&done["why"], &done["sessions"], &done["byes"]),
        (&Value::from("closed"), &Value::from(3), &Value::from(3)),
        "{done}"
    );
    assert_eq!(done["tensors"], 4);
    assert_eq!(s.wait(Duration::from_secs(10)).0, 0);
    release(&mut h);

    // rank 1 from the snapshot: the same bytes
    let mut h = Proc::hold(&f.dir, &f.m[1], json!({"hf": f.snap}));
    let r = h.event("ready", Duration::from_secs(60));
    assert_eq!(r["content_sha256"], want_content_sha(1).as_str(), "{r}");
    assert_eq!(r["source"], "hf");
    release(&mut h);

    // rank 0 from the snapshot
    let mut h = Proc::hold(&f.dir, &f.m[0], json!({"hf": f.snap}));
    let r = h.event("ready", Duration::from_secs(60));
    assert_eq!(r["content_sha256"], want_content_sha(0).as_str(), "{r}");
    release(&mut h);
}

#[test]
fn mismatches_are_refused() {
    let f = fixture();
    // a holder of rank 0 against the rank-1 sender: refused at the hello, before any segment
    let (mut s, addr) = send(&f.m[1], &f.snap);
    let mut h = Proc::hold(&f.dir, &f.m[0], json!({"from": addr}));
    let (code, err) = h.wait(Duration::from_secs(30));
    assert_eq!(code, 1, "{err}");
    assert!(err.contains("the sender refused: rank 0 of 2"), "{err}");

    // the same files under another revision: the manifests differ only in their provenance
    let snap2 = snapshot(&f.dir.join("other"), REV2);
    let m2 = f.dir.join("m1-rev2.tsv");
    manifest(&snap2, &f.dir.join("layout.tsv"), 1, &m2);
    let mut h = Proc::hold(&f.dir, &m2, json!({"from": addr}));
    let (code, err) = h.wait(Duration::from_secs(30));
    assert_eq!(code, 1, "{err}");
    assert!(
        err.contains("the sender refused: the holder's manifest is not the sender's source")
            && err.contains(REV2),
        "{err}"
    );
    let mut h = Proc::hold(&f.dir, &m2, json!({"hf": f.snap}));
    let (code, err) = h.wait(Duration::from_secs(30));
    assert_eq!(code, 1, "{err}");
    assert!(err.contains("is not the manifest's source"), "{err}");

    // refusals are not sessions: the sender still serves until it is stopped
    s.term();
    let done = s.event("done", Duration::from_secs(10));
    assert_eq!(
        (&done["why"], &done["sessions"]),
        (&Value::from("stopped"), &Value::from(0)),
        "{done}"
    );
    assert_eq!(s.wait(Duration::from_secs(10)).0, 0);

    // a files-mode manifest (no provenance) cannot be converted into
    let repack = f.dir.join("files.tsv");
    let text = std::fs::read_to_string(&f.m[1]).unwrap();
    let (head, rows) = text.split_once('\n').unwrap();
    let head: Vec<&str> = head
        .split(' ')
        .filter(|w| !w.starts_with("hf_") && !w.starts_with("leo_conversion="))
        .collect();
    std::fs::write(&repack, format!("{}\n{rows}", head.join(" "))).unwrap();
    let mut h = Proc::hold(&f.dir, &repack, json!({"hf": f.snap}));
    let (code, err) = h.wait(Duration::from_secs(30));
    assert_eq!(code, 1, "{err}");
    assert!(err.contains("records no HF provenance"), "{err}");
}
