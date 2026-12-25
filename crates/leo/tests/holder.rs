//! `leo-shmd repack` and a scoped holder (`leo_shm::scoped`) on a small synthetic safetensors set (one Mac, a few MB):
//! - `leo-shmd repack` writes the recorded manifest (`GOLDEN_*`);
//! - Leo's client (`leo_shm::client`, in a child process) attaches to the segment, and every tensor's bytes equal the
//!   source file's; the segment hashes like the source files;
//! - TTL and SIGTERM send BYE (the client exits 3), the holder exits 0, the name and socket are gone;
//! - the segment is locked (mlock) before it turns ready and is unlocked by the release;
//! - the min-free check, the fill-floor watchdog and bad arguments are refused with exit 1, nothing advertised.
//!
//! The goldens were captured on 2026-12-03 from the synthetic set below, by `leo-shmd repack` and by the reference
//! runtime's segment tools (an independent implementation of the same segment format v1, `KSHMW01`), which agreed
//! byte for byte on the manifest and on the held segment's layout and content hashes. Paths in the manifest are
//! made relative to the shard dir before hashing (the shard lives in a temp dir).

use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use leo_lock::{ReleaseOutcome, SegmentRoots, read_advert, request_release};
use leo_shm::client::{Client, EXIT_HOLDER_GONE};
use leo_shm::format::Manifest;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

mod common;
#[path = "../../leo-shm/tests/common/mod.rs"]
mod scoped;

use scoped::{Proc, Scratch};

/// sha256 of `synthetic_shard`'s manifest with the shard dir's prefix removed from its source paths.
const GOLDEN_MANIFEST: &str = "40e56ce0b9ba59d059f7836e210eb40bddd78c5c6c8c30f4f0e074c7861e6750";
/// Its `layout_sha256` (header line, the segment header, the ready event).
const GOLDEN_LAYOUT: &str = "52c156cbe5d7b2a7a6a9f7d5968a6bd72c0e16675e7be0171e91ca1e738ab75a";
/// The content hash of its tensors (`source_content_sha`, the ready event's `content_sha256`).
const GOLDEN_CONTENT: &str = "78f5bb1f892238fe5bc28daa59b07c9c0a7acee5ceebb9b9eddaedbf8f6dce5f";
/// The segment's size (header page plus the padded data).
const GOLDEN_TOTAL_BYTES: u64 = 9584640;

/// Use an empty config so the children export no observability data.
fn shmd() -> Command {
    let mut c = Command::new(common::alias("leo-shmd"));
    c.env("LEO_CONFIG", "/dev/null");
    c
}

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
/// A tp2-like shard: two model-* files and a dspark file, unaligned tensor offsets, one tensor larger than the
/// holder's 8 MiB bounce buffer, an engram entry the manifest must skip. About 10 MB.
fn synthetic_shard(dir: &Path) -> PathBuf {
    let shard = dir.join("tp2");
    std::fs::create_dir_all(&shard).unwrap();
    let files: [(&str, &[Spec]); 3] = [
        (
            "model-00001-of-00002.safetensors",
            &[
                ("a.weight", "BF16", &[3, 5]),
                ("b.weight", "U8", &[9 << 20]),
                ("c.scales", "U8", &[7]),
            ],
        ),
        (
            "model-00002-of-00002.safetensors",
            &[("d.weight", "F32", &[100, 33]), ("e.bias", "BF16", &[1])],
        ),
        ("dspark-00001.safetensors", &[("f.weight", "U32", &[16384])]),
    ];
    let size = |dt: &str| match dt {
        "U8" => 1,
        "BF16" => 2,
        _ => 4,
    };
    let mut wm = serde_json::Map::new();
    for (k, (file, tensors)) in files.iter().enumerate() {
        let mut header = serde_json::Map::new();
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
        std::fs::write(shard.join(file), b).unwrap();
    }
    wm.insert(
        "engram.table".into(),
        Value::String("engram/engram-00001.safetensors".into()),
    );
    std::fs::write(
        shard.join("model.safetensors.index.json"),
        serde_json::json!({"weight_map": wm}).to_string(),
    )
    .unwrap();
    shard
}

/// `leo-shmd repack` of a fresh synthetic shard: (tempdir, manifest path).
fn manifest() -> (scoped::TempDir, PathBuf) {
    let d = scoped::tempdir();
    let shard = synthetic_shard(d.path());
    let out = d.path().join("m.tsv");
    let st = shmd()
        .arg("repack")
        .arg("--shard")
        .arg(&shard)
        .arg("--out")
        .arg(&out)
        .status()
        .unwrap();
    assert!(st.success(), "leo-shmd repack failed");
    (d, out)
}

/// The content hash of the SOURCE bytes a manifest names: sha256 over the concatenated sha256 of each tensor's bytes,
/// in manifest order (the segment's `content_sha256`).
fn source_content_sha(manifest: &Path) -> String {
    let m = Manifest::parse(&std::fs::read(manifest).unwrap()).unwrap();
    content_sha(m.tensors.iter().map(|t| {
        let b = std::fs::read(&t.src).unwrap();
        let at = t.src_offset as usize;
        b[at..at + t.nbytes as usize].to_vec()
    }))
}

fn content_sha(tensors: impl Iterator<Item = Vec<u8>>) -> String {
    let mut cat = Vec::new();
    for b in tensors {
        cat.extend_from_slice(&Sha256::digest(&b));
    }
    hex::encode(Sha256::digest(&cat))
}

/// The holder's ready event, after checking that its shm name is already unlinked.
fn ready(h: &mut Proc) -> Value {
    let r = h.event("ready", Duration::from_secs(30));
    let name = std::ffi::CString::new(r["name"].as_str().unwrap()).unwrap();
    // SAFETY: a valid C string; a returned fd is closed at once.
    let fd = unsafe { libc::shm_open(name.as_ptr(), libc::O_RDONLY) };
    let err = std::io::Error::last_os_error();
    if fd >= 0 {
        unsafe { libc::close(fd) };
    }
    assert!(
        fd < 0 && err.raw_os_error() == Some(libc::ENOENT),
        "shm name {name:?} still linked ({err})"
    );
    r
}

/// A child attached with Leo's client to the generation of `ready`; checks the segment against the source files (the
/// child's `attached` event) and stays attached until BYE or EOF.
fn attach(root: &Path, manifest: &Path, ready: &Value) -> Proc {
    let mut c = Proc::child(&json!({
        "mode": "attach", "root": root, "manifest": manifest, "generation": ready["generation"],
    }));
    let a = c.event("attached", Duration::from_secs(30));
    let want = source_content_sha(manifest);
    assert_eq!(
        a["bitwise"], true,
        "segment bytes differ from the source files: {a}"
    );
    assert_eq!(
        a["content_sha256"],
        want.as_str(),
        "segment content differs from the source files"
    );
    assert_eq!(want, GOLDEN_CONTENT);
    assert_eq!(ready["content_sha256"], want.as_str());
    assert_eq!(ready["layout_sha256"], GOLDEN_LAYOUT);
    assert_eq!(a["layout_sha256"], GOLDEN_LAYOUT);
    assert_eq!(a["n_tensors"], 6);
    c
}

/// Child mode (a no-op in a normal test run): `hold` is [`scoped::hold`]; `attach` attaches with Leo's client, prints
/// `attached` with the segment's content hash and whether every tensor equals its source bytes, then lives until the
/// holder ends it.
#[test]
fn child() {
    let Some(spec) = scoped::spec() else {
        return;
    };
    leo_obs::init("leo-shmd", None);
    if spec["mode"] == "hold" {
        scoped::hold(&spec);
    }
    let roots = Scratch::open(&scoped::path(&spec, "root")).segment();
    let sock = roots.fd_sock_path(spec["generation"].as_str().unwrap());
    let manifest = scoped::path(&spec, "manifest");
    let users = scoped::users(&roots);
    let c = Client::attach_leased(&sock, &manifest, users.as_raw_fd()).unwrap();
    let m = Manifest::parse(&std::fs::read(&manifest).unwrap()).unwrap();
    let mut bitwise = true;
    let seg: Vec<Vec<u8>> = m
        .tensors
        .iter()
        .map(|t| {
            let r = c.tensor(&t.name).unwrap();
            // SAFETY: the tensor's bytes inside the mapping, which lives as long as `c`.
            let b = unsafe { std::slice::from_raw_parts(r.ptr, r.nbytes) }.to_vec();
            let src = std::fs::read(&t.src).unwrap();
            let at = t.src_offset as usize;
            bitwise &= b[..] == src[at..at + t.nbytes as usize];
            b
        })
        .collect();
    c.exit_on_bye();
    println!(
        "{}",
        json!({
            "event": "attached",
            "bitwise": bitwise,
            "content_sha256": content_sha(seg.into_iter()),
            "layout_sha256": hex::encode(c.layout_sha()),
            "n_tensors": m.tensors.len(),
        })
    );
    std::thread::sleep(Duration::from_secs(60));
    panic!("still attached after 60 s");
}

/// After BYE: the client exits 3 (saying so on stderr), the holder releases and exits 0, the socket is gone.
fn expect_bye(h: &mut Proc, c: &mut Proc, ready: &Value, reason: &str) {
    let (code, err) = c.wait(Duration::from_secs(30));
    assert_eq!(code, EXIT_HOLDER_GONE, "{err}");
    assert!(
        err.contains(r#""event":"leo_shm_exit","reason":"bye""#),
        "{err}"
    );
    let rs = h.event("release_start", Duration::from_secs(5));
    assert_eq!(rs["reason"], reason);
    assert_eq!(rs["connected"], 1);
    let rel = h.event("released", Duration::from_secs(20));
    assert_eq!(rel["reason"], reason);
    h.event("reclaimed", Duration::from_secs(5));
    let (code, err) = h.wait(Duration::from_secs(10));
    assert_eq!(code, 0, "holder: {err}");
    let sock = Path::new(ready["socket"].as_str().unwrap());
    assert!(!sock.exists(), "socket left behind");
}

/// The holder ends with exit 1 and a `released` event of an error, and nothing was published: its stderr.
fn expect_refused(h: &mut Proc, roots: &SegmentRoots) -> String {
    let rel = h.event("released", Duration::from_secs(30));
    assert_eq!(rel["reason"], "error");
    let (code, err) = h.wait(Duration::from_secs(10));
    assert_eq!(code, 1, "{err}");
    assert!(read_advert(roots).unwrap().is_none(), "advertised: {err}");
    let sock_dir = roots.fd_sock_path("x").parent().unwrap().to_path_buf();
    let left: Vec<_> = std::fs::read_dir(sock_dir)
        .map(|d| d.map(|e| e.unwrap().path()).collect())
        .unwrap_or_default();
    assert!(left.is_empty(), "sockets left behind: {left:?}");
    err
}

#[test]
fn repack_writes_the_recorded_manifest() {
    let (d, m) = manifest();
    let text = std::fs::read_to_string(&m).unwrap();
    assert_eq!(text.lines().count(), 7, "6 tensors, engram skipped: {text}");
    let shard = std::fs::canonicalize(d.path().join("tp2")).unwrap();
    let rel = text
        .replace(&format!("{}/", shard.display()), "")
        .replace(&format!("{}/", d.path().join("tp2").display()), "");
    assert_eq!(
        hex::encode(Sha256::digest(rel.as_bytes())),
        GOLDEN_MANIFEST,
        "{rel}"
    );
    let parsed = Manifest::parse(text.as_bytes()).unwrap();
    assert_eq!(hex::encode(parsed.layout_sha), GOLDEN_LAYOUT);
    assert_eq!(source_content_sha(&m), GOLDEN_CONTENT);
}

#[test]
#[ignore = "check-long: starts a real holder and attaches a child through its TTL"]
fn attach_bitwise_and_ttl_bye_long() {
    let (d, m) = manifest();
    Scratch::begin(d.path());
    let mut h = Proc::hold(d.path(), &m, json!({"ttl": "8"}));
    let r = ready(&mut h);
    assert_eq!(r["mode"], "fd");
    assert_eq!(r["n_tensors"], 6);
    assert_eq!(r["total_bytes"], GOLDEN_TOTAL_BYTES);
    let mut c = attach(d.path(), &m, &r);
    h.event("attach", Duration::from_secs(5));
    expect_bye(&mut h, &mut c, &r, "ttl");
}

#[test]
fn sigterm_sends_bye() {
    let (d, m) = manifest();
    Scratch::begin(d.path());
    let mut h = Proc::hold(d.path(), &m, json!({}));
    let r = ready(&mut h);
    let mut c = attach(d.path(), &m, &r);
    h.event("attach", Duration::from_secs(5));
    h.term();
    expect_bye(&mut h, &mut c, &r, "stop");
}

#[test]
fn segment_is_locked_and_unlocked_by_the_release() {
    let (d, m) = manifest();
    let roots = Scratch::begin(d.path()).segment();
    let mut h = Proc::hold(d.path(), &m, json!({}));
    let r = ready(&mut h);
    let generation = r["generation"].as_str().unwrap();
    let sock = roots.fd_sock_path(generation);
    assert_eq!(r["socket"], sock.to_str().unwrap());
    assert!(sock.exists());
    let total = r["total_bytes"].as_u64().unwrap();
    assert_eq!(r["locked"], true, "{r}");
    // the locked segment is wired, fully resident and has nothing compressed
    assert!(r["wired_bytes"].as_u64().unwrap() >= total, "{r}");
    assert_eq!(r["resident_bytes"].as_u64().unwrap(), total, "{r}");
    assert_eq!(r["compressed_bytes"], 0, "{r}");
    assert_eq!(
        request_release(&roots, generation).unwrap(),
        ReleaseOutcome::Requested
    );
    let rel = h.event("released", Duration::from_secs(10));
    assert_eq!(rel["reason"], "release-request");
    assert!(
        rel["wired_bytes_before_unmap"].as_u64().unwrap() >= total,
        "{rel}"
    );
    assert!(
        rel["wired_bytes_after_unmap"].as_u64().unwrap() < total,
        "{rel}"
    );
    assert_eq!(h.wait(Duration::from_secs(10)).0, 0);
    assert!(!sock.exists(), "socket left behind");
}

#[test]
fn min_free_refuses() {
    let (d, m) = manifest();
    let roots = Scratch::begin(d.path()).segment();
    let mut h = Proc::hold(d.path(), &m, json!({"min_free_gb": 1e6}));
    let err = expect_refused(&mut h, &roots);
    assert!(
        err.contains(
            "refusing: available (free + speculative + purgeable + reusable + reclaimable inactive)"
        ),
        "{err}"
    );
}

#[test]
fn fill_floor_stops() {
    let (d, m) = manifest();
    let roots = Scratch::begin(d.path()).segment();
    let mut h = Proc::hold(d.path(), &m, json!({"fill_floor_gb": 1e6}));
    let err = expect_refused(&mut h, &roots);
    assert!(err.contains("< floor 1000000.0 GB"), "{err}");
    assert!(err.contains("during the fill"), "{err}");
}

#[test]
fn bad_arguments_exit_1() {
    let mut p = Proc::spawn(shmd().args(["repack", "--mlock"]));
    assert_eq!(p.wait(Duration::from_secs(10)).0, 1);

    let d = scoped::tempdir();
    let roots = Scratch::begin(d.path()).segment();
    let none = Path::new("/nonexistent/m.tsv");
    for ttl in ["inf", "NaN", "1e300", "0"] {
        let mut h = Proc::hold(d.path(), none, json!({"ttl": ttl}));
        let err = expect_refused(&mut h, &roots);
        assert!(err.contains("ttl must be > 0"), "ttl {ttl}: {err}");
    }
    let mut h = Proc::hold(d.path(), none, json!({}));
    let err = expect_refused(&mut h, &roots);
    assert!(err.contains("cannot read /nonexistent/m.tsv"), "{err}");
}
