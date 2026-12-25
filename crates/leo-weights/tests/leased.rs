//! `open_leased` against a scoped holder (`leo_shm::scoped::hold_part`) under a scratch lease epoch on one Mac, with
//! a tiny model: with an attach lease the weights are the segment's (bitwise equal to the files, mapped without a
//! copy), a lease bound to another generation or a model dir the segment was not filled for is refused; `open` loads
//! the files beside it. The users lock is taken by this process itself (the proof is the lock and the
//! advertisement; the descriptor numbering of a grant is the launcher's). Two tests are CPU-only: the attached
//! segment's size (`WeightSource::segment_bytes`), and the fill admission in a child process under a lease id in its
//! environment, as a check's grant passes one.

use std::fs;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use leo_lock::{Grant, LeaseFd, read_advert};
use leo_mlx::{Array, Dtype, ops};
use leo_shm::format::{HDR_FIXED, PAGE, rup};
use leo_shm::repack::Plan;
use leo_shm::scoped::{KeySource, ScopedHold, Source, hold_part, segment_key};
use leo_weights::{FileWeights, Refused, SegmentLease, WeightSource, open, open_leased};

#[path = "../../leo-shm/tests/common/mod.rs"]
mod scoped;

use scoped::Scratch;

const LIMIT: Duration = Duration::from_secs(20);

fn array_bytes(a: &Array) -> Vec<u8> {
    let n: i32 = a.shape().iter().product();
    if n == 0 {
        return Vec::new();
    }
    let flat = ops::reshape(a, &[n]).unwrap();
    ops::view(&flat, Dtype::U8).unwrap().to_vec::<u8>().unwrap()
}

fn write_model(md: &Path) {
    let a: Vec<u8> = (0..24u8).collect();
    let b: Vec<u8> = (0..20000u32).map(|i| (i * 7) as u8).collect();
    let header = serde_json::json!({
        "__metadata__": {"omlx_tensor_rank": "0", "omlx_tensor_size": "1"},
        "a.weight": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
        "b.weight": {"dtype": "U8", "shape": [20000], "data_offsets": [24, 20024]},
    })
    .to_string();
    let mut f = (header.len() as u64).to_le_bytes().to_vec();
    f.extend_from_slice(header.as_bytes());
    f.extend_from_slice(&a);
    f.extend_from_slice(&b);
    fs::write(md.join("model-00001.safetensors"), f).unwrap();
    fs::write(
        md.join("model.safetensors.index.json"),
        r#"{"weight_map":{"a.weight":"model-00001.safetensors","b.weight":"model-00001.safetensors"}}"#,
    )
    .unwrap();
}

/// A scratch epoch under `root` with a tiny model and the fill of its segment admitted (not yet held).
struct Fill {
    epoch: Scratch,
    grant: Grant,
    md: PathBuf,
    manifest: PathBuf,
    plan: Plan,
}

fn fill(root: &Path) -> Fill {
    let epoch = Scratch::begin(root);
    let md = root.join("data/tp1");
    fs::create_dir_all(&md).unwrap();
    write_model(&md);
    let plan = leo_shm::repack::plan(&md).unwrap();
    let manifest: PathBuf = root.join("data/manifest-tp1.tsv");
    fs::write(&manifest, &plan.text).unwrap();
    let key = segment_key(KeySource::Files {
        layout_sha: &hex::encode(plan.layout_sha),
    })
    .unwrap();

    let grant = epoch.fill(&key, LIMIT).unwrap();
    Fill {
        epoch,
        grant,
        md,
        manifest,
        plan,
    }
}

/// The fill under a lease id in the environment, as a check's grant passes one to its test processes: a child process
/// (the environment is set for it alone) runs the test below, which is a no-op without the marker. No GPU, no MLX.
#[test]
fn the_fill_is_admitted_under_a_lease_id_in_the_environment() {
    const MARK: &str = "LEO_WEIGHTS_LEASED_CHILD";
    if std::env::var_os(MARK).is_some() {
        let dir = scoped::tempdir();
        assert!(fill(dir.path()).grant.generation().is_some());
        return;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "the_fill_is_admitted_under_a_lease_id_in_the_environment",
            "--nocapture",
        ])
        .env(MARK, "1")
        .env(leo_lock::LEASE_ENV, "scratch")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The tiny model's segment, held and advertised, and the lease of a rank that may attach to it.
///
/// The holder is left to the end of the process: `open_leased` makes this process end (exit 3) on the holder's BYE, as a
/// rank does, so a release here would end the test. Release, BYE and drain are leo-shm's tests (tests/scoped.rs).
struct Held {
    lease: SegmentLease,
    md: PathBuf,
    plan: Plan,
    /// The rank's users lock (`lease.users_fd`).
    _users: LeaseFd,
    _epoch: Scratch,
}

fn held(root: &Path) -> Held {
    let Fill {
        epoch,
        grant: g,
        md,
        manifest,
        plan,
    } = fill(root);
    let generation = g.generation().unwrap().to_owned();
    let part = g.into_residents().unwrap().remove(0);
    let args = ScopedHold {
        manifest: manifest.clone(),
        ttl: 3600.0,
        threads: 2,
        free_wait: 5.0,
        min_free_gb: 0.0,
        fill_floor_gb: 0.0,
        source: Source::Files,
        events: Some(root.join("events.jsonl")),
    };
    std::thread::spawn(move || hold_part(part, &args, &|| false));
    let roots = epoch.segment();
    let deadline = Instant::now() + LIMIT;
    while !read_advert(&roots)
        .unwrap()
        .is_some_and(|a| a.generation == generation)
    {
        assert!(Instant::now() < deadline, "no advertisement");
        std::thread::sleep(Duration::from_millis(10));
    }

    // the rank's users lock, and its lease
    let users = scoped::users(&roots);
    let lease = SegmentLease {
        generation,
        roots,
        users_fd: users.as_raw_fd(),
        manifest,
    };
    Held {
        lease,
        md,
        plan,
        _users: users,
        _epoch: epoch,
    }
}

/// Attached under a lease, the weights report the segment's whole size (the manifest behind the fixed header, up to a
/// page, then the data); loaded from the files they report none. No GPU, no MLX.
#[test]
fn an_attached_segment_reports_its_size() {
    let dir = scoped::tempdir();
    let root = dir.path();
    let held = held(root);
    let shm = open_leased(&held.md, &held.lease).unwrap();

    let total = rup(HDR_FIXED + held.plan.text.len() as u64, PAGE) + held.plan.data_bytes;
    assert!(total > 20_024, "smaller than its tensors: {total}");
    assert_eq!(shm.segment_bytes(), Some(total));
    assert_eq!(FileWeights::open(&held.md).unwrap().segment_bytes(), None);
}

#[test]
fn a_rank_under_an_attach_lease_maps_the_segment() {
    // the GPU lock first, as the other weights tests do
    let _g = leo_mlx::test::gpu_lock();
    let dir = scoped::tempdir();
    let root = dir.path();
    let Held {
        lease,
        md,
        plan,
        _users,
        _epoch,
    } = held(root);

    let shm = open_leased(&md, &lease).unwrap();
    let files = FileWeights::open(&md).unwrap();
    for name in ["a.weight", "b.weight"] {
        let (s, f) = (shm.get(name).unwrap(), files.get(name).unwrap());
        assert_eq!((s.dtype(), s.shape()), (f.dtype(), f.shape()), "{name}");
        assert_eq!(array_bytes(&s), array_bytes(&f), "{name}");
    }
    assert_eq!(shm.layout_sha(), plan.layout_sha);
    assert_eq!(shm.names().map(|n| n.len()), Some(2));
    drop(shm);

    // refusals: another generation, a lease whose manifest is not the segment's, a dir the segment was not filled for
    let refused = |r: anyhow::Result<Box<dyn WeightSource>>, what: &str| match r {
        Ok(_) => panic!("{what}: opened"),
        Err(e) => assert!(e.downcast_ref::<Refused>().is_some(), "{what}: {e:#}"),
    };
    let other = SegmentLease {
        generation: format!("{:032x}", 7),
        ..lease.clone()
    };
    refused(open_leased(&md, &other), "another generation");
    let md2 = root.join("data/tp1b");
    fs::create_dir(&md2).unwrap();
    write_model(&md2);
    fs::write(
        md2.join("model.safetensors.index.json"),
        r#"{"weight_map":{"a.weight":"model-00001.safetensors"}}"#,
    )
    .unwrap();
    refused(open_leased(&md2, &lease), "another layout");
    let bad_manifest = SegmentLease {
        manifest: root.join("data/none.tsv"),
        ..lease.clone()
    };
    // a plain error: the client cannot read the manifest it is to check the segment against
    assert!(open_leased(&md, &bad_manifest).is_err());
    // no lease: the files
    assert_eq!(open(&md).unwrap().segment_bytes(), None);
}
