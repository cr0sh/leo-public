//! Reduced-model cache snapshot round trips and load checks.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use leo_model::compare::Thresholds;
use leo_model::fixtures::bundle;
use leo_model::{Cache, Config};
use safetensors::tensor::{Dtype, SafeTensors, TensorView};

fn real_config() -> Config {
    Config::from_dir(&leo_paths::model_meta()).unwrap()
}

type Tensors = BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

/// A safetensors file's tensors and metadata.
fn read(p: &Path) -> (Tensors, HashMap<String, String>) {
    let buf = std::fs::read(p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
    let st = SafeTensors::deserialize(&buf).unwrap();
    let tensors = st
        .iter()
        .map(|(k, t)| {
            (
                k.to_string(),
                (t.dtype(), t.shape().to_vec(), t.data().to_vec()),
            )
        })
        .collect();
    let (_, header) = SafeTensors::read_metadata(&buf).unwrap();
    (tensors, header.metadata().clone().unwrap())
}

fn write(p: &Path, tensors: &Tensors, meta: HashMap<String, String>) {
    let views: Vec<_> = tensors
        .iter()
        .map(|(k, (dt, shape, b))| (k.as_str(), TensorView::new(*dt, shape.clone(), b).unwrap()))
        .collect();
    safetensors::serialize_to_file(views, Some(meta), p).unwrap();
}

/// Loads `src`, saves it to `out` and reloads it: the saved file holds `src`'s tensors and metadata byte for byte,
/// and the reloaded cache has the same digest. Returns the loaded and the reloaded cache.
fn round_trip(src: &Path, cfg: &Config, out: &Path) -> (Cache, Cache) {
    let a = Cache::load_with(src, cfg).unwrap_or_else(|e| panic!("{e:#}"));
    a.save(out).unwrap();
    assert_eq!(read(out), read(src), "{}", src.display());
    let b = Cache::load_with(out, cfg).unwrap();
    assert_eq!(a.digest(), b.digest(), "{}", src.display());
    (a, b)
}

/// `Cache::compare` of a round trip is clean: every slot bytes-equal with zero error.
fn assert_compare_clean(what: &Path, a: &Cache, b: &Cache) {
    let r = b.compare(a);
    assert!(r.passes(Thresholds::default()), "{r}");
    assert!(
        r.slots
            .iter()
            .all(|s| s.bytes_equal_frac == 1.0 && s.rel_l2 == 0.0),
        "{}: {r}",
        what.display()
    );
}

/// Round trips of the reduced-model reference files `s<s>/<kind>`.
fn refs_round_trips_of(files: &[(usize, &str)]) {
    let _g = leo_mlx::test::gpu_lock();
    let cfg = Config::from_dir(&leo_paths::reduced_model()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    for &(s, kind) in files {
        let src = bundle("refs").file(&format!("s{s}/{kind}.safetensors"));
        let (a, b) = round_trip(
            &src,
            &cfg,
            &dir.path().join(format!("s{s}-{kind}.safetensors")),
        );
        if (s, kind) == (3, "prefill") {
            assert_compare_clean(&src, &a, &b);
        }
    }
}

/// One reference file per layout class: s1/prefill (offset 15: a partial window, pending ratio-2 rows),
/// s2/step_001 (offset 160: a full window, no pending rows) and s3/prefill (offset 1099: more compressed rows than
/// the top-k).
#[test]
fn refs_round_trips() {
    refs_round_trips_of(&[(1, "prefill"), (2, "step_001"), (3, "prefill")]);
}

/// Every reference snapshot of every sequence.
#[test]
#[ignore = "check-long: the other reference snapshots repeat the kept layout classes"]
fn refs_round_trips_all() {
    let files: Vec<(usize, &str)> = (1..=3)
        .flat_map(|s| ["prefill", "step_001", "step_008", "step_130"].map(|k| (s, k)))
        .collect();
    refs_round_trips_of(&files);
}

#[test]
fn refs_layout() {
    let _g = leo_mlx::test::gpu_lock();
    let cfg = Config::from_dir(&leo_paths::reduced_model()).unwrap();
    let c = Cache::load_with(&bundle("refs").file("s3/prefill.safetensors"), &cfg).unwrap();
    assert_eq!(c.layers.len(), 40);
    for (l, layer) in c.layers.iter().enumerate() {
        assert_eq!(layer.offset, 1099);
        assert_eq!(layer.ratio, cfg.ratio(l));
        assert_eq!(layer.window.shape(), vec![1, 128, 528]);
    }
    assert_eq!(c.layers[2].kv.rows(), 549);
    assert_eq!(c.layers[20].index_k.rows(), 1099);
    assert_eq!(c.layers[14].pend_kv.shape(), vec![1, 1, 512]);
    assert_eq!(
        c.layers[0].history.to_vec::<i64>().unwrap(),
        vec![2836, 16, 98616]
    );
}

#[test]
fn fresh_cache_round_trips() {
    let _g = leo_mlx::test::gpu_lock();
    let cfg = real_config();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("fresh.safetensors");
    let a = Cache::new(&cfg);
    a.save(&out).unwrap();
    let b = Cache::load_with(&out, &cfg).unwrap();
    assert_eq!(a.digest(), b.digest());
    assert!(b.compare(&a).passes(Thresholds::default()));
    let (_, meta) = read(&out);
    assert_eq!(
        meta["20"],
        r#"{"slots": 7, "meta": ["deepseek_v41", "3", "1"]}"#
    );
}

/// Loads a copy of the long reduced-model prefill snapshot edited by `f`; returns the error text.
fn load_edited(f: impl FnOnce(&mut Tensors, &mut HashMap<String, String>)) -> String {
    let (mut tensors, mut meta) = read(&bundle("refs").file("s3/prefill.safetensors"));
    f(&mut tensors, &mut meta);
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("edited.safetensors");
    write(&p, &tensors, meta);
    let cfg = Config::from_dir(&leo_paths::reduced_model()).unwrap();
    format!(
        "{:#}",
        Cache::load_with(&p, &cfg).expect_err("an edited snapshot loads")
    )
}

#[test]
fn load_rejects() {
    let _g = leo_mlx::test::gpu_lock();
    let e = load_edited(|_, m| {
        m.insert(
            "3".into(),
            r#"{"slots": 7, "meta": ["deepseek_v41", "4", "0"]}"#.into(),
        );
    });
    assert!(e.contains("version 4"), "{e}");
    let e = load_edited(|_, m| {
        m.insert(
            "8".into(),
            r#"{"slots": 7, "meta": ["deepseek_v41", "3", "1"]}"#.into(),
        );
    });
    assert!(e.contains("ratio 1, the config has 2"), "{e}");
    let e = load_edited(|_, m| {
        m.insert(
            "8".into(),
            r#"{"slots": 11, "meta": ["deepseek_v41", "3", "2"]}"#.into(),
        );
    });
    assert!(e.contains("unknown cache metadata"), "{e}");
    let e = load_edited(|t, m| {
        t.retain(|k, _| !k.starts_with("39."));
        m.remove("39");
    });
    assert!(e.contains("39 layers in the metadata"), "{e}");
    let e = load_edited(|t, _| {
        t.remove("7.4");
    });
    assert!(e.contains("279 tensors"), "{e}");
    let e = load_edited(|t, _| {
        let (dt, shape, b) = t.remove("7.4").unwrap();
        t.insert("7.7".into(), (dt, shape, b));
    });
    assert!(e.contains("layer 7") && e.contains("no slot 4"), "{e}");
    // A ratio-2 layer's pending rows are f32.
    let e = load_edited(|t, _| {
        t.insert("2.4".into(), (Dtype::BF16, vec![1, 1, 512], vec![0; 1024]));
    });
    assert!(
        e.contains("slot 4 is BF16 [1, 1, 512], expected F32 [1, 1, 512]"),
        "{e}"
    );
    // Row counts follow the offset.
    let e = load_edited(|t, _| {
        t.insert(
            "20.0".into(),
            (Dtype::I32, vec![1], 1098i32.to_le_bytes().to_vec()),
        );
    });
    assert!(
        e.contains("layer 20")
            && e.contains("slot 2 is U8 [1, 1099, 288], expected U8 [1, 1098, 288]"),
        "{e}"
    );
    let e = load_edited(|t, _| {
        t.insert("3.6".into(), (Dtype::I64, vec![1, 1], vec![0; 8]));
    });
    assert!(e.contains("Engram history of 1 in layer 3"), "{e}");
    let e = load_edited(|t, _| {
        t.insert("0.6".into(), (Dtype::I64, vec![1, 2], vec![0; 16]));
    });
    assert!(e.contains("Engram history of 2 in layer 0"), "{e}");
}
