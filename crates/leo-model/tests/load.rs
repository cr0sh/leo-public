//! Model loading against the real checkpoints: the reduced model (`leo_paths::reduced_model()`,
//! loaded in full) and the canonical HF layout (`leo_shm::hf::layout()`, no checkpoint I/O).

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use half::bf16;
use leo_mlx::{Array, Dtype, ops};
use leo_model::config::Config;
use leo_model::load::{self, LayerWeights};
use leo_model::{Model, load::TensorSpec};
use leo_weights::WeightSource;
use memmap2::Mmap;
use safetensors::SafeTensors;

fn reduced_dir() -> PathBuf {
    leo_paths::reduced_model()
}

fn index(dir: &Path) -> serde_json::Value {
    let p = dir.join("model.safetensors.index.json");
    let s = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
    serde_json::from_str(&s).unwrap()
}

fn dtype(d: safetensors::Dtype) -> Dtype {
    match d {
        safetensors::Dtype::U8 => Dtype::U8,
        safetensors::Dtype::U32 => Dtype::U32,
        safetensors::Dtype::BF16 => Dtype::BF16,
        safetensors::Dtype::F32 => Dtype::F32,
        d => panic!("unexpected checkpoint dtype {d:?}"),
    }
}

/// Reads named tensors from a model directory's shards (a test stand-in for the file weights).
struct FileSource {
    files: HashMap<String, PathBuf>,
    maps: HashMap<PathBuf, Mmap>,
}

impl FileSource {
    fn open(dir: &Path) -> Self {
        let mut files = HashMap::new();
        let mut maps = HashMap::new();
        for (name, file) in index(dir)["weight_map"].as_object().unwrap() {
            let p = dir.join(file.as_str().unwrap());
            if !maps.contains_key(&p) {
                let f = std::fs::File::open(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
                // SAFETY: the checkpoint files are read-only while the test runs.
                maps.insert(p.clone(), unsafe { Mmap::map(&f) }.unwrap());
            }
            files.insert(name.clone(), p);
        }
        Self { files, maps }
    }

    /// Every tensor's (dtype, shape) from the shard headers.
    fn headers(&self) -> HashMap<String, (Dtype, Vec<i32>)> {
        let mut out = HashMap::new();
        for m in self.maps.values() {
            let (_, meta) = SafeTensors::read_metadata(m).unwrap();
            for (name, info) in meta.tensors() {
                let shape = info.shape.iter().map(|&d| d as i32).collect();
                out.insert(name, (dtype(info.dtype), shape));
            }
        }
        out
    }
}

impl WeightSource for FileSource {
    fn get(&self, name: &str) -> Result<Array> {
        let p = self
            .files
            .get(name)
            .ok_or_else(|| anyhow!("{name} is not in the index"))?;
        let st = SafeTensors::deserialize(&self.maps[p])?;
        let t = st
            .tensor(name)
            .with_context(|| format!("{name} in {}", p.display()))?;
        let shape: Vec<i32> = t.shape().iter().map(|&d| d as i32).collect();
        let b = t.data();
        Ok(match dtype(t.dtype()) {
            Dtype::U8 => Array::from_slice(b, &shape),
            Dtype::U32 => Array::from_slice(&cast::<u32>(b), &shape),
            Dtype::F32 => Array::from_slice(&cast::<f32>(b), &shape),
            Dtype::BF16 => Array::from_slice(&cast::<bf16>(b), &shape),
            _ => unreachable!(),
        })
    }

    fn layout_sha(&self) -> [u8; 32] {
        [0; 32]
    }
}

/// The little-endian tensor bytes as `T`s, without a copy when aligned (debug-build tests convert
/// gigabytes).
fn cast<T: Copy>(b: &[u8]) -> std::borrow::Cow<'_, [T]> {
    const { assert!(cfg!(target_endian = "little")) };
    // SAFETY: u32, f32 and bf16 are plain data for every bit pattern; the split checks alignment.
    let (pre, t, post) = unsafe { b.align_to::<T>() };
    if pre.is_empty() && post.is_empty() {
        return t.into();
    }
    let n = std::mem::size_of::<T>();
    let mut v = Vec::<T>::with_capacity(b.len() / n);
    // SAFETY: v has room for b.len() / n elements, which the copy fills.
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), v.as_mut_ptr().cast::<u8>(), b.len());
        v.set_len(b.len() / n);
    }
    v.into()
}

/// A source with one tensor hidden or replaced by zeros of the given shape and dtype (`Array` is not
/// `Sync`, so the replacement is made on each read).
struct Edited<'a> {
    inner: &'a dyn WeightSource,
    name: String,
    with: Option<(Vec<i32>, Dtype)>,
}

impl WeightSource for Edited<'_> {
    fn get(&self, name: &str) -> Result<Array> {
        if name != self.name {
            return self.inner.get(name);
        }
        let (shape, dt) = self
            .with
            .as_ref()
            .ok_or_else(|| anyhow!("no tensor named {name}"))?;
        ops::zeros(shape, *dt)
    }

    fn layout_sha(&self) -> [u8; 32] {
        [0; 32]
    }
}

/// A source that serves the reduced model's tensors plus a synthetic `ffn.gate.bias_vl` for `layers` (each of
/// `dtype` and `shape`; the values [`bias_vl_values`], or a NaN with `nan`), and lists its names as a segment does.
struct WithBiasVl<'a> {
    inner: &'a dyn WeightSource,
    layers: Vec<usize>,
    dtype: Dtype,
    shape: Vec<i32>,
    nan: bool,
}

impl<'a> WithBiasVl<'a> {
    fn new(inner: &'a dyn WeightSource, layers: impl IntoIterator<Item = usize>) -> Self {
        Self {
            inner,
            layers: layers.into_iter().collect(),
            dtype: Dtype::F32,
            shape: vec![16],
            nan: false,
        }
    }

    fn layer(name: &str) -> Option<usize> {
        name.strip_prefix("language_model.layers.")?
            .strip_suffix(".ffn.gate.bias_vl")?
            .parse()
            .ok()
    }
}

/// The synthetic `bias_vl` of layer `l` (16 experts): distinct per layer and expert.
fn bias_vl_values(l: usize) -> Vec<f32> {
    (0..16).map(|e| (l * 16 + e) as f32 / 64.0 - 5.0).collect()
}

impl WeightSource for WithBiasVl<'_> {
    fn get(&self, name: &str) -> Result<Array> {
        let Some(l) = Self::layer(name).filter(|l| self.layers.contains(l)) else {
            return self.inner.get(name);
        };
        if (self.dtype, self.shape.as_slice()) != (Dtype::F32, &[16][..]) {
            return ops::zeros(&self.shape, self.dtype);
        }
        let mut v = bias_vl_values(l);
        if self.nan {
            v[5] = f32::NAN;
        }
        Ok(Array::from_slice(&v, &[16]))
    }

    fn layout_sha(&self) -> [u8; 32] {
        [0; 32]
    }

    fn names(&self) -> Option<Vec<String>> {
        let mut v: Vec<String> = index(&reduced_dir())["weight_map"]
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect();
        v.extend(
            self.layers
                .iter()
                .map(|l| format!("language_model.layers.{l}.ffn.gate.bias_vl")),
        );
        Some(v)
    }
}

/// `checkpoint_specs` plus the Engram stage's names are exactly the index's names (minus the optional
/// `gate.bias_vl`), and each spec's dtype and shape is the shard header's.
fn check_specs(dir: &Path) {
    let cfg = Config::from_dir(dir).unwrap();
    let specs = load::checkpoint_specs(&cfg, 2).unwrap();
    let src = FileSource::open(dir);
    let headers = src.headers();
    for TensorSpec { name, dtype, shape } in &specs {
        let (d, s) = headers
            .get(name)
            .unwrap_or_else(|| panic!("{name} not in the shards"));
        assert_eq!((d, s), (dtype, shape), "{name}");
    }
    let unread: BTreeSet<String> = load::bias_vl_names(&cfg).into_iter().collect();
    let have: BTreeSet<String> = src
        .files
        .keys()
        .filter(|n| !unread.contains(*n))
        .cloned()
        .collect();
    let want: BTreeSet<String> = specs
        .into_iter()
        .map(|s| s.name)
        .chain(load::engram_names(&cfg))
        .collect();
    assert_eq!(have, want, "{}", dir.display());
}

#[test]
fn specs_match_canonical_hf_layout() {
    let cfg = Config::from_dir(&leo_paths::model_meta()).unwrap();
    let specs = load::checkpoint_specs(&cfg, 2).unwrap();
    let rows = leo_shm::hf::layout();
    let want: HashMap<_, _> = rows
        .iter()
        .map(|r| (r.name.as_str(), (r.dtype.as_str(), r.shape.as_slice())))
        .collect();
    for TensorSpec { name, dtype, shape } in specs {
        let (dt, dims) = want
            .get(name.as_str())
            .unwrap_or_else(|| panic!("{name} missing from HF layout"));
        let expected = match *dt {
            "U8" => Dtype::U8,
            "U32" => Dtype::U32,
            "BF16" => Dtype::BF16,
            "F32" => Dtype::F32,
            other => panic!("unexpected layout dtype {other}"),
        };
        assert_eq!(dtype, expected, "{name}");
        assert_eq!(
            shape.iter().map(|&d| d as u64).collect::<Vec<_>>(),
            *dims,
            "{name}"
        );
    }
}

#[test]
fn specs_match_reduced_checkpoint_headers() {
    check_specs(&reduced_dir());
}

fn bf16_to_f32(a: &Array) -> Vec<f32> {
    a.to_vec::<bf16>()
        .unwrap()
        .into_iter()
        .map(f32::from)
        .collect()
}

/// Row `i` of a bf16 matrix, as bits.
fn row_bits(a: &Array, i: i32) -> Vec<u16> {
    let cols = a.shape()[1];
    let r = ops::slice(a, &[i, 0], &[i + 1, cols], &[1, 1]).unwrap();
    r.to_vec::<bf16>()
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

/// Loads the whole reduced model (rank 1's shards) with a synthetic `ffn.gate.bias_vl` on every layer and the strict
/// name check (the index's names and those), and checks the layer structure, the derived tensors and the bias_vl.
#[test]
fn load_reduced_model() {
    // The mapping reserves the full checkpoint (14.8 GB); allow another 8 GB for
    // private derived tensors and copies (17.9 GB total measured before mapping).
    let _g = leo_mlx::test::gpu_lock_for(8_000_000_000);
    let dir = reduced_dir();
    let cfg = Config::from_dir(&dir).unwrap();
    let src = leo_model::fixtures::Weights::reduced().unwrap();
    let m = Model::load_rank(&WithBiasVl::new(&src, 0..40), &cfg, 1, 2).unwrap();
    assert_eq!((m.rank, m.size), (1, 2));
    assert_eq!(m.layers.len(), 40);
    for (l, lw) in m.layers.iter().enumerate() {
        let kv = [2, 8, 14, 20].contains(&l);
        let ix = [2, 8, 14, 20, 24, 28, 32, 36].contains(&l);
        assert_eq!(lw.attn.compressor.is_some(), kv, "compressor of layer {l}");
        assert_eq!(lw.attn.indexer.is_some(), ix, "indexer of layer {l}");
        if let Some(c) = &lw.attn.compressor {
            let gated = l != 20;
            assert_eq!(c.ratio, if gated { 2 } else { 1 });
            assert_eq!(c.wgate.is_some(), gated);
            assert_eq!(c.wkv32.is_some(), gated);
            assert_eq!(c.wgate32.is_some(), gated);
            if let (Some(g), Some(g32)) = (&c.wgate, &c.wgate32) {
                let w32 = c.wkv32.as_ref().unwrap();
                assert_eq!(w32.dtype(), Dtype::F32);
                assert_eq!(w32.shape(), c.wkv.shape());
                let exact = |a: &Array, b: &Array| {
                    let (x, y) = (bf16_to_f32(a), b.to_vec::<f32>().unwrap());
                    x.len() == y.len() && x.iter().zip(&y).all(|(p, q)| p.to_bits() == q.to_bits())
                };
                assert!(exact(&c.wkv, w32), "wkv32 of layer {l}");
                assert!(exact(g, g32), "wgate32 of layer {l}");
            }
        }
        if let Some(i) = &lw.attn.indexer {
            assert_eq!(i.wk.is_some(), kv);
            assert_eq!(i.k_norm.is_some(), kv);
        }
    }
    // every layer's bias_vl is the source's, bit for bit
    for (l, lw) in m.layers.iter().enumerate() {
        let b = lw.ffn.gate_bias_vl.as_ref().expect("the bias_vl");
        assert_eq!((b.dtype(), b.shape()), (Dtype::F32, vec![16]), "layer {l}");
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&b.to_vec::<f32>().unwrap()),
            bits(&bias_vl_values(l)),
            "layer {l}"
        );
    }
    let f = &m.layers[0].ffn;
    assert_eq!(f.gate_bias.dtype(), Dtype::F32);
    assert_eq!(f.experts_w1.weight.shape(), [16, 1152, 640]);
    assert_eq!(f.experts_w1.spec.mode, leo_model::config::QuantMode::Mxfp4);
    assert_eq!(f.shared_experts_w2.scales.shape(), [5120, 36]);

    // Every layer's wo_a round-tripped through mxfp8 (the load checks it bit for bit).
    for lw in &m.layers {
        let mx = &lw.attn.wo_a_mx;
        assert_eq!(lw.attn.wo_a.shape(), [4096, 4096]);
        assert_eq!(
            (mx.weight.dtype(), mx.weight.shape()),
            (Dtype::U32, vec![4096, 1024])
        );
        assert_eq!(
            (mx.scales.dtype(), mx.scales.shape()),
            (Dtype::U8, vec![4096, 128])
        );
        assert_eq!(
            (mx.spec.mode, mx.spec.bits, mx.spec.group_size),
            (leo_model::config::QuantMode::Mxfp8, 8, 32)
        );
    }

    // The head halves are the ranks' rows of the head (sampled rows; a full compare is slow in debug).
    let head = src.get("language_model.head.weight").unwrap();
    assert_eq!(m.head_half.shape(), [64640, 5120]);
    let r0 = load::head_half(&head, 0, 2).unwrap();
    assert_eq!(r0.shape(), [64640, 5120]);
    for i in [0, 1, 4097, 32320, 64639] {
        assert_eq!(
            row_bits(&m.head_half, i),
            row_bits(&head, 64640 + i),
            "rank 1 row {i}"
        );
        assert_eq!(row_bits(&r0, i), row_bits(&head, i), "rank 0 row {i}");
    }
    assert_ne!(row_bits(&r0, 0), row_bits(&m.head_half, 0));

    // The halves are copies: their data lies outside the head's buffer.
    let base = head.data_ptr().unwrap() as usize;
    let end = base + 129280 * 5120 * 2;
    for h in [&r0, &m.head_half] {
        let p = h.data_ptr().unwrap() as usize;
        assert!(
            !(base..end).contains(&p),
            "head half shares the head's buffer"
        );
    }
}

/// The vision router bias is all or none: a partial set fails naming the first layer without it, a wrong dtype,
/// shape or a non-finite value fails naming the tensor; all checked before the backbone's tensors are read.
#[test]
fn bias_vl_partial_or_malformed_fails() {
    let _g = leo_mlx::test::gpu_lock();
    let dir = reduced_dir();
    let cfg = Config::from_dir(&dir).unwrap();
    let src = FileSource::open(&dir);
    let err = |w: &WithBiasVl| match Model::load_rank(w, &cfg, 1, 2) {
        Ok(_) => panic!("loaded"),
        Err(e) => format!("{e:#}"),
    };
    let e = err(&WithBiasVl::new(
        &src,
        (0..40).filter(|&l| l != 17 && l != 30),
    ));
    assert!(
        e.contains("not layer 17") && e.contains("language_model.layers.17.ffn.gate.bias_vl"),
        "{e}"
    );
    let name = "language_model.layers.0.ffn.gate.bias_vl";
    for (dtype, shape) in [
        (Dtype::BF16, vec![16]),
        (Dtype::F32, vec![8]),
        (Dtype::F32, vec![1, 16]),
    ] {
        let w = WithBiasVl {
            dtype,
            shape: shape.clone(),
            ..WithBiasVl::new(&src, 0..40)
        };
        let e = err(&w);
        assert!(
            e.contains(name) && e.contains("expected F32 [16]"),
            "{dtype:?} {shape:?}: {e}"
        );
    }
    let w = WithBiasVl {
        nan: true,
        ..WithBiasVl::new(&src, 0..40)
    };
    let e = err(&w);
    assert!(e.contains(name) && e.contains("non-finite"), "{e}");
}

/// A wo_a that mxfp8 cannot hold exactly is refused; a negative zero is held as one.
#[test]
fn woa_mxfp8_refuses_lossy() {
    let _g = leo_mlx::test::gpu_lock();
    // 1 + 2^-7 needs 7 mantissa bits; e4m3 has 3, and the group's scale is set by 1.0.
    let mut v = vec![bf16::from_f32(1.0); 4 * 64];
    v[37] = bf16::from_f32(-0.0);
    let ok = Array::from_slice(&v, &[4, 64]);
    let codes = load::woa_mxfp8(&ok)
        .unwrap()
        .weight
        .to_vec::<u32>()
        .unwrap();
    assert_eq!(codes[37 / 4].to_le_bytes()[37 % 4], 0x80);
    v[70] = bf16::from_f32(1.0 + 1.0 / 128.0);
    let lossy = Array::from_slice(&v, &[4, 64]);
    let e = load::woa_mxfp8(&lossy).unwrap_err().to_string();
    assert!(e.contains("does not round-trip"), "{e}");
}

#[test]
fn missing_tensor_fails_with_its_name() {
    let _g = leo_mlx::test::gpu_lock();
    let dir = reduced_dir();
    let cfg = Config::from_dir(&dir).unwrap();
    let src = FileSource::open(&dir);
    let name = "language_model.layers.2.attn.compressor.wgate.weight";
    let e = LayerWeights::load(
        &Edited {
            inner: &src,
            name: name.into(),
            with: None,
        },
        &cfg,
        2,
        2,
    )
    .unwrap_err();
    assert!(format!("{e:#}").contains(name), "{e:#}");
}

#[test]
fn wrong_shape_or_dtype_fails_with_its_name() {
    let _g = leo_mlx::test::gpu_lock();
    let dir = reduced_dir();
    let cfg = Config::from_dir(&dir).unwrap();
    let src = FileSource::open(&dir);
    let name = "language_model.layers.20.attn.attn_sink";
    for with in [(vec![64], Dtype::F32), (vec![32], Dtype::BF16)] {
        let e = LayerWeights::load(
            &Edited {
                inner: &src,
                name: name.into(),
                with: Some(with),
            },
            &cfg,
            20,
            2,
        )
        .unwrap_err();
        assert!(format!("{e:#}").contains(name), "{e:#}");
    }
}

/// A model directory whose index is the reduced model's, edited.
fn with_index(
    edit: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>),
) -> tempfile::TempDir {
    let mut v = index(&reduced_dir());
    edit(v["weight_map"].as_object_mut().unwrap());
    let t = tempfile::tempdir().unwrap();
    std::fs::write(t.path().join("model.safetensors.index.json"), v.to_string()).unwrap();
    t
}

fn load_err(cfg: &Config) -> String {
    // The checks before any tensor is read fail first; the source is never asked.
    struct Never;
    impl WeightSource for Never {
        fn get(&self, name: &str) -> Result<Array> {
            panic!("read {name} before the strict checks failed")
        }
        fn layout_sha(&self) -> [u8; 32] {
            [0; 32]
        }
    }
    match Model::load_rank(&Never, cfg, 1, 2) {
        Ok(_) => panic!("loaded"),
        Err(e) => format!("{e:#}"),
    }
}

#[test]
fn strict_index_check() {
    let mut cfg = Config::from_dir(&reduced_dir()).unwrap();

    let extra = "language_model.layers.3.attn.compressor.wkv.weight";
    let t = with_index(|m| {
        m.insert(extra.into(), "model-00001-of-00003.safetensors".into());
    });
    cfg.dir = Some(t.path().to_path_buf());
    let e = load_err(&cfg);
    assert!(e.contains("extra") && e.contains(extra), "{e}");

    let missing = "language_model.layers.14.engram.q_weight";
    let t = with_index(|m| {
        m.remove(missing);
    });
    cfg.dir = Some(t.path().to_path_buf());
    let e = load_err(&cfg);
    assert!(e.contains("missing") && e.contains(missing), "{e}");

    // gate.bias_vl may be present (the real checkpoint) or not (the reduced one).
    let t = with_index(|m| {
        for l in 0..40 {
            m.insert(
                format!("language_model.layers.{l}.ffn.gate.bias_vl"),
                "model-00001-of-00003.safetensors".into(),
            );
        }
        m.remove("language_model.embed.weight");
    });
    cfg.dir = Some(t.path().to_path_buf());
    let e = load_err(&cfg);
    assert!(!e.contains("bias_vl") && e.contains("embed"), "{e}");
}

/// Weights that list their own tensor names (as a segment does: `names`) and serve no bytes.
struct Names(Vec<String>);

impl WeightSource for Names {
    fn get(&self, name: &str) -> Result<Array> {
        Err(anyhow!("{name}: no bytes in this test"))
    }
    fn layout_sha(&self) -> [u8; 32] {
        [0; 32]
    }
    fn names(&self) -> Option<Vec<String>> {
        Some(self.0.clone())
    }
}

/// The production model dir is a metadata dir (config.json and provenance.json, no safetensors index): its weights
/// come from the segment, so the load checks the names the segment serves, never an index file.
#[test]
fn metadata_dir_checks_segment_names() {
    let meta = leo_paths::model_meta();
    let t = tempfile::tempdir().unwrap();
    for f in ["config.json", "provenance.json"] {
        std::fs::copy(meta.join(f), t.path().join(f))
            .unwrap_or_else(|e| panic!("{}: {e}", meta.join(f).display()));
    }
    let cfg = Config::from_dir(t.path()).unwrap();
    let segment: Vec<String> = leo_shm::hf::layout()
        .iter()
        .map(|r| r.name.clone())
        .collect();
    let load = |names: Vec<String>| match Model::load_rank(&Names(names), &cfg, 1, 2) {
        Ok(_) => panic!("loaded"),
        Err(e) => format!("{e:#}"),
    };

    // the canonical segment's names pass: the load goes on to read the first tensor
    let e = load(segment.clone());
    assert!(
        e.contains("missing tensor language_model.") && e.contains("no bytes in this test"),
        "{e}"
    );
    assert!(!e.contains("index"), "{e}");

    // a segment without a tensor the model reads, and one with a tensor nothing reads
    let missing = "language_model.layers.14.engram.q_weight";
    let e = load(segment.iter().filter(|n| *n != missing).cloned().collect());
    assert!(
        e.contains("incomplete checkpoint the resident segment") && e.contains(missing),
        "{e}"
    );
    let extra = "language_model.layers.3.ffn.bogus.weight";
    let mut more = segment.clone();
    more.push(extra.into());
    let e = load(more);
    assert!(e.contains("extra") && e.contains(extra), "{e}");

    // weights without names of their own (files) still need the dir's index
    let e = load_err(&cfg);
    assert!(e.contains("model.safetensors.index.json"), "{e}");
}

#[test]
fn quantized_modules_must_match_projections() {
    let base = Config::from_dir(&reduced_dir()).unwrap();

    let mut cfg = base.clone();
    let spec = cfg.quant("language_model.layers.0.attn.wq_a").unwrap();
    cfg.omlx_deepseek_v41
        .quantized_modules
        .insert("language_model.layers.0.attn.wo_a".into(), spec);
    let e = load_err(&cfg);
    assert!(e.contains("nothing reads") && e.contains("wo_a"), "{e}");

    let mut cfg = base.clone();
    cfg.omlx_deepseek_v41
        .quantized_modules
        .remove("language_model.layers.14.engram.wkv");
    let e = load_err(&cfg);
    assert!(e.contains("layers.14.engram.wkv"), "{e}");

    let mut cfg = base;
    cfg.omlx_deepseek_v41
        .quantized_modules
        .remove("language_model.layers.5.ffn.experts.w2");
    let e = load_err(&cfg);
    assert!(e.contains("layers.5.ffn.experts.w2"), "{e}");
}

#[test]
fn rejects_wrong_rank_count() {
    let cfg = Config::from_dir(&reduced_dir()).unwrap();
    struct Never;
    impl WeightSource for Never {
        fn get(&self, name: &str) -> Result<Array> {
            panic!("read {name}")
        }
        fn layout_sha(&self) -> [u8; 32] {
            [0; 32]
        }
    }
    let e = Model::load_rank(&Never, &cfg, 0, 4).err().unwrap();
    assert!(format!("{e:#}").contains("sliced for 2 ranks"), "{e:#}");
}
