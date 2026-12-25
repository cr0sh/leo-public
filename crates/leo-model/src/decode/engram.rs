//! Decode Engram stage.
//!
//! - Host constants: the compressed token map (oMLX `engram.py:16-60`, `build_compressed_token_map`) and the n-gram
//!   hash constants (`NgramHash.__init__`, `engram.py:74-110`), NumPy's `default_rng(..).integers` ported bit-exactly.
//! - Per step: the CPU-stream hash and table row read (`leo_tp::engram`, mmap of the SSD tables), then the row
//!   decode of the reference runtime's Engram rows (fp8 -> f32, times the E8M0 scale, -> bf16).
//! - Per Engram layer: the Engram wkv split (as the reference runtime's engram split fold): rank r projects only the
//!   keys of its `hc / size` streams and the value, computes those streams' gates with the reference Engram layer's
//!   ops, and the gates travel as bytes 0..255 (exact in bf16) in one `sum_partial` whose other slots hold -0.0, a
//!   lossless gather; every rank then applies the same residual.
// Until the decode driver calls `Engram::prepare` / `Engram::run`, only the tests use this module.
#![cfg_attr(not(test), allow(dead_code))]

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail, ensure};
use leo_mlx::ops::{self, Quantized};
use leo_mlx::{Array, Dtype, async_eval, eval};
use leo_tp::Collective;
use leo_tp::engram::{EngramHasher, EngramRows};
use leo_weights::WeightSource;
use tokenizers::normalizers::{Lowercase, NFD, NFKC, Replace, Sequence, Strip, StripAccents};
use tokenizers::{NormalizedString, Normalizer, Tokenizer};

use crate::kernels::dspark_verify::engram::VerifyEngram;
use crate::kernels::engram::Fp8Act;

/// One Engram table (`omlx_deepseek_v41.engram_tables`): files relative to the model dir, tensor keys.
pub(crate) struct TableFiles {
    pub weight_file: String,
    pub weight_key: String,
    pub scale_file: String,
    pub scale_key: String,
}

/// The config fields the Engram reads; the loader fills it from `Config` (text_config and omlx_deepseek_v41).
pub(crate) struct EngramCfg {
    /// hidden_size
    pub dim: usize,
    pub hc_mult: usize,
    /// rms_norm_eps (the gate's norm epsilon, used as f32)
    pub norm_eps: f64,
    pub layer_ids: Vec<usize>,
    pub max_ngram: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    /// engram_vocab_size: every order's primes start above it
    pub vocab_size: i64,
    pub pad_token_id: usize,
    pub compressed_vocab_size: usize,
    pub num_embeddings: Vec<i64>,
    /// one per Engram layer, in `layer_ids` order
    pub tables: Vec<TableFiles>,
}

/// oMLX's token normalizer: tokens that normalize alike share a compressed id.
fn normalizer() -> Result<Sequence> {
    // a private-use char, so a token that is exactly one space survives Strip()
    const SENTINEL: &str = "\u{E000}";
    let re = |p: &str| tokenizers::normalizers::replace::ReplacePattern::Regex(p.to_owned());
    let err = |e| anyhow!("Engram normalizer: {e}");
    Ok(Sequence::new(vec![
        NFKC.into(),
        NFD.into(),
        StripAccents.into(),
        Lowercase.into(),
        Replace::new(re(r"[ \t\r\n]+"), " ").map_err(err)?.into(),
        Replace::new(re(r"^ $"), SENTINEL).map_err(err)?.into(),
        Strip::new(true, true).into(),
        Replace::new(SENTINEL, " ").map_err(err)?.into(),
    ]))
}

pub(crate) type TokenMap = fn(&Path) -> Result<(Vec<i64>, usize)>;
/// (lookup token id -> compressed id, compressed vocab size) for `tokenizer.json`, as `build_compressed_token_map`:
/// each id decoded alone (no cleanup); a text with U+FFFD (a partial UTF-8 byte token) is keyed by its raw token,
/// any other by its normalized form (or the text itself when that is empty); new ids in first-seen order.
/// Python iterates `range(len(tokenizer))`; for DeepSeek-V4.1's tokenizer that is 129280, the Rust tokenizer's
/// `get_vocab_size(true)` (the sha test pins the result).
pub(crate) fn compressed_token_map(tokenizer_json: &Path) -> Result<(Vec<i64>, usize)> {
    let tok = Tokenizer::from_file(tokenizer_json)
        .map_err(|e| anyhow!("{}: {e}", tokenizer_json.display()))?;
    let norm = normalizer()?;
    let n = u32::try_from(tok.get_vocab_size(true))?;
    // Python keys a dict by str or None (id_to_token of a hole): the raw-token and normalized keys share one space.
    let mut ids: HashMap<Option<String>, i64> = HashMap::new();
    let mut map = Vec::with_capacity(n as usize);
    for id in 0..n {
        let text = tok
            .decode(&[id], false)
            .map_err(|e| anyhow!("decode token {id}: {e}"))?;
        let key = if text.contains('\u{FFFD}') {
            tok.id_to_token(id)
        } else {
            let mut s = NormalizedString::from(text.as_str());
            norm.normalize(&mut s)
                .map_err(|e| anyhow!("normalize token {id}: {e}"))?;
            Some(if s.get().is_empty() {
                text
            } else {
                s.get().to_owned()
            })
        };
        let next = ids.len() as i64;
        map.push(*ids.entry(key).or_insert(next));
    }
    Ok((map, ids.len()))
}

/// The n-gram hash constants of `NgramHash.__init__` (L layers, D = max_ngram - 1 orders, H heads).
pub(crate) struct HashConsts {
    pub token_map: Vec<i64>,
    /// [L, D + 1]
    pub multipliers: Vec<i64>,
    /// [L, D, H]
    pub primes: Vec<i64>,
    /// [L, D * H]: the exclusive cumsum of each layer's primes
    pub offsets: Vec<i64>,
    pub pad_id: i64,
    pub layers: usize,
    pub depth: usize,
    pub heads: usize,
}

fn is_prime(n: i64) -> bool {
    n >= 2 && (2..=n.isqrt()).all(|d| n % d != 0)
}

impl HashConsts {
    pub(crate) fn new(cfg: &EngramCfg, token_map: Vec<i64>) -> Result<Self> {
        let (layers, heads) = (cfg.layer_ids.len(), cfg.n_heads);
        ensure!(
            layers > 0 && cfg.max_ngram >= 2 && heads > 0 && cfg.vocab_size > 0,
            "Engram: {layers} layers, max n-gram {}, {heads} heads, vocab {}",
            cfg.max_ngram,
            cfg.vocab_size
        );
        ensure!(
            cfg.num_embeddings.len() == layers,
            "Engram: {} num_embeddings for {layers} layers",
            cfg.num_embeddings.len()
        );
        let depth = cfg.max_ngram - 1;
        let vocab = token_map.iter().max().map_or(0, |m| m + 1);
        ensure!(
            vocab == cfg.compressed_vocab_size as i64,
            "Engram compressed vocabulary mismatch: {vocab}, config {}",
            cfg.compressed_vocab_size
        );
        let pad_id = *token_map
            .get(cfg.pad_token_id)
            .ok_or_else(|| anyhow!("Engram pad token {} outside the map", cfg.pad_token_id))?;
        // rng.integers(0, bound, D + 1, dtype=int64) * 2 + 1
        let bound = ((i64::MAX / vocab) / 2).max(1);
        let mut primes = Vec::with_capacity(layers * depth * heads);
        let mut multipliers = Vec::with_capacity(layers * (depth + 1));
        let mut seen = HashSet::new(); // shared across layers
        for &layer in &cfg.layer_ids {
            for _ in 0..depth {
                let mut current = cfg.vocab_size - 1;
                for _ in 0..heads {
                    current += 1;
                    while !is_prime(current) || seen.contains(&current) {
                        current += 1;
                    }
                    seen.insert(current);
                    primes.push(current);
                }
            }
            let mut rng = Pcg64::new(10007 * layer as u64);
            for _ in 0..=depth {
                multipliers.push(rng.integers(bound as u64)? as i64 * 2 + 1);
            }
        }
        let mut offsets = Vec::with_capacity(primes.len());
        for (l, ps) in primes.chunks(depth * heads).enumerate() {
            let mut acc = 0i64;
            for &p in ps {
                offsets.push(acc);
                acc += p;
            }
            ensure!(
                acc == cfg.num_embeddings[l],
                "Engram table rows do not match the official prime layout: layer {} primes sum to {acc}, \
                 num_embeddings {}",
                cfg.layer_ids[l],
                cfg.num_embeddings[l]
            );
        }
        Ok(Self {
            token_map,
            multipliers,
            primes,
            offsets,
            pad_id,
            layers,
            depth,
            heads,
        })
    }

    /// The CPU-stream hash of these constants. `prefetch`: the tables, one per layer, whose rows' pages the hash
    /// advises as soon as it knows them, or none.
    pub(crate) fn hasher(&self, prefetch: &[&EngramRows]) -> Result<EngramHasher> {
        EngramHasher::new(
            &self.token_map,
            &self.multipliers,
            &self.primes,
            &self.offsets,
            self.pad_id,
            i32::try_from(self.layers)?,
            i32::try_from(self.depth)?,
            i32::try_from(self.heads)?,
            prefetch,
        )
    }
}

/// NumPy's SeedSequence(seed).generate_state(4, uint64) (numpy/random/bit_generator.pyx, pool size 4).
fn seed_sequence_state(seed: u64) -> [u64; 4] {
    const INIT_A: u32 = 0x43b0_d7e5;
    const MULT_A: u32 = 0x931e_8875;
    const INIT_B: u32 = 0x8b51_f9dd;
    const MULT_B: u32 = 0x58f3_8ded;
    const MIX_MULT_L: u32 = 0xca01_f9dd;
    const MIX_MULT_R: u32 = 0x4973_f715;
    const XSHIFT: u32 = 16;
    // the seed as little-endian u32 words, at least one
    let mut entropy = vec![seed as u32];
    let mut rest = seed >> 32;
    while rest > 0 {
        entropy.push(rest as u32);
        rest >>= 32;
    }
    let mut hash_const = INIT_A;
    let mut hashmix = |value: u32| {
        let mut v = value ^ hash_const;
        hash_const = hash_const.wrapping_mul(MULT_A);
        v = v.wrapping_mul(hash_const);
        v ^ (v >> XSHIFT)
    };
    let mix = |x: u32, y: u32| {
        let r = MIX_MULT_L
            .wrapping_mul(x)
            .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
        r ^ (r >> XSHIFT)
    };
    let mut pool = [0u32; 4];
    for (i, p) in pool.iter_mut().enumerate() {
        *p = hashmix(entropy.get(i).copied().unwrap_or(0));
    }
    for src in 0..4 {
        for dst in 0..4 {
            if src != dst {
                let h = hashmix(pool[src]);
                pool[dst] = mix(pool[dst], h);
            }
        }
    }
    for &e in entropy.iter().skip(4) {
        for p in pool.iter_mut() {
            *p = mix(*p, hashmix(e));
        }
    }
    let mut hash_const = INIT_B;
    let mut words = [0u32; 8];
    for (i, w) in words.iter_mut().enumerate() {
        let mut v = pool[i % 4] ^ hash_const;
        hash_const = hash_const.wrapping_mul(MULT_B);
        v = v.wrapping_mul(hash_const);
        *w = v ^ (v >> XSHIFT);
    }
    std::array::from_fn(|i| u64::from(words[2 * i]) | (u64::from(words[2 * i + 1]) << 32))
}

/// NumPy's PCG64 (XSL-RR 128/64) as `np.random.default_rng(seed)` builds it.
struct Pcg64 {
    state: u128,
    inc: u128,
}

impl Pcg64 {
    const MULT: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

    fn new(seed: u64) -> Self {
        let s = seed_sequence_state(seed);
        let initstate = (u128::from(s[0]) << 64) | u128::from(s[1]);
        let initseq = (u128::from(s[2]) << 64) | u128::from(s[3]);
        // pcg_setseq_128_srandom_r
        let mut r = Self {
            state: 0,
            inc: (initseq << 1) | 1,
        };
        r.step();
        r.state = r.state.wrapping_add(initstate);
        r.step();
        r
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(Self::MULT).wrapping_add(self.inc);
    }

    fn next_u64(&mut self) -> u64 {
        self.step();
        let x = ((self.state >> 64) as u64) ^ (self.state as u64);
        x.rotate_right((self.state >> 122) as u32)
    }

    /// `Generator.integers(0, high, dtype=int64)` for one value: random_bounded_uint64 with rng = high - 1, which
    /// for rng > 2^32 - 1 draws with Lemire's method (bounded_lemire_uint64). The 32-bit buffered draw of smaller
    /// ranges is not ported (a compressed vocab above ~10^9 would need it).
    fn integers(&mut self, high: u64) -> Result<u64> {
        ensure!(
            high - 1 > u64::from(u32::MAX),
            "NumPy bounded draw below {high}: only the 64-bit Lemire path is ported"
        );
        let rng_excl = high; // rng + 1
        let mut m = u128::from(self.next_u64()) * u128::from(rng_excl);
        if (m as u64) < rng_excl {
            let threshold = (u64::MAX - (high - 1)) % rng_excl;
            while (m as u64) < threshold {
                m = u128::from(self.next_u64()) * u128::from(rng_excl);
            }
        }
        Ok((m >> 64) as u64)
    }
}

/// Where an Engram table's tensors lie in its safetensors file (`EngramRows::open`'s arguments).
pub(crate) struct TableSpec {
    pub path: PathBuf,
    /// weights: (byte offset, rows, bytes per row)
    pub w: (i64, i64, i64),
    /// E8M0 scales: (byte offset, rows, bytes per row)
    pub s: (i64, i64, i64),
}

/// The safetensors header of `path`: (data start, JSON).
fn safetensors_header(path: &Path) -> Result<(i64, serde_json::Value)> {
    let mut f = std::fs::File::open(path)?;
    let mut n = [0u8; 8];
    f.read_exact(&mut n)?;
    let n = u64::from_le_bytes(n);
    ensure!(n <= 100 << 20, "safetensors header of {n} bytes");
    let mut buf = vec![0u8; n as usize];
    f.read_exact(&mut buf)?;
    Ok((8 + n as i64, serde_json::from_slice(&buf)?))
}

/// Finds and checks one table: float8 E4M3 rows of `head_dim` bytes with E8M0 scales for each 32, both in one file
/// (the reference runtime's EngramRows reads both through one mmap), at least `min_rows` rows.
pub(crate) fn table(
    model_dir: &Path,
    files: &TableFiles,
    head_dim: usize,
    min_rows: i64,
) -> Result<TableSpec> {
    ensure!(
        files.weight_file == files.scale_file,
        "Engram table {}: weights in {}, scales in {}; they must share a file",
        files.weight_key,
        files.weight_file,
        files.scale_file
    );
    let path = model_dir.join(&files.weight_file);
    let ctx = || path.display().to_string();
    let (start, header) = safetensors_header(&path).with_context(ctx)?;
    let tensor = |key: &str, dtype: &str| -> Result<(i64, i64, i64)> {
        let t = header
            .get(key)
            .ok_or_else(|| anyhow!("{}: no tensor {key}", ctx()))?;
        let dt = t["dtype"].as_str().unwrap_or_default();
        ensure!(
            dt.starts_with(dtype),
            "{}: {key} is {dt}, not {dtype}",
            ctx()
        );
        let ints = |field: &str| -> Vec<i64> {
            t[field]
                .as_array()
                .map(|a| a.iter().filter_map(|v| v.as_i64()).collect())
                .unwrap_or_default()
        };
        let (shape, offs) = (ints("shape"), ints("data_offsets"));
        ensure!(
            shape.len() == 2
                && offs.len() == 2
                && shape[0].checked_mul(shape[1]) == Some(offs[1] - offs[0]),
            "{}: {key} has shape {shape:?} and data offsets {offs:?}",
            ctx()
        );
        Ok((start + offs[0], shape[0], shape[1]))
    };
    let w = tensor(&files.weight_key, "F8_E4M3")?;
    let s = tensor(&files.scale_key, "F8_E8M0")?;
    ensure!(
        w.1 == s.1 && w.1 >= min_rows,
        "{}: {} weight rows, {} scale rows, {min_rows} needed",
        ctx(),
        w.1,
        s.1
    );
    ensure!(
        w.2 == head_dim as i64 && w.2 == 32 * s.2,
        "{}: rows of {} weights and {} scales for head_dim {head_dim}",
        ctx(),
        w.2,
        s.2
    );
    Ok(TableSpec { path, w, s })
}

/// Table rows as the model reads them (`storage.decode_rows`): weights u8 [N, W] (E4M3) and scales f32 [N, W / 32]
/// -> bf16 [1, N * W]: fp8 -> f32, times each group of 32's scale in f32, rounded to bf16 once.
pub(crate) fn decode_rows(w: &Array, s: &Array) -> Result<Array> {
    let (ws, ss) = (w.shape(), s.shape());
    ensure!(
        ws.len() == 2 && ss.len() == 2 && ws[0] == ss[0] && ws[1] == 32 * ss[1],
        "Engram rows {ws:?} with scales {ss:?}"
    );
    let (n, groups) = (ws[0], ss[1]);
    let v = ops::reshape(&ops::from_fp8(w, Dtype::F32)?, &[n, groups, 32])?;
    let v = ops::multiply(&v, &ops::reshape(s, &[n, groups, 1])?)?;
    ops::astype(&ops::reshape(&v, &[1, n * ws[1]])?, Dtype::BF16)
}

/// One Engram layer on rank r of `size`: this rank's slice of wkv and of the gate weight.
pub(crate) struct EngramLayer {
    pub(crate) rank: usize,
    /// streams whose gates this rank computes: hc / size
    pub(crate) per: usize,
    pub(crate) hc: usize,
    pub(crate) dim: usize,
    /// wkv rows of streams [r per, (r + 1) per), then the value rows: MXFP8 u32 [(per + 1) dim, k / 4], u8 scales
    pub(crate) w: Array,
    pub(crate) s: Array,
    /// (q_weight.f32 * k_weight.f32)[r per .. (r + 1) per]: f32 [per, dim]
    pub(crate) weight: Array,
    /// sigmoid(0.001) through MLX: the gate where dot == 0
    pub(crate) ungated: Array,
    pub(crate) eps: f32,
    /// dim^-0.5, computed in f64 as Python does, then f32
    pub(crate) scale: f32,
}

fn scalar(v: f32) -> Array {
    Array::from_slice(&[v], &[])
}

impl EngramLayer {
    /// `wkv_w` u32 [(hc + 1) dim, k / 4] and `wkv_s` u8 [(hc + 1) dim, k / 32] (MXFP8, k = D H head_dim), `q`, `k`
    /// [hc, dim]: the checkpoint tensors of one Engram layer. Slices, concatenates and evaluates this rank's part.
    pub(crate) fn new(
        cfg: &EngramCfg,
        rank: usize,
        size: usize,
        wkv_w: &Array,
        wkv_s: &Array,
        q: &Array,
        k: &Array,
    ) -> Result<Self> {
        let (dim, hc) = (cfg.dim, cfg.hc_mult);
        ensure!(
            size > 0 && rank < size && hc % size == 0 && 4 * hc <= dim,
            "Engram split: hc_mult {hc}, dim {dim}, rank {rank} of {size}"
        );
        let per = hc / size;
        let k_in = (cfg.max_ngram - 1) * cfg.n_heads * cfg.head_dim;
        let n = (hc + 1) * dim;
        ensure!(
            i32::try_from(n).is_ok() && k_in.is_multiple_of(32),
            "Engram wkv of {n} x {k_in}"
        );
        let (ni, ki, di) = (n as i32, k_in as i32, dim as i32);
        let want = |a: &Array, dt: Dtype, shape: &[i32], what: &str| {
            ensure!(
                a.dtype() == dt && a.shape() == shape,
                "Engram {what} is {:?} {:?}, not {dt:?} {shape:?}",
                a.dtype(),
                a.shape()
            );
            Ok(())
        };
        want(wkv_w, Dtype::U32, &[ni, ki / 4], "wkv weight")?;
        want(wkv_s, Dtype::U8, &[ni, ki / 32], "wkv scales")?;
        want(q, q.dtype(), &[hc as i32, di], "q_weight")?;
        want(k, k.dtype(), &[hc as i32, di], "k_weight")?;
        let (lo, hi) = ((rank * per * dim) as i32, ((rank + 1) * per * dim) as i32);
        let value = (hc * dim) as i32;
        let mine = |a: &Array| -> Result<Array> {
            let cols = a.shape()[1];
            ops::concatenate(
                &[
                    &ops::slice(a, &[lo, 0], &[hi, cols], &[1, 1])?,
                    &ops::slice(a, &[value, 0], &[ni, cols], &[1, 1])?,
                ],
                0,
            )
        };
        let (w, s) = (mine(wkv_w)?, mine(wkv_s)?);
        let weight = ops::multiply(&ops::astype(q, Dtype::F32)?, &ops::astype(k, Dtype::F32)?)?;
        let (r0, r1) = ((rank * per) as i32, ((rank + 1) * per) as i32);
        let weight = ops::slice(&weight, &[r0, 0], &[r1, di], &[1, 1])?;
        let ungated = ops::sigmoid(&scalar(0.001))?;
        eval(&[&w, &s, &weight, &ungated])?;
        Ok(Self {
            rank,
            per,
            hc,
            dim,
            w,
            s,
            weight,
            ungated,
            eps: cfg.norm_eps as f32,
            scale: (dim as f64).powf(-0.5) as f32,
        })
    }

    /// rows bf16 [1, k] -> (key [1, per dim], value [1, dim]): oMLX's QuantizedProjection for one row (fp8
    /// activation, then MXFP8 quantized_matmul; mxfp8_gemv declines n > 8192) on this rank's wkv rows.
    pub(crate) fn project(&self, rows: &Array, act: &Fp8Act) -> Result<(Array, Array)> {
        let x = act.call(rows)?;
        let q = Quantized {
            w: &self.w,
            scales: &self.s,
            biases: None,
            group_size: 32,
            bits: 8,
            mode: "mxfp8",
        };
        let kv = ops::quantized_matmul(&x, &q, true)?;
        let mut parts = ops::split_at(&kv, &[(self.per * self.dim) as i32], -1)?;
        let value = parts.pop().expect("two parts");
        Ok((parts.pop().expect("two parts"), value))
    }

    /// This rank's gates (engram_layer.combine's ops, in its order) for the residual h bf16 [hc, dim], as payload
    /// bf16 [1, dim]: the f32 gates' little-endian bytes as integers in slots [4 per r, 4 per (r + 1)), -0.0
    /// elsewhere.
    pub(crate) fn gate_payload(&self, h: &Array, key: &Array) -> Result<Array> {
        let (per, dim) = (self.per as i32, self.dim as i32);
        let r = self.rank as i32;
        let x = ops::astype(
            &ops::slice(h, &[r * per, 0], &[(r + 1) * per, dim], &[1, 1])?,
            Dtype::F32,
        )?;
        let key = ops::reshape(&ops::astype(key, Dtype::F32)?, &[per, dim])?;
        let eps = scalar(self.eps);
        let norm = |a: &Array| -> Result<Array> {
            ops::rsqrt(&ops::add(
                &ops::mean(&ops::multiply(a, a)?, &[-1], false)?,
                &eps,
            )?)
        };
        let inv = ops::multiply(&norm(&x)?, &norm(&key)?)?;
        let prod = ops::multiply(&ops::multiply(&x, &self.weight)?, &key)?;
        let dot = ops::multiply(
            &ops::multiply(&ops::sum(&prod, &[-1], false)?, &inv)?,
            &scalar(self.scale),
        )?;
        let mag = ops::sqrt(&ops::maximum(&ops::abs(&dot)?, &scalar(1e-6))?)?;
        let gate = ops::sigmoid(&ops::multiply(&ops::sign(&dot)?, &mag)?)?;
        let gate = ops::where_(&ops::equal(&dot, &scalar(0.0))?, &self.ungated, &gate)?;
        let bytes = ops::astype(&ops::view(&gate, Dtype::U8)?, Dtype::BF16)?;
        let neg0 = ops::full(&[dim], -0.0, Dtype::BF16)?;
        let (a, b) = (4 * per * r, 4 * per * (r + 1));
        let payload = ops::concatenate(
            &[
                &ops::slice(&neg0, &[0], &[a], &[1])?,
                &bytes,
                &ops::slice(&neg0, &[b], &[dim], &[1])?,
            ],
            0,
        )?;
        ops::reshape(&payload, &[1, dim])
    }

    /// The Engram output bf16 [hc, dim] from the residual h, this rank's value [1, dim] and the summed payloads
    /// [1, dim] (all ranks' gates): h + gate[:, None] value[None, :] in f32, rounded once.
    pub(crate) fn residual(&self, h: &Array, value: &Array, summed: &Array) -> Result<Array> {
        let (hc, dim) = (self.hc as i32, self.dim as i32);
        let bytes = ops::slice(summed, &[0, 0], &[1, 4 * hc], &[1, 1])?;
        let gate = ops::view(
            &ops::reshape(&ops::astype(&bytes, Dtype::U8)?, &[4 * hc])?,
            Dtype::F32,
        )?;
        let x = ops::astype(h, Dtype::F32)?;
        let gv = ops::multiply(
            &ops::reshape(&gate, &[hc, 1])?,
            &ops::reshape(&ops::astype(value, Dtype::F32)?, &[1, dim])?,
        )?;
        ops::astype(&ops::add(&x, &gv)?, Dtype::BF16)
    }

    /// The layer's Engram for one decode token: h bf16 [hc, dim], rows bf16 [1, k]; one `comm.sum_partial`.
    pub(crate) fn forward(
        &self,
        h: &Array,
        rows: &Array,
        act: &Fp8Act,
        comm: &dyn Collective,
    ) -> Result<Array> {
        ensure!(
            h.dtype() == Dtype::BF16 && h.shape() == [self.hc as i32, self.dim as i32],
            "Engram residual is {:?} {:?}, not bf16 [{}, {}]",
            h.dtype(),
            h.shape(),
            self.hc,
            self.dim
        );
        let (key, value) = self.project(rows, act)?;
        let summed = comm.sum_partial(&self.gate_payload(h, &key)?)?;
        self.residual(h, &value, &summed)
    }
}

/// The Engram of one decode step: each Engram layer's decoded rows bf16 [1, D H head_dim], in layer order.
pub(crate) struct Step {
    rows: Vec<Array>,
}

/// One mapping and retained-row budget per table, shared with prefill and verify.
pub(crate) fn open_tables(cfg: &EngramCfg, model_dir: &Path) -> Result<Arc<[EngramRows]>> {
    let cap = leo_tp::engram::RETAINED_BYTES / cfg.tables.len().max(1);
    cfg.tables
        .iter()
        .zip(&cfg.num_embeddings)
        .map(|(f, &n)| {
            let t = table(model_dir, f, cfg.head_dim, n)?;
            EngramRows::open_retained(&t.path, t.w, t.s, cap)
        })
        .collect::<Result<Arc<_>>>()
}
/// The decode Engram: the hash, the tables and every Engram layer of this rank.
pub(crate) struct Engram {
    /// The hash that also advises the pages of every table's rows, for the row reads of a plain decode step.
    pub(crate) hasher: EngramHasher,
    /// The same hash without page advice: where no row is read (a rollback's history), and where each table's row op alone
    /// advises its rows, one table after the other (the verify, `dspark::verify::engram`, and several streams at once,
    /// `batch::engram`).
    pub(crate) hash_only: EngramHasher,
    pub(crate) tables: Arc<[EngramRows]>,
    pub(crate) layer_ids: Vec<usize>,
    pub(crate) layers: Vec<EngramLayer>,
    pub(crate) act: Fp8Act,
    /// The verify's and the batched step's gate and residual (`dspark::verify::engram`).
    pub(crate) fold: VerifyEngram,
    pub(crate) depth: usize,
    pub(crate) vocab: usize,
}

impl Engram {
    /// The token map and tables from `model_dir` (tokenizer.json, engram/*.safetensors on SSD), each Engram
    /// layer's `language_model.layers.{l}.engram.{wkv.weight, wkv.scales, q_weight, k_weight}` from `w`.
    pub(crate) fn load(
        cfg: &EngramCfg,
        model_dir: &Path,
        w: &dyn WeightSource,
        comm: &dyn Collective,
        token_map: TokenMap,
    ) -> Result<Self> {
        let (map, _) = token_map(&model_dir.join("tokenizer.json"))?;
        let c = HashConsts::new(cfg, map)?;
        ensure!(
            cfg.tables.len() == c.layers,
            "Engram: {} tables for {} layers",
            cfg.tables.len(),
            c.layers
        );
        let tables = open_tables(cfg, model_dir)?;
        let prefetch: Vec<&EngramRows> = tables.iter().collect();
        let hasher = c.hasher(&prefetch)?;
        let hash_only = c.hasher(&[])?;
        let layers = cfg
            .layer_ids
            .iter()
            .map(|&l| {
                let get = |n: &str| w.get(&format!("language_model.layers.{l}.engram.{n}"));
                EngramLayer::new(
                    cfg,
                    comm.rank(),
                    comm.size(),
                    &get("wkv.weight")?,
                    &get("wkv.scales")?,
                    &get("q_weight")?,
                    &get("k_weight")?,
                )
                .with_context(|| format!("Engram layer {l}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let fold = VerifyEngram::new(cfg.hc_mult, cfg.dim, cfg.norm_eps as f32)?;
        if let Some(ly) = layers.first() {
            fold.warm(ly)?;
        }
        Ok(Self {
            hasher,
            hash_only,
            tables,
            layer_ids: cfg.layer_ids.clone(),
            layers,
            act: Fp8Act::new()?,
            fold,
            depth: c.depth,
            vocab: c.token_map.len(),
        })
    }

    /// Starts a decode step's Engram (before layer 0, so the SSD reads overlap it): (new history i64 [1, D], the
    /// step's rows). `token`: one u32, possibly lazy (the hash, a CPU-stream op, reads it when it is ready); it must
    /// lie inside the token map (`vocab`), which the caller checks (the reference op aborts on one outside). `history`
    /// is the cache's [1, D] compressed ids, None for a fresh cache (all -1). The hash, the row reads and the history
    /// are submitted to evaluation here; nothing waits.
    pub(crate) fn prepare(&self, token: &Array, history: Option<&Array>) -> Result<(Array, Step)> {
        let fresh;
        let history = match history {
            Some(h) => h,
            None => {
                fresh = Array::from_slice(&vec![-1i64; self.depth], &[1, self.depth as i32]);
                &fresh
            }
        };
        let (new_history, ids) = self.hasher.call(&ops::reshape(token, &[1, 1])?, history)?;
        let mut raw = Vec::with_capacity(2 * ids.len());
        let mut rows = Vec::with_capacity(ids.len());
        for (ids, t) in ids.iter().zip(self.tables.iter()) {
            let (w, s) = t.call(ids)?;
            rows.push(decode_rows(&w, &s)?);
            raw.extend([w, s]);
        }
        let mut submit = vec![&new_history];
        submit.extend(&ids);
        submit.extend(&raw);
        async_eval(&submit)?;
        Ok((new_history, Step { rows }))
    }

    /// Engram layer `layer`'s output for the residual h bf16 [hc, dim].
    pub(crate) fn run(
        &self,
        layer: usize,
        h: &Array,
        step: &Step,
        comm: &dyn Collective,
    ) -> Result<Array> {
        let Some(i) = self.layer_ids.iter().position(|&l| l == layer) else {
            bail!("layer {layer} has no Engram")
        };
        self.layers[i].forward(h, &step.rows[i], &self.act, comm)
    }
}

#[cfg(test)]
mod tests {
    //! Expected values were printed once with oMLX's Python environment (numpy 2.3.5, tokenizers 0.23.3, transformers
    //! 5.22.2):
    //!
    //! ```sh
    //! # in an oMLX checkout with its venv; M is the reduced model's directory
    //! PY() { .venv/bin/python -c "$PRE
    //! $1"; }
    //! PRE='import hashlib, json, numpy as np; from types import SimpleNamespace as N
    //! from transformers import AutoTokenizer; from omlx.patches.deepseek_v41.engram import NgramHash, build_compressed_token_map
    //! M = "<reduced model dir>"; tok = AutoTokenizer.from_pretrained(M); m, n = build_compressed_token_map(tok)
    //! c = json.load(open(M + "/config.json"))["text_config"]
    //! cfg = lambda v, e: N(engram_compressed_vocab_size=n, engram_pad_id=c["engram_pad_token_id"], engram_layer_ids=c["engram_layer_ids"], engram_max_ngram_size=4, engram_vocab_size=v, engram_n_heads=8, engram_num_embeddings=e)
    //! h = NgramHash(cfg(1000, [25874, 30058]), m); hr = NgramHash(cfg(16000000, [384006168, 384016682]), m)'
    //! ```
    //!
    //! Each constant below names the `PY '<statement>'` that printed it. The reduced model's data is required: a
    //! missing file fails the test.

    use super::*;
    use crate::fixtures::json;
    use crate::kernels::ffn::tests::bf16;
    use leo_mlx::test::gpu_lock;
    use leo_tp::Identity;
    use sha2::{Digest, Sha256};
    use std::sync::OnceLock;

    fn model_dir() -> PathBuf {
        leo_paths::reduced_model()
    }

    /// The reduced model's Engram config (what the loader passes).
    fn cfg() -> EngramCfg {
        let j = json(&model_dir().join("config.json"));
        let t = &j["text_config"];
        let u = |k: &str| t[k].as_u64().unwrap_or_else(|| panic!("text_config.{k}")) as usize;
        let list = |k: &str| -> Vec<i64> {
            t[k].as_array()
                .unwrap_or_else(|| panic!("text_config.{k}"))
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect()
        };
        let layer_ids: Vec<usize> = list("engram_layer_ids")
            .iter()
            .map(|&l| l as usize)
            .collect();
        let tables = layer_ids
            .iter()
            .map(|l| {
                let e = &j["omlx_deepseek_v41"]["engram_tables"]
                    [format!("language_model.layers.{l}.engram.embed")];
                let s = |k: &str| e[k].as_str().unwrap_or_else(|| panic!("{k}")).to_owned();
                TableFiles {
                    weight_file: s("weight_file"),
                    weight_key: s("weight_key"),
                    scale_file: s("scale_file"),
                    scale_key: s("scale_key"),
                }
            })
            .collect();
        EngramCfg {
            dim: u("hidden_size"),
            hc_mult: u("hc_mult"),
            norm_eps: t["rms_norm_eps"].as_f64().unwrap(),
            layer_ids,
            max_ngram: u("engram_max_ngram_size"),
            n_heads: u("engram_n_heads"),
            head_dim: u("engram_head_dim"),
            vocab_size: u("engram_vocab_size") as i64,
            pad_token_id: u("engram_pad_token_id"),
            compressed_vocab_size: u("engram_compressed_vocab_size"),
            num_embeddings: list("engram_num_embeddings"),
            tables,
        }
    }

    fn token_map() -> &'static (Vec<i64>, usize) {
        static MAP: OnceLock<(Vec<i64>, usize)> = OnceLock::new();
        MAP.get_or_init(|| compressed_token_map(&model_dir().join("tokenizer.json")).unwrap())
    }

    fn consts() -> HashConsts {
        HashConsts::new(&cfg(), token_map().0.clone()).unwrap()
    }

    /// NgramHash.__call__ for one row (engram.py:112-133), the oracle of the bridge's hash: (ids per layer
    /// [T * D * H], new history).
    fn ngram_hash(c: &HashConsts, history: &[i64], tokens: &[u32]) -> (Vec<Vec<i64>>, Vec<i64>) {
        let (d, h) = (c.depth, c.heads);
        let mut joined = history.to_vec();
        joined.extend(tokens.iter().map(|&t| c.token_map[t as usize]));
        let ids = (0..c.layers)
            .map(|l| {
                let m = &c.multipliers[l * (d + 1)..(l + 1) * (d + 1)];
                let mut out = Vec::new();
                for t in 0..tokens.len() {
                    let mut blocked = false;
                    let look: Vec<i64> = (0..=d)
                        .map(|s| {
                            let src = joined[d + t - s];
                            blocked |= src == -1;
                            if blocked { c.pad_id } else { src }
                        })
                        .collect();
                    let mut rolling = look[0].wrapping_mul(m[0]);
                    for s in 1..=d {
                        rolling ^= look[s].wrapping_mul(m[s]);
                        for k in 0..h {
                            let p = c.primes[(l * d + s - 1) * h + k];
                            out.push(
                                rolling.rem_euclid(p) + c.offsets[l * d * h + (s - 1) * h + k],
                            );
                        }
                    }
                }
                out
            })
            .collect();
        (ids, joined[tokens.len()..].to_vec())
    }

    /// splitmix64
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        fn uniform(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }

        fn normal(&mut self) -> f32 {
            let (u, v) = (1.0 - self.uniform(), self.uniform());
            ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
        }
    }

    fn shards() -> crate::fixtures::Weights {
        crate::fixtures::Weights::reduced().unwrap()
    }

    /// The bits of a bf16 array.
    fn bits(a: &Array) -> Vec<u16> {
        assert_eq!(a.dtype(), Dtype::BF16);
        ops::view(&ops::contiguous(a).unwrap(), Dtype::U16)
            .unwrap()
            .to_vec::<u16>()
            .unwrap()
    }

    // ---- step 1: host constants ----

    #[test]
    fn token_map_matches_omlx() {
        let (map, n) = token_map();
        // PY 'print(len(tok), n, hashlib.sha256(np.asarray(m, "<i8").tobytes()).hexdigest(), m[-4:], h.pad_id)'
        // -> 129280 99092 26b9be29...c496 [99088, 99089, 99090, 99091] 2
        // (len(tok) == backend.get_vocab_size(True) == 129280; without added tokens 128000)
        assert_eq!(map.len(), 129280);
        assert_eq!(*n, 99092);
        assert_eq!(*n, cfg().compressed_vocab_size);
        let bytes: Vec<u8> = map.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sha: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            sha,
            "26b9be2936d236a124ba318a998c417bc7032e3e92a3107fe98deee49f1dc496"
        );
        assert_eq!(map[map.len() - 4..], [99088, 99089, 99090, 99091]);
        assert_eq!(consts().pad_id, 2);
    }

    #[test]
    fn numpy_seed_sequence_and_pcg64() {
        // PY 'print(np.random.SeedSequence(10007).generate_state(4, np.uint64).tolist())'
        assert_eq!(
            seed_sequence_state(10007),
            [
                8634291315755388167,
                11042498673593962405,
                15418481100450270793,
                9041516862649747678
            ]
        );
        // PY 'print(np.random.PCG64(10007).random_raw(3).tolist())'
        let mut r = Pcg64::new(10007);
        let raw: Vec<u64> = (0..3).map(|_| r.next_u64()).collect();
        assert_eq!(
            raw,
            [
                15187255322829266483,
                959186003677246517,
                7126631698937927467
            ]
        );
        // the 32-bit draw is not ported: refused, never silently wrong
        assert!(Pcg64::new(1).integers(1 << 32).is_err());
        assert!(Pcg64::new(1).integers((1 << 32) + 1).is_ok());
    }

    #[test]
    fn multipliers_primes_offsets_match_numpy() {
        let c = consts();
        assert_eq!((c.layers, c.depth, c.heads), (2, 3, 8));
        // PY 'print(h.multipliers.tolist())' (and hr.multipliers: the same; they depend on the vocab only)
        let mult = [
            76632096046245,
            4839876093313,
            35959672319349,
            73987337458391,
            67716810739261,
            51510806800915,
            30921347202721,
            82619226485591,
        ];
        assert_eq!(c.multipliers, mult);
        // PY 'print(h.primes[0][0][:3].tolist(), int(h.primes[1][2][-1]))'
        assert_eq!(c.primes[..3], [1009, 1013, 1019]);
        assert_eq!(*c.primes.last().unwrap(), 1321);
        // PY 'print(h.offsets.tolist())'
        let offsets = [
            0, 1009, 2022, 3041, 4062, 5093, 6126, 7165, 8214, 9265, 10326, 11389, 12458, 13545,
            14636, 15729, 16826, 17929, 19038, 20155, 21278, 22407, 23558, 24711, 0, 1171, 2352,
            3539, 4732, 5933, 7146, 8363, 9586, 10815, 12046, 13283, 14532, 15791, 17068, 18347,
            19630, 20919, 22210, 23507, 24808, 26111, 27418, 28737,
        ];
        assert_eq!(c.offsets, offsets);
    }

    #[test]
    fn primes_sum_to_num_embeddings() {
        let map = &token_map().0;
        let c = consts(); // HashConsts::new checks the sums
        for (l, ps) in c.primes.chunks(24).enumerate() {
            assert_eq!(ps.iter().sum::<i64>(), cfg().num_embeddings[l]);
        }
        // the real model's values
        let mut real = cfg();
        real.vocab_size = 16_000_000;
        real.num_embeddings = vec![384006168, 384016682];
        let r = HashConsts::new(&real, map.clone()).unwrap();
        // PY 'print(hr.primes[0][0][:3].tolist(), int(hr.primes[1][2][-1]), hr.multipliers.tolist())'
        assert_eq!(r.primes[..3], [16000057, 16000079, 16000081]);
        assert_eq!(*r.primes.last().unwrap(), 16000889);
        assert_eq!(r.multipliers, c.multipliers);
        // both validations
        let mut bad = cfg();
        bad.num_embeddings[1] += 1;
        assert!(HashConsts::new(&bad, map.clone()).is_err());
        let mut bad = cfg();
        bad.compressed_vocab_size += 1;
        assert!(HashConsts::new(&bad, map.clone()).is_err());
    }

    #[test]
    fn table_headers() {
        let c = cfg();
        // python3: struct.unpack("<Q") header length 656 in both files; data_offsets from the JSON
        let want = [
            (25874, 6623744i64), // layer 1: rows, scale data offset
            (30058, 7694848),
        ];
        for ((files, &n), (rows, s_data)) in c.tables.iter().zip(&c.num_embeddings).zip(want) {
            let t = table(&model_dir(), files, c.head_dim, n).unwrap();
            assert_eq!(t.w, (8 + 656, rows, 256));
            assert_eq!(t.s, (8 + 656 + s_data, rows, 8));
            assert!(table(&model_dir(), files, c.head_dim, n + 1).is_err());
            assert!(table(&model_dir(), files, 128, n).is_err());
        }
    }

    #[test]
    fn oracle_matches_ngram_hash() {
        let c = consts();
        // PY 'H = lambda t, p=None: (lambda r: (r[0][0].transpose(1, 0, 2).reshape(2, -1).tolist(), r[1].tolist()))(h(np.array([t]), p if p is None else np.array([p])))
        // print(H([0, 1, 2, 3, 100])); print(H([128000, 99, 1], [-1, 5, 7])); print(H([42], [11, 22, 33]))'
        // (history None = all -1)
        #[allow(clippy::type_complexity)]
        #[rustfmt::skip]
        let cases: [(&[i64], &[u32], [&[i64]; 2], [i64; 3]); 3] = [
            (
                &[-1; 3],
                &[0, 1, 2, 3, 100],
                [
                    &[279, 1839, 2178, 3086, 4947, 5141, 6306, 7787, 8930, 9532, 10798, 12319, 13218, 14157, 15411, 16526, 17630, 18110, 19495, 20813, 22352, 23528, 23864, 25776, 110, 1781, 2076, 3796, 4828, 5164, 6659, 7556, 8733, 10190, 10603, 11908, 13219, 14309, 15403, 16192, 17788, 18748, 19919, 20863, 22106, 23123, 23767, 25094, 278, 1617, 2142, 3060, 4640, 5620, 6194, 8169, 9116, 9617, 10687, 11996, 13117, 14553, 14756, 15749, 17118, 18036, 19594, 20901, 22290, 23541, 24156, 25043, 649, 1785, 2059, 3844, 4400, 5598, 6934, 7208, 8870, 10201, 10395, 11701, 13195, 14542, 15191, 16020, 17519, 17958, 19726, 20362, 21383, 23542, 23903, 25642, 456, 1234, 2482, 3928, 4864, 5284, 6453, 7524, 8535, 10099, 11162, 12309, 12946, 13837, 15332, 15836, 17449, 18217, 19539, 20602, 22122, 23283, 24130, 25616],
                    &[108, 1366, 2549, 3919, 5112, 6983, 8212, 9169, 10557, 11939, 12061, 13922, 14953, 16631, 17256, 19229, 20416, 21982, 22777, 23775, 25844, 26942, 28099, 29774, 1009, 1967, 2855, 4238, 5185, 7089, 7168, 8881, 10566, 11067, 12293, 13412, 14923, 16873, 17771, 18556, 20744, 21831, 22862, 24528, 25196, 27122, 28031, 29240, 324, 1563, 2812, 3860, 5878, 6585, 7365, 9548, 9601, 11203, 12201, 13656, 15277, 16291, 17524, 19035, 20124, 21661, 22467, 24327, 25495, 26858, 28157, 29613, 873, 1174, 2877, 4117, 4826, 6537, 7156, 9491, 10044, 11502, 12643, 13581, 15631, 16106, 17878, 18449, 20666, 20957, 23118, 24573, 25129, 26303, 27425, 28927, 428, 1656, 3261, 4062, 5499, 6205, 7437, 8831, 9804, 11438, 12660, 13894, 15362, 15881, 17771, 18380, 20412, 22023, 22227, 23827, 25842, 26465, 27725, 29032],
                ],
                [2, 3, 74],
            ),
            (
                &[-1, 5, 7],
                &[128000, 99, 1],
                [
                    &[801, 1758, 2888, 3852, 4420, 5642, 6863, 7566, 8618, 10191, 10646, 12305, 12628, 14362, 15243, 16541, 17643, 19015, 19926, 20626, 21359, 23548, 24336, 25324, 532, 1013, 2090, 3680, 4352, 5914, 6369, 8103, 9205, 9820, 10519, 12399, 12469, 13843, 14668, 16212, 17223, 18564, 19396, 20600, 22017, 22913, 23858, 25708, 938, 1507, 2828, 3476, 5060, 5631, 6639, 8140, 9211, 10211, 10967, 11526, 13274, 14635, 15255, 16340, 17518, 18685, 19402, 20569, 21926, 22837, 24123, 25333],
                    &[997, 1327, 2677, 4724, 5606, 6406, 7919, 9295, 9656, 11973, 12415, 14164, 15242, 16699, 17346, 19481, 20485, 21310, 22270, 23768, 25996, 26876, 28576, 29797, 1169, 1273, 3251, 3723, 5270, 6407, 7755, 9512, 10184, 11956, 12137, 13998, 14769, 16157, 17488, 18431, 20430, 22076, 23279, 24455, 25977, 27123, 27953, 29672, 406, 1751, 2899, 4181, 5832, 7031, 7252, 8736, 10035, 11237, 12293, 13549, 15488, 15922, 17230, 18756, 20720, 22070, 23025, 24166, 26095, 26407, 28563, 29175],
                ],
                [97812, 73, 1],
            ),
            (
                &[11, 22, 33],
                &[42],
                [
                    &[806, 1674, 2081, 3633, 4375, 5906, 6704, 7507, 8699, 9716, 11022, 11776, 12942, 14412, 15117, 16341, 17749, 18064, 19839, 21232, 21841, 23153, 24516, 25186],
                    &[856, 2232, 2441, 3659, 5827, 6539, 7855, 8610, 10697, 10886, 12628, 13968, 14641, 16119, 18197, 18765, 20563, 21737, 23140, 23825, 25011, 26196, 27962, 28901],
                ],
                [22, 33, 42],
            ),
        ];
        for (history, tokens, ids, new_history) in cases {
            let (got, h) = ngram_hash(&c, history, tokens);
            assert_eq!(h, new_history);
            assert_eq!(got[0], ids[0]);
            assert_eq!(got[1], ids[1]);
        }
    }

    // ---- step 2: the split layer ----

    /// The unsplit Engram tail: the whole wkv, then engram_layer.combine's ops (stock, all hc gates local).
    #[allow(clippy::too_many_arguments)]
    fn unsplit(
        cfg: &EngramCfg,
        act: &Fp8Act,
        wkv: (&Array, &Array),
        q: &Array,
        k: &Array,
        h: &Array,
        rows: &Array,
    ) -> Array {
        let (hc, dim) = (cfg.hc_mult as i32, cfg.dim as i32);
        let f32 = |a: &Array| ops::astype(a, Dtype::F32).unwrap();
        let m = |a: &Array, b: &Array| ops::multiply(a, b).unwrap();
        let qm = Quantized {
            w: wkv.0,
            scales: wkv.1,
            biases: None,
            group_size: 32,
            bits: 8,
            mode: "mxfp8",
        };
        let kv = ops::quantized_matmul(&act.call(rows).unwrap(), &qm, true).unwrap();
        let p = ops::split_at(&kv, &[hc * dim], -1).unwrap();
        let key = ops::reshape(&f32(&p[0]), &[hc, dim]).unwrap();
        let x = f32(h);
        let eps = scalar(cfg.norm_eps as f32);
        let norm = |a: &Array| {
            ops::rsqrt(&ops::add(&ops::mean(&m(a, a), &[-1], false).unwrap(), &eps).unwrap())
                .unwrap()
        };
        let inv = m(&norm(&x), &norm(&key));
        let weight = m(&f32(q), &f32(k));
        let dot = m(
            &m(
                &ops::sum(&m(&m(&x, &weight), &key), &[-1], false).unwrap(),
                &inv,
            ),
            &scalar((cfg.dim as f64).powf(-0.5) as f32),
        );
        let mag =
            ops::sqrt(&ops::maximum(&ops::abs(&dot).unwrap(), &scalar(1e-6)).unwrap()).unwrap();
        let gate = ops::sigmoid(&m(&ops::sign(&dot).unwrap(), &mag)).unwrap();
        let ungated = ops::sigmoid(&scalar(0.001)).unwrap();
        let gate = ops::where_(&ops::equal(&dot, &scalar(0.0)).unwrap(), &ungated, &gate).unwrap();
        let gv = m(
            &ops::reshape(&gate, &[hc, 1]).unwrap(),
            &ops::reshape(&f32(&p[1]), &[1, dim]).unwrap(),
        );
        ops::astype(&ops::add(&x, &gv).unwrap(), Dtype::BF16).unwrap()
    }

    /// Random rows [1, k] and residuals [hc, dim] at scales 1e-2..1e2; case 0 has h = 0 (the dot == 0 gate).
    fn inputs(cfg: &EngramCfg, rng: &mut Rng, case: usize) -> (Array, Array) {
        let k_in = ((cfg.max_ngram - 1) * cfg.n_heads * cfg.head_dim) as i32;
        let (hc, dim) = (cfg.hc_mult as i32, cfg.dim as i32);
        let rows: Vec<f32> = (0..k_in).map(|_| rng.normal()).collect();
        let s = 10f32.powf(rng.uniform() as f32 * 4.0 - 2.0);
        let h: Vec<f32> = (0..hc * dim)
            .map(|_| if case == 0 { 0.0 } else { rng.normal() * s })
            .collect();
        (bf16(&rows, &[1, k_in]), bf16(&h, &[hc, dim]))
    }

    #[test]
    fn split_matches_unsplit() {
        let _g = gpu_lock();
        let (c, w, act) = (cfg(), shards(), Fp8Act::new().unwrap());
        let mut rng = Rng(0x5eed);
        for &l in &c.layer_ids {
            let get = |n: &str| {
                w.get(&format!("language_model.layers.{l}.engram.{n}"))
                    .unwrap()
            };
            let (ww, ws, q, k) = (
                get("wkv.weight"),
                get("wkv.scales"),
                get("q_weight"),
                get("k_weight"),
            );
            let size = 2;
            let layers: Vec<EngramLayer> = (0..size)
                .map(|r| EngramLayer::new(&c, r, size, &ww, &ws, &q, &k).unwrap())
                .collect();
            for case in 0..6 {
                let (rows, h) = inputs(&c, &mut rng, case);
                let want = unsplit(&c, &act, (&ww, &ws), &q, &k, &h, &rows);
                let kv: Vec<(Array, Array)> = layers
                    .iter()
                    .map(|ly| ly.project(&rows, &act).unwrap())
                    .collect();
                let p: Vec<Array> = layers
                    .iter()
                    .zip(&kv)
                    .map(|(ly, (key, _))| ly.gate_payload(&h, key).unwrap())
                    .collect();
                // TpAllSum: bf16(own + peer)
                let f32 = |a: &Array| ops::astype(a, Dtype::F32).unwrap();
                let total =
                    ops::astype(&ops::add(&f32(&p[0]), &f32(&p[1])).unwrap(), Dtype::BF16).unwrap();
                for (ly, (_, value)) in layers.iter().zip(&kv) {
                    let got = ly.residual(&h, value, &total).unwrap();
                    assert_eq!(
                        bits(&got),
                        bits(&want),
                        "layer {l} case {case} rank {}",
                        ly.rank
                    );
                }
                // the summed payload carries both ranks' slots exactly
                let (t, p0, p1) = (bits(&total), bits(&p[0]), bits(&p[1]));
                assert_eq!(t[..8], p0[..8]);
                assert_eq!(t[8..16], p1[8..16]);
            }
        }
    }

    #[test]
    fn forward_with_identity_keeps_the_other_streams() {
        let _g = gpu_lock();
        let (c, w, act) = (cfg(), shards(), Fp8Act::new().unwrap());
        let l = c.layer_ids[0];
        let get = |n: &str| {
            w.get(&format!("language_model.layers.{l}.engram.{n}"))
                .unwrap()
        };
        let (ww, ws, q, k) = (
            get("wkv.weight"),
            get("wkv.scales"),
            get("q_weight"),
            get("k_weight"),
        );
        let (hc, dim) = (c.hc_mult, c.dim);
        let mut rng = Rng(11);
        let (rows, h) = inputs(&c, &mut rng, 1);
        let want = bits(&unsplit(&c, &act, (&ww, &ws), &q, &k, &h, &rows));
        let hb = bits(&h);
        for r in 0..2 {
            let comm = Identity::new(r, 2);
            let ly = EngramLayer::new(&c, r, comm.size(), &ww, &ws, &q, &k).unwrap();
            let (key, _) = ly.project(&rows, &act).unwrap();
            let payload = bits(&ly.gate_payload(&h, &key).unwrap());
            let per = ly.per;
            for (i, &b) in payload.iter().enumerate() {
                if !(4 * per * r..4 * per * (r + 1)).contains(&i) {
                    assert_eq!(b, 0x8000, "payload slot {i} of rank {r} is not -0.0");
                }
            }
            let got = bits(&ly.forward(&h, &rows, &act, &comm).unwrap());
            assert_eq!(got.len(), hc * dim);
            for s in 0..hc {
                let span = s * dim..(s + 1) * dim;
                // own streams: the full Engram; the other rank's: gate 0, so h unchanged (one-Mac semantics)
                let expect = if s / per == r {
                    &want[span.clone()]
                } else {
                    &hb[span.clone()]
                };
                assert_eq!(&got[span], expect, "rank {r} stream {s}");
            }
        }
    }

    // ---- step 3: the step-level Engram on the bridge ----

    fn bridge(c: &HashConsts) -> EngramHasher {
        c.hasher(&[]).unwrap()
    }

    /// The snapshot's NgramHashState uses DEAD for image rows. Even when older text is still
    /// in the cache, none of it may enter a hash across the most recent DEAD.
    #[test]
    fn image_history_hash_matches_snapshot() {
        #[derive(serde::Deserialize)]
        struct Fixture {
            layout: Layout,
            tiny: Tiny,
            cases: [Case; 2],
        }
        #[derive(serde::Deserialize)]
        struct Layout {
            layer_ids: Vec<usize>,
            primes: Vec<Vec<Vec<i64>>>,
        }
        #[derive(serde::Deserialize)]
        struct Tiny {
            tokens: Vec<u32>,
            image_mask: Vec<bool>,
            hash_ids: Vec<Vec<i64>>,
        }
        #[derive(serde::Deserialize)]
        struct Case {
            mode: String,
            spans: [Span; 2],
        }
        #[derive(serde::Deserialize)]
        struct Span {
            start: usize,
            rows: usize,
            sampled: std::collections::HashMap<usize, Sample>,
        }
        #[derive(serde::Deserialize)]
        struct Sample {
            token: u32,
            in_span: bool,
            hash_ids: Vec<i64>,
        }

        let _g = gpu_lock();
        let f: Fixture = serde_json::from_str(include_str!(
            "../../../../tools/vision_reference/fixtures/engram.json"
        ))
        .unwrap();
        let dir = leo_paths::model_meta();
        let cfg =
            crate::decode::engram_cfg(&crate::config::Config::from_dir(&dir).unwrap()).unwrap();
        let (map, _) = compressed_token_map(&dir.join("tokenizer.json")).unwrap();
        let c = HashConsts::new(&cfg, map).unwrap();
        assert_eq!(cfg.layer_ids, f.layout.layer_ids);
        assert_eq!(c.primes, f.layout.primes.concat().concat());
        let fresh = vec![-1; c.depth];
        let tiny = f.tiny;
        let (ids, _) =
            crate::prefill::ngram_hash(&c, &fresh, &tiny.tokens, Some(&tiny.image_mask)).unwrap();
        let width = c.depth * c.heads;
        assert_eq!(tiny.hash_ids.len(), tiny.tokens.len());
        for (t, want) in tiny.hash_ids.iter().enumerate() {
            let got = ids
                .iter()
                .flat_map(|l| &l[t * width..(t + 1) * width])
                .copied()
                .collect::<Vec<_>>();
            assert_eq!(&got, want, "tiny row {t}");
        }

        let hasher = bridge(&c);
        for case in f.cases {
            for span in case.spans {
                let end = span.start + span.rows;
                // Also simulate a one-row image: older real ids survive in the cache but must
                // produce exactly the same hashes as a full image, including on the first step.
                let mut short = fresh.clone();
                for i in 1..c.depth {
                    short[c.depth - 1 - i] =
                        c.token_map[span.sampled[&(span.start - i)].token as usize];
                }
                for seed in [&fresh, &short] {
                    let mut history = Array::from_slice(seed, &[1, c.depth as i32]);
                    // The first span has only four text rows before the next image starts.
                    for t in [span.start, end - 1].into_iter().chain(end..end + 5) {
                        let sample = &span.sampled[&t];
                        let got = if sample.in_span {
                            let (ids, _) = crate::prefill::ngram_hash(
                                &c,
                                seed,
                                &[sample.token],
                                Some(&[true]),
                            )
                            .unwrap();
                            ids.concat()
                        } else {
                            let (next, ids) = hasher
                                .call(&Array::from_slice(&[sample.token], &[1, 1]), &history)
                                .unwrap();
                            history = next;
                            ids.iter()
                                .flat_map(|a| a.to_vec::<i64>().unwrap())
                                .collect()
                        };
                        assert_eq!(got, sample.hash_ids, "{} row {t} seed {seed:?}", case.mode);
                    }
                }
            }
        }
    }

    #[test]
    fn image_history_hash_all_masks() {
        let _g = gpu_lock();
        let c = consts();
        let hasher = bridge(&c);
        let prefix = [41, 52, 63];
        let tokens = [74, 85, 96, 107, 118, 129];
        let fresh = vec![-1; c.depth];
        for bits in 0..1 << c.depth {
            let mask: Vec<_> = (0..c.depth).map(|i| bits & (1 << i) != 0).collect();
            let (_, history) =
                crate::prefill::ngram_hash(&c, &fresh, &prefix, Some(&mask)).unwrap();
            let h = Array::from_slice(&history, &[1, c.depth as i32]);
            for r in 1..=tokens.len() {
                let block = &tokens[..r];
                let (want, want_h) = ngram_hash(&c, &history, block);
                let (host, host_h) = crate::prefill::ngram_hash(&c, &history, block, None).unwrap();
                assert_eq!(host, want, "{mask:?} R{r}");
                assert_eq!(host_h, want_h, "{mask:?} R{r}");
                let (next, ids) = hasher
                    .call(&Array::from_slice(block, &[1, r as i32]), &h)
                    .unwrap();
                assert_eq!(next.to_vec::<i64>().unwrap(), want_h, "{mask:?} R{r}");
                for (l, a) in ids.iter().enumerate() {
                    assert_eq!(
                        a.to_vec::<i64>().unwrap(),
                        want[l],
                        "{mask:?} R{r} layer {l}"
                    );
                }
            }
        }
    }

    #[test]
    fn bridge_hash_matches_oracle() {
        let _g = gpu_lock();
        let c = consts();
        let hasher = bridge(&c);
        let d = c.depth;
        let mut rng = Rng(7);
        for case in 0..2000 {
            let token = rng.below(c.token_map.len()) as u32;
            let mut history: Vec<i64> = (0..d).map(|_| rng.below(99092) as i64).collect();
            for v in history.iter_mut().take(rng.below(d + 1)) {
                *v = -1;
            }
            let tokens = match case % 3 {
                0 => Array::from_slice(&[token], &[1, 1]),
                1 => Array::from_slice(&[token as i32], &[1, 1]),
                _ => Array::from_slice(&[i64::from(token)], &[1, 1]),
            };
            let (nh, ids) = hasher
                .call(&tokens, &Array::from_slice(&history, &[1, d as i32]))
                .unwrap();
            let (want, want_h) = ngram_hash(&c, &history, &[token]);
            assert_eq!(nh.to_vec::<i64>().unwrap(), want_h, "case {case}");
            for (l, ids) in ids.iter().enumerate() {
                assert_eq!(
                    ids.to_vec::<i64>().unwrap(),
                    want[l],
                    "case {case} layer {l}"
                );
            }
        }
    }

    fn fp8_e4m3(b: u8) -> f32 {
        let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
        let (e, m) = (i32::from((b >> 3) & 0xf), f32::from(b & 7));
        sign * match (e, b & 7) {
            (15, 7) => f32::NAN,
            (0, _) => m * 2f32.powi(-9),
            _ => (1.0 + m / 8.0) * 2f32.powi(e - 7),
        }
    }

    fn e8m0(e: u8) -> f32 {
        match e {
            255 => f32::NAN,
            0 => f32::from_bits(0x0040_0000),
            _ => f32::from_bits(u32::from(e) << 23),
        }
    }

    /// bf16 bits, round half to even; NaN as 0x7fc0 (compared by NaN-ness).
    fn bf16_bits(f: f32) -> u16 {
        if f.is_nan() {
            return 0x7fc0;
        }
        let b = f.to_bits();
        ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
    }

    /// Equal bf16 bits, any NaN matching any NaN.
    fn assert_same(got: &[u16], want: &[u16], what: &str) {
        let nan = |b: u16| b & 0x7f80 == 0x7f80 && b & 0x7f != 0;
        assert_eq!(got.len(), want.len(), "{what}");
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(
                g == w || (nan(g) && nan(w)),
                "{what}: element {i}: {g:#06x} vs {w:#06x}"
            );
        }
    }

    /// Rows of a table file decoded in Rust: fp8 -> f32, times 2^(e - 127) in f32, rounded to bf16. The GPU flushes
    /// subnormal f32 operands and results to zero (MLX's Metal kernels; the reference runtime's decode runs there too),
    /// so e = 0's scale 2^-127 acts as 0 and so does the oracle.
    fn decode_oracle(file: &[u8], spec: (i64, i64, i64), s_off: i64, ids: &[i64]) -> Vec<u16> {
        let (w_off, _, wb) = spec;
        let mut out = Vec::new();
        for &id in ids {
            for j in 0..wb {
                let v = fp8_e4m3(file[(w_off + id * wb + j) as usize]);
                let e = file[(s_off + id * (wb / 32) + j / 32) as usize];
                let ftz = |x: f32| {
                    if x.is_subnormal() {
                        0.0f32.copysign(x)
                    } else {
                        x
                    }
                };
                let p = ftz(v * ftz(e8m0(e)));
                out.push(bf16_bits(p));
            }
        }
        out
    }

    #[test]
    fn rows_match_the_table_files() {
        let _g = gpu_lock();
        // MLX from_fp8 is the E4M3 decode for every byte
        let all: Vec<u8> = (0..=255).collect();
        let got = ops::from_fp8(&Array::from_slice(&all, &[256]), Dtype::F32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        for (b, g) in all.iter().zip(&got) {
            let w = fp8_e4m3(*b);
            assert!(
                g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
                "fp8 {b:#x}: {g} vs {w}"
            );
        }
        // the reduced tables: random rows through the bridge and decode_rows, against the file's bytes
        let c = cfg();
        let mut rng = Rng(3);
        for (files, &n) in c.tables.iter().zip(&c.num_embeddings) {
            let t = table(&model_dir(), files, c.head_dim, n).unwrap();
            let file = std::fs::read(&t.path).unwrap();
            let rows = EngramRows::open(&t.path, t.w, t.s).unwrap();
            let ids: Vec<i64> = (0..24).map(|_| rng.below(n as usize) as i64).collect();
            let (w, s) = rows.call(&Array::from_slice(&ids, &[1, 1, 24])).unwrap();
            let decoded = bits(&decode_rows(&w, &s).unwrap());
            assert_eq!(decoded.len(), 24 * 256);
            assert_same(
                &decoded,
                &decode_oracle(&file, t.w, t.s.0, &ids),
                &files.weight_key,
            );
            let raw = w.to_vec::<u8>().unwrap();
            for (i, &id) in ids.iter().enumerate() {
                let at = (t.w.0 + id * 256) as usize;
                assert_eq!(raw[i * 256..(i + 1) * 256], file[at..at + 256]);
            }
        }
        // every E8M0 scale (0..=255) and every fp8 byte, through a synthetic table
        let (n, wb, sb) = (32i64, 256i64, 8i64);
        let s_off = n * wb;
        let mut file: Vec<u8> = (0..n * wb).map(|i| (i * 7 % 251) as u8).collect();
        file.extend((0..n * sb).map(|i| i as u8));
        let path = std::env::temp_dir().join(format!("leo-engram-e8m0-{}.bin", std::process::id()));
        std::fs::write(&path, &file).unwrap();
        let rows = EngramRows::open(&path, (0, n, wb), (s_off, n, sb)).unwrap();
        let ids: Vec<i64> = (0..n).collect();
        let (w, s) = rows
            .call(&Array::from_slice(&ids, &[1, 1, n as i32]))
            .unwrap();
        let scales = s.to_vec::<f32>().unwrap();
        for (e, g) in scales.iter().enumerate() {
            let want = e8m0(e as u8);
            assert!(
                g.to_bits() == want.to_bits() || (e == 255 && g.is_nan()),
                "e8m0 {e}: {g}"
            );
        }
        let decoded = bits(&decode_rows(&w, &s).unwrap());
        std::fs::remove_file(&path).unwrap();
        assert_same(
            &decoded,
            &decode_oracle(&file, (0, n, wb), s_off, &ids),
            "synthetic",
        );
    }

    #[test]
    fn retained_decode_verify_and_batch_match_empty() {
        let _g = gpu_lock();
        let m = crate::test_models::plain();
        let e = &m.engram;
        let tokens = [41u32, 52, 63, 74, 85, 96];
        let ids = Array::from_slice(&tokens, &[6]);
        let (hashed, _) = m.prefill.engram.hash(&tokens, None).unwrap();
        let hits = || {
            e.tables
                .iter()
                .map(EngramRows::retained_hits)
                .sum::<usize>()
        };
        let decode = || {
            let (_, step) = e
                .prepare(&Array::from_slice(&tokens[..1], &[1]), None)
                .unwrap();
            step.rows.iter().map(bits).collect::<Vec<_>>()
        };
        let verify = || {
            let (_, block) = crate::dspark::verify::engram::prepare(&m, &ids, None).unwrap();
            block.rows.iter().map(bits).collect::<Vec<_>>()
        };
        let batch = || {
            let mut a = m.new_cache();
            let mut b = m.new_cache();
            let mut parts = [
                crate::PrefillPart {
                    tokens: &tokens,
                    cache: &mut a,
                    taps: false,
                },
                crate::PrefillPart {
                    tokens: &tokens[..3],
                    cache: &mut b,
                    taps: false,
                },
            ];
            m.prefill_batch(&mut parts, &Identity::new(1, 2)).unwrap();
            (a.digest(), b.digest())
        };
        let want = (decode(), verify(), batch());
        assert_eq!(hits(), 0);
        assert!(
            e.tables
                .iter()
                .map(EngramRows::retained_bytes)
                .sum::<usize>()
                <= leo_tp::engram::RETAINED_BYTES
        );
        for (t, rows) in e.tables.iter().zip(&hashed) {
            let (w, s) = t
                .call(&Array::from_slice(rows, &[rows.len() as i32]))
                .unwrap();
            t.retain(rows, 0, &w, &s).unwrap();
        }
        assert_eq!(decode(), want.0);
        let d = hits();
        assert!(d > 0);
        assert_eq!(verify(), want.1);
        let v = hits();
        assert!(v > d);
        assert_eq!(batch(), want.2);
        assert!(hits() > v);
    }

    #[test]
    fn history_over_five_tokens() {
        let _g = gpu_lock();
        let (c, w) = (cfg(), shards());
        let comm = Identity::new(1, 2);
        let engram = Engram::load(&c, &model_dir(), &w, &comm, compressed_token_map).unwrap();
        let compiled = engram.fold.ran.borrow().len();
        assert_eq!(compiled, 2, "the load compiles the verify's two pipelines");
        let k = consts();
        let mut history: Option<Array> = None;
        let mut want_history = vec![-1i64; k.depth];
        let mut step = None;
        for tok in [0u32, 128000, 99, 1, 4242] {
            let (nh, st) = engram
                .prepare(&Array::from_slice(&[tok], &[1]), history.as_ref())
                .unwrap();
            let (ids, wh) = ngram_hash(&k, &want_history, &[tok]);
            assert_eq!(nh.shape(), [1, k.depth as i32]);
            assert_eq!(nh.to_vec::<i64>().unwrap(), wh, "token {tok}");
            for (li, t) in engram.tables.iter().enumerate() {
                let (w, s) = t.call(&Array::from_slice(&ids[li], &[1, 1, 24])).unwrap();
                assert_eq!(
                    bits(&st.rows[li]),
                    bits(&decode_rows(&w, &s).unwrap()),
                    "token {tok}"
                );
            }
            want_history = wh;
            history = Some(nh);
            step = Some(st);
        }
        // The token map covers the whole vocabulary (decode's range check is the model's).
        assert_eq!(engram.vocab, 129280);
        // run: the layer's split forward on the step's rows
        let step = step.unwrap();
        let mut rng = Rng(5);
        let (_, h) = inputs(&c, &mut rng, 1);
        let got = engram.run(c.layer_ids[1], &h, &step, &comm).unwrap();
        let want = engram.layers[1]
            .forward(&h, &step.rows[1], &engram.act, &comm)
            .unwrap();
        assert_eq!(bits(&got), bits(&want));
        assert!(engram.run(2, &h, &step, &comm).is_err());
    }
}
