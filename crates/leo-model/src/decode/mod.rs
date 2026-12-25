//! Decode stage implementations and the decode driver.

pub(crate) mod attn;
pub(crate) mod engram;
pub(crate) mod ffn;
pub(crate) mod hc;
pub(crate) mod index;
pub(crate) mod rope;

use anyhow::{Context, Result, ensure};
use leo_mlx::ops::{self, broadcast_to, contiguous, reshape, take};
use leo_mlx::{Array, Dtype, async_eval};
use leo_tp::Collective;

use crate::cache::LayerCache;
use crate::config::{Config, QuantMode};
use crate::dspark::verify::TAP_LAYERS;
use crate::kernels::attn::{AttnDims, AttnKernels};
use crate::kernels::ffn::{FfnDims, Mx};
use crate::kernels::hc::HcDims;
use crate::load::{self, LayerWeights};
use crate::{Cache, Logits, Model, head};
use engram::{EngramCfg, TableFiles};

/// The running state of one decode step, passed to every stage. Stages add their own fields in their commits.
pub(crate) struct State {
    /// The position of the token being decoded: the cache offset before the step.
    pub pos: u32,
    /// The hyper-connection residual streams, bf16 `[hc_mult, dim]`; stages update it in place.
    pub h: Array,
    /// The pre-mix weights of `h` (`hc_pre`), f32 `[hc_mult]`; one-hot on stream 0 after the embedding.
    pub pre: Array,
    /// This step's Engram rows, decoded after the embedding (`engram::Engram::prepare`).
    pub engram: engram::Step,
    /// The compressor / indexer state shared by this step's layers (fresh every step).
    pub index: index::IndexStep,
}

/// One step of the layer loop (see [`schedule`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Op {
    /// The Engram stage of this layer, before its blocks.
    Engram(usize),
    Attn(usize),
    Ffn(usize),
    /// `async_eval(h, pre)`: keeps the GPU queue fed, after every 8th layer (counted from 1).
    Flush,
}

/// The layer loop as data: Engram (layers in `engram_layers`), attention, feed-forward, and a flush after
/// every 8th layer.
pub(crate) fn schedule(cfg: &Config) -> Vec<Op> {
    let mut ops = Vec::new();
    for l in 0..cfg.n_layers() {
        if cfg.engram_layers().contains(&l) {
            ops.push(Op::Engram(l));
        }
        ops.push(Op::Attn(l));
        ops.push(Op::Ffn(l));
        if (l + 1) % 8 == 0 {
            ops.push(Op::Flush);
        }
    }
    ops
}

/// The position every layer's cache is at; errors when they disagree (omlx: "cache offsets diverged").
pub(crate) fn position(cache: &Cache) -> Result<i32> {
    let first = cache.layers.first().map_or(0, |l| l.offset);
    ensure!(
        cache.layers.iter().all(|l| l.offset == first),
        "cache offsets diverged across layers: {:?}",
        cache.layers.iter().map(|l| l.offset).collect::<Vec<_>>()
    );
    Ok(first)
}

/// The Engram's config fields from the model config (`text_config` and `omlx_deepseek_v41.engram_tables`).
pub(crate) fn engram_cfg(cfg: &Config) -> Result<EngramCfg> {
    let t = &cfg.text_config;
    let tables = cfg
        .engram_layers()
        .iter()
        .map(|l| {
            let name = format!("language_model.layers.{l}.engram.embed");
            let e = cfg
                .omlx_deepseek_v41
                .engram_tables
                .get(&name)
                .with_context(|| format!("{name} is not in engram_tables"))?;
            Ok(TableFiles {
                weight_file: e.weight_file.clone(),
                weight_key: e.weight_key.clone(),
                scale_file: e.scale_file.clone(),
                scale_key: e.scale_key.clone(),
            })
        })
        .collect::<Result<_>>()?;
    Ok(EngramCfg {
        dim: t.hidden_size,
        hc_mult: t.hc_mult,
        norm_eps: t.rms_norm_eps,
        layer_ids: cfg.engram_layers().to_vec(),
        max_ngram: t.engram_max_ngram_size,
        n_heads: t.engram_n_heads,
        head_dim: t.engram_head_dim,
        vocab_size: i64::try_from(t.engram_vocab_size)?,
        pad_token_id: t.engram_pad_token_id as usize,
        compressed_vocab_size: t.engram_compressed_vocab_size,
        num_embeddings: t
            .engram_num_embeddings
            .iter()
            .map(|&n| i64::try_from(n))
            .collect::<std::result::Result<_, _>>()?,
        tables,
    })
}

/// Rows of a table in its file: byte offset, rows, bytes per row.
type FileRows = (usize, usize, usize);

/// Per Engram table of `cfg` (read from its model directory): the file and its weight rows. For
/// `leo-rank storage-bench`.
pub fn engram_tables(cfg: &Config) -> Result<Vec<(std::path::PathBuf, FileRows)>> {
    let dir = cfg.dir.as_deref().context("a config without its dir")?;
    let c = engram_cfg(cfg)?;
    let of = |(files, &rows)| {
        let t = engram::table(dir, files, c.head_dim, rows)?;
        let (off, rows, bytes) = t.w;
        Ok((t.path, (off as usize, rows as usize, bytes as usize)))
    };
    c.tables.iter().zip(&c.num_embeddings).map(of).collect()
}

/// The token's embedding on all `hc_mult` streams, `pre = [1, 0, ..]`, and the step's Engram rows. `token`: one
/// u32, possibly lazy. Layer 0's history slot is `None` for a fresh cache (`[1, 0]`); its new value is stored in the
/// cache.
pub(crate) fn embed(m: &Model, token: &Array, pos: u32, cache: &mut Cache) -> Result<State> {
    let hc = m.cfg.hc_mult();
    let row = take(&m.embed, &reshape(token, &[1])?, 0)?; // [1, dim]
    let h = contiguous(&broadcast_to(&row, &[hc as i32, m.cfg.dim() as i32])?)?;
    let mut one_hot = vec![0f32; hc];
    one_hot[0] = 1.0;
    let slot = &mut cache.layers[0].history;
    let history = (slot.shape().last() != Some(&0)).then(|| slot.clone());
    let (new_history, engram) = m.engram.prepare(token, history.as_ref())?;
    *slot = new_history;
    Ok(State {
        pos,
        h,
        pre: Array::from_slice(&one_hot, &[hc as i32]),
        engram,
        index: index::IndexStep::default(),
    })
}

/// The MoE stage's dims for a rank of `size` (decode's `ffn::Ffn` and the prefill's `PrefillFfn` share them).
pub(crate) fn ffn_dims(cfg: &Config, size: usize) -> Result<FfnDims> {
    let t = &cfg.text_config;
    let i = |n: usize| i32::try_from(n);
    Ok(FfnDims {
        hc: i(cfg.hc_mult())?,
        dim: i(cfg.dim())?,
        inter: i(cfg.moe_inter_local(size))?,
        n_experts: i(t.n_routed_experts)?,
        topk: i(t.num_experts_per_tok)?,
        sinkhorn_iters: i(t.hc_sinkhorn_iters)?,
        norm_eps: cfg.norm_eps(),
        hc_eps: t.hc_eps as f32,
        route_scale: t.routed_scaling_factor as f32,
        swiglu_limit: t.swiglu_limit as f32,
        // oMLX's config default; the checkpoint config has no gate temperature.
        gate_temp: 1.0,
    })
}

/// The decode stages' kernels, the window-only layers' RoPE and every layer's weights in the stages' layouts, built
/// once at load (`Model::stages`; the per-layer weights are refcounted clones of `Model::layers`' arrays).
pub(crate) struct Stages {
    hc: hc::HcKernels,
    attn: AttnKernels,
    ffn: ffn::Ffn,
    /// The RoPE of ratio-0 layers (`rope_theta`, no YaRN; `decode_fused._cos_sin(compressed=False)`). Compressed
    /// layers use the index stage's (`Model::index.rope`).
    rope: rope::Rope,
    attn_w: Vec<attn::AttnWeights>,
    /// Read by the prefill's MoE half too (`prefill::pipeline`), so the FFN weights are held once.
    pub(crate) ffn_w: Vec<ffn::FfnWeights>,
}

impl Stages {
    /// The stages of a rank of `size` with weights `layers` (one per backbone layer of `cfg`).
    pub(crate) fn new(cfg: &Config, size: usize, layers: &[LayerWeights]) -> Result<Self> {
        let t = &cfg.text_config;
        ensure!(
            layers.len() == cfg.n_layers(),
            "{} layers for {}",
            layers.len(),
            cfg.n_layers()
        );
        let hc = hc::HcKernels::new(HcDims {
            hc: cfg.hc_mult(),
            dim: cfg.dim(),
            sinkhorn_iters: t.hc_sinkhorn_iters,
            norm_eps: cfg.norm_eps(),
            hc_eps: t.hc_eps as f32,
        })?;
        let attn = AttnKernels::new(
            AttnDims {
                q_lora: t.q_lora_rank,
                head_dim: cfg.head_dim(),
                rope_dim: cfg.rope_head_dim(),
                heads: cfg.heads_local(size),
                o_lora: t.o_lora_rank,
                o_groups: cfg.o_groups_local(size),
                dim: cfg.dim(),
            },
            t.rms_norm_eps,
        )?;
        let ffn_dims = ffn_dims(cfg, size)?;
        let rope = rope::Rope::new(rope::RopeParams {
            dim: cfg.rope_head_dim(),
            base: t.rope_theta,
            original_seq_len: 0,
            factor: t.rope_scaling.factor as f32,
            beta_fast: t.rope_scaling.beta_fast,
            beta_slow: t.rope_scaling.beta_slow,
        });
        let mx = |p: &load::Proj| Mx {
            weight: p.weight.clone(),
            scales: p.scales.clone(),
        };
        let mut attn_w = Vec::with_capacity(layers.len());
        let mut ffn_w = Vec::with_capacity(layers.len());
        for (l, lw) in layers.iter().enumerate() {
            let a = &lw.attn;
            for (name, p) in [
                ("wq_b", &a.wq_b),
                ("wo_a_mx", &a.wo_a_mx),
                ("wo_b", &a.wo_b),
            ] {
                ensure!(
                    p.spec.mode == QuantMode::Mxfp8 && p.spec.group_size == 32,
                    "layer {l}: attention reads {name} as mxfp8 group 32, not {:?}",
                    p.spec
                );
            }
            attn_w.push(attn::AttnWeights {
                q_norm: a.q_norm.clone(),
                kv_norm: a.kv_norm.clone(),
                wq_b: a.wq_b.weight.clone(),
                wq_b_scales: a.wq_b.scales.clone(),
                attn_sink: a.attn_sink.clone(),
                wo_a_mx: a.wo_a_mx.weight.clone(),
                wo_a_mx_scales: a.wo_a_mx.scales.clone(),
                wo_b: a.wo_b.weight.clone(),
                wo_b_scales: a.wo_b.scales.clone(),
            });
            let f = &lw.ffn;
            let w = ffn::FfnWeights {
                ffn_norm: f.ffn_norm.clone(),
                hc_ffn_scale: f.hc_ffn_scale.clone(),
                hc_ffn_base: f.hc_ffn_base.clone(),
                gate_weight: f.gate_weight.clone(),
                gate_bias: f.gate_bias.clone(),
                experts_w1: mx(&f.experts_w1),
                experts_w3: mx(&f.experts_w3),
                experts_w2: mx(&f.experts_w2),
                shared_experts_w1: mx(&f.shared_experts_w1),
                shared_experts_w3: mx(&f.shared_experts_w3),
                shared_experts_w2: mx(&f.shared_experts_w2),
            };
            w.check(&ffn_dims).with_context(|| format!("layer {l}"))?;
            ffn_w.push(w);
        }
        Ok(Self {
            hc,
            attn,
            ffn: ffn::Ffn::new(ffn_dims)?,
            rope,
            attn_w,
            ffn_w,
        })
    }
}

/// The attention sublayer of layer `l` (the reference runtime's fused `decode_block(fold=True)` up to the wo_b
/// producer): mix_partial + attn_in, attn_mid + wq_b + the window append, the compressor / indexer (compressed layers),
/// split attention, wo_a and the wo_b producer. Leaves the carry for [`ffn_block`] in `carry`.
pub(crate) fn attn_block(
    m: &Model,
    l: usize,
    st: &mut State,
    c: &mut LayerCache,
    comm: &dyn Collective,
    carry: &mut hc::Carry,
) -> Result<()> {
    let s = &m.stages;
    let w = &m.layers[l].attn;
    // `compress_ratios[l] > 0` picks attn_in's xn, the compressed RoPE and the compressed rows (fused.py,
    // decode_fused `_cos_sin(c, bool(ratio), start)`).
    let compressed = m.cfg.compress_ratio(l) > 0;
    let a = hc::attn_mix(
        &s.hc,
        &st.h,
        &st.pre,
        &w.hc_attn_fn,
        &hc::AttnInWeights {
            attn_norm: &w.attn_norm,
            hc_attn_scale: &w.hc_attn_scale,
            hc_attn_base: &w.hc_attn_base,
            wq_a: &w.wq_a.weight,
            wq_a_scales: &w.wq_a.scales,
            wkv: &w.wkv.weight,
            wkv_scales: &w.wkv.scales,
        },
        compressed,
    )?;
    let rope = if compressed { &m.index.rope } else { &s.rope };
    let aw = &s.attn_w[l];
    // A fresh cache's empty window ([1, 0, row]) reads as no old rows.
    let f = attn::attn_front(
        &s.attn,
        aw,
        rope,
        &a.qa,
        &a.kv_in,
        st.pos as usize,
        Some(&c.window),
        m.cfg.window(),
    )?;
    c.window = f.window.slot.clone();
    let compressed_rows = match &a.xn {
        Some(x) if compressed => Some(index::compress_index(m, l, st, x, &f.qr, c)?),
        None if !compressed => None,
        _ => anyhow::bail!("layer {l}: attn_in's xn does not match the compress ratio"),
    };
    let (pooled, ci) = match &compressed_rows {
        Some((p, i)) => (Some(p), Some(i)),
        None => (None, None),
    };
    // One window per layer, shared by the wo_b producer and the ffn side's consumer.
    let window = comm.window();
    let a_own = attn::attn_back(&s.attn, aw, &f, pooled, ci, &window)?;
    carry.put(hc::AttnCarry {
        coef: hc::split_coef(&a.coef, m.cfg.hc_mult())?,
        a_own,
        window,
    })
}

/// The feed-forward sublayer of layer `l` (`decode_block(fold=True, regrouped_up=True)` from the attention consumer
/// on): the ffn-side mix_partial_b consumer of [`attn_block`]'s carry, then the FFN stage. Sets the next layer's `h`
/// and `pre`.
pub(crate) fn ffn_block(
    m: &Model,
    l: usize,
    st: &mut State,
    _c: &mut LayerCache,
    comm: &dyn Collective,
    carry: &mut hc::Carry,
) -> Result<()> {
    let s = &m.stages;
    let x = hc::ffn_mix(&s.hc, &st.h, &m.layers[l].ffn.hc_ffn_fn, &carry.take()?)?;
    let o = ffn::ffn_stage_layer(l, &s.ffn, &s.ffn_w[l], &x.partial, &x.xpre, &x.h, comm)?;
    st.h = o.h;
    st.pre = o.pre;
    Ok(())
}

/// Decodes `token` at the cache's position and returns its logits: a thin wrapper over [`step_lazy`] (the one step
/// path). A host token (a request's prompt id, a forced token) is checked here, before anything is built or
/// encoded; a lazy token from the previous step's argmax is in range by construction.
pub(crate) fn step(
    m: &Model,
    token: u32,
    cache: &mut Cache,
    comm: &dyn Collective,
) -> Result<Logits> {
    ensure!(
        (token as usize) < m.cfg.vocab(),
        "token {token} outside the vocabulary of {}",
        m.cfg.vocab()
    );
    Ok(step_lazy(m, &Array::from_slice(&[token], &[1]), cache, comm, false)?.0)
}

/// [`step`] for a token held in a u32 array of one element that may still be lazy (the previous step's greedy
/// pick). Nothing here reads it, so the host builds this step while the GPU still runs the one that produces it
/// (the one-step lookahead). It must lie inside the vocabulary, as an argmax over the logits does: the embedding
/// and the Engram hash read it only on the GPU and the CPU stream.
///
/// `taps`: also return the DSpark draft's taps of this step, bf16 [1, 1, 3 · dim]: the mean over the hc streams of
/// the inputs of layers 37, 38, 39 (`dspark::verify::TAP_LAYERS`), the same bits as the verify's. Without it the
/// step builds nothing extra (a host branch per layer).
pub(crate) fn step_lazy(
    m: &Model,
    token: &Array,
    cache: &mut Cache,
    comm: &dyn Collective,
    taps: bool,
) -> Result<(Logits, Option<Array>)> {
    let (x, taps) = hidden(m, token, cache, comm, taps)?;
    Ok((Logits(head::project(&x, &m.head_half, comm)?), taps))
}

/// [`step_lazy`] up to the vocabulary projection: its input bf16 [dim], and the taps.
pub(crate) fn hidden(
    m: &Model,
    token: &Array,
    cache: &mut Cache,
    comm: &dyn Collective,
    taps: bool,
) -> Result<(Array, Option<Array>)> {
    ensure!(
        token.dtype() == Dtype::U32 && token.shape().iter().product::<i32>() == 1,
        "decode token: {:?} {:?}, want one u32",
        token.dtype(),
        token.shape()
    );
    ensure!(
        m.engram.vocab >= m.cfg.vocab(),
        "the Engram token map ({}) does not cover the vocabulary ({})",
        m.engram.vocab,
        m.cfg.vocab()
    );
    let pos = position(cache)?;
    ensure!(pos >= 0, "negative cache position {pos}");
    let mut st = embed(m, token, pos as u32, cache)?;
    let mut carry = hc::Carry::default();
    let mut tapped: Option<Vec<Array>> = taps.then(Vec::new);
    let pass = leo_mlx::signpost::Span::begin("moe_bearing_pass", 1);
    for op in schedule(&m.cfg) {
        match op {
            Op::Engram(l) => st.h = m.engram.run(l, &st.h, &st.engram, comm)?,
            Op::Attn(l) => {
                if let Some(t) = tapped.as_mut()
                    && TAP_LAYERS.contains(&l)
                {
                    let (hc, dim) = (m.cfg.hc_mult() as i32, m.cfg.dim() as i32);
                    t.push(ops::mean(&reshape(&st.h, &[1, 1, hc, dim])?, &[2], false)?);
                }
                attn_block(m, l, &mut st, &mut cache.layers[l], comm, &mut carry)?;
            }
            Op::Ffn(l) => {
                ffn_block(m, l, &mut st, &mut cache.layers[l], comm, &mut carry)?;
                cache.layers[l].offset = st.pos as i32 + 1;
            }
            Op::Flush => async_eval(&[&st.h, &st.pre])?,
        }
    }
    drop(pass);
    let taps = match tapped {
        Some(t) => {
            ensure!(
                t.len() == TAP_LAYERS.len(),
                "{} layers: no taps of layers {TAP_LAYERS:?}",
                m.cfg.n_layers()
            );
            Some(ops::concatenate(&t.iter().collect::<Vec<_>>(), -1)?)
        }
        None => None,
    };
    let x = head::final_norm(&st.h, &st.pre, &m.norm, m.cfg.norm_eps())?;
    debug_assert_eq!(x.dtype(), Dtype::BF16);
    Ok((x, taps))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Config {
        let dir = leo_paths::model_meta();
        Config::from_dir(&dir).unwrap()
    }

    #[test]
    fn engram_tables_lie_in_their_files() {
        let cfg = Config::from_dir(&leo_paths::reduced_model()).unwrap();
        let tables = engram_tables(&cfg).unwrap();
        assert_eq!(tables.len(), cfg.engram_layers().len());
        for (path, (off, rows, bytes)) in tables {
            let len = std::fs::metadata(path).unwrap().len() as usize;
            assert!(off > 8 && bytes == 256 && off + rows * bytes < len);
        }
    }

    #[test]
    fn schedule_places_engram_and_flushes() {
        let cfg = cfg();
        let s = schedule(&cfg);
        let engram: Vec<usize> = s
            .iter()
            .filter_map(|o| {
                if let Op::Engram(l) = o {
                    Some(*l)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(engram, cfg.engram_layers());
        assert_eq!(engram, [1, 14]);
        // Engram directly before its layer's attention.
        for l in engram {
            let i = s.iter().position(|o| *o == Op::Engram(l)).unwrap();
            assert_eq!(s[i + 1], Op::Attn(l));
        }
        // Every layer once, attention then feed-forward.
        let n = cfg.n_layers();
        for l in 0..n {
            let a = s.iter().position(|o| *o == Op::Attn(l)).unwrap();
            assert_eq!(s[a + 1], Op::Ffn(l));
        }
        assert_eq!(s.iter().filter(|o| matches!(o, Op::Attn(_))).count(), n);
        // A flush after layers 8, 16, ... (1-based), straight after that layer's feed-forward.
        let flushes: Vec<usize> = s
            .iter()
            .enumerate()
            .filter(|(_, o)| **o == Op::Flush)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(flushes.len(), n / 8);
        for (k, i) in flushes.into_iter().enumerate() {
            assert_eq!(s[i - 1], Op::Ffn(8 * (k + 1) - 1));
        }
    }

    use crate::test_models::{plain, reduced_dir};

    #[test]
    fn engram_cfg_from_config() {
        let cfg = Config::from_dir(&reduced_dir()).unwrap();
        let ec = engram_cfg(&cfg).unwrap();
        assert_eq!(ec.layer_ids, [1, 14]);
        assert_eq!((ec.dim, ec.hc_mult, ec.tables.len()), (5120, 4, 2));
    }

    /// The driver's own `embed` with the Engram wired, on the reduced model (rank 1 of 2).
    #[test]
    fn embed_with_engram() {
        let _g = leo_mlx::test::gpu_lock();
        let m = plain();
        let comm = leo_tp::Identity::new(1, 2);
        let mut cache = m.new_cache();
        assert_eq!(cache.layers[0].history.shape(), vec![1, 0]);

        let history = |c: &Cache| c.layers[0].history.to_vec::<i64>().unwrap();
        let tok = |t: u32| Array::from_slice(&[t], &[1]);
        let st = embed(&m, &tok(100), 0, &mut cache).unwrap();
        assert_eq!(history(&cache), [-1, -1, 74]);
        let row = leo_mlx::ops::take(&m.embed, &Array::from_slice(&[100i32], &[1]), 0).unwrap();
        let bits = |a: &Array| {
            let a = leo_mlx::ops::astype(a, Dtype::F32).unwrap();
            a.to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        };
        let want = bits(&row);
        let got = bits(&st.h);
        assert_eq!(got.len(), 4 * want.len());
        for stream in got.chunks(want.len()) {
            assert_eq!(stream, want);
        }
        assert_eq!(st.pre.to_vec::<f32>().unwrap(), [1.0, 0.0, 0.0, 0.0]);

        let prev = cache.layers[0].history.clone();
        let st = embed(&m, &tok(200), 1, &mut cache).unwrap();
        assert_eq!(history(&cache), [-1, 74, 174]);
        let (again, _) = m.engram.prepare(&tok(200), Some(&prev)).unwrap();
        assert_eq!(again.to_vec::<i64>().unwrap(), history(&cache));
        for l in [1, 14] {
            let out = m.engram.run(l, &st.h, &st.engram, &comm).unwrap();
            assert_eq!((out.dtype(), out.shape()), (Dtype::BF16, vec![4, 5120]));
            leo_mlx::eval(&[&out]).unwrap();
        }
    }

    #[test]
    fn position_checks_agreement() {
        let cfg = cfg();
        let mut cache = Cache::new(&cfg);
        assert_eq!(position(&cache).unwrap(), 0);
        cache.layers[3].offset = 2;
        assert!(position(&cache).is_err());
    }

    // ---- the whole decode step against the reduced-model references (tests/refs.lock) ----

    /// (argmax, logprob) of `logits` [2 · vocab] (whole vocabulary in the upper half) as the references' sampler:
    /// `lp = logits - logsumexp(logits)` in f32, the first largest `lp`.
    fn greedy(logits: &Array, vocab: i32) -> (usize, f32) {
        assert_eq!(logits.shape(), [2 * vocab]);
        let full = leo_mlx::ops::slice(logits, &[vocab], &[2 * vocab], &[1]).unwrap();
        let lse = leo_mlx::ops::logsumexp(&full, 0, false).unwrap();
        leo_mlx::eval(&[&full, &lse]).unwrap();
        let lse = lse.to_vec::<f32>().unwrap()[0];
        let lp: Vec<f32> = full
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|x| x - lse)
            .collect();
        let mut best = 0;
        for (i, &v) in lp.iter().enumerate() {
            if v > lp[best] {
                best = i;
            }
        }
        (best, lp[best])
    }

    /// Decode, teacher-forced with each sequence's decode inputs from its post-prefill cache, reproduces the
    /// references bit for bit: every step's greedy token and its f32 logprob, and the whole cache (every layer and
    /// slot, byte for byte) at each recorded snapshot step (1, 8, 130) up to the sequence's last step. `cases` is
    /// (sequence, last step). The references are the reference runtime's unfused reference decode on rank 1's shard
    /// with identity sums; its fused decode block (the one Leo ports) matched them bit for bit (meta.json
    /// "checks"). Runs on the references'
    /// configuration of the model (`verify::tests::model()`: full head, whole-wkv Engram; the logits are
    /// `[2 · vocab]`, the whole vocabulary in `[vocab, 2 · vocab)`).
    fn replay_refs(cases: &[(&str, usize)]) {
        use crate::dspark::verify::tests::{assert_cache_eq, model};
        use crate::fixtures::{bundle, json};
        let _g = leo_mlx::test::gpu_lock();
        let refs = bundle("refs");
        let seqs: Vec<_> = cases
            .iter()
            .map(|&(seq, last)| {
                let tokens = json(&refs.file(&format!("{seq}/tokens.json")));
                let ids = |k: &str| -> Vec<u32> {
                    tokens[k]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_u64().unwrap() as u32)
                        .collect()
                };
                let logprobs: Vec<f32> = tokens["logprobs"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap() as f32)
                    .collect();
                let (inputs, outputs) = (ids("decode_input_ids"), ids("output_ids"));
                assert_eq!(
                    (inputs.len(), outputs.len(), logprobs.len()),
                    (130, 130, 130)
                );
                assert!(last <= 130);
                let snaps: Vec<_> = [1usize, 8, 130]
                    .into_iter()
                    .filter(|&k| k <= last)
                    .map(|k| {
                        let name = format!("{seq}/step_{k:03}.safetensors");
                        (k, refs.file(&name))
                    })
                    .collect();
                let prefill = refs.file(&format!("{seq}/prefill.safetensors"));
                (seq, last, inputs, outputs, logprobs, prefill, snaps)
            })
            .collect();
        let m = model();
        let comm = leo_tp::Identity::new(1, 2);
        let vocab = m.cfg.vocab() as i32;
        let mut snapshots = 0;
        for (seq, last, inputs, outputs, logprobs, prefill, snaps) in &seqs {
            let mut cache = Cache::load_with(prefill, &m.cfg).unwrap();
            for k in 1..=*last {
                let logits = m.decode(inputs[k - 1], &mut cache, &comm).unwrap();
                if let Some((_, p)) = snaps.iter().find(|(s, _)| *s == k) {
                    let want = Cache::load_with(p, &m.cfg).unwrap();
                    assert_cache_eq(&format!("{seq} step {k}"), &cache, &want);
                    snapshots += 1;
                }
                let (token, lp) = greedy(&logits.0, vocab);
                assert_eq!(token as u32, outputs[k - 1], "{seq} step {k}: token");
                assert_eq!(
                    lp.to_bits(),
                    logprobs[k - 1].to_bits(),
                    "{seq} step {k}: logprob {lp} vs {}",
                    logprobs[k - 1]
                );
            }
        }
        assert_eq!(
            snapshots,
            seqs.iter().map(|s| s.6.len()).sum::<usize>(),
            "snapshots compared"
        );
    }

    /// All prompts through snapshots 1 and 8: filling, wrapped, both ratio-2 parities and
    /// top-k. The full 130-step oracle is in check-long; the edge is exercised separately.
    #[test]
    fn full_step_matches_refs() {
        replay_refs(&[("s1", 8), ("s2", 8), ("s3", 8)]);
    }

    #[test]
    #[ignore = "check-long: 130 steps per prompt, including s1 crossing the window and snapshot 130"]
    fn full_step_matches_refs_130() {
        replay_refs(&[("s1", 130), ("s2", 130), ("s3", 130)]);
    }

    /// Enter the window transition directly instead of teacher-forcing 112 earlier steps.
    /// Compare both full-model entry points on the last filling step and first wrapped step.
    #[test]
    fn decode_across_window_edge() {
        use crate::dspark::verify::tests::{assert_bits, assert_cache_eq};
        let _g = leo_mlx::test::gpu_lock();
        let m = plain();
        let comm = leo_tp::Identity::new(1, 2);
        let window = m.cfg.window();
        let ids: Vec<_> = (0..=window as u32).collect();
        let mut host = m.new_cache();
        m.prefill(&ids[..window - 1], &mut host, &comm).unwrap();
        let mut lazy = host.clone();
        for &id in &ids[window - 1..] {
            let want = m.decode(id, &mut host, &comm).unwrap().0;
            let token = Array::from_slice(&[id], &[1]);
            let got = m.decode_lazy(&token, &mut lazy, &comm).unwrap().0;
            assert_bits("window edge logits", &got, &want);
            assert_cache_eq("window edge cache", &lazy, &host);
            assert_eq!(position(&host).unwrap(), id as i32 + 1);
        }
    }
    fn logit_bits(a: &Array) -> Vec<u32> {
        a.to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    /// 8 host-token decode steps from `prefill` (s2's post-prefill cache): the cache digest and each step's (greedy
    /// token of rank 1's half, logits bits). Rank 0's half of the logits is the loopback's zeros.
    fn host_run(
        m: &Model,
        prefill: &std::path::Path,
        first: u32,
        comm: &leo_tp::Identity,
    ) -> (Vec<u8>, Vec<(u32, Vec<u32>)>) {
        let mut cache = Cache::load_with(prefill, &m.cfg).unwrap();
        let (mut token, mut seen) = (first, vec![]);
        for _ in 0..8 {
            let logits = m.decode(token, &mut cache, comm).unwrap().0;
            let bits = logit_bits(&logits);
            let half = bits.len() / 2;
            let upper: Vec<f32> = bits[half..].iter().map(|&b| f32::from_bits(b)).collect();
            let best = (0..half).fold(0, |b, i| if upper[i] > upper[b] { i } else { b });
            token = (half + best) as u32;
            seen.push((token, bits));
        }
        (cache.digest().to_vec(), seen)
    }

    /// `Model::decode` and `decode_lazy` on `Model::load`'s model (split head and Engram; `plain()`) from s2's
    /// post-prefill cache:
    /// - two host runs of 8 steps give the same cache digest, tokens and logits bits (determinism);
    /// - `decode_lazy` fed each step's greedy token as a lazy GPU scalar, with nothing read back until all 8 steps
    ///   are built (the one-step lookahead's dependency, stretched), gives the same tokens, logits bits and cache
    ///   digest as `decode` fed host tokens, and refuses an i32 input;
    /// - a host token outside the vocabulary (a request's prompt id) is refused by `decode(u32)` with a clear
    ///   error, before anything is built: the cache keeps its offsets and contents; the last id in range decodes.
    #[test]
    fn decode_host_lazy_and_refusals() {
        use crate::fixtures::{bundle, json};
        use leo_mlx::ops::{add, argmax, slice};
        let _g = leo_mlx::test::gpu_lock();
        let refs = bundle("refs");
        let prefill = refs.file("s2/prefill.safetensors");
        let tokens = json(&refs.file("s2/tokens.json"));
        let first = tokens["decode_input_ids"][0].as_u64().unwrap() as u32;
        let m = plain();
        let comm = leo_tp::Identity::new(1, 2);

        let (d1, host) = host_run(&m, &prefill, first, &comm);
        assert_eq!(host.len(), 8);

        let vocab = m.cfg.vocab() as i32;
        let half = vocab / 2;
        // the greedy token of rank 1's half, lazy
        let pick = |logits: &Array| {
            let upper = slice(logits, &[half], &[vocab], &[1]).unwrap();
            let i = argmax(&upper, 0, false).unwrap();
            add(&i, &Array::from_slice(&[half as u32], &[])).unwrap()
        };
        let mut cache = Cache::load_with(&prefill, &m.cfg).unwrap();
        let mut input = Array::from_slice(&[first], &[1]);
        let mut steps = vec![];
        for _ in 0..8 {
            let logits = m.decode_lazy(&input, &mut cache, &comm).unwrap().0;
            input = pick(&logits);
            steps.push((input.clone(), logits));
        }
        let lazy: Vec<(u32, Vec<u32>)> = steps
            .iter()
            .map(|(t, l)| (t.to_vec::<u32>().unwrap()[0], logit_bits(l)))
            .collect();
        assert!(
            host == lazy,
            "tokens or logits differ between decode and decode_lazy"
        );
        assert_eq!(d1, cache.digest().to_vec(), "cache digests differ (lazy)");
        assert!(
            m.decode_lazy(&Array::from_slice(&[1i32], &[1]), &mut cache, &comm)
                .is_err()
        );

        let (d2, again) = host_run(&m, &prefill, first, &comm);
        assert!(host == again, "tokens or logits differ between runs");
        assert_eq!(d1, d2, "cache digests differ between runs");

        let mut cache = Cache::load_with(&prefill, &m.cfg).unwrap();
        let (pos, digest) = (position(&cache).unwrap(), cache.digest());
        let vocab = m.cfg.vocab() as u32;
        for bad in [vocab, vocab + 1, u32::MAX] {
            let e = m
                .decode(bad, &mut cache, &comm)
                .err()
                .expect("out-of-range token decoded");
            assert_eq!(
                e.to_string(),
                format!("token {bad} outside the vocabulary of {vocab}")
            );
            assert_eq!(position(&cache).unwrap(), pos);
            assert_eq!(cache.digest(), digest, "a refused token changed the cache");
        }
        let logits = m.decode(vocab - 1, &mut cache, &comm).unwrap().0;
        leo_mlx::eval(&[&logits]).unwrap();
        assert_eq!(position(&cache).unwrap(), pos + 1);
    }
}
