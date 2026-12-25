//! The DSpark verify block (docs/dspark.md §2.2 and §8): R = K + 1 rows (`next_main`, then the K drafts) through
//! the 40 layers on the verify kernels (rows kernels below `TILE_ROWS`, wide tiles from it), the head halves, the
//! split-vocabulary maxima targets, the in-graph accept rule, and the stash for the rollback by m. A sampled request
//! takes [`Model::verify_sampled`]: the same layers and halves, then [`sampled_heads`] on the gathered rows instead of
//! the maxima targets.
//!
//! Sub-modules: [`attn`] / [`index`] (the attention sublayer, compressor and indexer), [`ffn`], [`engram`], [`head`]
//! (head, targets, accept), [`rollback`] (the stash and the rollback). The kernels are `kernels::dspark_verify`.

pub(crate) mod attn;
pub(crate) mod batch;
pub(crate) mod engram;
pub(crate) mod ffn;
pub(crate) mod head;
pub(crate) mod index;
pub(crate) mod rollback;

use std::sync::{Mutex, MutexGuard, OnceLock};

use anyhow::{Result, anyhow, ensure};
use leo_mlx::{Array, Dtype, async_eval, graph, ops};
use leo_tp::Collective;

use super::sample;
use crate::kernels::dspark_verify::native::Projections;
use crate::kernels::dspark_verify::proj::MAX_TILE_ROWS;
use crate::kernels::dspark_verify::{SAMPLED_TILE_ROWS, TILE_ROWS, VerifyKernels};
use crate::kernels::sampler::{self, Drafts};
use crate::{Cache, Model};
pub use batch::VerifyStream;
use batch::row_slice;
pub use rollback::VerifyStash;

/// The layers whose inputs' stream means are the draft's taps (the draft model's `dspark_target_layer_ids`; the
/// target's config leaves it empty, docs/dspark.md §9 `meta.json` `taps`).
pub(crate) const TAP_LAYERS: [usize; 3] = [37, 38, 39];

/// The most rows a verify block takes (the projections' `MAX_TILE_ROWS`). Every sum of the block is one TpAllSum
/// dispatch (up to `tpc::MAX_MSGS` messages); the head (16 rows per call) and the MoE's shared down (16) run in exact
/// row chunks.
pub(crate) const MAX_ROWS: usize = MAX_TILE_ROWS;
const _: () = assert!(MAX_ROWS <= leo_tp::tpc::MAX_MSGS as usize);

/// A verify block's outputs, all lazy (docs/dspark.md §8).
pub struct VerifyOut {
    /// i32 [1 + R + K + 1] = [m, targets (R), drafts (K), exact]: the cycle's one host read.
    pub packet: Array,
    /// i32 [1], the in-graph m (cumprod rule).
    pub accepted: Array,
    /// u32 [1], targets[m].
    pub anchor: Array,
    /// bf16 [1, R, 3 · dim]: the mean over the hc streams of the inputs of layers 37, 38, 39.
    pub taps: Array,
    /// f32 [R, V]: the gathered rows minus logsumexp (the emitted log-probabilities and the `exact == 0` fallback).
    pub logprobs: Array,
    /// f32 [R]: emitted log-probabilities at the packet's targets without materializing `[R, V]` (sampled verify).
    pub lps: Option<Array>,
    /// f32 [R, V]: p, the nucleus distributions the accept rule and the draws used (sampled verify). A cycle drops them
    /// before the evaluation unless it keeps them ([`super::Cycle::keep_rows`]).
    pub probs: Option<Array>,
    /// What [`Beside`] made of the taps, where the verify had one.
    pub keys: Option<Vec<Array>>,
}

/// Work on the taps bf16 [1, R, 3 · dim] that a sampled verify of one stream runs while its gather exchanges the halves
/// ([`head::gather_beside`]): the committed rows' ring keys of the draft prepared next.
pub type Beside<'a> = &'a dyn Fn(&Array) -> Result<Vec<Array>>;

/// The R rows between sublayers: h bf16 [R, hc · dim] and the pre weights f32 [R, hc] of the next mix.
pub(crate) struct Rows {
    pub h: Array,
    pub pre: Array,
}

/// The attention sublayer's output for the FFN side's mix (POST): the summed attention output bf16 [R, dim] and the
/// attention mix's coefficients (pre f32 [R, hc], post f32 [R, hc], comb f32 [R, hc · hc]).
pub(crate) struct AttnOut {
    pub a: Array,
    pub pre: Array,
    pub post: Array,
    pub comb: Array,
}

/// The sampled head's inputs ([`Model::verify_sampled`]).
#[derive(Clone, Copy)]
pub struct SampledVerify<'a> {
    /// f32 [K, V]: the distributions the K drafts were drawn from (the draft block's `probs` rows, one-hot rows for
    /// a context copy).
    pub q: &'a Array,
    pub temperature: f32,
    pub top_p: f32,
    /// The K accept uniforms.
    pub accept: &'a [f32],
    /// The residual / bonus uniform.
    pub residual: f32,
}

/// The sampled head's outputs of one stream ([`sampled_heads`]), as [`VerifyOut`] holds them.
pub(crate) struct SampledHead {
    pub packet: Array,
    pub accepted: Array,
    pub anchor: Array,
    pub logprobs: Array,
    pub lps: Array,
    pub probs: Array,
}

/// The sampled heads of B >= 1 streams (each: its drafts u32 [K], K >= 0, and its settings) from their gathered rows
/// f32 [N, V] (biases added; N = Σ (K + 1), stream after stream), in one pass over all of them: `sample::probs_rows` at
/// each stream's temperature and top_p, `sample::spec_accept`'s rule per stream (`sampler::accept_rows`; K = 0 draws from
/// p_0 at `residual`, as the bonus), the log-probabilities and the emitted lps at the packets' targets. A packet's last
/// slot is 1 iff its stream's rows are finite. Each stream's outputs are views of the joined ones and do not depend on
/// the other streams. Lazy.
pub(crate) fn sampled_heads(
    rows: &Array,
    streams: &[(&Array, SampledVerify)],
) -> Result<Vec<SampledHead>> {
    let vocab = rows.shape().last().copied().unwrap_or(0);
    let (mut ks, mut params, mut residual) = (vec![], vec![], vec![]);
    let (mut q, mut tokens, mut accept) = (vec![], vec![], Vec::<f32>::new());
    for (drafts, s) in streams {
        let k = drafts.shape().first().copied().unwrap_or(0);
        ensure!(
            s.accept.len() == k as usize && s.q.shape() == [k, vocab],
            "{} accept uniforms and q {:?} for {k} drafts over {vocab}",
            s.accept.len(),
            s.q.shape()
        );
        ks.push(k);
        params.extend(vec![(s.temperature, s.top_p); k as usize + 1]);
        residual.push(s.residual);
        if k > 0 {
            q.push(s.q.clone());
            tokens.push(ops::astype(drafts, Dtype::U32)?);
            accept.extend(s.accept);
        }
    }
    let drafts = if q.is_empty() {
        None
    } else {
        Some(Drafts {
            q: join(&q)?,
            tokens: join(&tokens)?,
            accept: Array::from_slice(&accept, &[i32::try_from(accept.len())?]),
        })
    };
    let u = Array::from_slice(&residual, &[i32::try_from(residual.len())?]);
    let (p, finite) = sample::probs_rows(rows, &params)?;
    let out = sampler::accept_rows(&p, &finite, drafts.as_ref(), &u, &ks)?;
    let lse = ops::logsumexp(rows, -1, true)?;
    let logprobs = ops::subtract(rows, &lse)?;
    let at = ops::take_along_axis(rows, &ops::expand_dims(&out.targets, &[-1])?, -1)?;
    let lps = ops::squeeze(&ops::subtract(&at, &lse)?, &[-1])?;
    let mut first = 0;
    let mut heads = Vec::with_capacity(ks.len());
    for (b, k) in ks.into_iter().enumerate() {
        let r = k as usize + 1;
        heads.push(SampledHead {
            packet: row_slice(&out.packets, 2 * first + b, 2 * r + 1)?,
            accepted: row_slice(&out.accepted, b, 1)?,
            anchor: row_slice(&out.anchors, b, 1)?,
            logprobs: row_slice(&logprobs, first, r)?,
            lps: row_slice(&lps, first, r)?,
            probs: row_slice(&p, first, r)?,
        });
        first += r;
    }
    Ok(heads)
}

/// The arrays `v` joined along axis 0 (one alone as it is).
pub(crate) fn join(v: &[Array]) -> Result<Array> {
    match v {
        [one] => Ok(one.clone()),
        _ => ops::concatenate(&v.iter().collect::<Vec<_>>(), 0),
    }
}

/// The block's layers and this rank's head half ([`Model::verify_trunk`]).
pub(crate) struct Trunk {
    pub(crate) taps: Array,
    #[cfg(test)]
    head_x: Array,
    pub(crate) half: Array,
}

/// [`VerifyOut`] and the head's intermediate values the reference tests compare.
pub(crate) struct Block {
    pub out: VerifyOut,
    /// The head input bf16 [R, dim].
    #[cfg(test)]
    pub head_x: Array,
    /// This rank's logits f32 [R, V / size], biases added.
    #[cfg(test)]
    pub half: Array,
    /// The summed maxima payload bf16 [dim].
    #[cfg(test)]
    pub payload: Array,
    /// The split-vocabulary targets i32 [R] and exact i32 [1].
    #[cfg(test)]
    pub targets: Array,
    #[cfg(test)]
    pub exact: Array,
}

/// The verify kernels, built by the first call for its model (config and rank count) and kept for the process: when the
/// draft loads, or without one on the first batched step. One model per process, as `head.rs`'s kernel: a call for
/// another model is refused.
pub(crate) fn kernels(m: &Model) -> Result<MutexGuard<'static, ([u8; 32], usize, VerifyKernels)>> {
    static KERNELS: OnceLock<Mutex<([u8; 32], usize, VerifyKernels)>> = OnceLock::new();
    let key = (m.cfg.sha(), m.size);
    if KERNELS.get().is_none() {
        let k = VerifyKernels::new(&m.cfg, m.size)?;
        let _ = KERNELS.set(Mutex::new((key.0, key.1, k)));
    }
    let g = KERNELS
        .get()
        .expect("set above")
        .lock()
        .map_err(|_| anyhow!("verify kernels lock poisoned"))?;
    ensure!(
        (g.0, g.1) == key,
        "the verify kernels were built for another model"
    );
    Ok(g)
}

/// The embedding of the block's ids u32 [R] on every hc stream (h bf16 [R, hc · dim]) and pre one-hot on stream 0
/// (f32 [R, hc]), as `language.py` builds a forward's input.
pub(crate) fn embed(m: &Model, ids: &Array) -> Result<Rows> {
    let (hc, dim) = (m.cfg.hc_mult() as i32, m.cfg.dim() as i32);
    let r = ids.shape()[0];
    let rows = ops::take(&m.embed, &ops::astype(ids, Dtype::I32)?, 0)?;
    let h = ops::broadcast_to(&ops::reshape(&rows, &[r, 1, dim])?, &[r, hc, dim])?;
    let h = ops::reshape(&ops::contiguous(&h)?, &[r, hc * dim])?;
    let mut one_hot = vec![0f32; hc as usize];
    one_hot[0] = 1.0;
    let pre = ops::broadcast_to(&Array::from_slice(&one_hot, &[1, hc]), &[r, hc])?;
    Ok(Rows { h, pre })
}

/// The summed split-vocabulary maxima payload of this rank's logits y f32 [R, V / size]: each rank packs its half
/// (`size` 2); a rank holding the whole vocabulary (`size` 1) packs both halves itself (the reference runtime's one-Mac
/// `one_mac_targets`). Returns (payload bf16 [dim], the entries per half).
pub(crate) fn payload(y: &Array, dim: usize, comm: &dyn Collective) -> Result<(Array, usize)> {
    let s = y.shape();
    match comm.size() {
        2 => Ok((
            comm.sum_partial(&head::maxima_payload(y, comm.rank(), dim)?)?,
            s[1] as usize,
        )),
        1 => {
            ensure!(s[1] % 2 == 0, "{} logits do not split in halves", s[1]);
            let h = s[1] / 2;
            let mut halves = ops::split_at(y, &[h], 1)?;
            let (b, a) = (halves.pop().expect("two"), halves.pop().expect("two"));
            let p = ops::add(
                &head::maxima_payload(&ops::contiguous(&a)?, 0, dim)?,
                &head::maxima_payload(&ops::contiguous(&b)?, 1, dim)?,
            )?;
            Ok((comm.sum_partial(&p)?, h as usize))
        }
        n => anyhow::bail!("the split-vocabulary targets take 1 or 2 ranks, not {n}"),
    }
}

impl Model {
    /// The verify block of `next_main` (u32 [1]) and `drafts` (u32 [K], K >= 1), R = K + 1 rows, at the cache's
    /// position; both ids lazy. `biases`: logit biases (index, value), added per half. Advances every layer's offset
    /// by R and returns the outputs and the stash the rollback consumes.
    pub fn verify(
        &self,
        next_main: &Array,
        drafts: &Array,
        biases: &[(u32, f32)],
        cache: &mut Cache,
        comm: &dyn Collective,
    ) -> Result<(VerifyOut, VerifyStash)> {
        let (b, stash) = self.verify_block(next_main, drafts, biases, cache, comm)?;
        Ok((b.out, stash))
    }

    /// [`Model::verify`] for a sampled request: the same block, then [`sampled_heads`] on the gathered rows (biases
    /// added), its packet in the greedy one's layout. No split-vocabulary maxima payload (both ranks skip that sum
    /// alike); `logprobs` as the greedy verify's: the model's, independent of temperature and top_p.
    /// `beside`: work for the time of the gather, returned as `keys`.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_sampled(
        &self,
        next_main: &Array,
        drafts: &Array,
        biases: &[(u32, f32)],
        s: &SampledVerify,
        cache: &mut Cache,
        comm: &dyn Collective,
        beside: Option<Beside<'_>>,
    ) -> Result<(VerifyOut, VerifyStash)> {
        let tiles = SAMPLED_TILE_ROWS;
        self.verify_sampled_tiles(next_main, drafts, biases, s, cache, comm, tiles, beside)
    }

    /// [`Model::verify_sampled`] on the kernels of `tile_rows`.
    #[allow(clippy::too_many_arguments)]
    fn verify_sampled_tiles(
        &self,
        next_main: &Array,
        drafts: &Array,
        biases: &[(u32, f32)],
        s: &SampledVerify,
        cache: &mut Cache,
        comm: &dyn Collective,
        tile_rows: usize,
        beside: Option<Beside<'_>>,
    ) -> Result<(VerifyOut, VerifyStash)> {
        let k = drafts.shape().first().copied().unwrap_or(0);
        ensure!(
            s.accept.len() == k as usize,
            "{} accept uniforms for {k} drafts",
            s.accept.len()
        );
        let (t, stash) = self.verify_trunk(next_main, drafts, biases, cache, comm, tile_rows)?;
        let (rows, keys) = match beside {
            None => (head::gather(&t.half, comm)?, None),
            Some(work) => {
                let taps = std::slice::from_ref(&t.taps);
                let work = |sent: &Array| work(&graph::after(taps, sent)?[0]);
                let (rows, keys) = head::gather_beside(&t.half, comm, work)?;
                (rows, Some(keys))
            }
        };
        let h = sampled_heads(&rows, &[(drafts, *s)])?
            .pop()
            .ok_or_else(|| anyhow!("a sampled head of one stream returned nothing"))?;
        let out = VerifyOut {
            packet: h.packet,
            accepted: h.accepted,
            anchor: h.anchor,
            taps: t.taps,
            logprobs: h.logprobs,
            lps: Some(h.lps),
            probs: Some(h.probs),
            keys,
        };
        Ok((out, stash))
    }

    /// [`Model::verify`] with the head's intermediate values.
    pub(crate) fn verify_block(
        &self,
        next_main: &Array,
        drafts: &Array,
        biases: &[(u32, f32)],
        cache: &mut Cache,
        comm: &dyn Collective,
    ) -> Result<(Block, VerifyStash)> {
        self.verify_block_tiles(next_main, drafts, biases, cache, comm, TILE_ROWS)
    }

    /// A solo verify on the kernels of `tile_rows` ([`Model::trunk`]) with the head of [`Model::verify`] (greedy, `s`
    /// None) or [`Model::verify_sampled`]: the reference a batched stream on another kernel band compares with.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_tiles(
        &self,
        next_main: &Array,
        drafts: &Array,
        biases: &[(u32, f32)],
        s: Option<&SampledVerify>,
        cache: &mut Cache,
        comm: &dyn Collective,
        tile_rows: usize,
    ) -> Result<(VerifyOut, VerifyStash)> {
        let Some(s) = s else {
            let (b, stash) =
                self.verify_block_tiles(next_main, drafts, biases, cache, comm, tile_rows)?;
            return Ok((b.out, stash));
        };
        self.verify_sampled_tiles(next_main, drafts, biases, s, cache, comm, tile_rows, None)
    }

    /// [`Model::verify_block`] on the kernels of `tile_rows`.
    fn verify_block_tiles(
        &self,
        next_main: &Array,
        drafts: &Array,
        biases: &[(u32, f32)],
        cache: &mut Cache,
        comm: &dyn Collective,
        tile_rows: usize,
    ) -> Result<(Block, VerifyStash)> {
        let (t, stash) = self.verify_trunk(next_main, drafts, biases, cache, comm, tile_rows)?;
        let r = drafts.shape()[0] + 1;
        let (payload, per_half) = payload(&t.half, self.cfg.dim(), comm)?;
        let logprobs = head::logprobs(&t.half, comm)?;
        let (targets, exact) = head::targets(&payload, r as usize, per_half)?;
        let (packet, accepted, anchor) = head::accept(&targets, drafts, &exact)?;
        let out = VerifyOut {
            packet,
            accepted,
            anchor,
            taps: t.taps,
            logprobs,
            lps: None,
            probs: None,
            keys: None,
        };
        let block = Block {
            out,
            #[cfg(test)]
            head_x: t.head_x,
            #[cfg(test)]
            half: t.half,
            #[cfg(test)]
            payload,
            #[cfg(test)]
            targets,
            #[cfg(test)]
            exact,
        };
        Ok((block, stash))
    }

    /// The block's layers and this rank's head half: R = K + 1 rows through the 40 layers (the cache advanced by R),
    /// the taps, the head input and this rank's logits with the biases.
    pub(crate) fn verify_trunk(
        &self,
        next_main: &Array,
        drafts: &Array,
        biases: &[(u32, f32)],
        cache: &mut Cache,
        comm: &dyn Collective,
        tile_rows: usize,
    ) -> Result<(Trunk, VerifyStash)> {
        let (ns, ds) = (next_main.shape(), drafts.shape());
        ensure!(
            ns == [1] && ds.len() == 1 && ds[0] >= 1,
            "verify of next_main {ns:?} and drafts {ds:?}, expected [1] and [K], K >= 1"
        );
        let ids = ops::concatenate(
            &[
                &ops::astype(next_main, Dtype::U32)?,
                &ops::astype(drafts, Dtype::U32)?,
            ],
            0,
        )?;
        self.trunk(&ids, biases, cache, comm, tile_rows)
    }

    /// [`Model::verify_trunk`] on the block's ids u32 [R], R >= 1 (the checked entry takes R >= 2). The rows kernels
    /// run when R < `tile_rows`, the wide tiles from it.
    pub(crate) fn trunk(
        &self,
        ids: &Array,
        biases: &[(u32, f32)],
        cache: &mut Cache,
        comm: &dyn Collective,
        tile_rows: usize,
    ) -> Result<(Trunk, VerifyStash)> {
        let _verify = leo_mlx::signpost::Span::begin("verify_model", ids.shape()[0] as u64);
        let (head_x, taps, stash) = self.hidden(ids, cache, comm, tile_rows)?;
        let half_rows = u32::try_from(self.head_half.shape()[0])?;
        let first = u32::try_from(comm.rank())? * half_rows;
        let half = head::half_logits(&head_x, &self.head_half, biases, first)?;
        #[cfg(test)]
        let half = match kernels(self)?.2.solo_head() {
            Some(h) => head::biased(h.call(&head_x, &self.head_half)?, biases, first)?,
            None => half,
        };
        let trunk = Trunk {
            taps,
            #[cfg(test)]
            head_x: ops::astype(&head_x, Dtype::BF16)?,
            half,
        };
        Ok((trunk, stash))
    }

    /// [`Model::trunk`] up to the head: (the head's input, bf16 values as f32 [R, dim], the taps, the stash).
    pub(crate) fn hidden(
        &self,
        ids: &Array,
        cache: &mut Cache,
        comm: &dyn Collective,
        tile_rows: usize,
    ) -> Result<(Array, Array, VerifyStash)> {
        let r = ids.shape()[0];
        ensure!(
            (1..=MAX_ROWS as i32).contains(&r),
            "a verify block of {r} rows (1 ..= {MAX_ROWS})"
        );
        let use_tiles = (r as usize) >= tile_rows;
        let before = crate::decode::position(cache)?;
        let guard = kernels(self)?;
        let k = &guard.2;
        let cfg = &self.cfg;

        let engram_path = Projections::from(false);
        #[cfg(test)]
        let engram_path = k.solo(engram_path);
        let engram_proj = k.engram(engram_path);
        let history = cache.layers[0].history.clone();
        let fresh = history.shape().last() == Some(&0);
        let (new_history, mut engram_rows) =
            engram::prepare(self, ids, (!fresh).then_some(&history))?;
        let mut stash = VerifyStash::new(ops::reshape(ids, &[1, r])?, before, history);
        let mut rows = embed(self, ids)?;
        let mut shared = index::BlockShared::default();
        let mut taps = Vec::with_capacity(TAP_LAYERS.len());
        let pass = leo_mlx::signpost::Span::begin("moe_bearing_pass", r as u64);
        for (l, c) in cache.layers.iter_mut().enumerate() {
            leo_mlx::tap::layer(l);
            if cfg.engram_layers().contains(&l) {
                rows.h = engram::run(self, engram_proj, l, &rows.h, &engram_rows, comm)?;
            }
            if TAP_LAYERS.contains(&l) {
                taps.push(rows.h.clone());
            }
            let (a, layer_stash) =
                attn::attn_block(self, k, l, &rows, before, c, &mut shared, comm, use_tiles)?;
            rows = ffn::ffn_block_one(self, k, l, &rows, &a, comm, use_tiles)?;
            c.offset = before + r;
            stash.layers.push(layer_stash);
            if leo_mlx::tap::eval_layer(l, cfg.n_layers()) {
                async_eval(&[&rows.h, &rows.pre])?;
            }
            engram::project_ahead(self, engram_proj, l, &rows.h, &mut engram_rows)?;
        }
        drop(pass);
        cache.layers[0].history = new_history;
        ensure!(
            taps.len() == TAP_LAYERS.len(),
            "{} layers: no taps of layers {TAP_LAYERS:?}",
            cfg.n_layers()
        );
        leo_mlx::tap::layer(cfg.n_layers());
        let taps = k.taps.call(&taps, cfg.hc_mult() as i32)?;
        Ok((head::head_input(self, k, &rows)?, taps, stash))
    }

    /// The arrays a serving verify cycle evaluates for a block of `ids` u32 [R], R >= 1 (`Cycle::step`, steps 2 and 3),
    /// plus the taps: the trunk (`tile_rows` as [`Model::trunk`]) and [`Model::probe_head`]. Returns [packet or
    /// targets, lps, taps]. For measurement (`probe`): the cache advances by R and every row is kept.
    pub(crate) fn probe_block(
        &self,
        ids: &Array,
        cache: &mut Cache,
        comm: &dyn Collective,
        tile_rows: usize,
        sampling: Option<(f32, f32)>,
    ) -> Result<Vec<Array>> {
        let (t, _stash) = self.trunk(ids, &[], cache, comm, tile_rows)?;
        let mut out = self.probe_head(&t.half, ids, comm, sampling)?;
        out.push(t.taps);
        Ok(out)
    }

    /// The head of a serving verify cycle on this rank's logits `half` f32 [R, V / size] of the block `ids` u32 [R]
    /// (R >= 1, no logit biases): returns [packet, lps] as the cycle evaluates them.
    /// - Greedy (`sampling` None, [`Model::verify`]): the summed split-vocabulary maxima payload, the targets and for
    ///   R >= 2 the in-graph accept packet (R = 1: the targets), and the emitted log-probabilities: `head::logprobs`
    ///   (the gathered rows minus their full-vocabulary logsumexp) taken at the packet's targets.
    /// - Sampled (`sampling` Some((temperature, top_p)), [`Model::verify_sampled`], R >= 2): the gathered rows, their
    ///   logsumexp, `sample::probs_rows` (the nucleus), `sample::spec_accept` of the K = R - 1 drafts against a q of
    ///   the first K rows of that distribution (a realistic draft distribution) with fixed uniforms, and lps = the
    ///   gathered rows at the packet's targets minus the logsumexp. Nothing else (the [R, V] logprobs of `VerifyOut`
    ///   stay unevaluated, as in serving).
    pub(crate) fn probe_head(
        &self,
        half: &Array,
        ids: &Array,
        comm: &dyn Collective,
        sampling: Option<(f32, f32)>,
    ) -> Result<Vec<Array>> {
        let r = ids.shape()[0];
        let drafts = || ops::slice(ids, &[1], &[r], &[1]);
        let at = |rows: &Array, targets: &Array| -> Result<Array> {
            let t = ops::reshape(targets, &[r, 1])?;
            ops::reshape(&ops::take_along_axis(rows, &t, 1)?, &[r])
        };
        match sampling {
            Some((temperature, top_p)) => {
                ensure!(r >= 2, "a sampled verify block needs R >= 2");
                let rows = head::gather(half, comm)?;
                let lse = ops::logsumexp(&rows, -1, true)?;
                let (p, finite) =
                    sample::probs_rows(&rows, &vec![(temperature, top_p); r as usize])?;
                let v = rows.shape()[1];
                let q = ops::slice(&p, &[0, 0], &[r - 1, v], &[1, 1])?;
                let accept = Array::from_slice(&vec![0.5f32; r as usize - 1], &[r - 1]);
                let (packet, ..) = sample::spec_accept(
                    &p,
                    &q,
                    &drafts()?,
                    &accept,
                    &Array::from_slice(&[0.5f32], &[]),
                    &finite,
                )?;
                let targets = ops::slice(&packet, &[1], &[1 + r], &[1])?;
                let lps = ops::subtract(&at(&rows, &targets)?, &ops::reshape(&lse, &[r])?)?;
                Ok(vec![packet, lps])
            }
            None => {
                let (payload, per_half) = payload(half, self.cfg.dim(), comm)?;
                let (targets, exact) = head::targets(&payload, r as usize, per_half)?;
                let logprobs = head::logprobs(half, comm)?;
                let (packet, targets) = if r >= 2 {
                    let packet = head::accept(&targets, &drafts()?, &exact)?.0;
                    let t = ops::slice(&packet, &[1], &[1 + r], &[1])?;
                    (packet, t)
                } else {
                    (targets.clone(), targets)
                };
                Ok(vec![packet, at(&logprobs, &targets)?])
            }
        }
    }

    /// Layer by layer on `ids` u32 [R], R >= 1: each layer's rows-kernels and wide-tile outputs on the same input (the
    /// rows output of the layer before), as (h rows, pre rows, h tiles, pre tiles). Isolates each layer's gap
    /// between the two kernel choices from the amplification of a whole block's chain.
    #[cfg(test)]
    pub(crate) fn layer_gaps(
        &self,
        ids: &Array,
        base: &Cache,
        comm: &dyn Collective,
    ) -> Result<Vec<(Array, Array, Array, Array)>> {
        let r = ids.shape()[0];
        let before = crate::decode::position(base)?;
        let guard = kernels(self)?;
        let k = &guard.2;
        let history = base.layers[0].history.clone();
        let fresh = history.shape().last() == Some(&0);
        let (_, engram_rows) = engram::prepare(self, ids, (!fresh).then_some(&history))?;
        let (mut c_rows, mut c_tiles) = (base.clone(), base.clone());
        let (mut sh_rows, mut sh_tiles) =
            (index::BlockShared::default(), index::BlockShared::default());
        let mut input = embed(self, ids)?;
        let mut out = Vec::new();
        for l in 0..self.cfg.n_layers() {
            if self.cfg.engram_layers().contains(&l) {
                input.h = engram::run(self, &k.proj, l, &input.h, &engram_rows, comm)?;
            }
            let layer = |tiles: bool, c: &mut Cache, sh: &mut index::BlockShared| -> Result<Rows> {
                let (a, _) = attn::attn_block(
                    self,
                    k,
                    l,
                    &input,
                    before,
                    &mut c.layers[l],
                    sh,
                    comm,
                    tiles,
                )?;
                c.layers[l].offset = before + r;
                ffn::ffn_block_one(self, k, l, &input, &a, comm, tiles)
            };
            let rows = layer(false, &mut c_rows, &mut sh_rows)?;
            let tiles = layer(true, &mut c_tiles, &mut sh_tiles)?;
            out.push((
                rows.h.clone(),
                rows.pre.clone(),
                tiles.h.clone(),
                tiles.pre.clone(),
            ));
            input = rows;
        }
        Ok(out)
    }

    /// The packet when `exact` is 0: targets from the argmax of the gathered rows (first index on ties).
    pub fn verify_fallback(&self, out: &VerifyOut, drafts: &Array) -> Result<Array> {
        head::fallback(self, &out.logprobs, drafts)
    }

    /// Rolls the cache back to the first m + 1 rows of the stash's block; m (host, after the clamps) = K keeps the
    /// cache and drops the stash. Lazy.
    pub fn rollback(&self, cache: &mut Cache, stash: VerifyStash, m: usize) -> Result<()> {
        rollback::rollback(
            cache,
            stash,
            m,
            self.cfg.window(),
            &self.engram.hash_only,
            self.engram.depth,
        )
    }
}

#[cfg(test)]
pub(crate) mod tests {
    //! The verify block's test harness: the reduced model in the one-Mac configuration of the references and the
    //! reference bundle (`tests/refs.lock` line `dspark-refs <sha>`, docs/dspark.md §9). Missing data fails.
    //!
    //! One-Mac configuration (docs/dspark.md §10): rank 1's shard, sums the identity, **whole head** (`head_half` is
    //! the full head) and **whole Engram wkv** (`Identity::new(0, 1)`: a split with `Identity(1, 2)` would zero
    //! rank 0's stream gates). The head and maxima functions take a rank, so a test sums rank 0's and rank 1's
    //! payloads of the full logits itself.
    //!
    //! Lock order: take `leo_mlx::test::gpu_lock()` first, then [`model`].

    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::{Mutex, MutexGuard, OnceLock};

    use leo_mlx::{Array, graph};
    use leo_tp::Identity;
    use leo_weights::WeightSource;

    use crate::decode::engram::Engram;
    use crate::decode::engram_cfg;
    use crate::fixtures::{Bundle, bundle, json};
    use crate::{Cache, Config, Model};

    /// The verify cases of the bundle (`verify/<name>/`): attention modes A (40, 125), B (300, 300-repeat), C (1101).
    pub(crate) const CASES: [&str; 5] = [
        "40-random",
        "125-random",
        "300-random",
        "300-repeat",
        "1101-random",
    ];

    /// Block rows with references: R = 2 ..= 6.
    pub(crate) const ROWS: std::ops::RangeInclusive<usize> = 2..=6;

    /// From this R the bundle holds `rollback_R<r>_a<a>` caches; below it the rollback equals `decode_<a + 1>`.
    pub(crate) const ROLLBACK_ROWS: usize = 5;

    /// Block rows with per-layer `layer.<l>.h3` / `layer.<l>.pre` references.
    pub(crate) const LAYER_ROWS: [usize; 3] = [4, 5, 6];

    /// The reduced model's directory.
    pub(crate) fn reduced_dir() -> PathBuf {
        leo_paths::reduced_model()
    }

    /// The reduced model, rank 1 of 2, in the references' one-Mac configuration: the full head in `head_half` and
    /// the Engram rebuilt with `Identity::new(0, 1)` (whole wkv). Loaded once per test binary; take
    /// `gpu_lock()` before it.
    pub(crate) fn model() -> MutexGuard<'static, Model> {
        static MODEL: OnceLock<Mutex<Model>> = OnceLock::new();
        MODEL
            .get_or_init(|| {
                let dir = reduced_dir();
                let cfg = Config::from_dir(&dir).unwrap();
                let shards = crate::test_models::shards();
                let mut m = shards.model(1).unwrap();
                m.head_half = crate::load::head_half(
                    &shards.get("language_model.head.weight").unwrap(),
                    0,
                    1,
                )
                .unwrap();
                m.engram = Engram::load(
                    &engram_cfg(&cfg).unwrap(),
                    &dir,
                    shards,
                    &Identity::new(0, 1),
                    crate::fixtures::token_map,
                )
                .unwrap();
                // MLX streams are per thread: an array left lazy here evaluates only on the loading thread, and
                // the tests that use the model run on others. So every weight is evaluated now.
                leo_mlx::eval(&model_arrays(&m)).unwrap();
                Mutex::new(m)
            })
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Every weight array of `m` (the Engram's are evaluated by its constructor).
    pub(crate) fn model_arrays(m: &Model) -> Vec<&Array> {
        let mut v = vec![&m.embed, &m.norm, &m.head_half];
        for l in &m.layers {
            let (a, f) = (&l.attn, &l.ffn);
            v.extend([
                &a.attn_norm,
                &a.hc_attn_fn,
                &a.hc_attn_base,
                &a.hc_attn_scale,
                &a.wo_a,
                &a.attn_sink,
                &a.q_norm,
                &a.kv_norm,
            ]);
            for p in [&a.wq_a, &a.wq_b, &a.wkv, &a.wo_a_mx, &a.wo_b] {
                v.extend([&p.weight, &p.scales]);
            }
            if let Some(c) = &a.compressor {
                v.extend([&c.wkv, &c.norm]);
                v.extend([&c.wgate, &c.wkv32, &c.wgate32].into_iter().flatten());
            }
            if let Some(i) = &a.indexer {
                v.extend([&i.wq_b.weight, &i.wq_b.scales, &i.weights_proj]);
                v.extend([&i.wk, &i.k_norm].into_iter().flatten());
            }
            v.extend([
                &f.ffn_norm,
                &f.hc_ffn_fn,
                &f.hc_ffn_base,
                &f.hc_ffn_scale,
                &f.gate_weight,
                &f.gate_bias,
            ]);
            v.extend(&f.gate_bias_vl);
            for p in [
                &f.experts_w1,
                &f.experts_w3,
                &f.experts_w2,
                &f.shared_experts_w1,
                &f.shared_experts_w3,
                &f.shared_experts_w2,
            ] {
                v.extend([&p.weight, &p.scales]);
            }
        }
        v
    }

    /// One verify case of the bundle (`verify/<name>/`).
    pub(crate) struct Case {
        pub name: &'static str,
        refs: Bundle,
        /// `tokens.json`.
        pub tokens: serde_json::Value,
    }

    impl Case {
        pub(crate) fn open(name: &'static str) -> Case {
            let refs = bundle("dspark-refs");
            let tokens = json(&refs.file(&format!("verify/{name}/tokens.json")));
            Case { name, refs, tokens }
        }

        /// The cache offset before the block (the prefill length).
        pub(crate) fn before(&self) -> i32 {
            self.tokens["offsets"]["prefill"].as_i64().unwrap() as i32
        }

        /// The ids of the block of `r` rows: `next_main`, then r - 1 drafts (`tokens.json` `block[:r]`).
        pub(crate) fn ids(&self, r: usize) -> Vec<u32> {
            let all = self.tokens["block"].as_array().unwrap();
            assert!(r <= all.len(), "{}: no block of {r} rows", self.name);
            all[..r]
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect()
        }

        /// The path of `<stem>.safetensors`.
        pub(crate) fn file(&self, stem: &str) -> PathBuf {
            self.refs
                .file(&format!("verify/{}/{stem}.safetensors", self.name))
        }

        fn cache(&self, stem: &str, cfg: &Config) -> Cache {
            let p = self.file(stem);
            Cache::load_with(&p, cfg).unwrap_or_else(|e| panic!("{}: {e:#}", p.display()))
        }

        /// The cache before the block (`prefill.safetensors`).
        pub(crate) fn prefill(&self, cfg: &Config) -> Cache {
            self.cache("prefill", cfg)
        }

        /// The reference runtime's plain decode cache after j = 1 ..= 6 block tokens.
        pub(crate) fn decode(&self, j: usize, cfg: &Config) -> Cache {
            self.cache(&format!("decode_{j}"), cfg)
        }

        /// The cache after verifying r rows and rolling back to a accepted drafts (a + 1 rows kept):
        /// `rollback_R<r>_a<a>` for r >= 5, `decode_<a + 1>` below (the verify rows are the decode rows there).
        /// a = r - 1 is the cache the verify itself leaves.
        pub(crate) fn rollback(&self, r: usize, a: usize, cfg: &Config) -> Cache {
            assert!(a < r, "{}: a = {a} of a block of {r} rows", self.name);
            if r >= ROLLBACK_ROWS {
                self.cache(&format!("rollback_R{r}_a{a}"), cfg)
            } else {
                self.decode(a + 1, cfg)
            }
        }

        /// `block_R<r>.safetensors`: ids, logits, taps, head_x, targets, target_logprobs, maxima_payload,
        /// maxima_targets, exact, and for r in [`LAYER_ROWS`] `layer.<l>.h3` bf16 [R, hc, dim] / `layer.<l>.pre` f32
        /// [R, hc].
        pub(crate) fn block(&self, r: usize) -> HashMap<String, Array> {
            let p = self.file(&format!("block_R{r}"));
            leo_mlx::safetensors::load(&p).unwrap_or_else(|e| panic!("{}: {e:#}", p.display()))
        }
    }

    /// `name` of a reference file's arrays; panics naming the missing one.
    pub(crate) fn get<'a>(refs: &'a HashMap<String, Array>, name: &str) -> &'a Array {
        refs.get(name)
            .unwrap_or_else(|| panic!("no {name} in the reference"))
    }

    /// The raw little-endian bytes of `a` (evaluates it).
    pub(crate) fn raw(a: &Array) -> Vec<u8> {
        // The same contiguous bytes as Array::to_vec, before converting every
        // element to a typed value only to serialize it again.
        const { assert!(cfg!(target_endian = "little")) };
        leo_mlx_sys::shim::array_to_bytes(a.as_ffi()).unwrap()
    }

    /// `a` and every array behind it in its graph still to run, each once.
    pub(crate) fn graph_of(a: &Array) -> Vec<Array> {
        let mut ids = std::collections::HashSet::from([graph::id(a)]);
        let (mut found, mut at) = (vec![a.clone()], 0);
        while at < found.len() {
            let inputs = graph::inputs(&found[at]).unwrap();
            found.extend(inputs.into_iter().filter(|x| ids.insert(graph::id(x))));
            at += 1;
        }
        found
    }

    /// `got` equals `want` bit for bit: same dtype, shape and bytes. Names the first differing element.
    pub(crate) fn assert_bits(what: &str, got: &Array, want: &Array) {
        assert_eq!(
            (got.dtype(), got.shape()),
            (want.dtype(), want.shape()),
            "{what}: dtype / shape"
        );
        let (g, w) = (raw(got), raw(want));
        if g != w {
            let size = got.dtype().size();
            let i = g.iter().zip(&w).position(|(x, y)| x != y).unwrap() / size;
            let n = g
                .chunks(size)
                .zip(w.chunks(size))
                .filter(|(x, y)| x != y)
                .count();
            panic!(
                "{what}: {n} of {} elements differ, the first at flat index {i} ({:?} vs {:?})",
                g.len() / size,
                &g[i * size..(i + 1) * size],
                &w[i * size..(i + 1) * size]
            );
        }
    }

    /// Strict cache equality: same layer count, and every (layer, slot) of the same dtype and shape with every
    /// byte equal (`Cache::compare`, bytes 1.0). Prints the comparison on failure.
    pub(crate) fn assert_cache_eq(what: &str, got: &Cache, want: &Cache) {
        // Fast path: one evaluation and a raw byte comparison; the (debug-slow) dequantizing report only on a
        // mismatch.
        let slots: Vec<Array> = got
            .layers
            .iter()
            .chain(&want.layers)
            .flat_map(|l| l.slots())
            .collect();
        leo_mlx::eval(&slots.iter().collect::<Vec<_>>()).unwrap();
        let n = got.layers.len() * 7;
        if got.layers.len() == want.layers.len()
            && slots[..n]
                .iter()
                .zip(&slots[n..])
                .all(|(x, y)| x.dtype() == y.dtype() && x.shape() == y.shape() && raw(x) == raw(y))
        {
            return;
        }
        let report = got.compare(want);
        let bad: Vec<(usize, usize)> = report
            .slots
            .iter()
            .filter(|s| !s.shape_equal || s.bytes_equal_frac < 1.0)
            .map(|s| (s.layer, s.slot))
            .collect();
        assert!(
            report.layers.0 == report.layers.1 && bad.is_empty(),
            "{what}: caches differ at (layer, slot) {bad:?}\n{report}"
        );
    }

    fn shape_line(name: &str, a: &Array) -> String {
        format!("{name} {:?} {:?}", a.dtype(), a.shape())
    }

    /// The harness reads every case: the start cache at the prefill offset, each block's ids equal `tokens.json`'s,
    /// per-layer refs where recorded, and every expected rollback cache at `before + a + 1`.
    #[test]
    fn harness_reads_the_bundle() {
        let _g = leo_mlx::test::gpu_lock();
        let cfg = Config::from_dir(&reduced_dir()).unwrap();
        for name in CASES {
            let case = Case::open(name);
            let before = case.before();
            let start = case.prefill(&cfg);
            assert_eq!(crate::decode::position(&start).unwrap(), before, "{name}");
            for r in ROWS {
                let refs = case.block(r);
                let ids = get(&refs, "ids");
                let want: Vec<i32> = case.ids(r).iter().map(|&t| t as i32).collect();
                assert_bits(
                    &format!("{name} R{r} ids"),
                    ids,
                    &Array::from_slice(&want, &[r as i32]),
                );
                let layers = refs.keys().filter(|k| k.starts_with("layer.")).count();
                let want_layers = if LAYER_ROWS.contains(&r) {
                    2 * cfg.n_layers()
                } else {
                    0
                };
                assert_eq!(layers, want_layers, "{name} R{r} layer refs");
                for a in 0..r {
                    let after = case.rollback(r, a, &cfg);
                    let pos = crate::decode::position(&after).unwrap();
                    assert_eq!(pos, before + a as i32 + 1, "{name} R{r} a{a}");
                }
            }
            if name == "300-random" {
                let refs = case.block(5);
                let mut keys: Vec<&String> =
                    refs.keys().filter(|k| !k.starts_with("layer.")).collect();
                keys.sort();
                for k in keys {
                    println!("{name} block_R5 {}", shape_line(k, &refs[k]));
                }
                println!(
                    "{name} block_R5 {}",
                    shape_line("layer.0.h3", get(&refs, "layer.0.h3"))
                );
                println!(
                    "{name} block_R5 {}",
                    shape_line("layer.0.pre", get(&refs, "layer.0.pre"))
                );
            }
        }
    }

    /// The helpers bite: one changed byte fails `assert_bits` and `assert_cache_eq`.
    #[test]
    fn harness_assertions_bite() {
        let _g = leo_mlx::test::gpu_lock();
        let a = Array::from_slice(&[1.0f32, -0.0, 3.0], &[3]);
        let b = Array::from_slice(&[1.0f32, 0.0, 3.0], &[3]);
        assert_bits("same", &a, &a.clone());
        assert!(std::panic::catch_unwind(|| assert_bits("-0 vs +0", &a, &b)).is_err());

        let cfg = Config::from_dir(&reduced_dir()).unwrap();
        let case = Case::open("40-random");
        let c = case.prefill(&cfg);
        assert_cache_eq("prefill", &c, &case.prefill(&cfg));
        let mut d = c.clone();
        let w = raw(&d.layers[3].window);
        let mut w2 = w.clone();
        w2[7] ^= 1;
        d.layers[3].window = Array::from_slice(&w2, &d.layers[3].window.shape());
        let r = std::panic::catch_unwind(|| assert_cache_eq("one byte", &d, &c));
        assert!(r.is_err());
    }

    /// The one-Mac model: full head, whole-wkv Engram, and the bundle's history after the prefill re-hashes from the
    /// prompt (layer 0's slot 6 of `prefill` = the hash of the prefill ids).
    #[test]
    fn harness_model_one_mac() {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let cfg = &m.cfg;
        assert_eq!(
            m.head_half.shape(),
            vec![cfg.vocab() as i32, cfg.dim() as i32]
        );
        assert_eq!(m.engram.layers[0].per, cfg.hc_mult());
        let case = Case::open("40-random");
        let ids: Vec<u32> = case.tokens["prefill_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let fresh = Array::from_slice(&vec![-1i64; m.engram.depth], &[1, m.engram.depth as i32]);
        let (history, _) = m
            .engram
            .hasher
            .call(&Array::from_slice(&ids, &[1, ids.len() as i32]), &fresh)
            .unwrap();
        assert_bits(
            "prefill history",
            &history,
            &case.prefill(cfg).layers[0].history,
        );
    }

    // ---- end-to-end against the reference bundle ----

    /// The block of `r` rows of `case`: (next_main u32 [1], drafts u32 [r - 1], the ids).
    fn block_ids(case: &Case, r: usize) -> (Array, Array, Vec<u32>) {
        let ids = case.ids(r);
        (
            Array::from_slice(&ids[..1], &[1]),
            Array::from_slice(&ids[1..], &[r as i32 - 1]),
            ids,
        )
    }

    /// The packet the reference runtime's cycle reads for `targets` and the block's drafts: ([m, targets, drafts,
    /// exact], m).
    fn packet_of(targets: &[i32], drafts: &[u32], exact: i32) -> (Vec<i32>, i32) {
        let m = targets
            .iter()
            .zip(drafts)
            .take_while(|(t, d)| **t == **d as i32)
            .count() as i32;
        let mut p = vec![m];
        p.extend(targets);
        p.extend(drafts.iter().map(|&d| d as i32));
        p.push(exact);
        (p, m)
    }

    /// The verify block of `r` rows on `case` (`refs` = `case.block(r)`): the outputs (head input, logits, taps,
    /// maxima payload, targets, exact, the packet, log-probabilities, the fallback packet) bit for bit; the caches after
    /// the verify; and the rollback to each a of `rollbacks`, all against the bundle with strict cache equality. With
    /// `gaps`, for R >= 5 it prints each rollback's gap to the reference runtime's plain decode caches (informational:
    /// the wide tiles differ).
    fn verify_case(
        m: &Model,
        case: &Case,
        r: usize,
        refs: &HashMap<String, Array>,
        rollbacks: &[usize],
        gaps: bool,
    ) {
        let cfg = &m.cfg;
        let comm = Identity::new(0, 1);
        let dim = cfg.dim() as i32;
        let name = case.name;
        let what = format!("{name} R{r}");
        let (next, drafts, ids) = block_ids(case, r);
        let mut cache = case.prefill(cfg);
        let (b, stash) = m
            .verify_block(&next, &drafts, &[], &mut cache, &comm)
            .unwrap_or_else(|e| panic!("{what}: {e:#}"));
        let ri = r as i32;
        assert_bits(&format!("{what} head_x"), &b.head_x, get(refs, "head_x"));
        let logits = get(refs, "logits");
        assert_bits(&format!("{what} logits"), &b.half, logits);
        let taps = leo_mlx::ops::reshape(get(refs, "taps"), &[1, ri, 3 * dim]).unwrap();
        assert_bits(&format!("{what} taps"), &b.out.taps, &taps);
        let payload = get(refs, "maxima_payload");
        assert_bits(&format!("{what} payload"), &b.payload, payload);
        let want_targets = get(refs, "maxima_targets");
        assert_bits(&format!("{what} targets"), &b.targets, want_targets);
        assert_bits(&format!("{what} exact"), &b.exact, get(refs, "exact"));
        let lse = leo_mlx::ops::logsumexp(logits, -1, true).unwrap();
        let lp = leo_mlx::ops::subtract(logits, &lse).unwrap();
        assert_bits(&format!("{what} logprobs"), &b.out.logprobs, &lp);
        let targets = want_targets.to_vec::<i32>().unwrap();
        let exact = get(refs, "exact").to_vec::<i32>().unwrap()[0];
        let (packet, acc) = packet_of(&targets, &ids[1..], exact);
        let n = packet.len() as i32;
        assert_bits(
            &format!("{what} packet"),
            &b.out.packet,
            &Array::from_slice(&packet, &[n]),
        );
        assert_bits(
            &format!("{what} accepted"),
            &b.out.accepted,
            &Array::from_slice(&[acc], &[1]),
        );
        assert_bits(
            &format!("{what} anchor"),
            &b.out.anchor,
            &Array::from_slice(&[targets[acc as usize] as u32], &[1]),
        );
        // the gathered rows' argmax targets equal the maxima targets here (exact), so the fallback's packet too
        assert_bits(
            &format!("{what} argmax targets"),
            get(refs, "targets"),
            want_targets,
        );
        assert_bits(
            &format!("{what} fallback"),
            &m.verify_fallback(&b.out, &drafts).unwrap(),
            &b.out.packet,
        );
        assert_cache_eq(
            &format!("{what} caches after the verify"),
            &cache,
            &case.rollback(r, r - 1, cfg),
        );
        for &a in rollbacks {
            let mut c = cache.clone();
            m.rollback(&mut c, stash.clone(), a).unwrap();
            assert_cache_eq(
                &format!("{what} rollback a{a}"),
                &c,
                &case.rollback(r, a, cfg),
            );
            if gaps && r >= ROLLBACK_ROWS {
                let report = c.compare(&case.decode(a + 1, cfg));
                let t = crate::compare::Thresholds::default();
                let worst = report.worst().unwrap();
                println!(
                    "{what} a{a} vs plain decode (informational): cache comparison {} worst layer {} slot {} bytes {:.6} rel_l2 {:.3e}",
                    if report.passes(t) { "pass" } else { "FAIL" },
                    worst.layer,
                    worst.slot,
                    worst.bytes_equal_frac,
                    worst.rel_l2
                );
            }
        }
    }

    /// [`verify_case`] for each (case, R, rollback a's) of `blocks`, the bundle files read under the GPU lock.
    fn verify_matches(blocks: &[(&'static str, usize, &[usize])], gaps: bool) {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        for &(name, r, rollbacks) in blocks {
            let case = Case::open(name);
            let refs = case.block(r);
            verify_case(&m, &case, r, &refs, rollbacks, gaps);
        }
    }

    /// the reference runtime's own chained cycles (`cycles/<run>/`, docs/dspark.md §9), the first `limit` of them: from
    /// `cache_start`, each cycle verifies its `next_main` and verified drafts with the recorded EOS bias (−100 on id
    /// 1), checks the in-graph m, the targets, exact and the taps against `cycles.json` / `cycles.safetensors`, rolls
    /// back to the cycle's final m, and checks the offset and, where saved, the whole cache (`cache_c<nnn>`).
    fn chained_cycles(run: &str, limit: usize) {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let cfg = &m.cfg;
        let comm = Identity::new(0, 1);
        let refs = bundle("dspark-refs");
        let rel = |name: &str| format!("cycles/{run}/{name}");
        let record = json(&refs.file(&rel("cycles.json")));
        let p = refs.file(&rel("cycles.safetensors"));
        let recorded =
            leo_mlx::safetensors::load(&p).unwrap_or_else(|e| panic!("{}: {e:#}", p.display()));
        let load = |name: &str| {
            let p = refs.file(&rel(name));
            Cache::load_with(&p, cfg).unwrap_or_else(|e| panic!("{}: {e:#}", p.display()))
        };
        let mut cache = load("cache_start.safetensors");
        let ints = |v: &serde_json::Value| -> Vec<i64> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap())
                .collect()
        };
        let cycles = record["cycles"].as_array().unwrap();
        assert!(cycles.len() >= limit, "{run}: {} cycles", cycles.len());
        let mut saved = 0;
        for cy in &cycles[..limit] {
            let n = cy["n"].as_u64().unwrap();
            let what = format!("{run} cycle {n}");
            let next = Array::from_slice(&[cy["next_main"].as_u64().unwrap() as u32], &[1]);
            let drafts: Vec<u32> = ints(&cy["drafts_verified"])
                .iter()
                .map(|&d| d as u32)
                .collect();
            let drafts_a = Array::from_slice(&drafts, &[drafts.len() as i32]);
            let (b, stash) = m
                .verify_block(&next, &drafts_a, &[(1, -100.0)], &mut cache, &comm)
                .unwrap_or_else(|e| panic!("{what}: {e:#}"));
            let in_graph = cy["accepted_in_graph"].as_i64().unwrap() as i32;
            let packet = b.out.packet.to_vec::<i32>().unwrap();
            assert_eq!(packet[0], in_graph, "{what} m");
            let targets: Vec<i32> = ints(&cy["targets"]).iter().map(|&t| t as i32).collect();
            assert_eq!(
                b.targets.to_vec::<i32>().unwrap(),
                targets,
                "{what} targets"
            );
            let exact = cy["exact"].as_i64().unwrap() as i32;
            assert_eq!(b.exact.to_vec::<i32>().unwrap(), [exact], "{what} exact");
            if let Some(t) = recorded.get(&format!("c{n}.taps")) {
                let r = drafts.len() as i32 + 1;
                let t = leo_mlx::ops::reshape(t, &[1, r, -1]).unwrap();
                assert_bits(&format!("{what} taps"), &b.out.taps, &t);
            }
            let accepted = cy["accepted"].as_u64().unwrap() as usize;
            m.rollback(&mut cache, stash, accepted).unwrap();
            let offset = cy["cache_offset"].as_i64().unwrap() as i32;
            assert_eq!(
                crate::decode::position(&cache).unwrap(),
                offset,
                "{what} offset"
            );
            let name = format!("cache_c{n:03}.safetensors");
            if refs.lists(&rel(&name)) {
                assert_cache_eq(&format!("{what} cache"), &cache, &load(&name));
                saved += 1;
            }
        }
        assert!(saved > 0, "{run}: no saved cache within {limit} cycles");
    }

    /// d5 oracle blocks of 6 rows on s2 (161 tokens): mode B with a pending compressor row at an odd offset, and a
    /// clamped last cycle. A lower-level diagnostic: the driver's replays (`dspark::tests`) check the same verify
    /// blocks and more (taps, targets, m, offsets, the saved caches).
    #[test]
    #[ignore = "check-long: verify-level diagnostic of a cycle run the driver replays cover"]
    fn cycles_s2_oracle_d5() {
        chained_cycles("s2-oracle-d5", 35);
    }

    /// d5 oracle blocks of 6 rows on s1 (17 tokens): the window fills up and crosses its edge (mode A to B). A
    /// lower-level diagnostic: `dspark::tests`' driver replay runs the whole of s1-oracle-d5 in the check.
    #[test]
    #[ignore = "check-long: verify-level diagnostic of a cycle run the driver replays cover"]
    fn cycles_s1_oracle_d5() {
        chained_cycles("s1-oracle-d5", 35);
    }

    /// d1 (blocks of 2 rows) on s2: the first 8 cycles, up to the saved `cache_c008`. A lower-level diagnostic of
    /// the driver's replays.
    #[test]
    #[ignore = "check-long: verify-level diagnostic of a cycle run the driver replays cover"]
    fn cycles_s2_oracle_d1() {
        chained_cycles("s2-oracle-d1", 8);
    }

    /// The verify blocks in the check: (case, R, rollback a's). Every R = 2 ..= 6 runs at least once, and each
    /// attention mode on both the rows kernels (R < `TILE_ROWS` = 5) and the wide tiles (R >= 5):
    ///
    /// | Case | Mode | R (kernels) | Rollback a | Covers |
    /// |---|---|---|---|---|
    /// | 40-random | A, window filling | 2 (rows), 6 (tiles) | all | per-token attention; window kept whole; even offset |
    /// | 125-random | A, window fills inside the block | 4 (rows), 6 (tiles) | {0, 3}, all | `window_append` wraps at row 3; the rollback's window slice past the edge (R 6, a >= 3); odd offset (a pending ratio-2 row) |
    /// | 300-random | B, compressor / indexer token by token | 2, 3 (rows), 5 (tiles) | all, {0, 2}, all | the R windows read in place; `token_parts`; even offset |
    /// | 1101-random | C, compressor / indexer on the block (top-k) | 2, 4 (rows), 6 (tiles) | all, {0, 3}, all | `block_step`; top-k over > 512 compressed keys; odd offset |
    ///
    /// Rollback: every a at R = 5 and 6 (the bundle's `rollback_R<r>_a<a>`; the pending-row cutoff at both parities of
    /// m + 1 on even and odd offsets), a in {0, R - 1} below (`decode_<a + 1>`). In every case m (the accepted drafts)
    /// is 0. The rest (300-repeat, every R and a of every case, the gaps to plain decode) is in
    /// [`verify_matches_reference_all`]. Each block checks every output bit for bit and the caches after the verify and
    /// after each rollback.
    const VERIFY_BLOCKS: [(&str, usize, &[usize]); 10] = [
        ("40-random", 2, &[0, 1]),
        ("40-random", 6, &[0, 1, 2, 3, 4, 5]),
        ("125-random", 4, &[0, 3]),
        ("125-random", 6, &[0, 1, 2, 3, 4, 5]),
        ("300-random", 2, &[0, 1]),
        ("300-random", 3, &[0, 2]),
        ("300-random", 5, &[0, 1, 2, 3, 4]),
        ("1101-random", 2, &[0, 1]),
        ("1101-random", 4, &[0, 3]),
        ("1101-random", 6, &[0, 1, 2, 3, 4, 5]),
    ];

    /// The verify block against the reference runtime's references in all three attention modes, on the rows kernels
    /// and the wide tiles, with the rollbacks of [`VERIFY_BLOCKS`].
    #[test]
    fn verify_matches_reference() {
        verify_matches(&VERIFY_BLOCKS, false);
    }

    /// Every case (300-repeat too) at every R = 2 ..= 6 with every rollback a, printing the gaps to plain decode.
    #[test]
    #[ignore = "check-long: every verify case, R and rollback a, with the informational gaps to plain decode"]
    fn verify_matches_reference_all() {
        const EVERY_A: [usize; 6] = [0, 1, 2, 3, 4, 5];
        let blocks: Vec<(&'static str, usize, &[usize])> = CASES
            .iter()
            .flat_map(|&name| ROWS.map(move |r| (name, r, &EVERY_A[..r])))
            .collect();
        verify_matches(&blocks, true);
    }

    /// The sampled verify's wide-tile path at R = 3 and R = 4 (`SAMPLED_TILE_ROWS`):
    /// - deterministic bit for bit (head_x, logits, taps, and post-verify cache);
    /// - bit-for-bit identical on rows `0..r` and every rollback `a` to the reference runtime's R >= 5 wide-tile reference
    ///   (`case.block(tile_r)` / `case.rollback(tile_r, a)`), proving NB-independence across all 40 layers and all
    ///   three attention modes (A, B, C);
    /// - for R = 4 (in `LAYER_ROWS`), every isolated layer's `h3` and `pre` on tiles are close in rel L2 (< 1e-2)
    ///   to the rows reference (`layer.<l>.h3` / `layer.<l>.pre`).
    #[test]
    fn verify_tiles_at_r3_r4() {
        use super::{Rows, SAMPLED_TILE_ROWS, attn, embed, engram, ffn, index, kernels, ops};
        use crate::kernels::attn::tests::{floats, rel_l2};
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let cfg = &m.cfg;
        let comm = Identity::new(0, 1);
        let dim = cfg.dim() as i32;
        let hc = cfg.hc_mult() as i32;
        let thresh = crate::compare::Thresholds::default();

        for &(name, r, tile_r) in &[
            ("125-random", 4, 6),
            ("300-random", 3, 5),
            ("300-random", 4, 5),
            ("1101-random", 3, 6),
            ("1101-random", 4, 6),
        ] {
            let case = Case::open(name);
            let refs = case.block(r);
            let tile_refs = case.block(tile_r);
            let what = format!("{name} R{r} tiles");
            let (next, drafts, ids) = block_ids(&case, r);
            let mut c1 = case.prefill(cfg);
            let (t1, stash1) = m
                .verify_trunk(&next, &drafts, &[], &mut c1, &comm, SAMPLED_TILE_ROWS)
                .unwrap_or_else(|e| panic!("{what}: {e:#}"));
            let mut c2 = case.prefill(cfg);
            let (t2, _) = m
                .verify_trunk(&next, &drafts, &[], &mut c2, &comm, SAMPLED_TILE_ROWS)
                .unwrap_or_else(|e| panic!("{what} rerun: {e:#}"));
            assert_bits(&format!("{what} head_x rerun"), &t1.head_x, &t2.head_x);
            assert_bits(&format!("{what} logits rerun"), &t1.half, &t2.half);
            assert_bits(&format!("{what} taps rerun"), &t1.taps, &t2.taps);
            assert_cache_eq(&format!("{what} cache rerun"), &c1, &c2);

            let ri = r as i32;
            let tile_hx =
                ops::slice(get(&tile_refs, "head_x"), &[0, 0], &[ri, dim], &[1, 1]).unwrap();
            let tile_lg = ops::slice(
                get(&tile_refs, "logits"),
                &[0, 0],
                &[ri, cfg.vocab() as i32],
                &[1, 1],
            )
            .unwrap();
            let tile_taps = ops::reshape(
                &ops::slice(get(&tile_refs, "taps"), &[0, 0], &[ri, 3 * dim], &[1, 1]).unwrap(),
                &[1, ri, 3 * dim],
            )
            .unwrap();
            assert_bits(&format!("{what} head_x vs R{tile_r}"), &t1.head_x, &tile_hx);
            assert_bits(&format!("{what} logits vs R{tile_r}"), &t1.half, &tile_lg);
            assert_bits(&format!("{what} taps vs R{tile_r}"), &t1.taps, &tile_taps);
            for a in 0..r {
                let mut rb = c1.clone();
                m.rollback(&mut rb, stash1.clone(), a).unwrap();
                assert_cache_eq(
                    &format!("{what} a{a} vs R{tile_r} a{a}"),
                    &rb,
                    &case.rollback(tile_r, a, cfg),
                );
            }
            for a in 0..r {
                let mut rb = c1.clone();
                m.rollback(&mut rb, stash1.clone(), a).unwrap();
                let report = rb.compare(&case.rollback(r, a, cfg));
                let worst = report.worst().unwrap();
                eprintln!(
                    "{what} a{a} vs rows (informational): cache comparison {} worst layer {} slot {} bytes {:.6} rel_l2 {:.3e}",
                    if report.passes(thresh) {
                        "pass"
                    } else {
                        "FAIL"
                    },
                    worst.layer,
                    worst.slot,
                    worst.bytes_equal_frac,
                    worst.rel_l2
                );
            }

            if LAYER_ROWS.contains(&r) {
                let guard = kernels(&m).unwrap();
                let k = &guard.2;
                let mut lcache = case.prefill(cfg);
                let before = crate::decode::position(&lcache).unwrap();
                let history = (!lcache.layers[0].history.shape().ends_with(&[0]))
                    .then(|| lcache.layers[0].history.clone());
                let (_, engram_rows) =
                    engram::prepare(&m, &Array::from_slice(&ids, &[ri]), history.as_ref()).unwrap();
                let mut shared = index::BlockShared::default();
                let mut max_h3 = 0.0f64;
                let mut max_pre = 0.0f64;
                for (l, layer_cache) in lcache.layers.iter_mut().enumerate() {
                    let mut input = if l == 0 {
                        embed(&m, &Array::from_slice(&ids, &[ri])).unwrap()
                    } else {
                        Rows {
                            h: ops::reshape(
                                get(&refs, &format!("layer.{}.h3", l - 1)),
                                &[ri, hc * dim],
                            )
                            .unwrap(),
                            pre: get(&refs, &format!("layer.{}.pre", l - 1)).clone(),
                        }
                    };
                    if cfg.engram_layers().contains(&l) {
                        input.h =
                            engram::run(&m, &k.proj, l, &input.h, &engram_rows, &comm).unwrap();
                    }
                    let (a, _) = attn::attn_block(
                        &m,
                        k,
                        l,
                        &input,
                        before,
                        layer_cache,
                        &mut shared,
                        &comm,
                        true,
                    )
                    .unwrap_or_else(|e| panic!("{what} layer {l}: {e:#}"));
                    let out = ffn::ffn_block_one(&m, k, l, &input, &a, &comm, true).unwrap();
                    let h3 = ops::reshape(&out.h, &[ri, hc, dim]).unwrap();
                    let eh = rel_l2(&floats(&h3), &floats(get(&refs, &format!("layer.{l}.h3"))));
                    let ep = rel_l2(
                        &floats(&out.pre),
                        &floats(get(&refs, &format!("layer.{l}.pre"))),
                    );
                    max_h3 = max_h3.max(eh);
                    max_pre = max_pre.max(ep);
                    assert!(eh < 1e-2, "{what} layer {l} h3 vs rows rel_l2 {eh}");
                    assert!(ep < 1e-2, "{what} layer {l} pre vs rows rel_l2 {ep}");
                }
                eprintln!(
                    "{what} layers vs rows: max h3 rel_l2 {max_h3:.3e}, max pre rel_l2 {max_pre:.3e}"
                );
            }
        }
    }

    /// Row independence across the expert-grouped MoE's threshold, in each band (the tiles' and the rows kernels';
    /// greedy and sampled heads differ only in the `tile_rows` that picks the band, so each band is forced at every
    /// R). A block of R rows rolled back to a + 1 rows (a = 0, 1: the per-slot kernels' row counts), then a block of
    /// R' rows on top, has the same cache, head input, logits and taps, bit for bit, as the a + 1 rows verified alone
    /// and then the same R' rows, for R and R' on both sides of the threshold (2 to 9).
    #[test]
    fn rollback_and_reverify_across_the_grouped_threshold() {
        rollback_and_reverify("rows", 1000, 0);
    }

    #[test]
    fn rollback_and_reverify_two_rows() {
        rollback_and_reverify("rows", 1000, 1);
    }

    #[test]
    fn rollback_and_reverify_tiles() {
        // One row alone has no tile kernel.
        rollback_and_reverify("tiles", 1, 1);
    }

    fn rollback_and_reverify(band: &str, tile_rows: usize, a: usize) {
        use super::{Trunk, ops};
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let cfg = &m.cfg;
        let comm = Identity::new(0, 1);
        let case = Case::open("125-random");
        let pool: Vec<u32> = case
            .ids(6)
            .into_iter()
            .chain([7, 19, 41, 83, 5, 61])
            .collect();
        let ids = |from: usize, n: usize| -> Array {
            let v: Vec<u32> = (0..n).map(|i| pool[(from + i) % pool.len()]).collect();
            Array::from_slice(&v, &[n as i32])
        };
        let same = |what: &str, a: &Trunk, b: &Trunk| {
            assert_bits(&format!("{what} head_x"), &a.head_x, &b.head_x);
            assert_bits(&format!("{what} logits"), &a.half, &b.half);
            assert_bits(&format!("{what} taps"), &a.taps, &b.taps);
        };
        let base = case.prefill(cfg);
        let mut c = base.clone();
        let (alone, _) = m
            .trunk(&ids(0, a + 1), &[], &mut c, &comm, tile_rows)
            .unwrap();
        let next = [2usize, 3, 5, 9];
        let after: Vec<Trunk> = next
            .iter()
            .map(|&r2| {
                let mut c2 = c.clone();
                m.trunk(&ids(7, r2), &[], &mut c2, &comm, tile_rows)
                    .unwrap()
                    .0
            })
            .collect();
        let reference = c;
        for r in [3usize, 4, 6, 9] {
            let mut c = base.clone();
            let (t, stash) = m.trunk(&ids(0, r), &[], &mut c, &comm, tile_rows).unwrap();
            // the rows kept are the a + 1 first rows: the block's own outputs agree with the alone verify
            let k = a as i32 + 1;
            let dim = cfg.dim() as i32;

            assert_bits(
                &format!("{band} R{r} a{a} head_x rows"),
                &ops::slice(&t.head_x, &[0, 0], &[k, dim], &[1, 1]).unwrap(),
                &alone.head_x,
            );
            m.rollback(&mut c, stash, a).unwrap();
            assert_cache_eq(&format!("{band} R{r} rolled back to a{a}"), &c, &reference);
            for (&r2, want) in next.iter().zip(&after) {
                let mut c2 = c.clone();
                let (t2, _) = m
                    .trunk(&ids(7, r2), &[], &mut c2, &comm, tile_rows)
                    .unwrap();
                same(&format!("{band} R{r} a{a} then R'{r2}"), &t2, want);
            }
        }
    }

    /// The same block twice on the same cache gives the same bits (outputs and caches), with and without a logit
    /// bias; the bias changes only its own logit, by the fp32 add.
    #[test]
    fn verify_is_deterministic_and_biases_one_logit() {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let cfg = &m.cfg;
        let comm = Identity::new(0, 1);
        let case = Case::open("300-random");
        let (next, drafts, _) = block_ids(&case, 6);
        let run = |biases: &[(u32, f32)]| {
            let mut cache = case.prefill(cfg);
            let (b, _) = m
                .verify_block(&next, &drafts, biases, &mut cache, &comm)
                .unwrap();
            (b, cache)
        };
        let (b1, c1) = run(&[]);
        let (b2, c2) = run(&[]);
        for (what, x, y) in [
            ("packet", &b1.out.packet, &b2.out.packet),
            ("taps", &b1.out.taps, &b2.out.taps),
            ("logprobs", &b1.out.logprobs, &b2.out.logprobs),
            ("payload", &b1.payload, &b2.payload),
        ] {
            assert_bits(what, x, y);
        }
        assert_cache_eq("twice", &c1, &c2);
        let at = 1234u32;
        let (b3, _) = run(&[(at, -100.0)]);
        let mut want = b1.half.to_vec::<f32>().unwrap();
        for row in want.chunks_mut(cfg.vocab()) {
            row[at as usize] += -100.0;
        }
        let want = Array::from_slice(&want, &b1.half.shape());
        assert_bits("biased logits", &b3.half, &want);
    }

    /// Wide blocks, up to [`super::MAX_ROWS`] rows, on the three attention modes, with the greedy and the sampled
    /// `tile_rows`: rows 0..s of a block of l > s rows (the same ids) against the block of s rows. Where both widths run
    /// the same per-row kernels (both below the projections' `MATMUL_ROWS` band, or both in it) every row keeps its
    /// bits: head input, logits, taps, and every cache slot after the rollback to a = 0 and a = s - 1. Across the band
    /// (wq_b + RoPE and wo_b on `quantized_matmul`) the rows agree to rounding only, amplified by the random reduced
    /// model's 40 chained layers: printed, with the outputs finite.
    #[test]
    fn wide_blocks_keep_the_prefix_bits() {
        prefix_bits("125-random");
    }

    #[test]
    fn wide_blocks_keep_the_prefix_bits_token_compression() {
        prefix_bits("300-random");
    }

    #[test]
    fn wide_blocks_keep_the_prefix_bits_top_k() {
        prefix_bits("1101-random");
    }

    fn prefix_bits(name: &'static str) {
        use super::{MAX_ROWS, SAMPLED_TILE_ROWS, TILE_ROWS, Trunk, VerifyStash, ops};
        use crate::kernels::attn::tests::{floats, rel_l2};
        use crate::kernels::dspark_verify::proj::MATMUL_ROWS;
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let cfg = &m.cfg;
        let comm = Identity::new(0, 1);
        let dim = cfg.dim() as i32;
        let widths = [8, 16, MATMUL_ROWS, 24, MAX_ROWS];
        let pairs = [
            (8, 16),
            (MATMUL_ROWS, 24),
            (MATMUL_ROWS, MAX_ROWS),
            (24, MAX_ROWS),
        ]
        .into_iter()
        .chain([(8, MAX_ROWS), (16, MAX_ROWS)]);
        let pairs: Vec<(usize, usize)> = pairs.collect();

        let case = Case::open(name);
        // the bundle's block, then fixed filler tokens
        let mut ids = case.ids(6);
        let vocab = cfg.vocab() as u32;
        ids.extend((0..MAX_ROWS as u32).map(|j| (1009 + 7919 * j) % vocab));
        ids.truncate(MAX_ROWS);
        let base = case.prefill(cfg);
        // The isolated layer comparison forces tiles and is independent of
        // the trunk's tile threshold. Run it once per prefix length.
        let mut gaps = HashMap::new();
        for tile_rows in [TILE_ROWS, SAMPLED_TILE_ROWS] {
            let runs: HashMap<usize, (Trunk, VerifyStash, Cache)> = widths
                .iter()
                .map(|&r| {
                    let mut c = base.clone();
                    let a = Array::from_slice(&ids[..r], &[r as i32]);
                    let (t, s) = m
                        .trunk(&a, &[], &mut c, &comm, tile_rows)
                        .unwrap_or_else(|e| panic!("{name} R{r}: {e:#}"));
                    leo_mlx::eval(&[&t.head_x, &t.half, &t.taps]).unwrap();
                    (r, (t, s, c))
                })
                .collect();
            for &(s, l) in &pairs {
                let what = format!("{name} tile_rows {tile_rows} R{l} vs R{s}");
                let exact = (s < MATMUL_ROWS) == (l < MATMUL_ROWS);
                let (ts, ss, cs) = &runs[&s];
                let (tl, sl, cl) = &runs[&l];
                let si = s as i32;
                let first = |a: &Array, w: i32| ops::slice(a, &[0, 0], &[si, w], &[1, 1]).unwrap();
                let head_x = first(&tl.head_x, dim);
                let half = first(&tl.half, ts.half.shape()[1]);
                let taps = ops::reshape(
                    &first(
                        &ops::reshape(&tl.taps, &[l as i32, 3 * dim]).unwrap(),
                        3 * dim,
                    ),
                    &[1, si, 3 * dim],
                )
                .unwrap();
                let rolled = |c: &Cache, st: &VerifyStash, a: usize| {
                    let mut c = c.clone();
                    m.rollback(&mut c, st.clone(), a).unwrap();
                    c
                };
                if exact {
                    assert_bits(&format!("{what} head_x"), &head_x, &ts.head_x);
                    assert_bits(&format!("{what} logits"), &half, &ts.half);
                    assert_bits(&format!("{what} taps"), &taps, &ts.taps);
                    for a in [0, s - 1] {
                        assert_cache_eq(
                            &format!("{what} rollback a{a}"),
                            &rolled(cl, sl, a),
                            &rolled(cs, ss, a),
                        );
                    }
                } else {
                    let (lg, lw) = (floats(&half), floats(&ts.half));
                    assert!(
                        lg.iter().all(|x| x.is_finite()),
                        "{what}: logits not finite"
                    );
                    let report = rolled(cl, sl, 0).compare(&rolled(cs, ss, 0));
                    let worst = report.worst().unwrap();
                    let (gh, gp) = *gaps
                        .entry(s)
                        .or_insert_with(|| prefix_layer_gaps(&m, &case, &ids, s, &comm));
                    eprintln!(
                        "{what} (rounding only): worst layer gap on the same input h {gh:.3e} pre {gp:.3e}; \
                             end to end head_x rel_l2 {:.3e}, logits {:.3e}, taps {:.3e}; rollback a0 worst \
                             layer {} slot {} rel_l2 {:.3e}",
                        rel_l2(&floats(&head_x), &floats(&ts.head_x)),
                        rel_l2(&lg, &lw),
                        rel_l2(&floats(&taps), &floats(&ts.taps)),
                        worst.layer,
                        worst.slot,
                        worst.rel_l2
                    );
                    assert!(
                        gh < 1e-2 && gp < 1e-2,
                        "{what}: layer gap h {gh:e} pre {gp:e}"
                    );
                }
            }
        }
    }

    /// Layer by layer on the same input (the wide block's rows before each layer): each layer's outputs h, pre of the
    /// block of all `ids` (on the wide tiles) against the block of its first `s` rows, on rows 0..s. Returns the worst
    /// layer's rel L2 of h and of pre: the gap of the kernels alone, without the 40 layers' amplification.
    fn prefix_layer_gaps(
        m: &Model,
        case: &Case,
        ids: &[u32],
        s: usize,
        comm: &Identity,
    ) -> (f64, f64) {
        use super::{Rows, attn, embed, engram, ffn, index, kernels, ops};
        use crate::kernels::attn::tests::{floats, rel_l2};
        let guard = kernels(m).unwrap();
        let k = &guard.2;
        let base = case.prefill(&m.cfg);
        let before = crate::decode::position(&base).unwrap();
        let history = base.layers[0].history.clone();
        let history = (history.shape().last() != Some(&0)).then_some(&history);
        let (long, short) = (
            Array::from_slice(ids, &[ids.len() as i32]),
            Array::from_slice(&ids[..s], &[s as i32]),
        );
        let (_, rows_long) = engram::prepare(m, &long, history).unwrap();
        let (_, rows_short) = engram::prepare(m, &short, history).unwrap();
        let (mut cl, mut cs) = (base.clone(), base.clone());
        let (mut shl, mut shs) = (index::BlockShared::default(), index::BlockShared::default());
        let first = |a: &Array| {
            let w = a.shape()[1];
            ops::slice(a, &[0, 0], &[s as i32, w], &[1, 1]).unwrap()
        };
        let mut input = embed(m, &long).unwrap();
        let (mut gh, mut gp) = (0f64, 0f64);
        for l in 0..m.cfg.n_layers() {
            let mut prefix = Rows {
                h: first(&input.h),
                pre: first(&input.pre),
            };
            if m.cfg.engram_layers().contains(&l) {
                input.h = engram::run(m, &k.proj, l, &input.h, &rows_long, comm).unwrap();
                prefix.h = engram::run(m, &k.proj, l, &prefix.h, &rows_short, comm).unwrap();
            }
            let layer = |rows: &Rows, c: &mut Cache, sh: &mut index::BlockShared| {
                let r = rows.h.shape()[0];
                let (a, _) =
                    attn::attn_block(m, k, l, rows, before, &mut c.layers[l], sh, comm, true)
                        .unwrap();
                c.layers[l].offset = before + r;
                ffn::ffn_block_one(m, k, l, rows, &a, comm, true).unwrap()
            };
            let out_long = layer(&input, &mut cl, &mut shl);
            let out_short = layer(&prefix, &mut cs, &mut shs);
            gh = gh.max(rel_l2(&floats(&first(&out_long.h)), &floats(&out_short.h)));
            gp = gp.max(rel_l2(
                &floats(&first(&out_long.pre)),
                &floats(&out_short.pre),
            ));
            input = out_long;
        }
        (gh, gp)
    }
}
