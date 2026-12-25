//! The batched draft pass (docs/dspark.md section 2.4): the draft of several streams in one pass. [`Draft::prepare_with`]
//! and [`Draft::draft_with`] are this pass of one stream, which runs on fused kernels with the bits of the single-stream
//! calls (`kernels::draft_stage`).
//!
//! The N = Σ depth_i rows of the streams' blocks run together. Where an op gives a row the same bits whatever rows
//! share its call, a stream's rows keep its single-stream bits: the embedding, the mixes, `hc_post`, RoPE, the fp8
//! act-quant, the norms, the MoE (the rows kernels, expert-grouped from [`GROUPED_DRAFT_ROWS`] rows with the rows
//! kernels' arithmetic), the head of up to 8 rows and the Markov head (more rows than one stream holds on
//! `leo_head_rows`, in calls of at most [`HEAD_ROWS`] rows), the sampling loop's reductions and sampler, and the two sums
//! per stage and the head's gather (6 sums and one gather per pass, not per stream). With two or more streams the rest
//! merges too, the head of 9 or more rows as one product on the tensor unit ([`NativeHead`], where this launch
//! qualified: a row's bits there are not the single-stream draft's but depend on no other row either), with the
//! same formula and only the rounding of a sum changing (never a lower precision): every MXFP8 projection is one MLX
//! `quantized_matmul` of all rows, the fp32 SDPA with sinks one call per set of streams of equal depth and key
//! count, the `wo_a` einsum one call, and the committed keys project every stream's whole verify taps (no row
//! classes) in one batch. So a stream's block at B >= 2 is its single-stream block up to that rounding, and depends
//! on its companions at that level; the ranks stay bit-identical (the same calls on the same rows).

pub(crate) mod anchors;

use anyhow::{Context, Result, bail, ensure};
use leo_mlx::{Array, Dtype, ops, tap};
use leo_tp::Collective;

use super::{
    Draft, DraftBlock, DraftPick, DraftReq, PrepareReq, Rings, Stage, cols, draft_keep,
    draft_keep_from_maxes, merge_rows, mix_weights, rms, rows, scalar_f32,
};
use crate::dspark::shortlist::Rows;
use crate::kernels::draft_stage;
use crate::kernels::dspark_verify::attn::Posted;
use crate::kernels::dspark_verify::ffn::{MoePath, MoeWeights};
use crate::kernels::dspark_verify::native_head::{DRAFT_ROWS, NativeHead};
use crate::kernels::dspark_verify::proj::mxfp8_matmul;
use crate::kernels::sampler;

/// Rows of one `leo_head_rows` call (the Markov head, and the head where it is not on the tensor unit): two calls of 15
/// rows beat one of 30, and two of 20 one of 40 or three of 14, on
/// the draft's head rows (one Mac, 2026-12-05, `head_rows_timing` on [64640, 5120] bf16: 30 rows 1.96 ms against
/// 4.18 in one call, 40 rows 2.43 against 6.44 and 2.77; the census kernel in calls of at most 16 rows: 2.55 and
/// 3.65 ms); each row's logits are the same in any call.
pub(super) const HEAD_ROWS: usize = 20;
/// Weight rows per lane group of `leo_head_rows`: 2 beat 1 and 4 at every row count (more accumulators per thread
/// than 2 x 20 cost more than the shared loads save).
const HEAD_RW: i32 = 2;
/// From this many rows in all the pass's MoE runs expert-grouped with the rows kernels' arithmetic
/// (`MoePath::GroupedRows`, each row's bits the rows kernels'). A whole draft of one stream takes 0.16 ms less at 3 rows,
/// 0.04 at 4 and 0.61 at 5, and passes of several one-row streams gain too (one Mac, 2026-12-24; docs/design.md section 6,
/// "Grouped experts at 3 to 5 rows"); the experts alone are faster at every count from 6 to 40 rows (2026-12-05).
const GROUPED_DRAFT_ROWS: i32 = 3;

/// The MoE kernels of a pass of `rows` rows. The reference runtime's draft runs the rows kernels at every row count
/// (mma = false); a row has the same bits on either path, whatever rows share the call.
fn moe_path(rows: i32) -> MoePath {
    // the separate calls a pass is compared with: the rows kernels at every row count
    #[cfg(test)]
    if draft_stage::composed() {
        return MoePath::Rows;
    }
    match rows >= GROUPED_DRAFT_ROWS {
        true => MoePath::GroupedRows,
        false => MoePath::Rows,
    }
}

/// MLX's `quantized_matmul` of act-quantized rows x [.., M, K] on an MXFP8 projection.
fn qmm(x: &Array, m: &crate::kernels::ffn::Mx) -> Result<Array> {
    mxfp8_matmul(x, &m.weight, &m.scales)
}

/// One stream's block in a pass: its anchor, each stage's ring keys [1, 1, S, D] the block attends over, the
/// block's RoPE rows cos / sin [depth, rope_dim / 2], and its sampling.
struct Item<'a> {
    anchor: &'a Array,
    rings: Vec<Array>,
    cos: Array,
    sin: Array,
    depth: usize,
    biases: &'a [(u32, f32)],
    pick: DraftPick<'a>,
}

/// Axis `axis` of `a` cut into consecutive parts of `sizes`; one part is `a` itself.
fn split(a: &Array, axis: usize, sizes: &[usize]) -> Result<Vec<Array>> {
    if sizes.len() == 1 {
        return Ok(vec![a.clone()]);
    }
    let s = a.shape();
    let mut at = 0i32;
    sizes
        .iter()
        .map(|&n| {
            let (mut lo, mut hi) = (vec![0; s.len()], s.clone());
            lo[axis] = at;
            hi[axis] = at + n as i32;
            at += n as i32;
            ops::slice(a, &lo, &hi, &vec![1; s.len()])
        })
        .collect()
}

/// The parts joined along `axis`; one part is itself.
fn join(parts: &[Array], axis: i32) -> Result<Array> {
    match parts {
        [one] => Ok(one.clone()),
        _ => ops::concatenate(&parts.iter().collect::<Vec<_>>(), axis),
    }
}

/// Row `q` of `count` rows (axis 0) of `a`; `a` itself when it has one row.
fn row(a: &Array, q: usize, count: usize) -> Result<Array> {
    if count == 1 {
        return Ok(a.clone());
    }
    let s = a.shape();
    let (mut lo, mut hi) = (vec![0; s.len()], s.clone());
    (lo[0], hi[0]) = (q as i32, q as i32 + 1);
    ops::slice(a, &lo, &hi, &vec![1; s.len()])
}

/// The rows at `at` (axis 0) of `a` of `count` rows; `a` itself when `at` is every row.
fn take_rows(a: &Array, at: &[usize], count: usize) -> Result<Array> {
    if at.len() == count {
        return Ok(a.clone());
    }
    let idx: Vec<i32> = at.iter().map(|&i| i as i32).collect();
    ops::take(a, &Array::from_slice(&idx, &[idx.len() as i32]), 0)
}

/// A stream's sampling loop state.
#[derive(Default)]
struct Picks {
    tokens: Vec<Array>,
    lps: Vec<Array>,
    top_lps: Vec<Array>,
    probs: Vec<Array>,
}

/// The requests of a prepared pass that can take a block (their indices), their items, and their merged ring keys
/// with the offset they were prepared at.
type Prepared<'a> = (Vec<usize>, Vec<Item<'a>>, Vec<(Vec<Array>, i64)>);

/// The top log-probability of each row of logits f32 [n, V]: f32 [n].
pub(crate) fn top_lp(l: &Array) -> Result<Array> {
    ops::subtract(&ops::max(l, &[1], false)?, &ops::logsumexp(l, -1, false)?)
}

fn moe_weights(st: &Stage) -> MoeWeights<'_> {
    MoeWeights {
        gate_w: &st.gate,
        gate_bias: &st.gate_bias,
        w1: (&st.w1).into(),
        w3: (&st.w3).into(),
        w2: (&st.w2).into(),
        sw1: (&st.sw1).into(),
        sw3: (&st.sw3).into(),
        sw2: (&st.sw2).into(),
    }
}

/// The ranks' parts y f32 [k, n] of k rows, gathered in rank order (one gather) and joined: f32 [k, ranks * n].
fn gather_rows(y: &Array, comm: &dyn Collective) -> Result<Array> {
    let s = y.shape();
    let (k, n) = (s[0], s[1]);
    let g = comm.all_gather(&ops::reshape(y, &[1, k * n])?)?;
    let ranks = g.shape()[0];
    let joined = ops::transpose(&ops::reshape(&g, &[ranks, k, n])?, &[1, 0, 2])?;
    ops::reshape(&joined, &[k, ranks * n])
}

/// What a sampled block of `depth` drafts needs of its request.
fn check_sampling(uniforms: &[f32], depth: usize, temperature: f32, top_p: f32) -> Result<()> {
    ensure!(
        uniforms.len() >= depth,
        "{} draft uniforms for depth {depth}",
        uniforms.len()
    );
    ensure!(
        temperature.is_finite() && temperature > 0.0,
        "temperature {temperature}, expected finite and > 0"
    );
    ensure!(
        top_p > 0.0 && top_p <= 1.0,
        "top_p {top_p}, expected in (0, 1]"
    );
    Ok(())
}

/// Whether a pass of `streams` streams runs on the kernels of `kernels::draft_stage`, which have the bits of the separate
/// calls of one stream. Several streams' merged calls round otherwise and stay separate.
fn one_stream(streams: usize) -> bool {
    #[cfg(test)]
    if draft_stage::composed() {
        return false;
    }
    streams == 1
}

/// Whether a pass of `rows` rows in `streams` streams takes a stage's `wq_a` + `wkv` and its `wo_a` on the kernels for a
/// few rows of one stream. One row has folds of its own.
fn few_rows(streams: usize, rows: i32) -> bool {
    one_stream(streams) && draft_stage::FEW_ROWS.contains(&rows)
}

impl Draft {
    /// One stage for the GPU test warm-up, using the live draft's already loaded weights.
    pub(crate) fn test_moe(
        &self,
    ) -> (
        &crate::kernels::dspark_verify::ffn::VerifyFfnKernels,
        MoeWeights<'_>,
    ) {
        (&self.k.ffn, moe_weights(&self.stages[0]))
    }
    /// Entry i is `prepare_with` of `reqs[i]` (None where its rings cannot take a block: not full, or R >= window),
    /// in one batched pass.
    pub fn prepare_batch(
        &self,
        reqs: &[PrepareReq<'_>],
        comm: &dyn Collective,
    ) -> Result<Vec<Option<DraftBlock>>> {
        let mut out: Vec<Option<DraftBlock>> = reqs.iter().map(|_| None).collect();
        let (ready, items, merged) = self.prepared_items(reqs)?;
        if ready.is_empty() {
            return Ok(out);
        }
        let blocks = self.pass(&items, comm)?;
        for ((&i, mut b), rings) in ready.iter().zip(blocks).zip(merged) {
            b.rings = Some(rings);
            out[i] = Some(b);
        }
        Ok(out)
    }

    /// The requests that can take a block (their indices), their items and their merged ring keys with the offset.
    fn prepared_items<'a>(&self, reqs: &[PrepareReq<'a>]) -> Result<Prepared<'a>> {
        let mut ready = vec![];
        for (i, q) in reqs.iter().enumerate() {
            self.check_depth(q.depth)?;
            let s = q.taps.shape();
            ensure!(s.len() == 3 && s[0] == 1, "verify taps {s:?}");
            if q.rings.takes(s[1] as usize) {
                ready.push(i);
            }
        }
        if ready.is_empty() {
            return Ok((ready, vec![], vec![]));
        }
        let accepted: Vec<Array> = ready
            .iter()
            .map(|&i| ops::astype(&ops::reshape(reqs[i].accepted, &[1])?, Dtype::I32))
            .collect::<Result<_>>()?;
        let committed = if let [i] = ready[..] {
            let q = &reqs[i];
            let offset = q.rings.offset;
            vec![match q.pick {
                DraftPick::Greedy => self.committed_rows(q.taps, &accepted[0], offset)?,
                // Row classes exist only for greedy bit parity (docs/dspark.md §5); sampled projects
                // all R tap rows once and lets merge_rows mask rows <= accepted.
                DraftPick::Sampled { .. } | DraftPick::Listed { .. } => match q.keys {
                    Some(keys) => keys.to_vec(),
                    None => self.committed_keys(q.taps, offset)?,
                },
            }]
        } else {
            // several streams: every request's whole taps (greedy too: the row classes exist only for a single
            // stream's bit parity, and several streams' rows round as one matmul anyway), one batch of segments
            let segs: Vec<(Array, i64)> = ready
                .iter()
                .map(|&i| (reqs[i].taps.clone(), reqs[i].rings.offset))
                .collect();
            self.committed_segments(&segs)?
        };
        let mut merged_all = vec![];
        let mut items = vec![];
        for ((&i, acc), rows) in ready.iter().zip(&accepted).zip(committed) {
            let q = &reqs[i];
            let offset = q.rings.offset;
            let merged = q
                .rings
                .keys
                .iter()
                .zip(&rows)
                .map(|(k, r)| merge_rows(k.as_ref().expect("full"), r, offset, acc))
                .collect::<Result<Vec<_>>>()?;
            let r = q.taps.shape()[1] as usize;
            let (cos, sin) = self.draft_rope(offset, acc, r - 1, q.depth)?;
            items.push(Item {
                anchor: q.anchor,
                rings: merged.clone(),
                cos,
                sin,
                depth: q.depth,
                biases: q.biases,
                pick: q.pick,
            });
            merged_all.push((merged, offset));
        }
        Ok((ready, items, merged_all))
    }

    /// Entry i is `draft_with` of `reqs[i]` (its rings appended with its taps), in one batched pass.
    pub fn draft_batch(
        &self,
        reqs: &mut [DraftReq<'_>],
        comm: &dyn Collective,
    ) -> Result<Vec<DraftBlock>> {
        for q in reqs.iter() {
            self.check_depth(q.depth)?;
        }
        let segs: Vec<(Array, i64)> = reqs
            .iter()
            .map(|q| (q.taps.clone(), q.rings.offset))
            .collect();
        let keys = self.committed_segments(&segs)?;
        for (q, (k, (_, start))) in reqs.iter_mut().zip(keys.into_iter().zip(&segs)) {
            q.rings.append(k, *start)?;
        }
        let items = reqs
            .iter()
            .map(|q| self.item(q.rings, q.anchor, q.depth, q.biases, q.pick))
            .collect::<Result<Vec<_>>>()?;
        self.pass(&items, comm)
    }

    /// A block over `rings` as they are, from the anchor at their offset.
    fn item<'a>(
        &self,
        rings: &Rings,
        anchor: &'a Array,
        depth: usize,
        biases: &'a [(u32, f32)],
        pick: DraftPick<'a>,
    ) -> Result<Item<'a>> {
        let (cos, sin) = self.table(rings.offset, depth)?;
        Ok(Item {
            anchor,
            rings: rings
                .keys
                .iter()
                .map(|k| k.clone().expect("appended"))
                .collect(),
            cos,
            sin,
            depth,
            biases,
            pick,
        })
    }

    /// `committed_keys` of each segment (taps [1, n_i, taps * dim] at positions start_i ..): one segment is that call;
    /// several run as one batch, every projection one MLX `quantized_matmul` of all their rows (rounding-only: a
    /// segment's rows round as that matmul does).
    fn committed_segments(&self, segs: &[(Array, i64)]) -> Result<Vec<Vec<Array>>> {
        if let [(taps, start)] = segs {
            return Ok(vec![self.committed_keys(taps, *start)?]);
        }
        let (mut groups, mut cos, mut sin) = (vec![], vec![], vec![]);
        for (taps, start) in segs {
            let s = taps.shape();
            ensure!(
                s.len() == 3 && s[0] == 1 && s[1] >= 1,
                "taps {s:?}, expected [1, n, taps * dim]"
            );
            let n = s[1] as usize;
            let (c, si) = self.table(*start, n)?;
            groups.push(n);
            cos.push(c);
            sin.push(si);
        }
        let taps: Vec<Array> = segs.iter().map(|(t, _)| t.clone()).collect();
        let taps = join(&taps, 1)?;
        let (cos, sin) = (join(&cos, 0)?, join(&sin, 0)?);
        let eps = self.k.d.norm_eps;
        tap::part("committed", 0);
        tap::role("main_proj");
        let p = qmm(&self.fp8.call(&taps)?, &self.main_proj)?;
        let x = rms(&p, &self.main_norm, eps)?;
        let xq = self.fp8.call(&x)?;
        let mut out: Vec<Vec<Array>> = segs.iter().map(|_| vec![]).collect();
        tap::role("wkv");
        for st in &self.stages {
            let kv = rms(&qmm(&xq, &st.wkv)?, &st.kv_norm, eps)?;
            let kv = self.fp8.call(&self.k.rope(&kv, &cos, &sin, false)?)?;
            for (o, part) in out.iter_mut().zip(split(&kv, 1, &groups)?) {
                o.push(ops::expand_dims(&part, &[1])?);
            }
        }
        Ok(out)
    }

    /// The draft pass of the items' blocks: entry i is item i's block (no ring keys).
    fn pass(&self, items: &[Item<'_>], comm: &dyn Collective) -> Result<Vec<DraftBlock>> {
        let depths: Vec<usize> = items.iter().map(|i| i.depth).collect();
        let (x, mut stages) = self.propose(items, &depths, comm)?;
        if let [it] = items
            && let DraftPick::Listed { .. } = it.pick
        {
            return Ok(vec![self.listed(&x, stages.remove(0), it, comm)?]);
        }
        let logits = split(&self.head_rows(&x, items.len() >= 2, comm)?, 0, &depths)?;
        let picks = self.sample(&logits, items)?;
        tap::part("outputs", 0);
        items
            .iter()
            .zip(logits)
            .zip(stages)
            .zip(picks)
            .map(|(((it, logits), stages), p)| {
                let drafts = ops::concatenate(&p.tokens.iter().collect::<Vec<_>>(), 0)?;
                let (keep, conf) = match it.pick {
                    DraftPick::Greedy => draft_keep(&p.lps)?.unzip(),
                    _ => draft_keep_from_maxes(&p.top_lps)?.unzip(),
                };
                let probs = match p.probs.is_empty() {
                    true => None,
                    false => Some(ops::concatenate(&p.probs.iter().collect::<Vec<_>>(), 0)?),
                };
                Ok(DraftBlock {
                    drafts,
                    lps: p.lps,
                    keep,
                    conf,
                    logits,
                    stages,
                    probs,
                    head: None,
                    listed: None,
                    rings: None,
                })
            })
            .collect()
    }

    /// The block of one stream drawn from the entries of the [`Shortlist`](crate::dspark::shortlist): the head's input
    /// `x` f32 [1, depth, dim] on the rows the pick asks for (one gather), then every draw in one dispatch. No width:
    /// [`Draft::by_survival`] gives it.
    fn listed(
        &self,
        x: &Array,
        stages: Vec<(Array, Array)>,
        it: &Item<'_>,
        comm: &dyn Collective,
    ) -> Result<DraftBlock> {
        let DraftPick::Listed {
            temperature,
            top_p,
            uniforms,
            rows,
        } = it.pick
        else {
            bail!("a listed block picked otherwise");
        };
        let list = self.shortlist().context("a draft without a shortlist")?;
        ensure!(it.biases.is_empty(), "a listed block with logit biases");
        check_sampling(uniforms, it.depth, temperature, top_p)?;
        let logits = match rows {
            Rows::List => gather_rows(&list.head(x)?, comm)?,
            Rows::Vocabulary => self.head_rows(x, false, comm)?,
        };
        tap::part("draw", 0);
        let anchor = ops::astype(&ops::reshape(it.anchor, &[1])?, Dtype::U32)?;
        let markov = (&self.markov_embed, &self.markov_head);
        let u = &uniforms[..it.depth];
        let d = list.draw(&logits, rows, markov, &anchor, u, (temperature, top_p))?;
        tap::part("outputs", 0);
        Ok(DraftBlock {
            drafts: d.tokens,
            lps: vec![],
            keep: None,
            conf: Some(d.top),
            logits,
            stages,
            probs: Some(d.q),
            head: None,
            listed: Some(rows),
            rings: None,
        })
    }

    /// `proposal_forward` of every item's block [anchor, noise × (depth − 1)], the blocks' rows concatenated
    /// (N = Σ depth): through the stages over each item's ring keys with its RoPE rows -> (the head's input f32
    /// [1, N, dim], per item each stage's (h [depth, hc, dim], pre [depth, hc])).
    #[allow(clippy::type_complexity)]
    fn propose(
        &self,
        items: &[Item<'_>],
        depths: &[usize],
        comm: &dyn Collective,
    ) -> Result<(Array, Vec<Vec<(Array, Array)>>)> {
        let d = &self.k.d;
        let (hc, dim) = (d.hc as i32, d.dim as i32);
        let one = one_stream(items.len());
        let ids = items
            .iter()
            .map(|it| {
                let anchor = ops::astype(&ops::reshape(it.anchor, &[1])?, Dtype::U32)?;
                if one && it.depth == 1 {
                    return Ok(anchor);
                }
                let noise = ops::full(
                    &[it.depth as i32 - 1],
                    f64::from(self.dc.dspark_noise_token_id),
                    Dtype::U32,
                )?;
                ops::concatenate(&[&anchor, &noise], 0)
            })
            .collect::<Result<Vec<_>>>()?;
        let ids = join(&ids, 0)?;
        let k: i32 = depths.iter().sum::<usize>() as i32;
        // every hyper-connection stream starts as the row's embedding
        let h4 = if one {
            let ids = ops::broadcast_to(&ops::expand_dims(&ids, &[1])?, &[k, hc])?;
            ops::take(&self.embed, &ids, 0)?
        } else {
            let e = ops::take(&self.embed, &ids, 0)?; // [N, dim]
            let e = ops::expand_dims(&e, &[1])?;
            ops::contiguous(&ops::broadcast_to(&e, &[k, hc, dim])?)?
        };
        let mut h = ops::reshape(&h4, &[k, hc * dim])?;
        let mut one_hot = vec![0f32; (k * hc) as usize];
        for r in 0..k as usize {
            one_hot[r * hc as usize] = 1.0;
        }
        let mut pre = Array::from_slice(&one_hot, &[k, hc]);
        let cos: Vec<Array> = items.iter().map(|it| it.cos.clone()).collect();
        let sin: Vec<Array> = items.iter().map(|it| it.sin.clone()).collect();
        let (cos, sin) = (join(&cos, 0)?, join(&sin, 0)?);
        let mut outs: Vec<Vec<(Array, Array)>> = items.iter().map(|_| vec![]).collect();
        for (s, st) in self.stages.iter().enumerate() {
            let rings: Vec<&Array> = items.iter().map(|it| &it.rings[s]).collect();
            tap::part("stage", s);
            (h, pre) = self.stage(s, st, &h, &pre, &rings, (&cos, &sin), depths, comm)?;
            let hs = split(&ops::reshape(&h, &[k, hc, dim])?, 0, depths)?;
            let ps = split(&pre, 0, depths)?;
            for ((o, h), p) in outs.iter_mut().zip(hs).zip(ps) {
                o.push((h, p));
            }
        }
        tap::part("head", 0);
        let x = if one {
            self.k.stage.last(&h, &pre, &self.norm)?
        } else {
            let h4 = ops::reshape(&h, &[1, k, hc, dim])?;
            let pre = ops::reshape(&pre, &[1, k, hc])?;
            crate::head::final_norm(&h4, &pre, &self.norm, d.norm_eps)?
        };
        Ok((x, outs))
    }

    /// One folded stage (`draft._folded`) of the blocks' rows h bf16 [N, hc * dim], pre f32 [N, hc] -> (h, pre).
    #[allow(clippy::too_many_arguments)]
    fn stage(
        &self,
        index: usize,
        st: &Stage,
        h: &Array,
        pre: &Array,
        rings: &[&Array],
        rope: (&Array, &Array),
        depths: &[usize],
        comm: &dyn Collective,
    ) -> Result<(Array, Array)> {
        let d = &self.k.d;
        let (hc, dim) = (d.hc as i32, d.dim as i32);
        let k = h.shape()[0];
        let split3 = |coef: &Array| -> Result<[Array; 3]> {
            Ok([
                cols(coef, 0, hc)?,
                cols(coef, hc, 2 * hc)?,
                cols(coef, 2 * hc, (2 + hc) * hc)?,
            ])
        };
        let one_row = one_stream(depths.len()) && k == 1;
        tap::role("attn mix");
        let attn_w = mix_weights(&st.attn_norm, &st.hc_attn);
        let (coef, qa, kv) = if one_row {
            let p = self.k.stage.projection(h, pre, attn_w.hc_fn, None)?;
            let m = self.k.stage.pair(&p, attn_w, &st.wq_a, &st.wkv)?;
            (m.coef, m.qa, m.kv)
        } else {
            let m = self.k.mix.mix_nb(h, pre, attn_w, None)?;
            let (qa, kv) = if few_rows(depths.len(), k) {
                tap::role("wq_a+wkv");
                // the mix's own act-quant of x
                let xq = ops::reshape(&m.xq, &[1, k, dim])?;
                self.k.stage.pair_rows(&xq, &st.wq_a, &st.wkv)?
            } else {
                let g = self.projection(depths);
                tap::role("wq_a");
                let xq = self.fp8.call(&ops::reshape(&m.x, &[1, k, dim])?)?;
                let qa = g(&xq, &st.wq_a)?;
                tap::role("wkv");
                (qa, g(&xq, &st.wkv)?)
            };
            (m.coef, qa, kv)
        };
        let [ap, ao, ac] = split3(&coef)?;
        let a = self.attention(st, (&qa, &kv), rings, rope, depths)?;
        tap::role("attn sum");
        let a = comm.sum_partial(&ops::reshape(&a, &[k, dim])?)?;
        tap::role("ffn mix");
        let ffn_w = mix_weights(&st.ffn_norm, &st.hc_ffn);
        let post = Some(Posted {
            sub: &a,
            post: &ao,
            comb: &ac,
        });
        let moe = moe_weights(st);
        let (coef, h2, scores, xq) = if one_row {
            let p = self.k.stage.projection(h, &ap, ffn_w.hc_fn, post)?;
            let m = self.k.stage.gate(&p, ffn_w, &st.gate)?;
            (m.coef, p.h, m.scores, m.xq)
        } else {
            let m = self.k.mix.mix_nb(h, &ap, ffn_w, post)?;
            tap::role("gate");
            let (scores, xq) = self.k.ffn.gate(&m.x, &moe)?;
            (m.coef, m.h, scores, xq)
        };
        let [fp, fo, fc] = split3(&coef)?;
        tap::role("moe");
        let (f, idx) = self.k.ffn.moe_on(&scores, &xq, &moe, moe_path(k))?;
        if crate::route_trace::enabled() {
            crate::route_trace::record(crate::route_trace::RouteRec {
                layer: index,
                rows: k as usize,
                idx,
            });
        }
        tap::role("ffn sum");
        let f = comm.sum_partial(&f)?;
        tap::role("hc_post");
        let h3 = ops::reshape(&self.k.ffn.hc_post(&f, &h2, &fo, &fc)?, &[k, hc * dim])?;
        Ok((h3, fp))
    }

    /// `DSparkAttention.__call__` of one stage for the blocks' rows, from wq_a and wkv of the act-quantized input
    /// (bf16 [1, N, q_lora] and [1, N, D]), item i's block over its ring keys rings[i] [1, 1, S_i, D] and its own keys,
    /// with the RoPE rows cos / sin [N, rope_dim / 2]: this rank's partial [1, N, dim] bf16. One item runs
    /// [`Self::attend_one`]; several run every projection and the `wo_a` einsum on all rows and the SDPA once per set of
    /// items of equal (depth, keys), rounding-only (module docs).
    fn attention(
        &self,
        st: &Stage,
        (qa, kv): (&Array, &Array),
        rings: &[&Array],
        (cos, sin): (&Array, &Array),
        depths: &[usize],
    ) -> Result<Array> {
        if let ([ring], true) = (rings, one_stream(depths.len())) {
            return self.attend_one(st, (qa, kv), ring, (cos, sin), depths);
        }
        let eps = self.k.d.norm_eps;
        let k = qa.shape()[1];
        let (h, d) = (self.heads as i32, self.head_dim as i32);
        tap::role("wq_b");
        let qr = rms(qa, &st.q_norm, eps)?;
        let q = self.projection(depths)(&self.fp8.call(&qr)?, &st.wq_b)?;
        let q = ops::reshape(&q, &[1, k, h, d])?;
        let q = self.k.rope(&q, cos, sin, false)?;
        tap::role("wkv");
        let kv = rms(kv, &st.kv_norm, eps)?;
        let block = self.fp8.call(&self.k.rope(&kv, cos, sin, false)?)?;
        let scale = (self.head_dim as f32).powf(-0.5);
        tap::role("attention");
        let sdpa = |qf: &Array, kv: &Array| -> Result<Array> {
            tap::primitive("mlx_sdpa", &[qf, kv, &st.attn_sink], move |a| {
                ops::scaled_dot_product_attention(a[0], a[1], a[1], scale, Some(a[2]))
            })
        };
        // per item: q f32 [1, H, depth, D], kv f32 [1, 1, S + depth, D]
        let (qfs, kvs): (Vec<Array>, Vec<Array>) = split(&q, 1, depths)?
            .iter()
            .zip(split(&block, 1, depths)?)
            .zip(rings)
            .map(|((q, block), ring)| -> Result<(Array, Array)> {
                let ring = ops::squeeze(ring, &[1])?;
                let kv = ops::expand_dims(&ops::concatenate(&[&ring, &block], 1)?, &[1])?;
                Ok((
                    ops::transpose(&ops::astype(q, Dtype::F32)?, &[0, 2, 1, 3])?,
                    ops::astype(&kv, Dtype::F32)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip();
        let mut outs: Vec<Option<Array>> = vec![None; depths.len()];
        // the items of equal (depth, keys) in one call
        let mut by_shape = std::collections::BTreeMap::<(i32, i32), Vec<usize>>::new();
        for (i, (q, kv)) in qfs.iter().zip(&kvs).enumerate() {
            by_shape
                .entry((q.shape()[2], kv.shape()[2]))
                .or_default()
                .push(i);
        }
        for members in by_shape.values().filter(|m| m.len() >= 2) {
            let q: Vec<Array> = members.iter().map(|&i| qfs[i].clone()).collect();
            let kv: Vec<Array> = members.iter().map(|&i| kvs[i].clone()).collect();
            let o = sdpa(&join(&q, 0)?, &join(&kv, 0)?)?;
            for (&i, o) in members.iter().zip(split(&o, 0, &vec![1; members.len()])?) {
                outs[i] = Some(o);
            }
        }
        let outs = outs
            .into_iter()
            .enumerate()
            .map(|(i, o)| {
                let o = match o {
                    Some(o) => o,
                    None => sdpa(&qfs[i], &kvs[i])?,
                };
                ops::astype(&ops::transpose(&o, &[0, 2, 1, 3])?, Dtype::BF16)
            })
            .collect::<Result<Vec<_>>>()?;
        let out = self.k.rope(&join(&outs, 1)?, cos, sin, true)?;
        tap::role("wo_a");
        let grouped = self.fp8.call(&out)?;
        self.output(st, &grouped, depths)
    }

    /// [`Self::attention`]'s output projections of its act-quantized heads bf16 [1, N, H, D].
    fn output(&self, st: &Stage, heads: &Array, depths: &[usize]) -> Result<Array> {
        let (k, og) = (heads.shape()[1], self.o_groups as i32);
        if k == 1 && one_stream(depths.len()) {
            let y = self.k.stage.wo_a(heads, &st.wo_a_mx, og)?;
            return self.projection(depths)(&y, &st.wo_b);
        }
        if few_rows(depths.len(), k) {
            tap::role("wo_a");
            let y = self.k.stage.wo_a_rows(heads, &st.wo_a_mx, og)?;
            tap::role("wo_b");
            return self.projection(depths)(&y, &st.wo_b);
        }
        let width = (self.heads * self.head_dim) as i32 / og;
        let grouped = ops::reshape(heads, &[1, k, og, width])?;
        let ws = st.wo_a.shape();
        let wo_a = ops::reshape(&st.wo_a, &[og, ws[0] / og, ws[1]])?;
        tap::role("wo_a");
        let y = tap::primitive("mlx_einsum", &[&grouped, &wo_a], |a| {
            ops::einsum("bsgd,grd->bsgr", a)
        })?;
        let y = ops::flatten(&y, -2, -1)?;
        tap::role("wo_b");
        self.projection(depths)(&self.fp8.call(&y)?, &st.wo_b)
    }

    /// [`Self::attention`] of one stream's block (K rows) on the kernels of `kernels::draft_stage`: the SDPA's own steps
    /// for this shape (scaled queries, scores, softmax behind the sink, P V), with MLX's matmuls on the operands and
    /// layouts it gives them, which decide the product MLX takes.
    fn attend_one(
        &self,
        st: &Stage,
        (qa, kv): (&Array, &Array),
        ring: &Array,
        rope: (&Array, &Array),
        depths: &[usize],
    ) -> Result<Array> {
        tap::role("attention");
        let f = &self.k.stage;
        let k = qa.shape()[1];
        let (h, d) = (self.heads as i32, self.head_dim as i32);
        let qr = f.norm(qa, &st.q_norm)?;
        let kv = f.kv(kv, &st.kv_norm, rope, ring)?;
        let q = ops::reshape(&self.projection(depths)(&qr, &st.wq_b)?, &[1, k, h, d])?;
        let scale = Array::from_slice(&[(self.head_dim as f32).powf(-0.5)], &[1]);
        let q = ops::transpose(&f.rope_q(&q, rope, &scale)?, &[0, 2, 1, 3])?;
        // [1, 1 key head, H, K, ..]
        let q = ops::reshape(&q, &[1, 1, h, k, d])?;
        let kv = ops::expand_dims(&kv, &[2])?;
        let keys = ops::transpose(&kv, &[0, 1, 2, 4, 3])?;
        let p = f.probs(&ops::matmul(&q, &keys)?, &st.attn_sink)?;
        let o = ops::flatten(&ops::matmul(&p, &kv)?, 1, 2)?;
        self.output(st, &f.rope_o(&o, rope)?, depths)
    }

    /// The MXFP8 projection of act-quantized rows of the streams of `depths`: one stream's rows as its own draft
    /// projects them (`Mxfp8Gemv::project`); several streams' rows in one MLX `quantized_matmul` (rounding-only: a
    /// row's sums round as MLX's matmul of that many rows does).
    fn projection<'a>(
        &'a self,
        depths: &'a [usize],
    ) -> impl Fn(&Array, &crate::kernels::ffn::Mx) -> Result<Array> + 'a {
        move |x, m| {
            if depths.len() >= 2 {
                qmm(x, m)
            } else {
                self.gemv.project(x, m)
            }
        }
    }

    /// The head kernel of rows x [.., N, K] on w: f32 [N, rows of w]. Rows one stream can hold (N at most the block
    /// size) take one call of the census kernel, as a single-stream draft does; more rows `leo_head_rows` with
    /// [`HEAD_RW`] weight rows per lane group, in calls of at most [`HEAD_ROWS`] rows (the same bits per row).
    fn head_calls(&self, x: &Array, w: &Array) -> Result<Array> {
        let s = x.shape();
        let kdim = *s.last().expect("rows");
        let n: i32 = s.iter().product::<i32>() / kdim;
        if n as usize <= self.dc.dspark_block_size {
            return self.k.head(x, w);
        }
        let x2 = ops::reshape(x, &[n, kdim])?;
        let calls = (n as usize).div_ceil(HEAD_ROWS);
        let per = (n as usize).div_ceil(calls) as i32;
        let parts = (0..n)
            .step_by(per as usize)
            .map(|a| {
                self.k
                    .head_rows(&rows(&x2, a, (a + per).min(n))?, w, HEAD_RW)
            })
            .collect::<Result<Vec<_>>>()?;
        join(&parts, 0)
    }

    /// The tensor unit's head, where a pass of `rows` rows takes it: [`DRAFT_ROWS`] rows of `several` streams, in a launch
    /// that qualified.
    pub(crate) fn head_on_tensor_unit(&self, rows: usize, several: bool) -> Option<&NativeHead> {
        NativeHead::of(&self.native_head, several && DRAFT_ROWS.contains(&rows))
    }

    /// The draft rows' logits (the reference runtime's head `project`, rows): this rank's head rows of x
    /// [1, N, dim], gathered -> f32 [N, V]. `several`: x is of two or more streams.
    fn head_rows(&self, x: &Array, several: bool, comm: &dyn Collective) -> Result<Array> {
        let s = x.shape();
        let rows: i32 = s[..s.len() - 1].iter().product();
        let y = match self.head_on_tensor_unit(rows as usize, several) {
            Some(h) => h.call(x, &self.head)?,
            None => self.head_calls(x, &self.head)?,
        };
        gather_rows(&y, comm)
    }

    /// Rows' logits f32 [n, V] with the Markov bias of their previous tokens u32 [n].
    fn biased_rows(&self, logits: &Array, previous: &Array) -> Result<Array> {
        ops::add(logits, &self.markov(previous)?)
    }

    /// The Markov head's bias of each row's previous token (`MarkovHead`) of previous u32 [n]: f32 [n, V] over the
    /// whole vocabulary.
    fn markov(&self, previous: &Array) -> Result<Array> {
        let e = ops::take(&self.markov_embed, previous, 0)?; // [n, rank]
        self.head_calls(&e, &self.markov_head)
    }

    /// The sampling loop (`_dspark_next_drafts` / `sample_drafts`) of every item's logits [depth, V] from its anchor:
    /// per row the Markov bias of the previous draft and the logit biases, then the pick (greedy: the reference
    /// runtime's argmax; sampled: a draw from the row's sampling distribution). Step j runs the items deeper than j
    /// together.
    fn sample(&self, logits: &[Array], items: &[Item<'_>]) -> Result<Vec<Picks>> {
        let one = one_stream(items.len());
        let mut previous = vec![];
        for it in items {
            match it.pick {
                DraftPick::Greedy => {}
                DraftPick::Sampled {
                    temperature,
                    top_p,
                    uniforms,
                } => check_sampling(uniforms, it.depth, temperature, top_p)?,
                DraftPick::Listed { .. } => bail!("a listed block beside other streams"),
            }
            previous.push(ops::astype(&ops::reshape(it.anchor, &[1])?, Dtype::U32)?);
        }
        let mut picks: Vec<Picks> = items.iter().map(|_| Picks::default()).collect();
        let max_depth = items.iter().map(|it| it.depth).max().unwrap_or(0);
        for j in 0..max_depth {
            tap::part("draw", j);
            tap::role("markov");
            let active: Vec<usize> = (0..items.len()).filter(|&i| items[i].depth > j).collect();
            let na = active.len();
            let prev: Vec<Array> = active.iter().map(|&i| previous[i].clone()).collect();
            let rows_j: Vec<Array> = active
                .iter()
                .map(|&i| rows(&logits[i], j as i32, j as i32 + 1))
                .collect::<Result<_>>()?;
            let mut l = match (&rows_j[..], &prev[..]) {
                ([x], [p]) if one => {
                    let (e, w) = (&self.markov_embed, &self.markov_head);
                    self.k.stage.markov(x, p, e, w)?
                }
                _ => self.biased_rows(&join(&rows_j, 0)?, &join(&prev, 0)?)?,
            };
            tap::role("sample");
            let vocab = l.shape()[1];
            for (r, &i) in active.iter().enumerate() {
                let r = r as i32;
                for &(index, value) in items[i].biases {
                    let c = i32::try_from(index)?;
                    ensure!(c < vocab, "logit bias index {index} outside the vocabulary");
                    let cell = ops::add(
                        &ops::slice(&l, &[r, c], &[r + 1, c + 1], &[1, 1])?,
                        &scalar_f32(value),
                    )?;
                    l = ops::slice_update(&l, &cell, &[r, c], &[r + 1, c + 1], &[1, 1])?;
                }
            }
            let mut tokens: Vec<Option<Array>> = vec![None; na];
            let greedy: Vec<usize> = (0..na)
                .filter(|&r| matches!(items[active[r]].pick, DraftPick::Greedy))
                .collect();
            let sampled: Vec<usize> = (0..na).filter(|r| !greedy.contains(r)).collect();
            if !greedy.is_empty() {
                let lg = take_rows(&l, &greedy, na)?;
                let lp = ops::subtract(&lg, &ops::logsumexp(&lg, -1, true)?)?;
                let token = ops::argmax(&lp, -1, false)?;
                for (q, &r) in greedy.iter().enumerate() {
                    let i = active[r];
                    picks[i]
                        .lps
                        .push(ops::reshape(&row(&lp, q, greedy.len())?, &[vocab])?);
                    tokens[r] = Some(row(&token, q, greedy.len())?);
                }
            }
            if !sampled.is_empty() {
                let ls = take_rows(&l, &sampled, na)?;
                let ns = sampled.len();
                if sampled.iter().any(|&r| items[active[r]].depth >= 2) {
                    let top = top_lp(&ls)?;
                    for (q, &r) in sampled.iter().enumerate() {
                        let i = active[r];
                        if items[i].depth >= 2 {
                            picks[i]
                                .top_lps
                                .push(ops::reshape(&row(&top, q, ns)?, &[])?);
                        }
                    }
                }
                let (mut u, mut params) = (vec![], vec![]);
                for &r in &sampled {
                    if let DraftPick::Sampled {
                        temperature,
                        top_p,
                        uniforms,
                    } = items[active[r]].pick
                    {
                        u.push(uniforms[j]);
                        params.extend([temperature, top_p]);
                    }
                }
                let u = Array::from_slice(&u, &[ns as i32]);
                let (p, t) = sampler::sample_rows_params(&ls, &params, Some(&u), true)?;
                let (p, t) = p
                    .zip(t)
                    .ok_or_else(|| anyhow::anyhow!("draft sampler: no output"))?;
                for (q, &r) in sampled.iter().enumerate() {
                    picks[active[r]].probs.push(row(&p, q, ns)?);
                    tokens[r] = Some(row(&t, q, ns)?);
                }
            }
            for (r, &i) in active.iter().enumerate() {
                let token = ops::view(&tokens[r].take().expect("picked"), Dtype::U32)?;
                previous[i] = ops::reshape(&token, &[1])?;
                picks[i].tokens.push(previous[i].clone());
            }
        }
        Ok(picks)
    }
}

#[cfg(test)]
mod tests;
