//! `probe verify-batch`'s blocks: one ragged batched verify ([`Model::verify_batch`]) of B streams, each on its own
//! cache with its own block of R_i >= 1 rows, and the per-stream rollback that ends the cycle; the draft is not part
//! of it. [`block`] builds what a serving `step_batch` evaluates for the verify (per stream the packet, the emitted
//! log-probabilities and the taps the next draft consumes), [`rollback`] each stream's rollback at a fixed m.
//! [`loop_block`] runs the same streams one after the other through the single-stream verify (the time-sliced cost
//! the batch replaces), and [`check`] compares each stream's targets and log-probabilities with its own
//! single-stream verify on the same cache.

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, eval, ops};
use leo_tp::Collective;

use super::verify::{SAMPLED_TEMPERATURE, SAMPLED_TOP_P};
use crate::batch::Choice;
use crate::dspark::verify::batch::{CoreBatchInputs, CorePart, StreamHead, TrunkBatch};
use crate::dspark::verify::{SampledVerify, VerifyOut, VerifyStash, VerifyStream};
use crate::kernels::dspark_verify::native_head::NativeHead;
use crate::{Cache, Model};

/// The heads of the batch's streams: all greedy, all sampled (streams of R >= 2; a stream of one row has no draft to
/// accept and stays greedy), or mixed (the odd streams of R >= 2 sampled, the others greedy). The sampled streams run
/// the nucleus at [`SAMPLED_TEMPERATURE`] / [`SAMPLED_TOP_P`] against a context-copy draft distribution (one-hot
/// rows at the drafts) with fixed uniforms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Head {
    Greedy,
    Sampled,
    Mixed,
}

impl Head {
    /// Whether stream `i` of `rows` rows is sampled.
    pub fn sampled(self, i: usize, rows: usize) -> bool {
        rows >= 2
            && match self {
                Head::Greedy => false,
                Head::Sampled => true,
                Head::Mixed => i % 2 == 1,
            }
    }
}

/// One stream's fixed inputs.
struct StreamInputs {
    /// u32 [1].
    next_main: Array,
    /// u32 [K].
    drafts: Array,
    /// Sampled streams: the drafts' distribution f32 [K, V] (one-hot rows) and the K accept uniforms.
    sampled: Option<(Array, Vec<f32>)>,
}

/// The fixed, evaluated inputs of one batch: per stream its block ids and, for a sampled stream, its draft
/// distribution and uniforms. Build them once per case; every rep reuses them.
pub struct Inputs {
    streams: Vec<StreamInputs>,
}

impl Inputs {
    /// Stream i's block is `ids[i]` (R_i = `ids[i].len()` >= 1: `next_main`, then the drafts).
    pub fn new(model: &Model, ids: &[Vec<u32>], head: Head) -> Result<Self> {
        ensure!(!ids.is_empty(), "a batch of no streams");
        let vocab = model.cfg.vocab();
        let mut streams = Vec::with_capacity(ids.len());
        for (i, ids) in ids.iter().enumerate() {
            ensure!(!ids.is_empty(), "stream {i}: a block of no rows");
            let k = ids.len() - 1;
            let sampled = if head.sampled(i, ids.len()) {
                let mut q = vec![0f32; k * vocab];
                for (j, &d) in ids[1..].iter().enumerate() {
                    ensure!(
                        (d as usize) < vocab,
                        "stream {i}: draft {d} outside the vocabulary"
                    );
                    q[j * vocab + d as usize] = 1.0;
                }
                let q = Array::from_slice(&q, &[k as i32, vocab as i32]);
                eval(&[&q])?;
                Some((q, vec![0.5f32; k]))
            } else {
                None
            };
            streams.push(StreamInputs {
                next_main: Array::from_slice(&ids[..1], &[1]),
                drafts: Array::from_slice(&ids[1..], &[k as i32]),
                sampled,
            });
        }
        Ok(Self { streams })
    }

    /// R_i per stream.
    pub fn rows(&self) -> Vec<usize> {
        self.streams
            .iter()
            .map(|s| s.drafts.shape()[0] as usize + 1)
            .collect()
    }

    /// Whether each stream is sampled.
    pub fn sampled(&self) -> Vec<bool> {
        self.streams.iter().map(|s| s.sampled.is_some()).collect()
    }

    fn sampled_verify(&self, i: usize) -> Option<SampledVerify<'_>> {
        self.streams[i]
            .sampled
            .as_ref()
            .map(|(q, accept)| SampledVerify {
                q,
                temperature: SAMPLED_TEMPERATURE,
                top_p: SAMPLED_TOP_P,
                accept,
                residual: 0.5,
            })
    }
}

/// A batch's lazy outputs: per stream [packet, lps f32 [R_i], taps] in stream order (`outs[3 i ..= 3 i + 2]`), and
/// the stashes the rollback consumes.
pub struct Batch {
    pub outs: Vec<Array>,
    pub stashes: Vec<VerifyStash>,
}

/// The emitted log-probabilities f32 [R] of a verify: a sampled verify's, else the gathered rows at the packet's
/// targets (as the cycle takes them).
fn lps(out: &VerifyOut, r: usize) -> Result<Array> {
    if let Some(l) = &out.lps {
        return Ok(l.clone());
    }
    let r = r as i32;
    let targets = ops::slice(&out.packet, &[1], &[1 + r], &[1])?;
    let at = ops::take_along_axis(&out.logprobs, &ops::reshape(&targets, &[r, 1])?, 1)?;
    ops::reshape(&at, &[r])
}

fn collect(outs: Vec<(VerifyOut, VerifyStash)>, rows: &[usize]) -> Result<Batch> {
    let mut b = Batch {
        outs: Vec::with_capacity(3 * outs.len()),
        stashes: Vec::with_capacity(outs.len()),
    };
    for ((out, stash), &r) in outs.into_iter().zip(rows) {
        let l = lps(&out, r)?;
        b.outs.extend([out.packet, l, out.taps]);
        b.stashes.push(stash);
    }
    Ok(b)
}

/// The ragged batched verify of `inp` on `caches` (one per stream, each advanced by its R_i); lazy.
pub fn block(
    model: &Model,
    caches: &mut [Cache],
    comm: &dyn Collective,
    inp: &Inputs,
) -> Result<Batch> {
    ensure!(
        caches.len() == inp.streams.len(),
        "{} caches for {} streams",
        caches.len(),
        inp.streams.len()
    );
    let mut streams: Vec<VerifyStream<'_>> = caches
        .iter_mut()
        .zip(&inp.streams)
        .enumerate()
        .map(|(i, (cache, s))| VerifyStream {
            next_main: &s.next_main,
            drafts: &s.drafts,
            biases: &[],
            sampled: inp.sampled_verify(i),
            cache,
        })
        .collect();
    let outs = model.verify_batch(&mut streams, comm)?;
    collect(outs, &inp.rows())
}

/// The streams' block ids u32 [R_i], as `Model::verify_batch` joins them.
fn block_ids(inp: &Inputs) -> Result<Vec<Array>> {
    inp.streams
        .iter()
        .map(|s| ops::concatenate(&[&s.next_main, &s.drafts], 0))
        .collect()
}

/// The trunk of the batched verify alone (`--part trunk`): the 40 layers of the N rows on the kernels of N and this
/// rank's logits, without the head; lazy [taps, logits half]. Always the ragged path (also at B = 1).
pub fn trunk(
    model: &Model,
    caches: &mut [Cache],
    comm: &dyn Collective,
    inp: &Inputs,
) -> Result<Vec<Array>> {
    let ids = block_ids(inp)?;
    let n = inp.rows().iter().sum();
    let mut refs: Vec<&mut Cache> = caches.iter_mut().collect();
    let (t, _stashes) = model.trunk_batch(&ids, &mut refs, comm, Choice::of(n))?;
    Ok(vec![t.taps, t.half])
}

/// An evaluated trunk of the batched verify, the input of [`head`].
pub struct Trunk(TrunkBatch);

/// Runs and evaluates the trunk of `inp` on clones of `caches` (left unchanged), for [`head`].
pub fn head_input(
    model: &Model,
    caches: &[Cache],
    comm: &dyn Collective,
    inp: &Inputs,
) -> Result<Trunk> {
    let ids = block_ids(inp)?;
    let n = inp.rows().iter().sum();
    let mut copies = caches.to_vec();
    let mut refs: Vec<&mut Cache> = copies.iter_mut().collect();
    let (t, _stashes) = model.trunk_batch(&ids, &mut refs, comm, Choice::of(n))?;
    eval(&[&t.taps, &t.half])?;
    comm.check()?;
    Ok(Trunk(t))
}

/// The batched verify's head alone (`--part head`) on an evaluated trunk: per stream its biases, the greedy
/// streams' shared maxima payload, targets and accept, the sampled streams' nucleus and accept; lazy per stream
/// [packet, lps].
pub fn head(model: &Model, t: &Trunk, comm: &dyn Collective, inp: &Inputs) -> Result<Vec<Array>> {
    let heads: Vec<StreamHead<'_>> = inp
        .streams
        .iter()
        .enumerate()
        .map(|(i, s)| StreamHead {
            drafts: &s.drafts,
            biases: &[],
            sampled: inp.sampled_verify(i),
        })
        .collect();
    let outs = model.head_batch(&t.0, &heads, comm)?;
    let mut v = Vec::with_capacity(2 * outs.len());
    for (out, r) in outs.iter().zip(inp.rows()) {
        v.extend([out.packet.clone(), lps(out, r)?]);
    }
    Ok(v)
}

/// A part of the batched verify's ragged attention core over the 40 layers (`--part core` and its pieces).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Core {
    /// The whole core: the window blocks, the compressor / indexer per stream, the one ragged attention per layer.
    All,
    /// The streams' window blocks alone.
    Window,
    /// The one ragged window attention per layer, on window blocks and compressed parts built beforehand.
    Attn,
    /// Everything but the ragged attention: the window blocks and the compressor / indexer per stream (mode A
    /// streams' per-token attention included).
    Index,
}

/// The core parts' inputs: per layer the N rows' projections at each row's position and, for [`Core::Attn`], the
/// window blocks and compressed parts, all evaluated. Build once per case, untimed.
pub struct CoreInputs(CoreBatchInputs);

/// The [`CoreInputs`] of streams of `rows` rows on `caches` (left unchanged), from random tokens (`seed`).
pub fn core_inputs(
    model: &Model,
    caches: &[Cache],
    rows: &[usize],
    seed: u64,
) -> Result<CoreInputs> {
    let refs: Vec<&Cache> = caches.iter().collect();
    Ok(CoreInputs(CoreBatchInputs::new(model, &refs, rows, seed)?))
}

/// The core part `part` over the 40 layers on `caches` (clones of the caches the inputs were built on); lazy.
pub fn core(
    model: &Model,
    inp: &CoreInputs,
    caches: &mut [Cache],
    part: Core,
) -> Result<Vec<Array>> {
    let part = match part {
        Core::All => CorePart::All,
        Core::Window => CorePart::Window,
        Core::Attn => CorePart::Attn,
        Core::Index => CorePart::Index,
    };
    let mut refs: Vec<&mut Cache> = caches.iter_mut().collect();
    model.core_batch_part(&inp.0, &mut refs, part)
}

/// The same streams one after the other through the single-stream verify ([`Model::verify`] /
/// [`Model::verify_sampled`]), each needing R_i >= 2; lazy.
pub fn loop_block(
    model: &Model,
    caches: &mut [Cache],
    comm: &dyn Collective,
    inp: &Inputs,
) -> Result<Batch> {
    ensure!(
        caches.len() == inp.streams.len(),
        "{} caches for {} streams",
        caches.len(),
        inp.streams.len()
    );
    let rows = inp.rows();
    ensure!(
        rows.iter().all(|&r| r >= 2),
        "the single-stream verify takes blocks of R >= 2 rows, not {rows:?}"
    );
    let mut outs = Vec::with_capacity(caches.len());
    for (i, (cache, s)) in caches.iter_mut().zip(&inp.streams).enumerate() {
        outs.push(match inp.sampled_verify(i) {
            Some(sv) => {
                model.verify_sampled(&s.next_main, &s.drafts, &[], &sv, cache, comm, None)?
            }
            None => model.verify(&s.next_main, &s.drafts, &[], cache, comm)?,
        });
    }
    collect(outs, &rows)
}

/// Each stream's rollback to its first `m[i] + 1` rows (`Model::rollback`); returns the caches' arrays, to evaluate
/// the rollback (every slot; the untouched ones are already evaluated).
pub fn rollback(
    model: &Model,
    caches: &mut [Cache],
    stashes: Vec<VerifyStash>,
    m: &[usize],
) -> Result<Vec<Array>> {
    ensure!(
        caches.len() == stashes.len() && m.len() == stashes.len(),
        "{} caches, {} stashes, {} m",
        caches.len(),
        stashes.len(),
        m.len()
    );
    for ((cache, stash), &m) in caches.iter_mut().zip(stashes).zip(m) {
        model.rollback(cache, stash, m)?;
    }
    let mut arrays = Vec::new();
    for c in caches.iter() {
        for l in &c.layers {
            arrays.extend([
                l.window.clone(),
                l.kv.view().clone(),
                l.index_k.view().clone(),
                l.pend_kv.clone(),
                l.pend_gate.clone(),
                l.history.clone(),
            ]);
        }
    }
    Ok(arrays)
}

/// [`check`]'s result: the batch's streams against their single-stream verifies.
#[derive(Clone, Debug, PartialEq)]
pub struct Check {
    /// The largest |Δ| of an emitted log-probability over every row of every stream.
    pub max_abs_dlp: f64,
    /// The largest and the mean |Δ| of an emitted log-probability over the rows whose targets agree (0 without one).
    pub max_abs_dlp_equal: f64,
    pub mean_abs_dlp_equal: f64,
    /// Rows whose target is the same, of all rows.
    pub equal_targets: usize,
    pub rows: usize,
    /// Streams whose packet, lps and taps are bitwise the single-stream verify's.
    pub bitwise_streams: usize,
}

/// Each stream of `inp` (every R_i >= 2) through the batch and through its own single-stream verify, each from a
/// clone of its cache in `bases` (left unchanged): targets, log-probabilities and bits compared on the host.
pub fn check(model: &Model, bases: &[Cache], comm: &dyn Collective, inp: &Inputs) -> Result<Check> {
    let batch = block(model, &mut bases.to_vec(), comm, inp)?;
    let solo = loop_block(model, &mut bases.to_vec(), comm, inp)?;
    let all: Vec<&Array> = batch.outs.iter().chain(&solo.outs).collect();
    eval(&all)?;
    comm.check()?;
    let mut c = Check {
        max_abs_dlp: 0.0,
        max_abs_dlp_equal: 0.0,
        mean_abs_dlp_equal: 0.0,
        equal_targets: 0,
        rows: 0,
        bitwise_streams: 0,
    };
    let f32s = |a: &Array| -> Result<Vec<f32>> { ops::astype(a, Dtype::F32)?.to_vec::<f32>() };
    for (i, &r) in inp.rows().iter().enumerate() {
        let (b, s) = (&batch.outs[3 * i..3 * i + 3], &solo.outs[3 * i..3 * i + 3]);
        let (pb, ps) = (b[0].to_vec::<i32>()?, s[0].to_vec::<i32>()?);
        let (lb, ls) = (f32s(&b[1])?, f32s(&s[1])?);
        c.rows += r;
        c.equal_targets += (1..=r).filter(|&j| pb[j] == ps[j]).count();
        for (j, (x, y)) in lb.iter().zip(&ls).enumerate() {
            let d = (f64::from(*x) - f64::from(*y)).abs();
            c.max_abs_dlp = c.max_abs_dlp.max(d);
            if pb[1 + j] == ps[1 + j] {
                c.max_abs_dlp_equal = c.max_abs_dlp_equal.max(d);
                c.mean_abs_dlp_equal += d;
            }
        }
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        if pb == ps && bits(&lb) == bits(&ls) && bits(&f32s(&b[2])?) == bits(&f32s(&s[2])?) {
            c.bitwise_streams += 1;
        }
    }
    if c.equal_targets > 0 {
        c.mean_abs_dlp_equal /= c.equal_targets as f64;
    }
    Ok(c)
}

/// The attention kernel of a ragged verify's calls of two or more streams (`--ragged-attn`): the rule (multi-query
/// from `MQ_MIN_ROWS` rows), or one of the two pinned for every such call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnKernel {
    Rule,
    Bq,
    Mq,
}

/// The index scores of a ragged verify's selections of two or more streams (`--ragged-index`): the rule (ragged
/// from `INDEX_MIN_ROWS` rows), or one of the two pinned for every such selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexKernel {
    Rule,
    Native,
    Ragged,
}

/// The dense projections of a ragged verify of two or more streams, and with them its MoE's shared expert
/// (`--ragged-proj`): the rule (the tensor unit from 9 rows, where this launch qualified), the wide tiles pinned for every
/// call, or the rule but for Engram's projection or the index queries, which stay on `each_row`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjKernel {
    Rule,
    Tiles,
    EngramRows,
    QueryRows,
}

/// Pins the ragged verify's projections for what runs next in this process, as [`pin`] its other kernels.
pub fn pin_projections(model: &Model, proj: ProjKernel) -> Result<()> {
    let k = &mut crate::dspark::verify::kernels(model)?.2;
    k.native_off = proj == ProjKernel::Tiles;
    k.engram_off = proj == ProjKernel::EngramRows;
    k.query_off = proj == ProjKernel::QueryRows;
    Ok(())
}

/// The head product of the batched calls (`--ragged-head` of `probe verify-batch` and `probe draft`): the rule (the tensor
/// unit from 9 rows of two or more streams, where this launch qualified), or `leo_head_rows` pinned for every call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadKernel {
    Rule,
    Rows,
}

/// Pins the ragged verify's head for what runs next in this process, as [`pin`] its other kernels.
pub fn pin_head(model: &Model, head: HeadKernel) -> Result<()> {
    if let Some(h) = &crate::dspark::verify::kernels(model)?.2.native_head {
        h.off.set(head == HeadKernel::Rows);
    }
    Ok(())
}

/// Whether the head of a ragged verify of streams of `rows` rows runs on the tensor unit, as it is pinned.
pub fn head_on_tensor_unit(model: &Model, rows: &[usize]) -> Result<bool> {
    let native = Choice::of(rows.iter().sum()).native && rows.len() >= 2;
    let k = crate::dspark::verify::kernels(model)?;
    Ok(NativeHead::of(&k.2.native_head, native).is_some())
}

/// Whether this launch runs batched calls on the tensor unit ([`Model::qualify_tensor_unit`]).
pub fn tensor_unit_qualified(model: &Model) -> Result<bool> {
    Ok(crate::dspark::verify::kernels(model)?.2.native.is_some())
}

/// Pins the kernels of the ragged verify's calls of two or more streams for what runs next in this process (the
/// process's verify kernels; `Rule` for both restores the serving choice). A batch of one stream and the
/// single-stream verify are never affected.
pub fn pin(model: &Model, attn: AttnKernel, index: IndexKernel) -> Result<()> {
    use crate::kernels::dspark_verify::Pin;
    let mut g = crate::dspark::verify::kernels(model)?;
    g.2.attn.pin_mq = match attn {
        AttnKernel::Rule => Pin::Rule,
        AttnKernel::Bq => Pin::Off,
        AttnKernel::Mq => Pin::On,
    };
    g.2.pin_index = match index {
        IndexKernel::Rule => Pin::Rule,
        IndexKernel::Native => Pin::Off,
        IndexKernel::Ragged => Pin::On,
    };
    Ok(())
}

/// [`check_kernels`]'s result: the batch on the given kernels against the batch on bq and the native index.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelCheck {
    /// The largest relative L2 difference of a row's taps (over every row of every stream).
    pub max_rel_l2_taps: f64,
    /// The largest |Δ| of an emitted log-probability.
    pub max_abs_dlp: f64,
    /// Rows whose target is the same, of all rows.
    pub equal_targets: usize,
    pub rows: usize,
    /// Streams whose packet, lps and taps are the same bits.
    pub bitwise_streams: usize,
}

/// The batch of `inp` on the kernels `attn` / `index` against the same batch on bq and the native index (the ragged
/// path without Leo's ragged kernels), each from clones of `bases` (left unchanged): per row the relative L2 of the
/// taps, the emitted log-probabilities and targets, and the streams equal bit for bit (all of them: both kernels are
/// bitwise). Leaves the kernels pinned to `attn` / `index`.
pub fn check_kernels(
    model: &Model,
    bases: &[Cache],
    comm: &dyn Collective,
    inp: &Inputs,
    attn: AttnKernel,
    index: IndexKernel,
) -> Result<KernelCheck> {
    pin(model, AttnKernel::Bq, IndexKernel::Native)?;
    let old = block(model, &mut bases.to_vec(), comm, inp)?;
    eval(&old.outs.iter().collect::<Vec<_>>())?;
    pin(model, attn, index)?;
    let new = block(model, &mut bases.to_vec(), comm, inp)?;
    eval(&new.outs.iter().collect::<Vec<_>>())?;
    comm.check()?;
    let mut c = KernelCheck {
        max_rel_l2_taps: 0.0,
        max_abs_dlp: 0.0,
        equal_targets: 0,
        rows: 0,
        bitwise_streams: 0,
    };
    let f32s = |a: &Array| -> Result<Vec<f32>> { ops::astype(a, Dtype::F32)?.to_vec::<f32>() };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for (i, &r) in inp.rows().iter().enumerate() {
        let (a, b) = (&new.outs[3 * i..3 * i + 3], &old.outs[3 * i..3 * i + 3]);
        let (pa, pb) = (a[0].to_vec::<i32>()?, b[0].to_vec::<i32>()?);
        let (la, lb) = (f32s(&a[1])?, f32s(&b[1])?);
        let (ta, tb) = (f32s(&a[2])?, f32s(&b[2])?);
        ensure!(
            ta.len() == tb.len() && ta.len() % r == 0,
            "stream {i}: taps of {} and {} values for {r} rows",
            ta.len(),
            tb.len()
        );
        c.rows += r;
        c.equal_targets += (1..=r).filter(|&j| pa[j] == pb[j]).count();
        for (x, y) in la.iter().zip(&lb) {
            c.max_abs_dlp = c.max_abs_dlp.max((f64::from(*x) - f64::from(*y)).abs());
        }
        for (x, y) in ta.chunks(ta.len() / r).zip(tb.chunks(tb.len() / r)) {
            let (mut d, mut n) = (0f64, 0f64);
            for (p, q) in x.iter().zip(y) {
                d += (f64::from(*p) - f64::from(*q)).powi(2);
                n += f64::from(*q).powi(2);
            }
            let rel = if n > 0.0 { (d / n).sqrt() } else { d.sqrt() };
            c.max_rel_l2_taps = c.max_rel_l2_taps.max(rel);
        }
        if pa == pb && bits(&la) == bits(&lb) && bits(&ta) == bits(&tb) {
            c.bitwise_streams += 1;
        }
    }
    Ok(c)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::dspark::verify::tests::{Case, model};
    use crate::probe::verify::{self, Kernels};
    use leo_tp::Identity;

    /// Stream i's block of `r` rows: fixed tokens distinct per stream.
    fn stream_ids(i: usize, r: usize) -> Vec<u32> {
        (0..r as u32)
            .map(|j| 1000 + 97 * i as u32 + 13 * j)
            .collect()
    }

    /// The bits of `outs` (floats widened to f32, the rest as i32), for comparing runs.
    fn bits(outs: &[Array]) -> Vec<Vec<u32>> {
        eval(&outs.iter().collect::<Vec<_>>()).unwrap();
        outs.iter()
            .map(|a| match a.dtype() {
                Dtype::F32 | Dtype::BF16 | Dtype::F16 => ops::astype(a, Dtype::F32)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect(),
                _ => ops::astype(a, Dtype::I32)
                    .unwrap()
                    .to_vec::<i32>()
                    .unwrap()
                    .iter()
                    .map(|&x| x as u32)
                    .collect(),
            })
            .collect()
    }

    /// A ragged batch over the three attention modes' caches (window, ratio-4 block, ratio-128 block) with every
    /// head: finite outputs of the right shapes, the same bits on a second run, every cache advanced by its R_i and
    /// rolled back to m + 1; one stream of one row. B = 1 is `probe verify`'s block on the tiles.
    #[test]
    fn ragged_blocks_run_repeat_and_roll_back() {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let comm = Identity::new(0, 1);
        let bases: Vec<Cache> = ["125-random", "300-random", "1101-random"]
            .iter()
            .map(|n| Case::open(n).prefill(&m.cfg))
            .collect();
        let rows = [6usize, 5, 1, 3, 2, 4];
        let caches: Vec<Cache> = (0..rows.len())
            .map(|i| bases[i % bases.len()].clone())
            .collect();
        let ids: Vec<Vec<u32>> = rows
            .iter()
            .enumerate()
            .map(|(i, &r)| stream_ids(i, r))
            .collect();
        for head in [Head::Greedy, Head::Sampled, Head::Mixed] {
            let inp = Inputs::new(&m, &ids, head).unwrap();
            assert_eq!(inp.rows(), rows);
            let run = || {
                let mut c = caches.clone();
                let b = block(&m, &mut c, &comm, &inp).unwrap();
                (bits(&b.outs), c, b.stashes)
            };
            let (first, mut c, stashes) = run();
            assert_eq!(first, run().0, "{head:?}: a second run differs");
            for (i, &r) in rows.iter().enumerate() {
                let lps = f32::from_bits(first[3 * i + 1][0]);
                assert_eq!(first[3 * i + 1].len(), r, "{head:?} stream {i}: lps");
                assert!(
                    lps.is_finite() && lps <= 1e-3,
                    "{head:?} stream {i}: lps {lps}"
                );
                assert!(
                    first[3 * i + 2]
                        .iter()
                        .all(|&x| f32::from_bits(x).is_finite()),
                    "{head:?} stream {i}: taps"
                );
                let before = crate::decode::position(&caches[i]).unwrap();
                assert_eq!(
                    crate::decode::position(&c[i]).unwrap(),
                    before + r as i32,
                    "{head:?} stream {i}"
                );
            }
            let keep: Vec<usize> = rows.iter().map(|&r| r.saturating_sub(2)).collect();
            let arrays = rollback(&m, &mut c, stashes, &keep).unwrap();
            eval(&arrays.iter().collect::<Vec<_>>()).unwrap();
            for (i, &k) in keep.iter().enumerate() {
                let before = crate::decode::position(&caches[i]).unwrap();
                assert_eq!(
                    crate::decode::position(&c[i]).unwrap(),
                    before + k as i32 + 1
                );
            }
        }
        // B = 1: the single-stream verify, as `probe verify`'s greedy block on the tiles.
        let one = stream_ids(0, 5);
        let inp = Inputs::new(&m, std::slice::from_ref(&one), Head::Greedy).unwrap();
        let got = block(&m, &mut [bases[1].clone()], &comm, &inp).unwrap();
        let want = verify::block(
            &m,
            &mut bases[1].clone(),
            &comm,
            &one,
            Kernels::Tiles,
            verify::Head::Greedy,
        )
        .unwrap();
        assert_eq!(bits(&got.outs), bits(&want), "B = 1");
    }

    /// `--part core,window,attn,index` run over the three attention modes' caches and evaluate; the inputs' caches
    /// are left unchanged.
    #[test]
    fn core_parts_run() {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let bases: Vec<Cache> = ["125-random", "300-random", "1101-random"]
            .iter()
            .map(|n| Case::open(n).prefill(&m.cfg))
            .collect();
        let before: Vec<i32> = bases
            .iter()
            .map(|c| crate::decode::position(c).unwrap())
            .collect();
        let inp = core_inputs(&m, &bases, &[3, 5, 2], 7).unwrap();
        for part in [Core::All, Core::Window, Core::Attn, Core::Index] {
            let outs = core(&m, &inp, &mut bases.clone(), part)
                .unwrap_or_else(|e| panic!("{part:?}: {e:#}"));
            assert!(!outs.is_empty(), "{part:?}");
            eval(&outs.iter().collect::<Vec<_>>()).unwrap();
        }
        for (c, b) in bases.iter().zip(before) {
            assert_eq!(crate::decode::position(c).unwrap(), b);
        }
    }

    /// `--part trunk` and `--part head` split the batched verify: the trunk's taps and the head (on the evaluated
    /// trunk) give the block's taps, packets and log-probabilities bit for bit.
    #[test]
    fn trunk_and_head_parts_split_the_block() {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let comm = Identity::new(0, 1);
        let bases: Vec<Cache> = ["300-random", "1101-random", "125-random"]
            .iter()
            .map(|n| Case::open(n).prefill(&m.cfg))
            .collect();
        let rows = [5usize, 3, 1];
        let ids: Vec<Vec<u32>> = rows
            .iter()
            .enumerate()
            .map(|(i, &r)| stream_ids(i, r))
            .collect();
        let inp = Inputs::new(&m, &ids, Head::Mixed).unwrap();
        let whole = bits(&block(&m, &mut bases.clone(), &comm, &inp).unwrap().outs);
        let t = trunk(&m, &mut bases.clone(), &comm, &inp).unwrap();
        let t = bits(&t);
        let h = bits(
            &head(
                &m,
                &head_input(&m, &bases, &comm, &inp).unwrap(),
                &comm,
                &inp,
            )
            .unwrap(),
        );
        let n: usize = rows.iter().sum();
        let tap = t[0].len() / n;
        let mut o = 0;
        for (i, &r) in rows.iter().enumerate() {
            assert_eq!(h[2 * i], whole[3 * i], "stream {i}: packet");
            assert_eq!(h[2 * i + 1], whole[3 * i + 1], "stream {i}: lps");
            assert_eq!(
                t[0][o * tap..(o + r) * tap],
                whole[3 * i + 2][..],
                "stream {i}: taps"
            );
            o += r;
        }
    }

    /// `check` of streams of R >= 2 runs both paths; their targets agree on most rows and the log-probabilities to
    /// rounding (a stream on another kernel band than its single-stream verify differs by rounding only).
    #[test]
    fn check_compares_each_stream_with_its_single_stream_verify() {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let comm = Identity::new(0, 1);
        let bases: Vec<Cache> = ["300-random", "1101-random", "300-random"]
            .iter()
            .map(|n| Case::open(n).prefill(&m.cfg))
            .collect();
        let rows = [6usize, 2, 4];
        let ids: Vec<Vec<u32>> = rows
            .iter()
            .enumerate()
            .map(|(i, &r)| stream_ids(i, r))
            .collect();
        let inp = Inputs::new(&m, &ids, Head::Mixed).unwrap();
        let c = check(&m, &bases, &comm, &inp).unwrap();
        eprintln!("{c:?}");
        assert_eq!(c.rows, 12);
        assert!(c.max_abs_dlp.is_finite(), "{c:?}");
        assert!(c.equal_targets * 2 >= c.rows, "{c:?}");
        let one = Inputs::new(&m, &[stream_ids(0, 1), stream_ids(1, 3)], Head::Greedy).unwrap();
        assert!(
            check(&m, &bases[..2], &comm, &one).is_err(),
            "R = 1 has no single-stream verify"
        );
    }

    /// `check_kernels` on every pinned pair against bq and the native index: every stream bitwise (both ragged kernels
    /// are), above and below the row minimums (a pinned kernel runs at any N of two or more streams), over the three
    /// attention modes' caches; the kernels are back on the rule afterwards.
    #[test]
    fn kernel_pins_give_the_same_bits() {
        struct Unpin<'a>(&'a Model);
        impl Drop for Unpin<'_> {
            fn drop(&mut self) {
                pin(self.0, AttnKernel::Rule, IndexKernel::Rule).unwrap();
            }
        }
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let _unpin = Unpin(&m);
        let comm = Identity::new(0, 1);
        let cases = ["1101-random", "300-random", "125-random", "1101-random"];
        let bases: Vec<Cache> = cases
            .iter()
            .map(|n| Case::open(n).prefill(&m.cfg))
            .collect();
        for rows in [&[6usize, 5, 4, 3][..], &[2, 1, 2], &[3, 3], &[1, 2]] {
            let ids: Vec<Vec<u32>> = rows
                .iter()
                .enumerate()
                .map(|(i, &r)| stream_ids(i, r))
                .collect();
            let inp = Inputs::new(&m, &ids, Head::Mixed).unwrap();
            let bases = &bases[..rows.len()];
            for (attn, index) in [
                (AttnKernel::Rule, IndexKernel::Rule),
                (AttnKernel::Mq, IndexKernel::Ragged),
                (AttnKernel::Mq, IndexKernel::Native),
                (AttnKernel::Bq, IndexKernel::Ragged),
            ] {
                let c = check_kernels(&m, bases, &comm, &inp, attn, index).unwrap();
                let what = format!("{rows:?} {attn:?} {index:?}: {c:?}");
                assert_eq!(c.bitwise_streams, rows.len(), "{what}");
                assert_eq!(c.max_rel_l2_taps, 0.0, "{what}");
                assert_eq!(c.equal_targets, c.rows, "{what}");
            }
        }
    }

    /// `--ragged-head` on eight streams, in a launch that qualified: `rows` gives the logits of a launch that did not, the
    /// rule other bits that agree with them to rounding, row by row, and nothing but the head changes.
    #[test]
    fn head_pin_compares_the_two_heads() {
        use crate::kernels::dspark_verify::native::tests::On;
        use crate::kernels::dspark_verify::native_head::tests::CALLS;
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let comm = Identity::new(0, 1);
        let base = Case::open("300-random").prefill(&m.cfg);
        let caches: Vec<Cache> = (0..8).map(|_| base.clone()).collect();
        for (rows, native) in [
            ([2, 1, 1, 1, 1, 1, 1, 1], true),
            ([4; 8], true),
            ([1; 8], false),
        ] {
            let ids: Vec<Vec<u32>> = (0..8).map(|i| stream_ids(i, rows[i])).collect();
            let inp = Inputs::new(&m, &ids, Head::Sampled).unwrap();
            let run = || {
                CALLS.set(0);
                let on = head_on_tensor_unit(&m, &rows).unwrap();
                let outs = bits(&trunk(&m, &mut caches.clone(), &comm, &inp).unwrap());
                assert_eq!(CALLS.get(), if on { 2 } else { 0 }, "{rows:?}");
                (outs, on)
            };
            let _on = On::new(&m);
            let (rule, on) = run();
            assert_eq!(on, native, "{rows:?}");
            pin_head(&m, HeadKernel::Rows).unwrap();
            let (pinned, on) = run();
            assert!(!on);
            pin_head(&m, HeadKernel::Rule).unwrap();
            assert_eq!(rule[0], pinned[0], "{rows:?}: taps");
            assert_eq!(rule[1] != pinned[1], native, "{rows:?}: logits");
            let vocab = rule[1].len() / rows.iter().sum::<usize>();
            let halves = rule[1].chunks(vocab).zip(pinned[1].chunks(vocab));
            for (r, (a, b)) in halves.enumerate() {
                let (mut top, mut far) = (0f32, 0f32);
                for (&a, &b) in a.iter().zip(b) {
                    let (a, b) = (f32::from_bits(a), f32::from_bits(b));
                    (top, far) = (top.max(a.abs()), far.max((a - b).abs()));
                }
                assert!(far < 2e-6 * top, "{rows:?} row {r}: {far} apart at {top}");
            }
        }
    }
}
