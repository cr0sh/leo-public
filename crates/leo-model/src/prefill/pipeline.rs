//! Pipelined prefill driver, as the reference runtime's prefill schedule: two chunks in flight, the indexer's
//! selection split across the ranks by query rows, and the Engram rows read ahead.
//!
//! The host-side decisions are pure functions of shapes and the config, so both ranks make the same ones and their
//! collectives pair up:
//! - [`schedule`]: the order of every chunk's half-layers (two chunks in flight), with [`Window`] bounding the halves
//!   in flight;
//! - [`Split`] and [`SplitSelect::plan`]: which query rows each rank selects, and how the gathered parts rejoin in
//!   row order (the split selection; [`SplitSelect::select`] is `PrefillAttn::core_sel`'s selector);
//! - [`read_order`] and [`ReadAhead`]: which Engram rows are read when (the read-ahead).
//!
//! [`run`] builds each chunk's half-layers in the [`schedule`]'s order on the existing stages (Engram, the attention
//! half with [`SplitSelect::select`], the MoE half), submits each with `async_eval` and drains the oldest once more
//! than [`IN_FLIGHT`] are queued: one chunk's sums travel while the other computes. The Engram rows the next layers
//! need are staged ahead of their reads ([`ReadAhead`], `PrefillEngram::stage`).
//!
//! On the GPU, a half's attention or MoE starts, at the norm of its input, when the other chunk's half submitted just
//! before it has computed its partial ([`follows_other_chunk`], [`ops::after_gpu_work`]). Left alone, Metal runs the
//! two side by side: they finish close together, and the GPU then idles while both sums travel. What a half does before
//! its norm (the last half's mixes and update, with the new streams' projection, and the Engram rows) may still overlap
//! the other chunk, and nothing waits for a chunk's last half, which also consumes its own rank sum (docs/design.md,
//! "The two prefill chunks in series on the GPU").

use std::cell::RefCell;
use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, Dtype, async_eval, eval, memory, ops, tap};
use leo_tp::Collective;
use leo_weights::WeightSource;

use super::attn::{Globals, PrefillAttn};
use super::engram::{EngramRead, PrefillEngram};
use super::ffn::{ImageRows, PrefillFfn};
use super::index::{
    IndexStage, MAX_BLOCKS, RADIX_MIN_KEYS, Shared, native_rows, radix_group, rows,
};
use super::rows::{self as row_spans, RowSpan};
use super::turn::{Pending, Reader};
use crate::decode::{engram_cfg, ffn_dims};
use crate::dspark::verify::TAP_LAYERS;
use crate::kernels::prefill_attn::hc::Mixes;
use crate::kernels::prefill_attn::index::NAX_BLOCK_ROWS;
use crate::kernels::prefill_attn::turn::HalfInput;
use crate::{Cache, Config, Model};

/// The prefill stages of a rank, built at load (`Model::prefill`). The attention reads `Model::layers`' weights,
/// the MoE half decode's (`Model::stages.ffn_w`): no weight is held twice.
pub(crate) struct Stages {
    pub(crate) attn: PrefillAttn,
    pub(crate) ffn: PrefillFfn,
    pub(crate) engram: PrefillEngram,
    select: SplitSelect,
}

impl Stages {
    /// The stages of a rank of `size`: the Engram's token map and tables from `dir`, its layers' weights from `w`.
    pub(crate) fn new(
        cfg: &Config,
        dir: &Path,
        w: &dyn WeightSource,
        size: usize,
        token_map: crate::decode::engram::TokenMap,
        tables: Arc<[leo_tp::engram::EngramRows]>,
    ) -> Result<Self> {
        let ec = engram_cfg(cfg)?;
        Ok(Self {
            attn: PrefillAttn::new(cfg)?,
            ffn: PrefillFfn::new(ffn_dims(cfg, size)?)?,
            engram: PrefillEngram::load(&ec, dir, w, token_map, tables)
                .context("prefill Engram")?,
            select: SplitSelect::new(cfg),
        })
    }
}

/// The run starts with the replay of a restored prefix: its first chunks lie before the cache's position P.
#[derive(Clone, Copy)]
pub(crate) struct Replay<'a> {
    /// The tokens before the run's first chunk: they seed the Engram history and set that chunk's position.
    pub before: &'a [u32],
    /// One chunk starts at `P - window` and ends past P ([`Globals::Crossing`]). Else a chunk ends at P.
    pub crossing: bool,
}

/// Runs the prompt chunks through all layers with two chunks in flight, filling
/// `cache` (the reference runtime's `prefill_chunks`). With `taps`, the chunks that reach into the last `window` (128)
/// positions of the prompt (the replicated cycle's capture rule) also record the DSpark taps of all their rows (the
/// hc-stream mean of the inputs of layers 37, 38, 39, as the decode and verify taps): returned per chunk as (first
/// position, bf16 [1, rows, 3 · dim]), in order. Without `taps` nothing of it is built (the plain prefill) and the list
/// is empty. With `replay`, the run starts before the cache's restored position P ([`Replay`]): its rows before P
/// rebuild SWA and history but neither move the cache's offsets nor write any global rows. With
/// `next` (the chunks of the run expected to follow this one, [`with_prefill_next`]), the Engram reads that run starts
/// with are staged in this run's tail ([`carry`]). `spans` (validated, sorted, in absolute positions) replace the
/// embedding rows of their positions, each chunk taking its clip ([`RowSpan::clip`]); empty: the text prefill.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    m: &Model,
    chunks: &[&[u32]],
    spans: &[RowSpan],
    cache: &mut Cache,
    comm: &dyn Collective,
    taps: bool,
    replay: Option<Replay<'_>>,
    next: Option<&[&[u32]]>,
) -> Result<Vec<(i64, Array)>> {
    let layers = m.cfg.n_layers();
    let paced = PACE.with(|p| p.borrow().clone());
    let mut sleep = std::thread::sleep;
    // Throttled: one chunk in flight (lag = the model), so each chunk's end drains the GPU queue.
    let lag = if paced.is_some() { layers } else { LAG };
    run_order(
        m,
        chunks,
        spans,
        cache,
        comm,
        &schedule(chunks.len(), layers, lag),
        taps,
        replay,
        next.map(|chunks| Next { chunks, lag }),
        paced.as_ref().map(|p| Pace {
            throttle: &p.throttle,
            gap: &*p.gap,
            rest: &mut sleep,
        }),
    )
}

/// [`run`] in the half-layer order `order` (the [`schedule`]; the tests also give it the sequential order). With
/// `pace` (a throttled prefill, whose order has one chunk in flight), every chunk's end drains the GPU queue and
/// rests ([`Pace::rest_after`]).
#[allow(clippy::too_many_arguments)]
fn run_order(
    m: &Model,
    chunks: &[&[u32]],
    spans: &[RowSpan],
    cache: &mut Cache,
    comm: &dyn Collective,
    order: &[Step],
    taps: bool,
    replay: Option<Replay<'_>>,
    next: Option<Next<'_>>,
    mut pace: Option<Pace<'_>>,
) -> Result<Vec<(i64, Array)>> {
    ensure!(
        order.len() == chunks.len() * 2 * m.cfg.n_layers(),
        "an order of {} halves for {} chunks",
        order.len(),
        chunks.len()
    );
    // Every chunk's hash (chained through the Engram history), embedding and start, before the forward.
    let prefix = crate::decode::position(cache)?;
    let (mut start, mut history) = if let Some(Replay { before: tokens, .. }) = replay {
        (
            i32::try_from(tokens.len())?,
            Some(m.prefill.engram.seed_history(tokens, spans)?),
        )
    } else {
        let slot = &cache.layers[0].history;
        (
            prefix,
            (slot.shape().last() != Some(&0))
                .then(|| slot.to_vec::<i64>())
                .transpose()?,
        )
    };
    let mut clock = Clock::new(
        chunks,
        start as u32,
        pace.as_ref().map_or("none", |p| p.throttle).to_string(),
    );
    // Where this rank's busy interval starts: the run's start, then the end of each rest.
    let mut mark = Instant::now();
    let end = start + chunks.iter().map(|c| c.len() as i32).sum::<i32>();
    let _pass = leo_mlx::signpost::Span::begin("moe_bearing_pass", (end - start) as u64);
    let tap_from = end - m.cfg.window() as i32;
    // A chunk is dropped once its last half is submitted (its lazy outputs keep what they read alive).
    let mut states: Vec<Option<Chunk>> = Vec::with_capacity(chunks.len());
    let mut crossing = replay.is_some_and(|r| r.crossing);
    for (i, c) in chunks.iter().enumerate() {
        tap::half(i, 0);
        let lo = usize::try_from(start)?;
        let local = RowSpan::clip(spans, lo, lo + c.len())?;
        let mut ch = Chunk::new(m, c, start, history.as_deref(), &local, Some(comm))?;
        if taps && ch.start + ch.n > tap_from {
            ch.tap();
        }
        if replay.is_some() && start < prefix {
            ch.globals = if start + ch.n <= prefix {
                Globals::ReadOnly(prefix)
            } else {
                ensure!(
                    crossing && start == prefix - m.cfg.window() as i32,
                    "replay chunk [{start}, {}) crosses restored prefix {prefix}",
                    start + ch.n
                );
                crossing = false;
                Globals::Crossing(prefix)
            };
        }
        history = Some(ch.history.clone());
        start += ch.n;
        states.push(Some(ch));
    }
    ensure!(
        !crossing,
        "no replay chunk crosses restored prefix {prefix}"
    );
    let mut tapped: Vec<(i64, Array)> = Vec::new();
    let last = 2 * m.cfg.n_layers() - 1;
    let engram = m.cfg.engram_layers();
    let (mut reads, first) = ReadAhead::new(read_order(order, engram));
    // Rows staged for reads that never came (an error ended the run) are dropped with the run; a run that ends well
    // keeps the reads it carried for the next one.
    let mut staged = ClearStaged {
        engram: &m.prefill.engram,
        keep_carried: false,
    };
    let stage = |states: &[Option<Chunk>], r: Read| {
        if let Some(ch) = &states[r.chunk] {
            m.prefill.engram.stage(
                r.table,
                ch.start,
                &ch.ids[r.table],
                ch.split_engram.then_some(comm),
            );
        }
    };
    // The previous run's carried reads that are exactly this run's first ones (same table, position and ids) are
    // already staged; the others are dropped.
    let mut ready = Vec::new();
    for c in m.prefill.engram.take_carried() {
        let hit = first.iter().find(|r| {
            r.table == c.table
                && states[r.chunk]
                    .as_ref()
                    .is_some_and(|ch| ch.start == c.start && ch.ids[r.table] == c.ids)
        });
        match hit {
            Some(&r) => ready.push(r),
            None => m.prefill.engram.discard(c.table, c.start),
        }
    }
    for r in first {
        if !ready.contains(&r) {
            stage(&states, r);
        }
    }
    // The next run's first reads are staged once this run has built its last read and staged its last job: the
    // stager then holds none of this run's jobs that a read could still take.
    let split = super::engram::split::enabled(Some(comm));
    let mut carry_after = next.and_then(|n| Some((last_read_build(order, engram, split)?, n)));
    let mut window = Window::new();
    let trace = MEM_TRACE.load(Ordering::Relaxed);
    if trace {
        memory::reset_peak();
    }
    for (i, &step) in order.iter().enumerate() {
        tap::half(step.chunk, step.half);
        if step.half == 0 {
            clock.start(step.chunk);
        }
        let ch = states[step.chunk]
            .as_mut()
            .context("a half of a finished chunk")?;
        let out = build_half(m, ch, order, i, cache, comm)?;
        if step.half == last {
            if let Some(t) = ch.take_taps(m)? {
                tapped.push(t);
            }
            states[step.chunk] = None;
        }
        // Refill the staging only once the half has built its read, which takes that read's job: the stager holds
        // READS_AHEAD jobs and drops the oldest for one more, and a read built on its own Engram layer's half still
        // needs the oldest.
        if step.is_attn()
            && let Some(table) = engram.iter().position(|&l| l == step.layer())
        {
            for r in reads.take(Read {
                chunk: step.chunk,
                table,
            }) {
                stage(&states, r);
            }
        }
        async_eval(&[&out])?;
        if let Some((old, out)) = window.push((step, out)) {
            eval(&[&out])?;
            if old.half == last {
                clock.end(old.chunk);
            }
            if trace {
                mem_trace(old);
            }
        }
        // Throttled: the chunk's end drains the GPU queue (every queued half, then whatever else was
        // submitted with them), so no collective is in flight during the rest.
        if step.half == last
            && let Some(p) = pace.as_mut()
        {
            while let Some((old, out)) = window.pop() {
                eval(&[&out])?;
                if old.half == last {
                    clock.end(old.chunk);
                }
                if trace {
                    mem_trace(old);
                }
            }
            leo_mlx::synchronize()?;
            if !p.rest_after(comm, mark.elapsed())? {
                pace = None;
            }
            mark = Instant::now();
        }
        if let Some((at, n)) = carry_after
            && i >= at
            && reads.drained()
        {
            carry(m, n, end, history.as_deref(), comm);
            carry_after = None;
        }
    }
    let mut slots: Vec<Array> = cache.layers.iter().flat_map(|l| l.slots()).collect();
    slots.extend(tapped.iter().map(|t| t.1.clone()));
    eval(&slots.iter().collect::<Vec<_>>())?;
    for i in 0..chunks.len() {
        clock.end(i);
    }
    staged.keep_carried = true;
    Ok(tapped)
}

/// The run expected to follow a prefill run on the same sequence ([`with_prefill_next`]): its first chunks (on the
/// same chunk grid, from this run's end) and the lag of this run's schedule.
#[derive(Clone, Copy)]
pub(crate) struct Next<'a> {
    pub chunks: &'a [&'a [u32]],
    pub lag: usize,
}

/// The half of a chunk that starts its read of Engram layer `e`'s rows ([`Chunk::half`]): the attention half
/// [`ENGRAM_READ_AHEAD`] layers before `e`, or the chunk's first half when `e` is nearer the start. There a split read
/// (its row op and two gathers) would run ahead of layer 0's rank sums on the one CPU stream they all share, and the
/// GPU would wait for the table's pages before it had anything to do. So a split read that would start on the first
/// half starts after layer 0's two sums instead.
pub(super) fn read_half(e: usize, split: bool) -> usize {
    match (2 * e).saturating_sub(2 * ENGRAM_READ_AHEAD) {
        0 if split => 2.min(2 * e),
        half => half,
    }
}

/// The index in `order` of the last half that builds an Engram read ([`read_half`]); None without Engram layers.
fn last_read_build(order: &[Step], engram: &[usize], split: bool) -> Option<usize> {
    order
        .iter()
        .rposition(|s| engram.iter().any(|&e| s.half == read_half(e, split)))
}

/// Stages, in a run's tail, the first Engram reads of the run expected next (`next`, starting at position `end` after
/// the Engram history `history`): the reads its [`ReadAhead`] starts with, hashed here as that run will hash them
/// without replaced rows. It takes them when its first reads match exactly ([`run_order`]); else (also a chunk with
/// replaced rows, whose masked hash differs) they only cost reads. Best effort: tokens the hash refuses stage nothing
/// here (the next run reports them).
fn carry(m: &Model, next: Next<'_>, end: i32, history: Option<&[i64]>, comm: &dyn Collective) {
    let chunks = &next.chunks[..next.chunks.len().min(ACTIVE)];
    let order = schedule(chunks.len(), m.cfg.n_layers(), next.lag);
    let (_, first) = ReadAhead::new(read_order(&order, m.cfg.engram_layers()));
    let Some(need) = first.iter().map(|r| r.chunk).max() else {
        return;
    };
    let mut hashed = Vec::with_capacity(need + 1);
    let (mut start, mut history) = (end, history.map(<[i64]>::to_vec));
    for c in &chunks[..=need] {
        let Ok((ids, h)) = m.prefill.engram.hash(c, history.as_deref()) else {
            return;
        };
        hashed.push((start, ids));
        start += c.len() as i32;
        history = Some(h);
    }
    for r in first {
        let (start, ids) = &hashed[r.chunk];
        m.prefill.engram.carry(
            r.table,
            *start,
            ids[r.table].clone(),
            super::engram::split::enabled(Some(comm)).then_some(comm),
        );
    }
}

/// One prompt chunk in flight: its residual and mixes between half-layers, the rank sum of its last half with the mixes
/// of its update, its shared indexer state, Engram ids (per Engram layer) and the Engram history after it.
pub(crate) struct Chunk {
    start: i32,
    /// Which of the chunk's rows its global state gets; the SWA/query cursor is `start`.
    globals: Globals,
    n: i32,
    /// Only standalone runs opt in; even a full batch part stays replicated.
    split_engram: bool,
    /// bf16 [1, n, hc, dim]; without [`Self::pending`] while that is set.
    h: Array,
    /// The next attention half's pre-norm coefficient, f32 [1, n, hc] (one-hot stream 0 after the embedding).
    pre: Array,
    /// The MoE half's pre-norm coefficient, from the attention half before it.
    ap: Option<Array>,
    /// The last half's rank sum, which the chunk's next half puts into `h` first ([`PrefillAttn::start`]).
    pending: Option<Pending>,
    /// The MoE half's ffn mixes, from [`Self::moe_input`] to [`Self::moe_finish`].
    fm: Option<Mixes>,
    /// The next half's attention or MoE waits on the GPU for the work submitted before it ([`follows_other_chunk`]).
    after_gpu_work: bool,
    sh: Shared,
    ids: Vec<Vec<i64>>,
    /// Per Engram layer: its rows read ahead ([`ENGRAM_READ_AHEAD`]) until the layer takes them.
    reads: Vec<Option<EngramRead>>,
    history: Vec<i64>,
    /// The chunk's replaced rows ([`RowSpan`]), bool [1, n, 1]: true where a span's row replaced the embedding row
    /// (every row of a span, delimiters included). Those rows are masked in the Engram hash and get Engram gate 0
    /// ([`PrefillEngram::apply`]), and the MoE router selects their experts by the layer's `gate.bias_vl` in place of
    /// `gate.bias` (`PrefillFfn::stage_sum`). None when no span reaches the chunk (the text chunk: no op of it
    /// is built).
    image: Option<Array>,
    /// With the DSpark taps captured: the taps of layers 37, 38, 39 so far, bf16 [1, n, dim] each.
    taps: Option<Vec<Array>>,
}

impl Chunk {
    /// Chunk `tokens` at position `start` after the Engram history `history` (None: a fresh cache), with `spans`
    /// (inside the chunk's positions, sorted and disjoint: [`RowSpan::clip`]'s) replacing the embedding rows of
    /// their positions before the hc broadcast. Empty `spans`: the text chunk, the same graph as without them.
    pub(crate) fn new(
        m: &Model,
        tokens: &[u32],
        start: i32,
        history: Option<&[i64]>,
        spans: &[RowSpan],
        solo: Option<&dyn Collective>,
    ) -> Result<Self> {
        let (hc, dim) = (m.cfg.hc_mult() as i32, m.cfg.dim() as i32);
        let n = i32::try_from(tokens.len())?;
        let at = usize::try_from(start)?;
        let masked = row_spans::mask(spans, at, at + tokens.len());
        let (ids, history) = m
            .prefill
            .engram
            .hash_masked(tokens, history, masked.as_deref())?;
        let tok = tokens
            .iter()
            .map(|&t| i32::try_from(t))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let rows = ops::take(&m.embed, &Array::from_slice(&tok, &[n]), 0)?;
        let rows = if spans.is_empty() {
            rows
        } else {
            row_spans::replace(&rows, at, spans)?
        };
        let h = ops::contiguous(&ops::broadcast_to(
            &ops::reshape(&rows, &[1, n, 1, dim])?,
            &[1, n, hc, dim],
        )?)?;
        tap::stage("embed", &[&h])?;
        let mut pre = vec![0f32; tokens.len() * hc as usize];
        for row in pre.chunks_mut(hc as usize) {
            row[0] = 1.0;
        }
        Ok(Self {
            start,
            globals: Globals::Ordinary,
            split_engram: super::engram::split::enabled(solo),
            n,
            h,
            pre: Array::from_slice(&pre, &[1, n, hc]),
            ap: None,
            pending: None,
            sh: Shared::default(),
            ids,
            reads: (0..m.cfg.engram_layers().len()).map(|_| None).collect(),
            history,
            image: masked.map(|m| Array::from_slice(&m, &[1, n, 1])),
            taps: None,
            fm: None,
            after_gpu_work: false,
        })
    }

    /// Puts the pending sum into the streams with no half behind it to read them.
    fn consume(&mut self, st: &Stages) -> Result<()> {
        if let Some(p) = self.pending.take() {
            self.h = st.attn.update(&self.h, &p)?;
        }
        Ok(())
    }

    /// Builds half-layer `j` (`2 i`: layer i's Engram, if any, and attention; `2 i + 1`: its MoE, then the layer's
    /// cache offset and, on layer 0, the Engram history) up to its rank sum and returns that sum, whose evaluation
    /// submits the half. As in the reference runtime's `_layers`, that sum goes into the streams first thing in the
    /// chunk's next half, after the other chunk's half has been submitted, so it rarely waits for the sum on the GPU;
    /// the chunk's `last` half does it at once and returns the residual. The half's own mixes, but for their
    /// projection, are also submitted with the next half, which reads them.
    pub(crate) fn half(
        &mut self,
        m: &Model,
        j: usize,
        cache: &mut Cache,
        comm: &dyn Collective,
        last: bool,
    ) -> Result<Array> {
        let (st, cfg) = (&m.prefill, &m.cfg);
        let i = j / 2;
        let lw = &m.layers[i];
        // Start the Engram row reads this half is ahead of (they run on the CPU stream while the GPU works).
        for (t, &e) in cfg.engram_layers().iter().enumerate() {
            if j == read_half(e, self.split_engram) {
                self.reads[t] = Some(st.engram.read(
                    e,
                    self.start,
                    &self.ids[t],
                    self.split_engram.then_some(comm),
                )?);
            }
        }
        if j.is_multiple_of(2) {
            if let Some(t) = cfg.engram_layers().iter().position(|&l| l == i) {
                let read = self.reads[t]
                    .take()
                    .context("an Engram layer without its rows")?;
                self.consume(st)?;
                self.h = st.engram.apply(&read, &self.h, self.image.as_ref())?;
            }
            let reader = Reader::attn(&lw.attn);
            let (pending, wait) = (self.pending.take(), self.after_gpu_work);
            let (input, mixes) = st
                .attn
                .start(&mut self.h, pending, &self.pre, &reader, wait)?;
            // Layer i's block input `self.h`, with the pending sum and the layer's Engram in it: the DSpark tap point
            // (the reference runtime's `_layers`).
            if let Some(t) = self.taps.as_mut()
                && TAP_LAYERS.contains(&i)
            {
                // the layer input's mean over the hc streams, as the decode and verify taps (submitted with it)
                let tap = ops::mean(&self.h, &[2], false)?;
                tap::stage("draft_tap", &[&tap])?;
                async_eval(&[&tap])?;
                t.push(tap);
            }
            let sum = st.attn.half_sum(
                cfg,
                &lw.attn,
                i,
                &input,
                &mut cache.layers[i],
                &mut self.sh,
                self.start,
                self.globals,
                comm,
                &mut |l, q, w, sh, s, r| st.select.select(&st.attn.ix, comm, l, q, w, sh, s, r),
            )?;
            self.ap = Some(mixes.pre);
            self.pending = Some(Pending {
                sum,
                post: mixes.post,
                comb: mixes.comb,
            });
        } else {
            let input = self.moe_input(m, i)?;
            let image = match &self.image {
                None => None,
                Some(mask) => Some(ImageRows {
                    mask,
                    bias_vl: lw.ffn.gate_bias_vl.as_ref().with_context(|| {
                        format!("layer {i}: image rows without ffn.gate.bias_vl")
                    })?,
                }),
            };
            let sum = st.ffn.stage_sum(&m.stages.ffn_w[i], &input, image, comm)?;
            self.moe_finish(i, sum, cache)?;
        }
        if last {
            self.consume(st)?;
            tap::root("residual", &mut self.h)?;
            return Ok(self.h.clone());
        }
        let p = self.pending.as_ref().context("a half without its sum")?;
        Ok(p.sum.clone())
    }

    /// Starts layer `i`'s MoE half and returns its input; the ffn mixes are kept for [`Self::moe_finish`].
    pub(crate) fn moe_input(&mut self, m: &Model, i: usize) -> Result<HalfInput> {
        let ap = self
            .ap
            .take()
            .context("a MoE half before its attention half")?;
        let reader = Reader::ffn(&m.layers[i].ffn);
        let (pending, wait) = (self.pending.take(), self.after_gpu_work);
        let (input, mixes) = m
            .prefill
            .attn
            .start(&mut self.h, pending, &ap, &reader, wait)?;
        self.fm = Some(mixes);
        Ok(input)
    }

    /// Layer `i`'s MoE half after its rank sum `sum` bf16 [1, n, dim] (of [`Self::moe_input`]'s rows): the sum is
    /// pending for the next half, then the layer's cache offset and, on layer 0, the Engram history.
    pub(crate) fn moe_finish(&mut self, i: usize, sum: Array, cache: &mut Cache) -> Result<()> {
        let mixes = self.fm.take().context("a MoE sum before its input")?;
        self.pre = mixes.pre;
        self.pending = Some(Pending {
            sum,
            post: mixes.post,
            comb: mixes.comb,
        });
        let lc = &mut cache.layers[i];
        if !matches!(self.globals, Globals::ReadOnly(_)) {
            lc.offset = self.start + self.n;
        }
        if i == 0 {
            lc.history = Array::from_slice(&self.history, &[1, self.history.len() as i32]);
        }
        Ok(())
    }

    /// Records the DSpark taps of all the chunk's rows ([`run`]'s `taps`).
    pub(crate) fn tap(&mut self) {
        self.taps = Some(Vec::with_capacity(TAP_LAYERS.len()));
    }

    /// After the chunk's last half: its taps (first position, bf16 [1, n, 3 · dim]), if recorded.
    pub(crate) fn take_taps(&mut self, m: &Model) -> Result<Option<(i64, Array)>> {
        let Some(t) = self.taps.take() else {
            return Ok(None);
        };
        ensure!(
            t.len() == TAP_LAYERS.len(),
            "{} layers: no taps of layers {TAP_LAYERS:?}",
            m.cfg.n_layers()
        );
        let t = ops::concatenate(&t.iter().collect::<Vec<_>>(), -1)?;
        tap::stage("draft_tap", &[&t])?;
        Ok(Some((i64::from(self.start), t)))
    }

    /// Lets the compressed rows go that the last attention half kept for the next ones, which unpack them again.
    pub(crate) fn drop_unpacked(&mut self) {
        self.sh.unpacked = None;
    }

    /// The chunk's rows.
    pub(crate) fn rows(&self) -> usize {
        self.n as usize
    }
}

/// Layers before an Engram layer at which a chunk starts reading that layer's table rows ([`read_half`] has the rule
/// for a layer nearer the start). The row read (`EngramRows` on MLX's CPU stream) takes about one to two layers' GPU
/// time of the chunk, so started at the Engram layer itself it left the GPU idle until it ended (docs/ops.md, "Engram
/// row reads ahead of the layer"); four layers ahead it is done before the GPU gets there, and the reads stay in the
/// order the layers need them (the next chunk starts its own after this chunk's layer 0, before this chunk's later
/// reads).
pub(crate) const ENGRAM_READ_AHEAD: usize = 4;

/// Drops the Engram rows staged for reads that never came when a prefill run ends (also when an error ends it): no
/// later read takes them, their remaining reads stop, and their staging is freed once the reads in flight end.
/// `keep_carried`: the run ended well, so the reads it carried for the next run read on.
struct ClearStaged<'a> {
    engram: &'a PrefillEngram,
    keep_carried: bool,
}

impl Drop for ClearStaged<'_> {
    fn drop(&mut self) {
        self.engram.clear_staged(self.keep_carried);
    }
}

/// Whether prefills print the memory trace ([`set_mem_trace`]).
static MEM_TRACE: AtomicBool = AtomicBool::new(false);

/// Turns the memory trace on or off (`--mem-trace` of `leo-rank`): one stderr line per drained half-layer with the
/// MLX allocator's state, to find what a long prefill holds. `active` is the live arrays' bytes, `cache` the
/// allocator's freed buffers kept for reuse and `peak` the largest `active` since the previous line (so the
/// transient of the halves in flight since then); `avail` is the system's available bytes as the memory guard
/// counts them (`leo_lock::mem::available_bytes`, what the memory floor is about; a cheap sysctl read, so a trace
/// costs the same with it); `t_ms` is the unix time, to line up with `tools/mem-sample.py`.
pub fn set_mem_trace(on: bool) {
    MEM_TRACE.store(on, Ordering::Relaxed);
}

/// The memory trace line of the half `step` just drained.
fn mem_trace(step: Step) {
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    eprintln!(
        "mem-trace t_ms={ms} chunk={} half={} active={} cache={} peak={} avail={}",
        step.chunk,
        step.half,
        memory::active(),
        memory::cache(),
        memory::peak(),
        leo_lock::mem::available_bytes()
    );
    memory::reset_peak();
}

/// Each chunk's [`crate::cache::ChunkTiming`] and `prefill.chunk` span, from its first half's build to its last
/// half's drain. `wall_ms` is that interval; `interval_ms` runs from the previous chunk's end, so under a throttle
/// it includes the rest between them.
struct Clock {
    offsets: Vec<u32>,
    rows: Vec<u32>,
    starts: Vec<Option<Instant>>,
    spans: Vec<Option<tracing::Span>>,
    last_end: Option<Instant>,
    /// The spans' `throttle`: `none` or the power target.
    throttle: String,
}

impl Clock {
    /// The clock of `chunks` from position `start`; clears the thread's last timings.
    fn new(chunks: &[&[u32]], start: u32, throttle: String) -> Self {
        crate::cache::CHUNK_TIMINGS.with(|t| t.borrow_mut().clear());
        let rows: Vec<u32> = chunks.iter().map(|c| c.len() as u32).collect();
        let offsets = rows
            .iter()
            .scan(start, |off, &n| {
                let at = *off;
                *off += n;
                Some(at)
            })
            .collect();
        Self {
            offsets,
            starts: vec![None; rows.len()],
            spans: vec![None; rows.len()],
            rows,
            last_end: None,
            throttle,
        }
    }

    fn start(&mut self, chunk: usize) {
        self.starts[chunk] = Some(Instant::now());
        self.spans[chunk] = Some(tracing::info_span!(
            "prefill.chunk",
            index = chunk,
            ctx_start = self.offsets[chunk],
            rows = self.rows[chunk],
            throttle = %self.throttle
        ));
    }

    /// Records chunk `chunk`'s timing, once (a chunk not started or already ended is skipped).
    fn end(&mut self, chunk: usize) {
        let Some(started) = self.starts[chunk].take() else {
            return;
        };
        let now = Instant::now();
        let ms = |t: Instant| now.duration_since(t).as_secs_f64() * 1000.0;
        let timing = crate::cache::ChunkTiming {
            index: chunk,
            ctx_start: self.offsets[chunk],
            rows: self.rows[chunk],
            wall_ms: ms(started),
            interval_ms: self.last_end.map(ms),
        };
        self.last_end = Some(now);
        crate::cache::CHUNK_TIMINGS.with(|t| t.borrow_mut().push(timing));
        self.spans[chunk] = None;
    }
}

// ---- the prefill's pacing ----

/// The longest rest after one chunk of a throttled prefill (a safety bound).
pub(crate) const MAX_PREFILL_GAP: Duration = Duration::from_secs(15);

/// How a throttled prefill rests ([`with_prefill_pace`]).
#[derive(Clone)]
pub struct PrefillPace {
    /// The `prefill.chunk` spans' `throttle` attribute (the power target).
    pub throttle: String,
    /// The rest after a chunk whose drained work took `busy` since the previous rest ended. Only rank 0's answer
    /// counts: every rank rests rank 0's (the engine's rank 0 asks its power controller; other ranks' may be 0).
    pub gap: Arc<dyn Fn(Duration) -> Duration + Send + Sync>,
}

thread_local! {
    /// The pacing of the prefills this thread runs ([`with_prefill_pace`]); None: unthrottled.
    static PACE: RefCell<Option<PrefillPace>> = const { RefCell::new(None) };
}

/// Set on rank 0 by a drain ([`set_prefill_unpace`]).
static UNPACE: AtomicBool = AtomicBool::new(false);

/// Runs `f` with the prefills it runs on this thread paced by `pace` (None: unthrottled, today's pipelined path
/// untouched). A paced prefill keeps one chunk in flight; after each chunk it drains the GPU queue, and every rank
/// rests the gap rank 0's `pace.gap` gives (at most [`MAX_PREFILL_GAP`]), agreed through one all_gather, so all
/// ranks rest alike. Every rank must run its prefill paced or not alike (the engine's `Submit` decides). The cache
/// and taps are those of the unthrottled prefill (only the order of the same halves and the timing change).
pub fn with_prefill_pace<R>(pace: Option<PrefillPace>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<PrefillPace>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PACE.with(|p| *p.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(PACE.with(|p| p.replace(pace)));
    f()
}

/// Stops (true) or allows (false) the paced prefills' rests from the next chunk on. Read on rank 0 only: it sends
/// "inactive" in the chunk agreement, after which every rank stops pacing that prefill (a drain sets it, so a
/// throttled request does not stretch a preemption).
pub fn set_prefill_unpace(on: bool) {
    UNPACE.store(on, Ordering::Relaxed);
}

thread_local! {
    /// The context expected after the next prefill run on this thread ([`with_prefill_next`]), taken by that run.
    static NEXT: RefCell<Option<Vec<u32>>> = const { RefCell::new(None) };
}

/// Runs `f` with the first prefill run it starts on this thread told the context expected after it (`next`: the
/// tokens from that run's end, of which it uses at most its first [`ACTIVE`] chunks; None: nothing expected). That
/// run then stages, in its tail, the Engram reads the next run starts with, so they read while it finishes: the
/// next run takes them where its first reads match exactly (table, position and ids), and drops the rest. A wrong
/// guess costs reads, never a result (a row is the table's whichever job it comes from).
/// [`crate::Model::drop_prefill_carry`] drops carried reads whose run will not come.
pub fn with_prefill_next<R>(next: Option<&[u32]>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Vec<u32>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            NEXT.with(|n| *n.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(NEXT.with(|n| n.replace(next.map(<[u32]>::to_vec))));
    f()
}

/// The context [`with_prefill_next`] set for this prefill run, taken (a later run in the same scope gets none).
pub(crate) fn take_next() -> Option<Vec<u32>> {
    NEXT.with(|n| n.borrow_mut().take())
}

/// A paced prefill's pacing: its span label, its gap rule and how it rests (a sleep; the tests record instead).
pub(crate) struct Pace<'a> {
    pub throttle: &'a str,
    pub gap: &'a (dyn Fn(Duration) -> Duration + Send + Sync),
    pub rest: &'a mut dyn FnMut(Duration),
}

impl Pace<'_> {
    /// After a chunk drained, `busy` after the previous rest: all_gathers `[gap_us, active]` (this rank's gap;
    /// active 0 once [`set_prefill_unpace`]) and rests rank 0's row's gap on every rank (with `Identity`, whose other
    /// rows are zeros, its own), at most [`MAX_PREFILL_GAP`]. False (no rest) when that row is inactive: pacing stops
    /// for this prefill.
    fn rest_after(&mut self, comm: &dyn Collective, busy: Duration) -> Result<bool> {
        let gap = (self.gap)(busy).min(MAX_PREFILL_GAP);
        let us = i32::try_from(gap.as_micros()).unwrap_or(i32::MAX);
        let active = i32::from(!UNPACE.load(Ordering::Relaxed));
        let g = comm.all_gather(&Array::from_slice(&[us, active], &[1, 2]))?;
        eval(&[&g])?;
        let n = comm.size();
        ensure!(
            g.shape() == [n as i32, 2],
            "pace all_gather shape {:?}, want [{n}, 2]",
            g.shape()
        );
        let rows = g.to_vec::<i32>()?;
        let r = if comm.exchanges() { 0 } else { comm.rank() };
        let (us, active) = (rows[2 * r], rows[2 * r + 1]);
        if active == 0 {
            return Ok(false);
        }
        let gap = Duration::from_micros(u64::try_from(us).unwrap_or(0)).min(MAX_PREFILL_GAP);
        (self.rest)(gap);
        Ok(true)
    }
}

// ---- two prompt chunks in flight ----

/// Chunks in flight at once (the reference runtime's `len(active) < 2`).
pub(crate) const ACTIVE: usize = 2;

/// Half-layers submitted (`async_eval`) and not yet drained (`eval`): the reference runtime's `len(lagged) > 4`, the
/// prefill's memory bound.
pub(crate) const IN_FLIGHT: usize = 4;

/// Layers the younger chunk trails the older one: 1, the least that keeps the order: chunk k + 1 starts as
/// soon as chunk k has left layer 0, so chunk k + 1's layer i always comes after chunk k's layer i, and the two
/// chunks stay paired for all but one layer at each end. The reference runtime runs `LAG = 20` (half the model: one
/// chunk enters as the other leaves, so about a quarter of a 16K prompt's layer halves ran unpaired). Lag 1 measured
/// faster than 20 and 2 at 8K and 16K (128K within noise), with every result bit-identical: the chunk grid, the kernels
/// and each chunk's inputs are the same, only the interleaving changes (docs/ops.md, the prefill lag measurement).
pub(crate) const LAG: usize = 1;

/// One half-layer of one chunk: half `2 i` is layer i's attention (Engram first on its layers), `2 i + 1` its MoE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Step {
    pub chunk: usize,
    pub half: usize,
}

impl Step {
    pub(crate) fn layer(self) -> usize {
        self.half / 2
    }

    pub(crate) fn is_attn(self) -> bool {
        self.half.is_multiple_of(2)
    }
}

/// The order in which the prefill builds and submits the half-layers of `chunks` chunks through `layers` layers
/// (the reference runtime's `prefill_chunks` scheduler, l.468–486): each round first admits the next chunk when fewer
/// than [`ACTIVE`] are in flight and the youngest one has done `2 · lag` halves, then steps every active chunk once,
/// older first; a chunk leaves after its `2 · layers` halves (the reference runtime's generator also yields its last h,
/// one more step that submits no new work; Leo has no such step). A function of its arguments only, so it is the same
/// on every rank.
pub(crate) fn schedule(chunks: usize, layers: usize, lag: usize) -> Vec<Step> {
    assert!(
        lag >= 1,
        "a lag of 0 layers lets a chunk overtake its elder"
    );
    let halves = 2 * layers;
    let mut order = Vec::with_capacity(chunks * halves);
    let mut active: VecDeque<usize> = VecDeque::new();
    let mut done = vec![0usize; chunks];
    let mut next = 0;
    while !active.is_empty() || next < chunks {
        let admit = active.back().is_none_or(|&y| done[y] >= 2 * lag);
        if next < chunks && active.len() < ACTIVE && admit {
            active.push_back(next);
            next += 1;
        }
        for k in active.clone() {
            order.push(Step {
                chunk: k,
                half: done[k],
            });
            done[k] += 1;
            if done[k] == halves {
                active.retain(|&a| a != k);
            }
        }
    }
    order
}

/// Whether the half `order[i]` waits on the GPU for the one before it ([`Chunk::after_gpu_work`]): for another chunk's
/// half, unless it is that chunk's `last`. That one also consumes its own rank sum, so waiting for it would be waiting
/// for the sum.
pub(super) fn follows_other_chunk(order: &[Step], i: usize, last: usize) -> bool {
    let Some(before) = i.checked_sub(1).map(|i| order[i]) else {
        return false;
    };
    before.chunk != order[i].chunk && before.half != last
}

/// Builds the half `order[i]` of its chunk `ch` ([`Chunk::half`]), waiting for the other chunk's or not.
fn build_half(
    m: &Model,
    ch: &mut Chunk,
    order: &[Step],
    i: usize,
    cache: &mut Cache,
    comm: &dyn Collective,
) -> Result<Array> {
    let last = 2 * m.cfg.n_layers() - 1;
    ch.after_gpu_work = follows_other_chunk(order, i, last);
    ch.half(m, order[i].half, cache, comm, order[i].half == last)
}

/// The halves in flight: [`Window::push`] takes each submitted half's output and hands back the oldest one to
/// drain once more than [`IN_FLIGHT`] are queued (the reference runtime's `lagged` deque).
pub(crate) struct Window<T> {
    queue: VecDeque<T>,
}

impl<T> Window<T> {
    pub(crate) fn new() -> Self {
        Self {
            queue: VecDeque::with_capacity(IN_FLIGHT + 1),
        }
    }

    /// Queues `out`; returns the output to `eval` now, if any.
    pub(crate) fn push(&mut self, out: T) -> Option<T> {
        self.queue.push_back(out);
        (self.queue.len() > IN_FLIGHT)
            .then(|| self.queue.pop_front())
            .flatten()
    }

    /// The oldest queued output, to `eval` now (draining the window).
    pub(crate) fn pop(&mut self) -> Option<T> {
        self.queue.pop_front()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.queue.len()
    }
}

// ---- the indexer's selection split by query rows ----

/// Chunks with fewer query rows keep the replicated selection (the reference runtime's `SPLIT_MIN_ROWS`).
pub(crate) const SPLIT_MIN_ROWS: usize = 256;

/// Each rank's query rows of a split selection, in rank order: rank r selects rows `parts[r]` (contiguous,
/// covering `[0, rows)`; a part may be empty when the TP size exceeds the groups). The parts are padded with −1 to
/// [`Split::pad`] rows, all-gathered (`[size · pad, k]`, rank order) and rejoined by [`Split::rejoin`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Split {
    pub rows: usize,
    pub parts: Vec<(usize, usize)>,
}

impl Split {
    /// A full-scan layer's split, at multiples of `group` rows (the blocks the NAX scorer works in): rank r gets
    /// `[min(r · per, rows), min((r + 1) · per, rows))` with `per = ceil(ceil(rows / group) / size) · group`. None
    /// (replicated) under [`SPLIT_MIN_ROWS`] rows or when one rank would take every row.
    pub(crate) fn grouped(rows: usize, group: usize, size: usize) -> Option<Self> {
        assert!(group >= 1 && size >= 1, "group {group}, size {size}");
        let per = rows.div_ceil(group).div_ceil(size) * group;
        if rows < SPLIT_MIN_ROWS || per >= rows {
            return None;
        }
        let parts = (0..size)
            .map(|r| ((r * per).min(rows), ((r + 1) * per).min(rows)))
            .collect();
        Some(Self { rows, parts })
    }

    /// A candidate layer's split (each row's selection depends on that row only): rank r gets
    /// `[r · rows / size, (r + 1) · rows / size)` (for size 2, the reference runtime's `a = rows // 2`). None under
    /// [`SPLIT_MIN_ROWS`] rows or for one rank.
    pub(crate) fn even(rows: usize, size: usize) -> Option<Self> {
        assert!(size >= 1, "size {size}");
        if rows < SPLIT_MIN_ROWS || size == 1 {
            return None;
        }
        let parts = (0..size)
            .map(|r| (r * rows / size, (r + 1) * rows / size))
            .collect();
        Some(Self { rows, parts })
    }

    /// Rank `rank`'s rows.
    pub(crate) fn part(&self, rank: usize) -> (usize, usize) {
        self.parts[rank]
    }

    /// How many of rank `rank`'s rows are not among the last `native` of all: its first ones.
    pub(crate) fn nax_rows(&self, rank: usize, native: usize) -> usize {
        let (lo, hi) = self.parts[rank];
        (self.rows - native).clamp(lo, hi) - lo
    }

    /// Rows every part is padded to (with −1) before the all_gather, which needs equal shapes on every rank.
    pub(crate) fn pad(&self) -> usize {
        self.parts
            .iter()
            .map(|&(lo, hi)| hi - lo)
            .max()
            .unwrap_or(0)
    }

    /// The row ranges of the gathered `[size · pad, k]` array that, concatenated in order, give the selection's
    /// rows in row order: rank r's `len_r` rows from `r · pad` (the reference runtime's `g[:a] ++ g[m:m + rows - a]`).
    /// Empty parts are skipped.
    pub(crate) fn rejoin(&self) -> Vec<(usize, usize)> {
        let m = self.pad();
        self.parts
            .iter()
            .enumerate()
            .filter(|(_, (lo, hi))| hi > lo)
            .map(|(r, &(lo, hi))| (r * m, r * m + hi - lo))
            .collect()
    }
}

/// How one layer's selection is made: a function of the layer, the chunk's shape and the TP size only, so the same
/// on every rank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Plan {
    /// Stock's replicated selection (`IndexStage::select` on every row, on every rank).
    Replicated,
    /// A full-scan layer on stock's radix branch: each rank runs `IndexStage::radix` on its rows over the first
    /// `visible` keys, with stock's `count` and `blocks` (the candidate source layer's candidate blocks, else 0). The
    /// chunk's last `native` rows take the native scorer, whichever rank has them.
    FullScan {
        split: Split,
        visible: i32,
        count: i32,
        blocks: i32,
        native: i32,
    },
    /// A candidate layer: each rank runs the stock selection on its rows and their candidate blocks.
    Candidates { split: Split },
}

/// The indexer's selection split across the ranks by query rows. Each rank selects for its rows, and an all_gather
/// joins the int32 ids (and the candidate source layer's blocks) in row order. Exact: each row's result depends on that
/// row only, given the scorer that the whole chunk's shape picks for it.
pub(crate) struct SplitSelect {
    candidate_source: Option<usize>,
    topk: i32,
    candidate_blocks: i32,
    block_size: i32,
}

impl SplitSelect {
    pub(crate) fn new(cfg: &Config) -> Self {
        let t = &cfg.text_config;
        Self {
            candidate_source: cfg.candidate_source_layer(),
            topk: t.index_topk as i32,
            candidate_blocks: t.candidate_topk_blocks as i32,
            block_size: t.candidate_block_size as i32,
        }
    }

    /// The plan of layer `layer`'s selection for `rows` query rows from `start` over `width` index keys, at
    /// compress ratio `ratio`, for `size` ranks. A full-scan layer (up to the candidate source layer) splits only on
    /// stock's radix branch (`IndexStage::topk`'s condition, with the whole chunk's visible keys) and from two of
    /// stock's query groups; a candidate layer splits when every part has more than 8 rows (stock's row-count switch in
    /// its candidate branch). Either needs [`SPLIT_MIN_ROWS`] rows and two non-empty parts.
    pub(crate) fn plan(
        &self,
        layer: usize,
        rows: i32,
        width: i32,
        start: i32,
        ratio: i32,
        size: usize,
    ) -> Plan {
        let n = rows.max(0) as usize;
        if self.candidate_source.is_none_or(|cs| layer <= cs) {
            let bs = self.block_size;
            let count = self.topk.min(width);
            let blocks = if self.candidate_source == Some(layer) {
                self.candidate_blocks.min((width + bs - 1) / bs)
            } else {
                0
            };
            let visible = width.min((start + rows) / ratio);
            let radix = rows > 8
                && count > 0
                && blocks <= MAX_BLOCKS
                && visible >= RADIX_MIN_KEYS.max(count).max(blocks * bs);
            // One of stock's groups is little to score, and a split costs a gather: every rank selects for it.
            if !radix || rows <= radix_group(visible) {
                return Plan::Replicated;
            }
            return match Split::grouped(n, NAX_BLOCK_ROWS as usize, size) {
                Some(split) => Plan::FullScan {
                    split,
                    visible,
                    count,
                    blocks,
                    native: native_rows(rows, visible),
                },
                None => Plan::Replicated,
            };
        }
        match Split::even(n, size) {
            Some(split) if split.parts.iter().all(|&(lo, hi)| hi - lo > 8) => {
                Plan::Candidates { split }
            }
            _ => Plan::Replicated,
        }
    }

    /// Rank `rank`'s part of a split `plan` of layer `layer`'s selection (q bf16 [1, L, heads, dim], weights f32
    /// [1, L, heads], query row i at position `start + i`): its ids i32 [1, len, count] and, on the candidate source
    /// layer, its candidate blocks i32 [1, len, blocks]. `sh` is the chunk's shared state (index keys, and the
    /// candidate blocks of a candidate layer); it is not changed.
    #[allow(clippy::too_many_arguments, reason = "IndexStage::select's arguments")]
    pub(crate) fn part(
        &self,
        ix: &IndexStage,
        plan: &Plan,
        rank: usize,
        layer: usize,
        q: &Array,
        weights: &Array,
        sh: &Shared,
        start: i32,
        ratio: i32,
    ) -> Result<(Array, Option<Array>)> {
        let keys = sh
            .index_k
            .as_ref()
            .context("split selection before any index keys of the chunk")?;
        match plan {
            Plan::Replicated => anyhow::bail!("no part of a replicated selection"),
            &Plan::FullScan {
                ref split,
                visible,
                count,
                blocks,
                native,
            } => {
                let (lo, hi) = split.part(rank);
                let (lo, hi) = (lo as i32, hi as i32);
                let nax = split.nax_rows(rank, native as usize) as i32;
                let (ids, bl) = if lo == hi {
                    (
                        ops::zeros(&[1, 0, count], Dtype::I32)?,
                        ops::zeros(&[1, 0, blocks], Dtype::I32)?,
                    )
                } else {
                    ix.radix(
                        &rows(q, lo, hi)?,
                        &rows(keys, 0, visible)?,
                        &rows(weights, lo, hi)?,
                        start + lo,
                        ratio,
                        count,
                        blocks,
                        nax,
                    )?
                };
                Ok((ids, (blocks > 0).then_some(bl)))
            }
            Plan::Candidates { split } => {
                let (lo, hi) = split.part(rank);
                let (lo, hi) = (lo as i32, hi as i32);
                let cand = sh
                    .candidates
                    .as_ref()
                    .context("candidate layer before the candidate source layer")?;
                let mut part = Shared {
                    index_k: Some(keys.clone()),
                    candidates: Some(rows(cand, lo, hi)?),
                    ..Shared::default()
                };
                let ids = ix.select(
                    layer,
                    &rows(q, lo, hi)?,
                    &rows(weights, lo, hi)?,
                    &mut part,
                    start + lo,
                    ratio,
                )?;
                Ok((ids, None))
            }
        }
    }

    /// `PrefillAttn::core_sel`'s selector: [`IndexStage::select`]'s result, split across the ranks by
    /// [`Self::plan`]. Replicated when the collective exchanges nothing (`Identity`: its gathers hold zeros) or the
    /// plan says so. On the candidate source layer it also stores the joined candidate blocks in `sh`, as stock does.
    #[allow(clippy::too_many_arguments, reason = "IndexStage::select's arguments")]
    pub(crate) fn select(
        &self,
        ix: &IndexStage,
        comm: &dyn Collective,
        layer: usize,
        q: &Array,
        weights: &Array,
        sh: &mut Shared,
        start: i32,
        ratio: i32,
    ) -> Result<Array> {
        let plan = match &sh.index_k {
            Some(k) if comm.exchanges() => {
                self.plan(layer, q.shape()[1], k.shape()[1], start, ratio, comm.size())
            }
            _ => Plan::Replicated,
        };
        let split = match &plan {
            Plan::Replicated => return ix.select(layer, q, weights, sh, start, ratio),
            Plan::FullScan { split, .. } | Plan::Candidates { split } => split,
        };
        let (ids, blocks) =
            self.part(ix, &plan, comm.rank(), layer, q, weights, sh, start, ratio)?;
        if let Some(b) = blocks {
            sh.candidates = Some(gather(comm, &b, split)?);
        }
        gather(comm, &ids, split)
    }
}

/// A rank's part i32 [1, len, k] padded with −1 to [`Split::pad`] rows: [pad, k], the all_gather's input (the
/// same shape on every rank).
pub(crate) fn pad_part(part: &Array, split: &Split) -> Result<Array> {
    let s = part.shape();
    ensure!(s.len() == 3 && s[0] == 1, "selection part {s:?}");
    let (len, k, m) = (s[1], s[2], split.pad() as i32);
    ensure!(len <= m, "selection part of {len} rows, padded to {m}");
    let padded = if len < m {
        let fill = ops::full(&[1, m - len, k], -1.0, part.dtype())?;
        ops::concatenate(&[part, &fill], 1)?
    } else {
        part.clone()
    };
    let padded = ops::reshape(&padded, &[m, k])?;
    tap::stage("index_select", &[&padded])?;
    Ok(padded)
}

/// The all-gathered parts [size · pad, k] (rank order) rejoined in row order: [1, rows, k] (the reference runtime's
/// `_gather_rows`).
pub(crate) fn rejoin_rows(gathered: &Array, split: &Split) -> Result<Array> {
    let s = gathered.shape();
    let want = (split.parts.len() * split.pad()) as i32;
    ensure!(
        s.len() == 2 && s[0] == want,
        "gathered selection {s:?}, expected [{want}, k]"
    );
    let g = ops::reshape(gathered, &[1, s[0], s[1]])?;
    let parts = split
        .rejoin()
        .into_iter()
        .map(|(a, b)| rows(&g, a as i32, b as i32))
        .collect::<Result<Vec<_>>>()?;
    let refs: Vec<&Array> = parts.iter().collect();
    let all = ops::concatenate(&refs, 1)?;
    tap::stage("index_join", &[&all])?;
    Ok(all)
}

/// This rank's part joined with every other rank's, in row order: [`pad_part`] → `all_gather` → [`rejoin_rows`].
pub(crate) fn gather(comm: &dyn Collective, part: &Array, split: &Split) -> Result<Array> {
    rejoin_rows(&comm.all_gather(&pad_part(part, split)?)?, split)
}
// ---- the Engram rows read ahead ----

/// Engram row reads queued ahead of the forward (the reference runtime's `READS_AHEAD`).
pub(crate) const READS_AHEAD: usize = 3;

/// One read: chunk `chunk`'s rows of Engram table `table` (the index in `Config::engram_layers`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Read {
    pub chunk: usize,
    pub table: usize,
}

/// The reads in the order the pipeline needs them: the order in which `order` (a [`schedule`]) reaches each
/// chunk's attention half of each Engram layer.
pub(crate) fn read_order(order: &[Step], engram_layers: &[usize]) -> Vec<Read> {
    order
        .iter()
        .filter(|s| s.is_attn())
        .filter_map(|s| {
            let table = engram_layers.iter().position(|&l| l == s.layer())?;
            Some(Read {
                chunk: s.chunk,
                table,
            })
        })
        .collect()
}

/// The reads in need order, at most [`READS_AHEAD`] submitted and not yet taken (the reference runtime's `_Reads`).
/// A submitted read stages the chunk's rows ahead of its Engram layer (`PrefillEngram::stage`); the layer's read
/// copies what was staged in time and reads the rest itself, so a read missing or late changes nothing but time.
pub(crate) struct ReadAhead {
    queued: VecDeque<Read>,
    pending: VecDeque<Read>,
}

impl ReadAhead {
    /// The plan and the first reads to submit.
    pub(crate) fn new(order: Vec<Read>) -> (Self, Vec<Read>) {
        let mut r = Self {
            queued: order.into(),
            pending: VecDeque::new(),
        };
        let first = r.fill();
        (r, first)
    }

    /// The forward reached `read`'s Engram layer: drops it from the pending reads and returns the reads to submit
    /// next.
    pub(crate) fn take(&mut self, read: Read) -> Vec<Read> {
        self.pending.retain(|&p| p != read);
        self.queued.retain(|&q| q != read);
        self.fill()
    }

    /// Submitted and not yet taken.
    #[cfg(test)]
    pub(crate) fn pending(&self) -> usize {
        self.pending.len()
    }

    /// Every read was submitted: no more will be.
    pub(crate) fn drained(&self) -> bool {
        self.queued.is_empty()
    }

    fn fill(&mut self) -> Vec<Read> {
        let mut out = Vec::new();
        while self.pending.len() < READS_AHEAD {
            let Some(r) = self.queued.pop_front() else {
                break;
            };
            self.pending.push_back(r);
            out.push(r);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each chunk run to its end before the next starts (the test-only "without the pipeline" order).
    fn sequential(chunks: usize, layers: usize) -> Vec<Step> {
        (0..chunks)
            .flat_map(|chunk| (0..2 * layers).map(move |half| Step { chunk, half }))
            .collect()
    }

    fn pos(order: &[Step], chunk: usize, half: usize) -> usize {
        order
            .iter()
            .position(|&s| s == Step { chunk, half })
            .unwrap_or_else(|| panic!("chunk {chunk} half {half} missing"))
    }

    #[test]
    fn schedule_order() {
        for (layers, lag) in [(40, LAG), (40, 2), (40, 20), (40, 40), (3, 1), (1, 1)] {
            for chunks in [0, 1, 2, 3, 7] {
                let o = schedule(chunks, layers, lag);
                let halves = 2 * layers;
                assert_eq!(o.len(), chunks * halves, "every half exactly once");
                assert_eq!(schedule(chunks, layers, lag), o, "deterministic");
                // Each chunk's halves in order.
                for k in 0..chunks {
                    let mine: Vec<usize> =
                        o.iter().filter(|s| s.chunk == k).map(|s| s.half).collect();
                    assert_eq!(mine, (0..halves).collect::<Vec<_>>(), "chunk {k}");
                }
                // At most ACTIVE chunks started and not finished at any step.
                for i in 0..o.len() {
                    let live = (0..chunks)
                        .filter(|&k| pos(&o, k, 0) <= i && i <= pos(&o, k, halves - 1))
                        .count();
                    assert!(live <= ACTIVE, "{live} chunks in flight at step {i}");
                }
                for k in 1..chunks {
                    // Chunk k's half j after chunk k - 1's layer of that half (both its halves).
                    for j in 0..halves {
                        let elder = (j | 1).min(halves - 1);
                        assert!(pos(&o, k, j) > pos(&o, k - 1, elder), "k {k} j {j}");
                    }
                    // Chunk k is admitted once chunk k - 1 has done 2 · lag halves (or finished) and a slot is
                    // free; in that round the elder steps first. (Equality at the real lag: schedule_alternates.)
                    let first = pos(&o, k, 0);
                    let elder_done = o[..first].iter().filter(|s| s.chunk == k - 1).count();
                    assert!(elder_done > (2 * lag).min(halves - 1), "chunk {k} entry");
                }
            }
        }
    }

    /// The shape at 40 layers, for the real lag ([`LAG`], 1), the measured alternative 2 and the reference runtime's
    /// 20: chunk 0 alone for `lag` layers, then the two chunks alternate, older first; chunk 2 enters right as chunk 0
    /// leaves and runs alone for its last `lag` layers. The real lag's order differs from the reference runtime's and
    /// the sequential one.
    #[test]
    fn schedule_alternates() {
        assert_eq!(LAG, 1);
        let h = 80;
        for lag in [LAG, 2, 20] {
            let o = schedule(3, 40, lag);
            let g = 2 * lag;
            assert!(o[..g].iter().all(|s| s.chunk == 0), "lag {lag}");
            for r in 0..h - g {
                assert_eq!(
                    o[g + 2 * r],
                    Step {
                        chunk: 0,
                        half: g + r
                    },
                    "lag {lag}"
                );
                assert_eq!(o[g + 1 + 2 * r], Step { chunk: 1, half: r }, "lag {lag}");
            }
            let base = 2 * h - g;
            for r in 0..g {
                let half = h - g + r;
                assert_eq!(o[base + 2 * r], Step { chunk: 1, half }, "lag {lag}");
                assert_eq!(o[base + 1 + 2 * r], Step { chunk: 2, half: r }, "lag {lag}");
            }
            assert!(o[2 * h + g..].iter().all(|s| s.chunk == 2), "lag {lag}");
            assert_ne!(o, sequential(3, 40), "lag {lag}");
            assert_eq!(schedule(1, 40, lag), sequential(1, 40), "lag {lag}");
        }
        assert_ne!(schedule(3, 40, LAG), schedule(3, 40, 20));
        assert_eq!(
            schedule(3, 40, 40),
            sequential(3, 40),
            "lag = model: no overlap"
        );
    }

    #[test]
    fn window_bounds_in_flight() {
        let mut w = Window::new();
        let drained: Vec<Option<usize>> = (0..7).map(|s| w.push(s)).collect();
        assert_eq!(drained, [None, None, None, None, Some(0), Some(1), Some(2)]);
        assert_eq!(w.len(), IN_FLIGHT);
    }

    /// The rows the native scorer takes, restated here: up to 262,144 visible keys stock's, in groups of
    /// `min(1024, 2^26 / (4 · visible))` rows from the chunk's first those of a group under 64 rows; past them none.
    /// They are the chunk's last, whatever the split.
    #[test]
    fn split_keeps_the_native_rows() {
        let ss = SplitSelect::new(&reduced_cfg());
        for visible in [
            4096, 16_384, 16_385, 33_000, 65_536, 68_608, 131_072, 135_168, 208_896, 262_143,
            262_144, 262_145, 300_000, 524_288, 1_048_576,
        ] {
            let group = 1024.min((1 << 26) / (4 * visible));
            for rows in [
                9, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 300, 500, 1064, 2000,
                2047, 4092, 4095, 4096, 4224,
            ] {
                let stock = (0..rows).map(|i| {
                    let first = i / group * group;
                    visible <= 262_144 && (first + group).min(rows) - first < 64
                });
                let native = native_rows(rows, visible);
                assert!(
                    stock.eq((0..rows).map(|i| i >= rows - native)),
                    "{rows} rows, {visible} keys: {native}"
                );
                for size in 1..=5 {
                    let plan = ss.plan(14, rows, visible, 2 * visible - rows, 2, size);
                    let Plan::FullScan {
                        split, native: n, ..
                    } = &plan
                    else {
                        assert!(
                            rows < 256 || rows <= group || size == 1,
                            "{rows} rows, {visible} keys, TP {size}: {plan:?}"
                        );
                        continue;
                    };
                    assert_eq!(*n, native);
                    let on_nax = (0..size).flat_map(|r| {
                        let (lo, hi) = split.part(r);
                        let nax = split.nax_rows(r, native as usize);
                        (0..hi - lo).map(move |i| i < nax)
                    });
                    assert!(
                        on_nax.eq((0..rows).map(|i| i < rows - native)),
                        "{rows} rows, {visible} keys, TP {size}"
                    );
                }
            }
        }
    }

    /// The gathered rows of `s`, as the padded all_gather lays them out: row ids, −1 for padding.
    fn gathered(s: &Split) -> Vec<i64> {
        let m = s.pad();
        s.parts
            .iter()
            .flat_map(|&(lo, hi)| {
                (0..m).map(move |i| if lo + i < hi { (lo + i) as i64 } else { -1 })
            })
            .collect()
    }

    fn check(s: &Split, size: usize) {
        assert_eq!(s.parts.len(), size);
        assert_eq!(s.parts[0].0, 0);
        assert_eq!(s.parts[size - 1].1, s.rows);
        for w in s.parts.windows(2) {
            assert_eq!(w[0].1, w[1].0, "contiguous parts {:?}", s.parts);
        }
        assert!(s.parts.iter().filter(|(lo, hi)| hi > lo).count() >= 2);
        let g = gathered(s);
        assert_eq!(g.len(), size * s.pad());
        let joined: Vec<i64> = s
            .rejoin()
            .iter()
            .flat_map(|&(a, b)| g[a..b].iter().copied())
            .collect();
        assert_eq!(joined, (0..s.rows as i64).collect::<Vec<_>>(), "{s:?}");
    }

    #[test]
    fn split_full_scan() {
        // Two ranks: half the blocks of 32 rows each, one more on rank 0 when they are odd.
        for (rows, a) in [
            (4096usize, 2048usize),
            (4095, 2048),
            (2048, 1024),
            (2000, 1024),
            (301, 160),
            (256, 128),
        ] {
            let s = Split::grouped(rows, NAX_BLOCK_ROWS as usize, 2).expect("split");
            assert_eq!(s.parts, [(0, a), (a, rows)]);
            assert_eq!(s.pad(), a, "rank 0 holds the larger part");
        }
        // Group boundaries for any size; the last part may be short or empty.
        for size in 1..=5 {
            for rows in [256, 300, 1000, 2047, 4095, 4096] {
                for group in [1, 32, 64, 100, 128, 1024] {
                    let Some(s) = Split::grouped(rows, group, size) else {
                        let per = rows.div_ceil(group).div_ceil(size) * group;
                        assert!(size == 1 || per >= rows, "{rows} {group} {size}");
                        continue;
                    };
                    check(&s, size);
                    for &(lo, hi) in &s.parts {
                        assert!(
                            lo.is_multiple_of(group) || lo == rows,
                            "{lo} not on a group"
                        );
                        assert!(hi.is_multiple_of(group) || hi == rows);
                    }
                }
            }
        }
        // Size 3 with 2 groups: the third part is empty and padded entirely.
        let s = Split::grouped(2048, 1024, 3).unwrap();
        assert_eq!(s.parts, [(0, 1024), (1024, 2048), (2048, 2048)]);
        assert_eq!(s.rejoin(), [(0, 1024), (1024, 2048)]);
        assert_eq!(Split::grouped(255, 1, 2), None, "under SPLIT_MIN_ROWS");
    }

    #[test]
    fn split_even() {
        assert_eq!(
            Split::even(2047, 2).unwrap().parts,
            [(0, 1023), (1023, 2047)]
        );
        assert_eq!(Split::even(255, 2), None);
        assert_eq!(Split::even(4096, 1), None);
        for size in 2..=5 {
            for rows in [256, 257, 2047, 4096] {
                let s = Split::even(rows, size).unwrap();
                check(&s, size);
                assert!(s.pad() - s.parts.iter().map(|p| p.1 - p.0).min().unwrap() <= 1);
            }
        }
    }

    #[test]
    fn reads_order() {
        let engram = [1, 14];
        let o = schedule(3, 40, LAG);
        let order = read_order(&o, &engram);
        let r = |chunk, table| Read { chunk, table };
        // Chunk k + 1's layer 1 comes before chunk k's layer 14 (1 layer behind); chunk 2 enters as chunk 0
        // leaves.
        assert_eq!(
            order,
            [r(0, 0), r(1, 0), r(0, 1), r(1, 1), r(2, 0), r(2, 1)]
        );
        assert!(read_order(&o, &[]).is_empty());

        // Against the schedule: taken in need order, never more than READS_AHEAD outstanding, every read
        // submitted before it is taken.
        let (mut ra, first) = ReadAhead::new(order.clone());
        assert_eq!(first, order[..READS_AHEAD]);
        let mut submitted = first;
        for s in o.iter().filter(|s| s.is_attn()) {
            let Some(t) = engram.iter().position(|&l| l == s.layer()) else {
                continue;
            };
            let read = r(s.chunk, t);
            assert!(submitted.contains(&read), "{read:?} taken before submitted");
            submitted.extend(ra.take(read));
            assert!(ra.pending() <= READS_AHEAD);
        }
        assert_eq!(submitted, order, "each read submitted once, in need order");
        assert_eq!(ra.pending(), 0);

        // A read taken before it was submitted is dropped from the plan, not read late.
        let (mut ra, _) = ReadAhead::new(order.clone());
        assert_eq!(ra.take(r(2, 1)), []);
        assert_eq!(ra.take(r(0, 0)), [r(1, 1)]);
        assert_eq!(ra.take(r(0, 1)), [r(2, 0)]);
        assert_eq!(ra.take(r(1, 0)), []);
        assert_eq!(ra.pending(), 2);
    }

    #[test]
    fn read_halves() {
        let halves = |split| [0, 1, 2, 4, 5, 14].map(|e| read_half(e, split));
        assert_eq!(halves(false), [0, 0, 0, 0, 2, 20]);
        assert_eq!(halves(true), [0, 2, 2, 2, 2, 20]);
        // The last read built is the last chunk's of layer 14, or of layer 1 with no other Engram layer.
        let o = schedule(2, 40, LAG);
        for split in [false, true] {
            assert_eq!(last_read_build(&o, &[1, 14], split), Some(pos(&o, 1, 20)));
            let half = read_half(1, split);
            assert_eq!(last_read_build(&o, &[1], split), Some(pos(&o, 1, half)));
            assert_eq!(last_read_build(&o, &[], split), None);
        }
    }

    /// The halves that wait: at every change of chunk but after a chunk's last half.
    #[test]
    fn halves_that_wait() {
        let layers = 40;
        let last = 2 * layers - 1;
        let waiting = |o: &[Step]| {
            let waits = |&i: &usize| follows_other_chunk(o, i, last);
            (0..o.len()).filter(waits).collect::<Vec<_>>()
        };
        for (chunks, waits) in [(1, 0), (2, 154), (3, 156), (4, 310)] {
            let o = schedule(chunks, layers, LAG);
            assert_eq!(waiting(&o).len(), waits, "{chunks} chunks");
            assert!(!waiting(&o).iter().any(|&i| o[i - 1].half == last));
        }
        assert!(waiting(&sequential(3, layers)).is_empty());
    }

    // ---- the split selection on the GPU: the prefill oracle bundle (the reference runtime's unfused reference decode,
    // reduced model, rank 1 of 2) ----

    use crate::cache::Grown;
    use crate::dspark::verify::tests::raw;
    use crate::fixtures::{bundle, json, token_ids};
    use crate::kernels::prefill_attn::index::IndexKernels;
    use crate::kernels::prefill_attn::index::tests::{Rng, random_q};
    use crate::kernels::prefill_attn::index_int8::Int8Kernels;
    use crate::kernels::prefill_attn::oracle;
    use crate::prefill::index::nax_group;
    use crate::prefill::index::tests::{nax_radix, stock_radix};
    use leo_mlx::graph;
    use std::collections::{HashMap, HashSet};

    type Tensors = HashMap<String, Array>;

    fn model_dir() -> std::path::PathBuf {
        leo_paths::reduced_model()
    }

    fn reduced_cfg() -> Config {
        Config::from_dir(&model_dir()).unwrap()
    }

    fn entry(file: &str) -> (Tensors, i32) {
        let e = oracle::entries()
            .iter()
            .find(|e| e["file"] == file)
            .unwrap_or_else(|| panic!("no {file} in the bundle"));
        (oracle::load(e), e["start"].as_i64().unwrap() as i32)
    }

    fn split_of(plan: &Plan) -> &Split {
        match plan {
            Plan::FullScan { split, .. } | Plan::Candidates { split } => split,
            Plan::Replicated => panic!("replicated plan"),
        }
    }

    /// The ranks' parts (in rank order) joined as the all_gather lays them out: padded, concatenated, rejoined.
    fn join(split: &Split, parts: &[Array]) -> Array {
        let padded: Vec<Array> = parts.iter().map(|p| pad_part(p, split).unwrap()).collect();
        let refs: Vec<&Array> = padded.iter().collect();
        rejoin_rows(&ops::concatenate(&refs, 0).unwrap(), split).unwrap()
    }

    #[test]
    fn split_plan() {
        let cfg = reduced_cfg();
        let ss = SplitSelect::new(&cfg);
        let cs = cfg
            .candidate_source_layer()
            .expect("candidate source layer");
        assert_eq!(cs, 20);
        let full = |layer, rows, width, start, ratio, size| match ss
            .plan(layer, rows, width, start, ratio, size)
        {
            Plan::FullScan {
                split,
                visible,
                blocks,
                native,
                ..
            } => Some((split.parts, visible, blocks, native)),
            Plan::Replicated => None,
            p => panic!("layer {layer}: {p:?}"),
        };
        // The source layer with 4392 = 549 blocks of 8 visible keys: radix, stock's groups of 1024 all on the NAX scorer.
        assert_eq!(
            full(20, 4095, 4392, 297, 1, 2),
            Some((vec![(0, 2048), (2048, 4095)], 4392, 549, 0))
        );
        // The 40 rows past the first group stay on the native scorer.
        assert_eq!(
            full(20, 1064, 4392, 3328, 1, 2),
            Some((vec![(0, 544), (544, 1064)], 4392, 549, 40))
        );
        // 4396 keys need 550 blocks = 4400 keys > 4396 visible: stock scans (long chunk 1, layer 20).
        assert_eq!(full(20, 4095, 4396, 301, 1, 2), None);
        // Fewer than 4096 visible keys: the scan (long chunk 0, layer 20; s3, layer 2).
        assert_eq!(full(20, 4095, 4095, 0, 1, 2), None);
        assert_eq!(full(2, 1099, 549, 0, 2, 2), None);
        // One group (301 rows, or all of its 1024), too few rows, one rank.
        assert_eq!(full(20, 301, 4392, 4091, 1, 2), None);
        assert_eq!(full(20, 1024, 4392, 3368, 1, 2), None);
        assert!(full(20, 1025, 4392, 3367, 1, 2).is_some());
        assert_eq!(full(14, 255, 8192, 16384, 2, 2), None);
        assert_eq!(full(14, 4095, 4392, 4689, 2, 1), None);
        // A scan layer without blocks: ratio 2, any TP size.
        assert_eq!(
            full(14, 4095, 4392, 4689, 2, 4),
            Some((
                vec![(0, 1024), (1024, 2048), (2048, 3072), (3072, 4095)],
                4392,
                0,
                0
            ))
        );
        // Candidate layers: even rows, each part more than 8 rows.
        assert_eq!(
            ss.plan(24, 1099, 1099, 0, 1, 2),
            Plan::Candidates {
                split: Split::even(1099, 2).unwrap()
            }
        );
        assert_eq!(ss.plan(24, 255, 4095, 0, 1, 2), Plan::Replicated);
        assert_eq!(
            ss.plan(24, 256, 4095, 0, 1, 32),
            Plan::Replicated,
            "8-row parts"
        );
        assert_eq!(ss.plan(36, 4095, 4095, 0, 1, 1), Plan::Replicated);
    }

    /// Every rank's part of `plan`, joined in row order: the ids and, on the candidate source layer, the blocks.
    #[allow(clippy::too_many_arguments, reason = "SplitSelect::part's arguments")]
    fn joined(
        ss: &SplitSelect,
        ix: &IndexStage,
        plan: &Plan,
        layer: usize,
        q: &Array,
        w: &Array,
        base: &Shared,
        start: i32,
        ratio: i32,
    ) -> (Array, Option<Array>) {
        let split = split_of(plan);
        let parts: Vec<(Array, Option<Array>)> = (0..split.parts.len())
            .map(|r| {
                ss.part(ix, plan, r, layer, q, w, base, start, ratio)
                    .unwrap()
            })
            .collect();
        let ids: Vec<Array> = parts.iter().map(|p| p.0.clone()).collect();
        let blocks: Option<Vec<Array>> = parts.into_iter().map(|p| p.1).collect();
        (join(split, &ids), blocks.map(|b| join(split, &b)))
    }

    /// As the reference runtime's test_index_split: every rank's part computed in one process and joined in row order
    /// equals stock's selection ([`stock_radix`]) bit for bit, and so does the replicated one. Full-scan layers: long
    /// chunk 0's 4095 query rows and its first 1064 (stock's last group is 40 rows, on the native scorer; TP 8: an
    /// empty part) over long chunk 1's first 4392 index keys (the start placed so all are visible; stock's
    /// radix branch), as the candidate source layer 20 (ids and candidate blocks) and as layer 14 at ratio 2 (no
    /// blocks). Candidate layers: long chunk 0 and s3, layer 24, from their recorded inputs. Mutations: rank 1's
    /// full-scan part at query start − 1, and candidate parts joined in the wrong order, must differ.
    #[test]
    fn split_selection_matches_stock() {
        let _gpu = leo_mlx::test::gpu_lock();
        let cfg = reduced_cfg();
        let ix = IndexStage::new(&cfg).unwrap();
        let ss = SplitSelect::new(&cfg);
        let (c0, _) = entry("long/c0/L20.safetensors");
        let (c1, _) = entry("long/c1/L20.safetensors");
        let width = 4392;
        let keys = rows(&c1["attn.out.shared.index_k"], 0, width).unwrap();
        for (layer, ratio) in [(20, 1), (14, 2)] {
            for (n, sizes) in [(4095, &[2, 3, 4][..]), (1064, &[2, 3, 8][..])] {
                let q = &rows(&c0["indexer.local.q"], 0, n).unwrap();
                let w = &rows(&c0["indexer.local.weights"], 0, n).unwrap();
                let start = ratio * width - n;
                let base = Shared {
                    index_k: Some(keys.clone()),
                    ..Shared::default()
                };
                let blocks = if layer == 20 { 549 } else { 0 };
                let (want, want_bl) = stock_radix(&ix, q, &keys, w, start, ratio, 512, blocks);
                let mut one = base.clone();
                let ids = ix.select(layer, q, w, &mut one, start, ratio).unwrap();
                let at = format!("layer {layer}, {n} rows");
                oracle::assert_same(&format!("{at}: ids"), &ids, &want);
                if let Some(b) = &one.candidates {
                    oracle::assert_same(&format!("{at}: blocks"), b, &want_bl);
                }
                assert_eq!(one.candidates.is_some(), layer == 20);
                for &size in sizes {
                    let at = format!("{at}, TP {size}");
                    let plan = ss.plan(layer, n, width, start, ratio, size);
                    assert!(matches!(plan, Plan::FullScan { .. }), "{at}: {plan:?}");
                    let (ids, bl) = joined(&ss, &ix, &plan, layer, q, w, &base, start, ratio);
                    oracle::assert_same(&format!("{at}: ids"), &ids, &want);
                    assert_eq!(bl.is_some(), layer == 20, "{at}: blocks");
                    if let Some(b) = bl {
                        oracle::assert_same(&format!("{at}: blocks"), &b, &want_bl);
                    }
                }
                let plan = ss.plan(layer, n, width, start, ratio, 2);
                let [p0, p1] = [(0, start), (1, start - 1)].map(|(r, start)| {
                    ss.part(&ix, &plan, r, layer, q, w, &base, start, ratio)
                        .unwrap()
                        .0
                });
                let bad = join(split_of(&plan), &[p0, p1]);
                let d = oracle::diff("rank 1 at start - 1", &bad, &want);
                assert!(d.differ > 0, "{at}: the mutation went unseen");
            }
        }
        for file in ["long/c0/L24.safetensors", "s3/c0/L24.safetensors"] {
            let (t, start) = entry(file);
            let (q, w) = (&t["indexer.local.q"], &t["indexer.local.weights"]);
            let n = q.shape()[1];
            let base = Shared {
                index_k: Some(t["attn.in.shared.index_k"].clone()),
                candidates: Some(t["attn.in.shared.candidates"].clone()),
                ..Shared::default()
            };
            let want = &t["indexer.out.idx"];
            let mut stock = base.clone();
            let got = ix.select(24, q, w, &mut stock, start, 1).unwrap();
            oracle::assert_same(&format!("{file}: stock"), &got, want);
            let wk = base.index_k.as_ref().unwrap().shape()[1];
            for size in [2, 3, 4] {
                let plan = ss.plan(24, n, wk, start, 1, size);
                assert!(matches!(plan, Plan::Candidates { .. }), "{file}: {plan:?}");
                let mut ids: Vec<Array> = (0..size)
                    .map(|r| {
                        let (ids, bl) = ss.part(&ix, &plan, r, 24, q, w, &base, start, 1).unwrap();
                        assert!(bl.is_none());
                        ids
                    })
                    .collect();
                let split = split_of(&plan);
                oracle::assert_same(&format!("{file}, TP {size}"), &join(split, &ids), want);
                if size == 2 {
                    ids.swap(0, 1);
                    let d = oracle::diff("swapped", &join(split, &ids), want);
                    assert!(d.differ > 0, "{file}: the swapped parts went unseen");
                }
            }
        }
    }

    /// The radix selection at its edges equals stock's bit for bit, for the whole chunk and, from 256 rows, as the parts
    /// of 2 and 3 ranks, at ratios 1 and 2: row counts around the NAX scorer's blocks and stock's 64-row minimum, a
    /// stock group that is no whole number of blocks and leaves a rest on the native scorer (135,003 keys: 124 rows),
    /// a number of keys off the block size; every key visible, and a chunk at position 0, whose rows see no key or
    /// fewer blocks than the count. The scores: over a wide range, with many ties, and such that they depend on the
    /// order of the head sum (there, scoring the rest on the NAX scorer must show).
    #[test]
    fn radix_selection_edges() {
        let _gpu = leo_mlx::test::gpu_lock();
        let ix = IndexStage::new(&reduced_cfg()).unwrap();
        let ss = SplitSelect::new(&reduced_cfg());
        let mut r = Rng(31);
        let edges = &[
            9, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256, 257, 300, 500, 1064,
        ][..];
        let (wide, tied, order) = (0, 1, 2);
        for (visible, blocks, kind, sizes) in [
            (4099, 512, wide, edges),
            (4099, 512, tied, edges),
            (4099, 512, order, &[33, 1064][..]),
            (135_003, 2048, wide, &[500][..]),
            (135_003, 2048, order, &[129, 500][..]),
        ] {
            // Packed fp4 rows, codes then scales 2^-2 .. 2^2; the tied kind repeats 61 of them.
            let distinct = if kind == tied { 61 } else { visible };
            let mut keys: Vec<u8> = Vec::with_capacity(distinct * 68);
            for _ in 0..distinct {
                keys.extend((0..8).flat_map(|_| r.next().to_le_bytes()));
                keys.extend((0..4).map(|_| 125 + r.below(5) as u8));
            }
            let keys: Vec<u8> = keys.into_iter().cycle().take(visible * 68).collect();
            let width = visible as i32;
            let keys = Array::from_slice(&keys, &[1, width, 68]);
            for &n in sizes {
                let mut q = random_q(&mut r, n * 32 * 128);
                let mut w: Vec<f32> = (0..n * 32)
                    .map(|_| r.f32() * 2f32.powi(r.below(31) as i32 - 20))
                    .collect();
                for (q, w) in q.chunks_mut(32 * 128).zip(w.chunks_mut(32)) {
                    if kind != wide {
                        w.fill(0.0);
                    }
                    if kind == tied {
                        w[0] = 1.0;
                    } else if kind == order {
                        // Heads 0 and 4 cancel, after 2 and 3 were rounded into head 0's sum.
                        let p24 = 2f32.powi(24);
                        w[..5].copy_from_slice(&[p24, 0.0, 1.0, 1.0, -p24]);
                        q.copy_within(..128, 4 * 128);
                    }
                }
                let n = n as i32;
                let q = Array::from_slice(&q, &[1, n, 32, 128]);
                let q = ops::astype(&q, Dtype::BF16).unwrap();
                let w = Array::from_slice(&w, &[1, n, 32]);
                let native = native_rows(n, width);
                for (ratio, start) in [(1, width - n), (2, 2 * width - n), (1, 0), (2, 0)] {
                    let at =
                        format!("{n} rows at {start}, {width} keys, ratio {ratio}, kind {kind}");
                    let radix = |nax| {
                        ix.radix(&q, &keys, &w, start, ratio, 512, blocks, nax)
                            .unwrap()
                    };
                    let (want, want_bl) =
                        stock_radix(&ix, &q, &keys, &w, start, ratio, 512, blocks);
                    let (ids, bl) = radix(n - native);
                    oracle::assert_same(&format!("{at}: ids"), &ids, &want);
                    oracle::assert_same(&format!("{at}: blocks"), &bl, &want_bl);
                    if kind == order && start > 0 {
                        assert!(native > 0, "{at}: every row on the NAX scorer");
                        let d = oracle::diff(&at, &radix(n).0, &want);
                        assert!(d.differ > 0, "{at}: the scorers cannot be told apart");
                    }
                    for size in [2, 3] {
                        let Some(split) = Split::grouped(n as usize, NAX_BLOCK_ROWS as usize, size)
                        else {
                            assert!(n < 256, "{at}, TP {size}: no split");
                            continue;
                        };
                        let plan = Plan::FullScan {
                            split,
                            visible: width,
                            count: 512,
                            blocks,
                            native,
                        };
                        let base = Shared {
                            index_k: Some(keys.clone()),
                            ..Shared::default()
                        };
                        let (ids, bl) = joined(&ss, &ix, &plan, 20, &q, &w, &base, start, ratio);
                        oracle::assert_same(&format!("{at}, TP {size}: ids"), &ids, &want);
                        oracle::assert_same(
                            &format!("{at}, TP {size}: blocks"),
                            &bl.unwrap(),
                            &want_bl,
                        );
                    }
                }
            }
        }
    }

    /// Both sides of the last key count at which a chunk still has rows on the native scorer, on inputs that tell the
    /// scorers apart, at both ratios, for the whole chunk and as the parts of 2 ranks. Up to 262,144 keys the ids and
    /// blocks are stock's, its last 44 rows scored natively; from 262,145 on they are those of stock's NAX scorer, also for
    /// chunks too short for stock to use it.
    #[test]
    fn the_native_scorer_ends_at_262144_keys() {
        let _gpu = leo_mlx::test::gpu_lock();
        let ix = IndexStage::new(&reduced_cfg()).unwrap();
        let ss = SplitSelect::new(&reduced_cfg());
        let mut r = Rng(41);
        let (n, most) = (300, 262_145);
        let mut keys: Vec<u8> = Vec::with_capacity(most * 68);
        for _ in 0..most {
            keys.extend((0..8).flat_map(|_| r.next().to_le_bytes()));
            keys.extend((0..4).map(|_| 125 + r.below(5) as u8));
        }
        let all = Array::from_slice(&keys, &[1, most as i32, 68]);
        let mut q = random_q(&mut r, n * 32 * 128);
        let mut w = vec![0f32; n * 32];
        for (q, w) in q.chunks_mut(32 * 128).zip(w.chunks_mut(32)) {
            // Heads 0 and 4 cancel, after 2 and 3 were rounded into head 0's sum.
            let p24 = 2f32.powi(24);
            w[..5].copy_from_slice(&[p24, 0.0, 1.0, 1.0, -p24]);
            q.copy_within(..128, 4 * 128);
        }
        let n = n as i32;
        let q = Array::from_slice(&q, &[1, n, 32, 128]);
        let q = ops::astype(&q, Dtype::BF16).unwrap();
        let w = Array::from_slice(&w, &[1, n, 32]);
        for width in [262_143, 262_144, 262_145] {
            let keys = rows(&all, 0, width).unwrap();
            for ratio in [1, 2] {
                let at = format!("{width} keys, ratio {ratio}");
                let start = ratio * width - n;
                let native = if width <= 262_144 { 44 } else { 0 };
                let reference = if native > 0 { stock_radix } else { nax_radix };
                let (want, want_bl) = reference(&ix, &q, &keys, &w, start, ratio, 512, 2048);
                let (ids, bl) = ix.topk(&q, &keys, &w, start, ratio, 512, 2048).unwrap();
                oracle::assert_same(&format!("{at}: ids"), &ids, &want);
                oracle::assert_same(&format!("{at}: blocks"), &bl, &want_bl);

                let plan = ss.plan(20, n, width, start, ratio, 2);
                assert!(
                    matches!(plan, Plan::FullScan { native: k, .. } if k == native),
                    "{at}: {plan:?}"
                );
                let base = Shared {
                    index_k: Some(keys.clone()),
                    ..Shared::default()
                };
                let (ids, bl) = joined(&ss, &ix, &plan, 20, &q, &w, &base, start, ratio);
                oracle::assert_same(&format!("{at}, split: ids"), &ids, &want);
                oracle::assert_same(&format!("{at}, split: blocks"), &bl.unwrap(), &want_bl);

                // The other scorer for the rows in question: the last 44, or all.
                let nax = if native > 0 { n } else { 0 };
                let other = ix.radix(&q, &keys, &w, start, ratio, 512, 2048, nax);
                let d = oracle::diff(&at, &other.unwrap().0, &want);
                assert!(d.differ > 0, "{at}: the scorers cannot be told apart");
            }
        }
        for (n, ratio) in [(9, 1), (9, 2), (63, 1), (63, 2)] {
            let at = format!("{n} rows, {most} keys, ratio {ratio}");
            let (q, w) = (rows(&q, 0, n).unwrap(), rows(&w, 0, n).unwrap());
            let start = ratio * most as i32 - n;
            let (want, want_bl) = nax_radix(&ix, &q, &all, &w, start, ratio, 512, 2048);
            let (ids, bl) = ix.topk(&q, &all, &w, start, ratio, 512, 2048).unwrap();
            oracle::assert_same(&format!("{at}: ids"), &ids, &want);
            oracle::assert_same(&format!("{at}: blocks"), &bl, &want_bl);
            let native = ix.radix(&q, &all, &w, start, ratio, 512, 2048, 0);
            let d = oracle::diff(&at, &native.unwrap().0, &want);
            assert!(d.differ > 0, "{at}: the scorers cannot be told apart");
        }
    }

    /// The `count` best of a row's scores as the selection returns them: ties to the lower position, -1 for one of
    /// -inf, ascending.
    fn best(scores: &[f32], count: usize) -> Vec<i32> {
        let mut at: Vec<usize> = (0..scores.len()).collect();
        at.select_nth_unstable_by(count - 1, |a, b| {
            let by_score = scores[*b].partial_cmp(&scores[*a]).expect("no NaN");
            by_score.then(a.cmp(b))
        });
        let id = |&i: &usize| match scores[i] {
            f32::NEG_INFINITY => -1,
            _ => i as i32,
        };
        let mut ids: Vec<i32> = at[..count].iter().map(id).collect();
        ids.sort_unstable();
        ids
    }

    /// The tensor-unit selection at the most keys the model's context has, where no offset may wrap: 1,048,576 keys and,
    /// for the largest groups (64 rows of 1,016,800 keys), a few less at ratio 1 with candidate blocks, and 524,288 at
    /// ratio 2. The reference takes stock's NAX scorer on 65,536 keys at a time, so none of its offsets is large, and
    /// picks the ids and blocks on the CPU, for rows at the edges of the scorer's blocks, the groups and the ranks'
    /// parts. Keys that beat all others stand at both ends and on both sides of every power of two from 4,096 on. In
    /// every third tile of keys one does not fit int8.
    #[test]
    fn selection_at_the_longest_context() {
        let _gpu = leo_mlx::test::gpu_lock();
        let ix = IndexStage::new(&reduced_cfg()).unwrap();
        let ss = SplitSelect::new(&reduced_cfg());
        let (index, int8) = (IndexKernels::new().unwrap(), Int8Kernels::new().unwrap());
        let mut r = Rng(43);
        let (n, most) = (256, 1 << 20);
        let mut keys: Vec<u8> = Vec::with_capacity(most * 68);
        for i in 0..most {
            keys.extend((0..8).flat_map(|_| r.next().to_le_bytes()));
            keys.extend((0..4).map(|_| 125 + r.below(4) as u8));
            if i % 96 == 9 {
                keys[i * 68 + 64] = 115;
            }
        }
        // The planted keys are head 0 of every query: 6 · 2 in all 128 places.
        let ends = [4, 1_016_800, 1 << 19, most].map(|end| end - 4..end);
        let powers = (12..20).map(|k| (1 << k) - 1..(1 << k) + 2);
        let planted: Vec<usize> = powers.chain(ends).flatten().collect();
        for i in &planted {
            keys[i * 68..][..64].fill(0x77);
            keys[i * 68 + 64..][..4].fill(128);
        }
        let all = Array::from_slice(&keys, &[1, most as i32, 68]);
        let mut q = random_q(&mut r, n * 32 * 128);
        q.chunks_mut(32 * 128).for_each(|q| q[..128].fill(12.0));
        // The other heads' weights over 2^-26 .. 2^-7, so that the order of the head sum shows.
        let w: Vec<f32> = (0..n * 32)
            .map(|i| match i % 32 {
                0 => 1.0,
                _ => r.f32() * 2f32.powi(-7 - r.below(20) as i32),
            })
            .collect();
        let n = n as i32;
        let q = ops::astype(&Array::from_slice(&q, &[1, n, 32, 128]), Dtype::BF16).unwrap();
        let w = Array::from_slice(&w, &[1, n, 32]);
        for (layer, ratio, width, blocks) in [
            (20, 1, 1 << 20, 2048),
            (20, 1, 1_016_800, 2048),
            (14, 2, 1 << 19, 0),
        ] {
            let at = format!("{width} keys, ratio {ratio}");
            let keys = rows(&all, 0, width).unwrap();
            let start = ratio * width - n;
            let base = Shared {
                index_k: Some(keys.clone()),
                ..Shared::default()
            };
            let (ids, bl) = ix.topk(&q, &keys, &w, start, ratio, 512, blocks).unwrap();
            let plan = ss.plan(layer, n, width, start, ratio, 2);
            assert!(
                matches!(plan, Plan::FullScan { native: 0, .. }),
                "{at}: {plan:?}"
            );
            let (split_ids, split_bl) = joined(&ss, &ix, &plan, layer, &q, &w, &base, start, ratio);
            oracle::assert_same(&format!("{at}, split: ids"), &split_ids, &ids);
            assert_eq!(split_bl.is_some(), blocks > 0);
            if let Some(b) = &split_bl {
                oracle::assert_same(&format!("{at}, split: blocks"), b, &bl);
            }

            // One whole group's scores.
            let group = nax_group(width);
            let part = rows(&q, 0, group).unwrap();
            let k = int8.keys(&keys, index.unpack_keys(&keys).unwrap()).unwrap();
            let (qk, wk) = (int8.queries(&part).unwrap(), rows(&w, 0, group).unwrap());
            let scores = int8.scores(&qk, &k, &wk, start, ratio).unwrap();
            drop(k);
            for (lo, hi) in [(0, 1), (31, 33), (63, 65), (127, 129), (255, 256)] {
                let (q, w) = (rows(&q, lo, hi).unwrap(), rows(&w, lo, hi).unwrap());
                let slices: Vec<Array> = (0..width)
                    .step_by(1 << 16)
                    .map(|first| {
                        let k = rows(&keys, first, (first + (1 << 16)).min(width)).unwrap();
                        let k = index.unpack_keys(&k).unwrap();
                        index
                            .nax_scores(&q, &k, &w, start + lo, ratio, first)
                            .unwrap()
                    })
                    .collect();
                let slices: Vec<Vec<f32>> = slices.iter().map(|s| s.to_vec().unwrap()).collect();
                for row in lo..hi {
                    let at = format!("{at}, row {row}");
                    let one: Vec<f32> = slices
                        .iter()
                        .flat_map(|s| {
                            let of = s.len() / (hi - lo) as usize;
                            s[(row - lo) as usize * of..][..of].iter().copied()
                        })
                        .collect();
                    if row < group {
                        let got = rows(&scores, row, row + 1).unwrap();
                        let want = Array::from_slice(&one, &[1, 1, width]);
                        let want = ops::astype(&want, Dtype::BF16).unwrap();
                        oracle::assert_same(&format!("{at}: scores"), &got, &want);
                    }
                    let of = |a: &Array| -> Vec<i32> {
                        let row = rows(a, row, row + 1).unwrap();
                        ops::contiguous(&row).unwrap().to_vec().unwrap()
                    };
                    let want = best(&one, 512);
                    assert!(of(&ids) == want, "{at}: ids");
                    let visible = ((start + row + 1) / ratio) as usize;
                    for i in planted.iter().filter(|i| **i < visible) {
                        assert!(want.contains(&(*i as i32)), "{at}: key {i} not selected");
                    }
                    if blocks > 0 {
                        let mut max: Vec<f32> = one
                            .chunks(8)
                            .map(|b| b.iter().copied().fold(f32::NEG_INFINITY, f32::max))
                            .collect();
                        max[(visible - 1) / 8] = f32::INFINITY;
                        assert!(of(&bl) == best(&max, blocks as usize), "{at}: blocks");
                    }
                }
            }
        }
    }
    /// The layer's cache before the chunk: the recorded slots 1–5 at entry (empty when not recorded).
    fn layer_cache(
        cfg: &Config,
        layer: usize,
        t: &Tensors,
        start: i32,
    ) -> crate::cache::LayerCache {
        let mut lc = Cache::new(cfg).layers[layer].clone();
        lc.offset = start;
        if let Some(a) = t.get("attn.in.slot1") {
            lc.window = a.clone();
        }
        if let Some(a) = t.get("attn.in.slot2") {
            lc.kv = Grown::new(a.clone());
        }
        if let Some(a) = t.get("attn.in.slot3") {
            lc.index_k = Grown::new(a.clone());
        }
        if let Some(a) = t.get("attn.in.slot4") {
            lc.pend_kv = a.clone();
        }
        if let Some(a) = t.get("attn.in.slot5") {
            lc.pend_gate = a.clone();
        }
        lc
    }

    /// One Mac: `core_sel` with [`SplitSelect::select`] on the `Identity` collective (no peer: the selection stays
    /// replicated) on every recorded full chunk of at least [`SPLIT_MIN_ROWS`] rows of a compressed layer (s3 and the
    /// long run's chunk 0: 1099 and 4095 rows) leaves the recorded slots 1–5 and shared state (ids, candidate
    /// blocks) byte for byte. Among them are chunks a real peer would split (layer 24), which Identity's zero gathers
    /// would corrupt without the fallback.
    #[test]
    fn identity_selection_matches_refs() {
        let _gpu = leo_mlx::test::gpu_lock();
        let cfg = reduced_cfg();
        let pa = super::super::attn::PrefillAttn::new(&cfg).unwrap();
        let ss = SplitSelect::new(&cfg);
        let fw = crate::fixtures::Weights::reduced().unwrap();
        let comm = leo_tp::Identity::new(1, 2);
        let (mut checked, mut would_split) = (0, 0);
        for e in oracle::entries() {
            let int = |k: &str| e[k].as_i64().unwrap() as i32;
            let (layer, start, n) = (int("layer") as usize, int("start"), int("rows"));
            if e["kind"] != "full" || int("compress_ratio") == 0 || (n as usize) < SPLIT_MIN_ROWS {
                continue;
            }
            let at = oracle::label(e);
            let t = oracle::load(e);
            let get = |k: &str| t.get(k).unwrap_or_else(|| panic!("{at}: no {k}"));
            let w = crate::load::LayerWeights::load(&fw, &cfg, layer, 2)
                .unwrap()
                .attn;
            let mut lc = layer_cache(&cfg, layer, &t, start);
            let shared = |k: &str| t.get(&format!("attn.in.shared.{k}")).cloned();
            let mut sh = Shared {
                kv: shared("kv"),
                idx: shared("idx"),
                index_k: shared("index_k"),
                candidates: shared("candidates"),
                ..Shared::default()
            };
            let mut planned = None;
            let x = get("attn.in.x").clone();
            let input = super::super::turn::round_input(&pa.round, x, true).unwrap();
            pa.core_sel(
                &cfg,
                &w,
                layer,
                &input,
                &mut lc,
                &mut sh,
                start,
                Globals::Ordinary,
                2,
                &mut |l, q, iw, sh, s, r| {
                    let width = sh.index_k.as_ref().map_or(0, |k| k.shape()[1]);
                    planned = Some(ss.plan(l, q.shape()[1], width, s, r, 2));
                    ss.select(&pa.ix, &comm, l, q, iw, sh, s, r)
                },
                &mut |_, _| {},
            )
            .unwrap();
            would_split += usize::from(planned.is_some_and(|p| p != Plan::Replicated));
            for s in 1..=5 {
                if let Some(want) = t.get(&format!("attn.out.slot{s}")) {
                    oracle::assert_same(&format!("{at}: slot {s}"), &lc.slots()[s], want);
                }
            }
            for (k, got) in [("idx", &sh.idx), ("candidates", &sh.candidates)] {
                if let Some(want) = t.get(&format!("attn.out.shared.{k}")) {
                    let got = got
                        .as_ref()
                        .unwrap_or_else(|| panic!("{at}: no shared {k}"));
                    oracle::assert_same(&format!("{at}: shared {k}"), got, want);
                }
            }
            checked += 1;
        }
        println!("{checked} chunks of >= {SPLIT_MIN_ROWS} rows, {would_split} a peer would split");
        assert!(
            checked >= 5 && would_split >= 2,
            "{checked} chunks, {would_split} split"
        );
    }

    // ---- the pipeline on the reduced model ----

    use crate::compare::Thresholds;

    const EXACT: Thresholds = Thresholds {
        min_bytes_equal: 1.0,
        max_rel_l2: 0.0,
    };

    use crate::test_models::plain;

    fn ids(v: &serde_json::Value) -> Vec<u32> {
        v.as_array()
            .expect("an id list")
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect()
    }

    /// The slots that fail `t`, one line each.
    fn failing(report: &crate::CacheReport, t: Thresholds) -> Vec<String> {
        report
            .slots
            .iter()
            .filter(|s| !s.passes(t))
            .map(|s| {
                format!(
                    "layer {} slot {}: bytes {:.6} rel_l2 {:.3e}",
                    s.layer, s.slot, s.bytes_equal_frac, s.rel_l2
                )
            })
            .collect()
    }

    /// `Model::prefill_taps` of each reference sequence's prefill ids (15, 159 and 1099 tokens: one chunk each, all
    /// of it within reach of the last 128 positions) on a fresh cache, against the reference prefill snapshot (the
    /// reference runtime's unfused reference decode, rank 1, identity sums) and its prefill capture call (`dspark-refs`
    /// `cycles/prime/<seq>` `call0`: start 0, n - 1 rows):
    /// - s1 (15 rows, under the tensor unit's 16): every slot of every layer byte for byte, and the taps bit for
    ///   bit (the no-taps `Model::prefill` equals this cache: `pipeline_matches_sequential` compares piped runs with
    ///   and without taps);
    /// - s2 and s3: the window-only layers run the tensor-unit attention where the reference runtime ran
    ///   `_fused_attention` (and s2's MoE the tensor unit where it ran the native block kernels, within rounding:
    ///   `ffn::tests::nax_on_recorded_rows`), so only layer 0's slots stay byte-equal (written before its attention
    ///   and MoE); layer 1's window rows are within 0.13 rel L2 (measured 4.5e-2), and the later layers, on this
    ///   random-weight model whose routers flip on the smallest change, only keep their shapes and integer slots and
    ///   stay finite. s2 also runs as rank 0: the same cache and taps.
    #[test]
    fn prefill_matches_refs() {
        use crate::dspark::verify::tests::{assert_bits, assert_cache_eq};
        let _gpu = leo_mlx::test::gpu_lock();
        let refs = bundle("refs");
        let dspark = bundle("dspark-refs");
        let meta = json(&dspark.file("meta.json"));
        let m = plain();
        let comm = leo_tp::Identity::new(1, 2);
        for (seq, rows) in [("s1", 15), ("s2", 159), ("s3", 1099)] {
            let tokens = json(&refs.file(&format!("{seq}/tokens.json")));
            let prefill = ids(&tokens["prefill_ids"]);
            assert_eq!(prefill.len(), rows, "{seq}");
            let call = &meta["cycles"]["prime"][seq][0];
            assert_eq!(call["start"], 0, "{seq}");
            assert_eq!(
                call["rows"].as_u64().unwrap() as usize,
                prefill.len(),
                "{seq}"
            );
            let prime = leo_mlx::safetensors::load(
                &dspark.file(&format!("cycles/prime/{seq}.safetensors")),
            )
            .unwrap();
            let want = &prime["call0.taps"];

            let mut cache = m.new_cache();
            let taps = m.prefill_taps(&prefill, &mut cache, &comm).unwrap();
            assert_eq!(taps.len(), 1, "{seq}: one tapped chunk");
            let (start, t) = &taps[0];
            assert_eq!(*start, 0, "{seq}");
            let got = ops::reshape(t, &want.shape()).unwrap();
            let snap = refs.file(&format!("{seq}/prefill.safetensors"));
            let reference = Cache::load_with(&snap, &m.cfg).unwrap();

            if rows < crate::kernels::prefill_attn::attn::NAX_MIN_ROWS as usize {
                assert_bits(&format!("{seq} prefill taps"), &got, want);
                assert_cache_eq(&format!("{seq} prefill"), &cache, &reference);
                continue;
            }
            let report = cache.compare(&reference);
            for s in &report.slots {
                let at = format!("{seq}: layer {} slot {}", s.layer, s.slot);
                assert!(s.shape_equal && s.int_equal != Some(false), "{at}: {s:?}");
                assert!(s.rel_l2.is_finite(), "{at}: {s:?}");
                match s.layer {
                    0 => assert!(s.passes(EXACT), "{at}: {s:?}"),
                    1 => assert!(s.rel_l2 <= 0.13, "{at}: {s:?}"),
                    _ => {}
                }
            }
            let l1 = report
                .slots
                .iter()
                .find(|s| s.layer == 1 && s.slot == 1)
                .unwrap();
            assert!(
                ops::astype(&got, Dtype::F32)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .all(|v| v.is_finite()),
                "{seq}: taps"
            );
            println!(
                "{seq} prefill: layer 0 byte-equal, layer 1 window rel L2 {:.3e} (bytes {:.4}); {}",
                l1.rel_l2, l1.bytes_equal_frac, report
            );
            if seq == "s2" {
                let mut rank0 = m.new_cache();
                let taps0 = m
                    .prefill_taps(&prefill, &mut rank0, &leo_tp::Identity::new(0, 2))
                    .unwrap();
                assert_eq!(rank0.digest(), cache.digest(), "{seq}: rank 0 vs rank 1");
                let got0 = ops::reshape(&taps0[0].1, &want.shape()).unwrap();
                assert_bits(&format!("{seq} taps: rank 0 vs rank 1"), &got0, &got);
            }
        }
    }

    /// Each chunk run to its end before the next starts, then chunk 1's first half moved to the front (before
    /// chunk 0 has written layer 0's KV): a broken order.
    fn broken(chunks: usize, layers: usize) -> Vec<Step> {
        let mut o = sequential(chunks, layers);
        let at = pos(&o, 1, 0);
        let s = o.remove(at);
        o.insert(0, s);
        o
    }

    /// The pipelined order leaves every slot of every layer byte-equal to the sequential order of the same halves
    /// (the reference runtime's test_prefill_pipeline, its split off: `Identity`), on random prompts in small chunks:
    /// `cases` is (tokens, chunk size, seed). A broken order (chunk 1's layer 0 attention before chunk 0's) changes the
    /// cache, so the comparison sees ordering bugs. Three runs per prompt: piped with the DSpark taps, sequential with
    /// taps, and piped without taps; the caches of all three are equal (so the taps do not change the cache and the
    /// no-taps path is the taps path), exactly the chunks reaching into the last 128 positions are tapped (all their
    /// rows), and their taps are the same in both orders. Then paced, the gap rule's rests (here the busy time)
    /// recorded: the same cache and taps, one chunk in flight, one rest after each chunk, `wall_ms` without the rest
    /// and `interval_ms` with it; `run` under [`with_prefill_pace`] the same cache; and after [`set_prefill_unpace`]
    /// no rest.
    fn replay_pipeline(cases: &[(usize, usize, u64)]) {
        let _gpu = leo_mlx::test::gpu_lock();
        let m = plain();
        let comm = leo_tp::Identity::new(1, 2);
        let layers = m.cfg.n_layers();
        for &(n, size, seed) in cases {
            let tokens = token_ids(n, seed, m.cfg.vocab());
            let chunks: Vec<&[u32]> = tokens.chunks(size).collect();
            let k = chunks.len();
            let run_paced = |order: &[Step], taps: bool, pace: Option<Pace<'_>>| {
                let mut c = m.new_cache();
                let t = run_order(
                    &m,
                    &chunks,
                    &[],
                    &mut c,
                    &comm,
                    order,
                    taps,
                    None,
                    None,
                    pace,
                )
                .unwrap();
                let timings = crate::cache::take_chunk_timings();
                assert_eq!(timings.len(), k);
                assert_eq!(timings.iter().map(|t| t.rows as usize).sum::<usize>(), n);
                assert_eq!(
                    timings
                        .iter()
                        .map(|t| t.ctx_start as usize)
                        .collect::<Vec<_>>(),
                    (0..k).map(|i| i * size).collect::<Vec<_>>()
                );
                assert!(c.bytes() > 0);
                (c, t, timings)
            };
            let run_with = |order: &[Step], taps: bool| {
                let (c, t, _) = run_paced(order, taps, None);
                (c, t)
            };
            let (piped, taps) = run_with(&schedule(k, layers, LAG), true);
            let (seq, seq_taps) = run_with(&sequential(k, layers), true);
            let (no_taps, none) = run_with(&schedule(k, layers, LAG), false);
            assert!(none.is_empty());
            assert_eq!(
                no_taps.digest(),
                piped.digest(),
                "{n} tokens: capture changed the cache"
            );
            let window = m.cfg.window();
            let want: Vec<(i64, i32)> = (0..k)
                .map(|c| (c * size, chunks[c].len()))
                .filter(|&(s, l)| s + l > n - window)
                .map(|(s, l)| (s as i64, l as i32))
                .collect();
            let got: Vec<(i64, i32)> = taps.iter().map(|(s, t)| (*s, t.shape()[1])).collect();
            assert_eq!(got, want, "{n} tokens: tapped chunks");
            let dim3 = 3 * m.cfg.dim() as i32;
            assert_eq!(taps.len(), seq_taps.len());
            for ((_, a), (_, b)) in taps.iter().zip(&seq_taps) {
                assert_eq!(a.shape()[2], dim3);
                assert_eq!(raw(a), raw(b), "{n} tokens: taps differ between the orders");
            }
            // the digest is the fast exact check; the report only says where a mismatch is
            if piped.digest() != seq.digest() {
                let report = piped.compare(&seq);
                let bad = failing(&report, EXACT);
                panic!("{n} tokens in {k} chunks: {}\n{}", bad.join("\n"), report);
            }
            assert_eq!(crate::decode::position(&piped).unwrap(), n as i32);
            if n == 1025 || n == 257 {
                let (wrong, _) = run_with(&broken(k, layers), false);
                assert_ne!(wrong.digest(), seq.digest(), "the broken order went unseen");
            }
            // Throttled: one chunk in flight, a rest after every chunk: the gap rule's (here the busy time, a sleep
            // ratio of 1), recorded, then 5 ms.
            let paced_order = schedule(k, layers, layers);
            assert_eq!(paced_order, sequential(k, layers), "one chunk in flight");
            let busies = std::sync::Mutex::new(Vec::new());
            let rule = |busy: Duration| {
                busies.lock().unwrap().push(busy);
                busy
            };
            let mut gaps = Vec::new();
            let mut record = |d: Duration| {
                gaps.push(d);
                std::thread::sleep(Duration::from_millis(5));
            };
            let pace = Pace {
                throttle: "120",
                gap: &rule,
                rest: &mut record,
            };
            let (paced, paced_taps, timings) = run_paced(&paced_order, true, Some(pace));
            assert_eq!(paced.digest(), piped.digest(), "{n} tokens: throttle");
            assert_eq!(paced_taps.len(), taps.len());
            for ((sa, a), (sb, b)) in paced_taps.iter().zip(&taps) {
                assert_eq!(sa, sb);
                assert_eq!(raw(a), raw(b), "{n} tokens: throttled taps differ");
            }
            assert_eq!(gaps.len(), k, "one rest per chunk");
            let us = |v: &[Duration]| v.iter().map(|d| d.as_micros()).collect::<Vec<_>>();
            assert_eq!(us(&gaps), us(&busies.lock().unwrap()), "the rule's gaps");
            // ratio 1: the rest equals the busy interval, which holds the chunk's work
            for (g, t) in gaps.iter().zip(&timings) {
                assert!(g.as_secs_f64() * 1e3 >= t.wall_ms * 0.99, "{g:?} vs {t:?}");
            }
            for t in &timings[1..] {
                let interval = t.interval_ms.unwrap();
                assert!(
                    interval >= t.wall_ms + 5.0,
                    "interval {interval} has the rest"
                );
            }
            // The production entry: `run` under a pace (rests of 1 % of busy).
            let mut c = m.new_cache();
            let pace = PrefillPace {
                throttle: "120".into(),
                gap: Arc::new(|busy: Duration| busy / 100),
            };
            with_prefill_pace(Some(pace), || {
                run(&m, &chunks, &[], &mut c, &comm, false, None, None)
            })
            .unwrap();
            assert!(PACE.with(|p| p.borrow().is_none()), "the pace scope ends");
            assert_eq!(c.digest(), piped.digest(), "{n} tokens: run paced");
            // A drain's unpace: rank 0's inactive row stops the rests from the first chunk's agreement on.
            set_prefill_unpace(true);
            let mut rests = 0;
            let mut count = |_: Duration| rests += 1;
            let pace = Pace {
                throttle: "120",
                gap: &rule,
                rest: &mut count,
            };
            let (unpaced, _, _) = run_paced(&paced_order, false, Some(pace));
            set_prefill_unpace(false);
            assert_eq!(rests, 0);
            assert_eq!(unpaced.digest(), piped.digest());
            println!("{n} tokens in {k} chunks: pipelined == sequential");
        }
    }

    /// Keep the broken-order control, taps crossing chunks, a single-row tail and a
    /// tensor-unit tail past two full chunks. The original grids run in the long test.
    #[test]
    fn pipeline_matches_sequential() {
        replay_pipeline(&[(257, 128, 1)]);
    }

    #[test]
    fn pipeline_matches_sequential_tensor_tail() {
        replay_pipeline(&[(224, 96, 2)]);
    }

    /// What a half's `out` still has to run: how many operations wait ([`ops::after_gpu_work`]), and whether its
    /// pre-norm is one (None: it has run). The pre-norm is the one that reads `norm`, the half's own norm weight.
    /// An operation counts once, whatever outputs of it are read.
    fn waits_in(out: &Array, norm: &Array) -> (usize, Option<bool>) {
        let (mut waits, mut pre_norm) = (0, None);
        // Every array found stays alive, so that no id is used twice.
        let mut found = vec![out.clone()];
        let mut ids = HashSet::from([graph::id(out)]);
        let mut operations = HashSet::new();
        let mut next = 0;
        while let Some(a) = found.get(next) {
            next += 1;
            if !operations.insert(graph::operation(a)) {
                continue;
            }
            let (wait, inputs) = (graph::name(a) == "AfterGpuWork", graph::inputs(a).unwrap());
            waits += usize::from(wait);
            if inputs.iter().any(|x| graph::id(x) == graph::id(norm)) {
                assert_eq!(pre_norm.replace(wait), None, "a second pre-norm");
            }
            found.extend(inputs.into_iter().filter(|x| ids.insert(graph::id(x))));
        }
        (waits, pre_norm)
    }

    /// A half that follows the other chunk's waits at its pre-norm and nowhere else, any other half not at all; the
    /// halves are built as [`run_order`] builds them. Waiting changes nothing: the cache, and what neither it nor the
    /// taps hold, the chunks' final residuals, are those of one chunk after the other, which never waits.
    #[test]
    fn waiting_for_the_other_chunk_keeps_the_residuals() {
        let _gpu = leo_mlx::test::gpu_lock();
        let m = plain();
        let comm = leo_tp::Identity::new(1, 2);
        let layers = m.cfg.n_layers();
        let size = 64;
        let last = 2 * layers - 1;
        // Two chunks: all of chunk 0's halves but its first three, and all of chunk 1's but the one after chunk 0's
        // last and its own last two, when it is alone. A third chunk's first half comes between those two, and so two
        // more wait.
        for (k, waiting) in [(2, 4 * layers - 6), (3, 4 * layers - 4)] {
            let tokens = token_ids(k * size, 5, m.cfg.vocab());
            // (the residuals' bytes, the cache's digest, the halves that waited)
            let run = |order: &[Step]| {
                let mut c = m.new_cache();
                let mut chunks: Vec<Chunk> = Vec::new();
                for (i, t) in tokens.chunks(size).enumerate() {
                    let history = chunks.last().map(|c| c.history.as_slice());
                    let ch = Chunk::new(&m, t, (i * size) as i32, history, &[], None).unwrap();
                    chunks.push(ch);
                }
                let mut waits = 0;
                for (i, s) in order.iter().enumerate() {
                    let out =
                        build_half(&m, &mut chunks[s.chunk], order, i, &mut c, &comm).unwrap();
                    let wait = follows_other_chunk(order, i, last);
                    waits += usize::from(wait);
                    let lw = &m.layers[s.layer()];
                    let norm = if s.is_attn() {
                        &lw.attn.attn_norm
                    } else {
                        &lw.ffn.ffn_norm
                    };
                    match waits_in(&out, norm) {
                        (n, Some(at)) => {
                            assert_eq!((n, at), (usize::from(wait), wait), "{s:?}: waits, at x");
                        }
                        // An index source layer may evaluate its selection, and with it x, while the half is built:
                        // then nothing shows here how x ran.
                        (n, None) => {
                            assert!(s.is_attn() && lw.attn.indexer.is_some(), "{s:?}: no x");
                            assert_eq!(n, 0, "{s:?}: a wait after x");
                        }
                    }
                    async_eval(&[&out]).unwrap();
                }
                let residuals: Vec<_> = chunks.iter().map(|ch| raw(&ch.h)).collect();
                (residuals, c.digest(), waits)
            };
            let (want, cache, waits) = run(&sequential(k, layers));
            assert_eq!(waits, 0, "a chunk alone does not wait");
            let (got, piped, waits) = run(&schedule(k, layers, LAG));
            assert_eq!(waits, waiting, "{k} chunks: the halves that waited");
            assert!(got == want, "{k} chunks: the residuals differ");
            assert_eq!(piped, cache, "{k} chunks: the cache");
        }
    }

    #[test]
    #[ignore = "check-long: complete pipeline grids of 1025, 1601 and 3000 tokens"]
    fn pipeline_matches_sequential_all() {
        replay_pipeline(&[(1025, 512, 1), (1601, 256, 2), (3000, 512, 3)]);
    }

    /// A crossing chunk, a chunk and a tail after a restored prefix: the pipelined order, the sequential one and the
    /// paced run (one rest per chunk) leave the same cache and taps, and a chunk that enters before the crossing has
    /// appended is refused. So are a chunk that crosses P from another start or unasked, and a crossing that no chunk
    /// makes, with the cache as it was.
    #[test]
    fn crossing_pipeline_matches_sequential() {
        use crate::BlockState;
        let _gpu = leo_mlx::test::gpu_lock();
        let m = plain();
        let comm = leo_tp::Identity::new(1, 2);
        let (layers, w) = (m.cfg.n_layers(), m.cfg.window());
        let (size, prefix) = (256, 384);
        let tokens = token_ids(prefix + 2 * size + 37, 9, m.cfg.vocab());
        let mut cold = m.new_cache();
        let c: Vec<&[u32]> = tokens[..prefix].chunks(size).collect();
        run(&m, &c, &[], &mut cold, &comm, false, None, None).unwrap();
        let blocks = [(0, size), (size, prefix)].map(|(a, b)| {
            BlockState::from_bytes(&m.cfg, a, b, &cold.read_block_bytes(a, b).unwrap()).unwrap()
        });
        let restored = Cache::from_blocks(&m.cfg, &blocks).unwrap();

        let replay = |start: usize| Replay {
            before: &tokens[..start],
            crossing: true,
        };
        let cut = |start: usize, ends: &[usize]| -> Vec<&[u32]> {
            let starts = std::iter::once(&start).chain(ends);
            starts.zip(ends).map(|(&a, &b)| &tokens[a..b]).collect()
        };
        let (start, end) = (prefix - w, tokens.len());
        let chunks = cut(start, &[prefix + size, prefix + 2 * size, end]);
        let k = chunks.len();
        let ordered = |order: &[Step], pace: Option<Pace<'_>>| {
            let mut c = restored.clone();
            let r = Some(replay(start));
            let t = run_order(&m, &chunks, &[], &mut c, &comm, order, true, r, None, pace)?;
            Ok::<_, anyhow::Error>((c, t))
        };
        let (piped, taps) = ordered(&schedule(k, layers, LAG), None).unwrap();
        assert_eq!(crate::decode::position(&piped).unwrap() as usize, end);
        assert_eq!(
            piped.layers[0].history.to_vec::<i64>().unwrap(),
            m.prefill.engram.hash(&tokens, None).unwrap().1
        );
        let tapped: Vec<_> = taps.iter().map(|(at, t)| (*at, t.shape()[1])).collect();
        assert_eq!(
            tapped,
            [
                ((prefix + size) as i64, 256),
                ((prefix + 2 * size) as i64, 37)
            ]
        );
        let mut gaps = 0;
        let mut count = |_: Duration| gaps += 1;
        let pace = Pace {
            throttle: "120",
            gap: &|_| Duration::ZERO,
            rest: &mut count,
        };
        let paced = ordered(&schedule(k, layers, layers), Some(pace)).unwrap();
        assert_eq!(gaps, k, "one rest per chunk");
        let seq = ordered(&sequential(k, layers), None).unwrap();
        for (what, (cache, other)) in [("sequential", seq), ("paced", paced)] {
            assert_eq!(cache.digest(), piped.digest(), "{what}");
            for ((a, x), (b, y)) in other.iter().zip(&taps) {
                assert_eq!((a, raw(x)), (b, raw(y)), "{what} taps");
            }
        }
        let wrong = ordered(&broken(k, layers), None);
        let seen = wrong.map_or(true, |(c, _)| c.digest() != piped.digest());
        assert!(seen, "the broken order went unseen");

        for (what, start, ends, crossing) in [
            ("a late crossing", start + 1, &[prefix + size][..], true),
            ("an early crossing", start - 1, &[prefix + size], true),
            ("an unasked crossing", start - 1, &[start, end], false),
            ("no crossing", start, &[prefix, end], true),
        ] {
            let (mut c, chunks) = (restored.clone(), cut(start, ends));
            let r = Some(Replay {
                crossing,
                ..replay(start)
            });
            let got = run(&m, &chunks, &[], &mut c, &comm, true, r, None);
            assert!(got.is_err(), "{what}");
            assert_eq!(c.digest(), restored.digest(), "{what}");
            assert_eq!(m.prefill.engram.stager().untaken(), 0, "{what}");
        }
    }

    /// A chunk unpacks the compressed rows of a source layer once: [`Shared::unpacked`] holds them from that layer up to
    /// the last one that reads them, never another source's, and every rank sum, the residual and the cache are those of
    /// layers that each unpack their own. In ordinary, replay and crossing chunks; one too short for the tensor unit
    /// keeps no rows.
    #[test]
    fn compressed_rows_are_unpacked_once_a_source() {
        use crate::dspark::verify::tests::assert_cache_eq;
        use crate::probe::prefill_ops::{global_only, same_bits};
        let _gpu = leo_mlx::test::gpu_lock();
        let m = plain();
        let comm = leo_tp::Identity::new(1, 2);
        let (cfg, prefix) = (&m.cfg, 256);
        let from = prefix - cfg.window();
        let tokens = token_ids(prefix + 33, 12, cfg.vocab());
        let mut warm = m.new_cache();
        m.prefill(&tokens[..prefix], &mut warm, &comm).unwrap();
        let restored = global_only(&warm).unwrap();
        let p = prefix as i32;
        for (what, cache, start, end, globals) in [
            ("ordinary", &warm, prefix, prefix + 33, Globals::Ordinary),
            ("replay", &restored, from, prefix, Globals::ReadOnly(p)),
            (
                "crossing",
                &restored,
                from,
                prefix + 33,
                Globals::Crossing(p),
            ),
            ("short", &warm, prefix, prefix + 15, Globals::Ordinary),
        ] {
            let engram = &m.prefill.engram;
            let history = engram.seed_history(&tokens[..start], &[]).unwrap();
            let last = 2 * cfg.n_layers() - 1;
            let run = |once: bool| {
                let (mut c, chunk) = (cache.clone(), &tokens[start..end]);
                let mut ch =
                    Chunk::new(&m, chunk, start as i32, Some(&history), &[], None).unwrap();
                ch.globals = globals;
                let mut outs = Vec::new();
                for j in 0..=last {
                    let (l, attn) = (j / 2, j.is_multiple_of(2));
                    let rows = |l| (end / cfg.compress_ratio(l)) as i32;
                    if !once {
                        ch.sh.unpacked = None;
                    } else if attn && cfg.kv_source(l) == Some(l) {
                        // what a source layer must not read
                        let stale = ops::zeros(&[1, rows(l), 512], Dtype::BF16).unwrap();
                        ch.sh.unpacked = Some(stale);
                    }
                    let out = ch.half(&m, j, &mut c, &comm, j == last).unwrap();
                    eval(&[&out]).unwrap();
                    outs.push(out);
                    if once && attn {
                        let read_on = cfg.kv_source(l).is_some() && !cfg.last_kv_reader(l);
                        let want = (read_on && end - start >= 16).then(|| vec![1, rows(l), 512]);
                        let kept = ch.sh.unpacked.as_ref().map(Array::shape);
                        assert_eq!(kept, want, "{what}: after layer {l}");
                    }
                }
                (outs, c)
            };
            let ((got, cache), (want, own)) = (run(true), run(false));
            assert!(same_bits(&got, &want).unwrap(), "{what}");
            assert_cache_eq(what, &cache, &own);
        }
    }

    /// Same run boundaries, correct/wrong guesses and dropped carries as the long test,
    /// with smaller full chunks followed by a tensor-unit tail.
    #[test]
    fn carried_reads_feed_the_next_run() {
        replay_carry(64);
    }

    /// A prefill in two runs (two 512-row chunks, then two and a 37-row one), the first told the second's chunks
    /// (`run`'s `next`): it stages the second run's first Engram reads in its tail and keeps them past its end; the
    /// second run takes them (it stages only its other reads) and the cache is byte-equal to the same two runs
    /// without carrying. A wrong guess (other tokens next) is staged and then dropped by the second run, which stages
    /// all its reads, with the same cache. The model's own path (`with_prefill_next` around `run_in`) carries alike.
    /// A carry whose run never comes is dropped by `Model::drop_prefill_carry`, and nothing stays alive.
    #[test]
    #[ignore = "check-long: carry between runs with 512-row chunks"]
    fn carried_reads_feed_the_next_run_long() {
        replay_carry(512);
    }

    fn replay_carry(size: usize) {
        let _gpu = leo_mlx::test::gpu_lock();
        let m = plain();
        let comm = leo_tp::Identity::new(1, 2);
        let (layers, engram) = (m.cfg.n_layers(), m.cfg.engram_layers());
        let eng = &m.prefill.engram;

        let tokens = token_ids(4 * size + 37, 7, m.cfg.vocab());
        let (a, b) = tokens.split_at(2 * size);
        let ca: Vec<&[u32]> = a.chunks(size).collect();
        let cb: Vec<&[u32]> = b.chunks(size).collect();
        let reads = read_order(&schedule(cb.len(), layers, LAG), engram).len() as u64;
        let first = ReadAhead::new(read_order(&schedule(ACTIVE, layers, LAG), engram))
            .1
            .len();
        assert!(first > 0, "the reduced model has Engram layers");
        // (cache, reads carried after the first run, jobs the second run staged or had declined)
        let two = |next: Option<&[&[u32]]>| {
            let mut c = m.new_cache();
            run(&m, &ca, &[], &mut c, &comm, false, None, next).unwrap();
            let carried = eng.carried_count();
            assert_eq!(
                eng.stager().untaken(),
                carried,
                "the carried jobs outlive the run"
            );
            let before = eng.stager().counters();
            run(&m, &cb, &[], &mut c, &comm, false, None, None).unwrap();
            let after = eng.stager().counters();
            assert_eq!((eng.carried_count(), eng.stager().untaken()), (0, 0));
            let staged = after.jobs + after.declined - before.jobs - before.declined;
            (c, carried, staged)
        };
        let (want, carried, staged) = two(None);
        assert_eq!((carried, staged), (0, reads));
        let (got, carried, staged) = two(Some(&cb));
        assert_eq!((carried, staged), (first, reads - first as u64));
        assert_eq!(got.digest(), want.digest(), "carried");
        let wrong = token_ids(2 * size, 8, m.cfg.vocab());
        let cw: Vec<&[u32]> = wrong.chunks(size).collect();
        let (got, carried, staged) = two(Some(&cw));
        assert_eq!((carried, staged), (first, reads));
        assert_eq!(got.digest(), want.digest(), "a wrong guess");

        // the model's path: the context after the slice, chunked on the run's grid
        let mut c = m.new_cache();
        with_prefill_next(Some(b), || {
            super::super::run_in(&m, a, &mut c, &comm, false, false, size).unwrap()
        });
        assert_eq!(eng.carried_count(), first);
        let before = eng.stager().counters();
        super::super::run_in(&m, b, &mut c, &comm, false, false, size).unwrap();
        let after = eng.stager().counters();
        assert_eq!(
            after.jobs + after.declined - before.jobs - before.declined,
            reads - first as u64
        );
        assert_eq!(c.digest(), want.digest(), "run_in");
        assert!(NEXT.with(|n| n.borrow().is_none()), "the scope ends");

        // a next run that never comes
        let mut c = m.new_cache();
        run(&m, &ca, &[], &mut c, &comm, false, None, Some(&cb)).unwrap();
        assert_eq!(
            (eng.carried_count(), eng.stager().untaken()),
            (first, first)
        );
        m.drop_prefill_carry();
        assert_eq!((eng.carried_count(), eng.stager().untaken()), (0, 0));
        assert!(eng.stager().wait_idle(Duration::from_secs(30)));
        assert_eq!(eng.stager().counters().live, 0, "a job stayed alive");
    }

    /// Slots 1–5 of layers 0, 2, 20 and 24 of `cache` against those the long run recorded after chunk `chunk`.
    fn long_report(cache: &Cache, chunk: usize) -> crate::CacheReport {
        let full = [0, 2, 20, 24];
        let got = Cache {
            layers: full.iter().map(|&l| cache.layers[l].clone()).collect(),
        };
        let mut want = got.clone();
        for (lc, &l) in want.layers.iter_mut().zip(&full) {
            let (t, _) = entry(&format!("long/c{chunk}/L{l:02}.safetensors"));
            let slot = |s: usize| t.get(&format!("attn.out.slot{s}")).cloned();
            if let Some(a) = slot(1) {
                lc.window = a;
            }
            if let Some(a) = slot(2) {
                lc.kv = Grown::new(a);
            }
            if let Some(a) = slot(3) {
                lc.index_k = Grown::new(a);
            }
            if let Some(a) = slot(4) {
                lc.pend_kv = a;
            }
            if let Some(a) = slot(5) {
                lc.pend_gate = a;
            }
        }
        got.compare(&want)
    }

    /// The prefill oracle bundle's long prompt (4406 rows in chunks of 4095, 301, 5, 4 and 1: two chunks in flight,
    /// starts past 0, the compressor's remainder, a 1-row chunk) through the pipeline from a fresh cache: every offset
    /// is 4406, and against the slots 1-5 of layers 0, 2, 20 and 24 recorded after chunk 4 (the short chunks run
    /// stock's `fused_mma_attention` and `mxfp8_gemv`): layer 0's are byte-equal (written before its
    /// attention). Chunks 0-1 run the window-only layers' attention on the tensor unit where stock ran
    /// `_fused_attention`, so layer 2's slots are within 0.4 rel L2 (measured 0.14) and layers 20 and 24, on
    /// this random-weight model, only keep their shapes and stay finite. The compressed rows chunks 0-1 wrote stay
    /// in slots 2 and 3, and chunk 1's window rows and compressor remainder feed the later chunks' slots, so a
    /// chunk 0-1 error shows in this final state (the recorded state after chunk 1 is not compared separately).
    #[test]
    fn long_run_matches_oracle() {
        let _gpu = leo_mlx::test::gpu_lock();
        let m = plain();
        let comm = leo_tp::Identity::new(1, 2);
        let long = &oracle::index()["long"];
        let prompt = ids(&long["prompt_ids"]);
        let rows = &prompt[..prompt.len() - 1];
        let sizes: Vec<usize> = long["chunks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(sizes, [4095, 301, 5, 4, 1]);
        let mut chunks = vec![];
        let mut at = 0;
        for s in sizes {
            chunks.push(&rows[at..at + s]);
            at += s;
        }
        assert_eq!(at, rows.len());

        let mut cache = m.new_cache();
        run(&m, &chunks, &[], &mut cache, &comm, false, None, None).unwrap();
        assert!(cache.layers.iter().all(|l| l.offset == 4406));
        let report = long_report(&cache, 4);
        println!("long run, all chunks, layers 0, 2, 20, 24 (in that order): {report}");
        for s in &report.slots {
            let at = format!("layer {} of [0, 2, 20, 24] slot {}", s.layer, s.slot);
            assert!(s.shape_equal && s.int_equal != Some(false), "{at}: {s:?}");
            assert!(s.rel_l2.is_finite(), "{at}: {s:?}");
            match s.layer {
                0 => assert!(s.passes(EXACT), "{at}: {s:?}"),
                1 => assert!(s.rel_l2 <= 0.4, "{at}: {s:?}"),
                _ => {}
            }
        }
    }

    /// A short suffix on an already-prefilled cache, the one prefill whose bits the tensor unit's range moved
    /// besides short prompts (oMLX runs a chunk of 32 to 170 rows on its native block kernels, Leo on the tensor
    /// unit), on 512 + 170 tokens in 256-row chunks:
    /// - capture is unaffected: blocks come only from full chunks, which take the tensor unit at any chunk size
    ///   (256 rows here, 4096 in production) and took it before too; the blocks of the prefix alone and of the prefix
    ///   with a 170-row tail are the same bytes;
    /// - a suffix of 32, 100 or 170 rows on Leo's path against the same on the forced native
    ///   path: layer 0's slots byte-equal (written before its MoE), layer 1's (after one MoE) within 1e-3 rel L2,
    ///   layer 2's within 0.1, every slot finite and the caches different (the forced path ran). Past layer 2 this
    ///   random-weight model's routers flip on the smallest change and the drift is chaotic (the next decode step's
    ///   logits differ by about 0.5 rel L2, reported only); the real weights' gate is the bench's paired comparison.
    #[test]
    fn continue_short_suffix_within_rounding() {
        use crate::prefill::{Forced, MoePath, run_in, with_forced};
        let _gpu = leo_mlx::test::gpu_lock();
        let m = plain();
        let comm = leo_tp::Identity::new(1, 2);
        let (prefix, chunk) = (512, 256);
        for rows in [chunk, crate::prefill::CHUNK] {
            assert_eq!(MoePath::of(rows as i32), MoePath::Nax, "{rows}-row chunk");
        }
        let tokens = token_ids(prefix + 170, 21, m.cfg.vocab());
        let capture = |n: usize| {
            let mut c = m.new_cache();
            let blocks = run_in(&m, &tokens[..n], &mut c, &comm, false, true, chunk)
                .unwrap()
                .blocks;
            (c, blocks)
        };
        let (prefix_cache, blocks) = capture(prefix);
        let (tail_cache, with_tail) = capture(prefix + 170);
        assert_eq!(blocks.len(), 2);
        assert_eq!(with_tail.len(), 2, "the tail is not captured");
        for (a, b) in blocks.iter().zip(&with_tail) {
            assert_eq!(
                prefix_cache.read_block_bytes(a.start, a.end).unwrap(),
                tail_cache.read_block_bytes(b.start, b.end).unwrap(),
                "block at {}",
                a.end
            );
        }
        let next = token_ids(1, 22, m.cfg.vocab())[0];
        for n in [32, 100, 170] {
            assert_eq!(MoePath::of(n as i32), MoePath::Nax);
            let suffix = &tokens[prefix..prefix + n];
            let run = |forced: Option<Forced>| {
                // Start with cold SWA to isolate short-chunk MoE rounding from bounded replay.
                let mut c = prefix_cache.clone();
                with_forced(forced, || {
                    run_in(&m, suffix, &mut c, &comm, false, false, chunk)
                })
                .unwrap();
                let logits = m.decode(next, &mut c.clone(), &comm).unwrap().0;
                let logits = ops::astype(&logits, Dtype::F32)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap();
                (c, logits)
            };
            let (own, own_logits) = run(None);
            let (native, native_logits) = run(Some(Forced::Path(MoePath::Native)));
            let report = own.compare(&native);
            let logits = crate::kernels::attn::tests::rel_l2(&own_logits, &native_logits);
            println!(
                "prefix + {n}-row suffix, own vs native: logits rel L2 {logits:.3e}; {report}"
            );
            for s in &report.slots {
                let at = format!("{n} rows: layer {} slot {}", s.layer, s.slot);
                assert!(s.shape_equal && s.int_equal != Some(false), "{at}: {s:?}");
                assert!(s.rel_l2.is_finite(), "{at}: {s:?}");
                // measured 2026-12-06: layer 1 rel L2 <= 3.2e-5, layer 2 <= 2.7e-2, logits 0.48 to 0.60
                match s.layer {
                    0 => assert!(s.passes(EXACT), "{at}: {s:?}"),
                    1 => assert!(s.rel_l2 <= 1e-3, "{at}: {s:?}"),
                    2 => assert!(s.rel_l2 <= 0.1, "{at}: {s:?}"),
                    _ => {}
                }
            }
            assert_ne!(
                own.digest(),
                native.digest(),
                "{n} rows: the native path was not taken"
            );
            assert!(logits.is_finite());
        }
    }

    // ---- replaced rows (`RowSpan`): rows the caller gives in place of some positions' embedding rows ----

    use crate::dspark::verify::tests::{assert_bits, assert_cache_eq};
    use crate::prefill::with_route_dump;
    use crate::prefill::{run_in, run_spans_in};
    use crate::test_models::{BiasVl, with_bias_vl};
    use crate::{BlockRange, BlockState, Prefilled};
    use half::bf16;

    /// The embedding rows of `ids`, bf16 [n, dim].
    fn embed_rows(m: &Model, ids: &[u32]) -> Array {
        let ids: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
        ops::take(&m.embed, &Array::from_slice(&ids, &[ids.len() as i32]), 0).unwrap()
    }

    /// A bf16 array's bits, row-major.
    fn bits(a: &Array) -> Vec<u16> {
        ops::contiguous(a)
            .unwrap()
            .to_vec::<bf16>()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect()
    }

    /// Pseudo-random bf16 rows [n, dim] of `seed`, small values.
    fn noise_rows(n: usize, dim: usize, seed: u64) -> Array {
        let v: Vec<f32> = token_ids(n * dim, seed, 2001)
            .iter()
            .map(|&x| (x as f32 - 1000.0) / 4000.0)
            .collect();
        ops::astype(&Array::from_slice(&v, &[n as i32, dim as i32]), Dtype::BF16).unwrap()
    }

    /// Spans at `ranges` whose rows are the embedding rows of `other`'s ids there.
    fn spans_of(m: &Model, other: &[u32], ranges: &[(usize, usize)]) -> Vec<RowSpan> {
        ranges
            .iter()
            .map(|&(a, b)| RowSpan {
                start: a,
                rows: embed_rows(m, &other[a..b]),
            })
            .collect()
    }

    /// The decoder input rows of `tokens` with `spans`' rows in their place, built on the host: bf16 bits
    /// [len · dim].
    fn host_rows(m: &Model, tokens: &[u32], spans: &[RowSpan]) -> Vec<u16> {
        let dim = m.cfg.dim();
        let mut rows = bits(&embed_rows(m, tokens));
        for s in spans {
            rows[s.start * dim..s.end() * dim].copy_from_slice(&bits(&s.rows));
        }
        rows
    }

    /// Which of the first `len` positions `spans` replace, built on the host.
    fn host_mask(len: usize, spans: &[RowSpan]) -> Vec<bool> {
        let mut mask = vec![false; len];
        for s in spans {
            mask[s.start..s.end()].fill(true);
        }
        mask
    }

    /// `rows` (bf16 bits [n · dim]) in every one of `hc` streams: bf16 [1, n, hc, dim].
    fn streams(rows: &[u16], dim: usize, hc: usize) -> Array {
        let n = rows.len() / dim;
        let v: Vec<bf16> = rows
            .chunks(dim)
            .flat_map(|r| std::iter::repeat_n(r, hc).flatten())
            .map(|&b| bf16::from_bits(b))
            .collect();
        Array::from_slice(&v, &[1, n as i32, hc as i32, dim as i32])
    }

    /// Slots 1-5 (window, kv, index_k, pend_kv, pend_gate) of layer `l` bit for bit.
    fn assert_layer_slots(what: &str, l: usize, got: &Cache, want: &Cache) {
        let (g, w) = (got.layers[l].slots(), want.layers[l].slots());
        for s in 1..=5 {
            assert_bits(&format!("{what}: layer {l} slot {s}"), &g[s], &w[s]);
        }
    }

    /// Whether some slot 1-5 of layer `l` differs between the caches.
    fn layer_differs(l: usize, a: &Cache, b: &Cache) -> bool {
        let (x, y) = (a.layers[l].slots(), b.layers[l].slots());
        (1..=5).any(|s| x[s].shape() != y[s].shape() || raw(&x[s]) != raw(&y[s]))
    }

    /// A prefill of `tokens` with `spans` on a new cache in `size`-row chunks (`run_spans_in`).
    fn spans_prefill(m: &Model, tokens: &[u32], spans: &[RowSpan], size: usize) -> Cache {
        let mut c = m.new_cache();
        run_spans_in(
            m,
            tokens,
            spans,
            &mut c,
            &leo_tp::Identity::new(1, 2),
            false,
            false,
            size,
        )
        .unwrap();
        c
    }

    fn assert_taps_eq(what: &str, got: &[(i64, Array)], want: &[(i64, Array)]) {
        assert_eq!(got.len(), want.len(), "{what}: tapped chunks");
        for ((gp, g), (wp, w)) in got.iter().zip(want) {
            assert_eq!(gp, wp, "{what}: tap position");
            assert_bits(what, g, w);
        }
    }

    /// The chunk inputs against a reference built on the host: with spans inside a chunk, across a chunk boundary,
    /// adjacent, and ending at the last row, each chunk's residual (all hc streams) is the embedding rows with the
    /// spans' rows written over theirs, its pre-norm coefficient the text chunk's, and its image mask the spans'
    /// positions. Spans of the tokens' own embedding rows give the text chunk's residual.
    #[test]
    fn span_rows_replace_chunk_inputs() {
        let _gpu = leo_mlx::test::gpu_lock();
        let m = plain();
        let (dim, hc, size) = (m.cfg.dim(), m.cfg.hc_mult(), 256);
        let tokens = token_ids(600, 11, m.cfg.vocab());
        let spans: Vec<RowSpan> = [(10, 15), (250, 262), (300, 304), (304, 307), (590, 600)]
            .iter()
            .enumerate()
            .map(|(i, &(a, b))| RowSpan {
                start: a,
                rows: noise_rows(b - a, dim, 100 + i as u64),
            })
            .collect();
        row_spans::check(&spans, dim, 0, tokens.len()).unwrap();
        let own: Vec<RowSpan> = spans
            .iter()
            .map(|s| RowSpan {
                start: s.start,
                rows: embed_rows(&m, &tokens[s.start..s.end()]),
            })
            .collect();
        let want = host_rows(&m, &tokens, &spans);
        let mask = host_mask(tokens.len(), &spans);
        let mut history: Option<Vec<i64>> = None;
        for (i, c) in tokens.chunks(size).enumerate() {
            let (lo, hi) = (i * size, i * size + c.len());
            let new = |spans: &[RowSpan]| {
                let local = RowSpan::clip(spans, lo, hi).unwrap();
                Chunk::new(&m, c, lo as i32, history.as_deref(), &local, None).unwrap()
            };
            let (text, ch) = (new(&[]), new(&spans));
            let at = format!("chunk {i}");
            assert_bits(
                &format!("{at}: h"),
                &ch.h,
                &streams(&want[lo * dim..hi * dim], dim, hc),
            );
            assert_bits(&format!("{at}: pre"), &ch.pre, &text.pre);
            assert!(text.image.is_none(), "{at}: a text chunk has no mask");
            let image = ch.image.as_ref().map(|a| a.to_vec::<bool>().unwrap());
            assert_eq!(image.as_deref(), Some(&mask[lo..hi]), "{at}: image mask");
            assert_bits(&format!("{at}: own rows"), &new(&own).h, &text.h);
            history = Some(ch.history.clone());
        }
    }

    /// No spans is the text prefill: `prefill_spans` with an empty list against `prefill`, `prefill_taps` and
    /// `prefill_capture`, and `prefill_replay_spans` against `prefill_replay`: the same cache, taps and blocks.
    #[test]
    fn no_spans_is_the_text_prefill() {
        let _gpu = leo_mlx::test::gpu_lock();
        let m = plain();
        let comm = leo_tp::Identity::new(1, 2);
        let tokens = token_ids(300, 12, m.cfg.vocab());
        let with = |f: &dyn Fn(&mut Cache) -> Prefilled| {
            let mut c = m.new_cache();
            let p = f(&mut c);
            (c, p)
        };
        let (want, _) = with(&|c| {
            m.prefill(&tokens, c, &comm).unwrap();
            Prefilled::default()
        });
        let (got, p) = with(&|c| {
            m.prefill_spans(&tokens, &[], c, &comm, false, false)
                .unwrap()
        });
        assert_cache_eq("prefill", &got, &want);
        assert!(p.taps.is_empty() && p.blocks.is_empty());
        let (want, w) = with(&|c| Prefilled {
            taps: m.prefill_taps(&tokens, c, &comm).unwrap(),
            blocks: Vec::new(),
        });
        let (got, p) = with(&|c| {
            m.prefill_spans(&tokens, &[], c, &comm, true, false)
                .unwrap()
        });
        assert_cache_eq("prefill_taps", &got, &want);
        assert!(!w.taps.is_empty());
        assert_taps_eq("prefill_taps", &p.taps, &w.taps);
        let (want, w) = with(&|c| m.prefill_capture(&tokens, c, &comm, true).unwrap());
        let (got, p) = with(&|c| m.prefill_spans(&tokens, &[], c, &comm, true, true).unwrap());
        assert_cache_eq("prefill_capture", &got, &want);
        assert_taps_eq("prefill_capture", &p.taps, &w.taps);
        assert_eq!(p.blocks, w.blocks);

        // a restored prefix of 256 positions, replayed with a 44-token suffix
        let mut c = m.new_cache();
        let blocks = run_in(&m, &tokens[..256], &mut c, &comm, false, true, 256)
            .unwrap()
            .blocks;
        let states: Vec<BlockState> = blocks
            .iter()
            .map(|b| {
                let bytes = c.read_block_bytes(b.start, b.end).unwrap();
                BlockState::from_bytes(&m.cfg, b.start, b.end, &bytes).unwrap()
            })
            .collect();
        let restored = Cache::from_blocks(&m.cfg, &states).unwrap();
        let replay = |f: &dyn Fn(&mut Cache) -> Prefilled| {
            let mut c = restored.clone();
            let p = f(&mut c);
            (c, p)
        };
        let (want, w) = replay(&|c| m.prefill_replay(&tokens, c, &comm, true, true).unwrap());
        let (got, p) = replay(&|c| {
            m.prefill_replay_spans(&tokens, &[], c, &comm, true, true)
                .unwrap()
        });
        assert_cache_eq("prefill_replay", &got, &want);
        assert!(!w.taps.is_empty());
        assert_taps_eq("prefill_replay", &p.taps, &w.taps);
        assert_eq!(p.blocks, w.blocks);
    }

    /// Malformed spans are refused before anything runs: the cache keeps its bytes and position and the Engram
    /// stager holds no job, for `prefill_spans` and `prefill_replay_spans`. So are well-formed spans on weights
    /// without `ffn.gate.bias_vl`, where a call without spans still prefills. With it, a good call runs afterwards.
    #[test]
    fn bad_spans_leave_the_cache_untouched() {
        let _gpu = leo_mlx::test::gpu_lock();
        let mut g = plain();
        let m: &Model = &g;
        assert!(m.layers.iter().all(|l| l.ffn.gate_bias_vl.is_none()));
        let comm = leo_tp::Identity::new(1, 2);
        let dim = m.cfg.dim();
        let eng = &m.prefill.engram;
        let tokens = token_ids(400, 13, m.cfg.vocab());
        let mut c = m.new_cache();
        let blocks = run_in(m, &tokens[..256], &mut c, &comm, false, true, 256)
            .unwrap()
            .blocks;
        let span = |start: usize, n: usize| RowSpan {
            start,
            rows: noise_rows(n, dim, start as u64),
        };
        let f32_rows = RowSpan {
            start: 300,
            rows: ops::astype(&noise_rows(4, dim, 1), Dtype::F32).unwrap(),
        };
        let wide = RowSpan {
            start: 300,
            rows: noise_rows(4, dim + 1, 1),
        };
        let at = |c: &Cache| crate::decode::position(c).unwrap();
        let check = |c: &mut Cache, run: &dyn Fn(&mut Cache) -> Result<Prefilled>, frag: &str| {
            let (digest, position) = (c.digest(), at(c));
            let e = run(c).err().unwrap_or_else(|| panic!("accepted: {frag}"));
            let msg = format!("{e:#}");
            assert!(msg.contains(frag), "{msg:?} lacks {frag:?}");
            assert_eq!(c.digest(), digest, "{frag}: the cache changed");
            assert_eq!(at(c), position, "{frag}: the position moved");
            assert_eq!(eng.stager().untaken(), 0, "{frag}: staged reads");
        };
        let suffix = &tokens[256..];
        for (spans, frag) in [
            (
                vec![span(0, 4)],
                "span 0 [0, 4) outside this prefill's positions [256, 400)",
            ),
            (
                vec![span(260, 4), f32_rows.clone()],
                "span 1 at 300: rows are F32",
            ),
            (vec![span(390, 20)], "span 0 [390, 410) outside"),
            (
                vec![span(300, 4), span(302, 4)],
                "span 1 at 302 starts before span 0",
            ),
        ] {
            check(
                &mut c,
                &|c| m.prefill_spans(suffix, &spans, c, &comm, true, false),
                frag,
            );
        }
        let states: Vec<BlockState> = blocks
            .iter()
            .map(|b| {
                let bytes = c.read_block_bytes(b.start, b.end).unwrap();
                BlockState::from_bytes(&m.cfg, b.start, b.end, &bytes).unwrap()
            })
            .collect();
        let mut r = Cache::from_blocks(&m.cfg, &states).unwrap();
        for (spans, frag) in [
            (
                vec![span(390, 20)],
                "span 0 [390, 410) outside this prefill's positions [0, 400)",
            ),
            (vec![wide.clone()], "span 0 at 300: rows [4, "),
        ] {
            check(
                &mut r,
                &|c| m.prefill_replay_spans(&tokens, &spans, c, &comm, true, false),
                frag,
            );
        }
        // weights without gate.bias_vl: spans are refused, a call without spans still prefills
        let vl = "ffn.gate.bias_vl";
        check(
            &mut c,
            &|c| m.prefill_spans(suffix, &[span(300, 4)], c, &comm, true, false),
            vl,
        );
        check(
            &mut r,
            &|c| m.prefill_replay_spans(&tokens, &[span(300, 4)], c, &comm, true, false),
            vl,
        );
        let mut text = c.clone();
        m.prefill_spans(suffix, &[], &mut text, &comm, false, false)
            .unwrap();
        assert_eq!(at(&text), 400);
        let m = with_bias_vl(&mut g, &BiasVl::Same);
        // good calls still run on the same caches
        m.prefill_spans(suffix, &[span(300, 4)], &mut c, &comm, false, false)
            .unwrap();
        assert_eq!(at(&c), 400);
        m.prefill_replay_spans(&tokens, &[span(300, 4)], &mut r, &comm, false, false)
            .unwrap();
        assert_eq!(at(&r), 400);
    }

    /// The rows reach layer 0 as they are: spans (two in the last window, one of them across a chunk boundary) of
    /// other tokens' embedding rows leave layer 0's attention slots byte-equal to the text prefill of a prompt
    /// holding those other tokens there (layer 0 runs before the first Engram layer), and different from the text
    /// prefill of the placeholder ids (layer 0 keeps only its window: the spans in it show).
    #[test]
    fn span_rows_reach_layer_0() {
        let _gpu = leo_mlx::test::gpu_lock();
        let mut g = plain();
        let m = with_bias_vl(&mut g, &BiasVl::Same);
        assert!(m.cfg.engram_layers().iter().all(|&l| l > 0));
        let vocab = m.cfg.vocab();
        let (t, u) = (token_ids(600, 14, vocab), token_ids(600, 15, vocab));
        let ranges = [(100, 120), (505, 520), (560, 570)];
        let spans = spans_of(&m, &u, &ranges);
        let mut as_ids = t.clone();
        for &(a, b) in &ranges {
            as_ids[a..b].copy_from_slice(&u[a..b]);
        }
        assert!(
            600 - m.cfg.window() <= 505,
            "the spans lie in layer 0's window"
        );
        let got = spans_prefill(&m, &t, &spans, 128);
        let other = spans_prefill(&m, &as_ids, &[], 128);
        let text = spans_prefill(&m, &t, &[], 128);
        assert_layer_slots("spans vs the text of their ids", 0, &got, &other);
        assert!(layer_differs(0, &got, &text), "the rows changed layer 0");
        assert_ne!(got.digest(), text.digest());
    }

    /// Spans of the tokens' own embedding rows: layer 0's attention slots equal the text prefill's; layer 0's Engram
    /// history holds -1 where a span lies in the last positions, the text ids elsewhere; and from the first Engram
    /// layer on the cache differs (the masked hash and the zero gate took effect).
    #[test]
    fn spans_of_embedding_rows_match_text() {
        let _gpu = leo_mlx::test::gpu_lock();
        let mut g = plain();
        let m = with_bias_vl(&mut g, &BiasVl::Same);
        let n = 600;
        let t = token_ids(n, 16, m.cfg.vocab());
        let spans = spans_of(&m, &t, &[(100, 120), (250, 262), (598, 600)]);
        let mask = host_mask(n, &spans);
        let got = spans_prefill(&m, &t, &spans, 256);
        let text = spans_prefill(&m, &t, &[], 256);
        assert_layer_slots("own embedding rows", 0, &got, &text);
        let history = got.layers[0].history.to_vec::<i64>().unwrap();
        let text_history = text.layers[0].history.to_vec::<i64>().unwrap();
        let depth = text_history.len();
        assert!(depth > 2 && text_history.iter().all(|&v| v >= 0));
        for (k, p) in (n - depth..n).enumerate() {
            let want = if mask[p] { -1 } else { text_history[k] };
            assert_eq!(history[k], want, "history at position {p}");
        }
        let first = m.cfg.engram_layers()[0];
        assert!(
            layer_differs(first, &got, &text),
            "the mask took effect at layer {first}"
        );
    }

    /// Same schedules, taps and capture as the long test, with a crossing span and a
    /// tensor-unit tail. Split the two independent routing policies across tests.
    #[test]
    fn spans_match_manual_chunks() {
        replay_spans(128, 96, &[(40, 50), (90, 102)], &[BiasVl::Same]);
    }

    #[test]
    fn forced_spans_match_manual_chunks() {
        replay_spans(
            128,
            96,
            &[(40, 50), (90, 102)],
            &[BiasVl::Forced(FORCED.to_vec())],
        );
    }

    /// Full depth against a reference built by hand: per chunk the text chunk with its residual set to the rows built
    /// on the host and, where it holds spans, its Engram ids, history and image mask set from the masked hash, every
    /// half run in order and evaluated. `run_spans_in`, and `run_order` in the schedule's and the sequential order,
    /// with taps on and off, leave its cache; the taps (a tapped chunk holds a span) are bit-equal; capture on and off
    /// leave the same cache, the blocks the full chunks. With `bias_vl` as `gate.bias` (image rows route as text) and
    /// with one that forces the image rows' experts (the reference's image mask routes them the same way).
    #[test]
    #[ignore = "check-long: manual span replay on the 600-token grid"]
    fn spans_match_manual_chunks_long() {
        replay_spans(
            600,
            256,
            &[(40, 50), (250, 262), (500, 530)],
            &[BiasVl::Same, BiasVl::Forced(FORCED.to_vec())],
        );
    }

    fn replay_spans(n: usize, size: usize, ranges: &[(usize, usize)], biases: &[BiasVl]) {
        let _gpu = leo_mlx::test::gpu_lock();
        let mut g = plain();
        for kind in biases {
            let m = with_bias_vl(&mut g, kind);
            spans_match_manual_chunks_with(&m, n, size, ranges);
        }
    }

    /// Top-k experts of the reduced model (16 experts, top-6) that [`BiasVl::Forced`] gives the image rows.
    const FORCED: [u32; 6] = [1, 4, 6, 9, 13, 15];

    fn spans_match_manual_chunks_with(m: &Model, n: usize, size: usize, ranges: &[(usize, usize)]) {
        let comm = leo_tp::Identity::new(1, 2);

        let (layers, dim, hc) = (m.cfg.n_layers(), m.cfg.dim(), m.cfg.hc_mult());
        let vocab = m.cfg.vocab();
        let (t, u) = (token_ids(n, 17, vocab), token_ids(n, 18, vocab));
        let spans = spans_of(m, &u, ranges);
        let rows = host_rows(m, &t, &spans);
        let mask = host_mask(n, &spans);
        let chunks: Vec<&[u32]> = t.chunks(size).collect();
        let k = chunks.len();
        let tap_from = n - m.cfg.window();
        let last = 2 * layers - 1;
        let manual = |taps: bool| {
            let mut c = m.new_cache();
            let mut history: Option<Vec<i64>> = None;
            let mut tapped = Vec::new();
            for (i, tok) in chunks.iter().enumerate() {
                let (lo, hi) = (i * size, i * size + tok.len());
                let mut ch = Chunk::new(m, tok, lo as i32, history.as_deref(), &[], None).unwrap();
                ch.h = streams(&rows[lo * dim..hi * dim], dim, hc);
                let mk = &mask[lo..hi];
                if mk.contains(&true) {
                    let (ids, h) = m
                        .prefill
                        .engram
                        .hash_masked(tok, history.as_deref(), Some(mk))
                        .unwrap();
                    (ch.ids, ch.history) = (ids, h);
                    ch.image = Some(Array::from_slice(mk, &[1, tok.len() as i32, 1]));
                }
                if taps && hi > tap_from {
                    ch.tap();
                }
                for j in 0..=last {
                    let out = ch.half(m, j, &mut c, &comm, j == last).unwrap();
                    eval(&[&out]).unwrap();
                }
                tapped.extend(ch.take_taps(m).unwrap());
                history = Some(ch.history.clone());
            }
            let slots: Vec<Array> = c.layers.iter().flat_map(|l| l.slots()).collect();
            eval(&slots.iter().collect::<Vec<_>>()).unwrap();
            (c, tapped)
        };
        let (want, want_taps) = manual(true);
        assert!(
            want_taps.iter().any(|(s, a)| {
                let lo = *s as usize;
                mask[lo..lo + a.shape()[1] as usize].contains(&true)
            }),
            "a tapped chunk holds a span"
        );
        let (untapped, none) = manual(false);
        assert!(none.is_empty());
        assert_cache_eq("manual: taps on vs off", &untapped, &want);
        assert_ne!(
            want.digest(),
            spans_prefill(m, &t, &[], size).digest(),
            "the spans changed the cache"
        );
        for (name, order) in [
            ("schedule", schedule(k, layers, LAG)),
            ("sequential", sequential(k, layers)),
        ] {
            for taps in [true, false] {
                let what = format!("run_order {name}, taps {taps}");
                let mut c = m.new_cache();
                let got = run_order(
                    m, &chunks, &spans, &mut c, &comm, &order, taps, None, None, None,
                )
                .unwrap();
                assert_cache_eq(&what, &c, &want);
                if taps {
                    assert_taps_eq(&what, &got, &want_taps);
                } else {
                    assert!(got.is_empty(), "{what}");
                }
            }
        }
        for capture in [false, true] {
            let what = format!("run_spans_in, capture {capture}");
            let mut c = m.new_cache();
            let out = run_spans_in(m, &t, &spans, &mut c, &comm, true, capture, size).unwrap();
            assert_cache_eq(&what, &c, &want);
            assert_taps_eq(&what, &out.taps, &want_taps);
            let blocks: Vec<BlockRange> = (0..n / size)
                .filter(|_| capture)
                .map(|i| BlockRange {
                    start: i * size,
                    end: (i + 1) * size,
                })
                .collect();
            assert_eq!(out.blocks, blocks, "{what}");
        }
    }

    /// Image rows select their experts by `gate.bias_vl` in every chunk and layer, on every MoE path a chunk of
    /// spans takes: chunks of 7 (grouped), 20 (unsorted) and 256 and 44 rows (tensor unit), with spans inside a chunk,
    /// adjacent spans, spans covering whole chunks, and one ending at the last row. With a `bias_vl` that forces six
    /// experts, the routes of every MoE call (the k-th call of layer i is chunk k) give every image row exactly those
    /// six; layer 0's text rows route as with `bias_vl` = `gate.bias` (its MoE input does not depend on the image
    /// rows' routes); and the cache differs from that run's.
    #[test]
    #[ignore = "check-long: original 7-, 20- and 256-row chunk grids for image routing"]
    fn image_rows_route_by_bias_vl_across_chunks_long() {
        image_routes(
            &[(7, 70), (20, 100), (256, 300)],
            &[(3, 12), (40, 60), (60, 64), (250, 262), (270, 300)],
        );
    }

    /// Grouped, unsorted and tensor-unit chunks with crossing, adjacent, whole-chunk
    /// and final-row spans. The long test uses the full grids.
    #[test]
    fn image_rows_route_by_bias_vl_across_chunks() {
        image_routes(
            &[(7, 21), (20, 40), (64, 100)],
            &[(3, 12), (12, 21), (21, 40), (60, 70), (90, 100)],
        );
    }

    fn image_routes(grids: &[(usize, usize)], all: &[(usize, usize)]) {
        let _gpu = leo_mlx::test::gpu_lock();
        let mut g = plain();

        for &(size, n) in grids {
            let t = token_ids(n, 19, g.cfg.vocab());
            let u = token_ids(n, 20, g.cfg.vocab());
            let ranges: Vec<_> = all.iter().copied().filter(|&(_, b)| b <= n).collect();
            let run = |m: &Model| {
                let spans = spans_of(m, &u, &ranges);
                let (c, calls) = with_route_dump(|| spans_prefill(m, &t, &spans, size));
                // per layer, its calls' ids in chunk order, rows concatenated: [n][topk] per layer
                let mut ids = vec![Vec::<Vec<u32>>::new(); m.cfg.n_layers()];
                for call in &calls {
                    let i = m
                        .stages
                        .ffn_w
                        .iter()
                        .position(|w| std::ptr::eq(w, call.weights))
                        .expect("a call on one of the model's layers");
                    let k = call.idx.shape()[2] as usize;
                    let v = call.idx.to_vec::<u32>().unwrap();
                    ids[i].extend(v.chunks(k).map(<[u32]>::to_vec));
                }
                (c, ids, host_mask(n, &spans))
            };
            let what = format!("{size}-row chunks");
            let (same, same_ids, mask) = run(&with_bias_vl(&mut g, &BiasVl::Same));
            let (forced, ids, _) = run(&with_bias_vl(&mut g, &BiasVl::Forced(FORCED.to_vec())));
            assert!(mask.contains(&true) && mask.contains(&false));
            for (i, layer) in ids.iter().enumerate() {
                assert_eq!(layer.len(), n, "{what}: layer {i}'s routed rows");
                for (p, row) in layer.iter().enumerate() {
                    if mask[p] {
                        let mut s = row.clone();
                        s.sort_unstable();
                        assert_eq!(s, FORCED, "{what}: layer {i}, image row {p}");
                    } else if i == 0 {
                        assert_eq!(row, &same_ids[0][p], "{what}: layer 0, text row {p}");
                    }
                }
            }
            assert!(
                (0..n).any(|p| {
                    let mut s = same_ids[0][p].clone();
                    s.sort_unstable();
                    mask[p] && s != FORCED
                }),
                "{what}: the image rows' own routes already were the forced experts"
            );
            assert_ne!(forced.digest(), same.digest(), "{what}: the cache");
        }
    }
}
