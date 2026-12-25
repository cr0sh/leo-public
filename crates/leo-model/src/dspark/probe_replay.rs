//! For the probes: the next verify and draft of a live request, or of one batched call's requests, the serving steps on a
//! copy of their state (`decode-ops`, `batch-ops`); and cycles whose depths and widths are given, with their committed
//! rows kept (`spec-policy`).

use super::*;
use leo_mlx::tap;

/// The committed rows of one verify cycle ([`Cycle::keep_rows`]).
#[derive(Clone)]
pub(crate) struct KeptRows {
    /// The position of the first row: the cycle's anchor.
    pub at: i64,
    /// The rows committed, m + 1 (m after the clamps); row r's p is the next token's at position `at + r + 1`.
    pub committed: usize,
    /// f32 [R, V]: the p of every verify row.
    pub probs: Array,
    /// bf16 [1, n, 3 · dim], n ≥ `committed`: the taps from position `at` on, as the draft projected them into its
    /// rings (all R rows of an adopted prepared block, else the committed ones: a projection rounds by its row count).
    pub taps: Array,
}

/// A forced cycle's outcome; its record is the last of [`Cycle::records`].
pub struct ForcedCycle {
    pub emitted: Emitted,
    /// The confidences of all the block's drafts, verified or not; empty at depth 1.
    pub conf: Vec<f32>,
    /// The confidence head's logits of all the block's drafts; empty unless it was drafted with the head.
    pub head: Vec<f32>,
}

#[derive(Clone)]
pub(crate) struct ProbeInputs {
    /// The request after `begin`: its depth is the next block's.
    cycle: Cycle,
    pending: Pending,
}

impl Cycle {
    /// Keeps the committed rows of every verify cycle from now on, for [`Cycle::take_rows`].
    pub(crate) fn keep_rows(&mut self) -> Result<()> {
        ensure!(
            self.sampling.params().is_some(),
            "only a sampled request's verify has distributions to keep"
        );
        self.rows.get_or_insert_with(Vec::new);
        Ok(())
    }

    pub(crate) fn rings(&self) -> &Rings {
        &self.rings
    }

    /// The rows kept since the last call, in order.
    pub(crate) fn take_rows(&mut self) -> Vec<KeptRows> {
        self.rows.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// The next cycle verifies `drafts` instead of its block's.
    #[cfg(test)]
    pub(crate) fn probe_drafts(&mut self, drafts: Vec<u32>) {
        self.test.drafts.push_back(drafts);
    }

    /// The draft block the next cycle verifies.
    #[cfg(test)]
    pub(crate) fn probe_block(&self) -> Option<&DraftBlock> {
        match &self.next {
            Proposal::Block(b) => Some(b),
            _ => None,
        }
    }

    /// [`Cycle::step`] with the next depth, the width and the read decided by `forced` instead of the policy.
    /// With `head`, a next block of depth ≥ 2 also gets the confidence head's logits, read with its confidences.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forced_step(
        &mut self,
        m: &Model,
        d: &Draft,
        cache: &mut Cache,
        lim: &Limits,
        forced: Forced,
        head: bool,
        comm: &dyn Collective,
    ) -> Result<ForcedCycle> {
        self.ready(lim)?;
        let (conf, logits) = match (&self.first, &self.next) {
            (None, Proposal::Block(b)) => (b.conf.clone(), b.head.clone()),
            _ => bail!("a forced cycle verifies a draft block, after the activation"),
        };
        self.head = head && forced.next_depth > 1;
        let out = self.verify_cycle(m, d, cache, lim, Some(forced), comm)?;
        let emitted = self.commit(out);
        if let Some(r) = self.rows.as_ref().and_then(|r| r.last()) {
            // most are computed already; what is not must not keep the cycle's graph alive
            async_eval(&[&r.probs, &r.taps])?;
        }
        // computed since the verify read the drafts
        let read = |a: Option<Array>| -> Result<Vec<f32>> {
            Ok(a.map(|a| a.to_vec::<f32>())
                .transpose()?
                .unwrap_or_default())
        };
        Ok(ForcedCycle {
            emitted,
            conf: read(conf)?,
            head: read(logits)?,
        })
    }

    /// The next verify's inputs in a call of `streams` streams; the request and its random stream do not advance.
    pub(crate) fn probe_inputs(
        &self,
        m: &Model,
        cache: &Cache,
        streams: usize,
    ) -> Result<ProbeInputs> {
        ensure!(
            self.first.is_none() && !self.ended,
            "the request has no next verify"
        );
        let mut cycle = self.clone();
        let pending = cycle.begin(m, cache, streams, None)?;
        Ok(ProbeInputs { cycle, pending })
    }
}

impl ProbeInputs {
    pub(crate) fn depth(&self) -> usize {
        self.pending.block_depth
    }

    pub(crate) fn rows(&self) -> usize {
        self.pending.k() + 1
    }

    pub(crate) fn draft_rows(&self) -> usize {
        self.cycle.depth
    }

    pub(crate) fn ids(&self) -> Result<Vec<u32>> {
        let mut ids = self.cycle.next_main.to_vec::<u32>()?;
        ids.extend(self.pending.proposed.drafts.to_vec::<u32>()?);
        Ok(ids)
    }

    /// The verify as [`Cycle::step`] builds and submits it, but for the ring keys that step makes beside the gather: they are
    /// [`ProbeInputs::draft`]'s here. What no kernel consumes is offered to the tap first.
    pub(crate) fn verify(
        &self,
        m: &Model,
        cache: &mut Cache,
        comm: &dyn Collective,
    ) -> Result<ProbeVerify> {
        let layers = m.cfg.n_layers();
        tap::layer(layers + 1); // the prologue, before layer 0
        let (mut out, stash) = self.cycle.verify(m, None, &self.pending, cache, comm)?;
        cache_roots(cache)?;
        tap::layer(layers);
        head_roots(&mut out)?;
        let q = self.cycle.queue(self.pending.clone(), out, stash)?;
        async_eval(&[&q.out.packet, &q.lps])?;
        async_eval(&index_key_views(m, cache))?;
        Ok(ProbeVerify(q))
    }

    /// The draft prepared after `verify`, queued.
    pub(crate) fn draft(
        &self,
        d: &Draft,
        verify: &ProbeVerify,
        comm: &dyn Collective,
    ) -> Result<Vec<Array>> {
        let (c, q) = (&self.cycle, &verify.0);
        ensure!(!q.p.proposed.copy, "a context copy has no prepared draft");
        let mut block = d
            .prepare_with(
                &c.rings,
                &q.out.taps,
                &q.out.accepted,
                &q.out.anchor,
                c.depth,
                &c.biases,
                c.next_pick(d, q.p.draft_uniforms(), q.p.rules[1]),
                comm,
            )?
            .ok_or_else(|| anyhow!("the cycle has no prepared draft"))?;
        c.confide(d, &mut block, &q.out.anchor, q.p.rules[1])?;
        let mut arrays: Vec<Array> = block.arrays().into_iter().cloned().collect();
        for (i, a) in arrays.iter_mut().enumerate() {
            tap::root(&format!("draft-output-{i}"), a)?;
        }
        async_eval(&arrays.iter().collect::<Vec<_>>())?;
        Ok(arrays)
    }
}

/// The cache slots a verify leaves lazy.
fn cache_roots(cache: &mut Cache) -> Result<()> {
    tap::root("history", &mut cache.layers[0].history)?;
    for (l, c) in cache.layers.iter_mut().enumerate() {
        tap::layer(l);
        tap::root("window", &mut c.window)?;
        tap::root("pending-kv", &mut c.pend_kv)?;
        tap::root("pending-gate", &mut c.pend_gate)?;
    }
    Ok(())
}

fn head_roots(out: &mut VerifyOut) -> Result<()> {
    tap::root("taps", &mut out.taps)?;
    tap::root("accepted", &mut out.accepted)?;
    tap::root("anchor", &mut out.anchor)?;
    tap::root("packet", &mut out.packet)?;
    if let Some(lps) = &mut out.lps {
        tap::root("logprobs", lps)?;
    }
    Ok(())
}

/// The requests of one batched call, each after `begin`; what [`Cycle::step_batch`] then builds, for any trim.
#[derive(Clone)]
pub(crate) struct ProbeBatch(pub(crate) Vec<ProbeInputs>);

impl ProbeBatch {
    /// The streams that `Draft::prepare_batch` gives no block.
    pub(crate) fn unprepared(&self, window: usize) -> usize {
        let full = |r: &Rings| {
            let keys = r.keys().iter();
            let mut rows = keys.map(|k| k.as_ref().map_or(0, |k| k.shape()[2] as usize));
            r.offset() >= window as i64 && rows.all(|n| n == window)
        };
        let lacks = |s: &&ProbeInputs| s.pending.proposed.copy || !full(&s.cycle.rings);
        self.0.iter().filter(lacks).count()
    }

    /// The rows each stream keeps when the call may verify `cap` (production: 32).
    pub(crate) fn widths_within(&self, cap: usize) -> Vec<usize> {
        let ks: Vec<_> = self.0.iter().map(|s| s.pending.k()).collect();
        widths_within(&ks, cap).iter().map(|k| k + 1).collect()
    }

    /// The same call with stream i verifying only its first `widths[i]` rows.
    pub(crate) fn trimmed(&self, widths: &[usize]) -> Result<Self> {
        ensure!(widths.len() == self.0.len(), "one width per stream");
        let mut call = self.clone();
        for (s, &rows) in call.0.iter_mut().zip(widths) {
            ensure!(rows >= 1, "a stream without rows");
            let p = &mut s.pending.proposed;
            p.trim(rows - 1)?;
            eval(&[&p.drafts])?;
            eval(&p.q.iter().collect::<Vec<_>>())?;
        }
        Ok(call)
    }

    /// The same call drafting `depths[i]` rows for stream i, whose generator gives the uniforms it lacks. A block of another
    /// depth than its rule's gets the keep count instead of that rule's width.
    pub(crate) fn drafting(&self, depths: &[usize]) -> Result<Self> {
        ensure!(depths.len() == self.0.len(), "one depth per stream");
        let mut call = self.clone();
        for (s, &depth) in call.0.iter_mut().zip(depths) {
            ensure!(depth >= 1, "a stream without draft rows");
            if let Some(draws) = &mut s.pending.draws {
                let more = depth.saturating_sub(draws.draft.len());
                draws.draft.extend(s.cycle.sampling.uniforms(more));
                draws.draft.truncate(depth);
            }
            s.cycle.depth = depth;
            let rule = &mut s.pending.rules[1];
            *rule = rule.filter(|r| r.depth() == depth);
        }
        Ok(call)
    }

    /// The verify as [`Cycle::step_batch`] builds and submits it, what no kernel consumes offered to the tap first.
    pub(crate) fn verify(
        &self,
        m: &Model,
        caches: &mut [Cache],
        comm: &dyn Collective,
    ) -> Result<Vec<ProbeVerify>> {
        let layers = m.cfg.n_layers();
        ensure!(caches.len() == self.0.len(), "one cache per stream");
        tap::layer(layers + 1);
        let block = self.0.iter().zip(caches.iter_mut());
        let block = block.map(|(s, c)| (&s.cycle, &s.pending, c)).collect();
        let mut outs = Cycle::verify_block(m, block, comm)?;
        for cache in caches.iter_mut() {
            cache_roots(cache)?;
        }
        let mut keys: Vec<Array> = Vec::new();
        for cache in caches.iter() {
            for (view, &l) in index_key_views(m, cache)
                .into_iter()
                .zip(m.cfg.kv_source_layers())
            {
                let mut view = view.clone();
                tap::layer(l);
                tap::root("index-keys", &mut view)?;
                keys.push(view);
            }
        }
        for (i, (out, _)) in outs.iter_mut().enumerate() {
            tap::layer(layers);
            tap::part("sampling", i);
            head_roots(out)?;
        }
        let queued = self
            .0
            .iter()
            .zip(outs)
            .map(|(s, (out, stash))| {
                Ok(ProbeVerify(s.cycle.queue(s.pending.clone(), out, stash)?))
            })
            .collect::<Result<Vec<_>>>()?;
        let outs = queued.iter().flat_map(|q| [&q.0.out.packet, &q.0.lps]);
        async_eval(&outs.collect::<Vec<_>>())?;
        async_eval(&keys.iter().collect::<Vec<_>>())?;
        Ok(queued)
    }

    /// The batched draft pass prepared after `verify`, queued: every stream's block, in order.
    pub(crate) fn draft(
        &self,
        d: &Draft,
        verify: &[ProbeVerify],
        comm: &dyn Collective,
    ) -> Result<Vec<Array>> {
        let reqs: Vec<PrepareReq> = self
            .0
            .iter()
            .zip(verify)
            .map(|(s, v)| {
                ensure!(!v.0.p.proposed.copy, "a context copy has no prepared draft");
                Ok(s.cycle.prepare_req(d, &v.0))
            })
            .collect::<Result<_>>()?;
        let mut arrays = Vec::new();
        let blocks = d.prepare_batch(&reqs, comm)?;
        for (i, ((s, v), block)) in self.0.iter().zip(verify).zip(blocks).enumerate() {
            let mut block = block.ok_or_else(|| anyhow!("stream {i} has no prepared draft"))?;
            let (anchor, rule) = (&v.0.out.anchor, s.pending.rules[1]);
            s.cycle.confide(d, &mut block, anchor, rule)?;
            let mut own: Vec<Array> = block.arrays().into_iter().cloned().collect();
            for (j, a) in own.iter_mut().enumerate() {
                tap::root(&format!("draft-output-{j}"), a)?;
            }
            async_eval(&own.iter().collect::<Vec<_>>())?;
            arrays.extend(own);
        }
        Ok(arrays)
    }
}

pub(crate) struct ProbeVerify(Queued);

impl ProbeVerify {
    /// What the host reads.
    pub(crate) fn packet(&self) -> [&Array; 2] {
        [&self.0.out.packet, &self.0.lps]
    }

    pub(crate) fn outputs(&self) -> [&Array; 5] {
        let out = &self.0.out;
        [
            &out.packet,
            &self.0.lps,
            &out.taps,
            &out.accepted,
            &out.anchor,
        ]
    }
}

#[cfg(test)]
impl Cycle {
    /// Keep the request's depth, and verify `k` drafts at its next cycle.
    pub(crate) fn force(&mut self, k: Option<usize>) {
        self.test.fixed_depth = true;
        self.test.widths = k.into_iter().collect();
    }
}

#[cfg(test)]
impl ProbeInputs {
    /// A sampled verify of `ids` (the anchor and its drafts), then a draft at depth 1.
    pub(crate) fn fixture(m: &Model, draft: &Draft, ids: &[u32]) -> Result<Self> {
        use rand_core::SeedableRng;

        let k = ids.len() - 1;
        Ok(Self {
            cycle: Cycle {
                depth: 1,
                adapt: Adapt::new(1, true),
                survival: false,
                next_rule: None,
                biases: vec![],
                rings: draft.rings(),
                next: Proposal::Join,
                next_main: Array::from_slice(&ids[..1], &[1]),
                history: vec![],
                copier: ContextCopy::new(),
                first: None,
                sampling: Sampling::Sampled {
                    temperature: 1.0,
                    top_p: 0.95,
                    rng: ChaCha20Rng::seed_from_u64(7),
                },
                records: vec![],
                ended: false,
                top: None,
                rows: None,
                head: false,
                test: tests::Hooks::default(),
            },
            pending: Pending {
                t0: Instant::now(),
                block_depth: k,
                draws: Some(Draws {
                    accept: vec![0.5; k],
                    residual: 0.4,
                    draft: vec![0.3],
                }),
                proposed: Proposed {
                    drafts: Array::from_slice(&ids[1..], &[k as i32]),
                    q: Some(one_hot(&ids[1..], m.cfg.vocab())?),
                    copy: false,
                    conf: vec![],
                    head: vec![],
                },
                copies: false,
                rules: [None; 2],
            },
        })
    }
}
