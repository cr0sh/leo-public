//! The source layers of a batched verify (`kernels/leo/verify_batch`): the compressor, the index keys, layer 20's
//! candidate blocks and the join of the selected compressed rows for up to [`STREAMS`] streams in one dispatch each,
//! every stream's output bit for bit that of the stream alone.
//!
//! - [`SourceBatch::project`]: the compressor's projections of every stream's rows, stored as the streams' rollback
//!   states hold them, the pending rows included.
//! - [`SourceBatch::row`]: the latents and packed compressed rows of the groups the streams complete, as
//!   [`SourceKernels::row`](super::source::SourceKernels::row); [`SourceBatch::key`]: their packed index keys. Both
//!   write what each stream's slot takes in one update: the rows its next buffer misses, then the new ones.
//! - [`SourceBatch::candidates`]: the candidate source layer's blocks, expanded to key ids.
//! - [`SourceBatch::gather`]: the compressed rows that the streams' rows select.
//!
//! No count of rows, streams or keys is a template constant (the kernels read them from `meta`) but the projections'
//! token rows per read, one of three.

use std::ops::Range;

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, TArg, ops};

use super::attn::{outs, threads};
use super::source::{SourceDims, per_read, rows};
use crate::batch::MAX_BATCH;
use crate::kernels::def::{KernelDef, Spec, int_template, kernel_file};
use crate::kernels::index::IndexSelect;

/// The most streams of a call (`LEO_VB_STREAMS`).
pub(crate) const STREAMS: usize = 8;
const _: () = assert!(MAX_BATCH <= STREAMS);

/// The least values of an input: MLX binds fewer in the constant address space, for which it compiles anew.
const LEAST: usize = 8;

/// The one-stream kernels' headers, then the streams' tables.
const HEADER: Option<(&str, &str)> = Some((
    "leo/verify_batch/verify_batch.h",
    concat!(
        include_str!("../../../../../kernels/leo/draft_stage/draft_stage.h"),
        include_str!("../../../../../kernels/leo/verify_source/verify_source.h"),
        include_str!("../../../../../kernels/leo/verify_batch/verify_batch.h")
    ),
));

const PROJECT: KernelDef = KernelDef {
    name: "leo_batch_project",
    inputs: &[
        "x", "wkv", "wgate", "kv0", "kv1", "kv2", "kv3", "kv4", "kv5", "kv6", "kv7", "gate0",
        "gate1", "gate2", "gate3", "gate4", "gate5", "gate6", "gate7", "meta",
    ],
    outputs: &["kv", "gate"],
    source: kernel_file!("leo/verify_batch/project.metal"),
    header: HEADER,
};
const ROW: KernelDef = KernelDef {
    name: "leo_batch_row",
    inputs: &[
        "kv", "gate", "w", "cosv", "sinv", "eps", "meta", "slot0", "slot1", "slot2", "slot3",
        "slot4", "slot5", "slot6", "slot7",
    ],
    outputs: &["latent", "update"],
    source: kernel_file!("leo/verify_batch/row.metal"),
    header: HEADER,
};
const KEY: KernelDef = KernelDef {
    name: "leo_batch_key",
    inputs: &[
        "latent", "wk", "w", "cosv", "sinv", "eps", "meta", "slot0", "slot1", "slot2", "slot3",
        "slot4", "slot5", "slot6", "slot7",
    ],
    outputs: &["update"],
    source: kernel_file!("leo/verify_batch/key.metal"),
    header: HEADER,
};
const GATHER: KernelDef = KernelDef {
    name: "leo_batch_gather",
    inputs: &[
        "ids", "meta", "slot0", "slot1", "slot2", "slot3", "slot4", "slot5", "slot6", "slot7",
    ],
    outputs: &["pooled", "ci"],
    source: kernel_file!("leo/verify_batch/gather.metal"),
    header: HEADER,
};
const BLOCKS: KernelDef = KernelDef {
    name: "leo_batch_blocks",
    inputs: &["scores", "meta"],
    outputs: &["maxima"],
    source: kernel_file!("leo/verify_batch/blocks.metal"),
    header: None,
};
const EXPAND: KernelDef = KernelDef {
    name: "leo_batch_expand",
    inputs: &["blocks"],
    outputs: &["ids"],
    source: kernel_file!("leo/verify_batch/expand.metal"),
    header: None,
};

/// One stream's rows in [`SourceBatch::project`].
pub(crate) struct StreamRows<'a> {
    /// The pending row (kv, gate) f32 [1, 1, D] before them.
    pub pending: Option<(&'a Array, &'a Array)>,
    pub rows: usize,
}

/// One stream's slot 2 or 3 in an append of the rows of the groups it completes.
pub(crate) struct Slot<'a> {
    /// Its rows before the append u8 [1, n, width].
    pub view: &'a Array,
    /// Those of them that its next buffer misses (`cache::Update::missing`).
    pub missing: Range<i32>,
    /// The groups: its new rows.
    pub groups: usize,
}

/// The rows of the streams' updates: per stream its missing rows, then its new ones.
struct Updates {
    /// The kernels' `meta`: the groups, the streams' missing rows, each group's update row.
    meta: Vec<i32>,
    /// Each stream's update rows, empty without a group.
    of: Vec<Range<i32>>,
    groups: i32,
    missing: i32,
}

impl Updates {
    fn new(slots: &[Slot], width: i32) -> Result<Self> {
        ensure!(
            (1..=STREAMS).contains(&slots.len()),
            "an append to {} streams (1 ..= {STREAMS})",
            slots.len()
        );
        let mut table = [0; 3 * STREAMS];
        let (mut to, mut of) = (Vec::new(), Vec::with_capacity(slots.len()));
        let (mut at, mut missing) = (0, 0);
        for (s, m) in slots.iter().zip(table.as_chunks_mut::<3>().0) {
            let (shape, groups) = (s.view.shape(), i32::try_from(s.groups)?);
            let Range { start, end } = s.missing;
            ensure!(
                shape.len() == 3 && shape[0] == 1 && shape[2] == width,
                "a slot {shape:?} of rows of {width} bytes"
            );
            ensure!(
                0 <= start && start <= end && end <= shape[1] && (groups > 0 || start == end),
                "rows {start}..{end} of a slot {shape:?} before {groups} new ones"
            );
            let old = end - start;
            *m = [start, old, at];
            to.extend((0..groups).map(|g| at + old + g));
            of.push(at..at + old + groups);
            at += old + groups;
            missing += old;
        }
        let groups = i32::try_from(to.len())?;
        ensure!(groups > 0, "an append without a complete group");
        let mut meta = vec![groups];
        meta.extend(table);
        meta.extend(to);
        Ok(Self {
            meta,
            of,
            groups,
            missing,
        })
    }

    fn rows(&self) -> i32 {
        self.groups + self.missing
    }

    /// Each stream's rows of `update` u8 [1, rows, width].
    fn split(&self, update: &Array) -> Result<Vec<Option<Array>>> {
        let width = update.shape()[2];
        let own =
            |r: &Range<i32>| ops::slice(update, &[0, r.start, 0], &[1, r.end, width], &[1, 1, 1]);
        self.of
            .iter()
            .map(|r| (!r.is_empty()).then(|| own(r)).transpose())
            .collect()
    }
}

/// `meta` as an input, padded to [`LEAST`] values.
fn meta_array(mut meta: Vec<i32>) -> Result<Array> {
    meta.resize(meta.len().max(LEAST), 0);
    Ok(Array::from_slice(&meta, &[i32::try_from(meta.len())?]))
}

/// The inputs' (shape, dtype), of arrays whose shapes a call has checked.
fn seen(inputs: &[&Array]) -> Vec<(Vec<i32>, Dtype)> {
    inputs.iter().map(|a| (a.shape(), a.dtype())).collect()
}

pub(crate) struct SourceBatch {
    dims: SourceDims,
    project: MetalKernel,
    row: MetalKernel,
    key: MetalKernel,
    gather: MetalKernel,
    blocks: MetalKernel,
    expand: MetalKernel,
    eps: Array,
    /// Placeholders for the streams a call does not have, and for arrays without a row, which have no buffer.
    no_row: Array,
    no_slot: Array,
}

impl SourceBatch {
    pub fn new(dims: SourceDims, norm_eps: f32) -> Result<Self> {
        dims.check()?;
        let least = [i32::try_from(LEAST)?];
        let no_row = ops::zeros(&least, Dtype::F32)?;
        let no_slot = ops::zeros(&least, Dtype::U8)?;
        leo_mlx::eval(&[&no_row, &no_slot])?;
        Ok(Self {
            dims,
            project: PROJECT.build()?,
            row: ROW.build()?,
            key: KEY.build()?,
            gather: GATHER.build()?,
            blocks: BLOCKS.build()?,
            expand: EXPAND.build()?,
            eps: Array::from_slice(&[norm_eps], &[1]),
            no_row,
            no_slot,
        })
    }

    /// The compressor's projections of the rows x bf16 [N, K] of `streams` (in order, N rows in all) on the
    /// checkpoint's bf16 weights [D, K], each row as MLX's GEMV of that row alone, in the layout of the streams'
    /// rollback states: per stream its pending row, then its rows. kv and gate f32 [1, S, D] (ratio 2), or without
    /// `wgate` kv bf16 [1, N, D] (ratio 1, no pending rows).
    pub fn project(
        &self,
        x: &Array,
        wkv: &Array,
        wgate: Option<&Array>,
        streams: &[StreamRows],
    ) -> Result<(Array, Option<Array>)> {
        self.project_by(per_read(x.shape()[0]), x, wkv, wgate, streams)
    }

    /// [`SourceBatch::project`] with `per` token rows per read of a weight row.
    fn project_by(
        &self,
        per: i32,
        x: &Array,
        wkv: &Array,
        wgate: Option<&Array>,
        streams: &[StreamRows],
    ) -> Result<(Array, Option<Array>)> {
        let (n, gated) = (x.shape()[0], wgate.is_some());
        let (k, d) = (self.dims.dim, self.dims.head);
        let all: usize = streams.iter().map(|s| s.rows).sum();
        ensure!(
            (1..=STREAMS).contains(&streams.len()) && n > 0 && all == usize::try_from(n)?,
            "projections of {n} rows of {} streams with {all} rows",
            streams.len()
        );
        let mut old = [-1; STREAMS];
        let mut to = Vec::with_capacity(all);
        let mut pend_kv = [&self.no_row; STREAMS];
        let mut pend_gate = pend_kv;
        let mut at = 0;
        for (i, s) in streams.iter().enumerate() {
            if let Some((kv, gate)) = s.pending {
                ensure!(gated, "a pending row at ratio 1");
                (old[i], pend_kv[i], pend_gate[i]) = (at, kv, gate);
                at += 1;
            }
            to.extend((0..i32::try_from(s.rows)?).map(|j| at + j));
            at += i32::try_from(s.rows)?;
        }
        let mut meta = vec![n];
        meta.extend(old);
        meta.extend(to);
        let meta = meta_array(meta)?;

        let dtype = if gated { Dtype::F32 } else { Dtype::BF16 };
        let mut template = vec![("T", TArg::Dtype(dtype))];
        template.extend(int_template([("K", k), ("D", d), ("CB", per)]));
        template.push(("GATED", TArg::Bool(gated)));
        let weight = (vec![d, k], Dtype::BF16);
        let pending = |i: usize| match old[i] {
            0.. => (vec![1, 1, d], Dtype::F32),
            _ => (self.no_row.shape(), Dtype::F32),
        };
        let mut expected = vec![(vec![n, k], Dtype::BF16), weight.clone(), weight];
        expected.extend((0..STREAMS).chain(0..STREAMS).map(pending));
        expected.extend(seen(&[&meta]));
        let spec = Spec {
            inputs: expected,
            template,
            grid: [32 * threads(d as usize)? * (1 + u32::from(gated)), 1, 1],
            threadgroup: [128, 1, 1],
            outputs: vec![
                (vec![1, at, d], dtype),
                // unwritten without a gate
                (if gated { vec![1, at, d] } else { vec![1] }, dtype),
            ],
        };
        let mut inputs = vec![x, wkv, wgate.unwrap_or(wkv)];
        inputs.extend(pend_kv);
        inputs.extend(pend_gate);
        inputs.push(&meta);
        let [kv, gate] = outs(&self.project, spec.call(&self.project, &inputs)?)?;
        Ok((kv, gated.then_some(gate)))
    }

    /// The compressor of the E groups that the streams complete, in stream order: group e takes the rows `first[e]`
    /// and, with a `gate` (ratio 2), the next one of kv and gate ([`SourceBatch::project`]'s outputs). Returns the
    /// latents bf16 [1, E, D] and per stream with a group the update of its slot 2, u8 [1, missing + groups, D / 2 + D
    /// / 16]. `w` bf16 [D] is the norm's weight; cos / sin f32 [E, RD / 2] the RoPE rows at the groups' positions.
    pub fn row(
        &self,
        kv: &Array,
        gate: Option<&Array>,
        first: &[i32],
        w: &Array,
        (cos, sin): (&Array, &Array),
        slots: &[Slot],
    ) -> Result<(Array, Vec<Option<Array>>)> {
        let (d, width) = (self.dims.head, self.dims.kv_row());
        let mut updates = Updates::new(slots, width)?;
        let (ratio, dtype) = match gate {
            Some(_) => (2, Dtype::F32),
            None => (1, Dtype::BF16),
        };
        let (n, _) = rows("compressor rows", kv)?;
        let e = updates.groups;
        ensure!(
            first.len() == usize::try_from(e)?
                && first.iter().all(|&f| (0..=n - ratio).contains(&f)),
            "groups of {ratio} rows at {first:?} of {n}, {e} new rows"
        );
        updates.meta.extend(first);
        let meta = meta_array(std::mem::take(&mut updates.meta))?;
        let slots = self.slots(slots.iter().map(|s| (s.view, !s.missing.is_empty())));
        let mut template = vec![("T", TArg::Dtype(dtype))];
        template.extend(int_template([
            ("D", d),
            ("RD", self.dims.rope),
            ("RATIO", ratio),
        ]));
        let rows = (vec![1, n, d], dtype);
        let mut expected = vec![
            rows.clone(),
            rows,
            (vec![d], Dtype::BF16),
            self.dims.rope_rows(e),
            self.dims.rope_rows(e),
            (vec![1], Dtype::F32),
        ];
        expected.extend(seen(&[&meta]));
        expected.extend(seen(&slots));
        let spec = Spec {
            inputs: expected,
            template,
            grid: [32, threads(usize::try_from(updates.rows())?)?, 1],
            threadgroup: [32, 1, 1],
            outputs: vec![
                (vec![1, e, d], Dtype::BF16),
                (vec![1, updates.rows(), width], Dtype::U8),
            ],
        };
        let mut inputs = vec![kv, gate.unwrap_or(kv), w, cos, sin, &self.eps, &meta];
        inputs.extend(slots);
        let [latent, update] = outs(&self.row, spec.call(&self.row, &inputs)?)?;
        Ok((latent, updates.split(&update)?))
    }

    /// The packed index keys of the latents bf16 [1, E, K] of [`SourceBatch::row`]: per stream with a group the update
    /// of its slot 3, u8 [1, missing + groups, N / 2 + N / 32]. `wk` bf16 [N, K], the key norm's weight `w` bf16 [N].
    pub fn key(
        &self,
        latent: &Array,
        wk: &Array,
        w: &Array,
        (cos, sin): (&Array, &Array),
        slots: &[Slot],
    ) -> Result<Vec<Option<Array>>> {
        let (k, n, width) = (self.dims.head, self.dims.index, self.dims.key_row());
        let mut updates = Updates::new(slots, width)?;
        let e = updates.groups;
        let meta = meta_array(std::mem::take(&mut updates.meta))?;
        let slots = self.slots(slots.iter().map(|s| (s.view, !s.missing.is_empty())));
        let mut expected = vec![
            (vec![1, e, k], Dtype::BF16),
            (vec![n, k], Dtype::BF16),
            (vec![n], Dtype::BF16),
            self.dims.rope_rows(e),
            self.dims.rope_rows(e),
            (vec![1], Dtype::F32),
        ];
        expected.extend(seen(&[&meta]));
        expected.extend(seen(&slots));
        // a threadgroup copies 32 missing rows
        let groups = usize::try_from(e + (updates.missing + 31) / 32)?;
        let spec = Spec {
            inputs: expected,
            template: int_template([("K", k), ("N", n), ("RD", self.dims.rope)]),
            grid: [1024, threads(groups)?, 1],
            threadgroup: [1024, 1, 1],
            outputs: vec![(vec![1, updates.rows(), width], Dtype::U8)],
        };
        let mut inputs = vec![latent, wk, w, cos, sin, &self.eps, &meta];
        inputs.extend(slots);
        let [update] = outs(&self.key, spec.call(&self.key, &inputs)?)?;
        updates.split(&update)
    }

    /// The compressed rows that the N rows of `streams` ((slot 2 u8 [1, n, width], rows), in order) select: ids i32
    /// [1, N, C], each into its stream's slot. Returns the rows u8 [N · C, width] and their indices i32 [N, C]: entry c
    /// of a row is c, or -1 for an id outside the slot, whose row is the slot's first.
    pub fn gather(&self, ids: &Array, streams: &[(&Array, usize)]) -> Result<(Array, Array)> {
        let (n, c) = rows("selected ids", ids)?;
        let width = self.dims.kv_row();
        let all: usize = streams.iter().map(|s| s.1).sum();
        ensure!(
            (1..=STREAMS).contains(&streams.len()) && c > 0 && all == usize::try_from(n)?,
            "a gather of {n} rows of {c} ids for {} streams with {all} rows",
            streams.len()
        );
        let mut meta = vec![0; STREAMS];
        for (s, (view, rows)) in streams.iter().enumerate() {
            let shape = view.shape();
            ensure!(
                shape.len() == 3 && shape[0] == 1 && shape[1] > 0 && shape[2] == width,
                "stream {s}: a slot {shape:?}, expected [1, n, {width}]"
            );
            meta[s] = shape[1];
            meta.extend(std::iter::repeat_n(i32::try_from(s)?, *rows));
        }
        let meta = meta_array(meta)?;
        let slots = self.slots(streams.iter().map(|s| (s.0, true)));
        let mut expected = vec![(vec![1, n, c], Dtype::I32)];
        expected.extend(seen(&[&meta]));
        expected.extend(seen(&slots));
        let spec = Spec {
            inputs: expected,
            template: int_template([("W", width)]),
            grid: [threads(c as usize)?, threads(n as usize)?, 1],
            threadgroup: [256, 1, 1],
            outputs: vec![(vec![n * c, width], Dtype::U8), (vec![n, c], Dtype::I32)],
        };
        let mut inputs = vec![ids, &meta];
        inputs.extend(slots);
        let [pooled, ci] = outs(&self.gather, spec.call(&self.gather, &inputs)?)?;
        Ok((pooled, ci))
    }

    /// The candidate source layer's candidate rows for rows of scores f32 [1, N, width] at `positions`, compression
    /// `ratio`: each row's best `count` blocks of `block` keys (all of them when the scores have fewer), the block of
    /// its newest visible key first of all, ties to the lower block, as their key ids i32 [1, N, blocks · block] in
    /// ascending order after a -1 for each key of a block that has no finite score.
    ///
    /// A row whose own keys end before `width` (-inf from there) has its own blocks last: the others count as blocks
    /// without a score.
    pub fn candidates(
        &self,
        select: &IndexSelect,
        scores: &Array,
        positions: &[i32],
        ratio: i32,
        block: i32,
        count: i32,
    ) -> Result<Array> {
        let (n, width) = rows("index scores", scores)?;
        ensure!(
            positions.len() == usize::try_from(n)? && ratio > 0 && block > 0 && width > 0,
            "candidate blocks of {n} rows of {width} scores at {positions:?}"
        );
        let blocks = (width + block - 1) / block;
        let mut meta = vec![width, ratio];
        meta.resize(LEAST, 0);
        meta.extend(positions);
        let meta = meta_array(meta)?;
        let template = int_template([("BLOCK", block)]);
        let mut expected = vec![(vec![1, n, width], Dtype::F32)];
        expected.extend(seen(&[&meta]));
        let spec = Spec {
            inputs: expected,
            template: template.clone(),
            grid: [threads(blocks as usize)?, threads(n as usize)?, 1],
            threadgroup: [256, 1, 1],
            outputs: vec![(vec![1, n, blocks], Dtype::F32)],
        };
        let maxima = spec.call(&self.blocks, &[scores, &meta])?;
        let [maxima] = outs(&self.blocks, maxima)?;
        let count = count.min(blocks);
        let ids = select.call(&maxima, count, None)?;
        let spec = Spec {
            inputs: vec![(vec![1, n, count], Dtype::I32)],
            template,
            grid: [threads((count * block) as usize)?, threads(n as usize)?, 1],
            threadgroup: [256, 1, 1],
            outputs: vec![(vec![1, n, count * block], Dtype::I32)],
        };
        let [ids] = outs(&self.expand, spec.call(&self.expand, &[&ids])?)?;
        Ok(ids)
    }

    /// The slots' inputs: each stream's array where `reads` says that the kernel reads it, else a placeholder.
    fn slots<'a>(
        &'a self,
        streams: impl Iterator<Item = (&'a Array, bool)>,
    ) -> [&'a Array; STREAMS] {
        let mut slots = [&self.no_slot; STREAMS];
        for (slot, (view, reads)) in slots.iter_mut().zip(streams) {
            if reads {
                *slot = view;
            }
        }
        slots
    }
}

#[cfg(test)]
mod tests;
