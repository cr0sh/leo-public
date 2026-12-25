//! Model cache state: one [`LayerCache`] per backbone layer, the seven slots of oMLX's
//! `DeepseekV41Cache` (`omlx:patches/deepseek_v41/cache.py`) as named fields.
//!
//! Slot matrix for a full 128-row window (ratio 2 = layers 2, 8, 14; ratio 1 = layer 20):
//!
//! | slot | field       | ratio 0             | ratio 1                | ratio 2                          |
//! |------|-------------|---------------------|------------------------|----------------------------------|
//! | 0    | `offset`    | I32 [1]             | I32 [1]                | I32 [1]                          |
//! | 1    | `window`    | U8 [1, 128, 528]    | U8 [1, 128, 528]       | U8 [1, 128, 528]                 |
//! | 2    | `kv`        | U8 [1, 0, 288]      | U8 [1, offset, 288]    | U8 [1, offset/2, 288]            |
//! | 3    | `index_k`   | U8 [1, 0, 68]       | U8 [1, offset, 68]     | U8 [1, offset/2, 68]             |
//! | 4    | `pend_kv`   | BF16 [1, 0, 512]    | BF16 [1, 0, 512]       | F32 [1, offset%2, 512]           |
//! | 5    | `pend_gate` | BF16 [1, 0, 512]    | BF16 [1, 0, 512]       | F32 [1, offset%2, 512]           |
//! | 6    | `history`   | I64 [1, 3] in layer 0 with live history; I64 [1, 0] elsewhere |
//!
//! The window holds min(offset, window) rows. Empty slots are zero-row arrays of the same packed
//! width and dtype: pending slots are F32 when ratio > 1 and BF16 otherwise.
//!
//! Slots 2 and 3 grow by in-place double-buffered appends ([`Grown`], `growth.py`).

use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};
use leo_mlx::{Array, Dtype, ops};

use crate::Config;
use crate::compare::Packing;

/// Packed window KV rows (slot 1): fp8 e4m3 values, E8M0 scales, groups of 32.
pub const WINDOW_PACKING: Packing = Packing {
    bits: 8,
    group: 32,
    e4m3_scale: false,
};
/// Packed compressed KV rows (slot 2): fp4 values, e4m3 scales, groups of 16.
pub const KV_PACKING: Packing = Packing {
    bits: 4,
    group: 16,
    e4m3_scale: true,
};
/// Packed index key rows (slot 3): fp4 values, E8M0 scales, groups of 32.
pub const INDEX_PACKING: Packing = Packing {
    bits: 4,
    group: 32,
    e4m3_scale: false,
};

/// Wall-clock observation of a pipelined prefill chunk (not an exclusive GPU duration).
#[derive(Clone, Debug)]
pub struct ChunkTiming {
    pub index: usize,
    pub ctx_start: u32,
    pub rows: u32,
    pub wall_ms: f64,
    pub interval_ms: Option<f64>,
}

thread_local! {
    pub(crate) static CHUNK_TIMINGS: std::cell::RefCell<Vec<ChunkTiming>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Takes the calling thread's most recent prefill timings.
pub fn take_chunk_timings() -> Vec<ChunkTiming> {
    CHUNK_TIMINGS.with(|t| std::mem::take(&mut *t.borrow_mut()))
}

/// The model's cache: one entry per backbone layer. `Clone` shares every array and drops the growth
/// chains (the reference runtime's `fresh_copy`): the copy's first append allocates, the original's values never
/// change.
#[derive(Clone, Debug)]
pub struct Cache {
    pub layers: Vec<LayerCache>,
}

/// One layer's cache, the slots of `DeepseekV41Cache` (slots 7-10, CED replay, are never produced).
#[derive(Clone, Debug)]
pub struct LayerCache {
    /// `meta_state` ratio: `Config::ratio(layer)` (compress ratio of a KV source layer, else 0).
    pub ratio: usize,
    /// Slot 0: tokens seen (int32 [1] in snapshots; host value here). Each decode step ends with
    /// `offset = pos + 1`; written by the drivers (decode/prefill).
    pub offset: i32,
    /// Slot 1: sliding-window KV, u8 [1, min(offset, window), 528] (`WINDOW_PACKING` of 512 values).
    /// Written by attention.
    pub window: Array,
    /// Slot 2: compressed KV, u8 [1, offset / ratio, 288] (`KV_PACKING` of 512 values); [1, 0, 288] when
    /// ratio is 0. Written by the compressor with [`Grown::append`].
    pub kv: Grown,
    /// Slot 3: indexer keys, u8 [1, offset / ratio, 68] (`INDEX_PACKING` of 128 values); [1, 0, 68] when
    /// ratio is 0. Written by the compressor/indexer with [`Grown::append`].
    pub index_k: Grown,
    /// Slot 4: compressor pending KV rows, f32 [1, offset % ratio, 512] when ratio > 1, else bf16
    /// [1, 0, 512]. Written by the compressor.
    pub pend_kv: Array,
    /// Slot 5: compressor pending gate rows, same dtype and shape rule as `pend_kv`. Written by the
    /// compressor.
    pub pend_gate: Array,
    /// Slot 6: Engram n-gram history, i64 [1, n]; only layer 0 holds the live one. All layers have
    /// [1, 0] when fresh (no history yet, i.e. all -1). Written by Engram.
    pub history: Array,
}

/// The packed row width (bytes) of `width` values.
pub(crate) fn packed_width(p: Packing, width: usize) -> i32 {
    p.row_bytes(width) as i32
}

/// The dtype of a layer's pending slots (4, 5).
pub(crate) fn pend_dtype(ratio: usize) -> Dtype {
    if ratio > 1 { Dtype::F32 } else { Dtype::BF16 }
}

/// An empty array of `shape` (one dimension is 0); infallible, unlike `ops::zeros`.
pub(crate) fn empty(shape: &[i32], dt: Dtype) -> Array {
    debug_assert!(shape.contains(&0));
    match dt {
        Dtype::U8 => Array::from_slice::<u8>(&[], shape),
        Dtype::I64 => Array::from_slice::<i64>(&[], shape),
        Dtype::F32 => Array::from_slice::<f32>(&[], shape),
        Dtype::BF16 => Array::from_slice::<half::bf16>(&[], shape),
        _ => unreachable!("no empty {dt:?} slot"),
    }
}

impl Cache {
    /// Logical live cache bytes, from array metadata only; does not evaluate arrays.
    pub fn bytes(&self) -> u64 {
        fn bytes(a: &Array) -> u64 {
            a.shape().iter().map(|&n| n as u64).product::<u64>() * a.dtype().size() as u64
        }
        self.layers
            .iter()
            .map(|l| {
                [
                    &l.window,
                    l.kv.view(),
                    l.index_k.view(),
                    &l.pend_kv,
                    &l.pend_gate,
                    &l.history,
                ]
                .into_iter()
                .map(bytes)
                .sum::<u64>()
            })
            .sum()
    }
    /// A fresh cache for `cfg` (offset 0, every slot empty as after a forward pass).
    pub fn new(cfg: &Config) -> Cache {
        let head = cfg.head_dim();
        let index = cfg.index_head_dim();
        let layers = (0..cfg.n_layers())
            .map(|l| {
                let ratio = cfg.ratio(l);
                let pend = [1, 0, head as i32];
                LayerCache {
                    ratio,
                    offset: 0,
                    window: empty(&[1, 0, packed_width(WINDOW_PACKING, head)], Dtype::U8),
                    kv: Grown::new(empty(&[1, 0, packed_width(KV_PACKING, head)], Dtype::U8)),
                    index_k: Grown::new(empty(
                        &[1, 0, packed_width(INDEX_PACKING, index)],
                        Dtype::U8,
                    )),
                    pend_kv: empty(&pend, pend_dtype(ratio)),
                    pend_gate: empty(&pend, pend_dtype(ratio)),
                    history: empty(&[1, 0], Dtype::I64),
                }
            })
            .collect();
        Cache { layers }
    }
}

impl LayerCache {
    /// The seven slots as arrays, in slot order (slot 0 as int32 [1]). The reference runtime's `cache` list.
    pub fn slots(&self) -> [Array; 7] {
        [
            Array::from_slice(&[self.offset], &[1]),
            self.window.clone(),
            self.kv.view().clone(),
            self.index_k.view().clone(),
            self.pend_kv.clone(),
            self.pend_gate.clone(),
            self.history.clone(),
        ]
    }
}

/// The raw little-endian bytes of `a` (evaluates it; valid elements only, row-major).
pub(crate) fn host_bytes(a: &Array) -> Result<Vec<u8>> {
    fn le<T: leo_mlx::Element, const N: usize>(
        a: &Array,
        f: impl Fn(T) -> [u8; N],
    ) -> Result<Vec<u8>> {
        Ok(a.to_vec::<T>()?.into_iter().flat_map(f).collect())
    }
    match a.dtype() {
        Dtype::U8 => a.to_vec::<u8>(),
        Dtype::I32 => le(a, i32::to_le_bytes),
        Dtype::I64 => le(a, i64::to_le_bytes),
        Dtype::F32 => le(a, f32::to_le_bytes),
        Dtype::BF16 => le(a, |x: half::bf16| x.to_le_bytes()),
        dt => bail!("no cache slot has dtype {dt:?}"),
    }
}

/// An array of `shape` and `dt` from little-endian bytes.
pub(crate) fn from_host_bytes(b: &[u8], shape: &[i32], dt: Dtype) -> Result<Array> {
    fn of<T: leo_mlx::Element, const N: usize>(b: &[u8], f: impl Fn([u8; N]) -> T) -> Vec<T> {
        b.as_chunks::<N>().0.iter().map(|c| f(*c)).collect()
    }
    let n: usize = shape.iter().map(|&d| d as usize).product();
    ensure!(
        n * dt.size() == b.len(),
        "{} bytes do not hold {dt:?} {shape:?}",
        b.len()
    );
    Ok(match dt {
        Dtype::U8 => Array::from_slice(b, shape),
        Dtype::I32 => Array::from_slice(&of(b, i32::from_le_bytes), shape),
        Dtype::I64 => Array::from_slice(&of(b, i64::from_le_bytes), shape),
        Dtype::F32 => Array::from_slice(&of(b, f32::from_le_bytes), shape),
        Dtype::BF16 => Array::from_slice(&of(b, half::bf16::from_le_bytes), shape),
        dt => bail!("no cache slot has dtype {dt:?}"),
    })
}

/// Longer appends (prefill chunks) allocate one exact buffer, so prefill memory is unchanged.
const MAX_ROWS: i32 = 64;

/// The buffer capacity (rows) for an append ending at `end` that adds `rows` rows (`growth._capacity`).
fn capacity(end: i32, rows: i32) -> i32 {
    if rows > MAX_ROWS {
        (end.max(256) + 255) / 256 * 256
    } else {
        (end + 4096.max(end / 16) + 255) / 256 * 256
    }
}

/// A cache slot that grows along axis 1 by in-place double-buffered appends
/// (`omlx:patches/deepseek_v41/growth.py`).
///
/// Decode appends a few rows per token to slots holding the whole context; a concatenation would copy
/// the slot every token. So the slot keeps two buffers: the current one (behind [`Grown::view`]) and an
/// idle one. A short append writes the rows the idle buffer is missing (the previous append and the
/// new rows) into it and makes it current. Values never change: if another handle to the idle buffer
/// is alive when the update is evaluated, MLX copies instead of updating in place.
///
/// In Python the chain is intact while `cache[slot] is entry["view"]`. Here only [`Grown`] can change
/// the view, so the chain is intact by construction; [`Grown::set`] and `clone` drop it, and the next
/// append then starts a new buffer from the prefix.
///
/// In-place hazard: MLX donates the idle buffer to `slice_update` only if no other handle to it (or to
/// a view of it) is alive at evaluation. `append` gives up its own handle before returning; callers
/// must not keep an old `view()` (or a `Cache` clone) across two appends, or the update silently
/// copies. Checking this needs an active-memory probe (a memory profile). It copies as well, whatever the
/// handles, when the allocator's pool gave the idle buffer more than 16 KiB past its size (then at every second
/// append), and at a slot's second append within one evaluation, whose running commands still retain the buffer.
#[derive(Debug)]
pub struct Grown {
    view: Array,
    chain: Option<Chain>,
}

#[derive(Debug)]
struct Chain {
    /// The buffer behind `view` (capacity rows).
    buffer: Array,
    /// Rows of `view`.
    end: i32,
    /// The other buffer, valid in rows [0, valid).
    idle: Option<Array>,
    valid: i32,
}

/// What an append to a [`Grown`] writes ([`Grown::update`]).
#[derive(Debug)]
pub(crate) struct Update {
    /// The new rows are [start, end).
    start: i32,
    end: i32,
    /// The buffer behind the view becomes the idle one.
    keep: bool,
    /// Where the update of the idle buffer starts; None: the rows go to a new buffer.
    from: Option<i32>,
}

impl Update {
    /// The rows of the current view that the update holds before the new ones: those the idle buffer misses.
    pub(crate) fn missing(&self) -> Range<i32> {
        self.from.unwrap_or(self.start)..self.start
    }
}

impl Clone for Grown {
    /// Shares the view; the copy has no growth buffers.
    fn clone(&self) -> Self {
        Grown::new(self.view.clone())
    }
}

impl Grown {
    /// A slot holding `view`, without growth buffers (the first append allocates).
    pub fn new(view: Array) -> Self {
        Grown { view, chain: None }
    }

    /// The valid rows, [B, rows, ...].
    pub fn view(&self) -> &Array {
        &self.view
    }

    /// Rows in the view (axis 1).
    pub fn rows(&self) -> i32 {
        self.view.shape()[1]
    }

    /// Rows of the growth buffer behind the view; None before the first append (or after `set`).
    pub fn capacity_rows(&self) -> Option<i32> {
        self.chain.as_ref().map(|c| c.buffer.shape()[1])
    }

    /// A copy for the probe with growth buffers of its own, so that its next append updates in place as this slot's
    /// would. `own_current`: also of the buffer behind the view, for a copy that outlives this slot's next appends.
    /// Lazy: evaluate [`Grown::probe_buffers`] before the first append.
    pub(crate) fn probe_fork(&self, own_current: bool) -> Result<Self> {
        let Some(c) = &self.chain else {
            return Ok(self.clone());
        };
        // The sum with zero: a fresh buffer, since this slot keeps its own alive.
        let copy = |a: &Array| ops::add(a, &ops::zeros(&[], a.dtype())?);
        let (buffer, view) = if own_current {
            let buffer = copy(&c.buffer)?;
            let view = prefix(&buffer, c.end)?;
            (buffer, view)
        } else {
            (c.buffer.clone(), self.view.clone())
        };
        let idle = c.idle.as_ref().map(copy).transpose()?;
        Ok(Self {
            view,
            chain: Some(Chain {
                buffer,
                end: c.end,
                idle,
                valid: c.valid,
            }),
        })
    }

    /// The slot's arrays: its view and its growth buffers.
    pub(crate) fn probe_buffers(&self) -> impl Iterator<Item = &Array> {
        let chain = self.chain.iter();
        std::iter::once(&self.view)
            .chain(chain.flat_map(|c| [Some(&c.buffer), c.idle.as_ref()].into_iter().flatten()))
    }

    /// Whether rows up to `end` can be appended without a new buffer: the append writes to the other one.
    pub(crate) fn probe_fits(&self, end: i32) -> bool {
        let idle = self.chain.as_ref().and_then(|c| c.idle.as_ref());
        end <= self.rows() || idle.is_some_and(|b| b.shape()[1] >= end)
    }

    /// The rows that the next append leaves as they are in the buffer it writes to.
    pub(crate) fn probe_kept(&self) -> i32 {
        self.chain.as_ref().map_or(0, |c| c.valid.min(c.end))
    }

    /// Replaces the slot; drops the growth chain.
    pub fn set(&mut self, view: Array) {
        *self = Grown::new(view);
    }

    /// Makes the slot `view[:, :start]` followed by `values` (`growth.append`) and returns the new
    /// view (a handle sharing the current buffer: do not keep it across two appends). `values` is
    /// [B, n, ...] with the slot's trailing shape and dtype; `start <= rows()`.
    pub fn append(&mut self, values: &Array, start: i32) -> Result<Array> {
        let update = self.update(&values.shape(), values.dtype(), start)?;
        let Range { start: lo, end: hi } = update.missing();
        let rows = if lo == hi {
            values.clone()
        } else {
            ops::concatenate(&[&rows(&self.view, lo, hi)?, values], 1)?
        };
        self.write(update, &rows)
    }

    /// What an append of rows of shape `values` [B, n, ...] and type `dtype` at row `start` writes: the first half of
    /// [`Grown::append`], for a caller that makes the missing and the new rows of several slots at once. Nothing
    /// changes until [`Grown::write`].
    pub(crate) fn update(&self, values: &[i32], dtype: Dtype, start: i32) -> Result<Update> {
        let held = self.view.shape();
        ensure!(
            values.len() == held.len() && values.len() >= 2,
            "append of {values:?} to a {held:?} slot"
        );
        ensure!(
            (0..=held[1]).contains(&start),
            "append at row {start} of a {held:?} slot"
        );
        let end = start + values[1];
        let chain = self.chain.as_ref().filter(|c| start <= c.end);
        let keep = chain.is_some() && values[1] <= MAX_ROWS;
        let idle = chain.and_then(|c| c.idle.as_ref()).filter(|idle| {
            let s = idle.shape();
            s[1] >= end && s[0] == values[0] && s[2..] == values[2..] && idle.dtype() == dtype
        });
        let from = match (chain, idle) {
            (Some(c), Some(_)) if keep && values[1] > 0 => Some(c.valid.min(start)),
            _ => None,
        };
        Ok(Update {
            start,
            end,
            keep,
            from,
        })
    }

    /// The second half of [`Grown::append`]: `rows` holds the update's missing rows (the view's
    /// [`Update::missing`]), then the new ones. The slot must be as [`Grown::update`] saw it.
    pub(crate) fn write(&mut self, update: Update, rows: &Array) -> Result<Array> {
        let Update {
            start,
            end,
            keep,
            from,
        } = update;
        let (shape, n) = (rows.shape(), end - start);
        ensure!(
            shape.len() >= 2 && shape[1] == end - from.unwrap_or(start),
            "an update {shape:?} of rows {:?} and {n} new ones",
            update.missing()
        );
        if n == 0 {
            // Nothing to add: keep the current view so the chain continues.
            if self.chain.as_ref().is_some_and(|c| start == c.end) {
                return Ok(self.view.clone());
            }
            let view = prefix(&self.view, start)?;
            self.set(view);
            return Ok(self.view.clone());
        }
        let buffer = if let Some(from) = from {
            // `idle` drops with this block: the update holds the buffer's only handle, so MLX can reuse it.
            let idle = self.chain.as_mut().and_then(|c| c.idle.take());
            let idle = idle.context("an update of a slot that changed since")?;
            let mut lo = vec![0; shape.len()];
            lo[1] = from;
            let mut hi = shape.clone();
            hi[1] = end;
            ops::slice_update(&idle, rows, &lo, &hi, &vec![1; shape.len()])?
        } else {
            let head = prefix(&self.view, start)?;
            let cap = capacity(end, n);
            let mut parts = vec![];
            if start > 0 {
                parts.push(head);
            }
            parts.push(rows.clone());
            if cap > end {
                let mut pad = shape.clone();
                pad[1] = cap - end;
                parts.push(ops::zeros(&pad, rows.dtype())?);
            }
            let refs: Vec<&Array> = parts.iter().collect();
            ops::concatenate(&refs, 1)?
        };
        leo_mlx::tap::stage("cache_append", &[&buffer])?;
        let view = prefix(&buffer, end)?;
        // The buffer behind the previous view holds valid rows [0, start).
        let idle = if keep {
            self.chain.take().map(|c| c.buffer)
        } else {
            None
        };
        self.view = view;
        self.chain = Some(Chain {
            buffer,
            end,
            valid: if idle.is_some() { start } else { 0 },
            idle,
        });
        Ok(self.view.clone())
    }

    /// Keeps the first `len` rows and the chain (`growth.truncate`).
    pub fn truncate(&mut self, len: i32) -> Result<()> {
        ensure!(
            (0..=self.rows()).contains(&len),
            "truncate to {len} rows of {:?}",
            self.view.shape()
        );
        self.view = prefix(&self.view, len)?;
        if let Some(c) = self.chain.as_mut() {
            c.end = len;
        }
        Ok(())
    }
}

/// `a[:, :n]`.
fn prefix(a: &Array, n: i32) -> Result<Array> {
    rows(a, 0, n)
}

/// `a[:, lo:hi]`.
fn rows(a: &Array, lo: i32, hi: i32) -> Result<Array> {
    let shape = a.shape();
    let mut start = vec![0; shape.len()];
    start[1] = lo;
    let mut stop = shape.clone();
    stop[1] = hi;
    ops::slice(a, &start, &stop, &vec![1; shape.len()])
}

#[cfg(test)]
mod tests {
    use leo_mlx::test::gpu_lock;

    use super::*;
    use crate::kernels::attn::tests::Rng;

    /// leo-rank serve.rs KV_LINE reserves 160 MB and 2,300 B a token for a long sequence. It holds two buffers of every compressed
    /// slot, one more of the largest layer's while they grow, and what the last chunk leaves: the taps of 4,351 rows at 30,720 B,
    /// and 10 MB of windows and small arrays. A decode step appends up to 6 rows that it may take back.
    #[test]
    fn a_long_sequences_buffers_stay_within_what_the_server_reserves_for_them() {
        const ROW: u64 = 288 + 68;
        let mut most = 0;
        for tokens in (0..=1_048_576u64).step_by(61) {
            let end = tokens as i32 + 6;
            let (full, half) = (capacity(end, 6) as u64, capacity(end / 2, 3) as u64);
            // One layer of ratio 1 and three of ratio 2.
            let held = 2 * ROW * (full + 3 * half) + ROW * full + 4_351 * 30_720 + 10_000_000;
            most = most.max(held.saturating_sub(2_300 * tokens));
        }
        assert!((150_000_000..=160_000_000).contains(&most), "{most}");
    }

    const W: i32 = 4;

    /// One slot that grows by updates from a joint array, its twin on [`Grown::append`], and the rows both hold.
    struct Slot {
        joint: Grown,
        twin: Grown,
        want: Vec<u8>,
        /// The buffers behind the joint slot's views so far.
        seen: Vec<*const u8>,
    }

    fn raw(a: &Array) -> Vec<u8> {
        a.to_vec::<u8>().unwrap()
    }

    /// Appends `counts[i]` random rows at row `starts[i]` of slot i, all in one array: per slot its missing rows, then
    /// the new ones. Slots with 0 rows keep out, as a stream without a complete group.
    fn grow(rng: &mut Rng, slots: &mut [Slot], counts: &[i32], starts: &[i32]) {
        let new: Vec<Vec<u8>> = counts
            .iter()
            .map(|&n| (0..n * W).map(|_| rng.below(256) as u8).collect())
            .collect();
        let (mut updates, mut parts, mut spans) = (vec![], vec![], vec![]);
        let mut at = 0;
        for (i, s) in slots.iter().enumerate() {
            let update = s.joint.update(&[1, counts[i], W], Dtype::U8, starts[i]);
            let update = update.unwrap();
            let Range { start, end } = update.missing();
            assert_eq!(end, starts[i]);
            if counts[i] > 0 {
                parts.push(rows(s.joint.view(), start, end).unwrap());
                parts.push(Array::from_slice(&new[i], &[1, counts[i], W]));
                spans.push(Some((at, at + end - start + counts[i])));
                at += end - start + counts[i];
            } else {
                spans.push(None);
            }
            updates.push(update);
        }
        let all = ops::concatenate(&parts.iter().collect::<Vec<_>>(), 1).unwrap();
        drop(parts);
        for ((s, update), span) in slots.iter_mut().zip(updates).zip(spans) {
            if let Some((lo, hi)) = span {
                s.joint.write(update, &rows(&all, lo, hi).unwrap()).unwrap();
            }
        }
        for (i, s) in slots.iter_mut().enumerate() {
            if counts[i] > 0 {
                let values = Array::from_slice(&new[i], &[1, counts[i], W]);
                s.twin.append(&values, starts[i]).unwrap();
                s.want.truncate((starts[i] * W) as usize);
                s.want.extend(&new[i]);
            }
            assert_eq!(raw(s.joint.view()), s.want, "slot {i}: joint");
            assert_eq!(raw(s.twin.view()), s.want, "slot {i}: append");
            assert_eq!(s.joint.capacity_rows(), s.twin.capacity_rows(), "slot {i}");
            s.seen.push(s.joint.view().data_ptr().unwrap());
        }
    }

    fn slots(rng: &mut Rng, held: &[i32]) -> Vec<Slot> {
        let slot = |&n: &i32| {
            let want: Vec<u8> = (0..n * W).map(|_| rng.below(256) as u8).collect();
            let view = Array::from_slice(&want, &[1, n, W]);
            Slot {
                joint: Grown::new(view.clone()),
                twin: Grown::new(view),
                want,
                seen: vec![],
            }
        };
        held.iter().map(slot).collect()
    }

    /// Several streams' slots grow in one call, some of them roll back after it, one is cloned or grows by a long
    /// append in between: every slot holds what it holds after appends of its own, in as large a buffer.
    #[test]
    fn slots_that_grow_together_equal_appends() {
        let _g = gpu_lock();
        let mut rng = Rng(0x6_4055);
        let mut slots = slots(&mut rng, &[0, 3, 700, 41]);
        for step in 0..60 {
            let counts = [0; 4].map(|_| rng.below(5) as i32);
            let mut counts = counts.map(|n| n.min(3));
            if step % 13 == 7 {
                counts[step % 4] = 65 + rng.below(100) as i32;
            }
            if counts == [0; 4] {
                counts[0] = 1;
            }
            let starts = [0, 1, 2, 3].map(|i: usize| {
                let held = slots[i].joint.rows();
                // now and then over rows that are there already
                held - if rng.below(9) == 0 { held.min(2) } else { 0 }
            });
            grow(&mut rng, &mut slots, &counts, &starts);
            let i = rng.below(4) as usize;
            let s = &mut slots[i];
            let len = s.joint.rows() - rng.below(4).min(s.joint.rows() as u64) as i32;
            s.joint.truncate(len).unwrap();
            s.twin.truncate(len).unwrap();
            s.want.truncate((len * W) as usize);
            if step % 17 == 11 {
                (s.joint, s.twin) = (s.joint.clone(), s.twin.clone());
            }
        }
    }

    /// Slots that grow together update their two buffers in place, also the one that rolls back after every call.
    #[test]
    fn slots_that_grow_together_keep_their_two_buffers() {
        let _g = gpu_lock();
        let mut rng = Rng(0x6_4056);
        let mut slots = slots(&mut rng, &[500, 700, 41]);
        const STEPS: usize = 24;
        for _ in 0..STEPS {
            let starts = [0, 1, 2].map(|i: usize| slots[i].joint.rows());
            grow(&mut rng, &mut slots, &[2, 1, 3], &starts);
            let s = &mut slots[2];
            let len = s.joint.rows() - 2;
            s.joint.truncate(len).unwrap();
            s.twin.truncate(len).unwrap();
            s.want.truncate((len * W) as usize);
        }
        for (i, s) in slots.iter().enumerate() {
            let same = s.seen.windows(3).filter(|w| w[0] == w[2]).count();
            // not every step has to: see [`Grown`]
            assert!(same > STEPS / 4, "slot {i}: {same} of {STEPS} in place");
        }
    }
}
