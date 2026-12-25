//! Prefix-cache segment payload: global KV and index keys only.
//!
//! A segment covers `[start, end)`, starting on the [`PREFIX_BLOCK`] grid and ending on a
//! [`PREFIX_UNIT`] boundary within that block. In layer order, each KV source (`Config::ratio(layer) > 0`)
//! emits its packed `u8` KV rows, then its packed `u8` index rows, both for `[start / ratio, end / ratio)`.
//! Other layers emit nothing. No header: the store identifies the segment. Offsets are implicit and the
//! pending slots are empty at both boundaries. Bounded replay rebuilds the window and Engram history.
//! Full cache snapshots are a separate format.

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, ops};

use crate::cache::{Grown, INDEX_PACKING, KV_PACKING, from_host_bytes, packed_width};
use crate::kernels::prefill_attn::attn::NAX_POOLED_ROWS_PER_QUERY;
use crate::{Cache, Config};

/// Tokens per prefix-cache block (the prefill chunk size).
pub const PREFIX_BLOCK: usize = crate::prefill::CHUNK;

/// Tokens per prefix-cache checkpoint within a block.
pub const PREFIX_UNIT: usize = 128;

/// The shallowest prefix hit whose suffix is chunked from the hit ([`hit_origin`]).
pub const HIT_ORIGIN_MIN: usize = 65_536;

/// Where a prefill counts its chunks from after a prefix hit of `cached` tokens in a context of `ctx` tokens (the
/// prompt without its last token): `Some(cached)` ([`crate::Model::prefill_replay_hit`], then
/// [`crate::Model::prefill_hit`]) or None, the absolute grid ([`crate::Model::prefill_replay`]). From the hit: a text
/// request (`image` false) with `cached` at least [`HIT_ORIGIN_MIN`], on the [`PREFIX_UNIT`] grid and off the
/// [`PREFIX_BLOCK`] grid, and at least one block of new tokens, when they make an even number of chunks whose last is
/// not too short for the tensor-unit attention. The two round differently, so the choice depends on the request and the
/// agreed hit alone, never on load, pacing or how the prefill is sliced.
pub fn hit_origin(cached: usize, ctx: usize, image: bool) -> Option<usize> {
    let eligible = !image
        && cached >= HIT_ORIGIN_MIN
        && cached.is_multiple_of(PREFIX_UNIT)
        && !cached.is_multiple_of(PREFIX_BLOCK)
        && ctx >= cached + PREFIX_BLOCK;
    if !eligible {
        return None;
    }
    let new = ctx - cached;
    // Chunks run in pairs, each hiding the other's rank sums. One left over runs without a partner and exposes its sums:
    // slower at 10,240 new tokens and no clear gain at 12,288 (2026-12-23, the prefill probe on both Macs: 129,024 cached,
    // pages warm, the halves in series). The grid always has more chunks: at least as many for the suffix, and the
    // replay's.
    let paired = new.div_ceil(PREFIX_BLOCK).is_multiple_of(2);
    // The tensor-unit attention decodes every compressed row up to the chunk's end, one per token at ratio 1, and only
    // takes a chunk with enough query rows for them (`takes_nax`). A shorter last chunk would fall back to the kernels
    // that round the softmax weights to bf16. A whole chunk is long enough at any context the model takes.
    let last = new % PREFIX_BLOCK;
    let last_fits = last == 0 || last * NAX_POOLED_ROWS_PER_QUERY as usize >= ctx;
    (paired && last_fits).then_some(cached)
}

/// A completed prefix-cache block, with no retained arrays. Read its bytes from the live cache at insert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockRange {
    pub start: usize,
    pub end: usize,
}

/// A prefill's results besides the cache.
#[derive(Default)]
pub struct Prefilled {
    /// The DSpark prompt taps, as [`crate::Model::prefill_taps`] returns them (empty unless asked for).
    pub taps: Vec<(i64, Array)>,
    /// The ranges of all complete new blocks, in order (empty unless asked for).
    pub blocks: Vec<BlockRange>,
}

/// A global-KV block decoded from the store's bytes, ready for [`Cache::from_blocks`].
#[derive(Clone)]
pub struct BlockState {
    pub start: usize,
    pub end: usize,
    /// (KV, index keys) for each KV source layer, in order.
    sources: Vec<[Array; 2]>,
}

/// Errs unless every compress ratio divides [`PREFIX_UNIT`] (no pending rows at a checkpoint).
pub fn check_unit(cfg: &Config) -> Result<()> {
    check_layout(cfg, PREFIX_UNIT)
}
pub(crate) fn check_layout(cfg: &Config, block: usize) -> Result<()> {
    ensure!(block > 0, "a block of 0 tokens");
    for l in 0..cfg.n_layers() {
        let r = cfg.ratio(l);
        ensure!(
            r == 0 || block.is_multiple_of(r),
            "layer {l}'s compress ratio {r} does not divide the {block}-token block"
        );
    }
    Ok(())
}

fn row_range(start: usize, end: usize, ratio: usize) -> Result<(i32, i32)> {
    ensure!(
        start.is_multiple_of(ratio) && end.is_multiple_of(ratio),
        "block [{start}, {end}) off its ratio {ratio}"
    );
    Ok((i32::try_from(start / ratio)?, i32::try_from(end / ratio)?))
}

fn widths(cfg: &Config) -> [i32; 2] {
    [
        packed_width(KV_PACKING, cfg.head_dim()),
        packed_width(INDEX_PACKING, cfg.index_head_dim()),
    ]
}

fn ratios(cfg: &Config) -> impl Iterator<Item = usize> + '_ {
    (0..cfg.n_layers()).map(|l| cfg.ratio(l)).filter(|&r| r > 0)
}

impl BlockState {
    /// The byte length of the block `[start, end)` for `cfg`.
    pub fn byte_len(cfg: &Config, start: usize, end: usize) -> Result<usize> {
        ensure!(start < end, "a block [{start}, {end})");
        let row_bytes = widths(cfg).iter().sum::<i32>() as usize;
        let mut n = 0;
        for r in ratios(cfg) {
            let (lo, hi) = row_range(start, end, r)?;
            n += (hi - lo) as usize * row_bytes;
        }
        Ok(n)
    }

    /// Decodes the bytes of `[start, end)`; rejects a payload of the wrong size for `cfg`.
    pub fn from_bytes(cfg: &Config, start: usize, end: usize, bytes: &[u8]) -> Result<Self> {
        Self::from_bytes_prefix(cfg, start, end, end, bytes)
    }

    /// Decodes only `[start, keep_end)` from a segment `[start, full_end)`. Both ends are absolute
    /// and ratio-aligned. Checks the complete payload size, then copies only the retained rows of
    /// each packed KV and index tensor: the retained rows are not a contiguous byte prefix.
    pub fn from_bytes_prefix(
        cfg: &Config,
        start: usize,
        full_end: usize,
        keep_end: usize,
        bytes: &[u8],
    ) -> Result<Self> {
        ensure!(
            start < keep_end && keep_end <= full_end,
            "cannot keep [{start}, {keep_end}) of block [{start}, {full_end})"
        );
        let want = Self::byte_len(cfg, start, full_end)?;
        ensure!(
            bytes.len() == want,
            "{} bytes for the block [{start}, {full_end}), expected {want}",
            bytes.len()
        );
        let [kw, iw] = widths(cfg);
        let mut at = 0;
        let mut take = |full: i32, keep: i32, width: i32| -> Result<Array> {
            let n = keep as usize * width as usize;
            let a = from_host_bytes(&bytes[at..at + n], &[1, keep, width], Dtype::U8)?;
            at += full as usize * width as usize;
            Ok(a)
        };
        let mut sources = Vec::new();
        for r in ratios(cfg) {
            let (lo, hi) = row_range(start, full_end, r)?;
            let (_, keep) = row_range(start, keep_end, r)?;
            let (full, keep) = (hi - lo, keep - lo);
            sources.push([take(full, keep, kw)?, take(full, keep, iw)?]);
        }
        Ok(Self {
            start,
            end: keep_end,
            sources,
        })
    }

    fn check(&self, cfg: &Config) -> Result<()> {
        let (start, end) = (self.start, self.end);
        ensure!(start < end, "a block [{start}, {end})");
        ensure!(
            self.sources.len() == ratios(cfg).count(),
            "wrong KV source count"
        );
        for (r, source) in ratios(cfg).zip(&self.sources) {
            let (lo, hi) = row_range(start, end, r)?;
            for (width, a) in widths(cfg).into_iter().zip(source) {
                ensure!(
                    a.dtype() == Dtype::U8 && a.shape() == [1, hi - lo, width],
                    "block [{start}, {end}) ratio {r}: invalid packed array {:?} {:?}",
                    a.dtype(),
                    a.shape()
                );
            }
        }
        Ok(())
    }
}

impl Cache {
    /// Read only the packed global rows for `[start, end)` from the current growth buffers. Each slice is
    /// dropped after its bytes are read; neither the result nor the prefill's [`BlockRange`] pins a buffer.
    pub fn read_block_bytes(&self, start: usize, end: usize) -> Result<Vec<u8>> {
        ensure!(start < end, "a block [{start}, {end})");
        let mut out = Vec::new();
        for lc in &self.layers {
            ensure!(
                end <= usize::try_from(lc.offset)?,
                "block end {end} past cache offset {}",
                lc.offset
            );
            if lc.ratio == 0 {
                continue;
            }
            let (lo, hi) = row_range(start, end, lc.ratio)?;
            for a in [lc.kv.view(), lc.index_k.view()] {
                let shape = a.shape();
                ensure!(
                    a.dtype() == Dtype::U8 && shape.len() == 3 && shape[0] == 1 && hi <= shape[1],
                    "block rows [{lo}, {hi}) outside packed cache {:?} {shape:?}",
                    a.dtype()
                );
                let slice = ops::slice(a, &[0, lo, 0], &[1, hi, shape[2]], &[1, 1, 1])?;
                out.extend(slice.to_vec::<u8>()?);
            }
        }
        Ok(out)
    }

    /// Restores only global KV and index rows from consecutive blocks starting at 0. Range boundaries
    /// must be ratio-aligned, so the final block may end off the block grid. Offsets are the last block's
    /// end; windows, pending rows, and Engram history are empty. Run [`crate::Model::prefill_replay`]
    /// before ordinary prefill or decode. No blocks gives a fresh cache instead.
    pub fn from_blocks(cfg: &Config, blocks: &[BlockState]) -> Result<Cache> {
        let mut cache = Cache::new(cfg);
        if blocks.is_empty() {
            return Ok(cache);
        }
        let mut end = 0;
        for b in blocks {
            ensure!(
                b.start == end,
                "a block [{}, {}) after position {end}",
                b.start,
                b.end
            );
            b.check(cfg)?;
            end = b.end;
        }
        let end = i32::try_from(end)?;
        let mut source = 0;
        for lc in &mut cache.layers {
            lc.offset = end;
            if lc.ratio == 0 {
                continue;
            }
            let join = |slot| -> Result<Grown> {
                let parts: Vec<&Array> = blocks.iter().map(|b| &b.sources[source][slot]).collect();
                let a = if let [one] = parts.as_slice() {
                    (*one).clone()
                } else {
                    ops::concatenate(&parts, 1)?
                };
                Ok(Grown::new(a))
            };
            lc.kv = join(0)?;
            lc.index_k = join(1)?;
            source += 1;
        }
        Ok(cache)
    }
}

#[cfg(test)]
mod tests;
