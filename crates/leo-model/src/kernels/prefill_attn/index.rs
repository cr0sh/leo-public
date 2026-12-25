//! The indexer's prefill kernels (`omlx:patches/deepseek_v41/kernels.py`, `K` below): index scores (the NAX
//! scorer `omlx_glm_dsa_indexer_scores_nax` after `deepseek_v41_unpack_index_keys`, or the native
//! `deepseek_v41_packed_index_mma`), the tile top-k (`deepseek_v41_tile_topk`, merged by
//! `deepseek_v41_sorted_topk_merge`) and `deepseek_v41_index_select` (from the decode census), which also takes the
//! place of stock's radix top-k.
//! Leo's own (`kernels/leo/`): candidate scores (layers after the candidate layer) on `leo_packed_index_nax_cand`, the
//! native kernel's scores bit for bit with its dot products on the NAX matmul, and `leo_index_block_max`, the block
//! maxima that `deepseek_v41_index_select` picks the candidate blocks from.
//!
//! Each kernel has a pure `*_spec` (its call as stock builds it) and a method on [`IndexKernels`] that calls it as
//! the stock Python function of the same name does. The selection pipeline around them (`packed_index_topk`,
//! `_radix_index_topk`, candidate layers) is `prefill/index.rs`.
//!
//! Not ported, because stock never reaches them with this model (refused instead): the sort-based top-k for more
//! than 2048 winners (`K._tile_topk` / `K._merge_topk` with `count > 2048`, the only users of the tile kernel's
//! explicit ids; `index_topk` is 512 and `candidate_topk_blocks` 2048), and the scalar `index` scorer (fewer than
//! 8 heads or `dim > 128`).

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, TArg, ops};

use super::{In, Spec, numel, u};
use crate::kernels::def::{KernelDef, check_tensor, kernel_file};

const UNPACK: KernelDef = KernelDef {
    name: "deepseek_v41_unpack_index_keys",
    inputs: &["keys", "rows"],
    outputs: &["out"],
    source: kernel_file!("omlx/prefill/deepseek_v41_unpack_index_keys.metal"),
    header: Some(kernel_file!("omlx/headers/fp4_fp8_decode.h")),
};

const NAX: KernelDef = KernelDef {
    name: "omlx_glm_dsa_indexer_scores_nax",
    inputs: &["q", "k", "w", "params"],
    outputs: &["out"],
    source: kernel_file!("omlx/prefill/omlx_glm_dsa_indexer_scores_nax.metal"),
    header: Some(kernel_file!("omlx/headers/mpp_tensor_ops.h")),
};

const MMA: KernelDef = KernelDef {
    name: "deepseek_v41_packed_index_mma",
    inputs: &["q", "keys", "weights", "candidates", "meta"],
    outputs: &["scores"],
    source: kernel_file!("omlx/prefill/deepseek_v41_packed_index_mma.metal"),
    header: Some(kernel_file!("omlx/headers/fp4_fp8_decode.h")),
};

/// Leo's candidate scorer (`kernels/leo/`): [`MMA`]'s candidate scores on the NAX matmul.
const NAX_CAND: KernelDef = KernelDef {
    name: "leo_packed_index_nax_cand",
    inputs: &["q", "keys", "weights", "candidates", "meta"],
    outputs: &["scores"],
    source: kernel_file!("leo/leo_packed_index_nax_cand.metal"),
    header: Some(kernel_file!("leo/leo_packed_index_nax_cand.h")),
};

const TILE: KernelDef = KernelDef {
    name: "deepseek_v41_tile_topk",
    inputs: &["scores", "ids", "meta"],
    outputs: &["selected_scores", "selected_ids"],
    source: kernel_file!("omlx/prefill/deepseek_v41_tile_topk.metal"),
    header: Some(kernel_file!("omlx/headers/fp4_fp8_decode.h")),
};

const MERGE: KernelDef = KernelDef {
    name: "deepseek_v41_sorted_topk_merge",
    inputs: &["a_scores", "a_ids", "b_scores", "b_ids", "meta"],
    outputs: &["selected_scores", "selected_ids"],
    source: kernel_file!("omlx/prefill/deepseek_v41_sorted_topk_merge.metal"),
    header: Some(kernel_file!("omlx/headers/fp4_fp8_decode.h")),
};

/// Leo's block maxima (`kernels/leo/`).
const BLOCK_MAX: KernelDef = KernelDef {
    name: "leo_index_block_max",
    inputs: &["scores", "meta"],
    outputs: &["maxima"],
    source: kernel_file!("leo/leo_index_block_max.metal"),
    header: None,
};

const SELECT: KernelDef = KernelDef {
    name: "deepseek_v41_index_select",
    inputs: &["scores", "cand", "meta"],
    outputs: &["ids"],
    source: kernel_file!("omlx/deepseek_v41_index_select.metal"),
    header: Some(kernel_file!("omlx/headers/score_key.h")),
};

/// The NAX scorer's head dimension and its warps per threadgroup (`indexer_nax._HEAD_DIM`, `_WM`, `_WN`).
const NAX_DIM: i32 = 128;
const NAX_WM: i32 = 2;
const NAX_WN: i32 = 2;
/// Query rows from which stock scores on the NAX scorer (`K._NAX_INDEX_MIN_ROWS`).
pub(crate) const NAX_MIN_ROWS: i32 = 64;
/// Query rows of one block of the NAX scorer: a shorter block costs as much.
pub(crate) const NAX_BLOCK_ROWS: i32 = 32;
/// The largest count the tile and merge kernels select (`K._tile_topk`, `K._merge_topk`: beyond it stock sorts).
pub(crate) const TILE_MAX_COUNT: i32 = 2048;

/// Bytes of one packed fp4 index key row: `dim / 2` code bytes, then `dim / 32` e8m0 scales.
pub(crate) fn key_row(dim: i32) -> i32 {
    dim / 2 + dim / 32
}

/// Python's `(a + b - 1) // b` for positive `b`.
fn ceil_div(a: i32, b: i32) -> i32 {
    (a + b - 1) / b
}

/// `deepseek_v41_unpack_index_keys` of `rows` packed keys (`K._nax_index_scores`).
pub(crate) fn unpack_spec(rows: i32, dim: i32) -> Result<Spec> {
    ensure!(
        rows > 0 && dim > 0 && dim % 32 == 0,
        "unpack: rows {rows} dim {dim}"
    );
    Ok(Spec {
        template: vec![("D", TArg::Int(dim))],
        grid: [u(numel(&[rows, dim])?), 1, 1],
        threadgroup: [256, 1, 1],
        inputs: vec![
            In::Array(vec![1, rows, key_row(dim)], Dtype::U8),
            In::I32(vec![rows]),
        ],
        outputs: vec![(vec![rows, dim], Dtype::BF16)],
    })
}

/// `omlx_glm_dsa_indexer_scores_nax` with `rounded=True` (`indexer_nax.indexer_scores_nax` as
/// `K._nax_index_scores` calls it): `s` query rows of `heads` heads against `p` keys; the query row `i` sits at
/// position `before + i` and key `j` is visible to it iff `(j + 1) * ratio - 1 <= before + i`.
pub(crate) fn nax_spec(s: i32, heads: i32, p: i32, before: i32, ratio: i32) -> Result<Spec> {
    ensure!(
        s > 0 && p > 0 && heads > 0 && ratio >= 1,
        "nax scores: {s} rows, {p} keys, {heads} heads, ratio {ratio}"
    );
    numel(&[s, p])?;
    let tg_x = ceil_div(p, 32 * NAX_WN);
    let tg_y = ceil_div(s, 32 * NAX_WM);
    Ok(Spec {
        template: vec![
            ("T", TArg::Dtype(Dtype::BF16)),
            ("O", TArg::Dtype(Dtype::F32)),
            ("ROUNDED", TArg::Bool(true)),
            ("WM", TArg::Int(NAX_WM)),
            ("WN", TArg::Int(NAX_WN)),
        ],
        grid: [u(tg_x * NAX_WM * NAX_WN * 32), u(tg_y), 1],
        threadgroup: [u(NAX_WM * NAX_WN * 32), 1, 1],
        inputs: vec![
            In::Array(vec![s, heads, NAX_DIM], Dtype::BF16),
            In::Array(vec![p, NAX_DIM], Dtype::BF16),
            In::Array(vec![s, heads], Dtype::F32),
            In::I32(vec![s, p, before, p, ratio, heads]),
        ],
        outputs: vec![(vec![s, p], Dtype::F32)],
    })
}

/// The geometry of a native score call (`K.packed_index_scores`' `index_mma` branch).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MmaArgs {
    /// Query rows, heads, head dim and the query dtype (`R`).
    pub rows: i32,
    pub heads: i32,
    pub dim: i32,
    pub dtype: Dtype,
    /// Key rows in the key buffer.
    pub keys: i32,
    /// Candidate columns per row, or `None` to score keys `0..keys`.
    pub candidates: Option<i32>,
    pub start: i32,
    pub ratio: i32,
    pub key_start: i32,
}

/// `deepseek_v41_packed_index_mma` (`K.packed_index_scores` without the NAX scorer).
pub(crate) fn mma_spec(a: &MmaArgs) -> Result<Spec> {
    ensure!(
        a.dim <= 128 && a.dim % 32 == 0 && a.heads >= 8,
        "native index scores: dim {} heads {}: only the index_mma kernel is ported (dim <= 128, >= 8 heads)",
        a.dim,
        a.heads
    );
    ensure!(
        a.rows > 0 && a.keys > 0 && a.ratio > 0 && a.start >= 0 && a.key_start >= 0,
        "native index scores: {a:?}"
    );
    let width = a.candidates.unwrap_or(a.keys);
    ensure!(width > 0, "native index scores: no candidates");
    numel(&[a.rows, width])?;
    let head_split = a.heads >= 32;
    let cols = if head_split { 16 } else { 32 };
    Ok(Spec {
        template: vec![
            ("D", TArg::Int(a.dim)),
            ("CANDIDATES", TArg::Bool(a.candidates.is_some())),
            ("HEAD_SPLIT", TArg::Bool(head_split)),
            ("HEADS", TArg::Int(a.heads)),
            ("RATIO", TArg::Int(a.ratio)),
            ("R", TArg::Dtype(a.dtype)),
        ],
        grid: [u(ceil_div(width, cols) * 128), u(a.rows), 1],
        threadgroup: [128, 1, 1],
        inputs: vec![
            In::Array(vec![1, a.rows, a.heads, a.dim], a.dtype),
            In::Array(vec![1, a.keys, key_row(a.dim)], Dtype::U8),
            In::Array(vec![1, a.rows, a.heads], Dtype::F32),
            match a.candidates {
                Some(m) => In::Array(vec![1, a.rows, m], Dtype::I32),
                None => In::I32(vec![0]),
            },
            In::I32(vec![a.heads, a.keys, width, a.start, a.ratio, a.key_start]),
        ],
        outputs: vec![(vec![1, a.rows, width], Dtype::F32)],
    })
}

/// Simdgroups per threadgroup of the candidate scorer (one query row; Q staged once) and 32-key tiles per
/// simdgroup: the fastest of 2/4/8 x 2..16 at 2048 rows x 4096 and 16384 candidates (one Mac).
const NAX_CAND_SG: i32 = 4;
const NAX_CAND_TILES: i32 = 8;

/// `leo_packed_index_nax_cand` (Leo's, `kernels/leo/`): [`mma_spec`]'s candidate call (bf16, `dim` [`NAX_DIM`],
/// 8 to 32 heads) on the NAX matmul, bit for bit.
pub(crate) fn nax_cand_spec(a: &MmaArgs) -> Result<Spec> {
    let (sg, tiles) = (NAX_CAND_SG, NAX_CAND_TILES);
    let m = a.candidates.unwrap_or(0);
    ensure!(
        a.dim == NAX_DIM && a.dtype == Dtype::BF16 && (8..=32).contains(&a.heads),
        "nax candidate scores: {a:?}"
    );
    ensure!(
        a.rows > 0 && a.keys >= 0 && m > 0 && a.ratio > 0 && a.start >= 0 && a.key_start >= 0,
        "nax candidate scores: {a:?}"
    );
    numel(&[a.rows, m])?;
    numel(&[a.keys, key_row(a.dim)])?;
    Ok(Spec {
        template: vec![
            ("HEADS", TArg::Int(a.heads)),
            ("RATIO", TArg::Int(a.ratio)),
            ("NSG", TArg::Int(sg)),
            ("TILES", TArg::Int(tiles)),
        ],
        grid: [u(ceil_div(m, 32 * tiles * sg) * sg * 32), u(a.rows), 1],
        threadgroup: [u(sg * 32), 1, 1],
        inputs: vec![
            In::Array(vec![1, a.rows, a.heads, a.dim], a.dtype),
            In::Array(vec![1, a.keys, key_row(a.dim)], Dtype::U8),
            In::Array(vec![1, a.rows, a.heads], Dtype::F32),
            In::Array(vec![1, a.rows, m], Dtype::I32),
            In::I32(vec![a.keys, m, a.start, a.key_start]),
        ],
        outputs: vec![(vec![1, a.rows, m], Dtype::F32)],
    })
}

/// The block maxima options of `K._tile_topk`: score blocks of `block_size` keys, ids from `offset`; with
/// `force_latest`, the block holding each row's newest visible key (`(start + row + 1) / ratio - 1`) wins.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TileArgs {
    pub offset: i32,
    pub block_size: i32,
    pub force_latest: bool,
    pub start: i32,
    pub ratio: i32,
}

impl TileArgs {
    /// Plain key top-k with ids from `offset` (block 1, nothing forced).
    pub(crate) fn keys(offset: i32) -> Self {
        Self {
            offset,
            block_size: 1,
            force_latest: false,
            start: 0,
            ratio: 1,
        }
    }
}

/// The geometry of one `K._tile_topk` call: `count` (clipped to the `width` blocks), tile size, tiles, threads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TileGeom {
    pub width: i32,
    pub count: i32,
    pub tile: i32,
    pub tiles: i32,
    pub threads: i32,
}

/// `K._tile_topk`'s geometry for `rows` query rows of `score_width` scores; `None` when nothing is selected.
pub(crate) fn tile_geom(
    rows: i32,
    score_width: i32,
    count: i32,
    block: i32,
) -> Result<Option<TileGeom>> {
    ensure!(
        rows > 0 && score_width >= 0 && count >= 0 && block > 0,
        "tile top-k: {rows} rows, width {score_width}, count {count}, block {block}"
    );
    let width = ceil_div(score_width, block);
    let count = count.min(width);
    if count == 0 {
        return Ok(None);
    }
    ensure!(
        count <= TILE_MAX_COUNT,
        "tile top-k of {count}: the sort-based path for more than {TILE_MAX_COUNT} is not ported"
    );
    let limit = if rows == 1 { 4096 } else { 1024.max(2 * count) };
    let tile = 32.max(next_pow2(width.min(limit)));
    let tiles = ceil_div(width, tile);
    Ok(Some(TileGeom {
        width,
        count,
        tile,
        tiles,
        threads: tile.min(256),
    }))
}

/// Python's `1 << (n - 1).bit_length()` for `n >= 1`.
fn next_pow2(n: i32) -> i32 {
    let n = u32::try_from(n.max(1)).expect("positive");
    i32::try_from(n.next_power_of_two()).expect("i32")
}

/// `deepseek_v41_tile_topk` (`K._tile_topk`, implicit ids).
pub(crate) fn tile_spec(rows: i32, score_width: i32, g: &TileGeom, t: &TileArgs) -> Result<Spec> {
    numel(&[rows, g.tiles, g.count])?;
    let out = vec![1, rows, g.tiles * g.count];
    Ok(Spec {
        template: vec![
            ("TILE", TArg::Int(g.tile)),
            ("EXPLICIT", TArg::Bool(false)),
            ("BLOCK", TArg::Int(t.block_size)),
            ("FORCE", TArg::Bool(t.force_latest)),
            ("THREADS", TArg::Int(g.threads)),
            ("RATIO", TArg::Int(t.ratio)),
        ],
        grid: [u(g.tiles * g.threads), u(rows), 1],
        threadgroup: [u(g.threads), 1, 1],
        inputs: vec![
            In::Array(vec![1, rows, score_width], Dtype::F32),
            In::I32(vec![0]),
            In::I32(vec![
                g.width,
                t.offset,
                score_width,
                t.start,
                t.ratio,
                g.count,
                g.tiles,
            ]),
        ],
        outputs: vec![(out.clone(), Dtype::F32), (out, Dtype::I32)],
    })
}

/// The merge fan-in of `K._merge_topk`.
fn fanin(count: i32) -> i32 {
    if count <= 512 { 4 } else { 2 }
}

/// `deepseek_v41_sorted_topk_merge` (`K._merge_topk`): two sorted runs of `na` and `nb` entries
/// (`runs == 0`), or `runs` sorted runs of `count` entries in `a` (= `b`, `na == nb == runs * count`) merged in
/// groups of the fan-in.
pub(crate) fn merge_spec(rows: i32, na: i32, nb: i32, runs: i32, count: i32) -> Result<Spec> {
    ensure!(
        rows > 0 && count > 0 && count <= TILE_MAX_COUNT && na > 0 && nb > 0 && runs >= 0,
        "merge top-k: {rows} rows, {na} + {nb}, {runs} runs, count {count}"
    );
    let f = fanin(count);
    let (groups, width) = if runs > 0 {
        ensure!(
            na == runs * count && nb == na,
            "grouped merge of {runs} runs of {count}: {na}, {nb}"
        );
        (ceil_div(runs, f), f * count)
    } else {
        (1, na + nb)
    };
    numel(&[rows, groups, count])?;
    let out = vec![1, rows, groups * count];
    Ok(Spec {
        template: vec![("GROUPED", TArg::Bool(runs > 0)), ("FANIN", TArg::Int(f))],
        grid: [u(ceil_div(width, 256) * 256), u(rows), u(groups)],
        threadgroup: [256, 1, 1],
        inputs: vec![
            In::Array(vec![1, rows, na], Dtype::F32),
            In::Array(vec![1, rows, na], Dtype::I32),
            In::Array(vec![1, rows, nb], Dtype::F32),
            In::Array(vec![1, rows, nb], Dtype::I32),
            In::I32(vec![na, nb, runs, count]),
        ],
        outputs: vec![(out.clone(), Dtype::F32), (out, Dtype::I32)],
    })
}

/// `leo_index_block_max` (Leo's, `kernels/leo/`) of `rows` rows of `n` bf16 scores: see
/// [`IndexKernels::block_max`].
pub(crate) fn block_max_spec(
    rows: i32,
    n: i32,
    block: i32,
    start: i32,
    ratio: i32,
) -> Result<Spec> {
    ensure!(
        rows > 0 && n > 0 && block > 0 && start >= 0 && ratio > 0,
        "block maxima: {rows} rows of {n}, block {block}, start {start}, ratio {ratio}"
    );
    numel(&[rows, n])?;
    let width = ceil_div(n, block);
    Ok(Spec {
        template: vec![("BLOCK", TArg::Int(block)), ("RATIO", TArg::Int(ratio))],
        grid: [u(width), u(rows), 1],
        threadgroup: [256, 1, 1],
        inputs: vec![
            In::Array(vec![1, rows, n], Dtype::BF16),
            In::I32(vec![n, start]),
        ],
        outputs: vec![(vec![1, rows, width], Dtype::BF16)],
    })
}

/// `deepseek_v41_index_select` (`K.index_select`): `count` of each row's `n` scores (fp32 or bf16), over candidates or
/// not.
pub(crate) fn select_spec(
    rows: i32,
    n: i32,
    count: i32,
    candidates: bool,
    scores: Dtype,
) -> Result<Spec> {
    ensure!(
        rows > 0 && n > 0 && count > 0,
        "index_select: {rows} rows, {count} of {n}"
    );
    numel(&[rows, n])?;
    Ok(Spec {
        template: vec![("CAND", TArg::Bool(candidates))],
        grid: [u(numel(&[1024, rows])?), 1, 1],
        threadgroup: [1024, 1, 1],
        inputs: vec![
            In::Array(vec![1, rows, n], scores),
            if candidates {
                In::Array(vec![1, rows, n], Dtype::I32)
            } else {
                In::I32(vec![0; 8])
            },
            In::U32(vec![u(n), u(count), 0, 0, 0, 0, 0, 0]),
        ],
        outputs: vec![(vec![1, rows, count], Dtype::I32)],
    })
}

/// Fails unless `a` has rank 3 with batch 1, returning its other two dimensions.
fn rows_cols(what: &str, a: &Array) -> Result<(i32, i32)> {
    let s = a.shape();
    ensure!(
        s.len() == 3 && s[0] == 1,
        "{what}: shape {s:?}, expected [1, rows, n]"
    );
    Ok((s[1], s[2]))
}

/// The query geometry `K.packed_index_scores` checks: (rows, heads, dim) of q `[1, L, H, D]`, with weights
/// `[1, L, H]` fp32.
fn query_geom(q: &Array, weights: &Array) -> Result<(i32, i32, i32)> {
    let s = q.shape();
    ensure!(
        s.len() == 4 && s[0] == 1 && s[3] % 32 == 0 && s[1] > 0 && s[2] > 0 && s[3] > 0,
        "index scores: q {s:?}, expected one request with 32-aligned heads"
    );
    let (rows, heads, dim) = (s[1], s[2], s[3]);
    check_tensor(
        "index scores: weights",
        weights,
        &[1, rows, heads],
        Dtype::F32,
    )?;
    Ok((rows, heads, dim))
}

/// [`query_geom`] and the number of packed keys `[1, N, D/2 + D/32]` u8.
fn packed_geom(q: &Array, keys: &Array, weights: &Array) -> Result<(i32, i32, i32, i32)> {
    let (rows, heads, dim) = query_geom(q, weights)?;
    let k = keys.shape();
    ensure!(
        k.len() == 3 && k[0] == 1 && k[2] == key_row(dim) && keys.dtype() == Dtype::U8,
        "index scores: keys {k:?} {:?}, expected [1, n, {}] u8",
        keys.dtype(),
        key_row(dim)
    );
    Ok((rows, heads, dim, k[1]))
}

/// The indexer's kernels, built once and shared by every layer.
pub(crate) struct IndexKernels {
    unpack: MetalKernel,
    nax: MetalKernel,
    mma: MetalKernel,
    nax_cand: MetalKernel,
    tile: MetalKernel,
    merge: MetalKernel,
    block_max: MetalKernel,
    select: MetalKernel,
}

impl IndexKernels {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            unpack: UNPACK.build()?,
            nax: NAX.build()?,
            mma: MMA.build()?,
            nax_cand: NAX_CAND.build()?,
            tile: TILE.build()?,
            merge: MERGE.build()?,
            block_max: BLOCK_MAX.build()?,
            select: SELECT.build()?,
        })
    }

    /// `K.packed_index_scores`: fp32 scores `[1, L, width]` of the query rows `q` (`[1, L, H, D]`, row `i` at
    /// position `start + i`, weights `[1, L, H]` fp32) against the packed keys `keys` (`[1, N, D/2 + D/32]`, key
    /// `j` being key `key_start + j` of the layer), over every key or over `candidates` (`[1, L, M]` i32 key ids,
    /// -1 for none); invisible keys score -inf. Stock's scorer choice: the NAX scorer for `D == 128`, at least
    /// [`NAX_MIN_ROWS`] bf16 rows and no candidates (Leo runs on M5, where `nax_indexer_available()` holds), else
    /// the native kernel. Candidates (bf16, `D == 128`, 8 to 32 heads) go to [`Self::nax_cand_scores`], the
    /// native kernel's scores bit for bit.
    #[allow(
        clippy::too_many_arguments,
        reason = "K.packed_index_scores' arguments"
    )]
    pub(crate) fn scores(
        &self,
        q: &Array,
        keys: &Array,
        weights: &Array,
        start: i32,
        ratio: i32,
        candidates: Option<&Array>,
        key_start: i32,
    ) -> Result<Array> {
        let (rows, heads, dim, n) = packed_geom(q, keys, weights)?;
        let bf16_nax = dim == NAX_DIM && q.dtype() == Dtype::BF16;
        match candidates {
            None if bf16_nax && rows >= NAX_MIN_ROWS && n > 0 => {
                let unpacked = self.unpack_keys(keys)?;
                self.nax_scores(q, &unpacked, weights, start, ratio, key_start)
            }
            Some(c) if bf16_nax && (8..=32).contains(&heads) => {
                self.nax_cand_scores(q, keys, weights, start, ratio, c, key_start)
            }
            _ => self.native_scores(q, keys, weights, start, ratio, candidates, key_start),
        }
    }

    /// `K._nax_index_scores` after its unpacking: the NAX scorer on keys that [`Self::unpack_keys`] unpacked (`[N, D]`,
    /// at least one), for any number of rows (see [`Self::scores`] for the other arguments). Its head sum runs in head
    /// order; the native kernel's is a tree, so the two differ in the last bits.
    pub(crate) fn nax_scores(
        &self,
        q: &Array,
        unpacked: &Array,
        weights: &Array,
        start: i32,
        ratio: i32,
        key_start: i32,
    ) -> Result<Array> {
        let (rows, heads, dim) = query_geom(q, weights)?;
        ensure!(
            dim == NAX_DIM && q.dtype() == Dtype::BF16,
            "nax scores: dim {dim} {:?}, expected {NAX_DIM} bf16",
            q.dtype()
        );
        ensure!(
            ratio > 0 && start >= 0 && key_start >= 0,
            "nax scores: start {start} ratio {ratio} key_start {key_start}"
        );
        let n = unpacked.shape()[0];
        let spec = nax_spec(rows, heads, n, start - key_start * ratio, ratio)?;
        let q3 = ops::reshape(q, &[rows, heads, dim])?;
        let w2 = ops::reshape(weights, &[rows, heads])?;
        let [s] = spec.call_n(&self.nax, &[&q3, unpacked, &w2])?;
        ops::reshape(&s, &[1, rows, n])
    }

    /// [`Self::native_scores`] over `candidates` on Leo's NAX candidate scorer (bf16 queries, `D == 128`, 8 to 32
    /// heads): the same scores bit for bit, the dot products on the NAX matmul with Q staged once per query row.
    #[allow(
        clippy::too_many_arguments,
        reason = "K.packed_index_scores' arguments"
    )]
    pub(crate) fn nax_cand_scores(
        &self,
        q: &Array,
        keys: &Array,
        weights: &Array,
        start: i32,
        ratio: i32,
        candidates: &Array,
        key_start: i32,
    ) -> Result<Array> {
        let (rows, heads, dim, n) = packed_geom(q, keys, weights)?;
        let (r, m) = rows_cols("index scores: candidates", candidates)?;
        ensure!(
            r == rows,
            "index scores: candidates for {r} rows, q has {rows}"
        );
        if m == 0 {
            return ops::zeros(&[1, rows, 0], Dtype::F32);
        }
        let spec = nax_cand_spec(&MmaArgs {
            rows,
            heads,
            dim,
            dtype: q.dtype(),
            keys: n,
            candidates: Some(m),
            start,
            ratio,
            key_start,
        })?;
        let [s] = spec.call_n(&self.nax_cand, &[q, keys, weights, candidates])?;
        Ok(s)
    }

    /// `deepseek_v41_unpack_index_keys`: packed keys `[1, N, D/2 + D/32]` as bf16 `[N, D]` (exact: fp4 values
    /// with power-of-two scales).
    pub(crate) fn unpack_keys(&self, keys: &Array) -> Result<Array> {
        let (n, row) = rows_cols("unpack index keys", keys)?;
        ensure!(row % 17 == 0, "unpack index keys: row width {row}");
        let spec = unpack_spec(n, row / 17 * 32)?;
        let [out] = spec.call_n(&self.unpack, &[keys])?;
        Ok(out)
    }

    /// `K.packed_index_scores` on the native `index_mma` kernel (see [`Self::scores`] for the arguments).
    #[allow(
        clippy::too_many_arguments,
        reason = "K.packed_index_scores' arguments"
    )]
    pub(crate) fn native_scores(
        &self,
        q: &Array,
        keys: &Array,
        weights: &Array,
        start: i32,
        ratio: i32,
        candidates: Option<&Array>,
        key_start: i32,
    ) -> Result<Array> {
        let (rows, heads, dim, n) = packed_geom(q, keys, weights)?;
        let m = match candidates {
            Some(c) => {
                let (r, m) = rows_cols("index scores: candidates", c)?;
                ensure!(
                    r == rows,
                    "index scores: candidates for {r} rows, q has {rows}"
                );
                Some(m)
            }
            None => None,
        };
        if m.unwrap_or(n) == 0 {
            return ops::zeros(&[1, rows, 0], Dtype::F32);
        }
        let spec = mma_spec(&MmaArgs {
            rows,
            heads,
            dim,
            dtype: q.dtype(),
            keys: n,
            candidates: m,
            start,
            ratio,
            key_start,
        })?;
        let [s] = match candidates {
            Some(c) => spec.call_n(&self.mma, &[q, keys, weights, c])?,
            None => spec.call_n(&self.mma, &[q, keys, weights])?,
        };
        Ok(s)
    }

    /// `K._tile_topk` (implicit ids): each row's top `count` blocks of `scores` (`[1, L, n]` fp32), as
    /// `(values, ids)` `[1, L, min(count, blocks)]`, sorted by value descending, ties to the lower id; a run past
    /// the row's real entries holds -inf / `i32::MAX`.
    pub(crate) fn tile_topk(
        &self,
        scores: &Array,
        count: i32,
        t: &TileArgs,
    ) -> Result<(Array, Array)> {
        let (rows, n) = rows_cols("tile top-k", scores)?;
        check_tensor("tile top-k scores", scores, &[1, rows, n], Dtype::F32)?;
        let Some(g) = tile_geom(rows, n, count, t.block_size)? else {
            return Ok((
                ops::zeros(&[1, rows, 0], Dtype::F32)?,
                ops::zeros(&[1, rows, 0], Dtype::I32)?,
            ));
        };
        let [mut values, mut ids] = tile_spec(rows, n, &g, t)?.call_n(&self.tile, &[scores])?;
        let mut tiles = g.tiles;
        while tiles > 1 {
            let w = tiles * g.count;
            let [v, i] = merge_spec(rows, w, w, tiles, g.count)?
                .call_n(&self.merge, &[&values, &ids, &values, &ids])?;
            (values, ids) = (v, i);
            tiles = ceil_div(tiles, fanin(g.count));
        }
        Ok((values, ids))
    }

    /// `K._merge_topk` of two sorted runs `a`, `b` (`(values, ids)` `[1, L, na]`, `[1, L, nb]`): the top `count`
    /// of both, sorted, ties to the lower id (an equal entry of `a` first).
    pub(crate) fn merge_topk(
        &self,
        a: (&Array, &Array),
        b: (&Array, &Array),
        count: i32,
    ) -> Result<(Array, Array)> {
        let (rows, na) = rows_cols("merge top-k a", a.0)?;
        let (_, nb) = rows_cols("merge top-k b", b.0)?;
        let [v, i] =
            merge_spec(rows, na, nb, 0, count)?.call_n(&self.merge, &[a.0, a.1, b.0, b.1])?;
        Ok((v, i))
    }

    /// The bf16 maxima `[1, L, ceil(n / block)]` of each `block` scores (`[1, L, n]` bf16) of a row at position
    /// `start + row`; the block of the row's newest visible key, `(start + row + 1) / ratio - 1`, is +inf. The candidate
    /// blocks are [`Self::index_select`] of them: those of [`Self::tile_topk`] with `force_latest`.
    pub(crate) fn block_max(
        &self,
        scores: &Array,
        block: i32,
        start: i32,
        ratio: i32,
    ) -> Result<Array> {
        let (rows, n) = rows_cols("block maxima", scores)?;
        let [max] =
            block_max_spec(rows, n, block, start, ratio)?.call_n(&self.block_max, &[scores])?;
        Ok(max)
    }

    /// `K.index_select`: each row's top `count` of `scores` (`[1, L, n]` fp32 or bf16) as the selection pipelines give
    /// it: -1 for every selected -inf score and every slot past `n` first, then the selected ids ascending
    /// (positions, or `candidates[position]` with `candidates` `[1, L, n]` i32), ties to the lower position.
    pub(crate) fn index_select(
        &self,
        scores: &Array,
        count: i32,
        candidates: Option<&Array>,
    ) -> Result<Array> {
        let (rows, n) = rows_cols("index_select", scores)?;
        if n == 0 || count == 0 {
            return ops::full(&[1, rows, count], -1.0, Dtype::I32);
        }
        let spec = select_spec(rows, n, count, candidates.is_some(), scores.dtype())?;
        let [ids] = match candidates {
            Some(c) => spec.call_n(&self.select, &[scores, c])?,
            None => spec.call_n(&self.select, &[scores])?,
        };
        Ok(ids)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::dspark::verify::tests::raw;
    use crate::kernels::census::{self, in_ints, in_shape, out_shape, tbool, tint};
    use serde_json::Value;

    // ---- stock's radix top-k, the reference of `index_select` on the keys' scores ----

    const RADIX: KernelDef = KernelDef {
        name: "deepseek_v41_radix_topk",
        inputs: &["scores", "meta"],
        outputs: &["ids"],
        source: kernel_file!("omlx/prefill/deepseek_v41_radix_topk.metal"),
        header: Some(kernel_file!("omlx/headers/score_key.h")),
    };

    /// `deepseek_v41_radix_topk` (`K._radix_topk`): the unordered ids of each row's top `count` of `n` scores.
    fn radix_spec(rows: i32, n: i32, count: i32) -> Result<Spec> {
        ensure!(
            rows > 0 && count > 0 && count <= n,
            "radix top-k: {rows} rows, top {count} of {n}"
        );
        numel(&[rows, n])?;
        Ok(Spec {
            template: vec![],
            grid: [u(numel(&[256, rows])?), 1, 1],
            threadgroup: [256, 1, 1],
            inputs: vec![
                In::Array(vec![1, rows, n], Dtype::F32),
                In::U32(vec![u(count)]),
            ],
            outputs: vec![(vec![1, rows, count], Dtype::I32)],
        })
    }

    pub(crate) struct Radix(MetalKernel);

    impl Radix {
        pub(crate) fn new() -> Self {
            Self(RADIX.build().unwrap())
        }

        /// `K._radix_topk`: the ids `[1, L, count]` of each row's top `count` scores (`[1, L, n]` fp32), ties to the
        /// lower id, in **atomic (unordered) order**: only the set per row is deterministic. Sort before any use.
        fn topk(&self, scores: &Array, count: i32) -> Array {
            let (rows, n) = rows_cols("radix top-k", scores).unwrap();
            let spec = radix_spec(rows, n, count).unwrap();
            let [ids] = spec.call_n(&self.0, &[scores]).unwrap();
            ids
        }

        /// `_radix_index_topk`'s selection of one scored group: `sort(where(score(id) > -inf, id, -1))` of
        /// [`Self::topk`]; deterministic.
        pub(crate) fn select(&self, scores: &Array, count: i32) -> Array {
            let ids = self.topk(scores, count);
            let picked = ops::take_along_axis(scores, &ids, -1).unwrap();
            let lowest = Array::from_slice(&[f32::NEG_INFINITY], &[1]);
            let valid = ops::greater(&picked, &lowest).unwrap();
            let minus = Array::from_slice(&[-1i32], &[1]);
            ops::sort(&ops::where_(&valid, &ids, &minus).unwrap(), -1).unwrap()
        }
    }

    // ---- manifest conformance (no GPU) ----

    #[test]
    fn kernels_match_manifests() {
        for d in [&UNPACK, &NAX, &MMA, &TILE, &MERGE, &RADIX] {
            census::check_def(census::prefill(), d);
        }
        census::check_def(census::decode(), &SELECT);
        // the prefill census's own copies of decode kernels are the same text as the decode census's
        let m = census::decode();
        for (d, decode_key) in [(&MMA, MMA.name), (&TILE, TILE.name)] {
            assert_eq!(
                census::prefill()["kernels"][d.name]["sha256"],
                m["kernels"][decode_key]["sha256"],
                "{}",
                d.name
            );
        }
    }

    fn at(call: &Value) -> &str {
        call["at"][0].as_str().unwrap_or("?")
    }

    #[test]
    fn unpack_calls_match() {
        for c in census::prefill_calls(UNPACK.name) {
            let k = in_shape(c, "keys");
            census::check_call(&UNPACK, &unpack_spec(k[1], tint(c, "D")).unwrap(), c);
        }
    }

    #[test]
    fn nax_calls_match() {
        for c in census::prefill_calls(NAX.name) {
            let q = in_shape(c, "q");
            let p = in_shape(c, "k")[0];
            let params = in_ints(c, "params");
            // K._nax_index_scores: before = start - key_start * ratio, pool_len = the keys passed
            let (start, ratio) = (params[2], params[4]);
            assert_eq!(params[3], p, "{}: pool_len", at(c));
            let spec = nax_spec(q[0], q[1], p, start, ratio).unwrap();
            census::check_call(&NAX, &spec, c);
        }
    }

    #[test]
    fn mma_calls_match() {
        for c in census::prefill_calls(MMA.name) {
            let q = in_shape(c, "q");
            let meta = in_ints(c, "meta");
            let cand = tbool(c, "CANDIDATES").then(|| in_shape(c, "candidates")[2]);
            let a = MmaArgs {
                rows: q[1],
                heads: q[2],
                dim: q[3],
                dtype: Dtype::BF16,
                keys: in_shape(c, "keys")[1],
                candidates: cand,
                start: meta[3],
                ratio: meta[4],
                key_start: meta[5],
            };
            census::check_call(&MMA, &mma_spec(&a).unwrap(), c);
        }
    }

    /// The tile calls of `K._tile_topk`, rebuilt from the selection's own arguments: `index_topk` (512) for key
    /// top-k (block 1), `candidate_topk_blocks` (2048) for block maxima, which `tile_geom` clips to the width.
    #[test]
    fn tile_calls_match() {
        for c in census::prefill_calls(TILE.name) {
            let s = in_shape(c, "scores");
            let meta = in_ints(c, "meta");
            let block = tint(c, "BLOCK");
            let t = TileArgs {
                offset: meta[1],
                block_size: block,
                force_latest: tbool(c, "FORCE"),
                start: meta[3],
                ratio: meta[4],
            };
            let requested = if block == 1 { 512 } else { 2048 };
            let g = tile_geom(s[1], s[2], requested, block).unwrap().unwrap();
            census::check_call(&TILE, &tile_spec(s[1], s[2], &g, &t).unwrap(), c);
        }
    }

    #[test]
    fn merge_calls_match() {
        for c in census::prefill_calls(MERGE.name) {
            let meta = in_ints(c, "meta");
            let rows = in_shape(c, "a_scores")[1];
            let spec = merge_spec(rows, meta[0], meta[1], meta[2], meta[3]).unwrap();
            census::check_call(&MERGE, &spec, c);
        }
        // a grouped call is the merge round of a tile call: [1, 512, 2048] scores in two tiles of 512 winners
        let g = tile_geom(512, 2048, 512, 1).unwrap().unwrap();
        assert_eq!((g.tiles, g.count), (2, 512));
    }

    #[test]
    fn radix_calls_match() {
        for c in census::prefill_calls(RADIX.name) {
            let s = in_shape(c, "scores");
            let count = out_shape(c, 0)[2];
            census::check_call(&RADIX, &radix_spec(s[1], s[2], count).unwrap(), c);
            assert_eq!(c["outputs"][0]["unordered"], true, "{}", at(c));
        }
        assert_eq!(
            census::prefill()["parts"]["prefill"]["unordered_outputs"][RADIX.name],
            serde_json::json!(["ids"])
        );
    }

    #[test]
    fn select_calls_match() {
        for c in census::calls(census::decode(), "decode", SELECT.name) {
            let s = in_shape(c, "scores");
            let count = out_shape(c, 0)[2];
            let cand = tbool(c, "CAND");
            let spec = select_spec(s[1], s[2], count, cand, Dtype::F32).unwrap();
            census::check_call(&SELECT, &spec, c);
        }
    }

    #[test]
    fn unported_paths_are_refused() {
        assert!(tile_geom(4, 8192, 4096, 1).is_err());
        assert!(merge_spec(4, 4096, 4096, 0, 4096).is_err());
        let mut a = MmaArgs {
            rows: 4,
            heads: 4,
            dim: 128,
            dtype: Dtype::BF16,
            keys: 16,
            candidates: None,
            start: 0,
            ratio: 1,
            key_start: 0,
        };
        assert!(mma_spec(&a).is_err());
        a.heads = 8;
        a.dim = 256;
        assert!(mma_spec(&a).is_err());
        // the NAX candidate scorer: bf16, dim 128, 8 to 32 heads, candidates only
        a.dim = 128;
        a.candidates = Some(48);
        assert!(nax_cand_spec(&a).is_ok());
        for (heads, dim, dtype, cand) in [
            (64, 128, Dtype::BF16, Some(48)),
            (8, 96, Dtype::BF16, Some(48)),
            (8, 128, Dtype::F32, Some(48)),
            (8, 128, Dtype::BF16, None),
        ] {
            let b = MmaArgs {
                heads,
                dim,
                dtype,
                candidates: cand,
                ..a
            };
            assert!(nax_cand_spec(&b).is_err(), "{b:?}");
        }
    }

    // ---- CPU references ----

    /// splitmix64.
    pub(crate) struct Rng(pub(crate) u64);

    impl Rng {
        pub(crate) fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        pub(crate) fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        pub(crate) fn f32(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        }
    }

    /// float → bf16 → float, round to nearest even (finite inputs).
    fn bf16r(x: f32) -> f32 {
        let b = x.to_bits();
        f32::from_bits(b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
    }

    const FP4: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

    fn fp4(code: u8) -> f32 {
        (if code & 8 != 0 { -1.0 } else { 1.0 }) * FP4[usize::from(code & 7)]
    }

    /// Random packed fp4 keys `[n, D/2 + D/32]` (scales 2^-2 .. 2^2) and their values `[n, D]`.
    fn random_keys(r: &mut Rng, n: usize, dim: usize) -> (Vec<u8>, Vec<f32>) {
        let row = dim / 2 + dim / 32;
        let mut packed = vec![0u8; n * row];
        let mut values = vec![0f32; n * dim];
        for j in 0..n {
            let scales: Vec<u8> = (0..dim / 32).map(|_| 125 + r.below(5) as u8).collect();
            for (g, &s) in scales.iter().enumerate() {
                packed[j * row + dim / 2 + g] = s;
            }
            for d in 0..dim {
                let code = r.below(16) as u8;
                packed[j * row + d / 2] |= code << ((d % 2) * 4);
                values[j * dim + d] = fp4(code) * 2f32.powi(i32::from(scales[d / 32]) - 127);
            }
        }
        (packed, values)
    }

    /// Random fp4-valued queries (`[L, H, D]`, power-of-two scales 2^-2 .. 2^1 per 32 values): what the indexer's
    /// fp4 act-quant produces, exact in bf16, so every dot product is exact in fp32 in any order.
    pub(crate) fn random_q(r: &mut Rng, n: usize) -> Vec<f32> {
        let mut v = vec![0f32; n];
        for g in v.chunks_mut(32) {
            let s = 2f32.powi(r.below(4) as i32 - 2);
            for x in g {
                *x = fp4(r.below(16) as u8) * s;
            }
        }
        v
    }

    struct ScoreCase {
        rows: usize,
        heads: usize,
        dim: usize,
        n: usize,
        q: Vec<f32>,
        k: Vec<f32>,
        packed: Vec<u8>,
        w: Vec<f32>,
    }

    impl ScoreCase {
        fn new(seed: u64, rows: usize, heads: usize, n: usize) -> Self {
            let dim = 128;
            let mut r = Rng(seed);
            let (packed, k) = random_keys(&mut r, n, dim);
            let q = random_q(&mut r, rows * heads * dim);
            // weights over 2^-20 .. 2^10: the fp32 head sums then round, so their order shows in the result
            let w = (0..rows * heads)
                .map(|_| r.f32() * 2f32.powi(r.below(31) as i32 - 20))
                .collect();
            Self {
                rows,
                heads,
                dim,
                n,
                q,
                k,
                packed,
                w,
            }
        }

        fn arrays(&self) -> (Array, Array, Array) {
            let (l, h, d) = (self.rows as i32, self.heads as i32, self.dim as i32);
            let q = ops::astype(&Array::from_slice(&self.q, &[1, l, h, d]), Dtype::BF16).unwrap();
            let keys = Array::from_slice(&self.packed, &[1, self.n as i32, key_row(d)]);
            let w = Array::from_slice(&self.w, &[1, l, h]);
            (q, keys, w)
        }

        /// The rounded per-head term `bf16(relu(bf16(q·k)) * w)` of row `i`, head `h`, key `j`.
        fn term(&self, i: usize, h: usize, j: usize) -> f32 {
            let d = self.dim;
            let qrow = &self.q[(i * self.heads + h) * d..][..d];
            let dot: f32 = qrow
                .iter()
                .zip(&self.k[j * d..][..d])
                .map(|(a, b)| a * b)
                .sum();
            bf16r(bf16r(dot).max(0.0) * self.w[i * self.heads + h])
        }

        /// The NAX scorer: heads summed in order, from 0.
        fn nax(&self, i: usize, j: usize) -> f32 {
            let mut acc = 0f32;
            for h in 0..self.heads {
                acc += self.term(i, h, j);
            }
            bf16r(acc)
        }

        /// The index_mma kernel: per 8-head group a pairwise tree, groups summed in the kernel's order.
        fn native(&self, i: usize, j: usize) -> f32 {
            let tree = |g: usize| -> f32 {
                let v: Vec<f32> = (g..g + 8)
                    .map(|h| {
                        if h < self.heads {
                            self.term(i, h, j)
                        } else {
                            0.0
                        }
                    })
                    .collect();
                ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]))
            };
            if self.heads >= 32 {
                let half = |first: usize| {
                    let mut t = 0f32;
                    let mut g = first;
                    while g < self.heads {
                        t += tree(g);
                        g += 16;
                    }
                    t
                };
                bf16r(half(0) + half(8))
            } else {
                let mut t = 0f32;
                let mut g = 0;
                while g < self.heads {
                    t += tree(g);
                    g += 8;
                }
                bf16r(t)
            }
        }
    }

    /// The expected scores `[rows, cols]`: `f(i, key)` where key `key_start + col` (or the candidate) is visible
    /// to row `i` at position `start + i`, else -inf.
    #[allow(clippy::too_many_arguments)]
    fn expect_scores(
        c: &ScoreCase,
        start: usize,
        ratio: usize,
        key_start: usize,
        cand: Option<(&[i32], usize)>,
        f: impl Fn(usize, usize) -> f32,
    ) -> Vec<f32> {
        let cols = cand.map_or(c.n, |(_, m)| m);
        let mut out = vec![0f32; c.rows * cols];
        for i in 0..c.rows {
            let visible = (start + i + 1) / ratio;
            for col in 0..cols {
                let row = cand.map_or(col as i64, |(ids, m)| i64::from(ids[i * m + col]));
                let ok = row >= 0 && (row as usize) < c.n && row as usize + key_start < visible;
                out[i * cols + col] = if ok {
                    f(i, row as usize)
                } else {
                    f32::NEG_INFINITY
                };
            }
        }
        out
    }

    fn assert_bits_eq(what: &str, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        let bad = got
            .iter()
            .zip(want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        if bad > 0 {
            let i = got
                .iter()
                .zip(want)
                .position(|(a, b)| a.to_bits() != b.to_bits())
                .unwrap();
            panic!(
                "{what}: {bad} of {} differ, first at {i}: {} vs {}",
                got.len(),
                got[i],
                want[i]
            );
        }
    }

    /// The order the top-k kernels sort by: value descending (-0 == +0), then id ascending.
    fn key(x: f32) -> u32 {
        let u = (if x == 0.0 { 0.0f32 } else { x }).to_bits();
        if u & 0x8000_0000 != 0 {
            !u
        } else {
            u ^ 0x8000_0000
        }
    }

    /// The top `count` (value, id) of a row, sorted by value descending, ties to the lower id.
    fn cpu_topk(row: &[f32], ids: impl Fn(usize) -> i32, count: usize) -> Vec<(f32, i32)> {
        let mut v: Vec<(f32, i32)> = row.iter().enumerate().map(|(i, &x)| (x, ids(i))).collect();
        v.sort_by(|a, b| key(b.0).cmp(&key(a.0)).then(a.1.cmp(&b.1)));
        v.truncate(count);
        v
    }

    // ---- GPU tests ----

    #[test]
    fn unpack_keys_exact() {
        let _gpu = leo_mlx::test::gpu_lock();
        let k = IndexKernels::new().unwrap();
        let (packed, values) = random_keys(&mut Rng(1), 300, 128);
        let keys = Array::from_slice(&packed, &[1, 300, 68]);
        let out = k.unpack_keys(&keys).unwrap();
        let got = ops::astype(&out, Dtype::F32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert_bits_eq("unpack", &got, &values);
    }

    /// The NAX scorer equals its CPU reference bit for bit, at a ratio-2 layer with a key offset, rows and keys
    /// that are not multiples of the 64 × 64 output blocks.
    #[test]
    fn nax_scores_exact() {
        let _gpu = leo_mlx::test::gpu_lock();
        let k = IndexKernels::new().unwrap();
        let c = ScoreCase::new(2, 100, 32, 150);
        let (q, keys, w) = c.arrays();
        for (start, ratio, key_start) in [(0usize, 2usize, 0usize), (200, 2, 40), (37, 1, 0)] {
            let s = k
                .scores(
                    &q,
                    &keys,
                    &w,
                    start as i32,
                    ratio as i32,
                    None,
                    key_start as i32,
                )
                .unwrap();
            assert_eq!(s.shape(), vec![1, 100, 150]);
            let want = expect_scores(&c, start, ratio, key_start, None, |i, j| c.nax(i, j));
            assert!(want.iter().any(|x| x.is_finite()) && want.iter().any(|x| x.is_infinite()));
            assert_bits_eq(
                &format!("nax start {start} ratio {ratio} key_start {key_start}"),
                &s.to_vec::<f32>().unwrap(),
                &want,
            );
        }
    }

    /// The native scorer equals its CPU reference bit for bit: below the NAX row minimum (stock's choice), with a
    /// key offset, and over candidates with -1 and out-of-range ids (head split and not).
    #[test]
    fn native_scores_exact() {
        let _gpu = leo_mlx::test::gpu_lock();
        let k = IndexKernels::new().unwrap();
        for heads in [32usize, 8] {
            let c = ScoreCase::new(3 + heads as u64, 40, heads, 90);
            let (q, keys, w) = c.arrays();
            // rows < 64: stock's scores() takes the native kernel
            let (start, ratio, key_start) = (100usize, 2usize, 20usize);
            let s = k
                .scores(
                    &q,
                    &keys,
                    &w,
                    start as i32,
                    ratio as i32,
                    None,
                    key_start as i32,
                )
                .unwrap();
            let want = expect_scores(&c, start, ratio, key_start, None, |i, j| c.native(i, j));
            assert_bits_eq(
                &format!("native {heads} heads"),
                &s.to_vec::<f32>().unwrap(),
                &want,
            );
            // candidates (block ids × 8 + arange, -1 kept), some beyond the keys
            let m = 48usize;
            let mut r = Rng(9);
            let cand: Vec<i32> = (0..c.rows * m)
                .map(|_| match r.below(10) {
                    0 => -1,
                    1 => 95 + r.below(10) as i32,
                    _ => r.below(90) as i32,
                })
                .collect();
            let ca = Array::from_slice(&cand, &[1, c.rows as i32, m as i32]);
            let s = k.scores(&q, &keys, &w, 60, 1, Some(&ca), 0).unwrap();
            let want = expect_scores(&c, 60, 1, 0, Some((&cand, m)), |i, j| c.native(i, j));
            assert_bits_eq(
                &format!("native candidates {heads} heads"),
                &s.to_vec::<f32>().unwrap(),
                &want,
            );
        }
    }

    /// The two scorers' head sums run in different orders, and the references follow each: with every head's dot
    /// product 1 and head terms 2^24, 0, 1, 1, -2^24, 0, ..., the NAX scorer's in-order sum loses both 1s
    /// (2^24 + 1 rounds to 2^24) and gives 0, the native kernel's tree adds them first and gives 2.
    #[test]
    fn head_sum_order() {
        let _gpu = leo_mlx::test::gpu_lock();
        let k = IndexKernels::new().unwrap();
        let (rows, heads, dim) = (64usize, 32usize, 128usize);
        let mut c = ScoreCase::new(12, rows, heads, 1);
        // key 0 = e_0 (code 1.0 at d = 0, scale 2^0), every query head = e_0
        c.packed.iter_mut().for_each(|b| *b = 0);
        c.packed[0] = 2;
        c.packed[64..68].fill(127);
        c.k.iter_mut().for_each(|x| *x = 0.0);
        c.k[0] = 1.0;
        c.q.iter_mut().for_each(|x| *x = 0.0);
        for i in 0..rows * heads {
            c.q[i * dim] = 1.0;
        }
        let p24 = 2f32.powi(24);
        for i in 0..rows {
            let w = &mut c.w[i * heads..][..heads];
            w.fill(0.0);
            w[..5].copy_from_slice(&[p24, 0.0, 1.0, 1.0, -p24]);
        }
        assert_eq!((c.nax(0, 0), c.native(0, 0)), (0.0, 2.0));
        let (q, keys, w) = c.arrays();
        let nax = k
            .nax_scores(&q, &k.unpack_keys(&keys).unwrap(), &w, 0, 1, 0)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let native = k
            .native_scores(&q, &keys, &w, 0, 1, None, 0)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!((nax[0], native[0]), (0.0, 2.0));
        assert!(nax.iter().all(|&x| x == 0.0) && native.iter().all(|&x| x == 2.0));
    }

    /// The NAX candidate scorer equals the native kernel bit for bit (its CPU reference and the kernel itself): 32
    /// and 8 heads, widths off the 32-key tile, -1 and out-of-range candidates, ratios 1 and 2 with a key offset,
    /// weights over 2^-20 .. 2^10 (the head sums round), and the head-sum order case of [`head_sum_order`].
    #[test]
    fn nax_cand_scores_exact() {
        let _gpu = leo_mlx::test::gpu_lock();
        let k = IndexKernels::new().unwrap();
        let n = 300usize;
        let mut r = Rng(21);
        for heads in [32usize, 8] {
            let c = ScoreCase::new(20 + heads as u64, 40, heads, n);
            let (q, keys, w) = c.arrays();
            for m in [33usize, 48, 515] {
                let cand: Vec<i32> = (0..c.rows * m)
                    .map(|_| match r.below(10) {
                        0 => -1,
                        1 => (n as u64 + r.below(20)) as i32,
                        _ => r.below(n as u64) as i32,
                    })
                    .collect();
                let ca = Array::from_slice(&cand, &[1, c.rows as i32, m as i32]);
                for (start, ratio, key_start) in
                    [(200usize, 1usize, 0usize), (500, 2, 20), (1000, 1, 7)]
                {
                    let what = format!(
                        "{heads} heads, {m} candidates, start {start} ratio {ratio} key_start {key_start}"
                    );
                    let (s0, r0, k0) = (start as i32, ratio as i32, key_start as i32);
                    let s = k.scores(&q, &keys, &w, s0, r0, Some(&ca), k0).unwrap();
                    assert_eq!(s.shape(), vec![1, c.rows as i32, m as i32]);
                    let got = s.to_vec::<f32>().unwrap();
                    let want =
                        expect_scores(&c, start, ratio, key_start, Some((&cand, m)), |i, j| {
                            c.native(i, j)
                        });
                    assert!(
                        want.iter().any(|x| x.is_finite()) && want.iter().any(|x| x.is_infinite())
                    );
                    assert_bits_eq(&what, &got, &want);
                    let native = k
                        .native_scores(&q, &keys, &w, s0, r0, Some(&ca), k0)
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap();
                    assert_bits_eq(&what, &got, &native);
                }
            }
        }
        // head terms 2^24, 0, 1, 1, -2^24, 0, ...: the native tree's 2 (in-order would give 0)
        let (rows, heads, dim) = (8usize, 32usize, 128usize);
        let mut c = ScoreCase::new(12, rows, heads, 1);
        c.packed.iter_mut().for_each(|b| *b = 0);
        c.packed[0] = 2;
        c.packed[64..68].fill(127);
        c.q.iter_mut().for_each(|x| *x = 0.0);
        for i in 0..rows * heads {
            c.q[i * dim] = 1.0;
        }
        let p24 = 2f32.powi(24);
        for i in 0..rows {
            let w = &mut c.w[i * heads..][..heads];
            w.fill(0.0);
            w[..5].copy_from_slice(&[p24, 0.0, 1.0, 1.0, -p24]);
        }
        let (q, keys, w) = c.arrays();
        let ca = ops::zeros(&[1, rows as i32, 33], Dtype::I32).unwrap();
        let got = k
            .nax_cand_scores(&q, &keys, &w, 0, 1, &ca, 0)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert!(got.iter().all(|&x| x == 2.0), "head sum order");
    }

    /// Every e8m0 scale 0 ..= 255 (the bit-built bf16 keys and their ldexp edges): one-hot query heads read single
    /// key values; equal to the native kernel bit for bit.
    #[test]
    fn nax_cand_scale_edges() {
        let _gpu = leo_mlx::test::gpu_lock();
        let k = IndexKernels::new().unwrap();
        let (rows, heads, n) = (4usize, 32usize, 256usize);
        let mut c = ScoreCase::new(13, rows, heads, n);
        for (j, row) in c.packed.chunks_mut(68).enumerate() {
            row[64..].fill(j as u8);
        }
        c.q.iter_mut().for_each(|x| *x = 0.0);
        for i in 0..rows {
            for h in 0..heads {
                c.q[(i * heads + h) * 128 + h * 4 + i] = if h % 3 == 0 { -1.0 } else { 1.0 };
            }
        }
        c.w.iter_mut().for_each(|x| *x = 1.0);
        let (q, keys, w) = c.arrays();
        let mut r = Rng(22);
        let mut cand = vec![];
        for _ in 0..rows {
            let mut p: Vec<i32> = (0..n as i32).collect();
            for i in (1..n).rev() {
                p.swap(i, r.below(i as u64 + 1) as usize);
            }
            cand.extend(p);
        }
        let ca = Array::from_slice(&cand, &[1, rows as i32, n as i32]);
        let got = k.nax_cand_scores(&q, &keys, &w, 1000, 1, &ca, 0).unwrap();
        let native = k
            .native_scores(&q, &keys, &w, 1000, 1, Some(&ca), 0)
            .unwrap();
        assert_eq!(raw(&got), raw(&native));
    }

    /// Scores with many ties, -inf, and both zeros: what the selection kernels must order exactly.
    fn tied_scores(r: &mut Rng, rows: usize, n: usize, levels: u64) -> Vec<f32> {
        (0..rows * n)
            .map(|_| match r.below(20) {
                0 => f32::NEG_INFINITY,
                1 => -0.0,
                2 => 0.0,
                _ => (r.below(levels) as f32 - levels as f32 / 2.0) / 8.0,
            })
            .collect()
    }

    fn pairs(v: &Array, i: &Array) -> Vec<(f32, i32)> {
        v.to_vec::<f32>()
            .unwrap()
            .into_iter()
            .zip(i.to_vec::<i32>().unwrap())
            .collect()
    }

    fn same(a: &[(f32, i32)], b: &[(f32, i32)]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| key(x.0) == key(y.0) && x.1 == y.1)
    }

    /// The tile top-k (with its merge rounds) equals the CPU top-k: values and ids, in order, ties to the lower id.
    #[test]
    fn tile_topk_exact() {
        let _gpu = leo_mlx::test::gpu_lock();
        let k = IndexKernels::new().unwrap();
        let mut r = Rng(4);
        // (rows, n, count): one tile; several tiles merged by fan-in 4; fan-in 2 (count > 512); count clipped
        for (rows, n, count, offset) in [
            (3usize, 700usize, 512i32, 0i32),
            (5, 5000, 512, 64),
            (2, 9000, 1024, 0),
            (4, 100, 512, 7),
        ] {
            let s = tied_scores(&mut r, rows, n, 64);
            let a = Array::from_slice(&s, &[1, rows as i32, n as i32]);
            let (v, i) = k.tile_topk(&a, count, &TileArgs::keys(offset)).unwrap();
            let c = (count as usize).min(n);
            assert_eq!(v.shape(), vec![1, rows as i32, c as i32]);
            let got = pairs(&v, &i);
            for q in 0..rows {
                let want = cpu_topk(&s[q * n..][..n], |p| offset + p as i32, c);
                assert!(
                    same(&got[q * c..][..c], &want),
                    "tile top-k n {n} count {count} row {q}"
                );
            }
        }
    }

    /// Block maxima with the newest block forced (`force_latest`), as layer 20 selects candidate blocks.
    #[test]
    fn tile_topk_blocks_exact() {
        let _gpu = leo_mlx::test::gpu_lock();
        let k = IndexKernels::new().unwrap();
        let mut r = Rng(5);
        let (rows, n, block, count) = (6usize, 1203usize, 8usize, 2048i32);
        let s: Vec<f32> = (0..rows * n).map(|_| r.f32()).collect();
        let a = Array::from_slice(&s, &[1, rows as i32, n as i32]);
        for (start, ratio, offset) in [(1000usize, 1usize, 0i32), (2300, 2, 3)] {
            let t = TileArgs {
                offset,
                block_size: block as i32,
                force_latest: true,
                start: start as i32,
                ratio: ratio as i32,
            };
            let (v, i) = k.tile_topk(&a, count, &t).unwrap();
            let width = n.div_ceil(block);
            let got = pairs(&v, &i);
            for q in 0..rows {
                let length = (start + q + 1) / ratio;
                let blocks: Vec<f32> = (0..width)
                    .map(|p| {
                        let m = s[q * n..][p * block..((p + 1) * block).min(n)]
                            .iter()
                            .fold(f32::NEG_INFINITY, |m, &x| m.max(x));
                        let newest = length > 0
                            && p as i64 + i64::from(offset) == ((length - 1) / block) as i64;
                        if newest { f32::INFINITY } else { m }
                    })
                    .collect();
                let want = cpu_topk(&blocks, |p| offset + p as i32, width);
                assert!(
                    same(&got[q * width..][..width], &want),
                    "blocks start {start} row {q}"
                );
            }
        }
    }

    /// The bf16 block maxima, the newest visible block +inf, and the blocks that [`IndexKernels::index_select`] picks of
    /// them: stock's sorted selection of [`IndexKernels::tile_topk`]'s, on scores with many ties, a last block that is
    /// not full, rows that see no key and more blocks wanted than a row has.
    #[test]
    fn block_max_exact() {
        let _gpu = leo_mlx::test::gpu_lock();
        let k = IndexKernels::new().unwrap();
        let mut r = Rng(14);
        let (rows, block) = (6usize, 8usize);
        for (n, count, start, ratio) in [
            (1203usize, 64usize, 1000usize, 1usize),
            (1203, 151, 0, 2),
            (4096, 200, 8186, 2),
            (4097, 513, 4091, 1),
        ] {
            let mut s = tied_scores(&mut r, rows, n, 40);
            // One row of -inf but for a few keys, as an early row of the first chunk.
            s[n + 9..2 * n].fill(f32::NEG_INFINITY);
            let a = Array::from_slice(&s, &[1, rows as i32, n as i32]);
            let a = ops::astype(&a, Dtype::BF16).unwrap();
            let max = k
                .block_max(&a, block as i32, start as i32, ratio as i32)
                .unwrap();
            let width = n.div_ceil(block);
            assert_eq!(max.shape(), vec![1, rows as i32, width as i32]);
            let ids = k.index_select(&max, count as i32, None).unwrap();
            let max = ops::astype(&max, Dtype::F32).unwrap();
            let (max, ids) = (max.to_vec::<f32>().unwrap(), ids.to_vec::<i32>().unwrap());
            for q in 0..rows {
                let visible = (start + q + 1) / ratio;
                let want: Vec<f32> = s[q * n..][..n]
                    .chunks(block)
                    .enumerate()
                    .map(|(p, c)| {
                        if visible > 0 && p == (visible - 1) / block {
                            f32::INFINITY
                        } else {
                            c.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x))
                        }
                    })
                    .collect();
                let at = format!("{n} scores at {start}, ratio {ratio}, row {q}");
                assert!(
                    max[q * width..][..width]
                        .iter()
                        .zip(&want)
                        .all(|(a, b)| key(*a) == key(*b)),
                    "{at}: maxima"
                );
                let mut picked: Vec<i32> = cpu_topk(&want, |p| p as i32, count)
                    .into_iter()
                    .map(|(v, i)| if v > f32::NEG_INFINITY { i } else { -1 })
                    .collect();
                picked.sort_unstable();
                assert_eq!(&ids[q * count..][..count], picked, "{at}: blocks");
            }
        }
    }

    #[test]
    fn merge_topk_exact() {
        let _gpu = leo_mlx::test::gpu_lock();
        let k = IndexKernels::new().unwrap();
        let mut r = Rng(6);
        let (rows, n) = (4usize, 3000usize);
        let s = tied_scores(&mut r, rows, n, 32);
        // two sorted runs: the top 512 of the first 2000 keys, the top 300 of the rest (ids from 2000)
        let a = Array::from_slice(&s, &[1, rows as i32, n as i32]);
        let left = ops::slice(&a, &[0, 0, 0], &[1, rows as i32, 2000], &[1, 1, 1]).unwrap();
        let right = ops::contiguous(
            &ops::slice(&a, &[0, 0, 2000], &[1, rows as i32, n as i32], &[1, 1, 1]).unwrap(),
        )
        .unwrap();
        let (av, ai) = k.tile_topk(&left, 512, &TileArgs::keys(0)).unwrap();
        let (bv, bi) = k.tile_topk(&right, 300, &TileArgs::keys(2000)).unwrap();
        let (v, i) = k.merge_topk((&av, &ai), (&bv, &bi), 512).unwrap();
        let got = pairs(&v, &i);
        for q in 0..rows {
            let mut cands = cpu_topk(&s[q * n..][..2000], |p| p as i32, 512);
            cands.extend(cpu_topk(
                &s[q * n + 2000..][..1000],
                |p| 2000 + p as i32,
                300,
            ));
            cands.sort_by(|x, y| key(y.0).cmp(&key(x.0)).then(x.1.cmp(&y.1)));
            cands.truncate(512);
            assert!(same(&got[q * 512..][..512], &cands), "merge row {q}");
        }
    }

    /// Each row of radix ids, sorted.
    fn sorted_rows(ids: &Array, count: usize) -> Vec<Vec<i32>> {
        ids.to_vec::<i32>()
            .unwrap()
            .chunks(count)
            .map(|c| {
                let mut c = c.to_vec();
                c.sort_unstable();
                c
            })
            .collect()
    }

    fn cpu_radix(s: &[f32], n: usize, count: usize) -> Vec<Vec<i32>> {
        s.chunks(n)
            .map(|row| {
                let mut ids: Vec<i32> = cpu_topk(row, |p| p as i32, count)
                    .into_iter()
                    .map(|x| x.1)
                    .collect();
                ids.sort_unstable();
                ids
            })
            .collect()
    }

    /// The radix top-k selects the CPU top-k's set (compared sorted: the kernel writes in atomic order), on random
    /// rows of the census's shape class and on tied rows. `index_select` gives the ids that stock makes of it, from fp32
    /// scores and from bf16 ones.
    #[test]
    fn radix_topk_set_exact() {
        let _gpu = leo_mlx::test::gpu_lock();
        let (k, radix) = (IndexKernels::new().unwrap(), Radix::new());
        let mut r = Rng(7);
        let count = 512usize;
        for (rows, n, levels) in [
            (16usize, 4096usize, 0u64),
            (8, 8192, 0),
            (8, 4396, 200),
            (4, 5000, 6),
        ] {
            let s: Vec<f32> = if levels == 0 {
                (0..rows * n).map(|_| r.f32()).collect()
            } else {
                tied_scores(&mut r, rows, n, levels)
            };
            let a = Array::from_slice(&s, &[1, rows as i32, n as i32]);
            let ids = radix.topk(&a, count as i32);
            assert_eq!(
                sorted_rows(&ids, count),
                cpu_radix(&s, n, count),
                "radix n {n} levels {levels}"
            );
            // the -1-masked sorted form
            let sel = radix.select(&a, count as i32);
            let half = ops::astype(&a, Dtype::BF16).unwrap();
            let rounded = ops::astype(&half, Dtype::F32).unwrap();
            for (scores, want) in [(&a, &sel), (&half, &radix.select(&rounded, count as i32))] {
                let got = k.index_select(scores, count as i32, None).unwrap();
                assert_eq!(raw(&got), raw(want), "index_select n {n} levels {levels}");
            }
            let sel = sel.to_vec::<i32>().unwrap();
            for (q, row) in sel.chunks(count).enumerate() {
                let mut want: Vec<i32> = cpu_topk(&s[q * n..][..n], |p| p as i32, count)
                    .into_iter()
                    .map(|(v, i)| if v > f32::NEG_INFINITY { i } else { -1 })
                    .collect();
                want.sort_unstable();
                assert_eq!(row, want.as_slice(), "radix_select n {n} row {q}");
            }
        }
    }

    /// Ties at the selection threshold: the set is the lower ids (rank bit-identity needs a stable set), for a
    /// threshold bin that fits the kernel's sort buffer (2048) and for one that does not (its 8-bit radix
    /// fallback), and for an all-equal row; every case run three times, and `index_select` beside it.
    #[test]
    fn radix_topk_ties() {
        let _gpu = leo_mlx::test::gpu_lock();
        let (k, radix) = (IndexKernels::new().unwrap(), Radix::new());
        let (n, count) = (8192usize, 512usize);
        let mut rows: Vec<Vec<f32>> = vec![];
        // all equal
        rows.push(vec![0.25; n]);
        // 300 clear winners, then 3000 equal at the threshold (bin > 2048: fallback), the rest below
        let mut r = Rng(8);
        let mut row = vec![-1.0f32; n];
        let mut idx: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            idx.swap(i, r.below(i as u64 + 1) as usize);
        }
        for &i in &idx[..300] {
            row[i] = 2.0 + r.f32().abs();
        }
        for &i in &idx[300..3300] {
            row[i] = 0.5;
        }
        rows.push(row.clone());
        // the same with 1000 at the threshold (bin fits the sort buffer), plus near values sharing its 12-bit bin
        for &i in &idx[1300..3300] {
            row[i] = -1.0;
        }
        for &i in &idx[3300..3400] {
            row[i] = f32::from_bits(0.5f32.to_bits() + 1 + r.below(1000) as u32);
        }
        rows.push(row);
        // -0 and +0 at the threshold compare equal
        rows.push(
            (0..n)
                .map(|i| {
                    if i < 100 {
                        1.0
                    } else if i % 2 == 0 {
                        -0.0
                    } else {
                        0.0
                    }
                })
                .collect(),
        );
        let s: Vec<f32> = rows.concat();
        let a = Array::from_slice(&s, &[1, rows.len() as i32, n as i32]);
        let want = cpu_radix(&s, n, count);
        assert_eq!(want[0], (0..count as i32).collect::<Vec<_>>());
        for run in 0..3 {
            let ids = radix.topk(&a, count as i32);
            assert_eq!(sorted_rows(&ids, count), want, "radix ties, run {run}");
            let ids = k.index_select(&a, count as i32, None).unwrap();
            assert_eq!(ids.to_vec::<i32>().unwrap(), want.concat(), "run {run}");
        }
    }

    /// index_select equals its CPU reference: leading -1 for selected -inf and slots past n, then the selected
    /// ids ascending, ties to the lower position; with and without candidates.
    #[test]
    fn index_select_exact() {
        let _gpu = leo_mlx::test::gpu_lock();
        let k = IndexKernels::new().unwrap();
        let mut r = Rng(10);
        for (rows, n, count, cand) in [
            (5usize, 1104usize, 512usize, true),
            (3, 7, 7, false),
            (8, 600, 512, false),
            (2, 3, 8, true),
        ] {
            let s = tied_scores(&mut r, rows, n, 16);
            let cands: Vec<i32> = (0..rows * n).map(|i| (i % n) as i32 * 3 + 1).collect();
            let a = Array::from_slice(&s, &[1, rows as i32, n as i32]);
            let ca = Array::from_slice(&cands, &[1, rows as i32, n as i32]);
            let got = k
                .index_select(&a, count as i32, cand.then_some(&ca))
                .unwrap()
                .to_vec::<i32>()
                .unwrap();
            for q in 0..rows {
                let top = cpu_topk(&s[q * n..][..n], |p| p as i32, count.min(n));
                let mut ids: Vec<i32> = top
                    .iter()
                    .filter(|x| x.0 > f32::NEG_INFINITY)
                    .map(|x| {
                        if cand {
                            cands[q * n + x.1 as usize]
                        } else {
                            x.1
                        }
                    })
                    .collect();
                ids.sort_unstable();
                let mut want = vec![-1; count - ids.len()];
                want.extend(ids);
                assert_eq!(
                    &got[q * count..][..count],
                    want.as_slice(),
                    "index_select n {n} row {q}"
                );
            }
        }
    }

    /// Every wrapper run twice on the same inputs gives the same bytes.
    #[test]
    fn deterministic() {
        let _gpu = leo_mlx::test::gpu_lock();
        let k = IndexKernels::new().unwrap();
        let c = ScoreCase::new(11, 128, 32, 512);
        let (q, keys, w) = c.arrays();
        let run = || {
            let nax = k.scores(&q, &keys, &w, 600, 2, None, 0).unwrap();
            let native = k.native_scores(&q, &keys, &w, 600, 2, None, 0).unwrap();
            let (tv, ti) = k.tile_topk(&nax, 300, &TileArgs::keys(0)).unwrap();
            let sel = k.index_select(&native, 300, None).unwrap();
            let half = ops::astype(&nax, Dtype::BF16).unwrap();
            let max = k.block_max(&half, 8, 600, 2).unwrap();
            vec![
                raw(&nax),
                raw(&native),
                raw(&tv),
                raw(&ti),
                raw(&sel),
                raw(&max),
            ]
        };
        assert_eq!(run(), run());
    }
}
