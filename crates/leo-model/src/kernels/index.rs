//! Decode compressor and indexer kernels: RoPE and fp4 packing of the emitted rows, the index query's fp4
//! act-quant, the index scores, the top-k selection and layer 20's candidate blocks.
//!
//! Each kernel is a pure `*_launch` (template, geometry, output shapes, host-built `meta` row), checked against
//! every recorded call in kernels/manifest.json without a GPU, plus a thin `call`. The fp8 act-quant of the
//! indexer's `wq_b` input is `kernels::engram::Fp8Act`. Past one tile (4096 blocks of one query row), the
//! tile top-k merges its tiles' winners with `deepseek_v41_sorted_topk_merge`, as stock's `_tile_topk`.

use anyhow::{Result, bail, ensure};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, TArg, ops};

use super::def::{KernelDef, kernel_file};

pub(crate) const ROPE: KernelDef = KernelDef {
    name: "v41_rope_activation",
    inputs: &["x", "cosv", "sinv"],
    outputs: &["y"],
    source: kernel_file!("omlx/v41_rope_activation.metal"),
    header: None,
};

const PACK: KernelDef = KernelDef {
    name: "v41_pack_kv_exact",
    inputs: &["x"],
    outputs: &["y"],
    source: kernel_file!("omlx/v41_pack_kv_exact.metal"),
    header: None,
};

pub(crate) const FP4_ACT: KernelDef = KernelDef {
    name: "leo_fp4_act",
    inputs: &["x"],
    outputs: &["out"],
    source: kernel_file!("fused/fp4_act.metal"),
    header: None,
};

const SCORES: KernelDef = KernelDef {
    name: "deepseek_v41_packed_index_mma",
    inputs: &["q", "keys", "weights", "candidates", "meta"],
    outputs: &["scores"],
    source: kernel_file!("omlx/deepseek_v41_packed_index_mma.metal"),
    header: Some(kernel_file!("omlx/headers/fp4_fp8_decode.h")),
};

const SELECT: KernelDef = KernelDef {
    name: "deepseek_v41_index_select",
    inputs: &["scores", "cand", "meta"],
    outputs: &["ids"],
    source: kernel_file!("omlx/deepseek_v41_index_select.metal"),
    header: Some(kernel_file!("omlx/headers/score_key.h")),
};

const TILE_TOPK: KernelDef = KernelDef {
    name: "deepseek_v41_tile_topk",
    inputs: &["scores", "ids", "meta"],
    outputs: &["selected_scores", "selected_ids"],
    source: kernel_file!("omlx/deepseek_v41_tile_topk.metal"),
    header: Some(kernel_file!("omlx/headers/fp4_fp8_decode.h")),
};

const MERGE: KernelDef = KernelDef {
    name: "deepseek_v41_sorted_topk_merge",
    inputs: &["a_scores", "a_ids", "b_scores", "b_ids", "meta"],
    outputs: &["selected_scores", "selected_ids"],
    source: kernel_file!("omlx/deepseek_v41_sorted_topk_merge.metal"),
    header: Some(kernel_file!("omlx/headers/fp4_fp8_decode.h")),
};

/// Stand-ins for absent inputs (stock's shapes): no candidates for the scores, none for the selection, no
/// explicit ids for the tile top-k, and an empty key buffer.
const NO_SCORE_CANDIDATES: [i32; 1] = [1];
const NO_SELECT_CANDIDATES: [i32; 1] = [8];
const NO_TOPK_IDS: [i32; 1] = [1];
const NO_KEYS: [i32; 1] = [1];

/// One kernel call's arguments, from shapes and host values only.
#[derive(Debug, PartialEq)]
struct Launch {
    template: Vec<(&'static str, TArg)>,
    grid: [u32; 3],
    threadgroup: [u32; 3],
    out_shapes: Vec<Vec<i32>>,
    out_dtypes: Vec<Dtype>,
    /// The host-built `meta` input; empty when the kernel takes none.
    meta: Vec<i32>,
}

impl Launch {
    fn call(&self, k: &MetalKernel, inputs: &[&Array]) -> Result<Vec<Array>> {
        let out_shapes: Vec<&[i32]> = self.out_shapes.iter().map(Vec::as_slice).collect();
        k.call(&KernelCall {
            inputs,
            template: &self.template,
            grid: self.grid,
            threadgroup: self.threadgroup,
            out_shapes: &out_shapes,
            out_dtypes: &self.out_dtypes,
            init_value: None,
        })
    }

    fn meta_i32(&self) -> Array {
        Array::from_slice(&self.meta, &[self.meta.len() as i32])
    }
}

fn size(shape: &[i32]) -> i32 {
    shape.iter().product()
}

fn one(mut v: Vec<Array>) -> Array {
    v.swap_remove(0)
}

/// The rows every `v41_rope_activation` is built for: above the 4,224 of the longest prompt chunk, and few enough that
/// ROWS · ROW fits an i32 for a row of 64 heads of 512.
pub(crate) const ROPE_ROWS: i32 = 1 << 15;

/// `v41_rope_activation`'s template for x [1, L, ..., D], rows major, rotating the last `rd` values: the same at every
/// L. The kernel compares an element's index with N, which an exact grid never reaches, and takes a row's index modulo
/// L, which changes nothing below L; so N and L are those of [`ROPE_ROWS`] rows. No value depends on them.
pub(crate) fn rope_template(
    x: &[i32],
    dtype: Dtype,
    rd: i32,
    inverse: bool,
    quantize: bool,
) -> Result<Vec<(&'static str, TArg)>> {
    ensure!(x.len() >= 3, "rope: x {x:?}");
    let row = size(&x[2..]);
    // the kernel's integer constants: ROW * L must fit
    ensure!(
        x[0] == 1 && (1..=ROPE_ROWS).contains(&x[1]) && (1..=i32::MAX / ROPE_ROWS).contains(&row),
        "rope: x {x:?}, expected one block of at most {ROPE_ROWS} rows, each of at most {} values",
        i32::MAX / ROPE_ROWS
    );
    Ok(vec![
        ("T", TArg::Dtype(dtype)),
        ("N", TArg::Int(ROPE_ROWS * row)),
        ("D", TArg::Int(x[x.len() - 1])),
        ("RD", TArg::Int(rd)),
        ("L", TArg::Int(ROPE_ROWS)),
        ("ROW", TArg::Int(row)),
        ("INVERSE", TArg::Bool(inverse)),
        ("QUANT", TArg::Bool(quantize)),
        ("HEADS_MAJOR", TArg::Bool(false)),
    ])
}

/// `v41_rope_activation` (`activation.rope_activation`, not inverse, not quantized, rows major) for x
/// [1, L, ..., D] and cos / sin [L, RD / 2] f32: RoPE on the last RD dims of each D-wide row.
fn rope_launch(x: &[i32], dtype: Dtype, cos: &[i32]) -> Result<Launch> {
    ensure!(x.len() >= 3 && cos.len() == 2, "rope: x {x:?}, cos {cos:?}");
    let (n, d, l, rd) = (size(x), x[x.len() - 1], x[1], cos[1] * 2);
    ensure!(
        cos[0] == l && rd > 0 && rd <= d && d % 8 == 0 && rd % 8 == 0 && n > 0,
        "rope: x {x:?} does not fit cos {cos:?}"
    );
    Ok(Launch {
        template: rope_template(x, dtype, rd, false, false)?,
        grid: [u32::try_from(n / 8)?, 1, 1],
        threadgroup: [256, 1, 1],
        out_shapes: vec![x.to_vec()],
        out_dtypes: vec![dtype],
        meta: vec![],
    })
}

pub(crate) struct Rope(MetalKernel);

impl Rope {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self(ROPE.build()?))
    }

    /// RoPE of x [1, L, ..., D] (bf16) at the positions of cos / sin [L, RD / 2] (f32): the emitted compressed
    /// row, the index key and the index query.
    pub(crate) fn call(&self, x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
        ensure!(
            cos.dtype() == Dtype::F32 && sin.dtype() == Dtype::F32 && cos.shape() == sin.shape(),
            "rope: cos {cos:?}, sin {sin:?}"
        );
        let l = rope_launch(&x.shape(), x.dtype(), &cos.shape())?;
        Ok(one(l.call(&self.0, &[x, cos, sin])?))
    }
}

/// The two fp4 row formats of `v41_pack_kv_exact` (`packed_kv.fused_pack_activation`, 4 bits).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PackMode {
    /// A compressed KV row (cache slot 2): group 16, e4m3 scales.
    Kv,
    /// An index key (cache slot 3): group 32, e8m0 scales.
    IndexKey,
}

impl PackMode {
    fn group(self) -> i32 {
        match self {
            PackMode::Kv => 16,
            PackMode::IndexKey => 32,
        }
    }

    fn e4m3(self) -> bool {
        self == PackMode::Kv
    }

    /// The f32 bits of the amax floor (DeepSeek kernel.py fp4_act_quant): 6·2^-9 with e4m3 scales, 6·2^-126
    /// with e8m0 ones. Both products are exact, so these are the bits `packed_kv._minimum_bits` captures.
    fn min_bits(self) -> i32 {
        let e = if self.e4m3() { -9 } else { -126 };
        (6.0f32 * 2f32.powi(e)).to_bits() as i32
    }
}

fn pack_launch(x: &[i32], mode: PackMode) -> Result<Launch> {
    let d = *x.last().unwrap_or(&0);
    let g = mode.group();
    ensure!(
        d > 0 && d % 32 == 0,
        "pack: rows of {d} values in {x:?} (whole 32-groups)"
    );
    let rows = size(x) / d;
    let mut out = x.to_vec();
    *out.last_mut().unwrap() = d / 2 + d / g;
    Ok(Launch {
        template: vec![
            ("D", TArg::Int(d)),
            ("BITS", TArg::Int(4)),
            ("G", TArg::Int(g)),
            ("E4S", TArg::Bool(mode.e4m3())),
            ("MIN_BITS", TArg::Int(mode.min_bits())),
        ],
        grid: [u32::try_from(d)?, u32::try_from(rows)?, 1],
        threadgroup: [u32::try_from(d.min(256))?, 1, 1],
        out_shapes: vec![out],
        out_dtypes: vec![Dtype::U8],
        meta: vec![],
    })
}

pub(crate) struct PackKv(MetalKernel);

impl PackKv {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self(PACK.build()?))
    }

    /// x [..., D] bf16 packed per row as D / 2 fp4 code bytes and D / group scale bytes (u8).
    pub(crate) fn call(&self, x: &Array, mode: PackMode) -> Result<Array> {
        let l = pack_launch(&x.shape(), mode)?;
        Ok(one(l.call(&self.0, &[x])?))
    }
}

/// `leo_fp4_act` (`fold/indexer.quantize_fp4`): fp4 act-quant in 32-groups, e8m0 scales, result in x's dtype.
fn fp4_act_launch(x: &[i32], dtype: Dtype) -> Result<Launch> {
    let d = *x.last().unwrap_or(&0);
    ensure!(d > 0 && d % 32 == 0, "fp4 act: {x:?} (whole 32-groups)");
    Ok(Launch {
        template: vec![("T", TArg::Dtype(dtype))],
        grid: [u32::try_from(size(x))?, 1, 1],
        threadgroup: [32, 1, 1],
        out_shapes: vec![x.to_vec()],
        out_dtypes: vec![dtype],
        meta: vec![],
    })
}

pub(crate) struct Fp4Act(MetalKernel);

impl Fp4Act {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self(FP4_ACT.build()?))
    }

    /// The index query's fp4 round trip (bf16 [..., 32k]).
    pub(crate) fn call(&self, x: &Array) -> Result<Array> {
        let l = fp4_act_launch(&x.shape(), x.dtype())?;
        Ok(one(l.call(&self.0, &[x])?))
    }
}

/// `deepseek_v41_packed_index_mma` (`kernels.packed_index_scores`, MMA path) for q [1, L, H, D], `key_rows`
/// packed keys from key `key_start` on and, with candidates, a candidate row of `candidates` entries per query.
fn scores_launch(
    q: &[i32],
    q_dtype: Dtype,
    key_rows: i32,
    candidates: Option<i32>,
    start: i32,
    ratio: i32,
    key_start: i32,
) -> Result<Launch> {
    ensure!(
        q.len() == 4 && q[0] == 1 && q[1] > 0 && q[2] > 0 && q[3] > 0 && q[3] % 32 == 0,
        "index scores: one request's query, got {q:?}"
    );
    ensure!(
        ratio > 0 && start >= 0 && key_rows >= 0 && key_start >= 0,
        "index scores: start {start}, ratio {ratio}, {key_rows} keys from {key_start}"
    );
    let (length, heads, dim) = (q[1], q[2], q[3]);
    if !(dim <= 128 && heads >= 8) {
        bail!("index scores: only the MMA kernel (D <= 128, H >= 8), got {q:?}");
    }
    let width = candidates.unwrap_or(key_rows);
    let head_split = heads >= 32;
    let cols = if head_split { 16 } else { 32 };
    Ok(Launch {
        template: vec![
            ("D", TArg::Int(dim)),
            ("CANDIDATES", TArg::Bool(candidates.is_some())),
            ("HEAD_SPLIT", TArg::Bool(head_split)),
            ("HEADS", TArg::Int(heads)),
            ("RATIO", TArg::Int(ratio)),
            ("R", TArg::Dtype(q_dtype)),
        ],
        grid: [
            u32::try_from((width + cols - 1) / cols * 128)?,
            u32::try_from(length)?,
            1,
        ],
        threadgroup: [128, 1, 1],
        out_shapes: vec![vec![1, length, width]],
        out_dtypes: vec![Dtype::F32],
        meta: vec![heads, key_rows, width, start, ratio, key_start],
    })
}

pub(crate) struct IndexScores(MetalKernel);

impl IndexScores {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self(SCORES.build()?))
    }

    /// Index scores [1, L, width] f32 of q [1, L, H, D] (fp4-rounded bf16) against packed keys [1, N, D/2 + D/32]
    /// u8, keys `key_start..key_start + N` of the cache, with head weights [1, L, H] f32, for query row i at
    /// position `start + i` (keys at or past `(start + i + 1) / ratio`, counted from the cache's first, and invalid
    /// candidates score -inf). width = N, or the candidate row's width (candidates [1, L, width] i32 key ids, -1 for
    /// none).
    #[allow(clippy::too_many_arguments, reason = "packed_index_scores' arguments")]
    pub(crate) fn call(
        &self,
        q: &Array,
        keys: &Array,
        weights: &Array,
        start: i32,
        ratio: i32,
        candidates: Option<&Array>,
        key_start: i32,
    ) -> Result<Array> {
        let qs = q.shape();
        let ks = keys.shape();
        let row = qs.get(3).map_or(0, |d| d / 2 + d / 32);
        ensure!(
            keys.dtype() == Dtype::U8 && ks.len() == 3 && ks[0] == 1 && ks[2] == row,
            "index scores: keys {keys:?} for q {q:?}"
        );
        ensure!(
            weights.dtype() == Dtype::F32 && qs.len() == 4 && weights.shape() == qs[..3],
            "index scores: weights {weights:?} for q {q:?}"
        );
        let width = match candidates {
            Some(c) => {
                let cs = c.shape();
                ensure!(
                    c.dtype() == Dtype::I32 && cs.len() == 3 && cs[..2] == qs[..2],
                    "index scores: candidates {c:?} for q {q:?}"
                );
                Some(cs[2])
            }
            None => None,
        };
        let l = scores_launch(&qs, q.dtype(), ks[1], width, start, ratio, key_start)?;
        if width.unwrap_or(ks[1]) == 0 {
            return ops::zeros(&l.out_shapes[0], Dtype::F32);
        }
        let no_keys;
        let keys = if ks[1] == 0 {
            no_keys = ops::zeros(&NO_KEYS, Dtype::U8)?;
            &no_keys
        } else {
            keys
        };
        let no_candidates;
        let candidates = match candidates {
            Some(c) => c,
            None => {
                no_candidates = ops::zeros(&NO_SCORE_CANDIDATES, Dtype::I32)?;
                &no_candidates
            }
        };
        Ok(one(l.call(
            &self.0,
            &[q, keys, weights, candidates, &l.meta_i32()],
        )?))
    }
}

/// `deepseek_v41_index_select` (`kernels.index_select`) of `count` from rows of n scores.
fn select_launch(rows: i32, n: i32, count: i32, candidates: bool) -> Result<Launch> {
    ensure!(
        rows > 0 && n >= 0 && count >= 0,
        "index select: {rows} rows of {n}, count {count}"
    );
    Ok(Launch {
        template: vec![("CAND", TArg::Bool(candidates))],
        grid: [u32::try_from(1024 * rows)?, 1, 1],
        threadgroup: [1024, 1, 1],
        out_shapes: vec![vec![1, rows, count]],
        out_dtypes: vec![Dtype::I32],
        meta: vec![n, count, 0, 0, 0, 0, 0, 0],
    })
}

pub(crate) struct IndexSelect(MetalKernel);

impl IndexSelect {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self(SELECT.build()?))
    }

    /// The top `count` of each row of scores [1, rows, n] f32 as `sort(where(score > -inf, id, -1))`, ties to the
    /// lower position: ids [1, rows, count] i32, positions or `candidates[position]` (candidates [1, rows, n] i32,
    /// ascending).
    pub(crate) fn call(
        &self,
        scores: &Array,
        count: i32,
        candidates: Option<&Array>,
    ) -> Result<Array> {
        let s = scores.shape();
        ensure!(
            scores.dtype() == Dtype::F32 && s.len() == 3 && s[0] == 1,
            "index select: scores {scores:?}"
        );
        if let Some(c) = candidates {
            ensure!(
                c.dtype() == Dtype::I32 && c.shape() == s,
                "index select: candidates {c:?} for scores {scores:?}"
            );
        }
        let l = select_launch(s[1], s[2], count, candidates.is_some())?;
        if s[2].min(count) == 0 {
            let n = usize::try_from(s[1] * count)?;
            return Ok(Array::from_slice(&vec![-1i32; n], &l.out_shapes[0]));
        }
        let no_candidates;
        let candidates = match candidates {
            Some(c) => c,
            None => {
                no_candidates = ops::zeros(&NO_SELECT_CANDIDATES, Dtype::I32)?;
                &no_candidates
            }
        };
        let meta: Vec<u32> = l.meta.iter().map(|&v| v as u32).collect();
        let meta = Array::from_slice(&meta, &[meta.len() as i32]);
        Ok(one(l.call(&self.0, &[scores, candidates, &meta])?))
    }
}

/// Tile size limit of one query row (`kernels._tile_topk`).
const TILE_LIMIT: i32 = 4096;
/// The largest count the tile kernels sort (`kernels._tile_topk`; stock argpartitions above it).
const MAX_TILE_COUNT: i32 = 2048;

/// What a tile top-k selects: `kernels._tile_topk`'s keyword arguments (no explicit ids).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TileSelect {
    /// How many blocks to keep (at most the scores' block count).
    pub count: i32,
    /// Scores per block (`block_size`; 1: single keys).
    pub block: i32,
    /// The id of the scores' first block (`offset`).
    pub offset: i32,
    /// `force_latest` with (start, ratio): the block of row i's latest visible key, at position `start + i`,
    /// counted from the cache's first block, scores +inf. None: stock's defaults (no force, start 0, ratio 1).
    pub latest: Option<(i32, i32)>,
}

/// `deepseek_v41_tile_topk` (`kernels._tile_topk`, no explicit ids) of rows of `score_width` scores: each tile's
/// top `min(count, blocks)` blocks. The returned launch's count (`meta[5]`) is `min(count, blocks)` and its tile
/// count `meta[6]`; more than one tile leaves `tiles * count` winners per row for [`merge_runs`].
fn tile_topk_launch(rows: i32, score_width: i32, sel: &TileSelect) -> Result<Launch> {
    let TileSelect {
        count,
        block,
        offset,
        latest,
    } = *sel;
    let (start, ratio) = latest.unwrap_or((0, 1));
    ensure!(
        rows > 0
            && score_width >= 0
            && count >= 0
            && block > 0
            && offset >= 0
            && start >= 0
            && ratio > 0,
        "tile top-k: {rows} rows of {score_width}, {sel:?}"
    );
    let width = (score_width + block - 1) / block;
    let count = count.min(width);
    if count > MAX_TILE_COUNT {
        bail!("tile top-k: count {count} > {MAX_TILE_COUNT}");
    }
    let limit = if rows == 1 {
        TILE_LIMIT
    } else {
        1024.max(2 * count)
    };
    let tile = (width.min(limit).max(1) as u32).next_power_of_two().max(32) as i32;
    let tiles = (width + tile - 1) / tile;
    let threads = tile.min(256);
    Ok(Launch {
        template: vec![
            ("TILE", TArg::Int(tile)),
            ("EXPLICIT", TArg::Bool(false)),
            ("BLOCK", TArg::Int(block)),
            ("FORCE", TArg::Bool(latest.is_some())),
            ("THREADS", TArg::Int(threads)),
            ("RATIO", TArg::Int(ratio)),
        ],
        grid: [u32::try_from(tiles * threads)?, u32::try_from(rows)?, 1],
        threadgroup: [u32::try_from(threads)?, 1, 1],
        out_shapes: vec![vec![1, rows, tiles * count]; 2],
        out_dtypes: vec![Dtype::F32, Dtype::I32],
        meta: vec![width, offset, score_width, start, ratio, count, tiles],
    })
}

/// Runs merged into one by each grouped merge (`kernels._merge_topk`).
fn fanin(count: i32) -> i32 {
    if count <= 512 { 4 } else { 2 }
}

/// The `runs` of each grouped merge that reduces `tiles` sorted runs of `count` to one (`_tile_topk`'s loop).
fn merge_runs(count: i32, tiles: i32) -> Vec<i32> {
    let mut runs = Vec::new();
    let mut t = tiles;
    while t > 1 {
        runs.push(t);
        t = (t + fanin(count) - 1) / fanin(count);
    }
    runs
}

/// `deepseek_v41_sorted_topk_merge` (`kernels._merge_topk`) for rows of sorted winners: with `runs` > 0, grouped,
/// a = b = `runs` runs of `count` (na = nb = runs * count), each group of `fanin(count)` runs merged to `count`;
/// with `runs` 0, the top `count` of the two runs a (na) and b (nb).
fn merge_launch(rows: i32, na: i32, nb: i32, count: i32, runs: i32) -> Result<Launch> {
    ensure!(
        rows > 0 && na >= 0 && nb >= 0 && count > 0 && runs >= 0,
        "top-k merge: {rows} rows, na {na}, nb {nb}, count {count}, runs {runs}"
    );
    if count > MAX_TILE_COUNT {
        bail!("top-k merge: count {count} > {MAX_TILE_COUNT}");
    }
    let fanin = fanin(count);
    let (groups, width) = if runs > 0 {
        ensure!(
            na == runs * count && nb == na,
            "top-k merge: {runs} runs of {count}, na {na}, nb {nb}"
        );
        ((runs + fanin - 1) / fanin, fanin * count)
    } else {
        ensure!(
            na + nb >= count,
            "top-k merge: {na} + {nb} winners for count {count}"
        );
        (1, na + nb)
    };
    Ok(Launch {
        template: vec![
            ("GROUPED", TArg::Bool(runs > 0)),
            ("FANIN", TArg::Int(fanin)),
        ],
        grid: [
            u32::try_from((width + 255) / 256 * 256)?,
            u32::try_from(rows)?,
            u32::try_from(groups)?,
        ],
        threadgroup: [256, 1, 1],
        out_shapes: vec![vec![1, rows, groups * count]; 2],
        out_dtypes: vec![Dtype::F32, Dtype::I32],
        meta: vec![na, nb, runs, count],
    })
}

/// Sorted winners: (values f32, ids i32), each [1, rows, n], by value descending, ties to the lower id.
pub(crate) type Winners = (Array, Array);

fn winners(mut out: Vec<Array>) -> Winners {
    let ids = out.pop().unwrap();
    (out.pop().unwrap(), ids)
}

pub(crate) struct SortedTopkMerge(MetalKernel);

impl SortedTopkMerge {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self(MERGE.build()?))
    }

    fn run(&self, a: &Winners, b: &Winners, count: i32, runs: i32) -> Result<Winners> {
        for (w, what) in [(a, "a"), (b, "b")] {
            let s = w.0.shape();
            ensure!(
                w.0.dtype() == Dtype::F32
                    && w.1.dtype() == Dtype::I32
                    && s.len() == 3
                    && s[0] == 1
                    && w.1.shape() == s
                    && s[1] == a.0.shape()[1],
                "top-k merge: {what} = ({:?}, {:?}) with a {:?}",
                w.0,
                w.1,
                a.0
            );
        }
        let (sa, sb) = (a.0.shape(), b.0.shape());
        let l = merge_launch(sa[1], sa[2], sb[2], count, runs)?;
        Ok(winners(
            l.call(&self.0, &[&a.0, &a.1, &b.0, &b.1, &l.meta_i32()])?,
        ))
    }

    /// The top `count` of the sorted winners a and b, sorted (`_merge_topk(a, b, count)`); na + nb >= count.
    pub(crate) fn pair(&self, a: &Winners, b: &Winners, count: i32) -> Result<Winners> {
        self.run(a, b, count, 0)
    }

    /// One grouped merge of `runs` sorted runs of `count` (`_merge_topk(w, w, count, runs=runs)`): the winners of
    /// each group of `fanin(count)` runs.
    fn groups(&self, w: &Winners, count: i32, runs: i32) -> Result<Winners> {
        self.run(w, w, count, runs)
    }
}

pub(crate) struct TileTopk {
    tile: MetalKernel,
    merge: SortedTopkMerge,
}

impl TileTopk {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            tile: TILE_TOPK.build()?,
            merge: SortedTopkMerge::new()?,
        })
    }

    /// `kernels._tile_topk` of each row of scores [1, rows, n] f32: the top `min(sel.count, blocks)` blocks of
    /// `sel.block` scores by block maximum (with `sel.latest`, the latest visible key's block +inf), ids from
    /// `sel.offset` on. Past one tile the tiles' winners are merged until one run is left. Returns the winners,
    /// each [1, rows, min(count, blocks)].
    pub(crate) fn call(&self, scores: &Array, sel: &TileSelect) -> Result<Winners> {
        let s = scores.shape();
        ensure!(
            scores.dtype() == Dtype::F32 && s.len() == 3 && s[0] == 1,
            "tile top-k: scores {scores:?}"
        );
        let l = tile_topk_launch(s[1], s[2], sel)?;
        let (count, tiles) = (l.meta[5], l.meta[6]);
        if count == 0 {
            return Ok((
                ops::zeros(&[1, s[1], 0], Dtype::F32)?,
                ops::zeros(&[1, s[1], 0], Dtype::I32)?,
            ));
        }
        let ids = ops::zeros(&NO_TOPK_IDS, Dtype::I32)?;
        let mut w = winners(l.call(&self.tile, &[scores, &ids, &l.meta_i32()])?);
        for runs in merge_runs(count, tiles) {
            w = self.merge.groups(&w, count, runs)?;
        }
        Ok(w)
    }

    /// The top `count` of two sorted winner sets (`_merge_topk(a, b, count)`, across scan chunks).
    pub(crate) fn merge(&self, a: &Winners, b: &Winners, count: i32) -> Result<Winners> {
        self.merge.pair(a, b, count)
    }
}

/// The kernels of `decode::index`, built once per rank.
pub(crate) struct IndexKernels {
    pub(crate) rope: Rope,
    pub(crate) pack: PackKv,
    pub(crate) fp4_act: Fp4Act,
    pub(crate) scores: IndexScores,
    pub(crate) select: IndexSelect,
    pub(crate) tile_topk: TileTopk,
}

impl IndexKernels {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            rope: Rope::new()?,
            pack: PackKv::new()?,
            fp4_act: Fp4Act::new()?,
            scores: IndexScores::new()?,
            select: IndexSelect::new()?,
            tile_topk: TileTopk::new()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use leo_mlx::test::gpu_lock;
    use serde_json::Value;

    use super::*;
    use crate::kernels::census::{self, decode, dtype, ints, prefill, template};

    /// `candidate_block_size` of the model.
    const CANDIDATE_BLOCK: i32 = 8;
    const SOURCES: [&KernelDef; 7] = [&ROPE, &PACK, &FP4_ACT, &SCORES, &SELECT, &TILE_TOPK, &MERGE];
    #[test]
    fn sources_match_manifest() {
        let m = decode();
        for s in SOURCES {
            census::check_def(m, s);
        }
    }

    /// The prefill census recorded the merge too; it is the same text.
    #[test]
    fn merge_matches_prefill_census() {
        census::check_def(
            prefill(),
            &KernelDef {
                source: (
                    "omlx/prefill/deepseek_v41_sorted_topk_merge.metal",
                    MERGE.source.1,
                ),
                ..MERGE
            },
        );
    }

    /// Leo's launch for a recorded call, from its input shapes and host values only.
    fn replay(c: &Value) -> Launch {
        let input = |name: &str| census::input(c, name);
        let shape = |name: &str| census::in_shape(c, name);
        let meta = || census::in_ints(c, "meta");
        match c["kernel"].as_str().unwrap() {
            "v41_rope_activation" => {
                rope_launch(&shape("x"), dtype(&input("x")["dtype"]), &shape("cosv"))
            }
            "v41_pack_kv_exact" => {
                let x = shape("x");
                let mode = match x.last() {
                    Some(512) => PackMode::Kv,
                    Some(128) => PackMode::IndexKey,
                    d => panic!("pack of {d:?}"),
                };
                pack_launch(&x, mode)
            }
            "leo_fp4_act" => fp4_act_launch(&shape("x"), dtype(&input("x")["dtype"])),
            "deepseek_v41_packed_index_mma" => {
                let meta = meta();
                let cand = shape("candidates");
                let cand = (cand != NO_SCORE_CANDIDATES).then(|| cand[2]);
                let q = shape("q");
                let dt = dtype(&input("q")["dtype"]);
                scores_launch(&q, dt, shape("keys")[1], cand, meta[3], meta[4], meta[5])
            }
            "deepseek_v41_index_select" => {
                let s = shape("scores");
                let count = ints(&c["outputs"][0]["shape"])[2];
                select_launch(s[1], s[2], count, shape("cand") != NO_SELECT_CANDIDATES)
            }
            "deepseek_v41_tile_topk" => {
                assert_eq!(shape("ids"), NO_TOPK_IDS);
                let (meta, s) = (meta(), shape("scores"));
                // block_size and force_latest are the caller's choice, not in the shapes or meta.
                let block = census::tint(c, "BLOCK");
                let force = census::tbool(c, "FORCE");
                let sel = TileSelect {
                    count: meta[5],
                    block,
                    offset: meta[1],
                    latest: force.then_some((meta[3], meta[4])),
                };
                tile_topk_launch(s[1], s[2], &sel)
            }
            "deepseek_v41_sorted_topk_merge" => {
                let (meta, a, b) = (meta(), shape("a_scores"), shape("b_scores"));
                assert_eq!((shape("a_ids"), shape("b_ids")), (a.clone(), b.clone()));
                merge_launch(a[1], a[2], b[2], meta[3], meta[2])
            }
            k => panic!("{k}"),
        }
        .unwrap()
    }

    /// Replays the calls of the kernels in `SOURCES` among `calls` and compares every launch argument; returns the
    /// count of replayed calls per kernel.
    fn replay_calls(calls: &Value) -> BTreeMap<&str, usize> {
        let mut replayed = BTreeMap::new();
        for c in calls.as_array().unwrap() {
            let name = c["kernel"].as_str().unwrap();
            let Some(src) = SOURCES.iter().find(|s| s.name == name) else {
                continue;
            };
            let what = format!("{name} at {}", c["at"]);
            assert_eq!(census::names(&c["inputs"]), src.inputs, "{what}");
            let l = replay(c);
            let mut want = template(&c["template"]);
            if name == ROPE.name {
                // recorded with the call's own element and row counts
                let x = census::in_shape(c, "x");
                assert_eq!((want[1].0, want[4].0), ("N", "L"), "{what}");
                assert_eq!(want[1].1, TArg::Int(size(&x)), "{what}");
                assert_eq!(want[4].1, TArg::Int(x[1]), "{what}");
                want[1].1 = TArg::Int(ROPE_ROWS * size(&x[2..]));
                want[4].1 = TArg::Int(ROPE_ROWS);
            }
            assert_eq!(l.template, want, "{what}");
            let u = |v: &Value| ints(v).iter().map(|&d| d as u32).collect::<Vec<_>>();
            assert_eq!(l.grid.to_vec(), u(&c["grid"]), "{what}");
            assert_eq!(l.threadgroup.to_vec(), u(&c["threadgroup"]), "{what}");
            assert!(c["init_value"].is_null(), "{what}");
            let outs = c["outputs"].as_array().unwrap();
            let shapes: Vec<Vec<i32>> = outs.iter().map(|o| ints(&o["shape"])).collect();
            let dtypes: Vec<Dtype> = outs.iter().map(|o| dtype(&o["dtype"])).collect();
            assert_eq!(l.out_shapes, shapes, "{what}");
            assert_eq!(l.out_dtypes, dtypes, "{what}");
            let meta = c["inputs"]
                .as_array()
                .unwrap()
                .iter()
                .find(|i| i["name"] == "meta")
                .map_or(vec![], |i| ints(&i["value"]));
            assert_eq!(l.meta, meta, "{what}");
            *replayed.entry(name).or_insert(0) += 1;
        }
        replayed
    }

    #[test]
    fn launches_match_manifest() {
        let m = decode();
        // Every kernel here but the merge has calls in the decode part, and every one of them was replayed.
        let decode = replay_calls(&m["parts"]["decode"]["calls"]);
        assert_eq!(decode.len(), SOURCES.len() - 1, "{decode:?}");
        assert!(!decode.contains_key(MERGE.name));
        assert_eq!(decode.values().sum::<usize>(), 32, "{decode:?}");
        // Past one tile (decode_long): all of them, the merge's grouped calls included.
        let long = replay_calls(&m["parts"]["decode_long"]["calls"]);
        assert_eq!(long.len(), SOURCES.len(), "{long:?}");
        assert_eq!(long[MERGE.name], 2, "{long:?}");
        assert_eq!(long.values().sum::<usize>(), 15, "{long:?}");
    }

    /// The pair merge (`runs` 0) and FANIN 4 run only in the prefill census (rows > 1); replay its merge calls.
    #[test]
    fn merge_launches_match_prefill_manifest() {
        let m = prefill();
        let calls: Vec<Value> = m["parts"]["prefill"]["calls"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|c| c["kernel"] == MERGE.name)
            .cloned()
            .collect();
        let pairs = calls
            .iter()
            .filter(|c| c["template"][0][1] == false)
            .count();
        assert!(
            pairs > 0 && pairs < calls.len(),
            "{pairs} of {}",
            calls.len()
        );
        let n = calls.len();
        let calls = Value::Array(calls);
        assert_eq!(replay_calls(&calls)[MERGE.name], n);
    }

    #[test]
    fn launch_geometry() {
        let sel = |count, block, offset, latest| TileSelect {
            count,
            block,
            offset,
            latest,
        };
        let tk = |blocks: i32| tile_topk_launch(1, blocks * 8, &sel(2048, 8, 0, Some((0, 1))));
        assert_eq!(tk(4096).unwrap().meta, [4096, 0, 32768, 0, 1, 2048, 1]);
        // 4097 blocks: two tiles of 4096, one grouped FANIN-2 merge.
        let l = tk(4097).unwrap();
        assert_eq!(l.meta, [4097, 0, 32776, 0, 1, 2048, 2]);
        assert_eq!(l.out_shapes, vec![vec![1, 1, 4096]; 2]);
        assert_eq!(merge_runs(2048, 2), [2]);
        // decode_long's 8251 blocks: 3 tiles, merges of 3 runs (2 groups) then 2.
        assert_eq!(merge_runs(2048, 3), [3, 2]);
        let m = merge_launch(1, 3 * 2048, 3 * 2048, 2048, 3).unwrap();
        assert_eq!(
            (m.grid, m.out_shapes[0].clone()),
            ([4096, 1, 2], vec![1, 1, 4096])
        );
        // A 524288-key chunk at count 512: 128 tiles, FANIN 4.
        let ids = tile_topk_launch(1, 524_288, &sel(512, 1, 524_288, None)).unwrap();
        assert_eq!(ids.meta, [524_288, 524_288, 524_288, 0, 1, 512, 128]);
        assert_eq!(ids.template[3], ("FORCE", TArg::Bool(false)));
        assert_eq!(merge_runs(512, 128), [128, 32, 8, 2]);
        assert_eq!(merge_runs(512, 147), [147, 37, 10, 3]);
        // The cross-chunk pair merge, with a short second run.
        let p = merge_launch(1, 512, 3, 512, 0).unwrap();
        assert_eq!(
            (p.grid, p.meta.clone()),
            ([768, 1, 1], vec![512, 3, 0, 512])
        );
        assert!(merge_launch(1, 2, 3, 8, 0).is_err());
        assert!(merge_launch(1, 4096, 4096, 2048, 3).is_err());
        assert!(merge_launch(1, 4096, 4096, 4096, 0).is_err());
        assert!(tile_topk_launch(1, 99_999, &sel(4096, 1, 0, None)).is_err());
        assert!(scores_launch(&[1, 1, 4, 128], Dtype::BF16, 3, None, 0, 1, 0).is_err());
        assert!(scores_launch(&[1, 1, 32, 256], Dtype::BF16, 3, None, 0, 1, 0).is_err());
        assert!(scores_launch(&[1, 1, 32, 128], Dtype::BF16, 3, None, 0, 1, -1).is_err());
    }

    // ---- exact CPU references (GPU tests) ----

    /// SplitMix64.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// Uniform in lo..=hi.
        fn int(&mut self, lo: i32, hi: i32) -> i32 {
            lo + (self.next() % (hi - lo + 1) as u64) as i32
        }
    }

    /// f32 to bf16, round to nearest even (finite values).
    fn bf16(f: f32) -> f32 {
        let b = f.to_bits();
        f32::from_bits((b + 0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
    }

    fn pow2(e: i32) -> f32 {
        f32::from_bits(((e + 127) as u32) << 23)
    }

    /// A bf16 array of bf16-exact values.
    fn bf16_array(v: &[f32], shape: &[i32]) -> Array {
        assert!(v.iter().all(|&x| bf16(x).to_bits() == x.to_bits()));
        ops::astype(&Array::from_slice(v, shape), Dtype::BF16).unwrap()
    }

    fn f32_bits(a: &Array) -> Vec<u32> {
        let v: Vec<f32> = ops::astype(a, Dtype::F32).unwrap().to_vec().unwrap();
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Random bf16 values of every magnitude, -0 and values that round to -0 included.
    fn activations(rng: &mut Rng, groups: usize, group: usize) -> Vec<f32> {
        let mut x = Vec::new();
        for g in 0..groups {
            let e = rng.int(-30, 30);
            for i in 0..group {
                let m = rng.int(-255, 255) as f32;
                x.push(match (g % 8, i % 7) {
                    (0, _) => 0.0,
                    (1, _) => -0.0,
                    (_, 3) => bf16(-m.abs() * pow2(e - 20)),
                    _ => bf16(m * pow2(e - 7)),
                });
            }
        }
        x
    }

    /// A group of `group` values on and around every fp4 threshold at scale 1 (amax 6).
    fn thresholds(group: usize) -> Vec<f32> {
        let t = [
            0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 0.24, 0.26, 0.74, 0.76, 1.24, 1.26, 1.74, 1.76,
            2.49, 2.51, 3.49, 3.51, 4.99, 5.01, -0.1, -0.0, 0.0,
        ];
        let mut x = Vec::new();
        for (i, &v) in t.iter().cycle().take(group * 4).enumerate() {
            let v = if i % 2 == 1 { -v } else { v };
            x.push(if i % group == 0 { 6.0 } else { bf16(v) });
        }
        x
    }

    /// `leo_fp4_act` = quantization._quantize_activation(bits=4, group 32, e8m0 scales).
    fn fp4_act_ref(x: &[f32]) -> Vec<f32> {
        let mut out = Vec::new();
        for g in x.chunks(32) {
            let amax = g.iter().fold(0f32, |m, v| m.max(v.abs()));
            let scale = e8m0_scale(amax.max(6.0 * f32::MIN_POSITIVE)).0;
            for &v in g {
                let s = (v / scale).clamp(-6.0, 6.0);
                let q = fp4_value(fp4_code(s.abs()));
                let r = if s < 0.0 {
                    -q
                } else if s > 0.0 {
                    q
                } else {
                    0.0
                };
                out.push(bf16(r * scale));
            }
        }
        out
    }

    /// fast_round_scale: 2^ceil(log2(amax * fp32(1/6))) from the product's bits, and its e8m0 byte.
    fn e8m0_scale(amax: f32) -> (f32, u8) {
        let b = (amax * f32::from_bits(0x3e2a_aaab)).to_bits();
        let e = ((b >> 23) & 0xff) as i32 - 127 + i32::from(b & 0x7f_ffff != 0);
        (pow2(e), (e + 127) as u8)
    }

    /// E2M1 magnitude code of a in [0, 6]: midpoint ties to the even code.
    fn fp4_code(a: f32) -> u8 {
        [
            (0.25, false),
            (0.75, true),
            (1.25, false),
            (1.75, true),
            (2.5, false),
            (3.5, true),
            (5.0, false),
        ]
        .iter()
        .filter(|&&(t, inclusive)| if inclusive { a >= t } else { a > t })
        .count() as u8
    }

    fn fp4_value(code: u8) -> f32 {
        let v = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
        if code & 8 != 0 { -v } else { v }
    }

    /// quantization.round_fp8: E4M3FN, round to nearest even, finite saturation.
    fn round_fp8(x: f32) -> f32 {
        let a = x.abs().min(448.0);
        let e = ((a.to_bits() >> 23) & 0xff) as i32 - 127;
        let step = pow2((e - 3).max(-9));
        let sign = if x > 0.0 {
            1.0
        } else if x < 0.0 {
            -1.0
        } else {
            0.0
        };
        sign * ((a / step).round_ties_even() * step).min(448.0)
    }

    /// E4M3FN bits of a positive value on the grid: m·2^-9 below 2^-6, else (1 + m/8)·2^(E-7).
    fn fp8_bits(q: f32) -> u8 {
        let b = q.to_bits();
        let e = (b >> 23) & 0xff;
        if e <= 120 {
            (q * 512.0).round_ties_even() as u8
        } else {
            (((e - 120) << 3) | ((b >> 20) & 7)) as u8
        }
    }

    /// quantization._pack_activation(bits=4) of rows of d values.
    fn pack_ref(x: &[f32], d: usize, mode: PackMode) -> Vec<u8> {
        let g = mode.group() as usize;
        let min = f32::from_bits(mode.min_bits() as u32);
        let mut out = Vec::new();
        for row in x.chunks(d) {
            let (mut codes, mut scales) = (Vec::new(), Vec::new());
            for grp in row.chunks(g) {
                let amax = grp.iter().fold(0f32, |m, v| m.max(v.abs())).max(min);
                let (scale, byte) = if mode.e4m3() {
                    let s = round_fp8(amax / 6.0);
                    (s, fp8_bits(s))
                } else {
                    e8m0_scale(amax)
                };
                for &v in grp {
                    let s = (v / scale).clamp(-6.0, 6.0);
                    codes.push(fp4_code(s.abs()) | (u8::from(s < 0.0) << 3));
                }
                scales.push(byte);
            }
            out.extend(codes.chunks(2).map(|p| p[0] | (p[1] << 4)));
            out.extend(scales);
        }
        out
    }

    #[test]
    fn fp4_act_matches_reference() {
        let _g = gpu_lock();
        let k = Fp4Act::new().unwrap();
        let mut x = thresholds(32);
        x.extend(activations(&mut Rng(1), 60, 32));
        let a = bf16_array(&x, &[1, 1, 16, 128]);
        let y = k.call(&a).unwrap();
        assert_eq!(y.shape(), [1, 1, 16, 128]);
        assert_eq!(y.dtype(), Dtype::BF16);
        assert_eq!(f32_bits(&y), bits(&fp4_act_ref(&x)));
    }

    #[test]
    fn pack_matches_reference() {
        let _g = gpu_lock();
        let k = PackKv::new().unwrap();
        for (mode, d, width) in [(PackMode::Kv, 512, 288), (PackMode::IndexKey, 128, 68)] {
            let g = mode.group() as usize;
            let mut x = thresholds(g);
            x.resize(d, 1.5);
            x.extend(activations(&mut Rng(d as u64), 3 * d / g, g));
            let a = bf16_array(&x, &[1, 4, d as i32]);
            let y = k.call(&a, mode).unwrap();
            assert_eq!(y.shape(), [1, 4, width], "{mode:?}");
            assert_eq!(y.to_vec::<u8>().unwrap(), pack_ref(&x, d, mode), "{mode:?}");
        }
    }

    #[test]
    fn rope_matches_reference() {
        let _g = gpu_lock();
        let k = Rope::new().unwrap();
        let mut rng = Rng(7);
        // x = n/16 and cos, sin = k/64: every product and sum is exact in f32, so FMA contraction cannot
        // change the result and the reference is exact.
        for shape in [vec![1, 1, 32, 128], vec![1, 1, 512], vec![1, 2, 512]] {
            let (l, d, rd) = (shape[1] as usize, shape[shape.len() - 1] as usize, 64);
            let n = shape.iter().product::<i32>() as usize;
            let x: Vec<f32> = (0..n).map(|_| rng.int(-255, 255) as f32 / 16.0).collect();
            let mut table = || -> Vec<f32> {
                (0..l * rd / 2)
                    .map(|_| rng.int(-64, 64) as f32 / 64.0)
                    .collect()
            };
            let (cos, sin) = (table(), table());
            let t = [l as i32, rd as i32 / 2];
            let y = k
                .call(
                    &bf16_array(&x, &shape),
                    &Array::from_slice(&cos, &t),
                    &Array::from_slice(&sin, &t),
                )
                .unwrap();
            assert_eq!(y.shape(), shape);
            let row = n / l;
            let mut want = x.clone();
            for i in (0..n).step_by(2) {
                let dd = i % d;
                if dd >= d - rd {
                    let p = ((i / row) % l) * (rd / 2) + (dd - (d - rd)) / 2;
                    let (a, b) = (x[i], x[i + 1]);
                    want[i] = bf16(a * cos[p] - b * sin[p]);
                    want[i + 1] = bf16(a * sin[p] + b * cos[p]);
                }
            }
            assert_eq!(f32_bits(&y), bits(&want), "{shape:?}");
        }
    }

    struct ScoreCase {
        heads: usize,
        keys: usize,
        start: i32,
        ratio: i32,
        candidates: Option<Vec<i32>>,
        /// The cache index of the first key (a later scan chunk).
        key_start: i32,
    }

    #[test]
    fn scores_match_reference() {
        let _g = gpu_lock();
        let k = IndexScores::new().unwrap();
        let mut rng = Rng(11);
        let d = 128;
        let row = d / 2 + d / 32;
        let cand = vec![-1, -1, 0, 3, 4, 9, 10, 11, 15, 16, 17, 30, 31, 36, 37, 50];
        let cases = [
            // Keys 31.. are past the visible 31.
            ScoreCase {
                heads: 32,
                keys: 37,
                start: 30,
                ratio: 1,
                candidates: None,
                key_start: 0,
            },
            ScoreCase {
                heads: 32,
                keys: 20,
                start: 33,
                ratio: 2,
                candidates: None,
                key_start: 0,
            },
            ScoreCase {
                heads: 32,
                keys: 600,
                start: 1300,
                ratio: 2,
                candidates: None,
                key_start: 0,
            },
            ScoreCase {
                heads: 16,
                keys: 45,
                start: 40,
                ratio: 1,
                candidates: None,
                key_start: 0,
            },
            ScoreCase {
                heads: 8,
                keys: 33,
                start: 70,
                ratio: 2,
                candidates: None,
                key_start: 0,
            },
            ScoreCase {
                heads: 32,
                keys: 37,
                start: 30,
                ratio: 1,
                candidates: Some(cand.clone()),
                key_start: 0,
            },
            ScoreCase {
                heads: 16,
                keys: 40,
                start: 35,
                ratio: 1,
                candidates: Some(cand),
                key_start: 0,
            },
            ScoreCase {
                heads: 32,
                keys: 0,
                start: 5,
                ratio: 1,
                candidates: Some(vec![-1, 0, 1]),
                key_start: 0,
            },
            ScoreCase {
                heads: 32,
                keys: 0,
                start: 5,
                ratio: 1,
                candidates: None,
                key_start: 0,
            },
            // A later chunk: keys 20..60 of the cache, 51 visible, so its rows 31.. score -inf.
            ScoreCase {
                heads: 32,
                keys: 40,
                start: 50,
                ratio: 1,
                candidates: None,
                key_start: 20,
            },
            // Keys 600..640 at ratio 2, 625 visible.
            ScoreCase {
                heads: 32,
                keys: 40,
                start: 1250,
                ratio: 2,
                candidates: None,
                key_start: 600,
            },
            // Every key of the chunk visible.
            ScoreCase {
                heads: 16,
                keys: 33,
                start: 9000,
                ratio: 1,
                candidates: None,
                key_start: 524_288 / 64,
            },
        ];
        for c in cases {
            let h = c.heads;
            // Small dyadic values: every dot product and head sum is exact in f32 in any order, so only the
            // kernel's bf16 rounding points remain, and the reference takes them too.
            let q: Vec<f32> = (0..h * d).map(|_| rng.int(-8, 8) as f32 / 4.0).collect();
            let w: Vec<f32> = (0..h)
                .map(|_| [-1.0, -0.5, 0.5, 1.0][rng.int(0, 3) as usize])
                .collect();
            let keys: Vec<u8> = (0..c.keys * row)
                .map(|i| {
                    if i % row < d / 2 {
                        rng.int(0, 255) as u8
                    } else {
                        (127 + rng.int(-2, 1)) as u8
                    }
                })
                .collect();
            let key = |r: usize, dd: usize| {
                let b = keys[r * row + dd / 2] >> ((dd % 2) * 4);
                fp4_value(b & 15) * pow2(i32::from(keys[r * row + d / 2 + dd / 32]) - 127)
            };
            let visible = (c.start + 1) / c.ratio;
            let width = c.candidates.as_ref().map_or(c.keys, Vec::len);
            let want: Vec<f32> = (0..width)
                .map(|pos| {
                    let r = c.candidates.as_ref().map_or(pos as i32, |v| v[pos]);
                    if r < 0 || r as usize >= c.keys || r + c.key_start >= visible {
                        return f32::NEG_INFINITY;
                    }
                    let total: f32 = (0..h)
                        .map(|hh| {
                            let dot: f32 =
                                (0..d).map(|dd| q[hh * d + dd] * key(r as usize, dd)).sum();
                            bf16(bf16(dot).max(0.0) * w[hh])
                        })
                        .sum();
                    bf16(total)
                })
                .collect();
            let cand = c
                .candidates
                .as_ref()
                .map(|v| Array::from_slice(v, &[1, 1, v.len() as i32]));
            let y = k
                .call(
                    &bf16_array(&q, &[1, 1, h as i32, d as i32]),
                    &Array::from_slice(&keys, &[1, c.keys as i32, row as i32]),
                    &Array::from_slice(&w, &[1, 1, h as i32]),
                    c.start,
                    c.ratio,
                    cand.as_ref(),
                    c.key_start,
                )
                .unwrap();
            let what = format!(
                "{h} heads, {} keys from {}, width {width}, start {}, ratio {}",
                c.keys, c.key_start, c.start, c.ratio
            );
            assert_eq!(y.shape(), [1, 1, width as i32], "{what}");
            assert_eq!(bits(&y.to_vec::<f32>().unwrap()), bits(&want), "{what}");
        }
    }

    /// Scores from a small set (many ties), -0 and +0 mixed in, some -inf.
    fn tied_scores(rng: &mut Rng, n: usize, zeros: bool) -> Vec<f32> {
        (0..n)
            .map(|_| match rng.int(0, 11) {
                0 => f32::NEG_INFINITY,
                1 if zeros => -0.0,
                2 if zeros => 0.0,
                v => (v - 6) as f32 * 0.5,
            })
            .collect()
    }

    /// `sort(where(score > -inf, id, -1))` of the top `count` by score descending, ties to the lower position.
    fn select_ref(s: &[f32], count: usize, cand: Option<&[i32]>) -> Vec<i32> {
        let mut order: Vec<usize> = (0..s.len()).collect();
        order.sort_by(|&a, &b| s[b].partial_cmp(&s[a]).unwrap().then(a.cmp(&b)));
        let mut ids: Vec<i32> = order
            .iter()
            .take(count)
            .map(|&p| {
                if s[p] > f32::NEG_INFINITY {
                    cand.map_or(p as i32, |c| c[p])
                } else {
                    -1
                }
            })
            .collect();
        ids.resize(count, -1);
        ids.sort();
        ids
    }

    #[test]
    fn select_matches_reference() {
        let _g = gpu_lock();
        let k = IndexSelect::new().unwrap();
        let mut rng = Rng(13);
        for (n, count, with_cand) in [
            (0, 0, false),
            (0, 4, false),
            (5, 0, false),
            (3, 3, false),
            (3, 5, false),
            (10, 10, false),
            (600, 512, false),
            (600, 600, false),
            (4096, 512, false),
            (600, 512, true),
            (1104, 512, true),
        ] {
            let mut s = tied_scores(&mut rng, n, true);
            if n == 10 {
                s.fill(f32::NEG_INFINITY);
            }
            // Ascending candidates, -1 (scored -inf) first, as layer 20's expanded blocks are.
            let cand: Vec<i32> = (0..n as i32)
                .map(|i| if i < 40 { -1 } else { i * 3 + 7 })
                .collect();
            if with_cand {
                s[..40].fill(f32::NEG_INFINITY);
            }
            let ca = with_cand.then(|| Array::from_slice(&cand, &[1, 1, n as i32]));
            let ids = k
                .call(
                    &Array::from_slice(&s, &[1, 1, n as i32]),
                    count,
                    ca.as_ref(),
                )
                .unwrap();
            let what = format!("n {n}, count {count}, candidates {with_cand}");
            assert_eq!(ids.shape(), [1, 1, count], "{what}");
            let want = select_ref(&s, count as usize, with_cand.then_some(&cand[..]));
            assert_eq!(ids.to_vec::<i32>().unwrap(), want, "{what}");
        }
    }

    /// `_tile_topk`: block maxima (with `sel.latest`, the latest visible key's block +inf), the top `count` by
    /// value descending, ties to the lower block id; ids from `sel.offset` on.
    fn tile_topk_ref(s: &[f32], sel: &TileSelect) -> (Vec<f32>, Vec<i32>) {
        let block = sel.block as usize;
        let width = s.len().div_ceil(block);
        let forced = sel.latest.and_then(|(start, ratio)| {
            let length = (start + 1) / ratio;
            (length > 0).then(|| (length - 1) / sel.block)
        });
        let v: Vec<f32> = (0..width)
            .map(|p| {
                if forced == Some(p as i32 + sel.offset) {
                    f32::INFINITY
                } else {
                    let end = ((p + 1) * block).min(s.len());
                    s[p * block..end]
                        .iter()
                        .fold(f32::NEG_INFINITY, |m, &x| m.max(x))
                }
            })
            .collect();
        let mut order: Vec<usize> = (0..width).collect();
        order.sort_by(|&a, &b| v[b].partial_cmp(&v[a]).unwrap().then(a.cmp(&b)));
        order.truncate((sel.count as usize).min(width));
        (
            order.iter().map(|&p| v[p]).collect(),
            order.iter().map(|&p| p as i32 + sel.offset).collect(),
        )
    }

    /// [`rope_template`] stands for every row count: the values are those of the kernel built as recorded, with the call's
    /// own N and L. The counts on each served shape, and the ends of a prompt chunk's range.
    fn check_rope_does_not_depend_on_its_bounds(every: &[i32]) {
        let _g = gpu_lock();
        let k = ROPE.build().unwrap();
        let mut rng = Rng(23);
        let run = |x: &Array, cos: &Array, sin: &Array, own: bool, inverse: bool| {
            let s = x.shape();
            let mut l = rope_launch(&s, x.dtype(), &cos.shape()).unwrap();
            l.template = rope_template(&s, x.dtype(), cos.shape()[1] * 2, inverse, false).unwrap();
            if own {
                l.template[1].1 = TArg::Int(size(&s));
                l.template[4].1 = TArg::Int(s[1]);
            }
            let y = one(l.call(&k, &[x, cos, sin]).unwrap());
            ops::view(&y, Dtype::U16).unwrap().to_vec::<u16>().unwrap()
        };
        // (heads, D, rotary, inverse): the draft's q, its output and its keys, the index query and key, the taps
        for (heads, d, rd, inverse, counts) in [
            (32, 512, 64, false, every),
            (32, 512, 64, true, every),
            (1, 512, 64, false, every),
            (32, 128, 64, false, every),
            (1, 128, 64, false, every),
            (1, 512, 64, false, &[1023, 4095, 4096]),
        ] {
            let max = *counts.last().unwrap();
            let floats = |rng: &mut Rng, n: i32, scale: f32| -> Vec<f32> {
                let mut unit = || rng.int(-(1 << 20), 1 << 20) as f32 / (1 << 20) as f32;
                (0..n).map(|_| unit() * scale).collect()
            };
            let x = Array::from_slice(&floats(&mut rng, max * heads * d, 4.0), &[max, heads * d]);
            let x = ops::astype(&x, Dtype::BF16).unwrap();
            let angles = floats(&mut rng, max * rd / 2, 3.2);
            let table = |f: fn(f32) -> f32| {
                let v: Vec<f32> = angles.iter().map(|&a| f(a)).collect();
                Array::from_slice(&v, &[max, rd / 2])
            };
            let (cos, sin) = (table(f32::cos), table(f32::sin));
            for &l in counts {
                let rows = |a: &Array| ops::slice(a, &[0, 0], &[l, a.shape()[1]], &[1, 1]).unwrap();
                let x = ops::reshape(&rows(&x), &[1, l, heads, d]).unwrap();
                let (cos, sin) = (rows(&cos), rows(&sin));
                assert!(
                    run(&x, &cos, &sin, false, inverse) == run(&x, &cos, &sin, true, inverse),
                    "{l} rows of {heads} x {d}, inverse {inverse}"
                );
            }
        }
        let template = |x: &[i32]| rope_template(x, Dtype::BF16, 64, false, false);
        assert!(template(&[2, 5, 512]).is_err());
        assert!(template(&[1, ROPE_ROWS + 1, 512]).is_err());
        assert!(template(&[1, 4096, 64, 512]).is_ok());
    }

    #[test]
    fn rope_does_not_depend_on_its_bounds() {
        check_rope_does_not_depend_on_its_bounds(&[1, 2, 5, 17, 40]);
    }

    #[test]
    #[ignore = "check-long: compiles the recorded kernel for every row count from 1 to 40"]
    fn rope_does_not_depend_on_its_bounds_long() {
        check_rope_does_not_depend_on_its_bounds(&(1..=40).collect::<Vec<_>>());
    }

    #[test]
    fn tile_topk_matches_reference() {
        let _g = gpu_lock();
        let k = TileTopk::new().unwrap();
        let mut rng = Rng(17);
        let blocks = |count, offset, start, ratio| TileSelect {
            count,
            block: CANDIDATE_BLOCK,
            offset,
            latest: Some((start, ratio)),
        };
        let keys = |count, offset| TileSelect {
            count,
            block: 1,
            offset,
            latest: None,
        };
        for (n, sel) in [
            (0, blocks(2048, 0, 0, 1)),
            (20, blocks(2048, 0, 19, 1)),
            (1101, blocks(138, 0, 1100, 1)),
            (4800, blocks(2048, 0, 9599, 2)),
            (4800, blocks(100, 0, 0, 2)),
            (4800, blocks(2048, 0, 2000, 1)),
            (32768, blocks(2048, 0, 32767, 1)),
            // Past one tile: 4097 blocks (2 tiles), decode_long's 8251 (3 tiles, merges of 3 then 2 runs),
            // 8750 at count 138 (3 tiles, one FANIN-4 merge), ratio 2 over 5000 blocks.
            (32776, blocks(2048, 0, 32775, 1)),
            (66001, blocks(2048, 0, 66000, 1)),
            (70000, blocks(138, 0, 69999, 1)),
            (40000, blocks(2048, 0, 79999, 2)),
            // A later scan chunk (keys from 524288): its block ids from 65536, the forced block inside it, then
            // past it.
            (40000, blocks(2048, 65536, 524_288 + 39_990, 1)),
            (40000, blocks(2048, 65536, 2_000_000, 1)),
            // Single keys (the full-scan top-512 of a chunk): 147 tiles, FANIN-4 merges of 147, 37, 10, 3
            // runs; and a short chunk at an offset.
            (600_000, keys(512, 0)),
            (5000, keys(512, 524_288)),
        ] {
            let mut s = tied_scores(&mut rng, n, false);
            if n > 1000 {
                // Whole blocks of -inf.
                s[200..400].fill(f32::NEG_INFINITY);
            }
            let (v, ids) = k
                .call(&Array::from_slice(&s, &[1, 1, n as i32]), &sel)
                .unwrap();
            let (wv, wids) = tile_topk_ref(&s, &sel);
            let what = format!("n {n}, {sel:?}");
            assert_eq!(v.shape(), [1, 1, wv.len() as i32], "{what}");
            assert_eq!(ids.shape(), [1, 1, wv.len() as i32], "{what}");
            assert_eq!(bits(&v.to_vec::<f32>().unwrap()), bits(&wv), "{what}");
            assert_eq!(ids.to_vec::<i32>().unwrap(), wids, "{what}");
        }
    }

    /// Sorted winners of n entries with distinct ids from `ids` (tied values, some -inf).
    fn sorted_run(
        rng: &mut Rng,
        n: usize,
        ids: &mut impl Iterator<Item = i32>,
    ) -> (Vec<f32>, Vec<i32>) {
        let v = tied_scores(rng, n, false);
        let mut run: Vec<(f32, i32)> = v.into_iter().zip(ids.by_ref()).collect();
        run.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        run.into_iter().unzip()
    }

    #[test]
    fn merge_pair_matches_reference() {
        let _g = gpu_lock();
        let k = SortedTopkMerge::new().unwrap();
        let mut rng = Rng(19);
        for (na, nb, count) in [
            (512, 512, 512),
            (512, 3, 512),
            (2048, 2048, 2048),
            (2048, 700, 2048),
            (5, 7, 8),
            (300, 300, 100),
        ] {
            // Interleaved ids, so ties between the runs are broken both ways.
            let mut ids = (0..).map(|i: i32| (i * 7919) % 100_003);
            let (av, ai) = sorted_run(&mut rng, na, &mut ids);
            let (bv, bi) = sorted_run(&mut rng, nb, &mut ids);
            let w = |v: &[f32], i: &[i32]| {
                let shape = [1, 1, v.len() as i32];
                (Array::from_slice(v, &shape), Array::from_slice(i, &shape))
            };
            let (v, i) = k.pair(&w(&av, &ai), &w(&bv, &bi), count as i32).unwrap();
            let mut all: Vec<(f32, i32)> = av.iter().copied().zip(ai.iter().copied()).collect();
            all.extend(bv.iter().copied().zip(bi.iter().copied()));
            all.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
            all.truncate(count);
            let (wv, wi): (Vec<f32>, Vec<i32>) = all.into_iter().unzip();
            let what = format!("na {na}, nb {nb}, count {count}");
            assert_eq!(v.shape(), [1, 1, count as i32], "{what}");
            assert_eq!(bits(&v.to_vec::<f32>().unwrap()), bits(&wv), "{what}");
            assert_eq!(i.to_vec::<i32>().unwrap(), wi, "{what}");
        }
    }
}
