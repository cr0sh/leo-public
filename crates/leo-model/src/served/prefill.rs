//! The prefill's part of the load step: the graphs of the prefills whose pipelines differ, from the prefill calls
//! themselves on zeros (`Model::prefill_taps` and the others). While pipelines are collected the Engram's reader stages
//! nothing, so no row is read from disk.

use anyhow::Result;
use leo_mlx::Dtype;
use leo_tp::Collective;

use super::{cache, zeros};
use crate::batch::MAX_BATCH;
use crate::blocks::{HIT_ORIGIN_MIN, PREFIX_BLOCK, PREFIX_UNIT};
use crate::{Cache, Model, PrefillPart, RowSpan};

/// Rows of a cold prompt from which pipelines change, one count for each set of them: up to 9 rows each count has its
/// own (vector kernels, inputs of fewer than 8 values, the short MoE paths); then MLX's split products (12), its
/// elementwise forms for 65,536 values or more (13), the tensor-unit attention (16), the sorted MoE and the sort's block
/// sizes (32, 64, 100, 171, and 2,049 rows sort by merging), and products whose rows are a multiple of 32, 64 or 128 or
/// not.
const ROWS: [usize; 21] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 16, 32, 33, 64, 65, 100, 128, 171, 2_049, 4_096,
];

/// `n` token ids, all n-grams of them different up to the vocabulary's size.
fn tokens(m: &Model, n: usize) -> Vec<u32> {
    (0..n).map(|i| (i % m.cfg.vocab()) as u32).collect()
}

/// One prefill of `tokens` after `context` cached ones.
fn after(m: &Model, comm: &dyn Collective, context: usize, tokens: &[u32]) -> Result<()> {
    let mut cache = match context {
        0 => m.new_cache(),
        _ => cache(m, context)?,
    };
    m.prefill_taps(tokens, &mut cache, comm).map(drop)
}

/// The cache of a prefix hit of `prefix` tokens: the compressed rows and index keys only.
pub(crate) fn restored(m: &Model, prefix: usize) -> Result<Cache> {
    let mut c = cache(m, prefix)?;
    for (l, fresh) in c.layers.iter_mut().zip(m.new_cache().layers) {
        l.window = fresh.window;
        l.history = fresh.history;
    }
    Ok(c)
}

/// The replay after a hit of `prefix` tokens and `rows` new ones, chunked on the absolute grid.
fn replay(m: &Model, comm: &dyn Collective, prefix: usize, rows: usize) -> Result<()> {
    let prompt = tokens(m, prefix + rows);
    m.prefill_replay(&prompt, &mut restored(m, prefix)?, comm, true, false)
        .map(drop)
}

/// The first call after a deep hit, whose first chunk is the replay and a block of new rows in one.
fn crossing(m: &Model, comm: &dyn Collective, prefix: usize) -> Result<()> {
    let prompt = tokens(m, prefix + PREFIX_BLOCK);
    m.prefill_replay_hit(
        &prompt,
        prefix,
        &mut restored(m, prefix)?,
        comm,
        true,
        false,
    )
    .map(drop)
}

/// A batched prefill of parts of (context, rows).
fn batch(m: &Model, comm: &dyn Collective, parts: &[(usize, usize)]) -> Result<()> {
    let ids: Vec<Vec<u32>> = parts.iter().map(|p| tokens(m, p.1)).collect();
    let mut caches = parts
        .iter()
        .map(|p| match p.0 {
            0 => Ok(m.new_cache()),
            context => cache(m, context),
        })
        .collect::<Result<Vec<_>>>()?;
    let mut parts: Vec<PrefillPart<'_>> = ids
        .iter()
        .zip(&mut caches)
        .map(|(tokens, cache)| PrefillPart {
            tokens,
            cache,
            taps: true,
        })
        .collect();
    m.prefill_batch(&mut parts, comm).map(drop)
}

/// A prefill of `rows` rows of which `image` (start, rows) are image rows.
fn image(m: &Model, comm: &dyn Collective, rows: usize, image: &[(usize, usize)]) -> Result<()> {
    let spans = image
        .iter()
        .map(|&(start, n)| {
            let rows = zeros(&[n as i32, m.cfg.dim() as i32], Dtype::BF16)?;
            Ok(RowSpan { start, rows })
        })
        .collect::<Result<Vec<_>>>()?;
    let ids = tokens(m, rows);
    m.prefill_spans(&ids, &spans, &mut m.new_cache(), comm, false, false)
        .map(drop)
}

/// The graphs of the prefills whose pipelines differ. The choice follows the row counts and the context lengths; the
/// tokens only decide how many different rows the Engram projects.
pub(super) fn calls(m: &Model, comm: &dyn Collective) -> Result<()> {
    for rows in ROWS {
        after(m, comm, 0, &tokens(m, rows))?;
    }
    // Four and five different Engram rows of more than 8, on their vector kernels: the first tokens differ by what is
    // before them.
    after(m, comm, 0, &[1; 9])?;
    after(m, comm, 0, &[2, 1, 1, 1, 1, 1, 1, 1, 1])?;
    // Fewer than 16 rows after a short context: the attention's kernel is built for the number of blocks of 32 slots,
    // 128 of the window and as many as there are compressed rows. These give 4 to 16 blocks, by the layers without
    // compressed rows, with one per token and with one per two.
    for blocks in [1, 3, 7, 8, 9, 10, 11, 12] {
        after(m, comm, 32 * blocks - 10, &tokens(m, 5))?;
    }
    // From 512 slots the attention on simdgroup matrices, which decodes the selected rows or, for more queries, all;
    // the top-k selection on the native scorer and on the tensor unit; and few keys past one chunk of scores.
    for (context, rows) in [
        (700, 1),
        (700, 8),
        (20_000, 40),
        (20_000, 300),
        (262_144, 2),
    ] {
        after(m, comm, context, &tokens(m, rows))?;
    }
    // Below 4,096 keys the selection takes the queries in groups of up to 512 rows, 262 at 4,000 keys. A last group of
    // one row selects from tiles of up to 4,096 keys: here of 2,048 and of 4,096.
    for (context, rows) in [(1_024, 513), (3_737, 263)] {
        after(m, comm, context, &tokens(m, rows))?;
    }
    // One row after one: fewer than 8 selected slots beside a whole window's.
    after(m, comm, 1, &tokens(m, 1))?;
    replay(m, comm, PREFIX_BLOCK, 0)?;
    crossing(m, comm, HIT_ORIGIN_MIN + PREFIX_UNIT)?;
    // Parts of a batch: their routed experts are one call, the rest each its own.
    for parts in [
        &[(0, 40); 2][..],
        &[(PREFIX_BLOCK, 5); 3],
        &[(PREFIX_BLOCK, 1); 2],
    ] {
        batch(m, comm, parts)?;
    }
    batch(m, comm, &[(PREFIX_BLOCK, 1); MAX_BATCH])?;
    if m.layers.iter().all(|l| l.ffn.gate_bias_vl.is_some()) {
        image(m, comm, 5, &[(1, 2)])?;
        image(m, comm, 40, &[(0, 10), (20, 5)])?;
    }
    Ok(())
}
