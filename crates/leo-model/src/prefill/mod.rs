//! Prefill stage implementations and the prefill driver.

mod attn;
pub(crate) mod batch;
mod engram;
mod ffn;
mod index;
mod pipeline;
#[cfg(test)]
mod pipelines;
mod rows;
mod turn;

pub(crate) use attn::{PrefillAttn, window_idx};
pub use batch::{PREFILL_BATCH_ROWS, PrefillPart};
#[cfg(test)]
pub(crate) use engram::ngram_hash;
pub(crate) use ffn::{
    Forced, MoePath, PrefillFfn, Prefix, Routes, SortedRoutes, mxfp4, with_forced,
    with_route_counts, with_route_dump,
};
#[cfg(test)]
pub(crate) use index::norm;
pub(crate) use index::{native_rows, nax_group, radix_group};
pub(crate) use pipeline::Stages;
pub use pipeline::{
    PrefillPace, set_mem_trace, set_prefill_unpace, with_prefill_next, with_prefill_pace,
};
pub use rows::RowSpan;

use anyhow::{Result, ensure};
use leo_mlx::Array;
use leo_tp::Collective;

use crate::blocks::{BlockRange, PREFIX_UNIT, Prefilled, check_layout, check_unit};
use crate::{Cache, Model};

/// Rows per prefill chunk (omlx prefill step).
pub(crate) const CHUNK: usize = 4096;

/// `tokens` in consecutive chunks of at most `size` rows ([`CHUNK`] in production).
pub(crate) fn chunks(tokens: &[u32], size: usize) -> Vec<&[u32]> {
    tokens.chunks(size).collect()
}

/// Prefills `tokens` after the cache's current position. Never runs the head. With `taps`, also returns the DSpark
/// taps of the chunks reaching into the last 128 positions ([`pipeline::run`]); without, an empty list and nothing
/// built for them.
pub(crate) fn run(
    m: &Model,
    tokens: &[u32],
    cache: &mut Cache,
    comm: &dyn Collective,
    taps: bool,
) -> Result<Vec<(i64, Array)>> {
    Ok(run_in(m, tokens, cache, comm, taps, false, CHUNK)?.taps)
}

/// [`run`] with a configurable chunk size for tests. Capture returns only complete new block ranges.
pub(crate) fn run_in(
    m: &Model,
    tokens: &[u32],
    cache: &mut Cache,
    comm: &dyn Collective,
    taps: bool,
    capture: bool,
    chunk: usize,
) -> Result<Prefilled> {
    run_spans_in(m, tokens, &[], cache, comm, taps, capture, chunk)
}

/// [`run_in`] with `spans` replacing the embedding rows of their positions (absolute, wholly inside the positions
/// this call prefills; validated before anything is built or the cache is touched). Empty `spans`: [`run_in`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_spans_in(
    m: &Model,
    tokens: &[u32],
    spans: &[RowSpan],
    cache: &mut Cache,
    comm: &dyn Collective,
    taps: bool,
    capture: bool,
    chunk: usize,
) -> Result<Prefilled> {
    let next = pipeline::take_next();
    let start = usize::try_from(crate::decode::position(cache)?)?;
    rows::check(spans, m.cfg.dim(), start, start + tokens.len())?;
    check_bias_vl(m, spans)?;
    if capture {
        check_grid(m, start, chunk)?;
    }
    if tokens.is_empty() {
        return Ok(Prefilled::default());
    }
    let end = start + tokens.len();
    i32::try_from(end)?;
    let next = next.as_deref().map(|t| chunks(t, chunk));
    let taps = pipeline::run(
        m,
        &chunks(tokens, chunk),
        spans,
        cache,
        comm,
        taps,
        None,
        next.as_deref(),
    )?;
    finish(cache, start, end, chunk, capture, taps)
}

/// Rebuilds local state using the architectural sliding-window width as the replay lookback.
pub(crate) fn replay_in(
    m: &Model,
    prompt: &[u32],
    cache: &mut Cache,
    comm: &dyn Collective,
    taps: bool,
    capture: bool,
    chunk: usize,
) -> Result<Prefilled> {
    replay_in_with_lookback(m, prompt, &[], cache, comm, taps, capture, chunk, None)
}

/// The bounded replay of a global-only cache restored at its position P (`Model::prefill_replay`), with `lookback`
/// positions before P replayed (None: the window). `spans` (absolute, inside `[0, prompt.len())`, validated before
/// anything is built or the cache is touched) replace the embedding rows of their positions in the replayed
/// positions and the suffix, and mask the Engram history seeded before the replay.
#[allow(clippy::too_many_arguments)]
pub(crate) fn replay_in_with_lookback(
    m: &Model,
    prompt: &[u32],
    spans: &[RowSpan],
    cache: &mut Cache,
    comm: &dyn Collective,
    taps: bool,
    capture: bool,
    chunk: usize,
    lookback: Option<usize>,
) -> Result<Prefilled> {
    replay(
        m, prompt, spans, cache, comm, taps, capture, chunk, lookback, false,
    )
}

/// The first call after the restore of a hit at `origin` whose suffix is chunked from the hit
/// (`Model::prefill_replay_hit`, but for its depth floor): the replay's last window and the suffix's first `chunk`
/// rows are one forward. A longer `lookback` (None: the window) replays the positions before that window first, on
/// the absolute grid.
#[allow(clippy::too_many_arguments)]
pub(crate) fn replay_hit_in(
    m: &Model,
    prompt: &[u32],
    origin: usize,
    cache: &mut Cache,
    comm: &dyn Collective,
    taps: bool,
    capture: bool,
    chunk: usize,
    lookback: Option<usize>,
) -> Result<Prefilled> {
    let at = usize::try_from(crate::decode::position(cache)?)?;
    ensure!(
        at == origin,
        "a hit at {origin} on a cache restored at {at}"
    );
    check_origin(origin, chunk)?;
    ensure!(
        prompt.len() >= origin + chunk,
        "a first call to {}, less than a {chunk}-token chunk past the hit at {origin}",
        prompt.len()
    );
    replay(
        m,
        prompt,
        &[],
        cache,
        comm,
        taps,
        capture,
        chunk,
        lookback,
        true,
    )
}

/// A later call of a prefill chunked from the hit at `origin` (`Model::prefill_hit`, but for its depth floor):
/// `tokens` after the cache's position, which is `origin` plus a whole number of chunks. Capture returns the
/// absolute blocks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_hit_in(
    m: &Model,
    tokens: &[u32],
    origin: usize,
    cache: &mut Cache,
    comm: &dyn Collective,
    taps: bool,
    capture: bool,
    chunk: usize,
) -> Result<Prefilled> {
    let start = usize::try_from(crate::decode::position(cache)?)?;
    let end = start + tokens.len();
    i32::try_from(end)?;
    check_layout(&m.cfg, chunk)?;
    check_origin(origin, chunk)?;
    ensure!(
        !tokens.is_empty() && start > origin && (start - origin).is_multiple_of(chunk),
        "prefill of [{start}, {end}), off the {chunk}-token grid from the hit at {origin}"
    );
    let window = m.cfg.window() as i32;
    ensure!(
        cache.layers.iter().all(|l| l.window.shape()[1] == window)
            && cache.layers[0].history.shape()[1] > 0,
        "prefill at {start} before the replay of the hit at {origin}"
    );
    let next = pipeline::take_next();
    let next = next.as_deref().map(|t| chunks(t, chunk));
    let taps = pipeline::run(
        m,
        &chunks(tokens, chunk),
        &[],
        cache,
        comm,
        taps,
        None,
        next.as_deref(),
    )?;
    finish(cache, start, end, chunk, capture, taps)
}

/// Errs unless a prefill can count its `chunk`-token chunks from a hit at `origin`. Whether it should is not decided
/// here: that takes the whole context (`hit_origin`), which one call does not see.
fn check_origin(origin: usize, chunk: usize) -> Result<()> {
    ensure!(
        origin.is_multiple_of(PREFIX_UNIT) && !origin.is_multiple_of(chunk),
        "a hit at {origin}: chunks are counted from one on the {PREFIX_UNIT}-token grid, off the {chunk}-token one"
    );
    Ok(())
}

/// The replay behind [`replay_in_with_lookback`] and, with `crossing`, [`replay_hit_in`].
#[allow(clippy::too_many_arguments)]
fn replay(
    m: &Model,
    prompt: &[u32],
    spans: &[RowSpan],
    cache: &mut Cache,
    comm: &dyn Collective,
    taps: bool,
    capture: bool,
    chunk: usize,
    lookback: Option<usize>,
    crossing: bool,
) -> Result<Prefilled> {
    let prefix = usize::try_from(crate::decode::position(cache)?)?;
    let end = prompt.len();
    i32::try_from(end)?;
    ensure!(
        prefix > 0 && prefix <= end,
        "cannot replay prefix {prefix} of {end} tokens"
    );
    check_unit(&m.cfg)?;
    check_layout(&m.cfg, chunk)?;
    ensure!(
        prefix.is_multiple_of(PREFIX_UNIT),
        "replay at {prefix}, off the {PREFIX_UNIT}-token checkpoint grid"
    );
    ensure!(
        cache
            .layers
            .iter()
            .all(|l| l.window.shape()[1] == 0 && l.history.shape()[1] == 0),
        "bounded replay needs a global-only cache"
    );
    let window = m.cfg.window();
    let lookback = lookback.unwrap_or(window);
    ensure!(lookback > 0, "replay lookback must be positive");
    ensure!(
        !crossing || lookback.min(prefix) >= window,
        "a replay of {lookback} tokens before {prefix} is shorter than the {window}-token window"
    );
    rows::check(spans, m.cfg.dim(), 0, end)?;
    check_bias_vl(m, spans)?;
    let s = prefix.saturating_sub(lookback);
    let parts = if crossing {
        hit_parts(prompt, s, prefix, chunk, window)
    } else {
        replay_chunks(prompt, s, prefix, chunk)
    };
    let next = pipeline::take_next();
    let next = next.as_deref().map(|t| chunks(t, chunk));
    let taps = pipeline::run(
        m,
        &parts,
        spans,
        cache,
        comm,
        taps,
        Some(pipeline::Replay {
            before: &prompt[..s],
            crossing,
        }),
        next.as_deref(),
    )?;
    finish(cache, prefix, end, chunk, capture, taps)
}

/// Image rows select their experts by each layer's `ffn.gate.bias_vl` (docs/vision-reference.md section 3), so
/// non-empty `spans` on weights without it are refused (before anything is built or the cache is touched). Empty
/// `spans` are the text prefill, which never reads it.
fn check_bias_vl(m: &Model, spans: &[RowSpan]) -> Result<()> {
    ensure!(
        spans.is_empty() || m.layers.iter().all(|l| l.ffn.gate_bias_vl.is_some()),
        "image row spans need the router's image-row bias ffn.gate.bias_vl, which these weights do not hold"
    );
    Ok(())
}

/// Keep the absolute cold-forward grid, splitting one chunk at an off-grid `prefix`. On this grid the replay
/// and suffix carry SWA and Engram across their boundary, but never share a chunk ([`hit_parts`] joins them).
fn replay_chunks(prompt: &[u32], start: usize, prefix: usize, chunk: usize) -> Vec<&[u32]> {
    grid_chunks(&prompt[start..prefix], start, chunk)
        .chain(grid_chunks(&prompt[prefix..], prefix, chunk))
        .collect()
}

/// The chunks of a prefill counted from the hit at `prefix`: `[start, prefix - window)` on the absolute grid, then
/// the last `window` replayed rows and the first `chunk` suffix rows as one chunk, then `chunk` rows each.
fn hit_parts(
    prompt: &[u32],
    start: usize,
    prefix: usize,
    chunk: usize,
    window: usize,
) -> Vec<&[u32]> {
    let (from, to) = (prefix - window, prefix + chunk);
    grid_chunks(&prompt[start..from], start, chunk)
        .chain(std::iter::once(&prompt[from..to]))
        .chain(prompt[to..].chunks(chunk))
        .collect()
}

fn grid_chunks(tokens: &[u32], start: usize, chunk: usize) -> impl Iterator<Item = &[u32]> {
    let (first, rest) = tokens.split_at(tokens.len().min(chunk - start % chunk));
    std::iter::once(first)
        .filter(|p| !p.is_empty())
        .chain(rest.chunks(chunk))
}

fn check_grid(m: &Model, start: usize, chunk: usize) -> Result<()> {
    check_layout(&m.cfg, chunk)?;
    ensure!(
        start.is_multiple_of(chunk),
        "prefill at {start}, off the {chunk}-token grid"
    );
    Ok(())
}

fn finish(
    cache: &Cache,
    start: usize,
    end: usize,
    chunk: usize,
    capture: bool,
    taps: Vec<(i64, Array)>,
) -> Result<Prefilled> {
    let at = usize::try_from(crate::decode::position(cache)?)?;
    ensure!(
        at == end,
        "prefill at {start} ended at {at}, expected {end}"
    );
    let blocks = if capture {
        // An off-grid hit already has [floor(start/chunk)*chunk, start) in the restored cache.
        (start / chunk..end / chunk)
            .map(|i| BlockRange {
                start: i * chunk,
                end: (i + 1) * chunk,
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok(Prefilled { taps, blocks })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prefill_shape_is_the_one_its_memory_prices_were_measured_with() {
        use super::pipeline::{
            ACTIVE, ENGRAM_READ_AHEAD, IN_FLIGHT, LAG, follows_other_chunk, read_half, schedule,
        };
        const WHY: &str = "re-measure the prefill's memory growth before changing its shape: leo-rank serve.rs \
                           DEEP_GROWTH holds for this one, for hits and for cold prompts up to 1M tokens, and \
                           PREFILL_GROWTH, which is older, was only checked against it (docs/ops.md, \"Cold and warm \
                           prefill peaks\" and \"Prompts up to 1M tokens\")";
        assert_eq!((CHUNK, crate::PREFIX_BLOCK), (4096, 4096), "{WHY}");
        assert_eq!(
            (ACTIVE, IN_FLIGHT, LAG, ENGRAM_READ_AHEAD),
            (2, 4, 1, 4),
            "{WHY}"
        );
        // The order in which two chunks' halves are submitted (three layers here), and which of them wait on the GPU for the
        // other chunk's half before them: both decide how many halves' buffers are alive at once.
        let order = schedule(2, 3, LAG);
        let chunks: Vec<usize> = order.iter().map(|s| s.chunk).collect();
        let waits: Vec<usize> = (0..order.len())
            .filter(|&i| follows_other_chunk(&order, i, 5))
            .collect();
        assert_eq!(chunks, [0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1], "{WHY}");
        assert_eq!(waits, [3, 4, 5, 6, 7, 8], "{WHY}");
        // The halves on which a chunk starts its reads of the Engram layers 1 and 14, split between two ranks: from there its
        // rows are held.
        assert_eq!([1, 14].map(|e| read_half(e, true)), [2, 20], "{WHY}");
        // The pieces of a hit, cut as serving cuts them: counted from the hit, its replay in the first one (129,024 + 8,192
        // rows, 249,984 + 16,256); or on the grid after a replay of its own (three chunks at 129,024 + 10,240, 16K at a hit
        // too shallow, one on the grid at 249,856 + 8,696, a full one).
        let prompt = vec![0; 266_240];
        for (hit, end, pieces) in [
            (129_024, 137_216, &[4_224, 4_096][..]),
            (249_984, 266_240, &[4_224, 4_096, 4_096, 3_968]),
            (129_024, 139_264, &[128, 2_048, 4_096, 4_096]),
            (64_512, 80_896, &[128, 1_024, 4_096, 4_096, 4_096, 3_072]),
            (249_856, 258_552, &[128, 4_096, 4_096, 504]),
            (266_240, 266_240, &[128]),
        ] {
            let parts = match crate::blocks::hit_origin(hit, end, false) {
                Some(origin) => hit_parts(&prompt[..end], hit - 128, origin, CHUNK, 128),
                None => replay_chunks(&prompt[..end], hit - 128, hit, CHUNK),
            };
            let lengths: Vec<usize> = parts.iter().map(|p| p.len()).collect();
            assert_eq!(lengths, pieces, "a hit at {hit} up to {end}: {WHY}");
        }
    }

    #[test]
    fn chunking() {
        assert!(chunks(&[], CHUNK).is_empty());
        let t: Vec<u32> = (0..2 * CHUNK as u32 + 5).collect();
        let c = chunks(&t, CHUNK);
        assert_eq!(
            c.iter().map(|c| c.len()).collect::<Vec<_>>(),
            [CHUNK, CHUNK, 5]
        );
        assert_eq!(c.concat(), t);
        assert_eq!(chunks(&t[..CHUNK], CHUNK).len(), 1);
    }

    /// No row of a prefill that serving counts from its hit gets less precise attention than on the grid: every chunk
    /// counted from a hit takes the tensor-unit path, at every compress ratio and up to the model's longest context,
    /// however the grid cuts the same rows. The shortest such chunk has 137 rows. The rule does turn down hits whose
    /// last chunk would leave that path where the grid's keeps it.
    #[test]
    fn hit_chunks_take_the_tensor_unit_attention() {
        use crate::blocks::{HIT_ORIGIN_MIN, hit_origin};
        use crate::kernels::prefill_attn::attn::{AttnShape, takes_nax};
        let dir = leo_paths::model_meta();
        let cfg = crate::Config::from_dir(&dir).unwrap();
        let json = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let json: serde_json::Value = serde_json::from_str(&json).unwrap();
        let limit = json["text_config"]["max_position_embeddings"].as_u64();
        let limit = limit.unwrap() as usize;
        assert_eq!(limit, 1 << 20);
        let ratios: std::collections::BTreeSet<_> =
            (0..cfg.n_layers()).map(|l| cfg.compress_ratio(l)).collect();
        assert_eq!(ratios.into_iter().collect::<Vec<_>>(), [0, 1, 2]);
        let w = cfg.window();
        let fits = |rows: usize, end: usize, ratio: usize| {
            takes_nax(&AttnShape {
                rows: rows as i32,
                heads: cfg.heads_local(2) as i32,
                dim: cfg.head_dim() as i32,
                window_rows: rows as i32,
                pooled_rows: end.checked_div(ratio).unwrap_or(0) as i32,
                window_slots: w as i32,
                pooled_slots: if ratio > 0 {
                    cfg.text_config.index_topk as i32
                } else {
                    0
                },
            })
        };

        let tokens = vec![0; limit];
        let (mut shortest, mut cut, mut worse) = (CHUNK, 0, 0);
        for depth in [
            HIT_ORIGIN_MIN,
            31 * CHUNK,
            32 * CHUNK,
            128 * CHUNK,
            limit - 4 * CHUNK,
        ] {
            for p in (depth + PREFIX_UNIT..depth + CHUNK).step_by(PREFIX_UNIT) {
                for k in [1, 2, 3, (limit - p) / CHUNK] {
                    let whole = p + k * CHUNK;
                    for end in whole..(whole + CHUNK).min(limit + 1) {
                        if hit_origin(p, end, false).is_none() {
                            let grid = grid_chunks(&tokens[p..end], p, CHUNK).last().unwrap();
                            let last = end - whole;
                            worse += usize::from(
                                last > 0 && !fits(last, end, 1) && fits(grid.len(), end, 1),
                            );
                            continue;
                        }
                        cut += 1;
                        let mut at = p - w;
                        for part in hit_parts(&tokens[..end], at, p, CHUNK, w) {
                            at += part.len();
                            shortest = shortest.min(part.len());
                            let all = [0, 1, 2].iter().all(|&r| fits(part.len(), at, r));
                            assert!(all, "{} rows to {at}: {end} after {p}", part.len());
                        }
                        assert_eq!(at, end);
                        // beside the replay's own chunk
                        let grid = grid_chunks(&tokens[p..end], p, CHUNK).count();
                        assert!(grid > k, "{end} after {p}: no chunk saved");
                    }
                }
            }
        }
        assert_eq!(shortest, 137);
        assert!(
            cut > 1_000_000 && worse > 100_000,
            "{cut} cut from the hit, {worse} turned down"
        );
    }

    #[test]
    fn replay_keeps_cold_chunk_grid() {
        let p = 2 * CHUNK;
        let off = p + 128;
        let tokens: Vec<_> = (0..(6 * CHUNK + 1) as u32).collect();
        for (start, p, end, lengths) in [
            (0, p, p, vec![CHUNK, CHUNK]),
            (0, p, p + 1, vec![CHUNK, CHUNK, 1]),
            (p - 128, p, p + 1, vec![128, 1]),
            (CHUNK - 1, p, p + CHUNK + 1, vec![1, CHUNK, CHUNK, 1]),
            (0, 128, 128, vec![128]),
            (p, off, off + 1, vec![128, 1]),
            (
                p - 64,
                off,
                6 * CHUNK,
                vec![64, 128, CHUNK - 128, CHUNK, CHUNK, CHUNK],
            ),
        ] {
            let parts = replay_chunks(&tokens[..end], start, p, CHUNK);
            assert_eq!(
                parts.iter().map(|part| part.len()).collect::<Vec<_>>(),
                lengths,
                "replay [{start}, {p}) before suffix ending at {end}"
            );
            assert_eq!(parts.concat(), tokens[start..end]);
        }
    }

    #[test]
    fn hit_parts_cut_from_the_hit() {
        let (c, w) = (CHUNK, 128);
        let p = 16 * c + 128;
        let tokens: Vec<_> = (0..(p + 5 * c) as u32).collect();
        let lengths = |start: usize, p: usize, end: usize| -> Vec<usize> {
            let parts = hit_parts(&tokens[..end], start, p, c, w);
            assert_eq!(parts.concat(), tokens[start..end]);
            parts.iter().map(|part| part.len()).collect()
        };
        // the replay's window and the first chunk are one part; the end needs no whole chunk
        assert_eq!(lengths(p - w, p, p + c), [c + w]);
        assert_eq!(lengths(p - w, p, p + 3 * c + 1), [c + w, c, c, 1]);
        // rows replayed before the window keep the absolute grid
        assert_eq!(lengths(p - w - 1, p, p + c), [1, c + w]);
        let off = p + 1024;
        assert_eq!(
            lengths(p - w - 2 * c, off, off + c + 9),
            [c, c, 1024, c + w, 9]
        );

        // Any split into calls of whole chunks, the last to the end, gives one call's parts.
        for off in (128..c).step_by(128) {
            let p = 16 * c + off;
            for new in [c, c + 1, 2 * c - 1, 2 * c, 3 * c + 301, 4 * c] {
                let end = p + new;
                let one = hit_parts(&tokens[..end], p - w, p, c, w);
                for step in 1..=4 {
                    let mut at = (p + step * c).min(end);
                    let mut parts = hit_parts(&tokens[..at], p - w, p, c, w);
                    while at < end {
                        let to = (at + step * c).min(end);
                        parts.extend(chunks(&tokens[at..to], c));
                        at = to;
                    }
                    assert_eq!(parts, one, "{new} after {p}, {step} chunks a call");
                }
            }
        }
    }
}
