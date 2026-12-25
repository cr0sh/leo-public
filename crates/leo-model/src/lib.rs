//! DeepSeek-V4.1 model interfaces.

mod batch;
pub mod blocks;
pub mod cache;
pub mod compare;
pub mod config;
mod decode;
pub mod dspark;
/// Cached test weights, shared with the integration tests.
#[doc(hidden)]
pub mod fixtures;
pub mod head;
mod kernels;
pub mod load;
mod prefill;
/// Measurement only (`leo-rank probe`); the serving path never calls it.
#[doc(hidden)]
pub mod probe;
mod route_trace;
pub mod served;
pub mod snapshot;
#[cfg(test)]
mod test_models;
pub mod verify_traffic;
#[cfg(test)]
mod vision_tests;

pub use batch::{BatchLogits, MAX_BATCH};
pub use blocks::{
    BlockRange, BlockState, HIT_ORIGIN_MIN, PREFIX_BLOCK, PREFIX_UNIT, Prefilled, check_unit,
    hit_origin,
};
pub use cache::Cache;
pub use compare::CacheReport;
pub use config::Config;
/// Measurement only (`leo-rank storage-bench`).
#[doc(hidden)]
pub use decode::engram_tables;
pub use prefill::{
    PREFILL_BATCH_ROWS, PrefillPace, PrefillPart, RowSpan, set_mem_trace, set_prefill_unpace,
    with_prefill_next, with_prefill_pace,
};
pub use route_trace::{RouteRec, set_route_trace, take_routes};

use anyhow::{Result, ensure};
use leo_mlx::Array;
use leo_tp::Collective;
use leo_weights::WeightSource;

use load::LayerWeights;

/// One rank's model: its config and weights (fields by checkpoint name; see `load`).
pub struct Model {
    pub cfg: Config,
    pub rank: usize,
    pub size: usize,
    /// `language_model.embed.weight` bf16 [vocab, dim] (replicated).
    pub embed: Array,
    /// `language_model.norm.weight` bf16 [dim].
    pub norm: Array,
    /// This rank's rows of `language_model.head.weight`: bf16 [vocab / size, dim].
    pub head_half: Array,
    pub layers: Vec<LayerWeights>,
    /// The Engram's token map, tables and per-layer weights (layers 1 and 14).
    pub(crate) engram: decode::engram::Engram,
    /// The compressor / indexer stage's kernels, constants and compressed RoPE.
    pub(crate) index: decode::index::IndexStage,
    /// The decode stages' kernels and per-layer weights in their layouts.
    pub(crate) stages: decode::Stages,
    /// The prefill stages: attention, MoE (on `stages.ffn_w`), Engram and the split selection.
    pub(crate) prefill: prefill::Stages,
}

pub struct Logits(pub Array);

impl Model {
    pub fn load(w: &dyn WeightSource, comm: &dyn Collective, cfg: &Config) -> Result<Self> {
        Self::load_rank(w, cfg, comm.rank(), comm.size())
    }

    /// `load` for rank `rank` of `size`, without a collective.
    pub fn load_rank(w: &dyn WeightSource, cfg: &Config, rank: usize, size: usize) -> Result<Self> {
        load::load(w, cfg, rank, size, decode::engram::compressed_token_map)
    }

    pub fn new_cache(&self) -> Cache {
        Cache::new(&self.cfg)
    }

    pub fn prefill(&self, tokens: &[u32], cache: &mut Cache, comm: &dyn Collective) -> Result<()> {
        prefill::run(self, tokens, cache, comm, false).map(drop)
    }

    /// Drops the Engram reads a prefill run carried for a next run that will not come ([`with_prefill_next`]), so
    /// their staging is freed now rather than at the next prefill run's end. Between prefill runs only.
    pub fn drop_prefill_carry(&self) {
        self.prefill.engram.drop_carried();
    }

    /// Moves the cached pages of the Engram tables to the kernel's inactive list
    /// ([`leo_tp::engram::EngramRows::deactivate`]). Decode, verify and prefill read each table through one mapping.
    /// Table `i` from piece `from[i]` on (0 where there is none), until `stop`; what each did. One thread per table: the
    /// kernel walks the whole mapping, up to a second for each, and the caller waits. The first table's error, after
    /// all have ended.
    pub fn deactivate_engram_tables(
        &self,
        from: &[usize],
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<Vec<leo_tp::engram::Deactivated>> {
        std::thread::scope(|s| {
            let starts = from.iter().copied().chain(std::iter::repeat(0));
            let tables = self.engram.tables.iter().zip(starts);
            let moves: Vec<_> = tables
                .map(|(t, start)| s.spawn(move || t.deactivate(start, stop)))
                .collect();
            moves
                .into_iter()
                .map(|m| m.join().expect("a table's move panicked"))
                .collect()
        })
    }

    /// The requests in line to prefill, in order, each call naming the whole line: (id, tokens). `tokens` are those
    /// whose Engram rows its first two chunks read, from the replay before its prefix hit on; none when an earlier
    /// call gave them. This rank then brings those rows' pages into the file cache, on other threads and while no
    /// prefill has a read staged, and stops for a request that is no longer named. A hint: no result depends on it.
    pub fn read_ahead(&self, line: &[(u64, &[u32])], comm: &dyn Collective) {
        let first = prefill::CHUNK + self.cfg.window();
        self.prefill.engram.read_ahead(line, first, comm);
    }

    /// [`Model::prefill`] that also records the DSpark prompt taps (the replicated cycle's capture rule): for every
    /// prompt chunk reaching into the last 128 positions of `tokens`, the hc-stream mean of the inputs of layers 37,
    /// 38, 39 for all its rows, as (first position, bf16 [1, rows, 3 · dim]) in order: `dspark::Cycle::start`'s
    /// `prompt_taps`. The same prefill (the cache it leaves is `prefill`'s); `prefill` builds none of it.
    pub fn prefill_taps(
        &self,
        tokens: &[u32],
        cache: &mut Cache,
        comm: &dyn Collective,
    ) -> Result<Vec<(i64, Array)>> {
        prefill::run(self, tokens, cache, comm, true)
    }

    /// The same prefill with optional DSpark taps and the ranges of complete [`PREFIX_BLOCK`]s. Capture
    /// starts on the absolute block grid and holds no cache arrays. Read the bytes at insertion with
    /// [`Cache::read_block_bytes`].
    pub fn prefill_capture(
        &self,
        tokens: &[u32],
        cache: &mut Cache,
        comm: &dyn Collective,
        taps: bool,
    ) -> Result<Prefilled> {
        prefill::run_in(self, tokens, cache, comm, taps, true, prefill::CHUNK)
    }

    /// [`Model::prefill`] (`taps` and `capture` false), [`Model::prefill_taps`] (`taps`) or
    /// [`Model::prefill_capture`] (`capture`) of `tokens` after the cache's position, with `spans` replacing the
    /// embedding rows of their positions before the hc broadcast (projected image rows). `tokens` is still the whole
    /// id sequence, with the placeholder id at replaced positions: those ids are never read for the embedding, and
    /// the Engram treats their positions as image positions (masked in its hash, so its lookback stops there and the
    /// history keeps the mask; gate 0 on those rows), as the reference runtime's `image_mask`. They must still lie in
    /// the Engram token map. Spans are absolute positions, sorted, disjoint and wholly inside the positions of this
    /// call (a caller that prefills a prompt in slices clips them per slice with [`RowSpan::clip`]); they are
    /// validated before anything is built or the cache is touched. Taps and captured blocks are returned as for
    /// text. Everything else keyed on ids is the caller's: prefix-cache keys, and [`with_prefill_next`], whose
    /// carried reads never match a chunk with replaced rows (they only cost reads). Empty `spans`: exactly the text
    /// call.
    ///
    /// The MoE router of every layer selects the experts of the replaced rows (delimiters included) by that layer's
    /// `ffn.gate.bias_vl` in place of `ffn.gate.bias`, with the route weights still from the unbiased scores
    /// (docs/vision-reference.md section 3); text rows select by `ffn.gate.bias` with the text router's exact ops,
    /// also in a chunk with image rows. Non-empty `spans` therefore need weights holding `ffn.gate.bias_vl` and are
    /// refused, before the cache is touched, without it (the reduced model has none). The token decoded after this
    /// prefill is always text: spans lie inside this call's positions, and decode, verify and the drafts route without
    /// the image bias.
    pub fn prefill_spans(
        &self,
        tokens: &[u32],
        spans: &[RowSpan],
        cache: &mut Cache,
        comm: &dyn Collective,
        taps: bool,
        capture: bool,
    ) -> Result<Prefilled> {
        prefill::run_spans_in(
            self,
            tokens,
            spans,
            cache,
            comm,
            taps,
            capture,
            prefill::CHUNK,
        )
    }

    /// Rebuilds the sliding windows and Engram history of a global-only cache from [`Cache::from_blocks`].
    /// `prompt` begins at position zero and ends at the desired end of this prefill call. For a restored
    /// prefix `P > 0` aligned to [`PREFIX_UNIT`], replay the last `window` tokens before `P` with bounded
    /// SWA and read-only global rows, then process the suffix starting at `P`. Chunks split at `P` and
    /// at absolute [`PREFIX_BLOCK`] boundaries. Only the suffix appends global rows; `prompt.len() == P`
    /// replays without appending. `taps` returns DSpark taps. `capture` includes every block completed by
    /// the suffix, including the block begun by the restored prefix if `P` is off the block grid.
    pub fn prefill_replay(
        &self,
        prompt: &[u32],
        cache: &mut Cache,
        comm: &dyn Collective,
        taps: bool,
        capture: bool,
    ) -> Result<Prefilled> {
        prefill::replay_in(self, prompt, cache, comm, taps, capture, prefill::CHUNK)
    }

    /// [`Model::prefill_replay`] with `spans` as [`Model::prefill_spans`]'s. `prompt` starts at position 0 and
    /// `spans` lie inside `[0, prompt.len())`: the spans inside the replayed positions and the suffix replace rows
    /// there (the replay needs those rows again to rebuild the sliding windows), and those in the last Engram
    /// history positions before the replay mask its seeded history. Empty `spans`: exactly [`Model::prefill_replay`].
    /// The replaced rows route by `ffn.gate.bias_vl` as in [`Model::prefill_spans`], which non-empty `spans` need
    /// (refused without it, before the cache is touched).
    pub fn prefill_replay_spans(
        &self,
        prompt: &[u32],
        spans: &[RowSpan],
        cache: &mut Cache,
        comm: &dyn Collective,
        taps: bool,
        capture: bool,
    ) -> Result<Prefilled> {
        prefill::replay_in_with_lookback(
            self,
            prompt,
            spans,
            cache,
            comm,
            taps,
            capture,
            prefill::CHUNK,
            None,
        )
    }

    /// The first prefill call after the restore of a hit at `origin` whose suffix is chunked from the hit. The caller
    /// asks [`hit_origin`] for that once, with the whole context's length; a call sees only its own end, so it checks no
    /// more than that the chunks can be cut: `origin` at the cache's position, deep enough, on the [`PREFIX_UNIT`] grid
    /// and off the [`PREFIX_BLOCK`] one, and at least one block of new tokens. `prompt` begins at position zero and ends
    /// at the desired end of this call. As [`Model::prefill_replay`], but the last `window` tokens before `origin` and
    /// the first [`PREFIX_BLOCK`] new ones are one forward, which reads the restored global rows and appends only the new
    /// tokens' rows; the chunks after it are counted from `origin`. `capture` still returns the blocks of the absolute
    /// grid. Any other hit is refused before the cache is touched. The cuts, and so the bits, are the same whether the
    /// prefill is one call or this one and any number of [`Model::prefill_hit`]s.
    pub fn prefill_replay_hit(
        &self,
        prompt: &[u32],
        origin: usize,
        cache: &mut Cache,
        comm: &dyn Collective,
        taps: bool,
        capture: bool,
    ) -> Result<Prefilled> {
        check_hit_depth(origin)?;
        prefill::replay_hit_in(
            self,
            prompt,
            origin,
            cache,
            comm,
            taps,
            capture,
            prefill::CHUNK,
            None,
        )
    }

    /// A later call of the prefill [`Model::prefill_replay_hit`] began: `tokens` (not empty) after the cache's
    /// position, which must be `origin` plus a whole number of [`PREFIX_BLOCK`]s. `taps` and `capture` as
    /// [`Model::prefill_capture`]'s: the captured blocks are those of the absolute grid that end in this call.
    pub fn prefill_hit(
        &self,
        tokens: &[u32],
        origin: usize,
        cache: &mut Cache,
        comm: &dyn Collective,
        taps: bool,
        capture: bool,
    ) -> Result<Prefilled> {
        check_hit_depth(origin)?;
        prefill::run_hit_in(
            self,
            tokens,
            origin,
            cache,
            comm,
            taps,
            capture,
            prefill::CHUNK,
        )
    }

    /// Probe-only replay with a positive, explicit lookback, clamped at the restored prefix length, of a `prompt`
    /// that is the whole context. The attention window itself is unchanged; a lookback below that width may leave
    /// earlier taps unavailable. A hit that [`hit_origin`] chunks from the hit runs those chunks, as serving does,
    /// after the replayed positions before the last window; a lookback below the window keeps the absolute grid.
    pub fn prefill_replay_window(
        &self,
        prompt: &[u32],
        cache: &mut Cache,
        comm: &dyn Collective,
        lookback: usize,
    ) -> Result<Prefilled> {
        let at = usize::try_from(decode::position(cache)?)?;
        if lookback >= self.cfg.window()
            && let Some(origin) = hit_origin(at, prompt.len(), false)
        {
            return prefill::replay_hit_in(
                self,
                prompt,
                origin,
                cache,
                comm,
                true,
                false,
                prefill::CHUNK,
                Some(lookback),
            );
        }
        prefill::replay_in_with_lookback(
            self,
            prompt,
            &[],
            cache,
            comm,
            true,
            false,
            prefill::CHUNK,
            Some(lookback),
        )
    }

    /// The prefills of `parts` (K >= 1 prompt slices, each at its own cache's position, Σ rows <=
    /// [`PREFILL_BATCH_ROWS`]) in one forward: each part's attention on its own cache, one MoE (the routed experts once
    /// over all rows) and one rank sum per layer. Returns per part, in order, its taps (with `taps`, as
    /// [`Model::prefill_taps`]) and never any prefix-cache block. Each cache ends as [`Model::prefill`] of the same
    /// tokens leaves it, byte for byte when the total row count takes the part's routed-expert path; a part's bits
    /// never depend on the other parts' contents. When the path changes, only the MoE rows are bounded, per layer
    /// (within 2.5e-3 rel L2 of the part's own MoE on the reduced model). On real weights, the pooled paired ΔNLL
    /// intervals passed the ±0.005 nats/token gate (2026-12-10, two Macs; docs/design.md section 4, "Batched
    /// prefill"). Every rank must run the same parts' shapes in the same order.
    pub fn prefill_batch(
        &self,
        parts: &mut [PrefillPart<'_>],
        comm: &dyn Collective,
    ) -> Result<Vec<Prefilled>> {
        prefill::batch::run(self, parts, comm)
    }

    pub fn decode(&self, token: u32, cache: &mut Cache, comm: &dyn Collective) -> Result<Logits> {
        decode::step(self, token, cache, comm)
    }

    /// `decode` of a token in a u32 array of one element that may still be lazy, e.g. the previous step's greedy
    /// pick: the host builds this step before that one has finished (one-step lookahead). The token must lie inside
    /// the vocabulary (an argmax over the logits does); it is not read on the host.
    pub fn decode_lazy(
        &self,
        token: &Array,
        cache: &mut Cache,
        comm: &dyn Collective,
    ) -> Result<Logits> {
        Ok(decode::step_lazy(self, token, cache, comm, false)?.0)
    }

    /// [`Model::decode_lazy`] that also returns the step's DSpark taps, bf16 [1, 1, 3 · dim]: the mean over the hc
    /// streams of the inputs of layers 37, 38, 39, as the verify block records them (the draft's ring input for
    /// the activation's two decode steps, docs/dspark.md §2.1). The same step; `decode` and `decode_lazy` build no
    /// tap ops.
    pub fn decode_lazy_taps(
        &self,
        token: &Array,
        cache: &mut Cache,
        comm: &dyn Collective,
    ) -> Result<(Logits, Array)> {
        let (logits, taps) = decode::step_lazy(self, token, cache, comm, true)?;
        Ok((logits, taps.expect("asked for taps")))
    }

    /// One decode step of B = `tokens.len()` sequences, 1 <= B <= [`MAX_BATCH`]: row b decodes `tokens[b]` (one u32,
    /// lazy as [`Model::decode_lazy`]'s) at `caches[b]`'s own position and advances that cache by one. The caches
    /// may sit at different positions. Slot order is the caller's and must be the same on every rank. B = 1 is
    /// [`Model::decode_lazy`] exactly; from B = 2 the rows share the weight reads and each row is the decode step's
    /// formula up to fp32 summation order. Kernel choice depends only on B, never on the data.
    pub fn decode_batch(
        &self,
        tokens: &[&Array],
        caches: &mut [&mut Cache],
        comm: &dyn Collective,
    ) -> Result<BatchLogits> {
        batch::step(self, tokens, caches, comm)
    }
}

/// The depth floor of [`hit_origin`]; the prefills counted from a hit check its place on the grids.
fn check_hit_depth(origin: usize) -> Result<()> {
    ensure!(
        origin >= HIT_ORIGIN_MIN,
        "a hit at {origin}, under the {HIT_ORIGIN_MIN} tokens from which a prefill counts from its hit"
    );
    Ok(())
}
