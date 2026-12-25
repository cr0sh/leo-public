//! Rank 0 guards prefill memory using the lower of both Macs' available bytes at the last idle sample.
//! The [`Ledger`] reserves resident KV for every token a running
//! sequence may hold (its full prompt and `max_tokens`, up to the context), including any restored tokens.
//! The fixed cost, all resident KV reservations and the peak prefill transient (solo or batched) must
//! fit within the budget. The transient charges `per_token − kv_per_token` bytes for each prefill row, including
//! rows replayed after a prefix hit.
//! A request that would not fit even alone is refused before it can run.
//!
//! With a [`Calibration`] the prefill is priced by the MLX buffer cache limit it runs under (a ladder of limits, one of which
//! the engine chooses when it is idle) and a measured growth per prefill-row step, inside the measured envelope; beyond it,
//! and without a calibration, the fixed cost and per-token slope above apply with the full cache limit. The cache
//! credit in `available` is only given for the part of the cache the chosen limit keeps: pages a lowered limit
//! releases return to the system late (`docs/ops.md`, section 8), so they are never counted as available.
//!
//! A text prompt past the envelope has measured growths of its own, by the rows it computes and the position it ends at
//! ([`DeepStep`]). [`Ledger::offers`] lists what a request or a set may run at, the best first; one offer that fits is enough,
//! and every decision uses that list. A prefix hit priced by its own few rows has a budget of its own:
//! [`MemoryGuard::steady`], the available bytes that last when the kernel re-sorts its file cache.
//!
//! A request that does not fit even alone may wait for memory instead of being refused at once: [`Ledger::judge`] decides
//! that, and [`Ledger::trim_level`] whether trimming the MLX cache would make it fit. Neither changes what fits.

use std::fmt;
use std::time::Duration;

/// How many MLX cache limits the ladder of a [`Calibration`] has.
pub const LADDER: usize = 4;
/// How many prefill-row steps a [`Calibration`] measures.
pub const STEPS: usize = 3;

/// The measured growth of text prompts past the [`Calibration`]'s envelope that compute at most `rows` rows (the replay of a
/// hit included) and whose last prefilled position (the prompt's tokens less one) is at most `end`, per ladder limit; None:
/// not measured at that limit. Every step that covers a prefill bounds it, so the smallest growth is its price.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeepStep {
    pub rows: usize,
    pub end: usize,
    pub growth: [Option<u64>; LADDER],
}

/// Measured prefill pricing (`docs/ops.md`, section 8). A prefill that takes `rows` uncached rows under cache limit
/// `ladder[i]` is charged `ladder[i]` (the cache the allocator may refill) plus `growth[step][i]`, the most memory
/// it took beyond that refill in the measurements, where `step` is the first whose row limit is at least `rows`.
/// More rows than the last step's are outside the measured envelope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Calibration {
    /// The cache limits the engine may run with, in bytes, largest first. The first is the limit a rank opens with
    /// and the most cache the guard credits.
    pub ladder: [u64; LADDER],
    /// `(largest row count, bytes per ladder limit)`, ascending in rows.
    pub growth: [(usize, [u64; LADDER]); STEPS],
    /// `(bytes, bytes per token)`: the KV of a prompt past the envelope and its output, where this is less than
    /// [`Ledger::kv_per_token`]'s and the two cannot pass the context.
    pub kv_line: (u64, u64),
    /// The tokens one prefix-cache block holds (0: no prefix tier).
    pub prefix_block_tokens: usize,
    /// The most bytes one prefix-cache block takes in a rank's memory tier. A request inserts at most
    /// `ceil(prompt / prefix_block_tokens)` blocks when it ends, so that many blocks bound what it adds to the tier.
    pub prefix_block_bytes: u64,
    /// With an SSD tier, the bytes of evicted, unwritten blocks its writer may hold in memory beyond the tier's budget
    /// (the store's spill allowance); 0 without one. An insert grows the memory tier and then evicts, and an evicted
    /// dirty block moves to the spill, so the tier and its spill together grow by at most what is inserted: the room
    /// for that growth is the tier's room plus this allowance.
    pub prefix_spill_bytes: u64,
    /// The steps past the envelope, in any order; empty: only the old pricing there.
    pub deep: &'static [DeepStep],
    /// A request whose prompt and `max_tokens` could pass the context has only the steps that end here or before.
    pub open_end: usize,
    /// How many requests at once the measured prices cover at each limit when one of them is past the envelope
    /// ([`Ledger::offers`]).
    pub at_once: [usize; LADDER],
}

impl Calibration {
    /// The most rows a prefill may have and still be priced by the measurements.
    pub fn envelope(&self) -> usize {
        self.growth[STEPS - 1].0
    }

    /// The growth of a prefill of `rows` under ladder limit `i`, None beyond the envelope.
    pub fn growth_at(&self, i: usize, rows: usize) -> Option<u64> {
        self.growth
            .iter()
            .find(|(max, _)| rows <= *max)
            .map(|(_, g)| g[i])
    }

    /// The growth under ladder limit `i` of a prefill of `rows` rows to position `end` past the envelope, by the steps that
    /// end at `last` or before.
    fn deep_at(&self, i: usize, rows: usize, end: usize, last: usize) -> Option<u64> {
        self.deep
            .iter()
            .filter(|s| rows <= s.rows && end <= s.end && s.end <= last)
            .filter_map(|s| s.growth[i])
            .min()
    }
}

/// The rule: `available − (fixed + per_token · tokens) ≥ floor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryGuard {
    /// Bytes available on the tighter Mac at the last idle sample.
    pub available: u64,
    /// The part of `available` that lasts when the kernel moves file cache between its queues, on the tighter Mac at the same
    /// sample: the budget of a prefix hit priced by its own rows. 0: not known, or too little file cache to tell;
    /// then no hit is priced so.
    pub steady: u64,
    /// The bytes that must stay available: the server's floor (leo.toml's `[memory] floor_gb`) and its fixed reserves.
    pub floor: u64,
    /// The prefill's memory that does not depend on the prompt's length.
    pub fixed: u64,
    /// The prefill's memory per prompt token.
    pub per_token: u64,
    /// The measured pricing by cache limit; None: `fixed` and `per_token` only.
    pub calibration: Option<&'static Calibration>,
    /// The MLX cache bytes `available` credits at the last idle sample (the larger of the ranks'): the part above a
    /// lowered limit is not credited ([`MemoryGuard::budget_at`]). Ignored without a calibration.
    pub cache: u64,
    /// The bytes the prefix tier may still grow by (its budget less what it holds, the larger over the ranks) at the
    /// last idle sample: `available` does not subtract them. A prefill with a measured growth is charged the blocks it and
    /// the running requests may insert, up to this room ([`MemoryGuard::block_charge`]); the old pricing charges all of
    /// it, as when `available` withheld it.
    pub prefix_free: u64,
}

/// The bytes a price is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parts {
    /// Whether the prefill's growth was measured at the limit; else `base` and `prefill` are the old pricing's.
    pub measured: bool,
    /// The cache limit, or the old pricing's fixed cost.
    pub base: u64,
    /// The prefill's growth beyond it, or the old pricing's slope over `rows`.
    pub prefill: u64,
    /// The rows `prefill` is charged for.
    pub rows: usize,
    pub kv: u64,
    /// The blocks the prefix tier may take, or (old pricing) all its room.
    pub prefix: u64,
}

impl Parts {
    pub fn total(&self) -> u64 {
        self.base
            .saturating_add(self.kv)
            .saturating_add(self.prefill)
            .saturating_add(self.prefix)
    }
}

impl fmt::Display for Parts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let gb = |bytes: u64| bytes as f64 / 1e9;
        let (base, prefill, kv, prefix) = (
            gb(self.base),
            gb(self.prefill),
            gb(self.kv),
            gb(self.prefix),
        );
        if self.measured {
            write!(
                f,
                "{base:.1} buffer cache, {prefill:.1} prefill, {kv:.1} KV, {prefix:.1} prefix blocks"
            )
        } else {
            write!(
                f,
                "{base:.1} fixed, {prefill:.1} for {} rows, {kv:.1} KV, {prefix:.1} prefix room",
                self.rows
            )
        }
    }
}

/// Why a refused request is priced by the old rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OldPrice {
    /// Nothing measured covers it.
    Unmeasured,
    /// A deep step does, and its price does not fit either.
    StepTooLarge,
}

impl fmt::Display for OldPrice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Unmeasured => "this size has not been measured",
            Self::StepTooLarge => "the measured price of this size does not fit either",
        })
    }
}

/// How long a request that does not fit even alone waits for memory ([`Ledger::judge`]). The default: not at all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Patience {
    pub wait: Duration,
    /// The most bytes an idle sample can ever count on the tighter Mac, whatever ends or is freed.
    pub most: u64,
}

/// Why a request that may wait for memory was refused ([`Ledger::judge`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaveUp {
    /// It would not fit in [`Patience::most`] either.
    Never,
    /// It waited this many seconds.
    After(u16),
}

/// What [`Ledger::judge`] says of a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// It fits alone, at this level.
    Fits(usize),
    /// It does not fit now, and has time left to wait for memory.
    Wait(Refusal),
    Refuse(Refusal),
}

/// Why a request was refused, and what would have been accepted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    /// The prompt's tokens, how many of them come from the prefix cache, and the rows it computes.
    pub tokens: usize,
    pub cached: usize,
    pub rows: usize,
    /// The estimated bytes: of the prompt alone (a prompt refusal), or of the whole request alone.
    pub parts: Parts,
    /// Bytes that may be used: available − floor, or steady − floor.
    pub budget: u64,
    /// Set when `parts` are the old rule's.
    pub old_price: Option<OldPrice>,
    /// Whether `budget` is the steady one, which a hit priced by its own rows is judged by.
    pub steady: bool,
    /// The cold prompt-only limit (a prompt refusal), or the largest `max_tokens` with this prompt (a request refusal).
    pub max_tokens: usize,
    /// A request refusal ([`Ledger::check`]): the `max_tokens` asked for; None for a prompt refusal.
    pub completion: Option<u32>,
    /// The model's context, when the prompt is longer: waiting for memory cannot help it.
    pub context: Option<usize>,
    /// What waiting for memory came to; None: it was refused without waiting.
    pub gave_up: Option<GaveUp>,
}

impl Refusal {
    pub fn need(&self) -> u64 {
        self.parts.total()
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.completion {
            None => write!(f, "the prompt of {} tokens", self.tokens),
            Some(asked) => write!(
                f,
                "the request of {} prompt tokens and max_tokens {asked}",
                self.tokens
            ),
        }?;
        f.write_str(" is refused: ")?;
        if self.cached > 0 {
            write!(f, "with {} tokens from the prefix cache ", self.cached)?;
        }
        let (need, budget) = (self.need(), self.budget);
        // Rounded up: a shortage is never shown as 0.0.
        let short = need.saturating_sub(budget).div_ceil(100_000_000) as f64 / 10.0;
        write!(
            f,
            "it computes {} rows and needs about {:.1} GB of memory ({}{}); {:.1} GB{} can be used while keeping the \
             free-memory floor, {short:.1} GB too little; ",
            self.rows,
            need as f64 / 1e9,
            self.parts,
            self.old_price
                .map_or(String::new(), |why| format!("; {why}")),
            budget as f64 / 1e9,
            if self.steady {
                " of steadily available memory"
            } else {
                ""
            },
        )?;
        match self.completion {
            None => write!(
                f,
                "for a cold request without output, the longest accepted prompt is {} tokens",
                self.max_tokens
            ),
            Some(_) => write!(
                f,
                "the largest accepted max_tokens with this prompt is {}",
                self.max_tokens
            ),
        }?;
        match (self.context, self.gave_up) {
            (Some(context), _) => write!(
                f,
                "; it also exceeds the model's context of {context} tokens, so retrying cannot help"
            ),
            (None, None) => {
                f.write_str("; retry later if memory frees, or shorten the request")
            }
            (None, Some(GaveUp::Never)) => f.write_str(
                "; it would not fit with nothing else running, all caches empty and no memory used by other programs \
                 either, so retrying cannot help: shorten the request",
            ),
            (None, Some(GaveUp::After(seconds))) => write!(
                f,
                "; it waited {seconds} s for memory, and the server freed its own caches where that could help; retry \
                 later, or shorten the request"
            ),
        }
    }
}

impl MemoryGuard {
    /// How many cache limits a prefill may run under: the calibration's ladder, else 1.
    pub fn levels(&self) -> usize {
        self.calibration.map_or(1, |_| LADDER)
    }

    /// The cache limit of level `i` (0 is the largest), or 0 without a calibration (the limit is not managed).
    pub fn cache_limit(&self, i: usize) -> u64 {
        self.calibration.map_or(0, |c| c.ladder[i])
    }

    /// What a prefill of `rows` rows is charged at level `i`, `(fixed, growth)`: the cache limit and its measured
    /// growth inside the envelope; beyond it (or without a calibration) the full fixed cost at level 0 only, with
    /// no growth (the caller adds the per-row slope).
    pub fn price(&self, i: usize, rows: usize) -> Option<(u64, u64)> {
        match self
            .calibration
            .and_then(|c| Some((c, c.growth_at(i, rows)?)))
        {
            Some((c, growth)) => Some((c.ladder[i], growth)),
            None if i == 0 => Some((self.fixed, 0)),
            None => None,
        }
    }

    /// The most bytes a request of `prompt` tokens adds to the prefix tier when it ends: every block of its prompt
    /// (0 without a prefix tier in the calibration).
    pub fn insert_bound(&self, prompt: usize) -> u64 {
        match self.calibration {
            Some(c) if c.prefix_block_tokens > 0 => {
                (prompt.div_ceil(c.prefix_block_tokens) as u64).saturating_mul(c.prefix_block_bytes)
            }
            _ => 0,
        }
    }

    /// What the prefix tier's growth is charged beside a measured growth: `inserts`, the most bytes the requests that run
    /// (and this one) may add to it, up to its room (`prefix_free` plus the SSD tier's spill allowance).
    pub fn block_charge(&self, inserts: u64) -> u64 {
        let spill = self.calibration.map_or(0, |c| c.prefix_spill_bytes);
        inserts.min(self.prefix_free.saturating_add(spill))
    }

    /// The prefix tier's charge by rows alone, without the deep steps: [`MemoryGuard::block_charge`] inside the envelope,
    /// else all of `prefix_free` (the old pricing).
    pub fn prefix_charge(&self, rows: usize, inserts: u64) -> u64 {
        match self.calibration.and_then(|c| c.growth_at(0, rows)) {
            Some(_) => self.block_charge(inserts),
            None => self.prefix_free,
        }
    }

    /// The bytes a prefill may use at the full cache limit: available − floor.
    pub fn budget(&self) -> u64 {
        self.available.saturating_sub(self.floor)
    }

    /// The bytes a prefill may use under level `i`: `available` less the part of the credited cache the level's
    /// limit does not keep (those pages return to the system late, so they are never counted), less the floor.
    pub fn budget_at(&self, i: usize) -> u64 {
        self.usable(self.available, i)
    }

    /// The bytes a hit priced by its own rows may use under level `i`: [`MemoryGuard::budget_at`] of `steady`, and never more
    /// than of `available`.
    pub fn steady_budget_at(&self, i: usize) -> u64 {
        self.usable(self.steady.min(self.available), i)
    }

    fn usable(&self, bytes: u64, i: usize) -> u64 {
        let trimmed = match self.calibration {
            Some(c) => self.cache.saturating_sub(c.ladder[i]),
            None => 0,
        };
        bytes.saturating_sub(trimmed).saturating_sub(self.floor)
    }
}

/// What a request's prefill is priced by. Only [`Ledger::prefill`] builds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prefill {
    /// The tokens a prefix hit restores (0: cold).
    pub(crate) cached: usize,
    /// The rows it computes: the uncached suffix and, on a hit, the replay.
    pub(crate) rows: usize,
    /// The rows the pricing without deep steps charges: at least one beyond the envelope for a prompt past it.
    pub(crate) old_rows: usize,
    /// The prompt's tokens, if it is past the envelope.
    pub(crate) past: Option<usize>,
    /// No deep step prices it: an image prompt, or a hit without its replay.
    pub(crate) unstepped: bool,
    /// The prompt and `max_tokens` could pass the context.
    pub(crate) open: bool,
}

impl Prefill {
    /// The rows a deep step must cover, `as_cold`: as if nothing of the prompt were cached.
    fn step_rows(&self, as_cold: bool) -> usize {
        if as_cold {
            self.past.unwrap_or(self.rows)
        } else {
            self.rows
        }
    }

    /// Whether the measured prices of `set`, everything that runs, add up ([`Together::sums`]): one of its prompts is past the
    /// envelope, where that was measured, and no output can outgrow its KV reservation by passing the context.
    pub fn sum(set: impl Iterator<Item = Self>) -> bool {
        let (past, open) = set.fold((false, false), |(past, open), p| {
            (past || p.past.is_some(), open || p.open)
        });
        past && !open
    }
}

/// Requests that run together, a newcomer included: what [`Ledger::offers`] prices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Together {
    /// The ones that still prefill.
    pub prefills: Vec<Prefill>,
    /// The summed rows of the cold prefills that may share a batched pass (at most the pass's rows), if one can form.
    pub pass_rows: Option<usize>,
    /// Every request's KV reservation.
    pub reserved: u64,
    /// The most they add to the prefix tier when they end.
    pub inserts: u64,
    /// The most the requests that ended since the idle sample added to it: the sample does not know them. Charged beside a
    /// deep step, and where [`Together::sums`] counts.
    pub ended: u64,
    /// How many run.
    pub running: usize,
    /// Whether the measured prices of single requests add up for more than two ([`Prefill::sum`]).
    pub sums: bool,
}

/// A price a set may run at under a cache limit, and the bytes it may use for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Offer {
    pub need: Parts,
    pub budget: u64,
    /// Whether `need` prices a hit by its own rows, and `budget` is the steady one.
    pub steady: bool,
}

impl Offer {
    pub fn fits(&self) -> bool {
        self.need.total() <= self.budget
    }
}

/// How many requests at once the measurements inside the envelope ran. More also have to fit the old pricing, unless
/// [`Calibration::at_once`] covers them.
const TOGETHER: usize = 2;

impl Together {
    fn old_rows(&self) -> usize {
        self.prefills.iter().map(|p| p.old_rows).max().unwrap_or(0)
    }
}

/// Rank 0's admission ledger (module doc): the guard and the resident memory of a running sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ledger {
    pub guard: MemoryGuard,
    /// The resident KV and state bytes per token a sequence holds.
    pub kv_per_token: u64,
    /// The model's context, in tokens: no sequence holds more.
    pub context_tokens: usize,
}

impl Ledger {
    /// The bytes a sequence of a `prompt`-token prompt and `max_tokens` reserves while it runs.
    pub fn reservation(&self, prompt: usize, max_tokens: u32) -> u64 {
        let tokens = prompt
            .saturating_add(max_tokens as usize)
            .min(self.context_tokens);
        let kv = self.kv_per_token.saturating_mul(tokens as u64);
        // Up to the envelope the price is the flat one however long the output may get: a cheaper one would start hits at a larger
        // limit, where they may no longer fit after a shorter restore than planned. An output that could pass the context keeps the
        // flat price too: nothing stops it there, and that price leaves more room for what it then holds.
        let long = self.guard.calibration.filter(|c| prompt > c.envelope());
        let long = long.filter(|_| !self.open(prompt, max_tokens));
        long.map_or(kv, |c| {
            let (bytes, per_token) = c.kv_line;
            kv.min(bytes.saturating_add(per_token.saturating_mul(tokens as u64)))
        })
    }

    /// The prefill's memory above the KV for the uncached suffix or a pass of batched tails.
    pub fn transient(&self, uncached_prompt: usize) -> u64 {
        self.guard
            .per_token
            .saturating_sub(self.kv_per_token)
            .saturating_mul(uncached_prompt as u64)
    }

    /// What a prefill is priced by. Its rows are the uncached suffix, plus a replay window on a hit. A prompt longer than
    /// the calibration's envelope is priced as at least one row beyond it however much of it a hit restores (the
    /// envelope's measurements ran prompts up to it, and the buffers of a deep prefill depend on its position), unless a deep
    /// step covers it.
    pub fn prefill(
        &self,
        prompt: usize,
        max_tokens: u32,
        cached: usize,
        replay: usize,
        image: bool,
    ) -> Prefill {
        let hit = cached > 0 && replay > 0;
        // The last prompt token is decoded, not prefilled. A full hit runs only the replay rows.
        let end = prompt.saturating_sub(1);
        let rows = if hit {
            let cached = cached.min(end);
            (end - cached).saturating_add(replay.min(cached))
        } else {
            prompt.saturating_sub(cached)
        };
        let past = self.guard.calibration.filter(|c| prompt > c.envelope());
        Prefill {
            cached,
            rows,
            old_rows: past.map_or(rows, |c| rows.max(c.envelope() + 1)),
            past: past.map(|_| prompt),
            unstepped: image || cached > 0 && !hit,
            open: self.open(prompt, max_tokens),
        }
    }

    fn open(&self, prompt: usize, max_tokens: u32) -> bool {
        prompt.saturating_add(max_tokens as usize) > self.context_tokens
    }

    /// The most a request of `prompt` tokens adds to the prefix tier when it ends ([`MemoryGuard::insert_bound`]).
    pub fn insert_bound(&self, prompt: usize) -> u64 {
        self.guard.insert_bound(prompt)
    }

    /// The prefill's memory above the cache limit and the KV for `rows` rows at level `i`: the measured growth
    /// inside the calibration's envelope, else the per-row slope.
    pub fn transient_at(&self, i: usize, rows: usize) -> u64 {
        match self.guard.calibration.and_then(|c| c.growth_at(i, rows)) {
            Some(growth) => growth,
            None => self.transient(rows),
        }
    }

    /// The transient charged for a batched prefill pass of `rows` summed cold rows at level `i`: unmeasured, so at
    /// least the measured growth of that many rows and the old pricing's 3 GB beyond the cache (the fixed cost less
    /// the largest cache limit), whichever is more; the per-row slope without a calibration.
    pub fn batched_transient(&self, i: usize, rows: usize) -> u64 {
        if self.guard.calibration.is_none() {
            return self.transient(rows);
        }
        self.transient_at(i, rows).max(self.beyond_the_cache())
    }

    /// What the old pricing's fixed cost holds beyond the largest cache limit: 3 GB.
    fn beyond_the_cache(&self) -> u64 {
        self.guard.fixed.saturating_sub(self.guard.cache_limit(0))
    }

    /// The measured growth of `p` at level `i`, past the envelope that of the cheapest step covering it; None: not measured.
    fn growth(&self, i: usize, p: &Prefill, as_cold: bool) -> Option<u64> {
        let c = self.guard.calibration?;
        let Some(prompt) = p.past else {
            return c.growth_at(i, p.rows);
        };
        let last = if p.open { c.open_end } else { usize::MAX };
        (!p.unstepped)
            .then(|| c.deep_at(i, p.step_rows(as_cold), prompt - 1, last))
            .flatten()
    }

    /// The old pricing alone (level 0 without a calibration): the fixed cost, the per-row slope of the most rows that
    /// run, and all the prefix tier's room. [`Ledger::offers`] requires it besides for sets the measurements do not cover.
    pub(crate) fn fits_fallback(&self, t: &Together) -> bool {
        self.guard
            .fixed
            .saturating_add(t.reserved)
            .saturating_add(self.transient(t.old_rows()))
            .saturating_add(self.guard.prefix_free)
            <= self.guard.budget()
    }

    /// The cache limit (or, outside the envelope, the full fixed cost) a prefill of `rows` rows is charged at level
    /// `i`; None when level `i` does not apply to that many rows (beyond the envelope only level 0 does).
    pub fn fixed_at(&self, i: usize, rows: usize) -> Option<u64> {
        self.guard.price(i, rows).map(|(fixed, _)| fixed)
    }

    /// The bytes `t` needs at level `i` without the deep steps, None when the level does not apply to it. Reservations and
    /// inserts add up; of the transients (a batched pass's included) the largest counts, since prefills run one at a time.
    /// With every prompt inside the envelope that is the limit, the largest measured growth, the KV, and what may be
    /// inserted up to the prefix tier's room and spill; otherwise the old pricing on the most old rows, at level 0 only.
    pub fn need_at(&self, i: usize, t: &Together) -> Option<Parts> {
        let rows = t.old_rows();
        let transients = t.prefills.iter().map(|p| self.transient_at(i, p.old_rows));
        Some(Parts {
            measured: self
                .guard
                .calibration
                .is_some_and(|c| c.growth_at(i, rows).is_some()),
            base: self.fixed_at(i, rows)?,
            prefill: transients.fold(self.pass_transient(i, t), u64::max),
            rows,
            kv: t.reserved,
            prefix: self.guard.prefix_charge(rows, t.inserts),
        })
    }

    /// The bytes `t` needs at level `i` by the measured growths alone, those of prompts past the envelope included: the limit,
    /// the largest growth of the running prefills, the KV and the inserts, those of ended requests included. `as_cold`: hits
    /// past the envelope are priced as if nothing were cached. None beside a prefill that was not measured at this limit.
    pub fn deep_need_at(&self, i: usize, t: &Together, as_cold: bool) -> Option<Parts> {
        let mut prefill = self.pass_transient(i, t);
        for p in &t.prefills {
            prefill = prefill.max(self.growth(i, p, as_cold)?);
        }
        let rows = t.prefills.iter().map(|p| p.step_rows(as_cold));
        Some(Parts {
            measured: true,
            base: self.guard.cache_limit(i),
            prefill,
            rows: rows.max().unwrap_or(0),
            kv: t.reserved,
            prefix: self.guard.block_charge(t.inserts.saturating_add(t.ended)),
        })
    }

    fn pass_transient(&self, i: usize, t: &Together) -> u64 {
        t.pass_rows
            .map_or(0, |rows| self.batched_transient(i, rows))
    }

    /// A set with a prefix hit past the envelope that still prefills, priced by the rows it computes and judged by the steady
    /// bytes. None without a steady figure: such a price is only good for that budget.
    fn by_its_rows(&self, i: usize, t: &Together) -> Option<Offer> {
        let hit = |p: &Prefill| p.past.is_some() && p.cached > 0;
        (self.guard.steady > 0 && t.prefills.iter().any(hit)).then_some(Offer {
            need: self.deep_need_at(i, t, false)?,
            budget: self.guard.steady_budget_at(i),
            steady: true,
        })
    }

    /// A set with a prompt past the envelope that still prefills, every such prompt priced as cold. A hit takes no more
    /// than the same prompt cold, so it may run where that prompt may.
    fn by_its_prompt(&self, i: usize, t: &Together) -> Option<Offer> {
        let past = t.prefills.iter().any(|p| p.past.is_some());
        past.then_some(Offer {
            need: self.deep_need_at(i, t, true)?,
            budget: self.guard.budget_at(i),
            steady: false,
        })
    }

    /// As without deep steps: the envelope's prices, or the old pricing.
    fn without_steps(&self, i: usize, t: &Together) -> Option<Offer> {
        Some(Offer {
            need: self.need_at(i, t)?,
            budget: self.guard.budget_at(i),
            steady: false,
        })
    }

    /// What `t` may run at, with the level, the best first; one offer that fits is enough. `running`: the level of the engine it
    /// joins; None: the engine is idle, and `t` is one request, which chooses the level.
    ///
    /// From idle, up to the envelope: the largest limit first. Past it the old pricing exists at the largest limit only, and
    /// the steps count below it: a step at the largest limit would start hits there that after a shorter restore than planned
    /// fit nowhere. Hits and images take the old pricing first. A cold prompt takes it last: it would reserve far more
    /// than the prompt takes and hold the largest limit for minutes.
    ///
    /// More than two at once also have to fit the old pricing. If they do not, the measured prices may add up
    /// ([`Together::sums`], up to [`Calibration::at_once`]); the KV of short streams can pass its reservation by some 0.1 GB
    /// each, so the growth then counts at least what the old pricing has beyond the cache.
    pub fn offers(&self, running: Option<usize>, t: &Together) -> Vec<(usize, Offer)> {
        let levels = self.guard.levels();
        let Some(i) = running else {
            let whole = (0..levels).filter_map(|i| Some((i, self.without_steps(i, t)?)));
            let rows = (1..levels).filter_map(|i| Some((i, self.by_its_rows(i, t)?)));
            let prompt = (1..levels).rev();
            let prompt = prompt.filter_map(|i| Some((i, self.by_its_prompt(i, t)?)));
            let cold = |p: &Prefill| p.past.is_some() && p.cached == 0 && !p.unstepped;
            return if t.prefills.iter().any(cold) {
                prompt.chain(whole).collect()
            } else {
                whole.chain(rows).chain(prompt).collect()
            };
        };
        let offers = [
            self.by_its_rows(i, t),
            self.by_its_prompt(i, t),
            self.without_steps(i, t),
        ];
        let mut offers: Vec<Offer> = offers.into_iter().flatten().collect();
        if t.running > TOGETHER && !self.fits_fallback(t) {
            let most = self.guard.calibration.map_or(0, |c| c.at_once[i]);
            offers.retain(|o| o.need.measured && t.sums && t.running <= most);
            for Offer { need, .. } in &mut offers {
                need.prefill = need.prefill.max(self.beyond_the_cache());
                need.prefix = self.guard.block_charge(t.inserts.saturating_add(t.ended));
            }
        }
        offers.into_iter().map(|offer| (i, offer)).collect()
    }

    /// The longest cold text prompt that fits alone without output, at most the context; 0: none. The price grows with the
    /// prompt, so the lengths that fit are all those up to it.
    pub fn max_prompt(&self) -> usize {
        largest(self.context_tokens, |prompt| {
            let p = self.prefill(prompt, 0, 0, 0, false);
            self.level(prompt, 0, p).is_some()
        })
    }

    /// What a request, whose prefill is `p`, may run at alone from idle.
    fn alone(&self, prompt: usize, max_tokens: u32, p: Prefill) -> Vec<(usize, Offer)> {
        let open = self.open(prompt, max_tokens);
        let alone = Together {
            prefills: vec![Prefill { open, ..p }],
            pass_rows: None,
            reserved: self.reservation(prompt, max_tokens),
            inserts: self.insert_bound(prompt),
            ended: 0,
            running: 1,
            sums: false,
        };
        self.offers(None, &alone)
    }

    /// A cold request's standalone fit, without a prefix-cache plan.
    pub fn check(&self, prompt: usize, max_tokens: u32) -> Result<(), Refusal> {
        self.check_cached(prompt, max_tokens, 0)
    }

    /// Ok when the fixed cost, full KV reservation and uncached suffix's prefill transient fit alone.
    pub fn check_cached(
        &self,
        prompt: usize,
        max_tokens: u32,
        cached: usize,
    ) -> Result<(), Refusal> {
        self.choose(prompt, max_tokens, cached, 0).map(|_| ())
    }

    /// [`Ledger::choose_prefill`] of a text request.
    pub fn choose(
        &self,
        prompt: usize,
        max_tokens: u32,
        cached: usize,
        replay: usize,
    ) -> Result<usize, Refusal> {
        let p = self.prefill(prompt, max_tokens, cached, replay, false);
        self.choose_prefill(prompt, max_tokens, p)
    }

    /// What becomes of a request whose prefill is `p` and that has waited `waited` for memory. What fits is
    /// [`Ledger::choose_prefill`]'s answer alone. Without patience every other request is refused. With it only one that waited
    /// long enough, or that waiting cannot help: it is longer than the context, or would not fit in the most memory there can
    /// be with every cache empty.
    pub fn judge(
        &self,
        prompt: usize,
        max_tokens: u32,
        p: Prefill,
        patience: Patience,
        waited: Duration,
    ) -> Verdict {
        let refusal = match self.choose_prefill(prompt, max_tokens, p) {
            Ok(level) => return Verdict::Fits(level),
            Err(refusal) => refusal,
        };
        if patience.wait.is_zero() || refusal.context.is_some() {
            return Verdict::Refuse(refusal);
        }
        let most = patience.most.max(self.guard.available);
        let best = Ledger {
            guard: MemoryGuard {
                available: most,
                steady: most,
                cache: 0,
                prefix_free: 0,
                ..self.guard
            },
            ..*self
        };
        let gave_up = if best.level(prompt, max_tokens, p).is_none() {
            GaveUp::Never
        } else if waited >= patience.wait {
            GaveUp::After(waited.as_secs_f64().round().max(1.0) as u16)
        } else {
            return Verdict::Wait(refusal);
        };
        Verdict::Refuse(Refusal {
            gave_up: Some(gave_up),
            ..refusal
        })
    }

    /// The level of the largest cache limit below the credited cache that [`Ledger::level`] would choose for a request
    /// that does not fit, if the cache were trimmed to that limit and all the pages this releases were counted as available.
    /// None: no trim is enough, or there is no calibration and so no limit to trim to.
    pub fn trim_level(&self, prompt: usize, max_tokens: u32, p: Prefill) -> Option<usize> {
        let ladder = self.guard.calibration?.ladder;
        (0..LADDER)
            .filter(|&i| ladder[i] < self.guard.cache)
            .find(|&i| {
                let mut trimmed = *self;
                trimmed.guard.cache = ladder[i];
                trimmed.level(prompt, max_tokens, p) == Some(i)
            })
    }

    /// The level of the first of [`Ledger::offers`] that the request, whose prefill is `p`, fits alone; None: it does not.
    pub(crate) fn level(&self, prompt: usize, max_tokens: u32, p: Prefill) -> Option<usize> {
        first_fit(&self.alone(prompt, max_tokens, p))
    }

    /// [`Ledger::level`], or the refusal priced by the offer closest to fitting.
    pub(crate) fn choose_prefill(
        &self,
        prompt: usize,
        max_tokens: u32,
        p: Prefill,
    ) -> Result<usize, Refusal> {
        let offers = self.alone(prompt, max_tokens, p);
        if let Some(level) = first_fit(&offers) {
            return Ok(level);
        }
        // Shortening the prompt can lose the restored blocks. Without a new prefix plan, only promise the cold limit.
        let fits = |most: usize| self.level(prompt, most as u32, p).is_some();
        let (offers, completion, max_tokens) = if fits(0) {
            let room = self.context_tokens.saturating_sub(prompt);
            let most = largest(room.min(max_tokens as usize), fits);
            (offers, Some(max_tokens), most)
        } else {
            (self.alone(prompt, 0, p), None, self.max_prompt())
        };
        let stepped = offers.iter().any(|(_, o)| o.need.measured);
        let closest = offers.iter().map(|(_, offer)| offer);
        let offer = closest
            .min_by_key(|offer| offer.need.total().saturating_sub(offer.budget))
            .expect("level 0 prices every request");
        Err(Refusal {
            tokens: prompt,
            cached: p.cached,
            rows: p.rows,
            parts: offer.need,
            budget: offer.budget,
            steady: offer.steady,
            old_price: (!offer.need.measured).then_some(if stepped {
                OldPrice::StepTooLarge
            } else {
                OldPrice::Unmeasured
            }),
            max_tokens,
            completion,
            context: (prompt > self.context_tokens).then_some(self.context_tokens),
            gave_up: None,
        })
    }
}

fn first_fit(offers: &[(usize, Offer)]) -> Option<usize> {
    let fits = offers.iter().find(|(_, offer)| offer.fits());
    fits.map(|&(level, _)| level)
}

/// The largest number up to `most` that `fits`, 0 if none does; `fits` holds up to some number and for none after it.
fn largest(most: usize, fits: impl Fn(usize) -> bool) -> usize {
    let (mut low, mut high) = (0, most);
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if fits(mid) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    low
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1_000_000_000;

    fn guard() -> MemoryGuard {
        // 60 GB available, floor 24: 36 GB to use; 6 GB fixed and 100 KB per token: 300,000 tokens fit.
        MemoryGuard {
            available: 60 * GB,
            steady: 0,
            floor: 24 * GB,
            fixed: 6 * GB,
            per_token: 100_000,
            calibration: None,
            cache: 0,
            prefix_free: 0,
        }
    }

    /// `guard`'s ledger; its KV share is 0, so the slope is all prefill.
    fn of(guard: MemoryGuard) -> Ledger {
        Ledger {
            guard,
            kv_per_token: 0,
            context_tokens: usize::MAX,
        }
    }

    #[test]
    fn boundary() {
        let g = of(guard());
        assert_eq!(g.guard.budget(), 36 * GB);
        assert_eq!(g.max_prompt(), 300_000);
        assert!(g.check(1, 0).is_ok());
        assert!(g.check(300_000, 0).is_ok());
        let r = g.check(300_001, 0).unwrap_err();
        assert_eq!(
            (r.tokens, r.need(), r.budget, r.max_tokens),
            (300_001, 36 * GB + 100_000, 36 * GB, 300_000)
        );
        assert!(g.check(usize::MAX, 0).is_err());
        assert!(r.to_string().contains("300000 tokens"), "{r}");
    }

    #[test]
    fn nothing_fits_below_the_floor() {
        let low = of(MemoryGuard {
            available: 20 * GB,
            ..guard()
        });
        assert_eq!(low.guard.budget(), 0);
        assert_eq!(low.max_prompt(), 0);
        assert_eq!(low.check(1, 0).unwrap_err().max_tokens, 0);
        // The fixed part alone may not fit.
        let tight = of(MemoryGuard {
            available: 28 * GB,
            ..guard()
        });
        assert_eq!(tight.max_prompt(), 0);
        assert!(tight.check(1, 0).is_err());
    }

    #[test]
    fn prefix_hit_lowers_prefill_transient_but_not_resident_kv() {
        let ledger = Ledger {
            guard: MemoryGuard {
                available: 35 * GB,
                ..guard()
            },
            kv_per_token: 12_000,
            context_tokens: 1_000_000,
        };
        let (prompt, cached, max_tokens) = (300_000, 71 * 4096, 1);
        let cold = ledger.check(prompt, max_tokens).unwrap_err();
        assert_eq!(cold.need(), 36 * GB);
        assert_eq!(cold.completion, None);
        assert!(cold.to_string().contains("retry later"));
        assert_eq!(ledger.max_prompt(), 50_000);
        assert!(ledger.check_cached(prompt, max_tokens, cached).is_ok());

        let tight = Ledger {
            guard: MemoryGuard {
                available: 33 * GB,
                ..ledger.guard
            },
            ..ledger
        };
        let warm = tight.check_cached(prompt, max_tokens, cached).unwrap_err();
        assert_eq!(
            warm.need(),
            6 * GB + prompt as u64 * 12_000 + (prompt - cached) as u64 * 88_000
        );
    }

    #[test]
    fn off_grid_hit_prices_replay_and_suffix_without_shrinking_resident_kv() {
        let ledger = Ledger {
            guard: MemoryGuard {
                available: 10_000,
                steady: 0,
                floor: 0,
                fixed: 0,
                per_token: 10,
                calibration: None,
                cache: 0,
                prefix_free: 0,
            },
            kv_per_token: 2,
            context_tokens: 100_000,
        };
        let (cached, suffix, replay) = (4096 + 128, 37, 128);
        let prompt = cached + suffix + 1;
        let reserve = ledger.reservation(prompt, 1);
        let p = ledger.prefill(prompt, 0, cached, replay, false);
        let transient = ledger.transient_at(0, p.old_rows);
        assert_eq!(transient, (suffix + replay) as u64 * 8);
        assert_eq!(reserve, (prompt + 1) as u64 * 2);
        assert!(ledger.choose(prompt, 1, cached, replay).is_ok());
        assert!(ledger.check(prompt, 1).is_err());
        // 25 rows more, 200 bytes, do not fit.
        let more = ledger.prefill(prompt, 0, cached, replay + 25, false);
        let t = together(vec![more], reserve, 0);
        assert_eq!(need(&ledger, 0, &t), Some(reserve + transient + 200));
        assert!(reserve + transient + 200 > ledger.guard.budget());
    }
    #[test]
    fn prefix_replay_charges_one_window_even_on_a_full_hit() {
        let ledger = Ledger {
            guard: MemoryGuard {
                available: 10_000,
                steady: 0,
                floor: 0,
                fixed: 0,
                per_token: 10,
                calibration: None,
                cache: 0,
                prefix_free: 0,
            },
            kv_per_token: 2,
            context_tokens: 100_000,
        };
        let (prompt, cached, window) = (4097, 4096, 128);
        assert_eq!(
            ledger.transient_at(0, ledger.prefill(prompt, 0, 0, window, false).old_rows),
            4097 * 8
        );
        assert_eq!(
            ledger.transient_at(0, ledger.prefill(prompt, 0, cached, window, false).old_rows),
            128 * 8
        );
        assert_eq!(
            ledger.transient_at(
                0,
                ledger
                    .prefill(prompt + 17, 0, cached, window, false)
                    .old_rows
            ),
            (128 + 17) * 8
        );
        let tight = Ledger {
            guard: MemoryGuard {
                available: 9_000,
                ..ledger.guard
            },
            ..ledger
        };
        assert!(tight.check_cached(prompt, 1, cached).is_ok());
        let refusal = tight.choose(prompt, 1, cached, window).unwrap_err();
        assert_eq!(refusal.need(), 4097 * 2 + 128 * 8);
        assert_eq!(refusal.completion, None);
        assert_eq!(refusal.max_tokens, 900);
        assert!(refusal.to_string().contains(
            "for a cold request without output, the longest accepted prompt is 900 tokens"
        ));
        assert!(tight.check(refusal.max_tokens, 0).is_ok());
        assert!(tight.check(refusal.max_tokens + 1, 0).is_err());
        let output_tight = Ledger {
            guard: MemoryGuard {
                available: refusal.need() + 1,
                ..tight.guard
            },
            ..tight
        };
        let refusal = output_tight.choose(prompt, 1, cached, window).unwrap_err();
        assert_eq!(refusal.need(), (4097 + 1) * 2 + 128 * 8);
        assert_eq!(refusal.completion, Some(1));
        assert_eq!(refusal.max_tokens, 0);
    }

    #[test]
    fn a_free_prefill_always_fits_above_the_floor() {
        let g = of(MemoryGuard {
            per_token: 0,
            calibration: None,
            cache: 0,
            prefix_free: 0,
            fixed: 0,
            ..guard()
        });
        assert!(g.check(usize::MAX, 0).is_ok());
        assert_eq!(g.max_prompt(), usize::MAX);
    }

    /// Limits 90 / 60 / 40 / 20 bytes; growth 1 (up to 4 rows), 2 (up to 8), 10 / 12 / 14 / 16 (up to 64).
    fn calibrated(available: u64, cache: u64) -> Ledger {
        Ledger {
            guard: MemoryGuard {
                available,
                steady: 0,
                floor: 0,
                fixed: 1000,
                per_token: 20,
                calibration: Some(&Calibration {
                    ladder: [90, 60, 40, 20],
                    growth: [(4, [1; 4]), (8, [2; 4]), (64, [10, 12, 14, 16])],
                    kv_line: (u64::MAX, 0),
                    prefix_block_tokens: 0,
                    prefix_block_bytes: 0,
                    prefix_spill_bytes: 0,
                    deep: &[],
                    open_end: 0,
                    at_once: [2; LADDER],
                }),
                cache,
                prefix_free: 0,
            },
            kv_per_token: 1,
            context_tokens: 1_000_000,
        }
    }

    #[test]
    fn a_request_runs_at_the_largest_limit_that_fits_with_exact_boundaries() {
        // 10 rows, max_tokens 5: needs 90 + 15 + 10 = 115, 60 + 15 + 12 = 87, 40 + 15 + 14 = 69 or 20 + 15 + 16 = 51.
        for (need, level) in [(115, 0), (87, 1), (69, 2), (51, 3)] {
            let fits = calibrated(need, 0);
            assert_eq!(fits.choose(10, 5, 0, 0).unwrap(), level, "{need}");
            // One byte less: the next lower limit, or a refusal below the last.
            let tight = calibrated(need - 1, 0);
            match tight.choose(10, 5, 0, 0) {
                Ok(l) => assert_eq!(l, level + 1, "{need}"),
                Err(r) => assert_eq!((level, r.need(), r.budget), (3, 51, 50), "{r}"),
            }
        }
        // The same request's refusal is priced at the cheapest limit.
        let r = calibrated(50, 0).choose(10, 5, 0, 0).unwrap_err();
        assert_eq!((r.need(), r.budget, r.completion), (51, 50, Some(5)), "{r}");
    }

    #[test]
    fn the_trimmed_part_of_the_cache_is_never_credited() {
        // 100 bytes of cache are credited in `available` (160): a lower limit keeps only its own part.
        let l = calibrated(160, 100);
        assert_eq!(
            [0, 1, 2, 3].map(|i| l.guard.budget_at(i)),
            [150, 120, 100, 80]
        );
        // The 10-row request needs 115 at the largest limit and 87, 69, 51 at the others: against a credited cache
        // above the limits a lower limit never helps, since every byte it saves is a byte it no longer credits.
        assert_eq!(calibrated(125, 100).choose(10, 5, 0, 0).unwrap(), 0);
        assert!(calibrated(124, 100).choose(10, 5, 0, 0).is_err());
        // A cache below a limit is credited in full at every limit: the cold regrowth is what a lower limit saves.
        let cold = calibrated(100, 20);
        assert_eq!([0, 1, 2, 3].map(|i| cold.guard.budget_at(i)), [100; 4]);
        assert_eq!(cold.choose(10, 5, 0, 0).unwrap(), 1);
    }

    #[test]
    fn beyond_the_envelope_only_the_old_pricing_at_the_largest_limit_applies() {
        // 65 rows: no measured step. Old pricing: fixed 1000 + 20 per row less the KV (19 · 65) + KV (70).
        let big = calibrated(100_000, 0);
        let (prompt, max_tokens) = (65, 5);
        assert_eq!(big.prefill(prompt, 0, 0, 0, false).old_rows, 65);
        assert!(big.fixed_at(0, 65).is_some_and(|f| f == 1000));
        assert_eq!(big.fixed_at(1, 65), None);
        assert_eq!(big.transient_at(0, 65), 19 * 65);
        let need = 1000 + 19 * 65 + 70;
        assert_eq!(
            calibrated(need, 0)
                .choose(prompt, max_tokens, 0, 0)
                .unwrap(),
            0
        );
        let r = calibrated(need - 1, 0)
            .choose(prompt, max_tokens, 0, 0)
            .unwrap_err();
        assert_eq!((r.need(), r.budget), (need, need - 1));
        // The envelope's last row is still measured, and costs only the cache limit plus its growth.
        assert_eq!(big.fixed_at(3, 64), Some(20));
        assert_eq!(big.transient_at(3, 64), 16);
    }

    #[test]
    fn a_deep_hit_beyond_the_envelope_is_priced_by_the_old_pricing() {
        // The envelope is 64 rows. A prompt of 64 tokens with 60 cached runs 4 rows: measured, at any limit.
        let l = calibrated(100_000, 0);
        assert_eq!(l.prefill(64, 0, 60, 0, false).old_rows, 4);
        assert_eq!(
            l.fixed_at(3, l.prefill(64, 0, 60, 0, false).old_rows),
            Some(20)
        );
        // 65 tokens with 64 cached run 1 row, but the prompt is beyond what was measured: priced as 65 rows, the old
        // pricing at the largest limit only: 1000 fixed + the KV of the prompt and max_tokens 5 (70) + 19 per row.
        assert_eq!(l.prefill(65, 0, 64, 0, false).old_rows, 65);
        assert_eq!(l.prefill(65, 0, 64, 128, false).old_rows, 65);
        assert_eq!(l.fixed_at(3, 65), None);
        let need = 1_000 + 70 + 19 * 65;
        assert_eq!(calibrated(need, 0).choose(65, 5, 64, 0).unwrap(), 0);
        let r = calibrated(need - 1, 0).choose(65, 5, 64, 0).unwrap_err();
        assert_eq!((r.need(), r.budget), (need, need - 1), "{r}");
        // At the envelope itself the same hit is measured: 20 + 69 of KV + 1 of growth fits 100 at the smallest limit,
        // far below the old fixed cost.
        assert_eq!(calibrated(100, 0).choose(64, 5, 63, 0).unwrap(), 3);
    }

    #[test]
    fn the_cold_limit_is_priced_at_the_smallest_limit_and_is_never_zero_by_the_old_fixed_cost() {
        // 50 to use: at the cheapest limit 20 + growth 1 leaves 29 for 1 byte of KV per token in the first step (4 rows), 28 in the second (8) and 14 in the third.
        let tight = calibrated(50, 0);
        assert!(
            tight.guard.budget() < tight.guard.fixed,
            "the old pricing would say 0"
        );
        assert_eq!(tight.max_prompt(), 14);
        assert!(tight.check(14, 0).is_ok());
        assert!(tight.check(15, 0).is_err());
        // More budget: the whole envelope, then the old pricing's limit once it is longer.
        assert_eq!(calibrated(1_000, 0).max_prompt(), 64);
        assert_eq!(calibrated(100_000, 0).max_prompt(), 4_950);
        // Monotone in the budget.
        let mut last = 0;
        for budget in (0..3_000).step_by(7) {
            let m = calibrated(budget, 0).max_prompt();
            assert!(m >= last, "{budget}: {m} < {last}");
            last = m;
        }
        // Nothing fits below the cheapest limit's cost.
        let none = calibrated(20, 0);
        assert_eq!(none.max_prompt(), 0);
        assert!(none.check(1, 0).is_err());
    }

    /// [`calibrated`] with a prefix tier of 4-token blocks of 3 bytes and `free` bytes of room left.
    fn with_tier(available: u64, free: u64) -> Ledger {
        let mut l = calibrated(available, 0);
        l.guard.prefix_free = free;
        l.guard.calibration = Some(&Calibration {
            ladder: [90, 60, 40, 20],
            growth: [(4, [1; 4]), (8, [2; 4]), (64, [10, 12, 14, 16])],
            kv_line: (u64::MAX, 0),
            prefix_block_tokens: 4,
            prefix_block_bytes: 3,
            prefix_spill_bytes: 0,
            deep: &[],
            open_end: 0,
            at_once: [2; LADDER],
        });
        l
    }

    #[test]
    fn the_prefix_tier_is_charged_what_the_requests_may_insert_up_to_its_room() {
        // 10 tokens are 3 blocks of 3 bytes; a request inserts at most its prompt's blocks when it ends.
        let l = with_tier(1_000, 100);
        assert_eq!(l.insert_bound(10), 9);
        assert_eq!(l.insert_bound(0), 0);
        assert_eq!(l.insert_bound(4), 3);
        assert_eq!(l.insert_bound(5), 6);
        // Inside the envelope: the smaller of the room and the inserts of the running requests and this one.
        assert_eq!(l.guard.prefix_charge(10, 9), 9);
        assert_eq!(l.guard.prefix_charge(10, 150), 100);
        assert_eq!(with_tier(1_000, 5).guard.prefix_charge(10, 9), 5);
        // Beyond it: the whole room, as when it was withheld from `available`.
        assert_eq!(l.guard.prefix_charge(65, 9), 100);
        // Without a tier in the calibration nothing is inserted, so nothing is charged inside the envelope.
        assert_eq!(calibrated(1_000, 0).insert_bound(10), 0);
        // A request alone at the largest limit: 90 + 15 + 10 + 9 = 124 against its budget.
        assert_eq!(with_tier(124, 100).choose(10, 5, 0, 0).unwrap(), 0);
        assert_eq!(with_tier(123, 100).choose(10, 5, 0, 0).unwrap(), 1);
        // With only 4 bytes of room left, 4 are charged: 90 + 15 + 10 + 4 = 119.
        assert_eq!(with_tier(119, 4).choose(10, 5, 0, 0).unwrap(), 0);
        assert_eq!(with_tier(118, 4).choose(10, 5, 0, 0).unwrap(), 1);
        // The scheduler: one running request inserting 9 and this one 9 against 12 bytes of room charge 12.
        let both = |l: &Ledger, inserts| {
            need(
                l,
                0,
                &together(vec![l.prefill(10, 0, 0, 0, false)], 15 + 15, inserts),
            )
        };
        let l = with_tier(1_000, 12);
        assert_eq!(both(&l, 18), Some(90 + 15 + 15 + 10 + 12));
        // The same two inserting less than the room charge only what they insert.
        assert_eq!(both(&l, 6), Some(90 + 15 + 15 + 10 + 6));
        // The cold limit counts it: 8 tokens (a 2-block, 6-byte bound) against 50 to use at the cheapest limit.
        let max = with_tier(50, 100).max_prompt();
        assert!(with_tier(50, 100).check(max, 0).is_ok());
        assert!(with_tier(50, 100).check(max + 1, 0).is_err());
    }

    #[test]
    fn an_ssd_tier_adds_its_spill_allowance_inside_the_room() {
        let ssd = |available: u64, free: u64| {
            let mut l = with_tier(available, free);
            l.guard.calibration = Some(&Calibration {
                ladder: [90, 60, 40, 20],
                growth: [(4, [1; 4]), (8, [2; 4]), (64, [10, 12, 14, 16])],
                kv_line: (u64::MAX, 0),
                prefix_block_tokens: 4,
                prefix_block_bytes: 3,
                prefix_spill_bytes: 50,
                deep: &[],
                open_end: 0,
                at_once: [2; LADDER],
            });
            l
        };
        // An insert grows the memory tier and evicts into the spill, so inserts and spill together grow by at most
        // the inserts: the charge is the smaller of the inserts and the room (tier room plus the spill allowance),
        // so the SSD tier changes it only once the inserts outgrow the tier's own room.
        assert_eq!(ssd(1_000, 100).guard.prefix_charge(10, 9), 9);
        assert_eq!(ssd(1_000, 100).guard.prefix_charge(10, 120), 120);
        assert_eq!(with_tier(1_000, 100).guard.prefix_charge(10, 120), 100);
        assert_eq!(ssd(1_000, 100).guard.prefix_charge(10, 400), 150);
        // A full tier still takes inserts into the spill, up to the allowance.
        assert_eq!(ssd(1_000, 0).guard.prefix_charge(10, 400), 50);
        assert_eq!(ssd(1_000, 0).guard.prefix_charge(10, 9), 9);
        assert_eq!(with_tier(1_000, 0).guard.prefix_charge(10, 9), 0);
        // Beyond the envelope the tier's room only, the old pricing.
        assert_eq!(ssd(1_000, 100).guard.prefix_charge(65, 9), 100);
        // The request alone: 90 + 15 + 10 + 9 = 124, with or without the SSD tier.
        assert_eq!(ssd(124, 100).choose(10, 5, 0, 0).unwrap(), 0);
        assert_eq!(ssd(123, 100).choose(10, 5, 0, 0).unwrap(), 1);
        // A full tier with an SSD tier is charged the inserts: 90 + 15 + 10 + 9 = 124; without one nothing.
        assert_eq!(ssd(124, 0).choose(10, 5, 0, 0).unwrap(), 0);
        assert_eq!(ssd(123, 0).choose(10, 5, 0, 0).unwrap(), 1);
        assert_eq!(with_tier(115, 0).choose(10, 5, 0, 0).unwrap(), 0);
    }

    #[test]
    fn a_batched_pass_is_charged_at_least_the_old_three_gigabytes_beyond_the_cache() {
        // Fixed cost 100 with a largest limit of 90: 10 beyond the cache.
        let mut l = calibrated(1_000, 0);
        l.guard.fixed = 100;
        // Two 3-row prefills: 1 each alone, 6 rows summed (step 2), so the pass is priced at the 10 beyond the cache.
        assert_eq!(l.transient_at(0, 3), 1);
        assert_eq!(l.transient_at(0, 6), 2);
        assert_eq!(l.batched_transient(0, 6), 10);
        // More growth than that wins: a 20-row pass at the 20 limit is 16.
        l.guard.fixed = 95;
        assert_eq!(l.batched_transient(3, 20), 16);
        l.guard.fixed = 100;
        assert_eq!(l.batched_transient(3, 20), 16);
        // Without a calibration, the per-row slope.
        let plain = Ledger {
            guard: MemoryGuard {
                calibration: None,
                ..l.guard
            },
            ..l
        };
        assert_eq!(plain.batched_transient(0, 6), plain.transient(6));
        // The old pricing alone: 100 fixed + reserved + need + 19 per row + the tier's room, against the budget.
        let tier = with_tier(1_000, 7);
        let old = 100 + 5 + 5 + 19 * 6 + 7;
        let mut t = tier;
        t.guard.fixed = 100;
        t.guard.available = old;
        let six = together(vec![t.prefill(6, 0, 0, 0, false)], 10, 0);
        assert!(t.fits_fallback(&six));
        t.guard.available = old - 1;
        assert!(!t.fits_fallback(&six));
    }

    fn need(l: &Ledger, i: usize, t: &Together) -> Option<u64> {
        l.need_at(i, t).map(|p| p.total())
    }

    /// The need of `t` at a running level `i` with its hits past the envelope priced by their own rows.
    fn by_rows(l: &Ledger, i: usize, t: &Together) -> Option<u64> {
        let offers = l.offers(Some(i), t);
        let offer = offers.iter().find(|(_, offer)| offer.steady)?;
        Some(offer.1.need.total())
    }

    fn together(prefills: Vec<Prefill>, reserved: u64, inserts: u64) -> Together {
        Together {
            prefills,
            pass_rows: None,
            reserved,
            inserts,
            ended: 0,
            running: 1,
            sums: false,
        }
    }

    const WINDOW: usize = 128;
    const LINE: usize = 131_072;
    const END: usize = 266_240;
    /// A prefix block of the 1214 layout with its quarter of margin.
    const BLOCK: u64 = 3_645_440 + 3_645_440 / 4;

    /// The serving ledger's coefficients with `deep` growth per step (at `rows` 704, 2,176, 16,512) and limit, an SSD
    /// tier's spill allowance, and the sample of a request refused on 2026-12-23: 41.37 GB raw on the tighter Mac, a full
    /// 20 GB cache credited, a floor of 30.99 GB with the vision reserve, 4.17 GB of the prefix tier free. All
    /// of it is steady.
    fn serving(deep: [[Option<u64>; LADDER]; 3]) -> Ledger {
        let steps = [704, 2_176, 16_512].into_iter().zip(deep);
        let end = END;
        with_steps(steps.map(|(rows, growth)| DeepStep { rows, end, growth }))
    }

    fn with_steps(steps: impl IntoIterator<Item = DeepStep>) -> Ledger {
        let steps: Vec<DeepStep> = steps.into_iter().collect();
        Ledger {
            guard: MemoryGuard {
                available: 30_372_287_232,
                steady: 30_372_287_232,
                floor: 0,
                fixed: 23 * GB,
                per_token: 25_000,
                calibration: Some(Box::leak(Box::new(Calibration {
                    ladder: [20 * GB, 12 * GB, 8 * GB, 4 * GB],
                    growth: [
                        (704, [1_200_000_000; LADDER]),
                        (
                            2_048,
                            [2_300_000_000, 4_900_000_000, 5_500_000_000, 6_500_000_000],
                        ),
                        (
                            LINE,
                            [4_500_000_000, 4_900_000_000, 5_500_000_000, 6_500_000_000],
                        ),
                    ],
                    kv_line: (160_000_000, 2_300),
                    prefix_block_tokens: 4096,
                    prefix_block_bytes: BLOCK,
                    prefix_spill_bytes: 1 << 30,
                    deep: Box::leak(steps.into_boxed_slice()),
                    open_end: END,
                    at_once: [2; LADDER],
                }))),
                cache: 20 * GB,
                prefix_free: 4_166_351_616,
            },
            kv_per_token: 3_000,
            context_tokens: 1_048_576,
        }
    }

    const NONE: [Option<u64>; LADDER] = [None; LADDER];
    const fn at_4(growth: u64) -> [Option<u64>; LADDER] {
        [None, None, None, Some(growth)]
    }

    // The pricing before deep steps, frozen: what every request without a measured deep price must still cost.

    fn old_rows(l: &Ledger, prompt: usize, cached: usize) -> usize {
        let rows = if cached > 0 {
            let prefilled = prompt.saturating_sub(1);
            let cached = cached.min(prefilled);
            (prefilled - cached).saturating_add(WINDOW.min(cached))
        } else {
            prompt
        };
        match l.guard.calibration {
            Some(c) if prompt > c.envelope() => rows.max(c.envelope() + 1),
            _ => rows,
        }
    }

    fn old_need(
        l: &Ledger,
        i: usize,
        rows: usize,
        reserved: u64,
        transient: u64,
        inserts: u64,
    ) -> Option<u64> {
        let c = l.guard.calibration;
        let growth = c.and_then(|c| c.growth_at(i, rows));
        let (fixed, prefix) = match (c, growth) {
            (Some(c), Some(_)) => (
                c.ladder[i],
                inserts.min(l.guard.prefix_free + c.prefix_spill_bytes),
            ),
            _ if i == 0 => (l.guard.fixed, l.guard.prefix_free),
            _ => return None,
        };
        Some(fixed + reserved + transient + prefix)
    }

    /// The first level at which a request alone fits.
    fn old_choose(l: &Ledger, prompt: usize, max_tokens: u32, cached: usize) -> Option<usize> {
        let rows = old_rows(l, prompt, cached);
        let (kv, inserts) = (l.reservation(prompt, max_tokens), l.insert_bound(prompt));
        (0..LADDER).find(|&i| {
            old_need(l, i, rows, kv, l.transient_at(i, rows), inserts)
                .is_some_and(|need| need <= l.guard.budget_at(i))
        })
    }

    #[test]
    fn without_deep_entries_every_price_is_the_old_one() {
        use rand_core::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(7);
        let mut below = |n: u64| rng.next_u64() % n;
        let (old, small) = (serving([NONE; 3]), serving([at_4(GB); 3]));
        let (mut past, mut fits, mut more) = (0, 0, 0);
        for _ in 0..10_000 {
            let mut request = || {
                let prompt = match below(3) {
                    0 => 1 + below(LINE as u64) as usize,
                    1 => LINE - 300 + below(600) as usize,
                    _ => LINE + below(200_000) as usize,
                };
                let cached = match below(3) {
                    0 => 0,
                    1 => (prompt - 1) / WINDOW * WINDOW,
                    _ => below(prompt as u64) as usize / WINDOW * WINDOW,
                };
                (prompt, cached, below(8_192) as u32, below(8) == 0)
            };
            let set = [request(), request(), request()];
            let mut l = old;
            l.guard.available = below(60 * GB);
            l.guard.cache = below(21 * GB);
            l.guard.prefix_free = below(5 * GB) * below(2);
            l.guard.steady = below(60 * GB) * below(2);
            let (prompt, cached, max_tokens, _) = set[0];
            let want = old_choose(&l, prompt, max_tokens, cached);
            assert_eq!(
                l.choose(prompt, max_tokens, cached, WINDOW).ok(),
                want,
                "{set:?} {l:?}"
            );
            // An entry at the smallest limit: the same up to the line, and nothing that fitted is refused past it.
            let s = Ledger {
                guard: MemoryGuard {
                    calibration: small.guard.calibration,
                    ..l.guard
                },
                ..l
            };
            let got = s.choose(prompt, max_tokens, cached, WINDOW).ok();
            if prompt <= LINE || want.is_some() {
                assert_eq!(got, want, "{set:?} {s:?}");
            }
            past += usize::from(prompt > LINE);
            fits += usize::from(want.is_some());
            more += usize::from(got.is_some() && want.is_none());
            // Together, at every limit, with and without a batched pass.
            let n = 1 + below(3) as usize;
            let pass_rows = (below(2) == 0).then(|| below(4_096) as usize);
            let (reserved, inserts) = (below(3 * GB), below(3 * GB));
            let plan =
                |&(p, c, _, image): &(usize, usize, u32, bool)| l.prefill(p, 0, c, WINDOW, image);
            let t = Together {
                pass_rows,
                ended: below(3 * GB),
                ..together(set[..n].iter().map(plan).collect(), reserved, inserts)
            };
            let rows: Vec<usize> = set[..n]
                .iter()
                .map(|&(p, c, ..)| old_rows(&l, p, c))
                .collect();
            let most = *rows.iter().max().unwrap();
            for i in 0..LADDER {
                let transient = rows
                    .iter()
                    .map(|&r| l.transient_at(i, r))
                    .chain(pass_rows.map(|r| l.batched_transient(i, r)))
                    .max()
                    .unwrap();
                assert_eq!(
                    need(&l, i, &t),
                    old_need(&l, i, most, reserved, transient, inserts)
                );
            }
        }
        assert!(
            past > 1_000 && fits > 1_000 && more > 100,
            "{past} {fits} {more}"
        );
    }

    #[test]
    fn a_step_covers_text_hits_up_to_its_rows_and_end() {
        let l = serving([at_4(1), at_4(2), at_4(3)]);
        let hit = |end: usize, new: usize| l.prefill(end + 1, 0, end - new, WINDOW, false);
        let step = |p: Prefill| l.growth(3, &p, false);
        // Steps: 576, 2,048 and 16,384 new rows beside the 128 replayed ones.
        for (new, growth) in [
            (0, Some(1)),
            (576, Some(1)),
            (577, Some(2)),
            (2_048, Some(2)),
            (2_049, Some(3)),
            (16_384, Some(3)),
            (16_385, None),
        ] {
            let p = hit(END, new);
            assert_eq!((p.rows, p.old_rows), (new + WINDOW, LINE + 1), "{new}");
            assert_eq!(step(p), growth, "{new}");
        }
        // Both sides of the line (a prompt of LINE tokens ends at LINE - 1) and of the deepest end.
        let shape = |p: Prefill| (p.cached, p.rows, p.old_rows, p.past);
        assert_eq!(shape(hit(LINE - 1, 500)), (LINE - 501, 628, 628, None));
        assert_eq!(
            shape(hit(LINE, 500)),
            (LINE - 500, 628, LINE + 1, Some(LINE + 1))
        );
        assert_eq!(step(hit(LINE, 500)), Some(1));
        assert_eq!(step(hit(END + 1, 500)), None);
        // Cold, without a replay, or an image: never. As cold the hit has the rows of its prompt, which no step covers here.
        assert_eq!(step(l.prefill(LINE + 1, 0, 0, WINDOW, false)), None);
        assert_eq!(step(l.prefill(LINE + 1, 0, LINE, 0, false)), None);
        assert_eq!(step(l.prefill(LINE + 1, 0, LINE, WINDOW, true)), None);
        assert_eq!(l.growth(3, &hit(LINE, 500), true), None);
        let plain = Ledger {
            guard: MemoryGuard {
                calibration: None,
                ..l.guard
            },
            ..l
        };
        assert_eq!(plain.prefill(LINE + 1, 0, LINE, WINDOW, false).past, None);
        // A step's price where it is measured: the limit, its growth, 3,000 B a token and 34 blocks; elsewhere the old rule.
        let p = hit(LINE + 5_000, 8_000);
        let t = together(
            vec![p],
            l.reservation(LINE + 5_001, 16),
            l.insert_bound(LINE + 5_001),
        );
        assert_eq!(
            by_rows(&l, 3, &t),
            Some(4 * GB + 3 + 3_000 * 136_089 + 34 * BLOCK)
        );
        for i in 0..3 {
            assert_eq!(by_rows(&l, i, &t), None);
        }
        for i in 1..LADDER {
            assert_eq!(need(&l, i, &t), None);
        }
        let old = 23 * GB + 22_000 * (LINE as u64 + 1) + 3_000 * 136_089 + l.guard.prefix_free;
        assert_eq!(need(&l, 0, &t), Some(old));
    }

    #[test]
    fn the_refused_request_fits_at_the_smallest_limit_exactly_when_its_growth_allows() {
        // 137,217 tokens, 129,024 of them cached, 16 to generate.
        let (prompt, cached, max_tokens) = (137_217, 129_024, 16);
        let old = serving([NONE; 3]);
        let alone = together(
            vec![old.prefill(prompt, 0, cached, WINDOW, false)],
            old.reservation(prompt, max_tokens),
            old.insert_bound(prompt),
        );
        assert_eq!(need(&old, 0, &alone), Some(30_461_656_616));
        // The prompt alone is too much, so the refusal names its need without the 16 tokens of output.
        let r = old.choose(prompt, max_tokens, cached, WINDOW).unwrap_err();
        assert_eq!(
            (r.need(), r.budget),
            (30_461_656_616 - 48_000, 30_372_287_232)
        );
        let at =
            |growth| serving([NONE, NONE, at_4(growth)]).choose(prompt, max_tokens, cached, WINDOW);
        let most = 14_372_287_232 - 4 * GB - 3_000 * 137_233 - 34 * BLOCK;
        assert_eq!(most / 10_000_000, 980, "9.80 GB");
        assert_eq!(at(most).unwrap(), 3);
        assert_eq!(at(most + 1).unwrap_err().need(), 14_372_287_233);
        // Measured at the largest limit the same growth fits beside others there; from idle such an entry does not count.
        let entry = [Some(most), None, None, None];
        let l = serving([NONE, NONE, entry]);
        assert!(l.choose(prompt, max_tokens, cached, WINDOW).is_err());
        let fits = |i| l.offers(i, &alone).iter().any(|(_, offer)| offer.fits());
        assert!(fits(Some(0)) && !fits(None));
    }

    #[test]
    fn a_set_takes_the_largest_growth_of_its_prefills_where_every_one_was_measured() {
        let l = serving([
            at_4(5 * GB),
            at_4(7 * GB),
            [Some(9 * GB), None, None, Some(8 * GB)],
        ]);
        let hit = |new: usize| l.prefill(200_001, 0, 200_000 - new, WINDOW, false);
        let (few, many) = (hit(500), hit(8_000));
        let shallow = l.prefill(60_000, 0, 0, WINDOW, false);
        let cold = l.prefill(200_001, 0, 0, WINDOW, false);
        let set = |prefills: &[Prefill]| together(prefills.to_vec(), GB, GB / 2);
        let of = |i, prefills: &[Prefill]| by_rows(&l, i, &set(prefills));
        let whole = |i, prefills: &[Prefill]| need(&l, i, &set(prefills));
        // Few deep rows beside many shallow ones: 6.5 GB for the shallow ones is more than the deep hit's 5.
        let at_smallest = |growth| Some(4 * GB + growth + GB + GB / 2);
        assert_eq!(of(3, &[few, shallow]), at_smallest(6_500_000_000));
        assert_eq!(of(3, &[shallow, many, few]), at_smallest(8 * GB));
        assert_eq!(of(3, &[few, few]), at_smallest(5 * GB));
        assert_eq!(
            of(0, &[many, shallow]),
            Some(20 * GB + 9 * GB + GB + GB / 2)
        );
        // Without a step in it a set has no such price, nor beside a prefill that was not measured at the limit, a cold prompt
        // past the line. Then the old rule is left, at the largest limit only.
        assert_eq!(of(3, &[shallow]), None);
        assert_eq!(whole(3, &[shallow]), at_smallest(6_500_000_000));
        let old = |transient| Some(23 * GB + transient + GB + l.guard.prefix_free);
        for (set, transient) in [
            (vec![few, shallow], 4_500_000_000),
            (vec![many, few], 22_000 * (LINE as u64 + 1)),
            (vec![many, cold], 22_000 * 200_001),
        ] {
            assert_eq!((whole(0, &set), whole(3, &set)), (old(transient), None));
        }
        // Few rows were not measured at the largest limit, but more were, and those bound them.
        assert_eq!(of(0, &[few, shallow]), of(0, &[many, shallow]));
        assert_eq!((of(0, &[many, cold]), of(3, &[many, cold])), (None, None));
        // A third request also has to fit the old pricing on the most old rows.
        let mut third = l;
        third.guard.available = old(22_000 * (LINE as u64 + 1)).unwrap();
        assert!(third.fits_fallback(&set(&[many, few])));
        third.guard.available -= 1;
        assert!(!third.fits_fallback(&set(&[many, few])));
    }

    #[test]
    fn a_deep_step_is_judged_by_the_steady_bytes_and_everything_else_by_the_whole_ones() {
        let mut l = serving([at_4(5 * GB), [Some(6 * GB), None, None, Some(7 * GB)], NONE]);
        let hit = l.prefill(200_001, 0, 199_500, WINDOW, false);
        let shallow = l.prefill(60_000, 0, 0, WINDOW, false);
        let set = |prefills: &[Prefill]| together(prefills.to_vec(), GB, GB / 2);
        let offers = |l: &Ledger, i, prefills: &[Prefill]| l.offers(Some(i), &set(prefills));
        let fits = |l: &Ledger, i, prefills: &[Prefill]| {
            offers(l, i, prefills).iter().any(|(_, offer)| offer.fits())
        };
        // A full cache: 16 GB of it are not credited at the smallest limit, for either budget. The hit needs 10.5 GB.
        (l.guard.available, l.guard.floor) = (60 * GB, 2 * GB);
        l.guard.steady = 16 * GB + 2 * GB + 10 * GB + GB / 2;
        assert_eq!(
            (l.guard.budget_at(3), l.guard.steady_budget_at(3)),
            (42 * GB, 10 * GB + GB / 2)
        );
        assert!(fits(&l, 3, &[hit]));
        l.guard.steady -= 1;
        assert!(!fits(&l, 3, &[hit]), "whatever the whole budget is");
        // Beside a shallow prefill the set still uses the step; the shallow one alone does not.
        assert!(!fits(&l, 3, &[hit, shallow]) && fits(&l, 3, &[shallow]));
        // The whole budget has to do as well, should a sample ever say more.
        (l.guard.available, l.guard.steady) = (28 * GB + GB / 2 - 1, 60 * GB);
        assert!(!fits(&l, 3, &[hit]));
        l.guard.available += 1;
        assert!(fits(&l, 3, &[hit]));
        // Without a steady figure the steps are not there: the smallest limit has no price for the hit.
        l.guard.steady = 0;
        assert_eq!(offers(&l, 3, &[hit]), []);
        // At the largest limit the old rule stays beside the step: either is enough.
        let deeper = l.prefill(200_001, 0, 198_000, WINDOW, false);
        let old = need(&l, 0, &set(&[deeper])).unwrap();
        (l.guard.available, l.guard.steady) = (old + 2 * GB, 1);
        assert!(fits(&l, 0, &[deeper]));
        l.guard.available -= 1;
        assert!(!fits(&l, 0, &[deeper]));
        l.guard.steady = 2 * GB + 20 * GB + 6 * GB + GB + GB / 2;
        assert!(fits(&l, 0, &[deeper]));
        l.guard.steady -= 1;
        assert!(!fits(&l, 0, &[deeper]));
    }

    /// A tier with room, one with the spill's room only, and one that is full: the inserts of running and ended requests count up
    /// to that room, the ended ones beside a deep step alone.
    #[test]
    fn a_deep_step_is_also_charged_what_ended_requests_inserted() {
        let l = serving([at_4(5 * GB), NONE, NONE]);
        let hit = l.prefill(200_001, 0, 199_500, WINDOW, false);
        let shallow = l.prefill(60_000, 0, 0, WINDOW, false);
        let spill = 1 << 30;
        for (room, inserts, ended, charged) in [
            (4 * GB, GB, 0, GB),
            (4 * GB, GB, 2 * GB, 3 * GB),
            (4 * GB, GB, 9 * GB, 4 * GB + spill),
            (0, GB / 2, GB / 4, GB / 2 + GB / 4),
            (0, GB, GB, spill),
        ] {
            let mut l = l;
            l.guard.prefix_free = room;
            let set = |p| Together {
                ended,
                ..together(vec![p], GB, inserts)
            };
            let prefix = l.deep_need_at(3, &set(hit), false).unwrap().prefix;
            assert_eq!(prefix, charged, "{room} {inserts} {ended}");
            let prefix = l.need_at(3, &set(shallow)).unwrap().prefix;
            assert_eq!(prefix, inserts.min(room + spill));
        }
    }

    /// Steps at both ends of the ladder: 2,176 rows and any number, to END and to the context.
    fn to_the_context() -> Ledger {
        let step = |rows, end, at_20, at_4| DeepStep {
            rows,
            end,
            growth: [Some(at_20 * GB), None, None, Some(at_4 * GB)],
        };
        let mut l = with_steps([
            step(2_176, END, 2, 3),
            step(usize::MAX, END, 6, 7),
            step(2_176, 1_048_576, 5, 4),
            step(usize::MAX, 1_048_576, 8, 9),
        ]);
        let mut c = *l.guard.calibration.unwrap();
        c.at_once = [4, 2, 2, 4];
        l.guard.calibration = Some(Box::leak(Box::new(c)));
        l
    }

    #[test]
    fn offers_come_in_order() {
        let l = to_the_context();
        const FAR: usize = 1_000_001;
        let cold = l.prefill(FAR, 16, 0, WINDOW, false);
        let hit = l.prefill(FAR, 16, FAR - 1_001, WINDOW, false);
        let image = l.prefill(FAR, 16, FAR - 1_001, WINDOW, true);
        let shallow = l.prefill(60_000, 16, 0, WINDOW, false);
        // The level, the growth (what the old pricing charges for the rows) and whether the steady bytes judge it.
        let offers = |running, prefills: &[Prefill]| -> Vec<(usize, u64, bool)> {
            let t = together(prefills.to_vec(), GB, GB / 2);
            let offers = l.offers(running, &t).into_iter();
            let shape = |(i, o): (usize, Offer)| (i, o.need.prefill, o.steady);
            offers.map(shape).collect()
        };
        let (old, all) = (22_000 * (LINE as u64 + 1), 22_000 * FAR as u64);
        // From idle a hit starts by the old pricing, and by no step at the largest limit.
        let from_4 = [(3, 4 * GB, true), (3, 9 * GB, false)];
        assert_eq!(
            offers(None, &[hit]),
            [&[(0, old, false)], &from_4[..]].concat()
        );
        assert_eq!(offers(None, &[cold]), [(3, 9 * GB, false), (0, all, false)]);
        assert_eq!(offers(None, &[image]), [(0, old, false)]);
        let limits: Vec<_> = offers(None, &[shallow]).iter().map(|o| o.0).collect();
        assert_eq!(limits, [0, 1, 2, 3]);
        // Beside others, at the limit they run under.
        let at_20 = [(0, 5 * GB, true), (0, 8 * GB, false), (0, old, false)];
        assert_eq!(offers(Some(0), &[hit]), at_20);
        assert_eq!(offers(Some(3), &[hit]), from_4);
        assert_eq!(offers(Some(3), &[cold]), [(3, 9 * GB, false)]);
        let mixed = [(3, 9 * GB, true), (3, 9 * GB, false)];
        assert_eq!(offers(Some(3), &[hit, cold, shallow]), mixed);
        assert_eq!(offers(Some(0), &[image, hit]), [(0, old, false)]);
        assert_eq!(offers(Some(3), &[image, hit]), []);
        assert_eq!(offers(Some(1), &[hit]), []);
        assert_eq!(offers(Some(3), &[shallow]), [(3, 6_500_000_000, false)]);
    }

    #[test]
    fn more_than_two_add_up_only_past_the_envelope_where_that_was_measured() {
        let l = to_the_context();
        let far = l.prefill(1_000_001, 16, 1_000_001 - 1_001, WINDOW, false);
        let shallow = l.prefill(700, 16, 0, WINDOW, false);
        let open = l.prefill(700, 2_000_000, 0, WINDOW, false);
        let image = l.prefill(1_000_001, 16, 0, WINDOW, true);
        let need = |l: &Ledger, i, prefills: &[Prefill], all: &[Prefill], ended| {
            let t = Together {
                running: all.len(),
                sums: Prefill::sum(all.iter().copied()),
                ended,
                ..together(prefills.to_vec(), GB, GB / 2)
            };
            let offers = l.offers(Some(i), &t);
            offers.first().map(|(_, offer)| offer.need.total())
        };
        // Without room for the old pricing: a 700 token prompt beside decoding ones counts at least 3 GB, not its 1.2, and what
        // ended requests inserted.
        let mut tight = l;
        tight.guard.available = 20 * GB;
        let sum = |ended| Some(4 * GB + 3 * GB + GB + GB / 2 + ended);
        for n in [3, 4] {
            let all = [&[shallow][..], &vec![far; n - 1]].concat();
            assert_eq!(need(&tight, 3, &[shallow], &all, GB / 4), sum(GB / 4));
            assert_eq!(need(&tight, 1, &[shallow], &all, 0), None, "not measured");
            assert_eq!(need(&tight, 3, &[shallow, image], &all, 0), None);
        }
        assert_eq!(need(&tight, 3, &[far], &[far; 3], 0), Some(9_500_000_000));
        // Five, or none past the envelope, or one whose output has no bound: also the old pricing, which does not fit.
        assert_eq!(need(&tight, 3, &[shallow], &[far; 5], 0), None);
        assert_eq!(need(&tight, 3, &[shallow], &[shallow; 3], 0), None);
        assert_eq!(need(&tight, 3, &[shallow], &[shallow, far, open], 0), None);
        // Two, or any number that also fits the old pricing: the price is the usual one.
        let usual = |ended| Some(4 * GB + 1_200_000_000 + GB + GB / 2 + ended);
        assert_eq!(need(&tight, 3, &[shallow], &[shallow, far], GB), usual(0));
        let mut room = l;
        room.guard.available = 100 * GB;
        for all in [vec![far; 3], vec![far; 5], vec![shallow; 3]] {
            assert_eq!(need(&room, 3, &[shallow], &all, GB), usual(0));
        }
    }

    #[test]
    fn an_output_that_could_pass_the_context_keeps_the_steps_to_the_open_end() {
        let l = to_the_context();
        const CONTEXT: usize = 1_048_576;
        let growth = |prompt: usize, most: usize, cached| {
            let p = l.prefill(prompt, most as u32, cached, WINDOW, false);
            l.growth(3, &p, false)
        };
        for (end, bounded, open) in [(END, Some(3), Some(3)), (END + 1, Some(4), None)] {
            let (prompt, room) = (end + 1, CONTEXT - end - 1);
            let gb = |g: Option<u64>| g.map(|g| g * GB);
            assert_eq!(growth(prompt, room, end - 1_000), gb(bounded));
            assert_eq!(growth(prompt, room + 1, end - 1_000), gb(open));
        }
        // A prompt of the whole context has no room for output.
        assert_eq!(growth(CONTEXT, 0, 0), Some(9 * GB));
        assert_eq!(growth(CONTEXT, 1, 0), None);
        assert_eq!(growth(CONTEXT + 1, 0, 0), None);
        // What fits without the excess says how much output does.
        let mut l = l;
        (l.guard.cache, l.guard.available) = (0, 20 * GB);
        let r = l.choose(700_000, 400_000, 0, WINDOW).unwrap_err();
        assert_eq!((r.completion, r.max_tokens), (Some(400_000), 348_576));
        assert_eq!(l.choose(700_000, 348_576, 0, WINDOW), Ok(3));
    }

    #[test]
    fn a_long_sequence_reserves_the_kv_line_up_to_the_context() {
        let l = to_the_context();
        let line = |tokens: u64| 160_000_000 + 2_300 * tokens;
        for (prompt, most, bytes) in [
            (0, 0, 0),
            (LINE, 1_000_000, 3_000 * 1_048_576),
            (LINE + 1, 917_503, line(1_048_576)),
            // The output could pass the context: as before.
            (LINE + 1, 917_504, 3_000 * 1_048_576),
            (228_571, 0, 3_000 * 228_571),
            (228_572, 0, line(228_572)),
            (200_000, 28_572, line(228_572)),
            (1_048_576, 0, line(1_048_576)),
            (1_048_576, 1, 3_000 * 1_048_576),
            (1_000_000, u32::MAX, 3_000 * 1_048_576),
            (usize::MAX, u32::MAX, 3_000 * 1_048_576),
        ] {
            assert_eq!(l.reservation(prompt, most), bytes, "{prompt} {most}");
        }
        let plain = Ledger {
            guard: MemoryGuard {
                calibration: None,
                ..l.guard
            },
            ..l
        };
        assert_eq!(plain.reservation(1_000_000, 0), 3_000_000_000);
    }

    #[test]
    fn a_refusal_says_what_was_priced_and_how() {
        // The request of the recorded sample, 1.5 GB lower: at the smallest limit it is short by what the text says.
        let mut l = serving([NONE, NONE, at_4(9_400_000_000)]);
        l.guard.available -= 1_500_000_000;
        l.guard.steady -= 1_500_000_000;
        let refused = |l: &Ledger, prompt, max_tokens, cached| {
            l.choose(prompt, max_tokens, cached, WINDOW).unwrap_err()
        };
        assert_eq!(
            refused(&l, 137_217, 16, 129_024).to_string(),
            "the prompt of 137217 tokens is refused: with 129024 tokens from the prefix cache it computes 8320 rows and \
             needs about 14.0 GB of memory (4.0 buffer cache, 9.4 prefill, 0.4 KV, 0.2 prefix blocks); 12.9 GB of \
             steadily available memory can be used while keeping the free-memory floor, 1.1 GB too little; for a cold \
             request without output, the longest accepted prompt is 131072 tokens; retry later if memory frees, or \
             shorten the request"
        );
        // Without a measured price the old rule names itself, and a shortage of 0.09 GB is not shown as none.
        let old = refused(&serving([NONE; 3]), 137_217, 16, 129_024).to_string();
        assert!(
            old.contains("(23.0 fixed, 2.9 for 131073 rows, 0.4 KV, 4.2 prefix room; this size has not been measured)")
                && old.contains("computes 8320 rows and needs about 30.5 GB")
                && old.contains("0.1 GB too little"),
            "{old}"
        );
        // With one, the reason is that it does not fit either.
        let mut priced = serving([NONE, NONE, at_4(12 * GB)]);
        priced.guard.steady = 30 * GB;
        let text = refused(&priced, 137_217, 16, 129_024).to_string();
        assert!(
            text.contains("4.2 prefix room; the measured price of this size does not fit either)"),
            "{text}"
        );
        // Cold, inside the envelope.
        let mut small = l;
        small.guard.available = 10 * GB;
        small.guard.cache = 0;
        let cold = refused(&small, 100_000, 16, 0).to_string();
        assert!(
            cold.starts_with("the prompt of 100000 tokens is refused: it computes 100000 rows and needs about 10.9 GB")
                && cold.contains("(4.0 buffer cache, 6.5 prefill, 0.3 KV, 0.1 prefix blocks)"),
            "{cold}"
        );
        // Longer than the context, cold or as a hit: waiting cannot help.
        for cached in [0, 2_000_000] {
            let r = refused(&small, 2_000_001, 16, cached);
            assert_eq!(r.context, Some(1_048_576));
            let text = r.to_string();
            assert!(
                text.ends_with("; it also exceeds the model's context of 1048576 tokens, so retrying cannot help")
                    && !text.contains("retry later"),
                "{text}"
            );
        }
        // The output is what does not fit: the parts are the whole request's.
        let kv = 3_000 * 60_000;
        small.guard.available = 4 * GB + 6_500_000_000 + kv + 15 * BLOCK + 3_000 * 100;
        let r = refused(&small, 60_000, 500_000, 0);
        assert_eq!(
            (r.completion, r.max_tokens, r.need() - r.budget),
            (Some(500_000), 100, 3_000 * 499_900)
        );
        let text = r.to_string();
        assert!(
            text.starts_with(
                "the request of 60000 prompt tokens and max_tokens 500000 is refused: "
            ) && text.contains("1.7 KV")
                && text.contains("the largest accepted max_tokens with this prompt is 100;"),
            "{text}"
        );
        // The parts add up, with and without a calibration.
        let plain = Ledger {
            guard: guard(),
            kv_per_token: 12_000,
            context_tokens: 1_000_000,
        };
        for r in [
            r,
            refused(&plain, 400_000, 1, 0),
            refused(&plain, 400_000, 1, 100_000),
            refused(&small, 100_000, 16, 0),
        ] {
            let p = r.parts;
            assert_eq!(p.base + p.prefill + p.kv + p.prefix, r.need());
            assert!(r.need() > r.budget && p.kv > 0, "{r:?}");
        }
    }

    #[test]
    fn the_block_charge_covers_what_the_deepest_restore_reads_from_an_ssd_tier() {
        // The payload of the deepest hit's plan, 65 full blocks (0.24 GB), stays inside the charge for the blocks it may
        // insert, also with a full memory tier, whose inserts go to the spill.
        let mut l = serving([at_4(GB); 3]);
        l.guard.prefix_free = 0;
        let charge = l.guard.block_charge(l.insert_bound(END + 1));
        let payload = (END / 4096) as u64 * (BLOCK / 5 * 4);
        assert_eq!((charge, payload), (66 * BLOCK, 236_953_600));
        assert!(charge > payload);
    }

    #[test]
    fn the_handle_reports_its_guards_prompt_limit() {
        use crate::{Engine, channel};
        let ledger = Ledger {
            guard: guard(),
            kv_per_token: 0,
            context_tokens: 1_000_000,
        };
        let (handle, _inbox) = channel(std::num::NonZeroUsize::MIN, ledger);
        assert_eq!(handle.max_prompt_tokens(), Some(300_000));
    }
}
