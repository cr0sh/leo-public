//! Adaptive speculation depth: per request, a `d<K>` cycle (K ≥ 2) drops to depth 1 while its drafts pay less
//! than d1's would, and probes depth K again with a backoff. Pure host logic over replicated values (each finished
//! cycle's verify rows R and final accepted count m), so both ranks take the same decisions with no exchange.
//!
//! It rules greedy requests and sampled ones of depth K < 4. A sampled request of depth K ≥ 4 drafts by
//! [`super::survival`]: the cycles of those blocks are not observed, but beside them a request of this rule counts their
//! rows, depths and tokens as any other stream's.
//!
//! **The rule: rates.** At depth K the cycle tracks three averages: `tau` of the tokens per cycle (m + 1), `cost` of
//! the cycle's cost relative to a d1 cycle ([`cost`], the measured cycle time at its R over d1's), and `first` of
//! [m ≥ 1], taken for what depth 1 would accept, so a d1 cycle would emit about 1 + `first` tokens at cost 1. That is
//! an approximation: the block attends to itself without a causal mask, so depth 1's draft is another one than the
//! first of depth K. Depth K pays off while `tau / cost ≥ (1 + first) / 1`; the depth
//! drops to 1 when `tau < cost · (1 + first)`. The cost follows R, so the keep count's cheap narrow cycles (R 2, 3)
//! count as cheap.
//!
//! **Windows.** The averages weigh the n-th cycle at depth K by 1/n up to [`WINDOW`], then 1/[`WINDOW`]: the first
//! decision, after [`WINDOW`] cycles, compares plain means. A probe decides after [`PROBE_WINDOW`] cycles (of fresh
//! averages); once it stays, decisions resume from [`WINDOW`] cycles on.
//!
//! **Probes.** At depth 1 nothing measures depth K, so after `period` depth-1 cycles the cycle returns to depth K.
//! `period` starts at [`PROBE_FIRST`], doubles after each probe that drops again (up to [`PROBE_MAX`]) and returns to
//! [`PROBE_FIRST`] after a probe that stays.
//!
//! **Lag.** The cycle decides at the start of a verify cycle, from the cycles before it: that cycle verifies the block
//! drafted at the old depth, and drafts (prepared next block, after-read draft, context copy) the next one at the new
//! depth. A cycle whose block's depth is not the current one (the cycle right after a change) is not observed.
//!
//! **The constants** come from a two-Mac session (measured 2026-12-02, `leo-rank bench` over the served configs): the
//! cycle times are its pooled
//! per-R table; [`WINDOW`] and [`PROBE_WINDOW`] were chosen by replaying the per-cycle (R, m) traces of pure d5 runs
//! offline (greedy d5 bench runs and sampled runs at T 1.0 / 0.6 / 0.7, all measured 2026-12-02 on two Macs; GSM8K,
//! HumanEval, MBPP, prose), the
//! depth-1 phases modeled at the d1 cost with the trace's own acceptance at each position. Predicted against the
//! better of pure d5 and pure d1 per set and setting, as single requests and as 5 requests chained: worst 0.975,
//! mean 0.996 (the previous rule, a fixed cost ratio 1.72 and an 8-cycle window: worst 0.859, mean 0.966; its
//! predicted depth-1 shares, 60–68 % on GSM8K and 88 % on prose, match the session's measured 63–68 % and 88 %;
//! the fixed ratio with these windows: 0.904; the rates with 8-cycle windows: 0.912). Windows of 12 to 32 cycles with
//! probe windows of 4 or 8 lie within 0.007 of the chosen ones in the worst case.
//!
//! **In a batch** ([`super::Cycle::step_batch`], two or more streams verifying in one call): the verify cost follows
//! the call's total rows N, not each stream's own, so the question for a stream is what its rows cost the whole
//! call. Its cycle's cost is `c = T / T'` ([`call_inputs`]): T the call's modeled time ([`call_ms`]: the verify
//! linear in the call's rows, [`verify_ms`], plus the batched draft pass linear in its rows,
//! [`draft_ms`]), T' the same call with this stream at depth 1 (2 verify rows, 1 draft row). The model is smooth and
//! monotone on purpose: the measured times step at kernel-band edges (a block of 16 rows runs faster than one of 15),
//! and a step would make a full-acceptance stream's rows look dearer than its tokens are worth (all would drop at
//! once). A call never needs a second verify block: one of up to 8 streams verifies fewer drafts of its widest
//! streams instead ([`super::Cycle::step_batch`]), so the model's rows are those verified, at most 32. A
//! fourth average, `others`, tracks the tokens the other streams of the call emitted, o. The rule becomes: drop when
//! `others + tau < cost · (others + 1 + first)`, i.e. when the call's tokens per modeled ms would rise with this
//! stream at depth 1, the others' outcomes as they were. Alone (B = 1, or the only stream of a call that verifies)
//! o = 0 and the cost is the solo table's, and the arithmetic is bit for bit the rule above (`0.0 + x` is exact).
//! The inputs are every stream's R, final m and depth, in the call's stream order, and the compiled constants:
//! replicated, so both ranks decide alike; no clock enters.

use super::verify::batch::MAX_BATCH_ROWS;
/// A d1 cycle's time, ms (R 2; the session measured 2026-12-02, two Macs).
pub const D1_CYCLE_MS: f64 = 17.9;

/// A depth-5 cycle's time by verify rows R = 2 … 6, ms (the same session; greedy, sampled within ± 0.4 ms). Depths
/// other than 5 use it too (only d5 is served); R above 6 takes R 6's.
pub const CYCLE_MS: [f64; 5] = [20.15, 28.2, 30.3, 31.2, 32.6];

/// A cycle at depth K with R verify rows, relative to a d1 cycle.
pub fn cost(rows: usize) -> f64 {
    CYCLE_MS[rows.clamp(2, 6) - 2] / D1_CYCLE_MS
}

/// Sampled d1 cycle time, ms (R = 2; measured 2026-12-03 on two Macs, pooled over sampled thinking and
/// T 0.6 requests, cycle-count-weighted median, n = 16,920).
pub const D1_CYCLE_MS_SAMPLED: f64 = 17.67;

/// Sampled depth-5 cycle times by verify rows R = 2 … 6, ms (measured 2026-12-03 on two Macs, pooled over
/// sampled thinking and T 0.6 requests, cycle-count-weighted median; n = 4,662 / 1,676 / 1,032 / 714 / 2,122).
pub const CYCLE_MS_SAMPLED: [f64; 5] = [19.88, 24.85, 27.53, 30.05, 32.53];

/// A sampled cycle at depth K with R verify rows, relative to a sampled d1 cycle.
pub fn cost_sampled(rows: usize) -> f64 {
    CYCLE_MS_SAMPLED[rows.clamp(2, 6) - 2] / D1_CYCLE_MS_SAMPLED
}

/// The batched verify block, `VERIFY_MS0 + VERIFY_MS_ROW · N` ms over its total rows N: least squares over
/// `probe verify-batch` (two Macs, 2026-12-09, main at the time of the fit; TP, ctx 2048, wall p50 of the verify, the
/// host read and the rollbacks), greedy and sampled pooled: every B × R case with B = 2, 3, 4, 6, 8, R = 2 … 6 and
/// N ≤ 32, and the ragged 6, 5, 5, 4, 3, 2 (N = 25), 6, 6, 5, 5, 5, 5 (N = 32) and 2, 6, 2, 6 (N = 16); 50 cases. RMS
/// residual 1.35 ms (all 60 cases including B = 1: 17.72 + 1.412 · N). The 2026-12-06 fit was 18.06 + 1.604 · N: the
/// block's fixed cost is the same and the per-row cost 13 % lower (a 32-row block 62.0 ms against 68.2). Solo cycles
/// use [`CYCLE_MS`]; a call of two or more streams has N ≥ 3.
pub const VERIFY_MS0: f64 = 18.134;

/// See [`VERIFY_MS0`].
pub const VERIFY_MS_ROW: f64 = 1.3913;

/// The batched draft pass, `DRAFT_MS0 + DRAFT_MS_ROW · rows` ms over its draft rows (Σ depths): least squares over
/// `probe draft` (two Macs, 2026-12-09, TP, ctx 512, the prepared entry, batched, wall p50), greedy and sampled
/// pooled: B = 1, 2, 3, 4, 6, 8 at depths 1 and 5, and B = 6 at depths 5, 5, 1, 5, 1, 5 and 1, 2, 3, 4, 5, 3; 28 cases,
/// RMS residual 0.39 ms, at most 1.1 ms. A per-stream term fits to −0.04 ms (RMS 0.38 ms), which is noise: a stream
/// costs its rows only.
pub const DRAFT_MS0: f64 = 2.641;

/// See [`DRAFT_MS0`].
pub const DRAFT_MS_ROW: f64 = 0.1767;

/// The modeled verify time of a call of `n` rows, ms: [`VERIFY_MS0`] per 32 rows (a block's fixed cost, spread
/// over the rows once the call needs more than one block: a call of more than 8 streams) plus [`VERIFY_MS_ROW`] per
/// row. Continuous and increasing in `n`.
pub fn verify_ms(n: usize) -> f64 {
    let blocks = (n as f64 / MAX_BATCH_ROWS as f64).max(1.0);
    VERIFY_MS0 * blocks + VERIFY_MS_ROW * n as f64
}

/// The modeled time of one batched draft pass of `rows` draft rows, ms.
pub fn draft_ms(rows: usize) -> f64 {
    DRAFT_MS0 + DRAFT_MS_ROW * rows as f64
}

/// The modeled time of one batched call, ms: the streams' verify rows `rows` and a draft pass of `draft_rows` rows.
pub fn call_ms(rows: &[usize], draft_rows: usize) -> f64 {
    verify_ms(rows.iter().sum()) + draft_ms(draft_rows)
}

/// One verifying stream of a batched call, as the policy sees it: its verify rows R, its final m, and the depth
/// of the block it drafts this cycle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CallRow {
    pub rows: usize,
    pub accepted: usize,
    pub depth: usize,
}

/// What a call of two or more verifying streams tells each one's policy, in order: (cost, others) for
/// [`Adapt::observe_batch`]. cost = `call_ms` of the call over `call_ms` of the call with the stream at depth 1
/// (R 2, one draft row); others = the tokens (m + 1) the other streams emitted.
pub fn call_inputs(call: &[CallRow]) -> Vec<(f64, f64)> {
    let rows: Vec<usize> = call.iter().map(|c| c.rows).collect();
    let draft: usize = call.iter().map(|c| c.depth).sum();
    let tokens: usize = call.iter().map(|c| c.accepted + 1).sum();
    let t = call_ms(&rows, draft);
    call.iter()
        .enumerate()
        .map(|(i, c)| {
            let mut alt = rows.clone();
            alt[i] = 2;
            let t1 = call_ms(&alt, draft + 1 - c.depth);
            (t / t1, (tokens - (c.accepted + 1)) as f64)
        })
        .collect()
}

/// Sliding window of depth-1 cycles watched for early recovery on sampled requests.
pub const D1_PROBE_WINDOW: u8 = 14;

/// Minimum accepted depth-1 cycles (`m >= 1`) in [`D1_PROBE_WINDOW`] that trigger an immediate probe
/// on sampled requests (binomial tail 0.81% at p = 0.60).
pub const D1_PROBE_THRESH: u8 = 13;

const _: () =
    assert!(D1_PROBE_WINDOW > 0 && D1_PROBE_WINDOW < 32 && D1_PROBE_THRESH <= D1_PROBE_WINDOW);

/// Cycles at depth K before the first decision; the averages' weight's inverse.
pub const WINDOW: u32 = 16;

/// Cycles at depth K before a probe's decision.
pub const PROBE_WINDOW: u32 = 8;

/// Depth-1 cycles before the first probe, and after a probe that stays at depth K.
pub const PROBE_FIRST: usize = 32;

/// The longest wait between probes.
pub const PROBE_MAX: usize = 512;

/// One request's depth policy.
#[derive(Clone, Debug, PartialEq)]
pub struct Adapt {
    /// The request's depth K.
    k: usize,
    /// The depth of the next block: K or 1.
    depth: usize,
    /// Cycles observed at depth K since it was (re)entered.
    n: u32,
    /// Average tokens per cycle (m + 1) at depth K.
    tau: f64,
    /// Average cycle cost at depth K, relative to a d1 cycle.
    cost: f64,
    /// Average [m ≥ 1] at depth K.
    first: f64,
    /// Average tokens the other streams of the cycle's call emitted, at depth K (0 alone).
    others: f64,
    /// At depth K for a probe, not decided yet.
    probing: bool,
    /// Depth-1 cycles between the last drop and the next probe.
    period: usize,
    /// Depth-1 cycles left before the next probe.
    wait: usize,
    /// Sampled request: use [`CYCLE_MS_SAMPLED`] and depth-1 early recovery (greedy stays frozen).
    sampled: bool,
    /// Bitmask of the last `d1_len` depth-1 `[m >= 1]` outcomes (sampled only).
    d1_mask: u32,
    /// Depth-1 cycles recorded in `d1_mask` since entering depth 1, capped at [`D1_PROBE_WINDOW`].
    d1_len: u8,
}

impl Adapt {
    /// The policy of a request at depth `k` (≥ 1; at 1 the depth never changes). `sampled` enables the
    /// sampled cost table and depth-1 early recovery; `false` is the frozen greedy policy.
    pub fn new(k: usize, sampled: bool) -> Adapt {
        Adapt {
            k,
            depth: k,
            n: 0,
            tau: 0.0,
            cost: 0.0,
            first: 0.0,
            others: 0.0,
            probing: false,
            period: PROBE_FIRST,
            wait: 0,
            sampled,
            d1_mask: 0,
            d1_len: 0,
        }
    }

    /// The depth of the next block to draft.
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// A finished cycle that verified a block of depth `block` with `rows` verify rows and accepted `m` drafts (the
    /// final m), alone: the solo cost table, no other streams.
    pub fn observe(&mut self, block: usize, rows: usize, m: usize) {
        let c = if self.sampled {
            cost_sampled(rows)
        } else {
            cost(rows)
        };
        self.observe_batch(block, m, c, 0.0);
    }

    /// A finished cycle as [`Adapt::observe`], at a given `cost` (relative to the same call with this stream at
    /// depth 1) beside `others` tokens emitted by the other streams of its call ([`call_inputs`]).
    pub fn observe_batch(&mut self, block: usize, m: usize, cost: f64, others: f64) {
        if self.k < 2 || block != self.depth {
            return;
        }
        if self.depth == 1 {
            self.wait -= 1;
            let early = if self.sampled {
                let mask = (1u32 << D1_PROBE_WINDOW) - 1;
                self.d1_mask = ((self.d1_mask << 1) | u32::from(m >= 1)) & mask;
                self.d1_len = self.d1_len.saturating_add(1).min(D1_PROBE_WINDOW);
                self.d1_len == D1_PROBE_WINDOW
                    && self.d1_mask.count_ones() >= u32::from(D1_PROBE_THRESH)
            } else {
                false
            };
            if self.wait == 0 || early {
                self.depth = self.k;
                self.n = 0;
                self.probing = true;
                self.d1_mask = 0;
                self.d1_len = 0;
            }
            return;
        }
        self.n += 1;
        let w = 1.0 / f64::from(self.n.min(WINDOW));
        self.tau += w * ((m + 1) as f64 - self.tau);
        self.cost += w * (cost - self.cost);
        self.first += w * (f64::from(u8::from(m >= 1)) - self.first);
        self.others += w * (others - self.others);
        let window = if self.probing { PROBE_WINDOW } else { WINDOW };
        if self.n < window {
            return;
        }
        if self.others + self.tau < self.cost * (self.others + 1.0 + self.first) {
            if self.probing {
                self.period = (2 * self.period).min(PROBE_MAX);
            }
            self.depth = 1;
            self.wait = self.period;
            self.d1_mask = 0;
            self.d1_len = 0;
        } else if self.probing {
            self.period = PROBE_FIRST;
        }
        self.probing = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The policy driven as [`super::super::Cycle`] drives it: at the start of cycle c the next block's depth is taken
    /// (`Adapt::depth`), the cycle verifies the block drafted at the previous decision, and its (R, m) is observed.
    struct Sim {
        a: Adapt,
        /// The depth of the block the next cycle verifies.
        block: usize,
    }

    impl Sim {
        fn new(k: usize) -> Sim {
            Sim {
                a: Adapt::new(k, false),
                block: k,
            }
        }

        fn sampled(k: usize) -> Sim {
            Sim {
                a: Adapt::new(k, true),
                block: k,
            }
        }

        /// Runs one cycle per (R, m) at depth K (a depth-1 cycle verifies R = 2 and m ≤ 1); returns each cycle's
        /// block depth.
        fn run(&mut self, cycles: impl IntoIterator<Item = (usize, usize)>) -> Vec<usize> {
            cycles
                .into_iter()
                .map(|(rows, m)| {
                    let verified = self.block;
                    self.block = self.a.depth();
                    let rows = rows.min(verified + 1);
                    self.a.observe(verified, rows, m.min(rows - 1));
                    verified
                })
                .collect()
        }
    }

    /// `n` cycles of (R, m).
    fn rep(rows: usize, m: usize, n: usize) -> impl Iterator<Item = (usize, usize)> {
        std::iter::repeat_n((rows, m), n)
    }

    /// Run-length encoding: (depth, cycles).
    fn runs(d: &[usize]) -> Vec<(usize, usize)> {
        let mut out: Vec<(usize, usize)> = vec![];
        for &x in d {
            match out.last_mut() {
                Some((y, n)) if *y == x => *n += 1,
                _ => out.push((x, 1)),
            }
        }
        out
    }

    #[test]
    fn costs() {
        assert_eq!(cost(2), 20.15 / 17.9);
        assert_eq!(cost(6), 32.6 / 17.9);
        assert_eq!(cost(9), cost(6));
        assert_eq!(cost_sampled(2), 19.88 / 17.67);
        assert_eq!(cost_sampled(6), 32.53 / 17.67);
        assert_eq!(cost_sampled(9), cost_sampled(6));
    }

    /// Cycles that beat d1 stay at depth 5: (R, m) = (6, 3): 4 tokens at cost 1.82 against 2 · 1.82 = 3.64; full
    /// blocks; (4, 3): 4 against 2 · 1.69 = 3.39.
    #[test]
    fn high_acceptance_stays() {
        for (rows, m) in [(6, 3), (6, 5), (5, 4), (4, 3)] {
            let d = Sim::new(5).run(rep(rows, m, 300));
            assert!(d.iter().all(|&x| x == 5), "R {rows} m {m}");
        }
        let d = Sim::new(5).run([(6, 5), (6, 3)].repeat(150));
        assert!(d.iter().all(|&x| x == 5));
    }

    /// Narrow cycles count as cheap: alternating (2, 0) and (4, 3) emits 2.5 tokens per cycle with first 0.5; the
    /// previous fixed ratio 1.72 dropped it (2.5 < 1.72 · 1.5 = 2.58), the rates keep it (cost 1.41: 2.5 ≥ 2.11).
    #[test]
    fn narrow_cycles_are_cheap() {
        let d = Sim::new(5).run([(2, 0), (4, 3)].repeat(150));
        assert!(d.iter().all(|&x| x == 5), "{d:?}");
    }

    /// Cycles that lose to d1 drop: cycles 0 ..= 15 are observed, the decision at the start of cycle 16 drafts the
    /// block cycle 17 verifies (cycle 16 still verifies a depth-5 block). Nothing accepted; (2, 1): 2 tokens at cost
    /// 1.13 against 2 · 1.13; (3, 2): 3 against 2 · 1.58 (full but narrow blocks lose to d1's cheaper cycle);
    /// (6, 1) and (6, 0) alternating.
    #[test]
    fn low_acceptance_drops_after_the_window() {
        let w = WINDOW as usize;
        let mut want = vec![5; w + 1];
        want.extend([1, 1, 1]);
        for cycles in [
            rep(2, 0, w + 4).collect::<Vec<_>>(),
            rep(2, 1, w + 4).collect(),
            rep(3, 2, w + 4).collect(),
            [(6, 1), (6, 0)].repeat(w / 2 + 2),
        ] {
            assert_eq!(Sim::new(5).run(cycles.iter().copied()), want, "{cycles:?}");
        }
        // depth 2 too (the same rule)
        let mut want2 = vec![2; w + 1];
        want2.extend([1, 1, 1]);
        assert_eq!(Sim::new(2).run(rep(3, 0, w + 4)), want2);
    }

    /// The averages: the plain means of the first `WINDOW` cycles, then weight 1/`WINDOW`.
    #[test]
    fn mean_then_ewma() {
        let w = f64::from(WINDOW);
        let mut s = Sim::new(5);
        s.run(rep(6, 5, WINDOW as usize - 1).chain([(2, 0)]));
        assert_eq!(s.a.tau, ((w - 1.0) * 6.0 + 1.0) / w);
        assert_eq!(s.a.first, (w - 1.0) / w);
        let mean = ((w - 1.0) * cost(6) + cost(2)) / w;
        assert!((s.a.cost - mean).abs() < 1e-12, "{} {mean}", s.a.cost);
        assert_eq!(s.a.depth(), 5);
        let tau = s.a.tau;
        s.run([(6, 5)]);
        assert_eq!(s.a.tau, tau + (6.0 - tau) / w);
        // a run of zeros after high acceptance drops once the averages cross, not at once
        let d = s.run(rep(2, 0, 60));
        let at = d.iter().position(|&x| x == 1).unwrap();
        assert!(at > 2, "{d:?}");
    }

    /// The probe backoff with nothing accepted: depth 5 for the first `WINDOW` cycles (+ 1 lag cycle), then depth-1
    /// runs of 32, 64, …, 512 cycles (+ 1 lag cycle each), every probe at depth 5 for `PROBE_WINDOW` (+ 1) cycles.
    #[test]
    fn probe_backoff() {
        let d = Sim::new(5).run(rep(2, 0, 4000));
        let probe = PROBE_WINDOW as usize + 1;
        let mut want = vec![(5, WINDOW as usize + 1)];
        for wait in [32, 64, 128, 256, 512, 512, 512] {
            want.extend([(1, wait + 1), (5, probe)]);
        }
        assert_eq!(runs(&d)[..want.len()], want);
    }

    /// A probe that stays at depth K resets the backoff: the next drop waits 32 cycles again.
    #[test]
    fn probe_that_stays_resets() {
        let mut s = Sim::new(5);
        let (w, p) = (WINDOW as usize + 1, PROBE_WINDOW as usize + 1);
        // drop (wait 32), probe and drop (64), probe and drop (128)
        s.run(rep(2, 0, w + 33 + p + 65 + p));
        assert_eq!((s.a.depth(), s.a.period, s.block), (1, 128, 1));
        // the next probe sees full blocks and stays
        let d = s.run(rep(2, 0, 129).chain(rep(6, 5, 40)));
        assert_eq!(runs(&d), [(1, 129), (5, 40)]);
        assert_eq!((s.a.period, s.a.probing), (PROBE_FIRST, false));
        // acceptance falls: drop, and the wait is 32 again
        let d = s.run(rep(2, 0, 100));
        let r = runs(&d);
        assert_eq!(r[1], (1, PROBE_FIRST + 1), "{r:?}");
    }

    #[test]
    fn depth_one_never_changes() {
        for sampled in [false, true] {
            let mut s = Sim {
                a: Adapt::new(1, sampled),
                block: 1,
            };
            assert!(s.run(rep(2, 0, 100)).iter().all(|&d| d == 1));
            assert_eq!(s.a, Adapt::new(1, sampled));
        }
    }

    /// The same (R, m) sequence gives the same depths and state (the two ranks).
    #[test]
    fn deterministic() {
        let cycles: Vec<(usize, usize)> = (0..3000u64)
            .map(|i| {
                let x = i
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let rows = 2 + ((x >> 33) % 5) as usize;
                (rows, ((x >> 40) % rows as u64) as usize)
            })
            .collect();
        let (mut a, mut b) = (Sim::new(5), Sim::new(5));
        let (da, db) = (a.run(cycles.iter().copied()), b.run(cycles.iter().copied()));
        assert_eq!(da, db);
        assert_eq!(a.a, b.a);
    }

    /// Frozen reference for the greedy policy (`sampled = false`): `CYCLE_MS`, `D1_CYCLE_MS`, `cost()`, and the
    /// exact 3000-cycle LCG depth sequence must never drift from the baseline greedy policy.
    #[test]
    fn greedy_frozen_hash() {
        assert_eq!(D1_CYCLE_MS, 17.9);
        assert_eq!(CYCLE_MS, [20.15, 28.2, 30.3, 31.2, 32.6]);
        for r in 2..=6 {
            assert_eq!(cost(r), CYCLE_MS[r - 2] / D1_CYCLE_MS);
        }
        let cycles = (0..3000u64).map(|i| {
            let x = i
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let rows = 2 + ((x >> 33) % 5) as usize;
            (rows, ((x >> 40) % rows as u64) as usize)
        });
        let depths = Sim::new(5).run(cycles);
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &d in &depths {
            h ^= u64::from(d as u8);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        assert_eq!(h, 0xf521_c1e9_7c67_394d, "greedy depth sequence changed");
        assert_eq!(depths.iter().filter(|&&d| d == 1).count(), 2854);
    }

    /// Sampled early recovery: after backing off to a long depth-1 wait (128 cycles), switching to a high-accept stream
    /// triggers an early probe within `D1_PROBE_WINDOW + 1` cycles and stays at depth 5.
    #[test]
    fn sampled_d1_recovers_on_high_accept() {
        let mut s = Sim::sampled(5);
        let (w, p) = (WINDOW as usize + 1, PROBE_WINDOW as usize + 1);
        // Drop (wait 32), probe & drop (64), probe & drop (128)
        s.run(rep(2, 0, w + 33 + p + 65 + p));
        assert_eq!((s.a.depth(), s.a.period, s.block), (1, 128, 1));
        // Now switch to high-accept (code-like) tokens: should recover within D1_PROBE_WINDOW + 1 cycles,
        // far sooner than the 128-cycle backoff.
        let d = s.run(rep(6, 5, 40));
        let first_d5 = d.iter().position(|&x| x == 5).expect("must recover to d5");
        assert_eq!(first_d5, D1_PROBE_WINDOW as usize + 1, "{d:?}");
        assert!(d[first_d5..].iter().all(|&x| x == 5), "{d:?}");
        assert_eq!((s.a.period, s.a.probing), (PROBE_FIRST, false));
    }

    /// Sampled early recovery: on 1000 prose-like Bernoulli(p = 0.60) streams of 250 depth-1 cycles, early probes stay
    /// within the statistical budget (~0.81% per window, ~0.55 false probes per 250-cycle request).
    #[test]
    fn sampled_prose_false_probe_budget() {
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next_hit = || -> usize {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (state >> 32) as f64 / (u64::from(u32::MAX) as f64 + 1.0);
            usize::from(u < 0.60)
        };
        let n_streams = 1000usize;
        let stream_len = 250usize;
        let mut total_early_probes = 0usize;
        for _ in 0..n_streams {
            let mut a = Adapt::new(5, true);
            // Put directly in depth 1 with max backoff so only early probes can fire in 250 cycles.
            a.depth = 1;
            a.period = PROBE_MAX;
            a.wait = PROBE_MAX;
            for _ in 0..stream_len {
                let m = next_hit();
                a.observe(1, 2, m);
                if a.depth() == 5 {
                    total_early_probes += 1;
                    // Return to depth 1 as if the false probe failed
                    a.depth = 1;
                    a.wait = PROBE_MAX;
                    a.probing = false;
                }
            }
        }
        let avg_per_stream = total_early_probes as f64 / n_streams as f64;
        assert!(
            avg_per_stream < 1.0,
            "too many false probes on p=0.60 prose: avg {avg_per_stream:.3}/stream ({total_early_probes}/{n_streams})"
        );
    }

    /// Sampled policy is deterministic across ranks given identical (R, m) sequences.
    #[test]
    fn sampled_deterministic() {
        let cycles: Vec<(usize, usize)> = (0..3000u64)
            .map(|i| {
                let x = i
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let rows = 2 + ((x >> 33) % 5) as usize;
                (rows, ((x >> 40) % rows as u64) as usize)
            })
            .collect();
        let (mut a, mut b) = (Sim::sampled(5), Sim::sampled(5));
        let (da, db) = (a.run(cycles.iter().copied()), b.run(cycles.iter().copied()));
        assert_eq!(da, db);
        assert_eq!(a.a, b.a);
    }

    /// The LCG (R, m) cycles of the frozen references.
    fn lcg(n: u64, salt: u64) -> Vec<(usize, usize)> {
        (0..n)
            .map(|i| {
                let x = (i ^ salt)
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let rows = 2 + ((x >> 33) % 5) as usize;
                (rows, ((x >> 40) % rows as u64) as usize)
            })
            .collect()
    }

    /// One batched call of `sims`, driven as `Cycle::step_batch` drives it: each stream takes its next block's
    /// depth, verifies its block at its (R, m) (clamped as [`Sim::run`] does), and observes at its call inputs.
    /// Returns each stream's verified block depth.
    fn call(sims: &mut [Sim], cycles: &[(usize, usize)]) -> Vec<usize> {
        let mut verified = vec![];
        let mut rows = vec![];
        for (s, &(r, m)) in sims.iter_mut().zip(cycles) {
            let v = s.block;
            s.block = s.a.depth();
            let r = r.min(v + 1);
            verified.push(v);
            rows.push(CallRow {
                rows: r,
                accepted: m.min(r - 1),
                depth: s.block,
            });
        }
        for ((s, (&v, row)), (c, o)) in sims
            .iter_mut()
            .zip(verified.iter().zip(&rows))
            .zip(call_inputs(&rows))
        {
            s.a.observe_batch(v, row.accepted, c, o);
        }
        verified
    }

    /// `observe` is `observe_batch` at the solo table's cost beside 0 other tokens, state for state (greedy and
    /// sampled), and the frozen greedy depth sequence comes out of `observe_batch` too.
    #[test]
    fn batch_alone_is_observe() {
        for sampled in [false, true] {
            let (mut a, mut b) = (Adapt::new(5, sampled), Adapt::new(5, sampled));
            let mut block = 5;
            let mut depths = vec![];
            for (rows, m) in lcg(3000, 0) {
                let verified = block;
                block = a.depth();
                assert_eq!(b.depth(), block);
                let rows = rows.min(verified + 1);
                let m = m.min(rows - 1);
                let c = if sampled {
                    cost_sampled(rows)
                } else {
                    cost(rows)
                };
                a.observe(verified, rows, m);
                b.observe_batch(verified, m, c, 0.0);
                assert_eq!(a, b);
                assert_eq!(a.others.to_bits(), 0);
                depths.push(verified);
            }
            if !sampled {
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for &d in &depths {
                    h ^= u64::from(d as u8);
                    h = h.wrapping_mul(0x0100_0000_01b3);
                }
                assert_eq!(h, 0xf521_c1e9_7c67_394d);
            }
        }
    }

    /// The call model: linear in the rows (the block's fixed cost spread over 32 rows past one block), increasing; the
    /// draft pass; the inputs.
    #[test]
    fn call_costs() {
        assert_eq!(verify_ms(10), VERIFY_MS0 + VERIFY_MS_ROW * 10.0);
        assert_eq!(verify_ms(32), VERIFY_MS0 + VERIFY_MS_ROW * 32.0);
        assert_eq!(verify_ms(48), VERIFY_MS0 * 1.5 + VERIFY_MS_ROW * 48.0);
        for n in 1..80 {
            assert!(verify_ms(n + 1) > verify_ms(n), "{n}");
        }
        assert_eq!(draft_ms(30), DRAFT_MS0 + DRAFT_MS_ROW * 30.0);
        assert_eq!(call_ms(&[6; 6], 30), verify_ms(36) + draft_ms(30));
        // the same literal as tools/dspark-trace.py --self-test: the mirrored constants agree
        assert!((call_ms(&[6, 2, 4], 11) - 39.4143).abs() < 1e-9);
        let row = |rows, accepted, depth| CallRow {
            rows,
            accepted,
            depth,
        };
        let inputs = call_inputs(&[row(6, 3, 5), row(2, 0, 1), row(4, 3, 5)]);
        let t = call_ms(&[6, 2, 4], 11);
        assert_eq!(inputs[0], (t / call_ms(&[2, 2, 4], 7), 5.0));
        assert_eq!(inputs[1], (t / call_ms(&[6, 2, 4], 11), 8.0));
        assert_eq!(inputs[2], (t / call_ms(&[6, 2, 2], 7), 5.0));
        assert_eq!(inputs[1].0, 1.0);
    }

    /// The same stream, (R, m) = (6, 3), which keeps depth 5 alone (`high_acceptance_stays`): beside three
    /// full-acceptance streams its rows cost the call more than its tokens add (22 tokens against 1.122 · 20), and it
    /// drops after the window (probing again later), while they stay; beside two depth-1 streams (low acceptance) it
    /// keeps depth 5 (6 against 1.212 · 4).
    #[test]
    fn coupled_by_the_call() {
        let w = WINDOW as usize;
        let mut g = [Sim::new(5), Sim::new(5), Sim::new(5), Sim::new(5)];
        let d: Vec<Vec<usize>> = (0..200)
            .map(|_| call(&mut g, &[(6, 5), (6, 5), (6, 5), (6, 3)]))
            .collect();
        let low: Vec<usize> = d.iter().map(|c| c[3]).collect();
        assert_eq!(
            runs(&low)[..2],
            [(5, w + 1), (1, PROBE_FIRST + 1)],
            "{low:?}"
        );
        assert!(d.iter().all(|c| c[..3] == [5, 5, 5]), "{d:?}");
        let mut g = [Sim::new(1), Sim::new(1), Sim::new(5)];
        let d: Vec<Vec<usize>> = (0..200)
            .map(|_| call(&mut g, &[(2, 0), (2, 0), (6, 3)]))
            .collect();
        assert!(d.iter().all(|c| c[..] == [1, 1, 5]), "{d:?}");
    }

    /// Full-acceptance streams, (R, m) = (6, 5) and (5, 4), keep depth 5 in every call of 2 ..= 8 streams beside any
    /// number of depth-1 streams, also past 32 rows (the model has no block step).
    #[test]
    fn full_acceptance_keeps() {
        for high in [(6, 5), (5, 4)] {
            for b in 2..=8 {
                for low in 0..b {
                    let mut g: Vec<Sim> = (0..b)
                        .map(|i| Sim::new(if i < b - low { 5 } else { 1 }))
                        .collect();
                    let cycles: Vec<(usize, usize)> = (0..b)
                        .map(|i| if i < b - low { high } else { (2, 0) })
                        .collect();
                    for _ in 0..100 {
                        let d = call(&mut g, &cycles);
                        assert!(
                            d[..b - low].iter().all(|&x| x == 5),
                            "{high:?} B {b} low {low}"
                        );
                    }
                }
            }
        }
    }

    /// A low-acceptance stream beside high-acceptance ones drops as it would alone, and they keep depth 5.
    #[test]
    fn low_acceptance_in_a_call_drops() {
        let w = WINDOW as usize;
        let mut g = [Sim::new(5), Sim::new(5), Sim::new(5)];
        let d: Vec<Vec<usize>> = (0..100)
            .map(|_| call(&mut g, &[(6, 5), (2, 0), (6, 5)]))
            .collect();
        let low: Vec<usize> = d.iter().map(|c| c[1]).collect();
        assert_eq!(
            runs(&low)[..2],
            [(5, w + 1), (1, PROBE_FIRST + 1)],
            "{low:?}"
        );
        assert!(d.iter().all(|c| c[0] == 5 && c[2] == 5), "{d:?}");
    }

    /// Batched calls: the same streams' (R, m) give the same depths and states (the two ranks), greedy and sampled.
    #[test]
    fn batch_deterministic() {
        let streams: Vec<Vec<(usize, usize)>> = (0..4).map(|s| lcg(2000, 977 * s)).collect();
        let group = || [Sim::new(5), Sim::sampled(5), Sim::new(3), Sim::sampled(5)];
        let (mut a, mut b) = (group(), group());
        let mut changes = 0;
        for t in 0..2000 {
            let cycles: Vec<(usize, usize)> = streams.iter().map(|s| s[t]).collect();
            let (da, db) = (call(&mut a, &cycles), call(&mut b, &cycles));
            assert_eq!(da, db);
            changes += da.iter().filter(|&&d| d == 1).count();
        }
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.a, y.a);
        }
        assert!(changes > 0);
    }
}
