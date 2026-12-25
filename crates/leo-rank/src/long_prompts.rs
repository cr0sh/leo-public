//! Tests of the serving prices of text prompts past 131,072 tokens ([`crate::serve::DEEP_GROWTH`]): against the measurements
//! they rest on, and against the pricing before them, frozen here. Nothing that one accepted may be refused.

use leo_engine::{DeepStep, Ledger, MemoryGuard, OldPrice, Patience, Prefill, Together, Verdict};
use std::collections::VecDeque;

use crate::serve::{
    CACHE_LADDER, DEEP_END, DEEP_GROWTH, KV_BYTES_PER_TOKEN, PREFILL_BYTES_PER_TOKEN,
    PREFILL_FIXED_BYTES, calibration,
};

const GB: u64 = 1_000_000_000;
const CONTEXT: usize = 1_048_576;
/// The last prompt length the pricing by rows alone covers.
const LINE: usize = 131_072;
/// The replay of a prefix hit.
const WINDOW: usize = 128;
/// One block of 4,096 tokens in a rank's memory tier, and with the quarter that is added.
const PAYLOAD: u64 = 3_645_440;
const BLOCK: u64 = PAYLOAD + PAYLOAD / 4;
const SPILL: u64 = 1 << 30;
/// The default floor and the retained Engram rows; with vision on, its reserve too.
const FLOOR: u64 = 16_480_000_000;
const VISION: u64 = 6_513_265_920;
/// The least memory a rank can have available with all caches empty: 256 GiB less what MLX holds of the 1214 weights.
const MOST: u64 = 274_877_906_944 - 160_000_000_000;

/// One request, or requests at once, in hundredths of a GB: the most the memory fell beyond the cache limit on host-a and host-b,
/// KV included, and the prefix blocks where they were inserted before the peak.
struct Cell {
    limit: usize,
    /// `(cached, new)` tokens of the requests that ran at once.
    requests: &'static [(usize, usize)],
    used: [u64; 2],
}

const fn cell(limit: usize, requests: &'static [(usize, usize)], used: [u64; 2]) -> Cell {
    Cell {
        limit,
        requests,
        used,
    }
}

/// Every valid request past the envelope of 2026-12-25 (docs/ops.md section 8, "Prompts up to 1M tokens"), and the three of
/// 2026-12-24 the first steps rest on. As recorded: the first long prompt of each launch was counted from a start that was too
/// low. The entries stay, because with the KV that is charged on top they cover the corrected growths too ([`CORRECTED`]).
const CELLS: &[Cell] = &[
    cell(3, &[(262_016, 576)], [144, 183]),
    cell(3, &[(262_016, 2_036)], [238, 241]),
    cell(3, &[(161_280, 8_153), (161_280, 8_133)], [508, 517]),
    cell(0, &[(0, 291_382)], [304, 543]),
    cell(0, &[(0, 554_039)], [379, 541]),
    cell(0, &[(553_856, 576)], [207, 207]),
    cell(0, &[(553_856, 581)], [186, 170]),
    cell(0, &[(553_856, 590)], [186, 196]),
    cell(0, &[(540_672, 13_365)], [410, 410]),
    cell(3, &[(552_960, 1_078)], [265, 256]),
    cell(3, &[(548_864, 5_171)], [388, 346]),
    cell(3, &[(552_960, 2_048)], [173, 185]),
    cell(3, &[(487_424, 65_520)], [561, 595]),
    cell(3, &[(401_408, 16_376)], [431, 402]),
    cell(3, &[(401_408, 578)], [168, 165]),
    cell(3, &[(401_408, 2_052)], [197, 149]),
    cell(3, &[(300_032, 16_370)], [468, 497]),
    cell(3, &[(0, 1_046_517)], [695, 606]),
    cell(3, &[(1_046_400, 576)], [220, 264]),
    cell(3, &[(1_046_400, 581)], [247, 249]),
    cell(3, &[(1_032_192, 14_322)], [607, 665]),
    cell(3, &[(1_032_064, 16_380)], [740, 708]),
    cell(3, &[(1_028_096, 16_370), (999_424, 16_360)], [793, 780]),
    cell(3, &[(1_046_400, 591)], [160, 155]),
    cell(3, &[(524_288, 605)], [181, 176]),
    cell(3, &[(1_044_480, 2_036)], [443, 450]),
    cell(3, &[(1_040_384, 6_131)], [728, 779]),
    cell(3, &[(786_432, 600)], [181, 156]),
    cell(3, &[(1_046_400, 586)], [214, 199]),
    cell(3, &[(1_046_400, 596)], [171, 249]),
    cell(3, &[(131_072, 615)], [84, 84]),
    cell(3, &[(1_046_400, 2_050)], [363, 359]),
    cell(3, &[(640_000, 587)], [209, 177]),
    cell(3, &[(640_000, 2_065)], [190, 206]),
    // Its first 540,672 tokens came back from the SSD tier; it is as large as a cold one from there on.
    cell(0, &[(540_672, 505_845)], [682, 724]),
    cell(0, &[(1_046_400, 576)], [270, 269]),
    cell(0, &[(1_046_400, 581)], [217, 227]),
    cell(0, &[(1_028_096, 16_370), (999_424, 16_360)], [759, 755]),
    cell(0, &[(1_032_192, 14_322)], [703, 684]),
    cell(0, &[(1_040_384, 6_131)], [619, 635]),
    cell(0, &[(1_032_064, 16_380)], [459, 546]),
    cell(0, &[(1_046_400, 591)], [199, 214]),
    cell(0, &[(1_044_480, 2_036)], [462, 518]),
    cell(0, &[(1_046_400, 2_047)], [440, 566]),
    cell(0, &[(1_046_400, 586)], [186, 208]),
    cell(3, &[(1_044_480, 600)], [205, 206]),
    cell(3, &[(1_044_480, 604)], [204, 207]),
    cell(3, &[(1_044_480, 607)], [202, 205]),
    cell(3, &[(551_936, 2_048)], [334, 378]),
    cell(3, &[(1_043_456, 2_048)], [435, 379]),
    cell(3, &[(1_042_560, 3_956)], [568, 555]),
    cell(3, &[(544_768, 9_268)], [424, 469]),
    cell(3, &[(1_036_288, 10_227)], [771, 764]),
];

/// More at once: nine near 1M, three of them beside a cold prompt, two, and nine near 262,144 at the 20 GB limit.
const SETS: &[Cell] = &[
    cell(
        3,
        &[
            (1_044_480, 628),
            (1_044_480, 823),
            (1_044_480, 1_018),
            (1_044_480, 1_213),
            (1_044_480, 1_408),
            (1_044_480, 1_603),
            (1_044_480, 1_798),
            (1_044_480, 1_993),
            (1_028_096, 16_373),
        ],
        [2_215, 2_248],
    ),
    cell(
        3,
        &[
            (1_044_480, 656),
            (1_044_480, 1_101),
            (1_044_480, 1_546),
            (0, 140_000),
        ],
        [1_025, 1_012],
    ),
    cell(3, &[(1_044_480, 662), (1_044_480, 2_034)], [650, 637]),
    cell(
        0,
        &[
            (262_144, 617),
            (262_144, 812),
            (262_144, 1_007),
            (262_144, 1_202),
            (262_144, 1_397),
            (262_144, 1_592),
            (262_144, 1_787),
            (262_144, 1_982),
            (245_760, 16_369),
        ],
        [809, 803],
    ),
];

/// The first long prompts of the launches with their starts corrected (estimates, docs/ops.md section 8, "Measured again"), and
/// the largest of a later session that day.
const CORRECTED: &[Cell] = &[
    cell(0, &[(0, 291_382)], [405, 643]),
    cell(0, &[(0, 554_039)], [510, 743]),
    cell(3, &[(0, 1_046_517)], [821, 767]),
    cell(0, &[(540_672, 505_845)], [782, 822]),
    cell(0, &[(983_040, 63_477)], [832, 885]),
    cell(3, &[(0, 1_046_517)], [868, 888]),
    cell(3, &[(1_046_400, 576)], [246, 247]),
    cell(0, &[(1_046_400, 576)], [249, 235]),
    cell(3, &[(1_044_480, 2_036)], [455, 450]),
    cell(0, &[(1_044_480, 2_036)], [477, 410]),
    cell(3, &[(1_028_096, 16_370), (999_424, 16_360)], [810, 795]),
    cell(0, &[(1_028_096, 16_370), (999_424, 16_360)], [817, 709]),
];

/// A request.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Req {
    prompt: usize,
    cached: usize,
    most: u32,
    image: bool,
}

const fn text(prompt: usize, cached: usize, most: u32) -> Req {
    Req {
        prompt,
        cached,
        most,
        image: false,
    }
}

/// What an idle sample says, on the tighter Mac: bytes above the floor.
#[derive(Clone, Copy, Debug)]
struct Sample {
    available: u64,
    steady: u64,
    cache: u64,
    room: u64,
}

impl Sample {
    /// After an admission at `level`: the pages its limit releases are not counted.
    fn at(self, level: usize) -> Self {
        let trimmed = self.cache.saturating_sub(CACHE_LADDER[level]);
        Sample {
            available: self.available.saturating_sub(trimmed),
            steady: self.steady.saturating_sub(trimmed),
            cache: self.cache - trimmed,
            room: self.room,
        }
    }
}

/// What runs, and what of it still prefills.
#[derive(Clone, Debug, Default)]
struct Set {
    held: Vec<Req>,
    filling: Vec<Req>,
    ended: u64,
}

/// A way to price a set: the level it may run at, joining an engine at `level` or, alone, from idle.
trait Pricing {
    fn level(&self, s: &Sample, level: Option<usize>, set: &Set) -> Option<usize>;
}

/// The serving ledger on `s`.
fn ledger(s: &Sample) -> Ledger {
    thread_local! {
        static SERVING: &'static leo_engine::Calibration = calibration(PAYLOAD, SPILL);
    }
    Ledger {
        guard: MemoryGuard {
            available: s.available + FLOOR,
            // The sample's figure counts the floor too; 0 stays none.
            steady: if s.steady == 0 { 0 } else { s.steady + FLOOR },
            floor: FLOOR,
            fixed: PREFILL_FIXED_BYTES,
            per_token: PREFILL_BYTES_PER_TOKEN,
            calibration: Some(SERVING.with(|c| *c)),
            cache: s.cache,
            prefix_free: s.room,
        },
        kv_per_token: KV_BYTES_PER_TOKEN,
        context_tokens: CONTEXT,
    }
}

fn prefill(l: &Ledger, r: &Req) -> Prefill {
    l.prefill(r.prompt, r.most, r.cached, WINDOW, r.image)
}

/// The summed cold rows of a batched pass of `filling`, of the prompts up to `longest`.
fn pass(filling: &[Req], longest: usize) -> Option<usize> {
    let cold = |r: &&Req| !r.image && r.cached == 0 && r.prompt <= longest;
    let cold: Vec<usize> = filling.iter().filter(cold).map(|r| r.prompt).collect();
    (cold.len() > 1).then(|| cold.iter().sum::<usize>().min(4_096))
}

fn together(l: &Ledger, set: &Set) -> Together {
    let each = |f: &dyn Fn(&Req) -> u64| set.held.iter().map(f).sum();
    Together {
        prefills: set.filling.iter().map(|r| prefill(l, r)).collect(),
        pass_rows: pass(&set.filling, LINE),
        reserved: each(&|r| l.reservation(r.prompt, r.most)),
        inserts: each(&|r| l.insert_bound(r.prompt)),
        ended: set.ended,
        running: set.held.len(),
        sums: Prefill::sum(set.held.iter().map(|r| prefill(l, r))),
    }
}

struct Now;

impl Pricing for Now {
    fn level(&self, s: &Sample, level: Option<usize>, set: &Set) -> Option<usize> {
        let l = ledger(s);
        let offers = l.offers(level, &together(&l, set)).into_iter();
        offers.filter(|(_, o)| o.fits()).map(|(i, _)| i).next()
    }
}

/// The pricing of the build before: 3,000 B of KV a token; hits past the line with an own price only to position 266,240, at
/// 16,512 rows at most and at the smallest limit; for every other prompt past it 23 GB and 22,000 B a row at the largest
/// one; and more than two at once only if that fits.
struct Before;

impl Before {
    fn rows(r: &Req) -> usize {
        if r.cached > 0 {
            let cached = r.cached.min(r.prompt - 1);
            r.prompt - 1 - cached + WINDOW.min(cached)
        } else {
            r.prompt
        }
    }

    fn old_rows(r: &Req) -> usize {
        let rows = Self::rows(r);
        if r.prompt > LINE {
            rows.max(LINE + 1)
        } else {
            rows
        }
    }

    fn growth(i: usize, rows: usize) -> Option<u64> {
        let tenths = match rows {
            0..=704 => [12; 4],
            705..=2_048 => [23, 49, 55, 65],
            2_049..=LINE => [45, 49, 55, 65],
            _ => return None,
        };
        Some(tenths[i] * GB / 10)
    }

    /// `r`'s own price past the line.
    fn step(i: usize, r: &Req) -> Option<u64> {
        let hit = r.cached > 0 && !r.image && r.prompt > LINE && r.prompt - 1 <= 266_240;
        match Self::rows(r) {
            0..=704 if hit && i == 3 => Some(24 * GB / 10),
            705..=2_176 if hit && i == 3 => Some(3 * GB),
            2_177..=16_512 if hit && i == 3 => Some(6 * GB),
            _ => None,
        }
    }

    fn fits(s: &Sample, i: usize, set: &Set) -> bool {
        let kv = |r: &Req| 3_000 * (r.prompt + r.most as usize).min(CONTEXT) as u64;
        let kv: u64 = set.held.iter().map(kv).sum();
        let inserts = |r: &Req| r.prompt.div_ceil(4_096) as u64 * BLOCK;
        let inserts: u64 = set.held.iter().map(inserts).sum();
        let blocks = |bytes: u64| bytes.min(s.room + SPILL);
        let rows = set.filling.iter().map(Self::old_rows);
        let most = rows.clone().max().unwrap_or(0);
        let old = PREFILL_FIXED_BYTES + kv + s.room;
        if set.held.len() > 2 && old + 22_000 * most as u64 > s.available {
            return false;
        }
        let pass = pass(&set.filling, usize::MAX);
        let pass = pass.map_or(0, |rows| Self::growth(i, rows).unwrap().max(3 * GB));
        let trimmed = s.cache.saturating_sub(CACHE_LADDER[i]);
        let steps: Option<Vec<u64>> = set
            .filling
            .iter()
            .map(|r| Self::step(i, r).or_else(|| Self::growth(i, Self::old_rows(r))))
            .collect();
        if s.steady > 0
            && set.filling.iter().any(|r| Self::step(i, r).is_some())
            && let Some(steps) = steps
        {
            let growth = steps.into_iter().fold(pass, u64::max);
            let need = CACHE_LADDER[i] + growth + kv + blocks(inserts + set.ended);
            if need <= s.steady.min(s.available).saturating_sub(trimmed) {
                return true;
            }
        }
        let slope = |r| Self::growth(i, r).unwrap_or(22_000 * r as u64);
        let growth = rows.map(slope).fold(pass, u64::max);
        let need = if most <= LINE {
            CACHE_LADDER[i] + growth + kv + blocks(inserts)
        } else if i == 0 {
            old + growth
        } else {
            return false;
        };
        need <= s.available.saturating_sub(trimmed)
    }
}

impl Pricing for Before {
    fn level(&self, s: &Sample, level: Option<usize>, set: &Set) -> Option<usize> {
        let levels = level.map_or(0..4, |i| i..i + 1);
        levels.into_iter().find(|&i| Self::fits(s, i, set))
    }
}

fn alone(r: Req) -> Set {
    Set {
        held: vec![r],
        filling: vec![r],
        ended: 0,
    }
}

/// Random samples and requests, with many at the bounds of the prices.
struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.from(0, n as u64) as usize
    }

    /// At least `low` and less than `high`: splitmix64.
    fn from(&mut self, low: u64, high: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        low + (z ^ (z >> 31)) % (high - low)
    }

    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len())]
    }

    fn sample(&mut self, gb: u64) -> Sample {
        let available = self.from(5 * GB, gb * GB);
        let less = self.pick(&[0, 2, 5, 12, 80]) * GB;
        let cache = self.from(0, 20 * GB);
        let room = self.from(0, 1 << 32);
        Sample {
            available,
            steady: available.saturating_sub(less),
            cache: self.pick(&[0, 4 * GB, 20 * GB, cache]),
            room: self.pick(&[0, room, 4_294_967_296]),
        }
    }

    fn prompt(&mut self) -> usize {
        let edge = self.pick(&[704, 2_048, LINE, DEEP_END + 1, 552_961, CONTEXT]);
        match self.below(8) {
            0 => 1 + self.below(4_096),
            1 | 2 => 1 + self.below(LINE),
            3 => (edge + self.below(5)).saturating_sub(2),
            4 => LINE + self.below(DEEP_END - LINE),
            _ => LINE + self.below(CONTEXT - LINE + 1),
        }
    }

    /// New tokens of a hit, at most `end`.
    fn new_tokens(&mut self, end: usize) -> usize {
        let edge = self.pick(&[576, 2_048, 16_384, LINE]);
        let new = match self.below(4) {
            0 => (edge + self.below(5)).saturating_sub(2),
            1 => self.below(2_100),
            2 => self.below(70_000),
            _ => self.below(end + 1),
        };
        new.min(end)
    }

    fn request(&mut self) -> Req {
        let prompt = self.prompt();
        let cached = if self.below(3) == 0 {
            0
        } else {
            prompt - 1 - self.new_tokens(prompt - 1)
        };
        // Some could pass the context.
        let any = self.below(CONTEXT);
        Req {
            prompt,
            cached,
            most: self.pick(&[0, 16, 4_096, 32_000, any]) as u32,
            image: self.below(12) == 0,
        }
    }
}

/// The entries are the rule applied to the largest growth recorded among the cells they cover, on either Mac, and the sum of the
/// prices covers every cell and every set, also with the starts corrected.
#[test]
fn every_entry_is_the_rule_on_the_cells_it_covers() {
    let l = ledger(&Sample {
        available: 0,
        steady: 0,
        cache: 0,
        room: 0,
    });
    for DeepStep { rows, end, growth } in DEEP_GROWTH {
        for (limit, entry) in growth.iter().enumerate() {
            let covers = |c: &&Cell| {
                let covered = |&(cached, new): &(usize, usize)| {
                    let replay = if cached > 0 { WINDOW } else { 0 };
                    new + replay <= *rows && cached + new <= *end
                };
                c.limit == limit && c.requests.iter().all(covered)
            };
            // To 266,240 the steps of 2026-12-24 cover the same requests for less.
            let own = |c: &&Cell| *end == DEEP_END || c.requests[0].0 + c.requests[0].1 > DEEP_END;
            let used = CELLS.iter().filter(covers).filter(own);
            let most = used.flat_map(|c| c.used).max();
            // max(1.15 g, g + 0.5 GB), rounded up to 0.1 GB; g in hundredths.
            let rule = most.map(|g| (115 * g).max(100 * g + 5_000).div_ceil(1_000) * GB / 10);
            // To 266,240 only the smallest limit has steps of its own; the far ones hold there as well.
            assert_eq!(*entry, rule, "{rows} rows to {end} at limit {limit}");
        }
    }
    let mut least = [u64::MAX; 3];
    for (kind, cells) in [CELLS, SETS, CORRECTED].into_iter().enumerate() {
        for c in cells {
            let request = |&(cached, new): &(usize, usize)| text(cached + new + 1, cached, 16);
            let held: Vec<Req> = c.requests.iter().map(request).collect();
            // The last one still prefills.
            let filling = held[held.len() - 1..].to_vec();
            let set = Set {
                held,
                filling,
                ended: 0,
            };
            let need = l.deep_need_at(c.limit, &together(&l, &set), false).unwrap();
            // Without the blocks.
            let beyond = need.prefill + need.kv;
            let used = c.used[0].max(c.used[1]) * GB / 100;
            assert!(beyond > used, "{:?}: {beyond} for {used}", c.requests);
            least[kind] = least[kind].min(beyond - used);
        }
    }
    assert!(
        least[0] > 13 * GB / 10 && least[1] > 38 * GB / 10 && least[2] > 6 * GB / 10,
        "{least:?}"
    );
}

/// Any request alone and any set at any limit that the pricing before accepted.
#[test]
#[allow(clippy::print_stdout)] // the counts
fn what_was_accepted_is_accepted_at_once_or_beside_the_same_requests() {
    let mut random = Random(1);
    let (mut lone, mut lone_more, mut sets, mut sets_more) = (0, 0, 0, 0);
    for _ in 0..150_000 {
        let s = random.sample(70);
        let r = random.request();
        let (before, now) = (
            Before.level(&s, None, &alone(r)),
            Now.level(&s, None, &alone(r)),
        );
        assert!(before.is_none() || now.is_some(), "{s:?} {r:?}");
        // Up to the line nothing changed. Past it a hit or an image starts at the same limit, or at a larger one for the lower KV.
        if r.prompt <= LINE {
            assert_eq!(before, now, "{s:?} {r:?}");
        } else if before.is_some() && (r.cached > 0 || r.image) {
            assert!(now <= before, "{s:?} {r:?}");
        }
        lone += u32::from(before.is_some());
        lone_more += u32::from(before.is_none() && now.is_some());

        let n = 1 + random.below(11);
        let short = random.below(4) == 0;
        let request = |_| loop {
            let r = random.request();
            if !short || r.prompt <= LINE {
                break r;
            }
        };
        let held: Vec<Req> = (0..n).map(request).collect();
        let set = Set {
            filling: held[random.below(n)..].iter().take(4).copied().collect(),
            held,
            ended: random.pick(&[0, 0, GB, 6 * GB]),
        };
        let level = random.pick(&[0, 0, 1, 2, 3, 3]);
        let s = random.sample(100).at(level);
        let (before, now) = (
            Before.level(&s, Some(level), &set),
            Now.level(&s, Some(level), &set),
        );
        assert!(before.is_none() || now.is_some(), "{level} {s:?} {set:?}");
        // Without a prompt past the line nothing changed.
        if short {
            assert_eq!(before, now, "{level} {s:?} {set:?}");
        }
        sets += u32::from(before.is_some());
        sets_more += u32::from(before.is_none() && now.is_some());
    }
    println!("alone {lone} and {lone_more} more; sets {sets} and {sets_more} more");
    assert!(lone > 50_000 && lone_more > 5_000 && sets > 10_000 && sets_more > 1_000);
}

/// What became of a request when it arrived.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Outcome {
    Runs,
    /// Accepted; it starts later.
    Queued,
    Refused,
}

/// An engine that prices by `pricing`, from an idle `sample` on. `frozen`: as the build before, it judges whether a request fits
/// alone on the sample after a lowered limit took its credit, and ends one that no longer fits after its restore.
struct Engine<P> {
    pricing: P,
    frozen: bool,
    sample: Sample,
    now: Sample,
    level: usize,
    held: Vec<(usize, Req)>,
    filling: Vec<usize>,
    ended: u64,
}

impl<P: Pricing> Engine<P> {
    fn new(pricing: P, frozen: bool, sample: Sample) -> Self {
        Engine {
            pricing,
            frozen,
            sample,
            now: sample,
            level: 0,
            held: Vec::new(),
            filling: Vec::new(),
            ended: 0,
        }
    }

    fn set(&self) -> Set {
        let filling = |(id, r): &(usize, Req)| self.filling.contains(id).then_some(*r);
        Set {
            held: self.held.iter().map(|&(_, r)| r).collect(),
            filling: self.held.iter().filter_map(filling).collect(),
            ended: self.ended,
        }
    }

    fn arrive(&mut self, id: usize, r: Req) -> Outcome {
        if self.held.is_empty() {
            // An idle engine has a new sample.
            (self.now, self.ended) = (self.sample, 0);
            let Some(level) = self.pricing.level(&self.now, None, &alone(r)) else {
                return Outcome::Refused;
            };
            (self.level, self.now) = (level, self.now.at(level));
        } else {
            let mut set = self.set();
            set.held.push(r);
            set.filling.push(r);
            if self
                .pricing
                .level(&self.now, Some(self.level), &set)
                .is_none()
            {
                let judged = if self.frozen { &self.now } else { &self.sample };
                return match self.pricing.level(judged, None, &alone(r)) {
                    Some(_) => Outcome::Queued,
                    None => Outcome::Refused,
                };
            }
        }
        self.held.push((id, r));
        self.filling.push(id);
        Outcome::Runs
    }

    /// The hit of a request came back as `cached` tokens. None: it does not run.
    fn restored(&mut self, id: usize, cached: usize) -> Option<Outcome> {
        let at = self.held.iter().position(|h| h.0 == id)?;
        self.held[at].1.cached = cached;
        let r = alone(self.held[at].1);
        let beside = self.pricing.level(&self.now, Some(self.level), &self.set());
        if beside.is_some() {
            return Some(Outcome::Runs);
        }
        self.end(id);
        let fits = self.pricing.level(&self.sample, None, &r).is_some();
        Some(if !self.frozen && fits {
            Outcome::Queued
        } else {
            Outcome::Refused
        })
    }

    fn end(&mut self, id: usize) {
        self.filling.retain(|&f| f != id);
        if let Some(at) = self.held.iter().position(|h| h.0 == id) {
            self.ended += self.held.remove(at).1.prompt.div_ceil(4_096) as u64 * BLOCK;
        }
    }
}

/// Requests that arrive one after the other, restore less than planned, end their prefill and end, on both pricings. The limits
/// they run under and what runs beside them differ from the first long prompt on. Nothing that ran or was accepted before is
/// refused, and no request ends for a shorter restore that did not before, whether it restores at once or (`late`) after others
/// arrived and ended.
#[test]
fn no_sequence_of_requests_ends_in_a_new_refusal() {
    for late in [false, true] {
        sequences(late, 60_000);
    }
}

#[allow(clippy::print_stdout)] // the counts
fn sequences(late: bool, n: usize) {
    use Outcome::*;
    let mut random = Random(2);
    // By what became of it before and now: on arrival, and after the restore of what ran on both.
    let (mut counts, mut shorter) = ([[0u32; 3]; 3], [[0u32; 3]; 3]);
    for _ in 0..n {
        let s = random.sample(70);
        let mut before = Engine::new(Before, true, s);
        let mut now = Engine::new(Now, false, s);
        let mut told = Vec::new();
        // The hits whose restore is still to come, and the tokens it brings back.
        let mut planned: VecDeque<(usize, usize)> = VecDeque::new();
        for id in 0..6 {
            let r = random.request();
            let arrived = (before.arrive(id, r), now.arrive(id, r));
            told.push((r, arrived));
            counts[arrived.0 as usize][arrived.1 as usize] += 1;
            assert!(
                arrived.0 == Refused || arrived.1 != Refused,
                "{s:?} {told:?}"
            );
            if r.cached > 0 && random.below(3) == 0 {
                planned.push_back((id, random.below(r.cached)));
            }
            while !(planned.is_empty() || late && random.below(2) == 0) {
                let (id, cached) = planned.pop_front().unwrap();
                let back = (before.restored(id, cached), now.restored(id, cached));
                if let (Some(before), Some(now)) = back {
                    shorter[before as usize][now as usize] += 1;
                }
                let shrunk = Req {
                    cached,
                    ..told[id].0
                };
                let lost = back.1 == Some(Refused)
                    && (back.0 == Some(Runs) || Before.level(&s, None, &alone(shrunk)).is_some());
                assert!(!lost, "{s:?} {told:?}: {id} to {cached}");
            }
            if random.below(3) > 0 {
                // Prompts are read in order: none after one that is still to be restored.
                let next = planned.front().map_or(usize::MAX, |p| p.0);
                before.filling.retain(|&id| id >= next);
                now.filling.retain(|&id| id >= next);
            }
            if random.below(4) == 0 {
                let id = random.below(id + 1);
                planned.retain(|p| p.0 != id);
                before.end(id);
                now.end(id);
            }
        }
    }
    println!(
        "late {late}: runs, queued, refused, before (rows) and now: {counts:?}; after a shorter restore: {shorter:?}"
    );
    let share = |of: [u32; 3], n: u32| f64::from(n) / f64::from(of.iter().sum::<u32>());
    // What ran beside others at once and waits now, and what was refused and is not.
    assert!(share(counts[0], counts[0][1]) < 0.02, "{counts:?}");
    assert!(
        share(counts[2], counts[2][0] + counts[2][1]) > 0.2,
        "{counts:?}"
    );
}

const fn sample(available: u64, cache: u64, room: u64) -> Sample {
    Sample {
        available,
        steady: available,
        cache,
        room,
    }
}

/// Cases found while these prices were designed, each of which one version of them lost.
#[test]
fn the_cases_that_other_rules_would_lose() {
    use Outcome::*;
    let half = GB / 2;
    // Hits that start by the old pricing at the largest limit, and come back shorter: at a smaller limit, or by a step at the
    // largest one, they would have started where they then do not fit.
    let shorter = [
        (
            sample(30 * GB, 20 * GB, 0),
            text(1_048_321, 1_048_192, 16),
            1_040_384,
        ),
        (
            sample(30 * GB + half, 20 * GB, 0),
            text(728_643, 726_656, 32_000),
            661_120,
        ),
        // A long output does not make a prompt up to the line start at a larger limit than before.
        (
            sample(25 * GB, 0, 2_879_618_386),
            text(LINE, 130_253, 870_078),
            26_128,
        ),
    ];
    for (s, r, cached) in shorter {
        let mut before = Engine::new(Before, true, s);
        let mut now = Engine::new(Now, false, s);
        assert_eq!(
            (before.arrive(0, r), now.arrive(0, r)),
            (Runs, Runs),
            "{r:?}"
        );
        assert_eq!(before.level, now.level, "{r:?}");
        let back = (before.restored(0, cached), now.restored(0, cached));
        assert_eq!(back, (Some(Runs), Some(Runs)), "{r:?}");
    }
    // A cold prompt runs at 4 GB now. A hit that joined it and comes back shorter waits for it to end.
    let s = sample(30 * GB, 19 * GB, 0);
    let (cold, hit) = (text(140_001, 0, 16), text(1_048_000, 1_046_016, 16));
    let mut before = Engine::new(Before, true, s);
    let mut now = Engine::new(Now, false, s);
    assert_eq!((before.arrive(0, cold), now.arrive(0, cold)), (Runs, Runs));
    assert_eq!((before.level, now.level), (0, 3));
    assert_eq!((before.arrive(1, hit), now.arrive(1, hit)), (Runs, Runs));
    let back = (before.restored(1, 1_032_192), now.restored(1, 1_032_192));
    assert_eq!(back, (Some(Runs), Some(Queued)));
    now.end(0);
    let hit = text(1_048_000, 1_032_192, 16);
    assert_eq!(now.arrive(1, hit), Runs);
    // An image prompt of 200,000 tokens has no price at 4 GB. It waits for the cold prompt of 1M there, though not even
    // alone would it fit in what the lowered limit leaves of the sample.
    let s = sample(34 * GB, 20 * GB, 4 * GB);
    let image = Req {
        image: true,
        ..text(200_001, 196_096, 4_096)
    };
    for (frozen, outcome) in [(false, Queued), (true, Refused)] {
        let mut now = Engine::new(Now, frozen, s);
        assert_eq!(now.arrive(0, text(1_040_001, 0, 4_096)), Runs);
        assert_eq!((now.level, now.arrive(1, image)), (3, outcome));
    }
}

/// A cold prompt of the whole context on a server with a full 20 GB cache: a trim to 4 GB is what it needs, and all it needs.
#[test]
fn a_full_cache_is_trimmed_for_a_cold_prompt_of_the_whole_context() {
    let (prompt, most) = (1_047_576, 1_000);
    let need = 4 * GB + 9_200_000_000 + 160_000_000 + 2_300 * CONTEXT as u64 + SPILL;
    let patience = Patience {
        wait: std::time::Duration::from_secs(60),
        most: MOST,
    };
    let judge = |s: &Sample| {
        let l = ledger(s);
        let p = l.prefill(prompt, most, 0, WINDOW, false);
        let verdict = l.judge(prompt, most, p, patience, std::time::Duration::ZERO);
        (verdict, l.trim_level(prompt, most, p))
    };
    // The tier is full, so the blocks are what its writer may hold.
    for (available, trim) in [
        (need, Some(3)),
        (need - 1, None),
        (need + 16 * GB - 1, Some(3)),
    ] {
        let (verdict, level) = judge(&sample(available, 20 * GB, 0));
        assert!(
            matches!(verdict, Verdict::Wait(_)),
            "{available}: {verdict:?}"
        );
        assert_eq!(level, trim, "{available}");
    }
    // The pages are back.
    assert_eq!(judge(&sample(need, 4 * GB, 0)).0, Verdict::Fits(3));
    // With the pages still counted as cache it fits from 16 GB more.
    assert_eq!(
        judge(&sample(need + 16 * GB, 20 * GB, 0)).0,
        Verdict::Fits(3)
    );
}

/// Any text request up to the context fits in a Mac's memory with everything else gone, images on too: it waits, and is never
/// told that it cannot fit.
#[test]
fn no_text_request_up_to_the_context_is_too_large_for_the_macs() {
    let patience = Patience {
        wait: std::time::Duration::from_secs(60),
        most: MOST,
    };
    for floor in [FLOOR, FLOOR + VISION] {
        for r in [
            text(1_048_575, 0, 1),
            text(CONTEXT, 0, 0),
            text(552_962, 0, 4_096),
            text(1_048_000, 1_047_424, 16),
            text(LINE, 0, 917_504),
        ] {
            let mut l = ledger(&sample(0, 0, 1 << 32));
            l.guard.floor = floor;
            let p = prefill(&l, &r);
            let verdict = l.judge(r.prompt, r.most, p, patience, std::time::Duration::ZERO);
            assert!(matches!(verdict, Verdict::Wait(_)), "{r:?}: {verdict:?}");
        }
    }
}

/// Without a steady figure, or with one that is too low because little file cache is inactive, a hit has the price of its
/// prompt cold, on the counted bytes.
#[test]
fn a_hit_runs_wherever_the_same_prompt_runs_cold() {
    use crate::steady::tests::of;
    let hit = text(1_040_001, 1_039_488, 4_096);
    // 35 GB free, 5 GB of file cache on the inactive queue and 60 on the active one, 10 GB of process pages: no figure.
    let (counted, steady) = of([35.0, 5.0, 65.0, 10.0], 16 * GB);
    assert_eq!(steady, 0);
    let none = Sample {
        steady,
        ..sample(counted - FLOOR, 0, 1 << 32)
    };
    // 30 GB free, 17 on the inactive queue, none on the active one: 31 above the floor by the count, 7 by the figure.
    let little = Sample {
        steady: 7 * GB,
        ..sample(24 * GB, 0, 1 << 32)
    };
    for s in [none, little] {
        assert_eq!(Before.level(&s, None, &alone(hit)), None);
        assert_eq!(Now.level(&s, None, &alone(hit)), Some(3));
        let l = ledger(&s);
        let offers = l.offers(None, &together(&l, &alone(hit)));
        let offer = offers.iter().find(|(_, o)| o.fits()).unwrap().1;
        assert_eq!((offer.steady, offer.need.prefill), (false, 9_200_000_000));
    }
    let mut random = Random(3);
    let (mut cold, mut only) = (0, 0);
    for _ in 0..100_000 {
        let s = random.sample(60);
        let r = Req {
            image: false,
            ..random.request()
        };
        if r.cached == 0 || r.prompt <= LINE {
            continue;
        }
        let as_cold = Now.level(&s, None, &alone(Req { cached: 0, ..r }));
        let as_hit = Now.level(&s, None, &alone(r));
        assert!(as_cold.is_none() || as_hit.is_some(), "{s:?} {r:?}");
        cold += u32::from(as_cold.is_some());
        only += u32::from(as_hit.is_some() && as_cold.is_none());
    }
    assert!(cold > 20_000 && only > 1_000, "{cold} {only}");
}

/// Nine at once by the sum of their prices, at the smallest and at the largest limit, to the byte. The tenth also has to fit the
/// old pricing.
#[test]
fn nine_near_the_context_add_up_and_a_tenth_does_not() {
    let hit = text(1_046_529, 1_044_480, 256);
    let kv = 160_000_000 + 2_300 * 1_046_785;
    let room = 1 << 32;
    let blocks = |n: u64| (n * 256 * BLOCK).min(room + SPILL);
    for (level, limit, growth) in [(0, 20 * GB, 66), (3, 4 * GB, 52)] {
        let sum = |n: u64| limit + growth * GB / 10 + n * kv + blocks(n);
        let old = |n: u64| 23 * GB + 22_000 * (LINE as u64 + 1) + n * kv + room;
        let set = |n: usize, filling: usize| Set {
            held: vec![hit; n],
            filling: vec![hit; filling],
            ended: 0,
        };
        let fits = |available, set: &Set| {
            let s = sample(available, limit, room);
            Now.level(&s, Some(level), set).is_some()
        };
        for n in 1..=10 {
            // The old pricing is a price of its own at the largest limit only.
            let need = match (n, level) {
                (10, _) => old(n),
                (_, 0) => sum(n).min(old(n)),
                _ => sum(n),
            };
            let set = set(n as usize, 1);
            assert!(fits(need, &set) && !fits(need - 1, &set), "{n} at {level}");
        }
        // The old pricing never fits below what this set needs at the smallest limit. A short prompt beside eight that decode
        // counts at least 3 GB there, not the 1.2 of its 600 rows.
        if level == 0 {
            continue;
        }
        let mut beside = set(8, 0);
        beside.held.push(text(600, 0, 256));
        beside.filling.push(text(600, 0, 256));
        let need = limit + 3 * GB + 8 * kv + 3_000 * 856 + room + SPILL;
        assert!(need < old(8));
        assert!(fits(need, &beside) && !fits(need - 1, &beside));
    }
}

/// The reservation covers the KV that was measured while one request decoded, from 118,000 tokens on: `(tokens, held in
/// hundredths of a GB)`. Below, it can miss up to 0.14 GB, as before.
#[test]
fn a_long_sequence_never_held_more_than_it_reserves() {
    let l = ledger(&sample(0, 0, 0));
    for (tokens, held) in [
        (131_703, 27),
        (291_399, 56),
        (316_419, 68),
        (417_801, 90),
        (554_056, 105),
        (787_048, 123),
        (1_046_534, 199),
        (1_048_461, 205),
    ] {
        let reserved = l.reservation(tokens, 0);
        assert!(reserved > held * GB / 100, "{tokens}: {reserved}");
        assert!(reserved < 3 * 1_000 * tokens as u64 + 1, "{tokens}");
    }
    for (tokens, held) in [(16_400, 17), (9_017, 6), (17_021, 6)] {
        let reserved = l.reservation(tokens, 0);
        assert!(reserved + 140_000_000 > held * GB / 100, "{tokens}");
    }
}

/// The header and the refusal text name the longest cold prompt that is accepted, to the token, and never less than before.
#[test]
fn the_cold_limit_is_exact_and_ends_at_the_context() {
    let mut random = Random(4);
    let (mut whole, mut between) = (0, 0);
    for _ in 0..4_000 {
        let mut s = random.sample(50);
        s.available -= random.from(0, 5 * GB);
        let l = ledger(&s);
        let limit = l.max_prompt();
        let fits = |pricing: &dyn Pricing, prompt| {
            pricing
                .level(&s, None, &alone(text(prompt, 0, 0)))
                .is_some()
        };
        assert!(limit == 0 || fits(&Now, limit), "{s:?} {limit}");
        assert!(limit <= CONTEXT);
        assert!(limit == CONTEXT || !fits(&Now, limit + 1), "{s:?} {limit}");
        assert!(
            !fits(&Before, limit + 1) || limit == CONTEXT,
            "{s:?} {limit}"
        );
        for _ in 0..4 {
            let prompt = 1 + random.below(CONTEXT);
            assert_eq!(fits(&Now, prompt), prompt <= limit, "{s:?} {prompt}");
        }
        whole += u32::from(limit == CONTEXT);
        between += u32::from(limit > LINE && limit < CONTEXT);
    }
    assert!(whole > 100 && between > 100, "{whole} {between}");
}

/// What a client reads: a cold long prompt has a measured price, and what has none says so.
#[test]
fn a_refused_long_prompt_reads_its_measured_price() {
    let refused = |available, r: Req| {
        let l = ledger(&sample(available, 0, 0));
        let p = prefill(&l, &r);
        let zero = std::time::Duration::ZERO;
        match l.judge(r.prompt, r.most, p, Patience::default(), zero) {
            Verdict::Refuse(r) => r,
            verdict => panic!("{verdict:?}"),
        }
    };
    let cold = refused(16 * GB, text(1_040_001, 0, 4_096));
    assert_eq!(
        cold.to_string(),
        "the prompt of 1040001 tokens is refused: it computes 1040001 rows and needs about 16.8 GB of memory (4.0 buffer \
         cache, 9.2 prefill, 2.6 KV, 1.1 prefix blocks); 16.0 GB can be used while keeping the free-memory floor, 0.9 GB too \
         little; for a cold request without output, the longest accepted prompt is 773376 tokens; retry later if memory \
         frees, or shorten the request"
    );
    // The hit's own price is the closest: less growth, and here all of the memory is steady.
    let hit = refused(10 * GB, text(1_040_001, 1_039_488, 4_096)).to_string();
    assert!(
        hit.contains("(4.0 buffer cache, 3.2 prefill, 2.6 KV, 1.1 prefix blocks)")
            && hit.contains("of steadily available memory"),
        "{hit}"
    );
    // Only the output is too much, also where it could pass the context.
    let most = refused(17 * GB, text(900_001, 0, 200_000));
    assert_eq!((most.completion, most.max_tokens), (Some(200_000), 148_575));
    // Images, prompts longer than the context and outputs that could pass it have only the old price.
    let unmeasured = |r: Req| refused(16 * GB, r).old_price == Some(OldPrice::Unmeasured);
    let image = Req {
        image: true,
        ..text(200_001, 196_096, 16)
    };
    assert!(unmeasured(image));
    assert!(unmeasured(text(CONTEXT + 1, 0, 0)));
    assert!(!unmeasured(text(CONTEXT, 0, 0)));
}

/// The memory a request needs available on each Mac at the default floor, with an empty cache and an empty prefix tier: the table
/// of docs/ops.md section 8, "Prompts up to 1M tokens".
#[test]
#[allow(clippy::print_stdout)] // the table
fn what_must_be_available_for_prompts_of_a_million_tokens() {
    let least = |set: &dyn Fn(&Sample) -> bool| {
        let (mut low, mut high) = (0, 100 * GB);
        while high - low > 1_000_000 {
            let mid = (low + high) / 2;
            if set(&sample(mid, 0, 1 << 32)) {
                high = mid;
            } else {
                low = mid;
            }
        }
        (high + FLOOR) as f64 / 1e9
    };
    let hit = |new: usize| text(1_047_577, 1_047_576 - new, 999);
    let lone = |p: &dyn Pricing, r: Req| least(&|s| p.level(s, None, &alone(r)).is_some());
    let eight = |p: &dyn Pricing, r: Req, level: usize| {
        let set = Set {
            held: vec![r; 8],
            filling: vec![r],
            ended: 0,
        };
        least(&|s| p.level(s, Some(level), &set).is_some())
    };
    let mut table = Vec::new();
    for (name, r) in [
        ("cold", text(1_047_577, 0, 999)),
        ("576 new", hit(576)),
        ("2,048 new", hit(2_048)),
        ("16,384 new", hit(16_384)),
    ] {
        let row = [
            lone(&Before, r),
            lone(&Now, r),
            eight(&Before, r, 0),
            eight(&Now, r, 3),
            eight(&Now, r, 0),
        ];
        println!(
            "{name}: {row:.1?} and {:.1} with images on",
            VISION as f64 / 1e9
        );
        table.push(row.map(|gb| (gb * 10.0).round() as u32));
    }
    // One before and now; eight at once before, now at the 4 GB limit, and now at 20 GB. In tenths of a GB.
    assert_eq!(
        table,
        [
            [700, 334, 920, 556, 712],
            [498, 274, 718, 496, 656],
            [498, 294, 718, 516, 672],
            [498, 334, 718, 556, 672]
        ]
    );
}
