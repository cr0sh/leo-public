//! Pure rank-0 work selection (docs/design.md section 4, "Several requests in flight").
//! The engine handles admission and applies the selected work; rank 1 follows the ticks.
//! The input set is in admission order without this tick's cancels. The priority lanes have separate cursors,
//! and one work unit's member order is also its model call's row order.

use crate::control::Work;

/// The most chunks one prefill slice spans: when its sequence runs alone.
pub const SOLO_SLICE_CHUNKS: usize = 4;

/// The longest prompt that takes part in a batched pass, in tokens. The scratch of a short last chunk grows with its
/// position (up to 2.15 GB at 1M), a pass holds several at once, and none with such a tail was measured
/// (docs/ops.md section 8, "Prompts up to 1M tokens").
pub(crate) const BATCH_PROMPT: usize = 131_072;

/// The grouping of decoding and prefilling sequences.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Batching {
    /// The most sequences one plain group holds ([`crate::StepModel::max_batch`]); 1: no plain groups.
    pub max: usize,
    /// The DSpark (or not started) sequences from which on the DSpark ones share batched cycles (leo.toml's
    /// `[serve] dspark_batch_from`).
    pub spec_from: usize,
    /// The most sequences one speculative group holds ([`crate::StepModel::max_spec_batch`]); 1: no such groups.
    pub spec_max: usize,
    /// The fewest eligible tails that share a pass (leo.toml's `[serve] prefill_batch_from`).
    pub prefill_from: usize,
    /// The most parts in a pass ([`crate::StepModel::max_prefill_batch`]); 1: no batched prefills.
    pub prefill_max: usize,
    /// The most total rows in a pass (leo.toml's `[serve] prefill_batch_rows`).
    pub prefill_rows: usize,
    /// The tick runs under a power target: prefill chunks rest between each other.
    pub paced: bool,
}

/// A running sequence as the policy sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct View {
    /// Its admission ordinal (increasing over the engine's life).
    pub ord: u64,
    pub id: u64,
    pub image: bool,
    /// While its context is not all in its cache.
    pub prefill: Option<Fill>,
    /// Past its prefill and decoding plainly (it has run a plain step).
    pub plain: bool,
    /// Its request's priority is negative (the priority lane).
    pub urgent: bool,
}

/// A prefilling sequence's progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fill {
    pub image: bool,
    /// Whether its cache exists (its first tick ran).
    pub started: bool,
    /// Its prefix-cache plan, in tokens.
    pub plan: u32,
    /// Context tokens in its cache (0 before the first tick).
    pub have: usize,
    /// Its context's length (the prompt without its last token).
    pub ctx: usize,
    /// The hit its slices count their chunks from ([`crate::StepModel::hit_origin`]); None: the grid, and before the
    /// restore.
    pub origin: Option<u32>,
}

/// The tokens of the next prefill slice of `f`, on the `chunk` grid or a whole number of chunks past `f.origin` (where
/// `f.have` always is); `alone`: no other sequence is in the set; `paced`: [`Batching::paced`].
pub(crate) fn slice(f: &Fill, chunk: usize, alone: bool, paced: bool) -> u32 {
    if !f.started && f.plan > 0 {
        return 0;
    }
    // An image request's slices are one chunk each: every slice carries its rows (`StepModel::prefill_image`).
    let chunks = if !alone || f.image {
        1
    } else if !paced && five_after_hit(f, chunk) {
        SOLO_SLICE_CHUNKS - 1
    } else {
        SOLO_SLICE_CHUNKS
    };
    let grid = if f.origin.is_some() {
        f.have
    } else {
        f.have / chunk * chunk
    };
    let end = grid.saturating_add(chunks * chunk).min(f.ctx);
    (end - f.have) as u32
}

/// Whether `f` stands at a prefix hit off the grid with one grid piece more left than a slice takes. The model
/// overlaps the chunks of one slice, so the last piece would run without a partner: slices of 3 + 2 pieces give it
/// one. A last piece under a quarter chunk is too short to be a partner.
///
/// Without an origin, slices end on the grid or at the context's end, so `have` is off the grid only at the hit the
/// ranks agreed on, before the first slice; a cold prompt or a hit on the grid never matches. Chunks counted from an
/// origin are whole but the last, and are never cut 3 + 2.
fn five_after_hit(f: &Fill, chunk: usize) -> bool {
    let pieces = f.ctx.div_ceil(chunk) - f.have / chunk;
    let last = f.ctx - f.ctx.saturating_sub(1) / chunk * chunk;
    f.origin.is_none()
        && !f.have.is_multiple_of(chunk)
        && pieces == SOLO_SLICE_CHUNKS + 1
        && last >= chunk / 4
}

/// Whether a sequence with a `plan` and a prompt of `prompt` tokens may share a batched prefill pass: text with no prefix
/// restore planned, at most [`BATCH_PROMPT`] long.
pub(crate) fn batchable(image: bool, plan: u32, prompt: usize) -> bool {
    !image && plan == 0 && prompt <= BATCH_PROMPT
}

/// Rows of a whole, grid-aligned tail that may share a pass.
pub(crate) fn batch_rows(f: &Fill, chunk: usize) -> Option<usize> {
    let rows = f.ctx.checked_sub(f.have)?;
    let whole = f.have.is_multiple_of(chunk) && (1..chunk).contains(&rows);
    // The context is the prompt without its last token.
    (batchable(f.image, f.plan, f.ctx + 1) && whole).then_some(rows)
}

fn prefill_unit(set: &[View], chunk: usize, b: Batching) -> Option<(u64, Work)> {
    let mut prefilling = set.iter().filter_map(|v| Some((v, v.prefill.as_ref()?)));
    let (head, f) = prefilling.next()?;
    let min = b.prefill_from.max(2);
    if b.prefill_max >= min && set.len() >= min {
        let budget = b.prefill_rows.min(chunk);
        if let Some(rows) = batch_rows(f, chunk).filter(|&rows| rows <= budget) {
            let mut left = budget - rows;
            let mut ids = vec![head.id];
            for (v, rows) in prefilling.filter_map(|(v, f)| Some((v, batch_rows(f, chunk)?))) {
                if ids.len() == b.prefill_max || rows > left {
                    break;
                }
                ids.push(v.id);
                left -= rows;
            }
            if ids.len() >= min {
                return Some((head.ord, Work::PrefillBatch { ids }));
            }
        }
    }
    Some((
        head.ord,
        Work::Prefill {
            id: head.id,
            tokens: slice(f, chunk, set.len() == 1, b.paced),
            origin: f.origin,
        },
    ))
}
/// The next tick's work over `set` (in admission order, without the sequences this tick cancels) and the key of
/// the unit it picked; `last` is the key picked last. Idle for an empty set.
pub(crate) fn next_work(
    set: &[View],
    last: Option<u64>,
    chunk: usize,
    batching: Batching,
) -> (Work, Option<u64>) {
    let decoding: Vec<&View> = set.iter().filter(|v| v.prefill.is_none()).collect();
    let speculative = decoding.iter().filter(|v| !v.image && !v.plain).count();
    let spec_batched = batching.spec_max >= 2 && speculative >= batching.spec_from.max(2);
    let mut units: Vec<(u64, Work)> = Vec::new();
    units.extend(prefill_unit(set, chunk, batching));
    let plain_grouped = |v: &View| !v.image && batching.max >= 2 && v.plain;
    let plains: Vec<&View> = decoding
        .iter()
        .copied()
        .filter(|v| plain_grouped(v))
        .collect();
    groups(&plains, batching.max, &mut units, |ids| Work::Decode {
        ids,
    });
    // The DSpark sequences and those not started.
    let spec_grouped = |v: &View| !v.image && spec_batched && !v.plain;
    let specs: Vec<&View> = decoding
        .iter()
        .copied()
        .filter(|v| spec_grouped(v))
        .collect();
    groups(&specs, batching.spec_max, &mut units, |ids| Work::Spec {
        ids,
    });
    for v in decoding
        .iter()
        .filter(|v| !plain_grouped(v) && !spec_grouped(v))
    {
        units.push((v.ord, Work::Decode { ids: vec![v.id] }));
    }
    units.sort_by_key(|u| u.0);
    let at = last
        .and_then(|l| units.iter().position(|u| u.0 > l))
        .unwrap_or(0);
    match units.into_iter().nth(at) {
        Some((key, work)) => (work, Some(key)),
        None => (Work::Idle, last),
    }
}

/// The unit keys picked last: among the non-urgent sequences and among the urgent ones.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Picks {
    pub normal: Option<u64>,
    pub urgent: Option<u64>,
}

/// The next tick's work over `set`: the urgent sequences' while there are any, else
/// [`next_work`] over the set. The cursor of the lane that did not run stays.
pub(crate) fn schedule(
    set: &[View],
    last: Picks,
    chunk: usize,
    batching: Batching,
) -> (Work, Picks) {
    if !set.iter().any(|v| v.urgent) {
        let (work, normal) = next_work(set, last.normal, chunk, batching);
        return (work, Picks { normal, ..last });
    }
    let (urgent, normal): (Vec<View>, Vec<View>) = set.iter().copied().partition(|v| v.urgent);
    let (work, key) = next_work(&urgent, last.urgent, chunk, batching);
    if work != Work::Idle {
        return (
            work,
            Picks {
                urgent: key,
                ..last
            },
        );
    }
    let (work, key) = next_work(&normal, last.normal, chunk, batching);
    (
        work,
        Picks {
            normal: key,
            ..last
        },
    )
}

/// Splits `members` (in admission order) into [`group_sizes`] groups of at most `max`, each a unit keyed by its
/// first member's ordinal: `work` of its ids, or the single path ([`Work::Decode`] of one id) for a group of 1.
fn groups(members: &[&View], max: usize, units: &mut Vec<(u64, Work)>, work: fn(Vec<u64>) -> Work) {
    let mut rest = members;
    for size in group_sizes(members.len(), max.max(1)) {
        let (group, after) = rest.split_at(size);
        let ids: Vec<u64> = group.iter().map(|v| v.id).collect();
        let w = if size == 1 {
            Work::Decode { ids }
        } else {
            work(ids)
        };
        units.push((group[0].ord, w));
        rest = after;
    }
}

/// The sizes of the groups `n` sequences split into, at most `max` each: ceil(n / max) groups of near-equal size,
/// the larger ones first.
fn group_sizes(n: usize, max: usize) -> Vec<usize> {
    if n == 0 {
        return vec![];
    }
    let k = n.div_ceil(max);
    (0..k).map(|i| n / k + usize::from(i < n % k)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guard::Ledger;

    /// A model without a batched step (every decoding sequence is its own unit).
    const SINGLE: Batching = Batching {
        max: 1,
        spec_from: usize::MAX,
        spec_max: 1,
        prefill_from: usize::MAX,
        prefill_max: 1,
        prefill_rows: 0,
        paced: false,
    };

    #[test]
    fn batched_prefill_takes_whole_cold_tails_in_admission_order() {
        let b = Batching {
            prefill_from: 2,
            prefill_max: 8,
            prefill_rows: 4,
            ..SINGLE
        };
        let mut hit = prefilling(3, 0, 1);
        hit.prefill.as_mut().unwrap().plan = 1;
        let set = [
            decoding(1),
            prefilling(2, 8, 9), // A long prompt's final tail leads.
            hit,
            prefilling(4, 4, 8), // Full chunk.
            prefilling(5, 3, 4), // Off the grid.
            prefilling(6, 0, 0), // No rows.
            prefilling(7, 0, 2),
            prefilling(8, 0, 2), // Would exceed the row cap; do not skip in favor of 9.
            prefilling(9, 0, 1),
        ];
        let batch = |ids| Work::PrefillBatch { ids };
        let solo = prefill(102, 1);
        assert_eq!(
            ticks(&set, None, b, 4),
            [
                decode(101),
                batch(vec![102, 107]),
                decode(101),
                batch(vec![102, 107])
            ]
        );
        assert_eq!(next_work(&set, Some(1), 4, b).1, Some(2));
        for b in [
            Batching {
                prefill_from: 3,
                ..b
            },
            Batching {
                prefill_max: 1,
                ..b
            },
            Batching {
                prefill_rows: 2,
                ..b
            },
        ] {
            assert_eq!(next_work(&set, Some(1), 4, b), (solo.clone(), Some(2)));
        }
        assert_eq!(next_work(&set[1..2], None, 4, b), (solo, Some(2)));
        assert_eq!(next_work(&set[2..], None, 4, b), (prefill(103, 0), Some(3)));
        assert_eq!(
            next_work(
                &[set[1], set[6], set[8]],
                None,
                4,
                Batching {
                    prefill_max: 2,
                    ..b
                }
            )
            .0,
            batch(vec![102, 107])
        );
    }
    #[test]
    fn vision_solo_prefill_preserves_text_batching() {
        let b = Batching {
            max: 8,
            spec_from: 2,
            spec_max: 8,
            prefill_from: 2,
            prefill_max: 8,
            prefill_rows: 4,
            paced: false,
        };
        let image = |mut v: View| {
            v.image = true;
            if let Some(f) = &mut v.prefill {
                f.image = true;
            }
            v
        };
        let a = prefilling(2, 0, 2);
        let z = prefilling(4, 0, 2);
        let batch = Work::PrefillBatch {
            ids: vec![a.id, z.id],
        };
        let head = image(prefilling(1, 0, 1));
        assert_eq!(next_work(&[head, a, z], None, 4, b).0, prefill(head.id, 1));
        for have in [0, 4] {
            let middle = image(prefilling(3, have, have + 1));
            assert_eq!(next_work(&[a, middle, z], None, 4, b).0, batch);
        }
        let alone = image(prefilling(1, 0, 20));
        assert_eq!(next_work(&[alone], None, 4, b).0, prefill(alone.id, 4));
        // Every slice of an image request is one chunk, even alone and past its first (each carries its rows);
        // text alone takes several.
        let started = image(prefilling(1, 4, 20));
        assert_eq!(next_work(&[started], None, 4, b).0, prefill(started.id, 4));
        let text = prefilling(1, 4, 20);
        assert_eq!(next_work(&[text], None, 4, b).0, prefill(text.id, 16));
        // A planned image hit restores first, alone, like text.
        let mut hit = image(prefilling(1, 0, 20));
        if let Some(f) = &mut hit.prefill {
            f.plan = 8;
        }
        assert_eq!(next_work(&[hit], None, 4, b).0, prefill(hit.id, 0));
        assert_eq!(
            ticks(&[dspark(1), image(plain(2)), dspark(3)], None, b, 2),
            [spec([1, 3]), decode(102)]
        );
        assert_eq!(
            ticks(&[plain(1), image(plain(2)), plain(3)], None, b, 2),
            [group([1, 3]), decode(102)]
        );
    }

    fn decoding(ord: u64) -> View {
        View {
            ord,
            id: 100 + ord,
            prefill: None,
            plain: false,
            image: false,
            urgent: false,
        }
    }

    /// Past its first DSpark cycle: to the policy, as a sequence not started (both are not plain).
    fn dspark(ord: u64) -> View {
        decoding(ord)
    }

    fn plain(ord: u64) -> View {
        View {
            plain: true,
            ..decoding(ord)
        }
    }

    fn prefilling(ord: u64, have: usize, ctx: usize) -> View {
        View {
            ord,
            id: 100 + ord,
            prefill: Some(Fill {
                image: false,
                started: have > 0,
                plan: 0,
                have,
                ctx,
                origin: None,
            }),
            plain: false,
            image: false,
            urgent: false,
        }
    }

    /// A slice on the grid.
    fn prefill(id: u64, tokens: u32) -> Work {
        Work::Prefill {
            id,
            tokens,
            origin: None,
        }
    }
    fn decode(id: u64) -> Work {
        Work::Decode { ids: vec![id] }
    }

    fn group(ords: impl IntoIterator<Item = u64>) -> Work {
        Work::Decode {
            ids: ords.into_iter().map(|o| 100 + o).collect(),
        }
    }

    /// `n` ticks of `set` from `last`.
    fn ticks(set: &[View], mut last: Option<u64>, b: Batching, n: usize) -> Vec<Work> {
        (0..n)
            .map(|_| {
                let (w, l) = next_work(set, last, 4, b);
                last = l;
                w
            })
            .collect()
    }

    #[test]
    fn slices_end_on_the_grid() {
        let f = |started, plan, have, ctx, alone| {
            let f = Fill {
                image: false,
                started,
                plan,
                have,
                ctx,
                origin: None,
            };
            slice(&f, 4, alone, false)
        };
        assert_eq!(f(false, 0, 0, 10, false), 4);
        assert_eq!(f(false, 0, 0, 10, true), 10, "alone: up to 4 chunks");
        assert_eq!(f(false, 0, 0, 100, true), 16);
        assert_eq!(f(true, 0, 4, 10, false), 4);
        assert_eq!(f(true, 0, 8, 10, false), 2, "the context's end");
        assert_eq!(f(true, 6, 6, 30, false), 2, "an off-grid hit: to the grid");
        assert_eq!(f(true, 6, 6, 30, true), 14);
        assert_eq!(f(false, 12, 0, 30, false), 0, "a restore first");
        assert_eq!(f(false, 0, 0, 0, false), 0, "nothing to prefill");
    }

    /// The slices of a lone text prefill from `have` to its end, on a grid of 8.
    fn lone_slices(have: usize, ctx: usize, paced: bool) -> Vec<usize> {
        let mut f = hit(have, ctx);
        let mut out = vec![];
        while f.have < ctx {
            let n = slice(&f, 8, true, paced) as usize;
            assert!(n > 0, "{f:?}");
            f.have += n;
            out.push(n);
        }
        out
    }

    /// A text prefill after its restore of `have` tokens (planned longer).
    fn hit(have: usize, ctx: usize) -> Fill {
        Fill {
            image: false,
            started: true,
            plan: have as u32 + 3,
            have,
            ctx,
            origin: None,
        }
    }

    #[test]
    fn five_pieces_after_an_off_grid_hit_are_cut_three_and_two() {
        // From 20 on a grid of 8: pieces of 4, 8, 8, 8 and a last one ending at 56.
        assert_eq!(lone_slices(20, 53, false), [20, 13]);
        assert_eq!(lone_slices(20, 49, false), [28, 1], "too short a partner");
        assert_eq!(lone_slices(20, 50, false), [20, 10], "a quarter chunk");
        assert_eq!(lone_slices(20, 56, false), [20, 16], "a full last piece");
        // Other counts: four, six and seven pieces.
        assert_eq!(lone_slices(20, 48, false), [28]);
        assert_eq!(lone_slices(20, 61, false), [28, 13]);
        assert_eq!(lone_slices(20, 72, false), [28, 24]);
        // A hit on the grid, a cold prompt, a paced tick.
        assert_eq!(lone_slices(16, 53, false), [32, 5]);
        assert_eq!(lone_slices(0, 37, false), [32, 5]);
        assert_eq!(lone_slices(20, 53, true), [28, 5]);

        let f = hit(20, 53);
        assert_eq!(slice(&f, 8, false, false), 4, "not alone");
        assert_eq!(slice(&Fill { image: true, ..f }, 8, true, false), 4);
        let planned = Fill {
            started: false,
            have: 0,
            ..f
        };
        assert_eq!(slice(&planned, 8, true, false), 0, "the restore first");
    }

    /// The slices the server's prices of deep hits are for, on the production grid: lone hits of 8K and 16K rows whose chunks
    /// are counted from the hit (`leo_model::hit_origin` picks these), and the cuts on the grid that all other hits get.
    #[test]
    fn the_slices_are_the_ones_the_prefill_growth_was_measured_with() {
        const WHY: &str = "re-measure the prefill's memory growth before changing its slices: leo-rank serve.rs \
                           DEEP_GROWTH holds for these, for hits and for cold prompts up to 1M tokens, and \
                           PREFILL_GROWTH, which is older, was only checked against them (docs/ops.md, \"Cold and warm \
                           prefill peaks\" and \"Prompts up to 1M tokens\")";
        for (have, ctx, from_hit, want) in [
            // A cold prompt, and its short last chunk.
            (1_015_808, 1_046_517, false, &[16_384, 14_325][..]),
            // Two and four chunks from the hit: one slice.
            (129_024, 137_216, true, &[8_192]),
            (127_104, 135_129, true, &[8_025]),
            (129_024, 145_408, true, &[16_384]),
            (249_728, 266_112, true, &[16_384]),
            // On the grid: a hit on it, and three chunks from an off-grid one.
            (249_856, 258_048, false, &[8_192]),
            (249_856, 266_240, false, &[16_384]),
            (129_024, 141_312, false, &[12_288]),
            // Too shallow to count from the hit, 16K off the grid: five pieces, 3 + 2; with a last one under a quarter chunk,
            // 4 + 1.
            (64_512, 80_896, false, &[9_216, 7_168]),
            (57_472, 73_856, false, &[16_256, 128]),
        ] {
            let mut f = Fill {
                origin: from_hit.then_some(have as u32),
                ..hit(have, ctx)
            };
            let mut got = vec![];
            while f.have < ctx {
                got.push(slice(&f, 4_096, true, false) as usize);
                f.have += got[got.len() - 1];
            }
            assert_eq!(got, want, "a hit at {have} up to {ctx}: {WHY}");
        }
    }

    /// A slice's prefill call cuts its rows at the grid lines, so the chunks are those of slices of four (which a
    /// paced tick keeps), whatever the hit and the context: only the slices' ends move.
    #[test]
    fn the_slices_never_change_the_chunks() {
        let cuts = |mut at: usize, slices: &[usize]| {
            let mut cuts = vec![];
            for n in slices {
                let end = at + n;
                cuts.extend((at + 1..end).filter(|p| p.is_multiple_of(8)));
                cuts.push(end);
                at = end;
            }
            cuts
        };
        let mut moved = 0;
        for have in 0..=24 {
            for ctx in have + 1..=have + 64 {
                let (now, fours) = (lone_slices(have, ctx, false), lone_slices(have, ctx, true));
                assert_eq!(cuts(have, &now), cuts(have, &fours), "{have}..{ctx}");
                moved += usize::from(now != fours);
            }
        }
        // Three grid cells of seven off-grid hits, each with last pieces of 2 to 8 rows.
        assert_eq!(moved, 3 * 7 * 7);
    }

    /// Chunks counted from a hit are whole: one beside another sequence, up to four alone, paced or not, the last to
    /// the context's end. The model cuts the same chunks from any such slices.
    #[test]
    fn slices_count_from_the_origin() {
        let f = |have, ctx| Fill {
            origin: Some(20),
            ..hit(have, ctx)
        };
        for have in [20, 28, 44] {
            for paced in [false, true] {
                assert_eq!(slice(&f(have, 100), 8, false, paced), 8, "{have}");
                assert_eq!(slice(&f(have, 100), 8, true, paced), 32, "{have}");
                assert_eq!(slice(&f(have, have + 5), 8, true, paced), 5, "{have}");
            }
        }
        // Five grid pieces: 4 + 1 from an origin. The model keeps this shape on the grid (five chunks from the hit
        // too, one of them without a partner), where they are cut 3 + 2.
        assert_eq!(slice(&f(20, 53), 8, true, false), 32);
        assert_eq!(slice(&hit(20, 53), 8, true, false), 20);
        assert_eq!(slice(&hit(40, 53), 8, true, false), 13);
        let mut v = prefilling(1, 28, 100);
        v.prefill = Some(f(28, 100));
        let work = Work::Prefill {
            id: v.id,
            tokens: 16,
            origin: Some(20),
        };
        assert_eq!(next_work(&[v], None, 4, SINGLE).0, work);
    }
    #[test]
    fn round_robin_over_decoders_and_the_oldest_prefill() {
        let set = [
            decoding(1),
            prefilling(2, 4, 20),
            decoding(3),
            prefilling(4, 0, 9),
        ];
        let p = prefill(102, 4);
        let want = [
            decode(101),
            p.clone(),
            decode(103),
            decode(101),
            p.clone(),
            decode(103),
            decode(101),
        ];
        assert_eq!(ticks(&set, None, SINGLE, 7), want);
        // Plain sequences of a model without a batched step, or DSpark and not started ones of a model with one: the same.
        let plains = [
            plain(1),
            prefilling(2, 4, 20),
            plain(3),
            prefilling(4, 0, 9),
        ];
        assert_eq!(ticks(&plains, None, SINGLE, 7), want);
        let plain_groups = Batching { max: 8, ..SINGLE };
        assert_eq!(ticks(&set, None, plain_groups, 7), want);
        // The picked one left: continue after it.
        let (w, l) = next_work(&[decoding(1), decoding(3)], Some(2), 4, SINGLE);
        assert_eq!((w, l), (decode(103), Some(3)));
        let (w, _) = next_work(&[decoding(1), decoding(3)], Some(3), 4, SINGLE);
        assert_eq!(w, decode(101), "wraps around");
        // Alone, a prefill takes several chunks.
        let (w, _) = next_work(&[prefilling(5, 0, 40)], None, 4, SINGLE);
        assert_eq!(w, prefill(105, 16));
        assert_eq!(next_work(&[], Some(3), 4, SINGLE), (Work::Idle, Some(3)));
    }

    #[test]
    fn groups_split_evenly_and_never_leave_one_alone() {
        assert_eq!(group_sizes(0, 8), Vec::<usize>::new());
        assert_eq!(group_sizes(1, 8), [1]);
        assert_eq!(group_sizes(3, 8), [3]);
        assert_eq!(group_sizes(8, 8), [8]);
        assert_eq!(group_sizes(9, 8), [5, 4]);
        assert_eq!(group_sizes(16, 8), [8, 8]);
        assert_eq!(group_sizes(17, 8), [6, 6, 5]);
        assert_eq!(group_sizes(9, 4), [3, 3, 3]);
        assert_eq!(group_sizes(3, 2), [2, 1], "max 2: one left alone");
        for max in 3..=8 {
            for n in 2..=64 {
                let s = group_sizes(n, max);
                assert_eq!(s.len(), n.div_ceil(max), "{n} / {max}");
                assert_eq!(s.iter().sum::<usize>(), n);
                assert!(
                    s.iter().all(|&g| (2..=max).contains(&g)),
                    "{n} / {max}: {s:?}"
                );
                assert!(
                    s.windows(2).all(|w| w[0] >= w[1] && w[0] - w[1] <= 1),
                    "{s:?}"
                );
            }
        }
    }

    #[test]
    fn plain_sequences_group_among_themselves() {
        let b = Batching { max: 8, ..SINGLE };
        // DSpark (or not started) sequences each get their own tick, however many they are.
        let two = [decoding(1), decoding(2)];
        assert_eq!(
            ticks(&two, None, b, 3),
            [decode(101), decode(102), decode(101)]
        );
        let nine: Vec<View> = (1..=9).map(decoding).collect();
        let turns: Vec<_> = (1..=9).chain([1]).map(|o| decode(100 + o)).collect();
        assert_eq!(ticks(&nine, None, b, 10), turns);
        // Plain sequences group from two on; the others keep their own ticks.
        let three = [plain(1), plain(2), plain(3)];
        assert_eq!(ticks(&three, None, b, 2), [group(1..=3), group(1..=3)]);
        let mixed = [plain(1), decoding(2), plain(3)];
        assert_eq!(
            ticks(&mixed, None, b, 4),
            [group([1, 3]), decode(102), group([1, 3]), decode(102)]
        );
        // One plain sequence beside a DSpark one: a unit of one, the single path.
        let one = [decoding(1), plain(2)];
        assert_eq!(ticks(&one, None, b, 2), [decode(101), decode(102)]);
        // Without a batched step nothing groups.
        let nine: Vec<View> = (1..=9).map(plain).collect();
        assert_eq!(ticks(&nine, None, SINGLE, 10), turns);
    }

    #[test]
    fn groups_and_the_prefill_take_turns_by_their_smallest_ordinal() {
        let b = Batching { max: 8, ..SINGLE };
        // Nine plain sequences in two groups (5 + 4), a prefill between them in admission order.
        let mut set: Vec<View> = (1..=6).map(plain).collect();
        set.push(prefilling(7, 4, 20));
        set.extend((8..=10).map(plain));
        let p = prefill(107, 4);
        let g1 = group([1, 2, 3, 4, 5]);
        let g2 = group([6, 8, 9, 10]);
        assert_eq!(
            ticks(&set, None, b, 6),
            [g1.clone(), g2.clone(), p.clone(), g1.clone(), g2, p]
        );
        // A key that is no unit's any more (its group re-formed): continue with the next larger one.
        let (w, l) = next_work(&set, Some(4), 4, b);
        assert_eq!((w, l), (group([6, 8, 9, 10]), Some(6)));
        let (w, l) = next_work(&set, Some(10), 4, b);
        assert_eq!((w, l), (g1, Some(1)), "wraps around");
        // Sixteen: two full groups.
        let set: Vec<View> = (1..=16).map(plain).collect();
        assert_eq!(ticks(&set, None, b, 2), [group(1..=8), group(9..=16)]);
    }

    /// A model with both batched steps, DSpark from `spec_from`, groups of 8.
    fn both(spec_from: usize) -> Batching {
        Batching {
            max: 8,
            spec_from,
            spec_max: 8,
            ..SINGLE
        }
    }

    fn spec(ords: impl IntoIterator<Item = u64>) -> Work {
        Work::Spec {
            ids: ords.into_iter().map(|o| 100 + o).collect(),
        }
    }

    #[test]
    fn dspark_sequences_share_cycles_from_their_threshold() {
        let b = both(2);
        // Two DSpark sequences: one batched cycle each tick.
        let two = [dspark(1), dspark(2)];
        assert_eq!(ticks(&two, None, b, 2), [spec([1, 2]), spec([1, 2])]);
        // Alone: the single path.
        assert_eq!(ticks(&[dspark(1)], None, b, 2), [decode(101), decode(101)]);
        // Below the threshold: they take turns.
        assert_eq!(
            ticks(&two, None, both(3), 3),
            [decode(101), decode(102), decode(101)]
        );
        // Without a batched speculative step: they take turns, whatever the threshold.
        let no_spec = Batching { spec_max: 1, ..b };
        assert_eq!(
            ticks(&two, None, no_spec, 3),
            [decode(101), decode(102), decode(101)]
        );
        // A sequence not started joins the group at once (the batched cycle starts it); alone, it starts on the
        // single path.
        let start = [decoding(1), dspark(2)];
        assert_eq!(ticks(&start, None, b, 2), [spec([1, 2]), spec([1, 2])]);
        assert_eq!(
            ticks(&[decoding(1), dspark(2), dspark(3)], None, b, 2),
            [spec(1..=3), spec(1..=3)]
        );
        assert_eq!(ticks(&[decoding(1)], None, b, 1), [decode(101)]);
        // Below the threshold, it takes its own tick.
        assert_eq!(
            ticks(&start, None, both(3), 3),
            [decode(101), decode(102), decode(101)]
        );
        // Plain sequences group among themselves, beside the DSpark group, and do not count towards its threshold.
        let mixed = [plain(1), dspark(2), plain(3), dspark(4)];
        assert_eq!(
            ticks(&mixed, None, b, 3),
            [group([1, 3]), spec([2, 4]), group([1, 3])]
        );
        assert_eq!(
            ticks(&[plain(1), dspark(2), plain(3)], None, b, 2),
            [group([1, 3]), decode(102)],
            "one DSpark sequence: below the threshold of 2"
        );
    }

    #[test]
    fn dspark_groups_split_evenly_and_take_turns_with_the_prefill() {
        let b = both(2);
        let set: Vec<View> = (1..=9).map(dspark).collect();
        assert_eq!(
            ticks(&set, None, b, 3),
            [spec(1..=5), spec(6..=9), spec(1..=5)]
        );
        let set: Vec<View> = (1..=16).map(dspark).collect();
        assert_eq!(ticks(&set, None, b, 2), [spec(1..=8), spec(9..=16)]);
        let set: Vec<View> = (1..=17).map(dspark).collect();
        assert_eq!(
            ticks(&set, None, b, 3),
            [spec(1..=6), spec(7..=12), spec(13..=17)]
        );
        // Groups of at most 2: an odd one out takes the single path.
        let pairs = Batching { spec_max: 2, ..b };
        let set: Vec<View> = (1..=3).map(dspark).collect();
        assert_eq!(
            ticks(&set, None, pairs, 3),
            [spec([1, 2]), decode(103), spec([1, 2])]
        );
        // A prefill between the members in admission order: group, slice, group; and wrap-around.
        let set = [dspark(1), dspark(2), prefilling(3, 4, 20), dspark(4)];
        let p = prefill(103, 4);
        let g = spec([1, 2, 4]);
        assert_eq!(
            ticks(&set, None, b, 4),
            [g.clone(), p.clone(), g.clone(), p]
        );
        // The group re-formed without the key picked last: the next larger key, then wrap-around.
        let set = [dspark(2), prefilling(3, 4, 20), dspark(4)];
        let (w, l) = next_work(&set, Some(1), 4, b);
        assert_eq!((w, l), (spec([2, 4]), Some(2)));
        let (w, l) = next_work(&set, Some(3), 4, b);
        assert_eq!((w, l), (spec([2, 4]), Some(2)), "wraps around");
    }

    fn urgent(v: View) -> View {
        View { urgent: true, ..v }
    }

    /// `n` ticks of [`schedule`] over `set`.
    fn lane_ticks(set: &[View], b: Batching, n: usize) -> Vec<Work> {
        let mut last = Picks::default();
        (0..n)
            .map(|_| {
                let (w, l) = schedule(set, last, 4, b);
                last = l;
                w
            })
            .collect()
    }

    #[test]
    fn without_urgent_sequences_the_schedule_is_the_plain_policy() {
        let set = [
            decoding(1),
            prefilling(2, 4, 20),
            plain(3),
            prefilling(4, 0, 9),
        ];
        let mut last = None;
        let mut picks = Picks::default();
        for b in [SINGLE, both(2), both(9)] {
            for _ in 0..12 {
                let (w, l) = next_work(&set, last, 4, b);
                let (lw, lp) = schedule(&set, picks, 4, b);
                assert_eq!((w, l), (lw, lp.normal));
                assert_eq!(lp.urgent, None);
                (last, picks) = (l, lp);
            }
        }
    }

    /// Differential: over many random sets and long traces with no urgent sequence, [`schedule`] picks exactly what
    /// [`next_work`] does, tick for tick, with the cursor evolving the same way (also as the set changes).
    #[test]
    fn schedule_equals_next_work_on_random_traces_without_urgent_sequences() {
        let mut x = 0x9e37_79b9_7f4a_7c15_u64;
        let mut rnd = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let configs = [SINGLE, both(2), both(3), both(5), both(9)];
        for case in 0..300 {
            let b = Batching {
                prefill_from: 2,
                prefill_max: 1 + rnd(4) as usize,
                prefill_rows: 1 + rnd(4) as usize,
                ..configs[case % configs.len()]
            };
            let mut last = None;
            let mut picks = Picks::default();
            for _ in 0..40 {
                let n = rnd(9);
                let set: Vec<View> = (1..=n)
                    .map(|o| match rnd(4) {
                        0 => decoding(o),
                        1 => plain(o),
                        _ => {
                            let ctx = rnd(12) as usize;
                            prefilling(o, (rnd(3) as usize * 4).min(ctx), ctx)
                        }
                    })
                    .collect();
                let (w, l) = next_work(&set, last, 4, b);
                let (sw, sp) = schedule(&set, picks, 4, b);
                assert_eq!((w, l), (sw, sp.normal), "case {case}");
                assert_eq!(sp.urgent, None);
                (last, picks) = (l, sp);
            }
        }
    }

    #[test]
    fn urgent_sequences_take_every_tick_and_leave_the_others_cursor_alone() {
        // Two decoders and an urgent prefill: the prefill runs alone to its end, then the urgent decode, every tick.
        let set = [decoding(1), decoding(2), urgent(prefilling(3, 0, 9))];
        let solo = prefill(103, 9);
        assert_eq!(next_work(&set, None, 4, SINGLE).0, decode(101));
        assert_eq!(
            lane_ticks(&set, SINGLE, 3),
            [solo.clone(), solo.clone(), solo]
        );
        let set = [decoding(1), decoding(2), urgent(decoding(3))];
        assert_eq!(
            lane_ticks(&set, SINGLE, 3),
            [decode(103), decode(103), decode(103)]
        );
        // The others' rotation continues where it stopped once the lane is empty.
        let (_, picks) = schedule(&[decoding(1), decoding(2)], Picks::default(), 4, SINGLE);
        assert_eq!(picks.normal, Some(1));
        let (w, picks) = schedule(&set, picks, 4, SINGLE);
        assert_eq!((w, picks.normal), (decode(103), Some(1)));
        let (w, picks) = schedule(&set[..2], picks, 4, SINGLE);
        assert_eq!((w, picks.normal), (decode(102), Some(2)));
        // Two urgent sequences take turns among themselves.
        let two = [decoding(1), urgent(decoding(2)), urgent(decoding(3))];
        assert_eq!(
            lane_ticks(&two, SINGLE, 3),
            [decode(102), decode(103), decode(102)]
        );
    }

    /// The last chunk of a prompt past 131,072 tokens runs alone, whether it leads or follows; one of 131,072 still shares.
    #[test]
    fn a_long_prompts_tail_shares_no_pass() {
        let b = Batching {
            prefill_from: 2,
            prefill_max: 8,
            prefill_rows: 4_096,
            ..SINGLE
        };
        // A prompt of `n` tokens has a context of n - 1.
        let tail = |n, prompt: usize, rows| prefilling(n, prompt - 1 - rows, prompt - 1);
        let short = prefilling(3, 0, 300);
        let pass = |ids| Work::PrefillBatch { ids };
        let work = |set: &[View]| next_work(set, None, 4_096, b).0;
        let whole = tail(1, 131_072, 4_095);
        assert_eq!(batch_rows(&whole.prefill.unwrap(), 4_096), Some(4_095));
        // 32 chunks and one row.
        let long = tail(1, 131_074, 1);
        assert_eq!(batch_rows(&long.prefill.unwrap(), 4_096), None);
        assert_eq!(work(&[long, short]), prefill(101, 1));
        assert_eq!(
            work(&[short, prefilling(4, 0, 200), tail(5, 131_074, 1)]),
            pass(vec![103, 104])
        );
        assert_eq!(work(&[tail(1, 126_978, 1), short]), pass(vec![101, 103]));
    }

    #[test]
    fn urgent_tails_never_share_a_pass_with_the_others() {
        let b = Batching {
            prefill_from: 2,
            prefill_max: 8,
            prefill_rows: 4,
            ..SINGLE
        };
        // The urgent tail leads alone; the others' pass is the one they would form without it.
        let set = [
            prefilling(1, 0, 1),
            urgent(prefilling(2, 0, 2)),
            prefilling(3, 0, 1),
        ];
        assert_eq!(lane_ticks(&set, b, 1), [prefill(102, 2)]);
        let rest = [set[0], set[2]];
        let batch = Work::PrefillBatch {
            ids: vec![101, 103],
        };
        assert_eq!(next_work(&rest, None, 4, b).0, batch);
        assert_eq!(schedule(&rest, Picks::default(), 4, b).0, batch);
        // Two urgent tails share a pass with each other.
        let set = [
            prefilling(1, 0, 1),
            urgent(prefilling(2, 0, 2)),
            urgent(prefilling(3, 0, 1)),
        ];
        assert_eq!(
            lane_ticks(&set, b, 1),
            [Work::PrefillBatch {
                ids: vec![102, 103]
            }]
        );
    }

    #[test]
    fn the_ledger_admits_within_the_budget_and_always_into_an_empty_set() {
        let l = Ledger {
            guard: crate::MemoryGuard {
                available: 100,
                steady: 0,
                floor: 20,
                fixed: 30,
                per_token: 3,
                calibration: None,
                cache: 0,
                prefix_free: 0,
            },
            kv_per_token: 2,
            context_tokens: 12,
        };
        assert_eq!(l.reservation(5, 6), 22);
        assert_eq!(l.reservation(5, 10), 24, "at most the context");
        assert_eq!(l.reservation(usize::MAX, u32::MAX), 24);
        assert_eq!(l.transient(7), 7, "the slope above the KV");
        let fits = |rows, reserved| {
            let together = crate::guard::Together {
                prefills: vec![l.prefill(rows, 0, 0, 0, false)],
                pass_rows: None,
                reserved,
                inserts: 0,
                ended: 0,
                running: 1,
                sums: false,
            };
            l.need_at(0, &together)
                .is_some_and(|need| need.total() <= l.guard.budget())
        };
        // 30 fixed + the reservations + 1 per row of prefill <= 80.
        assert!(fits(0, 50) && !fits(0, 51), "alone too");
        assert!(fits(10, 20 + 20) && !fits(10, 21 + 20));
        // Alone: 30 fixed + 2 per token held (at most the context, 12) + 1 per prompt token of prefill <= 80.
        assert!(l.check(5, 7).is_ok(), "30 + 24 + 5");
        let tight = Ledger {
            kv_per_token: 4,
            context_tokens: 1000,
            ..l
        };
        // 30 + 4 · (2 + 10) + (3 − 4 → 0) · 2 = 78 fits; one more token does not.
        assert!(tight.check(2, 10).is_ok());
        let r = tight.check(2, 11).unwrap_err();
        assert_eq!(
            (r.need(), r.budget, r.max_tokens, r.completion),
            (82, 80, 10, Some(11))
        );
        assert!(r.to_string().contains("max_tokens 11 is refused"), "{r}");
        assert!(
            r.to_string()
                .contains("largest accepted max_tokens with this prompt is 10"),
            "{r}"
        );
    }
}
