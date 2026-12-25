use super::*;
use crate::dspark::draft::Draft;
use crate::dspark::verify::tests::{assert_bits, assert_cache_eq};
use crate::dspark::{Cycle, Limits, Sampling};
use crate::fixtures::token_ids;
use crate::prefill::{RowSpan, replay_in, replay_in_with_lookback, run_in, run_spans_in};
use crate::test_models::{BiasVl, plain, with_bias_vl};
use leo_tp::Identity;

mod hit;

fn read(cache: &Cache, b: BlockRange) -> Vec<u8> {
    cache.read_block_bytes(b.start, b.end).unwrap()
}

fn states(cfg: &Config, c: &Cache, ranges: &[BlockRange]) -> Vec<BlockState> {
    ranges
        .iter()
        .map(|&b| BlockState::from_bytes(cfg, b.start, b.end, &read(c, b)).unwrap())
        .collect()
}

// Include the final ratio-aligned tail along with the ordinary full blocks.
fn segments(end: usize, chunk: usize) -> Vec<BlockRange> {
    (0..end)
        .step_by(chunk)
        .map(|start| BlockRange {
            start,
            end: (start + chunk).min(end),
        })
        .collect()
}
fn assert_tap_groups(
    taps: &[(i64, Array)],
    start: usize,
    prefix: usize,
    end: usize,
    chunk: usize,
    w: usize,
    dim: usize,
) {
    // Whole chunks touching the final w positions are kept. Replay and suffix split at the hit point.
    let want: Vec<_> = (0..end)
        .step_by(chunk)
        .flat_map(|grid| {
            let (lo, hi) = (grid.max(start), (grid + chunk).min(end));
            [(lo, hi.min(prefix)), (lo.max(prefix), hi)]
        })
        .filter(|&(lo, hi)| lo < hi && hi > end.saturating_sub(w))
        .map(|(lo, hi)| (lo as i64, vec![1, (hi - lo) as i32, (3 * dim) as i32]))
        .collect();
    let got: Vec<_> = taps.iter().map(|(pos, a)| (*pos, a.shape())).collect();
    assert_eq!(got, want, "taps for positions {start}..{end}");
}

fn load_draft(m: &crate::Model) -> Draft {
    let dir = leo_paths::test_draft();
    Draft::load_parts(
        &crate::fixtures::Weights::draft().unwrap(),
        &Config::from_dir(&dir).unwrap(),
        m.embed.clone(),
        m.head_half.clone(),
        1,
        2,
    )
    .unwrap()
}

// Use a cold-derived prefix: warm children may have different, but lineage-checked, global rows.
fn full_lookback_matches_cold(chunk: usize, prefix: usize, suffixes: &[usize]) {
    let _gpu = leo_mlx::test::gpu_lock();
    let m = plain();
    let comm = Identity::new(1, 2);
    let w = m.cfg.window();
    let tokens = token_ids(
        prefix + suffixes.iter().copied().max().unwrap() + 1,
        59,
        m.cfg.vocab(),
    );
    let mut seed = m.new_cache();
    for slice in tokens[..prefix].chunks(chunk) {
        run_in(&m, slice, &mut seed, &comm, false, false, chunk).unwrap();
    }
    let ranges = segments(prefix, chunk);
    let restored = Cache::from_blocks(&m.cfg, &states(&m.cfg, &seed, &ranges)).unwrap();
    for &n in suffixes {
        let end = prefix + n;
        let label = format!("full lookback at {prefix}, {chunk}-token chunks, {n}-token suffix");
        // The reference never restores or calls any replay helpers. Each call is one ordinary serving slice.
        let mut cold = m.new_cache();
        let mut cold_taps = Vec::new();
        for slice in tokens[..end].chunks(chunk) {
            cold_taps.extend(
                run_in(&m, slice, &mut cold, &comm, true, false, chunk)
                    .unwrap()
                    .taps,
            );
        }
        cold_taps.retain(|(pos, a)| *pos + i64::from(a.shape()[1]) > end.saturating_sub(w) as i64);
        let mut hit = restored.clone();
        let out = replay_in_with_lookback(
            &m,
            &tokens[..end],
            &[],
            &mut hit,
            &comm,
            true,
            false,
            chunk,
            Some(if n == 0 { prefix + 1 } else { prefix }),
        )
        .unwrap();
        if !prefix.is_multiple_of(chunk) && n > 0 {
            // The cold run has no split at P, so its row counts and rounding may differ. Record
            // the logits difference here without using the reduced model as a quality gate.
            let a = m
                .decode(tokens[end], &mut cold, &comm)
                .unwrap()
                .0
                .to_vec::<f32>()
                .unwrap();
            let b = m
                .decode(tokens[end], &mut hit, &comm)
                .unwrap()
                .0
                .to_vec::<f32>()
                .unwrap();
            assert_eq!(a.len(), b.len());
            let (diff, norm) = a.iter().zip(&b).fold((0.0, 0.0), |(diff, norm), (&x, &y)| {
                let (x, y) = (f64::from(x), f64::from(y));
                (diff + (x - y).powi(2), norm + x.powi(2))
            });
            let rel_l2 = (diff / norm).sqrt();
            assert!(rel_l2.is_finite(), "{label}: {rel_l2}");
            eprintln!("{label}: logits rel L2 = {rel_l2}");
            for &range in &ranges {
                assert_eq!(read(&hit, range), read(&seed, range));
            }
            continue;
        }
        assert_cache_eq(&label, &hit, &cold);
        assert_eq!(out.taps.len(), cold_taps.len(), "{label}");
        for ((h_pos, h), (c_pos, c)) in out.taps.iter().zip(&cold_taps) {
            assert_eq!(h_pos, c_pos, "{label}");
            assert_bits(&label, h, c);
        }
        let mut cold_decode = cold.clone();
        let mut hit_decode = hit.clone();
        let cold_logits = m.decode(tokens[end], &mut cold_decode, &comm).unwrap().0;
        let hit_logits = m.decode(tokens[end], &mut hit_decode, &comm).unwrap().0;
        assert_bits(
            &format!("{label}: first decode logits"),
            &hit_logits,
            &cold_logits,
        );
        assert_cache_eq(&format!("{label}: after decode"), &hit_decode, &cold_decode);
        if n == 1 && chunk != PREFIX_BLOCK {
            let d = load_draft(&m);
            let (mut cold_rings, mut hit_rings) = (d.rings(), d.rings());
            for ((h_pos, h), (c_pos, c)) in out.taps.iter().zip(&cold_taps) {
                d.prime(&mut cold_rings, c, *c_pos).unwrap();
                d.prime(&mut hit_rings, h, *h_pos).unwrap();
            }
            assert_eq!(hit_rings.offset(), end as i64);
            assert_eq!(hit_rings.offset(), cold_rings.offset());
            assert_eq!(hit_rings.keys().len(), cold_rings.keys().len());
            for (h, c) in hit_rings.keys().iter().zip(cold_rings.keys()) {
                assert_bits("primed draft KV", h.as_ref().unwrap(), c.as_ref().unwrap());
            }
            let activate = |cache: &mut Cache, taps: &[(i64, Array)]| {
                Cycle::start(
                    &m,
                    &d,
                    cache,
                    &tokens[..=end],
                    taps,
                    1,
                    &[],
                    Sampling::Greedy,
                    &comm,
                )
                .unwrap()
            };
            let (mut c, mut h) = (
                activate(&mut cold, &cold_taps),
                activate(&mut hit, &out.taps),
            );
            assert_cache_eq("DSpark activation cache", &hit, &cold);
            let lim = Limits {
                max_emit: 3,
                stop: &|_| false,
            };
            for stage in ["activation", "verify"] {
                let c = c.step(&m, &d, &mut cold, &lim, &comm).unwrap();
                let h = h.step(&m, &d, &mut hit, &lim, &comm).unwrap();
                assert_eq!((h.tokens, h.ended), (c.tokens, c.ended), "DSpark {stage}");
                assert_eq!(h.logprobs.len(), c.logprobs.len(), "DSpark {stage}");
                for (h, c) in h.logprobs.iter().zip(&c.logprobs) {
                    assert_eq!(h.to_bits(), c.to_bits(), "DSpark {stage} logprob");
                }
                assert_cache_eq(stage, &hit, &cold);
            }
            assert_eq!(h.records().len(), 1, "one verify after activation");
            assert_eq!(h.records()[0].accepted, c.records()[0].accepted);
        }
    }
}

/// One new token also checks draft activation and verification; the long test sweeps all suffixes.
#[test]
fn full_lookback_matches_cold_on_activation() {
    full_lookback_matches_cold(256, 256, &[1]);
}

/// A full window and a suffix crossing a serving chunk. The long test adds
/// adjacent lengths and longer prefixes; replay alone is also checked with spans.
#[test]
fn full_lookback_matches_cold_on_aligned_slices() {
    full_lookback_matches_cold(256, 256, &[128, 257]);
}

/// Replay a partial block alone. The long test adds longer prefixes.
#[test]
fn full_lookback_matches_cold_on_partial_slices() {
    full_lookback_matches_cold(256, PREFIX_UNIT, &[0]);
}

/// The cold/replay rounding split in a suffix after a complete and partial block.
#[test]
fn full_lookback_preserves_prefix_on_split_slices() {
    full_lookback_matches_cold(256, 256 + PREFIX_UNIT, &[129]);
}

#[test]
#[ignore = "check-long: full lookback across all serving prefixes and suffix lengths"]
fn full_lookback_matches_cold_on_serving_slices_long() {
    full_lookback_matches_cold(256, 512, &[1, 0, 31, 32, 127, 128, 129, 257]);
    full_lookback_matches_cold(256, PREFIX_UNIT, &[0]);
    full_lookback_matches_cold(256, 256 + PREFIX_UNIT, &[0, 129]);
    full_lookback_matches_cold(256, 512 + PREFIX_UNIT, &[0]);
}

#[test]
#[ignore = "check-long: full lookback on two production-sized blocks"]
fn full_lookback_matches_cold_on_production_slices() {
    full_lookback_matches_cold(PREFIX_BLOCK, 2 * PREFIX_BLOCK, &[1, 0]);
    full_lookback_matches_cold(PREFIX_BLOCK, PREFIX_BLOCK + 5 * PREFIX_UNIT, &[0]);
}

/// Spans at `ranges` whose rows are the embedding rows of `other`'s ids there.
fn spans_of(m: &crate::Model, other: &[u32], ranges: &[(usize, usize)]) -> Vec<RowSpan> {
    ranges
        .iter()
        .map(|&(a, b)| {
            let ids: Vec<i32> = other[a..b].iter().map(|&t| t as i32).collect();
            RowSpan {
                start: a,
                rows: ops::take(&m.embed, &Array::from_slice(&ids, &[(b - a) as i32]), 0).unwrap(),
            }
        })
        .collect()
}

#[test]
fn replay_with_spans_matches_cold() {
    replay_with_spans_at(&[0, 1]);
}

#[test]
fn replay_with_spans_in_suffix_matches_cold() {
    replay_with_spans_at(&[129]);
}

/// A full-lookback replay with spans (one across a chunk and call boundary, one just before the restored prefix P,
/// one in the suffix) against the cold prefill of the same spans in serving slices (each slice's spans clipped to
/// it): cache, taps and the first decode's logits equal. The restored blocks come from the cold prefill with the
/// spans. Every span ends at least the Engram history's length before the decoded position.
fn replay_with_spans_at(suffixes: &[usize]) {
    let _gpu = leo_mlx::test::gpu_lock();
    let mut g = plain();
    let m = with_bias_vl(&mut g, &BiasVl::Same);
    let comm = Identity::new(1, 2);
    let (chunk, prefix) = (256, 512);
    let w = m.cfg.window();
    let tokens = token_ids(prefix + 130, 61, m.cfg.vocab());
    let other = token_ids(prefix + 130, 62, m.cfg.vocab());
    let spans = spans_of(&m, &other, &[(250, 262), (500, 506), (520, 540)]);
    let cold_run = |start: usize, end: usize, c: &mut Cache, taps: bool| {
        let mut t = Vec::new();
        for lo in (start..end).step_by(chunk) {
            let hi = (lo + chunk).min(end);
            let local = RowSpan::clip(&spans, lo, hi).unwrap();
            let out = run_spans_in(&m, &tokens[lo..hi], &local, c, &comm, taps, false, chunk);
            t.extend(out.unwrap().taps);
        }
        t
    };
    let mut seed = m.new_cache();
    cold_run(0, prefix, &mut seed, false);
    // All cold runs share exactly the same complete serving slices before the suffix.
    let mut before = m.new_cache();
    let taps = cold_run(0, prefix, &mut before, true);
    let restored =
        Cache::from_blocks(&m.cfg, &states(&m.cfg, &seed, &segments(prefix, chunk))).unwrap();
    for &n in suffixes {
        let end = prefix + n;
        let label = format!("spans, full lookback at {prefix}, {n}-token suffix");
        let mut cold = before.clone();
        let mut cold_taps = taps.clone();
        cold_taps.extend(cold_run(prefix, end, &mut cold, true));
        cold_taps.retain(|(pos, a)| *pos + i64::from(a.shape()[1]) > end.saturating_sub(w) as i64);
        let mut hit = restored.clone();
        let local = RowSpan::clip(&spans, 0, end).unwrap();
        let lookback = Some(if n == 0 { prefix + 1 } else { prefix });
        let out = replay_in_with_lookback(
            &m,
            &tokens[..end],
            &local,
            &mut hit,
            &comm,
            true,
            false,
            chunk,
            lookback,
        )
        .unwrap();
        assert_cache_eq(&label, &hit, &cold);
        assert_eq!(out.taps.len(), cold_taps.len(), "{label}");
        for ((h_pos, h), (c_pos, c)) in out.taps.iter().zip(&cold_taps) {
            assert_eq!(h_pos, c_pos, "{label}");
            assert_bits(&label, h, c);
        }
        let cold_logits = m.decode(tokens[end], &mut cold, &comm).unwrap().0;
        let hit_logits = m.decode(tokens[end], &mut hit, &comm).unwrap().0;
        assert_bits(
            &format!("{label}: first decode logits"),
            &hit_logits,
            &cold_logits,
        );
    }
}

/// The bounded replay (window lookback, from s = P - window) seeds its Engram history with the spans' mask: a span
/// ending just before s changes the replay, and the seeded history and the replay's Engram ids are the masked hash
/// of the whole prompt's. A span wholly before the seeded positions changes nothing, and a span across s acts as its
/// part from s on (its rows before s are not replayed; the masked s blocks every lookback into the seed).
#[test]
fn bounded_replay_seed_masks_spans() {
    let _gpu = leo_mlx::test::gpu_lock();
    let mut g = plain();
    let m = with_bias_vl(&mut g, &BiasVl::Same);
    let comm = Identity::new(1, 2);
    let (chunk, prefix) = (256, 512);
    let s = prefix - m.cfg.window();
    let end = prefix + 40;
    let tokens = token_ids(end, 63, m.cfg.vocab());
    let other = token_ids(end, 64, m.cfg.vocab());
    let mut seed = m.new_cache();
    let blocks = run_in(&m, &tokens[..prefix], &mut seed, &comm, false, true, chunk)
        .unwrap()
        .blocks;
    let restored = Cache::from_blocks(&m.cfg, &states(&m.cfg, &seed, &blocks)).unwrap();
    let replay = |spans: &[RowSpan]| {
        let mut c = restored.clone();
        replay_in_with_lookback(
            &m,
            &tokens[..end],
            spans,
            &mut c,
            &comm,
            false,
            false,
            chunk,
            None,
        )
        .unwrap();
        c
    };
    let text = replay(&[]);
    let before = spans_of(&m, &other, &[(s - 6, s - 1)]);
    let seeded = replay(&before);
    assert_ne!(
        seeded.digest(),
        text.digest(),
        "the seed's mask reached the replay"
    );
    let eng = &m.prefill.engram;
    let history = eng.seed_history(&tokens[..s], &before).unwrap();
    assert_eq!(history.len(), 3, "the reduced model's Engram history");
    assert_eq!(history[..2], [-1, -1]);
    assert_ne!(history[2], -1);
    let mut mask = vec![false; end];
    mask[s - 6..s - 1].fill(true);
    let (all, _) = eng.hash_masked(&tokens[..end], None, Some(&mask)).unwrap();
    let (tail, _) = eng.hash(&tokens[s..end], Some(&history)).unwrap();
    for (all, tail) in all.iter().zip(&tail) {
        assert_eq!(&all[s * (all.len() / end)..], tail, "replay Engram ids");
    }
    let far = replay(&spans_of(&m, &other, &[(s - 20, s - 10)]));
    assert_cache_eq("a span before the seeded positions", &far, &text);
    let across = replay(&spans_of(&m, &other, &[(s - 2, s + 8)]));
    let from_s = replay(&spans_of(&m, &other, &[(s, s + 8)]));
    assert_cache_eq("a span across the replay start", &across, &from_s);
    assert_ne!(across.digest(), text.digest());
}

#[test]
fn capture_ranges_leave_cold_cache_and_taps_unchanged() {
    let _gpu = leo_mlx::test::gpu_lock();
    let m = plain();
    let comm = Identity::new(1, 2);
    let chunk = 256;
    let tokens = token_ids(3 * chunk + 65, 7, m.cfg.vocab());
    let mut cold = m.new_cache();
    let mut captured = m.new_cache();
    let a = run_in(&m, &tokens, &mut cold, &comm, true, false, chunk).unwrap();
    let b = run_in(&m, &tokens, &mut captured, &comm, true, true, chunk).unwrap();
    assert_cache_eq("capture on vs off", &captured, &cold);
    assert_eq!(a.taps.len(), b.taps.len());
    for ((s, a), (t, b)) in a.taps.iter().zip(&b.taps) {
        assert_eq!(s, t);
        assert_bits("capture on vs off taps", a, b);
    }
    assert!(a.blocks.is_empty());
    assert_eq!(
        b.blocks,
        (0..3)
            .map(|i| BlockRange {
                start: i * chunk,
                end: (i + 1) * chunk
            })
            .collect::<Vec<_>>()
    );
}

/// Aligned: replay only, exactly one window (including the repeated replay),
/// and crossing a block. The long test sweeps both prefixes at all lengths.
#[test]
fn bounded_replay_preserves_global_prefix() {
    bounded_replay_at(512, |w, chunk| vec![0, w, chunk + 1]);
}

/// Partial: no suffix, one token and both sides of the window boundary,
/// including completing the partial block. The long test adds the other lengths.
#[test]
fn bounded_replay_preserves_partial_prefix() {
    bounded_replay_at(512 + PREFIX_UNIT, |w, _| vec![0, 1, w - 1, w + 1]);
}

#[test]
#[ignore = "check-long: every bounded replay suffix at both prefix alignments"]
fn bounded_replay_preserves_global_prefix_long() {
    for prefix in [512, 512 + PREFIX_UNIT] {
        bounded_replay_at(prefix, |w, chunk| vec![0, 1, w - 1, w, w + 1, chunk + 1]);
    }
}

fn bounded_replay_at(prefix: usize, suffixes: fn(usize, usize) -> Vec<usize>) {
    let _gpu = leo_mlx::test::gpu_lock();
    let m = plain();
    let comm = Identity::new(1, 2);
    let chunk = 256;
    let w = m.cfg.window();
    let tokens = token_ids(prefix + chunk + 2, 31, m.cfg.vocab());
    let mut cold = m.new_cache();
    run_in(&m, &tokens[..prefix], &mut cold, &comm, false, true, chunk).unwrap();
    let ranges = segments(prefix, chunk);
    let blocks = states(&m.cfg, &cold, &ranges);
    let referenced: Vec<_> = ranges.iter().map(|&b| read(&cold, b)).collect();
    let restored = Cache::from_blocks(&m.cfg, &blocks).unwrap();
    assert!(restored.layers.iter().all(|l| l.offset as usize == prefix
        && l.window.shape()[1] == 0
        && l.pend_kv.shape()[1] == 0
        && l.pend_gate.shape()[1] == 0
        && l.history.shape()[1] == 0));
    assert!(Cache::from_blocks(&m.cfg, &blocks[1..]).is_err());

    let dim = m.cfg.dim();
    let s = prefix - w;
    for n in suffixes(w, chunk) {
        let end = prefix + n;
        let mut cache = restored.clone();
        for (&b, want) in ranges.iter().zip(&referenced) {
            assert_eq!(&read(&cache, b), want);
        }
        let out = replay_in(&m, &tokens[..end], &mut cache, &comm, true, true, chunk).unwrap();
        let ranges_expected: Vec<_> = (prefix / chunk..end / chunk)
            .map(|i| BlockRange {
                start: i * chunk,
                end: (i + 1) * chunk,
            })
            .collect();
        assert_eq!(out.blocks, ranges_expected, "{n} suffix tokens at {prefix}");
        assert_tap_groups(&out.taps, s, prefix, end, chunk, w, dim);
        if !out.blocks.is_empty() {
            let new_block = out.blocks[0];
            let b = BlockState::from_bytes(
                &m.cfg,
                new_block.start,
                new_block.end,
                &read(&cache, new_block),
            )
            .unwrap();
            let all = [&blocks[..prefix / chunk], &[b]].concat();
            let all_restored = Cache::from_blocks(&m.cfg, &all).unwrap();
            assert_eq!(read(&all_restored, new_block), read(&cache, new_block));
        }
        for l in &cache.layers {
            assert_eq!(l.offset as usize, end);
            assert_eq!(l.window.shape()[1] as usize, w);
            let global = end.checked_div(l.ratio).unwrap_or(0);
            let pending = end.checked_rem(l.ratio).unwrap_or(0);
            assert_eq!(l.kv.rows() as usize, global);
            assert_eq!(l.index_k.rows() as usize, global);
            assert_eq!(l.pend_kv.shape()[1] as usize, pending);
            assert_eq!(l.pend_gate.shape()[1] as usize, pending);
            if n == 0 {
                assert!(
                    l.kv.capacity_rows().is_none() && l.index_k.capacity_rows().is_none(),
                    "replay-only grew a global slot"
                );
            }
        }
        let (ids, history) = m.prefill.engram.hash(&tokens[..end], None).unwrap();
        let seed = m.prefill.engram.seed_history(&tokens[..s], &[]).unwrap();
        let (replay_ids, replay_history) =
            m.prefill.engram.hash(&tokens[s..end], Some(&seed)).unwrap();
        for (all, tail) in ids.iter().zip(&replay_ids) {
            assert_eq!(
                &all[s * (all.len() / end)..],
                tail,
                "replay used different Engram IDs"
            );
        }
        assert_eq!(replay_history, history);
        assert_eq!(cache.layers[0].history.to_vec::<i64>().unwrap(), history);
        for (&b, want) in ranges.iter().zip(&referenced) {
            assert_eq!(
                &read(&cache, b),
                want,
                "{n} suffix tokens changed cached global rows"
            );
        }
        if n == w {
            let mut again = restored.clone();
            let repeated =
                replay_in(&m, &tokens[..end], &mut again, &comm, true, false, chunk).unwrap();
            assert_cache_eq("repeated replay", &cache, &again);
            assert_bits("repeated replay taps", &out.taps[0].1, &repeated.taps[0].1);
        }
        let logits = m.decode(tokens[end], &mut cache, &comm).unwrap().0;
        leo_mlx::eval(&[&logits]).unwrap();
        for (&b, want) in ranges.iter().zip(&referenced) {
            assert_eq!(&read(&cache, b), want, "decode changed cached global rows");
        }
    }
}

/// Five grid pieces after an off-grid hit, in slices of 4 + 1 and of 3 + 2 pieces.
#[test]
fn slice_ends_after_an_off_grid_hit_change_nothing() {
    slice_ends_after_an_off_grid_hit(256);
}

#[test]
#[ignore = "check-long: five pieces after an off-grid hit on the production grid"]
fn slice_ends_after_an_off_grid_hit_change_nothing_long() {
    slice_ends_after_an_off_grid_hit(PREFIX_BLOCK);
}

/// As serving runs them (capture and taps on, the first slice carrying the second's first Engram reads), the two cuts
/// give the same bytes: every cache slot, the captured blocks, the taps (all a drafter is primed from) and the first
/// decode's logits.
fn slice_ends_after_an_off_grid_hit(chunk: usize) {
    let _gpu = leo_mlx::test::gpu_lock();
    let m = plain();
    let comm = Identity::new(1, 2);
    let (prefix, end) = (2 * chunk + chunk / 2, 6 * chunk + chunk / 2);
    let tokens = token_ids(end + 1, 71, m.cfg.vocab());
    let mut seed = m.new_cache();
    run_in(&m, &tokens[..prefix], &mut seed, &comm, false, false, chunk).unwrap();
    let restored =
        Cache::from_blocks(&m.cfg, &states(&m.cfg, &seed, &segments(prefix, chunk))).unwrap();
    let from = (end - m.cfg.window()) as i64;
    let sliced = |cut: usize| {
        let mut cache = restored.clone();
        let next = &tokens[cut..end.min(cut + 2 * chunk)];
        let mut out = crate::with_prefill_next(Some(next), || {
            replay_in(&m, &tokens[..cut], &mut cache, &comm, true, true, chunk).unwrap()
        });
        let rest = run_in(&m, &tokens[cut..end], &mut cache, &comm, true, true, chunk).unwrap();
        out.taps.extend(rest.taps);
        out.taps
            .retain(|(pos, a)| *pos + i64::from(a.shape()[1]) > from);
        out.blocks.extend(rest.blocks);
        (cache, out)
    };
    let (mut four, want) = sliced(6 * chunk);
    let (mut three, got) = sliced(5 * chunk);
    assert_cache_eq("3 + 2 pieces", &three, &four);
    assert_eq!(three.digest(), four.digest());
    assert_eq!(want.blocks.len(), 4);
    assert_eq!(got.blocks, want.blocks);
    for &b in &want.blocks {
        assert_eq!(read(&three, b), read(&four, b));
    }
    assert!(!want.taps.is_empty());
    assert_eq!(got.taps.len(), want.taps.len());
    for ((s, a), (t, b)) in got.taps.iter().zip(&want.taps) {
        assert_eq!(s, t);
        assert_bits("taps", a, b);
    }
    let a = m.decode(tokens[end], &mut three, &comm).unwrap().0;
    let b = m.decode(tokens[end], &mut four, &comm).unwrap().0;
    assert_bits("first decode logits", &a, &b);
}

#[test]
fn future_global_and_index_rows_do_not_affect_earlier_replay_taps() {
    let _gpu = leo_mlx::test::gpu_lock();
    let m = plain();
    let comm = Identity::new(1, 2);
    let chunk = 256;
    let prefix = 3 * chunk;
    let w = m.cfg.window();
    let tokens = token_ids(prefix, 41, m.cfg.vocab());
    let mut cold = m.new_cache();
    let out = run_in(&m, &tokens, &mut cold, &comm, false, true, chunk).unwrap();
    let blocks = states(&m.cfg, &cold, &out.blocks);
    let restored = Cache::from_blocks(&m.cfg, &blocks).unwrap();
    let first = 8;
    let tap_rows =
        |a: &Array, lo, hi| ops::slice(a, &[0, lo, 0], &[1, hi, a.shape()[2]], &[1, 1, 1]).unwrap();
    for lookback in [w, chunk + w] {
        let replay = |c: &mut Cache| {
            replay_in_with_lookback(
                &m,
                &tokens,
                &[],
                c,
                &comm,
                true,
                false,
                chunk,
                Some(lookback),
            )
            .unwrap()
        };
        let clean = replay(&mut restored.clone());
        assert_tap_groups(
            &clean.taps,
            prefix - lookback,
            prefix,
            prefix,
            chunk,
            w,
            m.cfg.dim(),
        );
        let (start, clean) = &clean.taps[0];
        let len = clean.shape()[1];
        for index in [false, true] {
            let mut poison = restored.clone();
            for lc in &mut poison.layers {
                if lc.ratio == 0 {
                    continue;
                }
                // Poison only rows strictly after the first queries with taps. For the longer
                // lookback those rows are also future to the preceding replay chunk.
                let future = (*start as usize + first as usize) / lc.ratio;
                let slot = if index { &mut lc.index_k } else { &mut lc.kv };
                let shape = slot.view().shape();
                let mut raw = slot.view().to_vec::<u8>().unwrap();
                raw[future * shape[2] as usize..].fill(0);
                slot.set(Array::from_slice(&raw, &shape));
            }
            let poisoned_blocks: Vec<_> = out.blocks.iter().map(|&b| read(&poison, b)).collect();
            let poisoned = replay(&mut poison);
            let changed = &poisoned.taps[0].1;
            assert_bits(
                "future global or index rows leaked into replay",
                &tap_rows(changed, 0, first),
                &tap_rows(clean, 0, first),
            );
            let raw = |a| crate::cache::host_bytes(&tap_rows(a, first, len)).unwrap();
            assert_ne!(
                raw(changed),
                raw(clean),
                "poison did not affect later queries (lookback={lookback}, index={index})"
            );
            for (&block, bytes) in out.blocks.iter().zip(&poisoned_blocks) {
                assert_eq!(
                    &read(&poison, block),
                    bytes,
                    "replay changed the poisoned global rows"
                );
            }
        }
    }
}

#[test]
fn dspark_start_and_join_from_replayed_taps() {
    let _gpu = leo_mlx::test::gpu_lock();
    let m = plain();
    let comm = Identity::new(1, 2);
    let d = load_draft(&m);
    let chunk = 256;
    let tokens = token_ids(chunk + 29, 67, m.cfg.vocab());
    let mut cache = m.new_cache();
    let out = run_in(&m, &tokens[..chunk], &mut cache, &comm, false, true, chunk).unwrap();
    let blocks = states(&m.cfg, &cache, &out.blocks);
    for end in [chunk, chunk + 28] {
        let mut start_cache = Cache::from_blocks(&m.cfg, &blocks).unwrap();
        let out = replay_in(
            &m,
            &tokens[..end],
            &mut start_cache,
            &comm,
            true,
            false,
            chunk,
        )
        .unwrap();
        let mut join_cache = start_cache.clone();
        let prompt = &tokens[..=end];
        let mut start = Cycle::start(
            &m,
            &d,
            &mut start_cache,
            prompt,
            &out.taps,
            1,
            &[],
            Sampling::Greedy,
            &comm,
        )
        .unwrap();
        let mut join = Cycle::join(
            &m,
            &d,
            &join_cache,
            prompt,
            &out.taps,
            1,
            &[],
            Sampling::Greedy,
        )
        .unwrap();
        let lim = Limits {
            max_emit: 3,
            stop: &|_| false,
        };
        assert_eq!(
            start
                .step(&m, &d, &mut start_cache, &lim, &comm)
                .unwrap()
                .tokens
                .len(),
            2
        );
        assert_eq!(
            join.step(&m, &d, &mut join_cache, &lim, &comm)
                .unwrap()
                .tokens
                .len(),
            1
        );
    }
}

#[test]
fn read_completed_blocks_after_growth() {
    let _gpu = leo_mlx::test::gpu_lock();
    let cfg = Config::from_dir(&leo_paths::model_meta()).unwrap();
    let mut cache = Cache::new(&cfg);
    check_layout(&cfg, PREFIX_BLOCK).unwrap();
    check_unit(&cfg).unwrap();
    assert!(check_layout(&cfg, PREFIX_BLOCK + 1).is_err());
    assert_eq!(
        BlockState::byte_len(&cfg, 0, PREFIX_BLOCK).unwrap(),
        3_645_440
    );
    let mut immediate = Vec::new();
    for block in 0..4 {
        let b = BlockRange {
            start: block * PREFIX_BLOCK,
            end: (block + 1) * PREFIX_BLOCK,
        };
        let mut want = Vec::new();
        for (layer, lc) in cache.layers.iter_mut().enumerate() {
            lc.offset = b.end as i32;
            if lc.ratio == 0 {
                continue;
            }
            let (lo, hi) = row_range(b.start, b.end, lc.ratio).unwrap();
            for (i, slot) in [&mut lc.kv, &mut lc.index_k].into_iter().enumerate() {
                let width = slot.view().shape()[2];
                let before = slot.capacity_rows();
                let raw: Vec<u8> = (0..(hi - lo) * width)
                    .map(|j| ((j as usize + layer * 7 + i * 23 + block * 41) % 251) as u8)
                    .collect();
                let a = Array::from_slice(&raw, &[1, hi - lo, width]);
                slot.append(&a, lo).unwrap();
                assert!(
                    slot.capacity_rows() > before,
                    "test needs another growth buffer"
                );
                want.extend(raw);
            }
        }
        assert_eq!(read(&cache, b), want);
        immediate.push((b, want));
    }
    let mut blocks = Vec::new();
    for (b, want) in immediate {
        assert_eq!(read(&cache, b), want);
        for bad in [
            &want[..want.len() - 1],
            &[want.as_slice(), &[0]].concat()[..],
        ] {
            assert!(BlockState::from_bytes(&cfg, b.start, b.end, bad).is_err());
            assert!(
                BlockState::from_bytes_prefix(&cfg, b.start, b.end, b.start + PREFIX_UNIT, bad)
                    .is_err()
            );
        }
        for keep in [b.start, b.start + 1, b.end + PREFIX_UNIT] {
            assert!(BlockState::from_bytes_prefix(&cfg, b.start, b.end, keep, &want).is_err());
        }
        for end in [b.start + PREFIX_UNIT, b.end - PREFIX_UNIT, b.end] {
            let partial = BlockState::from_bytes_prefix(&cfg, b.start, b.end, end, &want).unwrap();
            assert_eq!(partial.end, end);
            blocks.push(partial);
            let restored = Cache::from_blocks(&cfg, &blocks).unwrap();
            assert_eq!(
                restored.read_block_bytes(b.start, end).unwrap(),
                cache.read_block_bytes(b.start, end).unwrap(),
            );
            if end != b.end {
                blocks.pop();
            }
        }
    }
    assert!(cache.read_block_bytes(1, PREFIX_BLOCK).is_err());
    assert!(cache.read_block_bytes(0, 5 * PREFIX_BLOCK).is_err());
    let layer = cache.layers.iter_mut().find(|l| l.ratio > 0).unwrap();
    layer.kv.truncate(1).unwrap();
    assert!(cache.read_block_bytes(0, PREFIX_BLOCK).is_err());
}

#[test]
#[ignore = "check-long: production 4096-token cold and bounded replay chunks"]
fn replay_and_capture_on_the_production_grid() {
    let _gpu = leo_mlx::test::gpu_lock();
    let m = plain();
    let comm = Identity::new(1, 2);
    let tokens = token_ids(2 * PREFIX_BLOCK + 1, 17, m.cfg.vocab());
    let mut cold = m.new_cache();
    let out = m
        .prefill_capture(&tokens[..PREFIX_BLOCK], &mut cold, &comm, false)
        .unwrap();
    let blocks = states(&m.cfg, &cold, &out.blocks);
    let mut cache = Cache::from_blocks(&m.cfg, &blocks).unwrap();
    let replay = m
        .prefill_replay(&tokens, &mut cache, &comm, true, true)
        .unwrap();
    assert_eq!(
        replay.blocks,
        [BlockRange {
            start: PREFIX_BLOCK,
            end: 2 * PREFIX_BLOCK
        }]
    );
    let w = m.cfg.window();
    assert_tap_groups(
        &replay.taps,
        PREFIX_BLOCK - w,
        PREFIX_BLOCK,
        tokens.len(),
        PREFIX_BLOCK,
        w,
        m.cfg.dim(),
    );
    assert_eq!(read(&cache, out.blocks[0]), read(&cold, out.blocks[0]));
    use sha2::{Digest, Sha256};
    // Reduced-model Identity replay at P=4096, recorded before allowing off-grid hits.
    assert_eq!(
        hex::encode(cache.digest()),
        "af67eaf6f0259cbe6446843d4b2f8e81ee4e23735b1c0ed415165811f3ce47a2",
        "on-grid cache bytes",
    );
    for ((start, tap), (pos, sha)) in replay.taps.iter().zip([
        (
            4096,
            "eed75b51865e1f1b3256acbbb6843aeec0906de8f5ea38d6f4e633555b38118d",
        ),
        (
            8192,
            "875a74dbb9cf97e3003a474acf19085351513d7403b87af467226a29790331f5",
        ),
    ]) {
        assert_eq!(*start, pos);
        assert_eq!(
            hex::encode(Sha256::digest(crate::cache::host_bytes(tap).unwrap())),
            sha,
            "on-grid tap bytes at {start}"
        );
    }

    // A second request restored 640 rows of the next block. Completing that block must
    // capture it (including its restored rows), not a relative 4096 rows from the hit point.
    let prefix = PREFIX_BLOCK + 5 * PREFIX_UNIT;
    m.prefill_capture(&tokens[PREFIX_BLOCK..prefix], &mut cold, &comm, false)
        .unwrap();
    let ranges = segments(prefix, PREFIX_BLOCK);
    let mut cache = Cache::from_blocks(&m.cfg, &states(&m.cfg, &cold, &ranges)).unwrap();
    let off_grid = m
        .prefill_replay(&tokens, &mut cache, &comm, true, true)
        .unwrap();
    assert_eq!(off_grid.blocks, replay.blocks);
    assert_tap_groups(
        &off_grid.taps,
        prefix - w,
        prefix,
        tokens.len(),
        PREFIX_BLOCK,
        w,
        m.cfg.dim(),
    );
    for range in ranges {
        assert_eq!(read(&cache, range), read(&cold, range));
    }
}
