//! Prefills that count their chunks from the hit: the rule, the crossing chunk against an ordinary forward, one call
//! against slices, and what the entries refuse. `chunk` is 256 in the routine tests and the production size in the
//! long ones.

use super::*;
use crate::cache::take_chunk_timings;
use crate::prefill::{replay_hit_in, run_hit_in};

/// The global-only restore at `prefix` of a cold prefill of `tokens[..prefix]` on the `chunk` grid.
fn restored(m: &crate::Model, tokens: &[u32], prefix: usize, chunk: usize) -> Cache {
    let mut cold = m.new_cache();
    for slice in tokens[..prefix].chunks(chunk) {
        run_in(
            m,
            slice,
            &mut cold,
            &Identity::new(1, 2),
            false,
            false,
            chunk,
        )
        .unwrap();
    }
    Cache::from_blocks(&m.cfg, &states(&m.cfg, &cold, &segments(prefix, chunk))).unwrap()
}

fn assert_taps_eq(what: &str, got: &[(i64, Array)], want: &[(i64, Array)]) {
    assert_eq!(got.len(), want.len(), "{what}: tap groups");
    for ((g_pos, g), (w_pos, w)) in got.iter().zip(want) {
        assert_eq!(g_pos, w_pos, "{what}");
        assert_bits(&format!("{what}: taps from {g_pos}"), g, w);
    }
}

#[test]
fn hit_origin_rule() {
    let (b, floor) = (PREFIX_BLOCK, HIT_ORIGIN_MIN);
    let text = |cached, new| hit_origin(cached, cached + new, false);
    let first = floor + PREFIX_UNIT;
    for (what, cached, new) in [
        ("two chunks", first, 2 * b),
        ("a chunk and a part", 129_024, 5000),
        ("the last unit of a block", floor + b - PREFIX_UNIT, 2 * b),
        ("four chunks", 129_024, 3 * b + 2049),
        ("deep", 1_000_064, 2 * b),
    ] {
        assert_eq!(text(cached, new), Some(cached), "{what}");
        assert_eq!(hit_origin(cached, cached + new, true), None, "an image");
    }
    for (what, cached, new) in [
        ("one chunk", first, b),
        ("three chunks", 129_024, 2 * b + 2048),
        ("three whole chunks", 129_024, 3 * b),
        ("a miss", 0, 100 * b),
        ("the floor lies on the block grid", floor, 4 * b),
        ("a unit under the floor", floor - PREFIX_UNIT, 4 * b),
        ("on the block grid", floor + b, 4 * b),
        ("off the unit grid", first + 1, 4 * b),
        ("a token short of a block", first, b - 1),
        ("a full hit", first, 0),
    ] {
        assert_eq!(text(cached, new), None, "{what}");
    }
    let past = hit_origin(first, first - 1, false);
    assert_eq!(past, None, "past the context");
    for off in [128, 1024, 2048, 3968] {
        let cached = 31 * b + off;
        for k in 1..=9 {
            let even = (k % 2 == 0).then_some(cached);
            let odd = (k % 2 == 1).then_some(cached);
            assert_eq!(text(cached, k * b), even, "{off}, {k} blocks");
            assert_eq!(text(cached, k * b + 400), odd, "{off}, {k} blocks and 400");
            assert_eq!(
                text(cached, k * b + 1),
                None,
                "{off}, {k} blocks and a token"
            );
        }
    }
    // The last chunk needs a row per 512 tokens of the context: at the bound, and one token past it.
    for (cached, last, ctx) in [
        (first, 137, 69_897),
        (126_720, 256, 131_072),
        (911_616, 1792, 917_504),
    ] {
        assert_eq!((cached + b + last, last * 512 >= ctx), (ctx, true));
        assert_eq!(hit_origin(cached, ctx, false), Some(cached), "{ctx}");
    }
    for (cached, last, ctx) in [
        (first, 136, 69_896),
        (127_232, 257, 131_585),
        (912_128, 1793, 918_017),
    ] {
        assert_eq!((cached + b + last, last * 512 < ctx), (ctx, true));
        assert_eq!(hit_origin(cached, ctx, false), None, "{ctx}");
    }
}

/// A crossing chunk against the ordinary forward of the same rows from an empty window, which compresses and appends
/// its replay rows too. The hit is restored from the rows that forward wrote, so only the rows the crossing appends
/// differ between the two (and `prefill::attn::tests` has them equal): the cache, taps and next logits are the same
/// bits, and the restored rows are untouched.
fn crossing_equals_ordinary(chunk: usize, prefix: usize) {
    let _gpu = leo_mlx::test::gpu_lock();
    let m = plain();
    let comm = Identity::new(1, 2);
    let w = m.cfg.window();
    let (start, end) = (prefix - w, prefix + chunk);
    let tokens = token_ids(end + 1, 91, m.cfg.vocab());
    let mut ordinary = restored(&m, &tokens, start, chunk);
    let history = m
        .prefill
        .engram
        .seed_history(&tokens[..start], &[])
        .unwrap();
    ordinary.layers[0].history = Array::from_slice(&history, &[1, history.len() as i32]);
    let slice = &tokens[start..end];
    let want = run_in(&m, slice, &mut ordinary, &comm, true, false, w + chunk).unwrap();

    let ranges = segments(prefix, chunk);
    let before: Vec<_> = ranges.iter().map(|&b| read(&ordinary, b)).collect();
    let mut hit = Cache::from_blocks(&m.cfg, &states(&m.cfg, &ordinary, &ranges)).unwrap();
    let prompt = &tokens[..end];
    let got = replay_hit_in(
        &m, prompt, prefix, &mut hit, &comm, true, false, chunk, None,
    )
    .unwrap();
    let label = format!("a hit at {prefix}, {chunk}-token chunks");
    for (&b, want) in ranges.iter().zip(&before) {
        assert_eq!(&read(&hit, b), want, "{label}: restored rows");
    }
    assert_cache_eq(&label, &hit, &ordinary);
    assert_eq!(got.taps.len(), 1);
    assert_eq!(got.taps[0].0, start as i64);
    assert_eq!(got.taps[0].1.shape()[1] as usize, w + chunk);
    assert_taps_eq(&label, &got.taps, &want.taps);
    let logits = |c: &mut Cache| m.decode(tokens[end], c, &comm).unwrap().0;
    assert_bits(
        &format!("{label}: first decode logits"),
        &logits(&mut hit),
        &logits(&mut ordinary),
    );
}

#[test]
fn crossing_equals_the_forward_that_wrote_its_replay_rows() {
    crossing_equals_ordinary(256, 640);
}

/// One prefill after a hit and the ways to run it.
struct Case {
    /// The new tokens.
    new: usize,
    /// None: the window, as serving.
    lookback: Option<usize>,
    /// The new tokens of each call.
    slices: &'static [&'static [usize]],
    /// (first position, rows) of every forward.
    forwards: &'static [(u32, u32)],
}

/// The prefill of a hit at `prefix` in one call and in slices: the same forwards, cache, final taps and captured
/// blocks, which are the absolute ones the suffix completes; the partial block after them is readable, and the
/// restored rows are untouched. Each slice told the next one's tokens carries the reads it starts with.
fn one_call_equals_slices(chunk: usize, prefix: usize, cases: &[Case]) {
    let _gpu = leo_mlx::test::gpu_lock();
    let m = plain();
    let comm = Identity::new(1, 2);
    let w = m.cfg.window();
    let longest = cases.iter().map(|c| c.new).max().unwrap();
    let tokens = token_ids(prefix + longest, 93, m.cfg.vocab());
    let restored = restored(&m, &tokens, prefix, chunk);
    let ranges = segments(prefix, chunk);
    let before: Vec<_> = ranges.iter().map(|&b| read(&restored, b)).collect();
    let staged = || {
        let c = m.prefill.engram.stager().counters();
        c.jobs + c.declined
    };
    for case in cases {
        let end = prefix + case.new;
        let label = format!(
            "{} tokens after {prefix}, lookback {:?}",
            case.new, case.lookback
        );
        let first = |to: usize, cache: &mut Cache| {
            let prompt = &tokens[..to];
            let lookback = case.lookback;
            replay_hit_in(
                &m, prompt, prefix, cache, &comm, true, true, chunk, lookback,
            )
            .unwrap()
        };
        let forwards = || -> Vec<_> {
            let t = take_chunk_timings();
            t.iter().map(|t| (t.ctx_start, t.rows)).collect()
        };
        let mut one = restored.clone();
        let whole = first(end, &mut one);
        assert_eq!(forwards(), case.forwards, "{label}");
        let blocks: Vec<_> = segments(end, chunk)
            .into_iter()
            .filter(|b| b.end > prefix && b.end - b.start == chunk)
            .collect();
        assert_eq!(whole.blocks, blocks, "{label}: captured blocks");
        let (tail, unit) = (end / chunk * chunk, end / PREFIX_UNIT * PREFIX_UNIT);
        if tail < unit {
            let bytes = one.read_block_bytes(tail, unit).unwrap();
            let want = BlockState::byte_len(&m.cfg, tail, unit).unwrap();
            assert_eq!(bytes.len(), want, "{label}: the partial block");
        }
        for (&b, want) in ranges.iter().zip(&before) {
            assert_eq!(&read(&one, b), want, "{label}: restored rows");
        }
        for slices in case.slices {
            assert_eq!(slices.iter().sum::<usize>(), case.new);
            let (mut cache, mut at) = (restored.clone(), prefix);
            let (mut taps, mut blocks, mut ran) = (vec![], vec![], vec![]);
            let jobs = staged();
            for (i, n) in slices.iter().enumerate() {
                let to = at + n;
                let next = slices.get(i + 1).map(|n| &tokens[to..to + n]);
                let out = crate::with_prefill_next(next, || {
                    if i == 0 {
                        return first(to, &mut cache);
                    }
                    let slice = &tokens[at..to];
                    run_hit_in(&m, slice, prefix, &mut cache, &comm, true, true, chunk).unwrap()
                });
                taps.extend(out.taps);
                blocks.extend(out.blocks);
                ran.extend(forwards());
                at = to;
            }
            let label = format!("{label} in slices of {slices:?}");
            assert_eq!(ran, case.forwards, "{label}");
            let reads = case.forwards.len() * m.cfg.engram_layers().len();
            assert_eq!(
                staged() - jobs,
                reads as u64,
                "{label}: a carried read was dropped"
            );
            assert_eq!(blocks, whole.blocks, "{label}: captured blocks");
            assert_cache_eq(&label, &cache, &one);
            taps.retain(|(pos, a)| *pos + i64::from(a.shape()[1]) > (end - w) as i64);
            assert_taps_eq(&label, &taps, &whole.taps);
        }
    }
}

/// Two whole chunks and a tail, in one-chunk slices and with a longer first one.
#[test]
fn hit_replay_in_one_call_equals_slices() {
    let case = Case {
        new: 549,
        lookback: None,
        slices: &[&[256, 256, 37], &[512, 37]],
        forwards: &[(512, 384), (896, 256), (1152, 37)],
    };
    one_call_equals_slices(256, 640, &[case]);
}

/// Exactly one chunk, a one-token tail, and a replay of the whole prefix, whose rows before the last window keep the
/// absolute grid.
#[test]
fn hit_replay_edges_keep_the_cuts() {
    let cases = [
        Case {
            new: 256,
            lookback: None,
            slices: &[],
            forwards: &[(512, 384)],
        },
        Case {
            new: 257,
            lookback: Some(640),
            slices: &[&[256, 1]],
            forwards: &[(0, 256), (256, 256), (512, 384), (896, 1)],
        },
    ];
    one_call_equals_slices(256, 640, &cases);
}

/// The production row counts, where a limit of one chunk's rows in a kernel, the selection or the Engram reads would
/// show: the radix selection, 25,344 routes in one MoE and 4,224 rows per Engram job.
#[test]
#[ignore = "check-long: a crossing chunk of 4224 rows against the ordinary forward and in slices"]
fn crossing_on_the_production_grid() {
    crossing_equals_ordinary(PREFIX_BLOCK, 6144);
    let case = Case {
        new: 4397,
        lookback: None,
        slices: &[&[4096, 301]],
        forwards: &[(6016, 4224), (10_240, 301)],
    };
    one_call_equals_slices(PREFIX_BLOCK, 6144, &[case]);
}

/// The model's entries at the first eligible hit, 65,664 tokens (synthetic global rows, so nothing prefills them), with
/// the shortest last chunk, 137 rows:
/// the probe's one call and serving's two run the same forwards and end alike, and the probe keeps the absolute grid
/// for a lookback under the window and for a suffix a token short of a block.
#[test]
#[ignore = "check-long: the model's hit entries over 65664 restored tokens"]
fn model_entries_count_from_the_first_eligible_hit() {
    let _gpu = leo_mlx::test::gpu_lock();
    let m = plain();
    let comm = Identity::new(1, 2);
    let prefix = HIT_ORIGIN_MIN + PREFIX_UNIT;
    let (first, end) = (prefix + PREFIX_BLOCK, prefix + PREFIX_BLOCK + 137);
    let tokens = token_ids(end, 99, m.cfg.vocab());
    let raw = vec![7; BlockState::byte_len(&m.cfg, 0, prefix).unwrap()];
    let block = BlockState::from_bytes(&m.cfg, 0, prefix, &raw).unwrap();
    let restored = Cache::from_blocks(&m.cfg, &[block]).unwrap();
    let probe = |end: usize, lookback: usize| {
        let mut c = restored.clone();
        let out = m.prefill_replay_window(&tokens[..end], &mut c, &comm, lookback);
        let ran = take_chunk_timings();
        let ran: Vec<_> = ran.iter().map(|t| (t.ctx_start, t.rows)).collect();
        (c, out.unwrap().taps, ran)
    };
    let (one, one_taps, ran) = probe(end, 128);
    assert_eq!(ran, [(65_536, 4224), (69_760, 137)]);

    let mut sliced = restored.clone();
    let prompt = &tokens[..first];
    let a = m.prefill_replay_hit(prompt, prefix, &mut sliced, &comm, true, true);
    let a = a.unwrap();
    let b = m.prefill_hit(&tokens[first..], prefix, &mut sliced, &comm, true, true);
    let b = b.unwrap();
    assert_cache_eq("two calls", &sliced, &one);
    // The last chunk alone holds the last 128 positions. The first call, which sees only its own end, also taps its
    // chunk; those rows leave the draft's rings when the later ones are primed.
    assert_taps_eq("two calls", &b.taps, &one_taps);
    assert_eq!((a.taps.len(), a.taps[0].0), (1, 65_536));
    let block = BlockRange {
        start: 65_536,
        end: 69_632,
    };
    assert_eq!((a.blocks, b.blocks), (vec![block], vec![]));

    let absolute = |tail| [(65_664, 3968), (69_632, tail)];
    let ran = probe(end, 127).2;
    assert_eq!((ran[0], &ran[1..]), ((65_537, 127), &absolute(265)[..]));
    let ran = probe(first - 1, 128).2;
    assert_eq!((ran[0], &ran[1..]), ((65_536, 128), &absolute(127)[..]));
}

/// The entries refuse a hit the rule does not chunk from, a lookback under the window, a cache at another position
/// and a continuation before the replay or off the hit's chunk grid. The cache stays as it was and no Engram read is
/// left staged.
#[test]
fn hit_replay_refuses_a_wrong_origin_untouched() {
    let _gpu = leo_mlx::test::gpu_lock();
    let m = plain();
    let comm = Identity::new(1, 2);
    let (chunk, prefix) = (256, 640);
    let tokens = token_ids(prefix + 3 * chunk, 95, m.cfg.vocab());
    let at = |p| restored(&m, &tokens, p, chunk);
    let (hit, on_grid, ahead) = (at(prefix), at(512), at(prefix + chunk));
    let untouched = |what: &str, cache: &Cache, run: &dyn Fn(&mut Cache) -> Result<Prefilled>| {
        let mut c = cache.clone();
        assert!(run(&mut c).is_err(), "{what}");
        assert_cache_eq(what, &c, cache);
        assert_eq!(m.prefill.engram.stager().untaken(), 0, "{what}");
    };
    let end = prefix + 2 * chunk;
    for (what, cache, origin, end, lookback) in [
        ("another origin", &hit, prefix + PREFIX_UNIT, end, None),
        ("an on-grid hit", &on_grid, 512, end, None),
        ("a short suffix", &hit, prefix, prefix + chunk - 1, None),
        ("a full hit", &hit, prefix, prefix, None),
        ("a short lookback", &hit, prefix, end, Some(127)),
        ("no lookback", &hit, prefix, end, Some(0)),
    ] {
        untouched(what, cache, &|c| {
            let prompt = &tokens[..end];
            replay_hit_in(&m, prompt, origin, c, &comm, true, true, chunk, lookback)
        });
    }
    // One chunk and one token past the hit: a prefill that has ended.
    let mut ended = hit.clone();
    let prompt = &tokens[..prefix + chunk + 1];
    replay_hit_in(
        &m, prompt, prefix, &mut ended, &comm, false, false, chunk, None,
    )
    .unwrap();
    let mut running = hit.clone();
    let prompt = &tokens[..prefix + chunk];
    replay_hit_in(
        &m,
        prompt,
        prefix,
        &mut running,
        &comm,
        false,
        false,
        chunk,
        None,
    )
    .unwrap();
    untouched("a second replay", &running, &|c| {
        let origin = prefix + chunk;
        replay_hit_in(&m, &tokens, origin, c, &comm, true, true, chunk, None)
    });
    for (what, cache, origin, n) in [
        ("before the replay", &hit, prefix, chunk),
        ("a restored cache", &ahead, prefix, chunk),
        ("off the hit's grid", &ended, prefix, chunk),
        ("an on-grid origin", &running, 512, chunk),
        ("no token", &running, prefix, 0),
    ] {
        untouched(what, cache, &|c| {
            let from = usize::try_from(crate::decode::position(c)?)?;
            let slice = &tokens[from..from + n];
            run_hit_in(&m, slice, origin, c, &comm, true, true, chunk)
        });
    }
    // The model's entries add the depth floor.
    let long = token_ids(prefix + PREFIX_BLOCK, 96, m.cfg.vocab());
    untouched("a shallow hit", &hit, &|c| {
        m.prefill_replay_hit(&long, prefix, c, &comm, true, true)
    });
    untouched("a shallow continuation", &running, &|c| {
        m.prefill_hit(&long[..chunk], prefix, c, &comm, true, true)
    });
}

/// DSpark starts and joins from the taps of a crossing chunk alone: one group of a window and a chunk. (Slices leave the
/// taps and cache of one call, [`one_call_equals_slices`].)
#[test]
fn dspark_starts_from_crossing_taps() {
    let _gpu = leo_mlx::test::gpu_lock();
    let m = plain();
    let comm = Identity::new(1, 2);
    let d = load_draft(&m);
    let (chunk, prefix) = (256, 640);
    let end = prefix + chunk;
    let prompt = token_ids(end + 1, 97, m.cfg.vocab());
    let mut cache = restored(&m, &prompt, prefix, chunk);
    let ctx = &prompt[..end];
    let out = replay_hit_in(&m, ctx, prefix, &mut cache, &comm, true, false, chunk, None);
    let taps = out.unwrap().taps;
    assert_eq!(taps.len(), 1);
    assert_eq!(taps[0].0 as usize, prefix - m.cfg.window());
    let mut rings = d.rings();
    d.prime(&mut rings, &taps[0].1, taps[0].0).unwrap();
    assert_eq!(rings.offset(), end as i64);

    let lim = Limits {
        max_emit: 3,
        stop: &|_| false,
    };
    let mut joined = cache.clone();
    let (at, g) = (&[], Sampling::Greedy);
    let mut join = Cycle::join(&m, &d, &joined, &prompt, &taps, 1, at, g).unwrap();
    let (at, g) = (&[], Sampling::Greedy);
    let mut start = Cycle::start(&m, &d, &mut cache, &prompt, &taps, 1, at, g, &comm).unwrap();
    let start = start.step(&m, &d, &mut cache, &lim, &comm).unwrap();
    let join = join.step(&m, &d, &mut joined, &lim, &comm).unwrap();
    assert_eq!((start.tokens.len(), join.tokens.len()), (2, 1));
    assert_eq!(start.tokens[0], join.tokens[0]);
}
