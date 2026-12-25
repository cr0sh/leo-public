//! Interleaving and batching through the engine (GPU, the reduced model as rank 1 of 2, the real 4096-token prefill
//! grid):
//! - `interleaved_requests_equal_running_alone`: plain requests through the engine's rank 0 (`run_leader`, a
//!   stand-in rank 1), greedy, sampled, and a context of two blocks + 130 tokens (prefilled in slices between the
//!   others' decode steps), run one at a time and then two at once: two decoding plain requests decode in batched
//!   steps of 2 rows, whose rows kernels give each row the single step's bits on this model, so the same tokens,
//!   logprob bits and final cache digests (taken at the prefix-cache insert).
//! - `top_logprobs_do_not_change_plain_batches`: request alternatives in only one row of a plain batch, without
//!   changing the emitted tokens, selected logprobs, cache digests or tick schedule.
//! - `stop_mid_batch_keeps_the_cache`: a stop id ends a request in the middle of a batched step: the same tokens and
//!   final cache as alone (the lookahead step undone on the batched path).
//! - `four_at_once_batch_deterministically`: four at once decode in groups of 3 and 4 (the wide tiles, which round
//!   otherwise than the single step on these random weights): every request completes, its cache ends where alone,
//!   and a rerun is bit-identical.
//! - `sliced_prefill_keeps_the_cache_and_taps`: a DSpark model's prefill of that context in grid slices, with another
//!   sequence's prefill between them, leaves the cache digest and the prompt taps (positions and bytes) of one call,
//!   and the d5 decode from it (greedy and sampled) gives the same tokens and logprob bits.
//!
//! Missing data fails.

use std::collections::HashMap;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use leo_engine::control::{Conn, Recv, Work, hello_follower};
use leo_engine::vision::ImageSpan;
use leo_engine::{Control, Event, Hello, Hit, PrefixCache, Request, SamplingParams, StepModel};
use leo_model::PREFIX_BLOCK;
use leo_model::fixtures::{WholeHead, token_ids as prompt};
use leo_rank::rank::{
    DEFAULT_SERVE_MODE, RankCache, RankModel, SpecRun, decode_model, decode_params, spec_generate,
};
use leo_tp::Identity;

#[allow(dead_code)]
mod common;

use common::Fixture;

fn setup() -> Fixture {
    let ddir = leo_paths::test_draft();
    leo_mlx::test::require_weights(&ddir);
    common::target_and_draft(&ddir)
}

/// Two short requests (greedy and sampled) go through real plain decode with and without
/// interleaving. Keep exact output and final-cache equality; the long tier exercises a
/// multi-block prefill interleaved with decode, and groups of three and four.
#[test]
fn interleaved_requests_equal_running_alone() {
    let _g = leo_mlx::test::gpu_lock();
    let m = leo_model::fixtures::Weights::reduced()
        .unwrap()
        .model(1)
        .unwrap();
    let comm = Identity::new(1, 2);
    let mut model = RankModel::new(&m, &comm).with_idle_memory(0, None, 0);
    let reqs = [
        request(1, prompt(44, 1, m.cfg.vocab()), 3, 0.0, 0),
        request(2, prompt(46, 2, m.cfg.vocab()), 3, 0.8, 5),
    ];
    let alone = run_engine(&mut model, &reqs, 1);
    assert!(alone.groups().is_empty());
    let together = run_engine(&mut model, &reqs, 2);
    assert!(together.groups().contains(&2));
    for r in &reqs {
        assert_eq!(alone.outs[&r.id].len(), r.params.max_tokens as usize);
        assert_eq!(together.outs[&r.id], alone.outs[&r.id]);
        assert_eq!(together.caches[&r.id], alone.caches[&r.id]);
    }
}

/// No prefix caching, but the digest and position of every request's final cache, taken at its insert.
#[derive(Default)]
struct Digests(Arc<Mutex<Caches>>);

/// Per request: its final cache's digest and position.
type Caches = HashMap<u64, ([u8; 32], usize)>;

impl PrefixCache<RankCache> for Digests {
    fn plan(&mut self, _ctx: &[u32], _images: &[ImageSpan]) -> anyhow::Result<u32> {
        Ok(0)
    }
    fn restore(
        &mut self,
        _id: u64,
        _ctx: &[u32],
        _images: &[ImageSpan],
        planned: u32,
    ) -> anyhow::Result<Option<Hit<RankCache>>> {
        anyhow::ensure!(planned == 0, "no prefix cache");
        Ok(None)
    }
    fn insert(
        &mut self,
        id: u64,
        ctx: &[u32],
        _images: &[ImageSpan],
        c: &RankCache,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            c.prefilled == ctx,
            "request {id}: the cache holds another context"
        );
        self.0
            .lock()
            .unwrap()
            .insert(id, (c.cache.digest(), c.position()?));
        Ok(())
    }
}

/// Per request: (token, logprob bits) per step.
type Outs = HashMap<u64, Vec<(u32, u32)>>;

/// What one engine run reported: each request's output, the final caches' digests and positions, and the work of
/// every tick.
struct Run {
    outs: Outs,
    caches: Caches,
    works: Vec<Work>,
}

impl Run {
    /// The sizes of the batched decode groups (ticks of two or more ids), in order.
    fn groups(&self) -> Vec<usize> {
        self.works
            .iter()
            .filter_map(|w| match w {
                Work::Decode { ids } if ids.len() >= 2 => Some(ids.len()),
                _ => None,
            })
            .collect()
    }
}

/// `reqs`, all submitted first, through the engine's rank 0 on `model` (up to `cap` at once); rank 1 is a stand-in
/// that answers the Hello and records the ticks' work.
fn run_engine(model: &mut RankModel<'_>, reqs: &[Request], cap: usize) -> Run {
    run_engine_with_prefill(model, reqs, cap, usize::MAX)
}

fn run_engine_with_prefill(
    model: &mut RankModel<'_>,
    reqs: &[Request],
    cap: usize,
    from: usize,
) -> Run {
    run_engine_late(model, reqs, cap, from, 0, None)
}

/// [`run_engine_with_prefill`] with `priority_slots` places beyond `cap` for negative priorities, and `late`:
/// a request submitted once the engine has run `after` ticks of `reqs`, its output reported with theirs.
fn run_engine_late(
    model: &mut RankModel<'_>,
    reqs: &[Request],
    cap: usize,
    from: usize,
    priority_slots: usize,
    late: Option<(Request, usize)>,
) -> Run {
    let ticks = Arc::new(AtomicUsize::new(0));
    let counted = ticks.clone();
    let hello = Hello::new([7; 32], [9; 32], "test-build");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let h1 = hello.clone();
    let follower = std::thread::spawn(move || {
        let (s, _) = listener.accept().unwrap();
        let mut conn = Conn::new(s).unwrap();
        hello_follower(&mut conn, &h1).unwrap();
        let mut works = vec![];
        loop {
            match common::recv(&mut conn) {
                Recv::Msg(Control::Tick(t)) => {
                    works.push(t.work);
                    counted.store(works.len(), Ordering::Relaxed);
                }
                Recv::Msg(Control::Shutdown) | Recv::Eof => return works,
                Recv::Msg(other) => panic!("{other:?}"),
            }
        }
    });
    let (handle, inbox) = common::open_channel(cap);
    let inbox = inbox
        .with_priority_slots(priority_slots)
        .with_prefill_batching(from, PREFIX_BLOCK);
    let mut rxs: Vec<_> = reqs
        .iter()
        .map(|r| (r.id, handle.submit(r.clone())))
        .collect();
    let late = late.map(|(r, after)| {
        let id = r.id;
        let handle = handle.clone();
        let t = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
            while ticks.load(Ordering::Relaxed) < after {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the engine did not run"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let mut rx = handle.submit(r);
            let mut tokens = vec![];
            loop {
                match rx.blocking_recv().expect("the request ended") {
                    Event::Token { token, logprob, .. } => {
                        tokens.push((token, logprob.unwrap().to_bits()));
                    }
                    Event::Done { .. } => return tokens,
                    Event::Error { msg, .. } => panic!("request {id}: {msg}"),
                }
            }
        });
        (id, t)
    });
    drop(handle);
    let digests = Digests::default();
    let seen = digests.0.clone();
    let mut prefix = digests;
    let s = TcpStream::connect(addr).unwrap();
    leo_engine::run_leader(model, &mut prefix, s, &hello, inbox).unwrap();
    let mut outs = Outs::new();
    for (r, (id, rx)) in reqs.iter().zip(&mut rxs) {
        let k = r.params.top_logprobs;
        let mut tokens = vec![];
        loop {
            match rx.try_recv().expect("the request ended") {
                Event::Token {
                    token,
                    logprob,
                    top,
                    ..
                } => {
                    let lp = logprob.unwrap();
                    if k > 1 {
                        assert_eq!(top.len(), usize::from(k));
                        assert!(top.windows(2).all(|pair| pair[0].1 >= pair[1].1));
                        if let Some(&(_, alt_lp)) = top.iter().find(|&&(id, _)| id == token) {
                            assert_eq!(alt_lp.to_bits(), lp.to_bits());
                        } else {
                            assert!(r.params.temperature > 0.0, "greedy pick missing");
                        }
                    } else {
                        assert!(top.is_empty());
                    }
                    tokens.push((token, lp.to_bits()));
                }
                Event::Done { .. } => break,
                Event::Error { msg, .. } => panic!("request {id}: {msg}"),
            }
        }
        outs.insert(*id, tokens);
    }
    if let Some((id, t)) = late {
        outs.insert(id, t.join().unwrap());
    }
    let caches = seen.lock().unwrap().clone();
    Run {
        outs,
        caches,
        works: follower.join().unwrap(),
    }
}

fn request(id: u64, prompt: Vec<u32>, max_tokens: u32, temperature: f32, seed: u64) -> Request {
    Request {
        id,
        prompt,
        params: SamplingParams {
            max_tokens,
            logprobs: true,
            ignore_eos: true,
            ..decode_params(temperature, 0.9, seed)
        },
        priority: 0,
    }
}

#[test]
#[ignore = "check-long: serving comparison across complete and sliced prefills"]
fn batched_prefill_controls_are_bit_exact_to_serving_alone_long() {
    let _g = leo_mlx::test::gpu_lock();
    let mut s = setup();
    s.m.head_half = s.half.clone();
    let m = &s.m;
    let comm = Identity::new(1, 2);
    let mut model = RankModel::new(m, &comm)
        .with_capture()
        .with_idle_memory(0, None, 0);
    for first in [300, PREFIX_BLOCK + 130] {
        let reqs = [
            request(1, prompt(first + 1, 41, m.cfg.vocab()), 5, 0.0, 0),
            request(2, prompt(46, 42, m.cfg.vocab()), 5, 0.7, 7),
        ];
        let alone = run_engine(&mut model, &reqs, 1);
        let enabled_alone = run_engine_with_prefill(&mut model, &reqs, 1, 2);
        assert_eq!(enabled_alone.works, alone.works);
        assert_eq!(enabled_alone.outs, alone.outs);
        assert_eq!(enabled_alone.caches, alone.caches);
        let group = run_engine_with_prefill(&mut model, &reqs, 2, 2);
        let passes: Vec<_> = group
            .works
            .iter()
            .filter_map(|w| match w {
                Work::PrefillBatch { ids } => Some(ids.as_slice()),
                _ => None,
            })
            .collect();
        assert_eq!(passes, [&[1, 2]]);
        if first > PREFIX_BLOCK {
            assert_eq!(
                group.works.first(),
                Some(&Work::Prefill {
                    id: 1,
                    tokens: PREFIX_BLOCK as u32,
                    origin: None
                })
            );
        }
        assert_eq!(group.outs, alone.outs);
        assert_eq!(group.caches, alone.caches);
    }
}

/// Checks exact rank-wrapper cache and taps on a ragged batch of cold tails.
/// The long tier also checks that an existing full-block capture is carried through.
#[test]
fn rank_prefill_batch_matches_model_cache_taps_and_original_capture() {
    check_rank_prefill_batch_matches_model_cache_taps_and_original_capture(0);
}

#[test]
#[ignore = "check-long: warm tail on the production block grid with an existing captured block"]
fn rank_prefill_batch_matches_model_cache_taps_and_original_capture_long() {
    check_rank_prefill_batch_matches_model_cache_taps_and_original_capture(PREFIX_BLOCK);
}

fn check_rank_prefill_batch_matches_model_cache_taps_and_original_capture(prefix: usize) {
    let _g = leo_mlx::test::gpu_lock();
    let mut s = setup();
    s.m.head_half = s.whole.clone();
    let (m, d) = (&s.m, &s.d);
    let comm = WholeHead(Identity::new(1, 2));
    let mut model = decode_model(m, &comm, Some(d), DEFAULT_SERVE_MODE, &[])
        .unwrap()
        .with_capture();
    let mut starts = [
        model.new_cache().unwrap(),
        model.new_cache().unwrap(),
        model.new_cache().unwrap(),
    ];
    if prefix > 0 {
        let full = prompt(prefix, 50, m.cfg.vocab());
        model.prefill(&full, &mut starts[0]).unwrap();
        assert_eq!(
            starts[0].blocks.as_slice(),
            [leo_model::BlockRange {
                start: 0,
                end: prefix
            }]
        );
    } else {
        assert!(starts[0].blocks.is_empty());
    }
    let tails = [
        prompt(300, 51, m.cfg.vocab()),
        prompt(45, 52, m.cfg.vocab()),
        prompt(7, 53, m.cfg.vocab()),
    ];
    let mut direct = starts.clone();
    let mut parts: Vec<_> = direct
        .iter_mut()
        .zip(&tails)
        .map(|(c, tokens)| leo_model::PrefillPart {
            tokens,
            cache: &mut c.cache,
            taps: true,
        })
        .collect();
    let outputs = m.prefill_batch(&mut parts, &comm).unwrap();
    let mut rank = starts.clone();
    let mut parts: Vec<_> = rank
        .iter_mut()
        .zip(&tails)
        .map(|(cache, tokens)| leo_engine::PrefillRow { tokens, cache })
        .collect();
    model.prefill_batch(&mut parts).unwrap();
    let taps = |taps: &[(i64, leo_mlx::Array)]| {
        taps.iter()
            .map(|(at, a)| (*at, a.to_vec::<half::bf16>().unwrap()))
            .collect::<Vec<_>>()
    };
    for (((r, old), (d, out)), tail) in rank
        .iter()
        .zip(starts)
        .zip(direct.into_iter().zip(outputs))
        .zip(tails)
    {
        let mut want_prompt = old.prefilled;
        want_prompt.extend_from_slice(&tail);
        assert_eq!(r.prefilled, want_prompt);
        assert_eq!(r.position().unwrap(), want_prompt.len());
        assert!(
            Arc::ptr_eq(&old.blocks, &r.blocks),
            "no captured range changed"
        );
        assert_eq!(r.cache.digest(), d.cache.digest());
        let mut want_taps = old.prompt_taps;
        assert!(!out.taps.is_empty());
        want_taps.extend(out.taps);
        let from = want_prompt.len() as i64 - m.cfg.window() as i64;
        want_taps.retain(|(at, a)| *at + i64::from(a.shape()[1]) > from);
        assert!(
            taps(&r.prompt_taps) == taps(&want_taps),
            "tap positions and bytes"
        );
    }
}

/// The four requests of the engine tests, in submission order: greedy, a context of two blocks + 130 tokens (two at
/// once, its slices run beside the first one's decode steps), sampled, sampled.
fn four(vocab: usize) -> [Request; 4] {
    let b = PREFIX_BLOCK;
    [
        request(1, prompt(300, 1, vocab), 12, 0.0, 0),
        request(2, prompt(2 * b + 130 + 1, 3, vocab), 8, 0.0, 0),
        request(3, prompt(200, 2, vocab), 12, 0.8, 5),
        request(4, prompt(90, 4, vocab), 20, 0.8, 6),
    ]
}

#[test]
#[ignore = "check-long: four requests with a two-block prefill interleaved with decode"]
fn interleaved_requests_equal_running_alone_long() {
    let _g = leo_mlx::test::gpu_lock();
    let mut s = setup();
    s.m.head_half = s.half.clone();
    let m = &s.m;
    // As step_model.rs: rank 1 of 2 on Identity, its half of the head (the other half's logits are zeros).
    let comm = Identity::new(1, 2);
    let mut model = RankModel::new(m, &comm).with_idle_memory(0, None, 0);
    let reqs = four(m.cfg.vocab());
    let t = std::time::Instant::now();
    let alone = run_engine(&mut model, &reqs, 1);
    eprintln!(
        "alone: {:.1} s, {} ticks",
        t.elapsed().as_secs_f64(),
        alone.works.len()
    );
    assert!(alone.groups().is_empty(), "one at a time never batches");
    let t = std::time::Instant::now();
    let together = run_engine(&mut model, &reqs, 2);
    eprintln!(
        "together: {:.1} s, {} ticks, groups {:?}",
        t.elapsed().as_secs_f64(),
        together.works.len(),
        together.groups()
    );
    for r in &reqs {
        let id = r.id;
        assert_eq!(
            alone.outs[&id].len(),
            r.params.max_tokens as usize,
            "request {id}"
        );
        assert_eq!(
            together.outs[&id], alone.outs[&id],
            "request {id}: tokens and logprob bits"
        );
        assert_eq!(
            together.caches[&id], alone.caches[&id],
            "request {id}: the final cache"
        );
    }
    let groups = together.groups();
    assert!(
        !groups.is_empty() && groups.iter().all(|&n| n == 2),
        "batched steps of 2 rows: {groups:?}"
    );
    // The long context is prefilled in slices with decode steps between them.
    let slices: Vec<usize> = together
        .works
        .iter()
        .enumerate()
        .filter_map(|(i, w)| {
            matches!(w, Work::Prefill { id: 2, tokens, .. } if *tokens > 0).then_some(i)
        })
        .collect();
    assert!(slices.len() >= 2, "request 2's slices: {slices:?}");
    assert!(
        together.works[slices[0]..*slices.last().unwrap()]
            .iter()
            .any(|w| matches!(w, Work::Decode { .. })),
        "decode steps between request 2's prefill slices"
    );
}

/// A short greedy/sampled pair with the same top-list request matrix; the long tier
/// checks the longer continuations.
#[test]
fn top_logprobs_do_not_change_plain_batches() {
    check_top_logprobs_do_not_change_plain_batches(2);
}

#[test]
#[ignore = "check-long: six-token top-logprob serving matrix"]
fn top_logprobs_do_not_change_plain_batches_long() {
    check_top_logprobs_do_not_change_plain_batches(6);
}

fn check_top_logprobs_do_not_change_plain_batches(steps: u32) {
    let _g = leo_mlx::test::gpu_lock();
    let mut s = setup();
    s.m.head_half = s.half.clone();
    let m = &s.m;
    let comm = Identity::new(1, 2);
    let mut model = RankModel::new(m, &comm).with_idle_memory(0, None, 0);
    let mut reqs = [
        request(1, prompt(44, 61, m.cfg.vocab()), steps, 0.0, 0),
        request(2, prompt(46, 62, m.cfg.vocab()), steps, 0.8, 7),
    ];
    let baseline = run_engine(&mut model, &reqs, 2);
    assert!(baseline.groups().contains(&2), "no batched plain steps");
    for counts in [[1, 1], [20, 0], [0, 20]] {
        for (r, k) in reqs.iter_mut().zip(counts) {
            r.params.top_logprobs = k;
        }
        let got = run_engine(&mut model, &reqs, 2);
        assert_eq!(got.works, baseline.works, "counts {counts:?}");
        assert_eq!(got.outs, baseline.outs, "counts {counts:?}");
        assert_eq!(got.caches, baseline.caches, "counts {counts:?}");
    }
}

#[test]
#[ignore = "check-long: three engine runs with a stop mid-batch"]
fn stop_mid_batch_keeps_the_cache_long() {
    let _g = leo_mlx::test::gpu_lock();
    let mut s = setup();
    s.m.head_half = s.half.clone();
    let m = &s.m;
    let comm = Identity::new(1, 2);
    let mut model = RankModel::new(m, &comm).with_idle_memory(0, None, 0);
    let vocab = m.cfg.vocab();
    let free = request(1, prompt(300, 1, vocab), 12, 0.0, 0);
    let plain = run_engine(&mut model, std::slice::from_ref(&free), 1);
    let tokens: Vec<u32> = plain.outs[&1].iter().map(|t| t.0).collect();
    // A stop id in the middle of the output: the request ends at its first occurrence.
    let stop = tokens[6];
    let first = tokens.iter().position(|&t| t == stop).unwrap();
    assert!(first >= 1, "a stop after the first token: {tokens:?}");
    let mut stopped = free.clone();
    stopped.params.stop_token_ids = vec![stop];
    // Beside it a request that decodes on after it ended, so the stop lands in a batched step.
    let reqs = [stopped, request(2, prompt(200, 2, vocab), 20, 0.8, 5)];
    let alone = run_engine(&mut model, &reqs, 1);
    let together = run_engine(&mut model, &reqs, 2);
    assert_eq!(
        alone.outs[&1].iter().map(|t| t.0).collect::<Vec<_>>(),
        tokens[..first],
        "alone: ends before its stop id"
    );
    assert!(!together.groups().is_empty(), "batched steps");
    for id in [1, 2] {
        assert_eq!(together.outs[&id], alone.outs[&id], "request {id}");
        assert_eq!(
            together.caches[&id], alone.caches[&id],
            "request {id}: the final cache"
        );
    }
}

#[test]
#[ignore = "check-long: four requests and full bit-identical reruns"]
fn four_at_once_batch_deterministically_long() {
    let _g = leo_mlx::test::gpu_lock();
    let mut s = setup();
    s.m.head_half = s.half.clone();
    let m = &s.m;
    let comm = Identity::new(1, 2);
    let mut model = RankModel::new(m, &comm).with_idle_memory(0, None, 0);
    let reqs = four(m.cfg.vocab());
    let alone = run_engine(&mut model, &reqs, 1);
    let a = run_engine(&mut model, &reqs, reqs.len());
    let b = run_engine(&mut model, &reqs, reqs.len());
    let groups = a.groups();
    eprintln!("groups {groups:?}");
    assert!(
        groups.iter().any(|&n| n >= 3) && groups.iter().all(|&n| n <= 4),
        "groups of 3 and 4: {groups:?}"
    );
    assert_eq!(b.works, a.works, "the rerun's ticks");
    for r in &reqs {
        let id = r.id;
        assert_eq!(
            a.outs[&id].len(),
            r.params.max_tokens as usize,
            "request {id}"
        );
        assert_eq!(b.outs[&id], a.outs[&id], "request {id}: the rerun");
        assert_eq!(
            b.caches[&id], a.caches[&id],
            "request {id}: the rerun's cache"
        );
        assert_eq!(
            a.caches[&id].1, alone.caches[&id].1,
            "request {id}: the final cache's position"
        );
    }
}

#[test]
#[ignore = "check-long: three full-model prefill slices interleaved with a second stream"]
fn sliced_prefill_keeps_the_cache_and_taps_long() {
    const N: usize = 16;
    let _g = leo_mlx::test::gpu_lock();
    let mut s = setup();
    s.m.head_half = s.whole.clone();
    let (m, d) = (&s.m, &s.d);
    let vocab = m.cfg.vocab();
    let pcomm = WholeHead(Identity::new(1, 2));
    let comm = Identity::new(0, 1);
    let b = PREFIX_BLOCK;
    let p = prompt(2 * b + 130 + 1, 31, vocab);
    let (last, ctx) = p.split_last().unwrap();
    let other = prompt(700, 32, vocab);
    let mut prefill = decode_model(m, &pcomm, Some(d), DEFAULT_SERVE_MODE, &[]).unwrap();

    let mut one = RankCache::new(m.new_cache());
    prefill.prefill(ctx, &mut one).unwrap();
    // The engine's slices, with another sequence's prefill between them.
    let mut sliced = RankCache::new(m.new_cache());
    let mut beside = RankCache::new(m.new_cache());
    prefill.prefill(&ctx[..b], &mut sliced).unwrap();
    prefill.prefill(&other[..300], &mut beside).unwrap();
    prefill.prefill(&ctx[b..2 * b], &mut sliced).unwrap();
    prefill.prefill(&other[300..], &mut beside).unwrap();
    prefill.prefill(&ctx[2 * b..], &mut sliced).unwrap();

    assert_eq!(sliced.prefilled, one.prefilled);
    assert_eq!(sliced.cache.digest(), one.cache.digest(), "the cache");
    let taps = |c: &RankCache| -> Vec<(i64, Vec<half::bf16>)> {
        c.prompt_taps
            .iter()
            .map(|(at, t)| (*at, t.to_vec::<half::bf16>().unwrap()))
            .collect()
    };
    let (t1, ts) = (taps(&one), taps(&sliced));
    assert!(!t1.is_empty());
    assert_eq!(
        ts.iter().map(|t| t.0).collect::<Vec<_>>(),
        t1.iter().map(|t| t.0).collect::<Vec<_>>(),
        "tapped chunks"
    );
    assert!(ts == t1, "the taps' bytes");

    let mut model = decode_model(m, &comm, Some(d), DEFAULT_SERVE_MODE, &[]).unwrap();
    let never = |_: u32| false;
    let bits = |r: &SpecRun| {
        r.tokens
            .iter()
            .zip(&r.logprobs)
            .map(|(&t, l)| (t, l.to_bits()))
            .collect::<Vec<_>>()
    };
    for params in [decode_params(0.0, 1.0, 0), decode_params(0.8, 0.9, 11)] {
        let a = spec_generate(&mut model, &mut one.clone(), *last, N, &never, &params).unwrap();
        let b = spec_generate(&mut model, &mut sliced.clone(), *last, N, &never, &params).unwrap();
        assert_eq!(a.tokens.len(), N);
        assert_eq!(
            bits(&b),
            bits(&a),
            "d5 at temperature {}",
            params.temperature
        );
    }
}

/// A short negative-priority request arriving while two long ones run takes its turns ahead of theirs (its ticks
/// are consecutive), and every request's tokens, logprob bits and final cache equal its run alone; the others'
/// decode steps stay batched in pairs, never with it. With every priority 0 (the same request, no slots used) the
/// outputs are the same and the request waits for a place instead.
#[test]
#[ignore = "check-long: live admission through priority and ordinary queues"]
fn a_negative_priority_request_among_running_ones_equals_running_alone_long() {
    let _g = leo_mlx::test::gpu_lock();
    let mut s = setup();
    s.m.head_half = s.half.clone();
    let m = &s.m;
    let comm = Identity::new(1, 2);
    let mut model = RankModel::new(m, &comm).with_idle_memory(0, None, 0);
    let vocab = m.cfg.vocab();
    let b = PREFIX_BLOCK;
    let running = [
        request(1, prompt(300, 1, vocab), 40, 0.0, 0),
        request(2, prompt(b + 200, 3, vocab), 40, 0.8, 5),
    ];
    let mut urgent = request(3, prompt(b + 500, 9, vocab), 1, 0.0, 0);
    urgent.priority = -1;
    let mut plain = urgent.clone();
    plain.priority = 0;
    let mut all = running.to_vec();
    all.push(urgent.clone());
    let alone = run_engine(&mut model, &all, 1);
    // Both running ones are decoding (two prefills, a few steps) when the request arrives.
    let lane = run_engine_late(&mut model, &running, 2, usize::MAX, 1, Some((urgent, 8)));
    let queued = run_engine_late(&mut model, &running, 2, usize::MAX, 1, Some((plain, 8)));
    for (name, got) in [("negative", &lane), ("zero", &queued)] {
        for id in 1..=3 {
            assert_eq!(got.outs[&id], alone.outs[&id], "{name}: request {id}");
            assert_eq!(got.caches[&id], alone.caches[&id], "{name}: cache {id}");
        }
    }
    let mine = |w: &Work| match w {
        Work::Prefill { id, .. } => *id == 3,
        Work::PrefillBatch { ids } | Work::Decode { ids } | Work::Spec { ids } => ids.contains(&3),
        Work::Idle => false,
    };
    let at: Vec<usize> = (0..lane.works.len())
        .filter(|&i| mine(&lane.works[i]))
        .collect();
    assert!(at.len() >= 2, "its slices and step: {at:?}");
    assert_eq!(
        at.last().unwrap() - at[0] + 1,
        at.len(),
        "the others' work ran inside the priority request's"
    );
    assert!(
        lane.groups().iter().all(|&n| n == 2),
        "decode groups never hold it: {:?}",
        lane.groups()
    );
    // At priority 0 it waits for a place: its work starts after one of the others has ended.
    let first = queued.works.iter().position(mine).unwrap();
    assert!(
        queued.works[first..].iter().any(|w| !mine(w)) || queued.works.len() > first + at.len(),
        "{first}"
    );
}
