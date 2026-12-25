//! The cycle driver against the reference runtime's own cycles (`<data>/dspark-refs/<sha>/cycles/`, docs/dspark.md §9)
//! on the one-Mac setup of §10: the reduced target in the references' configuration (`verify::tests::model`), the real
//! test-draft draft stages (rank 1's split) with the target's embedding and whole head, `Identity::new(0, 1)` for
//! both. Every replay starts from the refs bundle's post-prefill cache with [`Cycle::start`] (the prefill's recorded
//! capture call as the prompt taps), so the activation is covered too. Missing data fails.
//!
//! Lock order: `gpu_lock()`, then `verify::tests::model()`, then [`draft`].

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};

use leo_mlx::{Array, ops};
use leo_tp::Identity;
use rand_core::SeedableRng;
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::verify::tests::{assert_bits, assert_cache_eq, model};
use super::*;
use crate::fixtures::{bundle, json};
use crate::kernels::dspark_verify::native::NATIVE_ROWS;
use crate::kernels::dspark_verify::native::tests::On;
use crate::kernels::dspark_verify::native_head::tests::{CALLS as HEAD_CALLS, OnDraft};
use crate::{Cache, Config};

mod alone;
mod groups;
mod listed;
pub(crate) mod pipelines;
pub(crate) mod two_rank;

/// Test-only controls of a [`Cycle`] and what its last verify cycle saw.
#[derive(Clone, Default)]
pub(super) struct Hooks {
    /// Verify widths K to use instead of the keep count, one per cycle (the `keep` runs' forced widths).
    pub widths: VecDeque<usize>,
    /// Drafts to verify instead of the block's, one list per cycle (the `oracle` runs).
    pub drafts: VecDeque<Vec<u32>>,
    /// A context copy to propose after the next verify cycle instead of the copier's (the sampled tests: the
    /// copier only matches a history the run repeats).
    pub copy: Option<Vec<u32>>,
    /// Keep the request's depth: no adaptive depth (the reference replays, whose natural runs on the random
    /// target accept about nothing, and the mechanics tests that force drafts or a copy of the request's depth).
    pub fixed_depth: bool,
    /// Verify on the wide tiles from this many rows instead of the verify's own choice (the solo references of the
    /// batched tests: `Some(1)` runs every block on the band a batched call of 5 ..= 16 rows uses: the wide tiles
    /// with the `_mma` MoE; a call of 3 or 4 rows runs the tiles with the rows-kernel MoE, no solo block's band).
    pub tile_rows: Option<usize>,
    /// The row count N of the verify call each verify cycle ran in (its own R when it ran alone).
    pub block_rows: Vec<usize>,
    /// The committed rows' keys behind the packet, in the draft's own evaluation: the order of a verify without
    /// [`verify::Beside`].
    pub keys_behind: bool,
    /// Whether each verify cycle's verify made the keys beside its gather.
    pub keys_beside: Vec<bool>,
    /// The kv-source layers' `index_k` views as the last verify left them (before the cycle queued anything).
    pub index_views: Vec<Array>,
    pub last: Option<Last>,
}

/// The last verify cycle's drafts, targets (after a fallback, its) and taps.
#[derive(Clone)]
pub(super) struct Last {
    pub drafts: Vec<u32>,
    pub targets: Vec<u32>,
    pub taps: Array,
}

/// The copy test's tokens: the activation's two and 18 more (the run's one copy cycle comes early, measured with
/// the full 130: 1 copy cycle in 128).
const COPY_TOKENS: usize = 20;

/// The references' logit bias: EOS (id 1 in the reduced model) −100.
const BIASES: [(u32, f32); 1] = [(1, -100.0)];

/// A stop matcher.
type Stop<'a> = &'a dyn Fn(u32) -> bool;

/// The tokens of a run: main_tok, next_main and 128 more.
const TOKENS: usize = 130;

/// The test-draft draft, rank 1 of 2, with the reduced target's embedding and whole head; loaded once (shared with
/// the batched draft's tests).
pub(crate) fn draft(m: &Model) -> MutexGuard<'static, Draft> {
    static DRAFT: OnceLock<Mutex<Draft>> = OnceLock::new();
    DRAFT
        .get_or_init(|| {
            let dir = leo_paths::test_draft();
            let cfg = Config::from_dir(&dir).unwrap();
            let w = crate::fixtures::Weights::draft().unwrap();
            Mutex::new(
                Draft::load_parts(&w, &cfg, m.embed.clone(), m.head_half.clone(), 1, 2).unwrap(),
            )
        })
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn tensors(p: &Path) -> HashMap<String, Array> {
    assert!(p.is_file(), "missing {}", p.display());
    leo_mlx::safetensors::load(p).unwrap_or_else(|e| panic!("{}: {e:#}", p.display()))
}

pub(crate) fn u32s(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn sha(a: &Array) -> String {
    let bytes = super::verify::tests::raw(a);
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn load_cache(p: &Path, cfg: &Config) -> Cache {
    Cache::load_with(p, cfg).unwrap_or_else(|e| panic!("{}: {e:#}", p.display()))
}

/// The refs bundle's sequence: (cache after `prompt[..n − 1]`, tokens.json).
pub(crate) fn refs_sequence(seq: &str, cfg: &Config) -> (Cache, Value) {
    let refs = bundle("refs");
    let cache = load_cache(&refs.file(&format!("{seq}/prefill.safetensors")), cfg);
    let tokens = json(&refs.file(&format!("{seq}/tokens.json")));
    (cache, tokens)
}

/// The bundle's file `cycles/<run>/<name>`.
fn run_file(run: &str, name: &str) -> PathBuf {
    bundle("dspark-refs").file(&format!("cycles/{run}/{name}"))
}

/// The prefill's capture calls of a sequence (every recorded call but the last, which is the last prompt token's
/// decode step): (first position, taps [rows, 3 · dim]).
pub(crate) fn prompt_taps(seq: &str) -> Vec<(i64, Array)> {
    let refs = bundle("dspark-refs");
    let calls = json(&refs.file("meta.json"))["cycles"]["prime"][seq]
        .as_array()
        .unwrap()
        .clone();
    let t = tensors(&refs.file(&format!("cycles/prime/{seq}.safetensors")));
    assert!(calls.len() >= 2, "{seq}: {} prime calls", calls.len());
    calls[..calls.len() - 1]
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let taps = t[&format!("call{i}.taps")].clone();
            assert_eq!(taps.shape()[0] as u64, c["rows"].as_u64().unwrap());
            (c["start"].as_i64().unwrap(), taps)
        })
        .collect()
}

/// The decode taps of the activation's two steps equal the reference runtime's (the last prompt token's:
/// `cycles/prime/<seq>`'s last call; main_tok's: the runs' `start.taps`) bit for bit, the cache after them equals
/// `cache_start`, and the logits equal `decode_lazy`'s (the taps change nothing else). Covers `decode_lazy_taps` (the
/// tap capture over all 40 layers, ratio-2 and ratio-1 attention, the MoE) on s2's full ring; s1 (filling window) and
/// s3 (top-k) run the same tap code and are in `decode_taps_match_reference_all`.
#[test]
fn decode_taps_match_reference() {
    decode_taps(&["s2"]);
}

#[test]
#[ignore = "check-long: decode taps on s1 (window filling) and s3 (top-k) as well"]
fn decode_taps_match_reference_all() {
    decode_taps(&["s1", "s2", "s3"]);
}

fn decode_taps(seqs: &[&str]) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let comm = Identity::new(0, 1);
    let refs = bundle("dspark-refs");
    for seq in seqs.iter().copied() {
        let (start, tokens) = refs_sequence(seq, &m.cfg);
        let prompt = u32s(&tokens["prompt_ids"]);
        let outputs = u32s(&tokens["output_ids"]);
        let n = prompt.len();
        assert_eq!(
            crate::decode::position(&start).unwrap() as usize,
            n - 1,
            "{seq}"
        );
        let prime = tensors(&refs.file(&format!("cycles/prime/{seq}.safetensors")));
        let last_call = prime.len() - 1;
        let run = format!("{seq}-natural-d1");
        let t = tensors(&run_file(&run, "cycles.safetensors"));
        let doc = json(&run_file(&run, "cycles.json"));
        assert_eq!(u32s(&doc["prompt_ids"]), prompt, "{seq} prompt");

        let mut cache = start.clone();
        let mut plain = start.clone();
        let dim3 = 3 * m.cfg.dim() as i32;
        for (k, (token, want)) in [
            (prompt[n - 1], &prime[&format!("call{last_call}.taps")]),
            (outputs[0], &t["start.taps"]),
        ]
        .into_iter()
        .enumerate()
        {
            let what = format!("{seq} step {k}");
            let input = Array::from_slice(&[token], &[1]);
            let (logits, taps) = m.decode_lazy_taps(&input, &mut cache, &comm).unwrap();
            let plain_logits = m.decode_lazy(&input, &mut plain, &comm).unwrap();
            assert_eq!(taps.shape(), [1, 1, dim3], "{what} taps shape");
            assert_bits(
                &format!("{what} taps"),
                &ops::reshape(&taps, &[1, dim3]).unwrap(),
                &ops::reshape(want, &[1, dim3]).unwrap(),
            );
            assert_bits(&format!("{what} logits"), &logits.0, &plain_logits.0);
            let (pick, _) = pick(&logits.0, &[]).unwrap();
            assert_eq!(pick.to_vec::<u32>().unwrap()[0], outputs[k], "{what} token");
        }
        assert_cache_eq(
            &format!("{seq} cache"),
            &cache,
            &load_cache(&run_file(&run, "cache_start.safetensors"), &m.cfg),
        );
        assert_cache_eq(&format!("{seq} plain cache"), &plain, &cache);
    }
}

/// Mismatches of one replay, as text.
struct Report {
    name: String,
    bad: Vec<String>,
    checked: usize,
}

impl Report {
    fn eq<T: PartialEq + std::fmt::Debug>(&mut self, what: &str, got: T, want: T) {
        self.checked += 1;
        if got != want {
            self.bad
                .push(format!("{}: {what}: {got:?}, expected {want:?}", self.name));
        }
    }
}

/// A run's start: the refs bundle's prefill cache, `Cycle::start` with the recorded prompt call; the activation step
/// checked (main_tok, next_main, the cache against `cache_start`). Returns the cycle (at a fixed depth, as the
/// reference runtime's) and the cache.
fn activate(
    m: &Model,
    d: &Draft,
    r: &mut Report,
    seq: &str,
    doc: &Value,
    run: &str,
    depth: usize,
) -> (Cycle, Cache) {
    let comm = Identity::new(0, 1);
    let (mut cache, _) = refs_sequence(seq, &m.cfg);
    let prompt = u32s(&doc["prompt_ids"]);
    let mut c = Cycle::start(
        m,
        d,
        &mut cache,
        &prompt,
        &prompt_taps(seq),
        depth,
        &BIASES,
        Sampling::Greedy,
        &comm,
    )
    .unwrap();
    c.test.fixed_depth = true;
    let tokens = u32s(&doc["tokens"]);
    let e = c
        .step(
            m,
            d,
            &mut cache,
            &Limits {
                max_emit: TOKENS,
                stop: &|_| false,
            },
            &comm,
        )
        .unwrap();
    r.eq("activation tokens", e.tokens, tokens[..2].to_vec());
    r.eq("activation ended", e.ended, false);
    r.eq("activation records", c.records().len(), 0);
    r.eq(
        "rings after the first draft",
        c.rings.offset(),
        doc["start"]["cache_offset"].as_i64().unwrap(),
    );
    assert_cache_eq(
        &format!("{} cache_start", r.name),
        &cache,
        &load_cache(&run_file(run, "cache_start.safetensors"), &m.cfg),
    );
    (c, cache)
}

/// One of the reference runtime's runs replayed by the driver, for its first `limit` cycles: per cycle R, m (final and
/// in-graph), the verified drafts, targets, exact, prepared / adopted, the cache offset, the ring offset and keys
/// (sha256), the taps (sha256), the emitted tokens; the saved caches. A cut run compares tokens and history as prefixes
/// and skips the end-of-run checks. `keep` runs force the recorded widths, `oracle` runs the recorded drafts.
fn replay(seq: &str, config: &str, depth: usize, limit: usize) -> Report {
    let m = model();
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    let run = format!("{seq}-{config}-d{depth}");
    let doc = json(&run_file(&run, "cycles.json"));
    let t = tensors(&run_file(&run, "cycles.safetensors"));
    let mut r = Report {
        name: run.clone(),
        bad: vec![],
        checked: 0,
    };
    let (mut c, mut cache) = activate(&m, &d, &mut r, seq, &doc, &run, depth);
    let cycles = doc["cycles"].as_array().unwrap();
    match config {
        "keep" => {
            c.test.widths = cycles
                .iter()
                .map(|cy| cy["R"].as_u64().unwrap() as usize - 1)
                .collect()
        }
        "oracle" => {
            c.test.drafts = cycles
                .iter()
                .map(|cy| u32s(&cy["drafts_verified"]))
                .collect()
        }
        _ => {}
    }
    let truncated = limit < cycles.len();
    let tokens = u32s(&doc["tokens"]);
    let mut emitted = tokens[..2].to_vec();
    let mut ran = 0;
    for cy in &cycles[..limit.min(cycles.len())] {
        let n = cy["n"].as_u64().unwrap();
        let at = format!("cycle {n}");
        let e = c
            .step(
                &m,
                &d,
                &mut cache,
                &Limits {
                    max_emit: TOKENS - emitted.len(),
                    stop: &|_| false,
                },
                &comm,
            )
            .unwrap_or_else(|e| panic!("{} {at}: {e:#}", r.name));
        let rec = c.records().last().unwrap().clone();
        let last = c.test.last.take().unwrap();
        let int = |k: &str| cy[k].as_u64().unwrap() as usize;
        r.eq(&format!("{at} R"), rec.rows, int("R"));
        r.eq(&format!("{at} m"), rec.accepted, int("accepted"));
        r.eq(
            &format!("{at} m in graph"),
            rec.accepted_in_graph,
            int("accepted_in_graph"),
        );
        r.eq(
            &format!("{at} drafts"),
            &last.drafts,
            &u32s(&cy["drafts_verified"]),
        );
        r.eq(
            &format!("{at} targets"),
            &last.targets,
            &u32s(&cy["targets"]),
        );
        r.eq(&format!("{at} exact"), rec.exact, cy["exact"] == 1);
        r.eq(
            &format!("{at} prepared"),
            rec.prepared,
            cy["prepared"].as_bool().unwrap(),
        );
        r.eq(
            &format!("{at} adopted"),
            rec.adopted,
            cy["adopted"].as_bool().unwrap(),
        );
        r.eq(&format!("{at} copy"), rec.copy, false);
        r.eq(
            &format!("{at} taps sha256"),
            sha(&last.taps),
            cy["taps_sha256"].as_str().unwrap().to_string(),
        );
        r.eq(&format!("{at} emitted"), &e.tokens, &u32s(&cy["emitted"]));
        r.eq(&format!("{at} logprobs"), e.logprobs.len(), e.tokens.len());
        emitted.extend(&e.tokens);
        r.eq(
            &format!("{at} ended"),
            e.ended,
            emitted.len() == TOKENS || n as usize == cycles.len(),
        );
        r.eq(
            &format!("{at} cache offset"),
            crate::decode::position(&cache).unwrap() as i64,
            cy["cache_offset"].as_i64().unwrap(),
        );
        if !e.ended || rec.adopted {
            r.eq(
                &format!("{at} ring offset"),
                c.rings.offset(),
                cy["ring_offsets"][0].as_i64().unwrap(),
            );
            for (s, k) in c.rings.keys().iter().enumerate() {
                let k = k.as_ref().unwrap();
                r.eq(
                    &format!("{at} ring{s} sha256"),
                    sha(k),
                    cy["ring_keys_sha256"][s].as_str().unwrap().to_string(),
                );
                if let Some(want) = t.get(&format!("c{n}.ring{s}")) {
                    r.eq(&format!("{at} ring{s} keys"), sha(k), sha(want));
                }
            }
        }
        let snap = format!("cache_c{n:03}.safetensors");
        if bundle("dspark-refs").lists(&format!("cycles/{run}/{snap}")) {
            assert_cache_eq(
                &format!("{} {at} cache", r.name),
                &cache,
                &load_cache(&run_file(&run, &snap), &m.cfg),
            );
            r.checked += 1;
        }
        ran += 1;
        if e.ended {
            break;
        }
    }
    r.eq("records", c.records().len(), ran);
    if truncated {
        r.eq("tokens (prefix)", &emitted[..], &tokens[..emitted.len()]);
    } else {
        r.eq("tokens", &emitted[..], &tokens[..]);
    }
    r.eq(
        "history",
        c.history.len(),
        doc["prompt_ids"].as_array().unwrap().len()
            + if truncated { emitted.len() } else { TOKENS },
    );
    if depth == 1 {
        let (_, refs_tokens) = refs_sequence(seq, &m.cfg);
        let plain = u32s(&refs_tokens["output_ids"]);
        r.eq(
            "tokens vs the refs bundle's plain decode",
            &emitted[..],
            &plain[..emitted.len().min(plain.len())],
        );
    }
    // a step after the end is refused
    if !truncated {
        let again = c.step(
            &m,
            &d,
            &mut cache,
            &Limits {
                max_emit: 1,
                stop: &|_| false,
            },
            &comm,
        );
        r.eq("step after the end refused", again.is_err(), true);
    }
    r
}

/// Replays `(seq, config, depth, cycles)`: each run's first `cycles` cycles (`usize::MAX`: to its end).
fn replays(cases: &[(&str, &str, usize, usize)]) {
    let _g = leo_mlx::test::gpu_lock();
    let mut bad = vec![];
    for &(seq, config, depth, limit) in cases {
        let r = replay(seq, config, depth, limit);
        eprintln!(
            "{}: {} checks, {} mismatches",
            r.name,
            r.checked,
            r.bad.len()
        );
        for b in r.bad.iter().take(12) {
            eprintln!("  {b}");
        }
        bad.extend(r.bad);
    }
    assert!(bad.is_empty(), "{} mismatches (above)", bad.len());
}

/// The driver against the reference runtime's cycles. Truncation points sit on saved caches (c001/c004/c008). Coverage
/// of every feature value over the 15 runs (`R` rows, `m`, in-graph `m`, prepared, adopted, mode of the cache offset
/// before the cycle: A < 128, B <= 1024, C above):
///
/// | run | cycles | covers |
/// |---|---|---|
/// | `s1-oracle-d5` | all 35 | mode A (cycles 1-31, prepared and adopted false: the window is filling) then B (32-35: prepare, adopt); R = 6; m = 0 ... 5 (all by cycle 9); the last cycle clamped by max_tokens (m 0, in-graph m 1: prepared block dropped); the end; the step after it refused |
/// | `s1-oracle-d1` | 8 | depth 1, R = 2 in mode A (the window filling), saved caches c1/c4/c8: the only kept run where a one-bit change in the verify block's attention output survives bf16 rounding into a saved cache |
/// | `s2-natural-d1` | 8 | depth 1, R = 2, mode B, prepare + adopt every cycle (odd and even offsets: both ratio-2 compressor parities), tokens = the refs bundle's plain decode's prefix, saved caches c1/c4/c8 |
/// | `s2-keep-d5` | 8 | forced widths R = 3, 4, 5, 6, 2 (cycles 1-5: all of R 2 ... 6, the wide tiles at R 5, 6 in prepare and adopt), saved caches c1/c4/c8 |
/// | `s3-natural-d5` | 8 | mode C (top-k on the block), natural keep at depth 5, saved caches c1/c4/c8 |
/// | `s3-keep-d5` | 8 | mode C at R = 2 ... 6 (top-k with the wide tiles) |
///
/// What the cut runs leave to `cycle_replays_reference_all`: natural keep 2 (R = 3 in s3-natural-d5 from cycle 49),
/// s1's A-to-B change at cycle 112 of the natural runs, and the runs' ends (cycle 128 / 84).
#[test]
fn cycle_replays_reference() {
    replays(&[("s1", "oracle", 5, usize::MAX)]);
}

#[test]
fn cycle_replays_reference_d1() {
    replays(&[("s1", "oracle", 1, 8), ("s2", "natural", 1, 8)]);
}

#[test]
fn cycle_replays_reference_keep() {
    replays(&[
        ("s2", "keep", 5, 8),
        ("s3", "natural", 5, 8),
        ("s3", "keep", 5, 8),
    ]);
}

#[test]
#[ignore = "check-long: every run (3 sequences x natural/oracle d1, natural/oracle/keep d5) to its end"]
fn cycle_replays_reference_all() {
    let mut cases = vec![];
    for seq in ["s1", "s2", "s3"] {
        for (config, depth) in [
            ("natural", 1),
            ("oracle", 1),
            ("natural", 5),
            ("oracle", 5),
            ("keep", 5),
        ] {
            cases.push((seq, config, depth, usize::MAX));
        }
    }
    replays(&cases);
}

/// The activation step's clamps: max_emit 1 emits main_tok only; a stop on main_tok ends there; a stop on
/// next_main emits both and ends. A step after the end is refused.
#[test]
fn activation_clamps() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    let seq = "s1";
    let (start, tokens) = refs_sequence(seq, &m.cfg);
    let prompt = u32s(&tokens["prompt_ids"]);
    let out = u32s(&tokens["output_ids"]);
    let (t0, t1) = (out[0], out[1]);
    let cases: [(usize, Stop, Vec<u32>); 4] = [
        (1, &|_| false, vec![t0]),
        (5, &|t| t == t0, vec![t0]),
        (5, &|t| t == t1, vec![t0, t1]),
        (2, &|_| false, vec![t0, t1]),
    ];
    for (i, (max_emit, stop, want)) in cases.into_iter().enumerate() {
        let mut cache = start.clone();
        let mut c = Cycle::start(
            &m,
            &d,
            &mut cache,
            &prompt,
            &prompt_taps(seq),
            5,
            &BIASES,
            Sampling::Greedy,
            &comm,
        )
        .unwrap();
        let lim = Limits { max_emit, stop };
        let e = c.step(&m, &d, &mut cache, &lim, &comm).unwrap();
        assert_eq!(e.tokens, want, "case {i}");
        assert_eq!(e.logprobs.len(), want.len(), "case {i}");
        assert!(e.ended, "case {i}");
        assert!(c.step(&m, &d, &mut cache, &lim, &comm).is_err(), "case {i}");
    }
}

/// Clamps inside an accepted block (s1 oracle d5, the first cycle with m >= 3): a stop token at targets[1] emits
/// targets[..2] and ends; max_emit 2 emits the same; both leave the cache at before + 2 and equal to each other;
/// the record has the clamped m and the in-graph one.
#[test]
fn clamps_inside_a_block() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    let (seq, depth) = ("s1", 5);
    let run = format!("{seq}-oracle-d{depth}");
    let doc = json(&run_file(&run, "cycles.json"));
    let cycles = doc["cycles"].as_array().unwrap();
    let at = cycles
        .iter()
        .position(|cy| cy["accepted"].as_u64().unwrap() >= 3)
        .expect("a cycle with m >= 3");
    let targets = u32s(&cycles[at]["targets"]);
    assert_ne!(targets[0], targets[1]);
    let mut caches = vec![];
    let stop_t1 = |t: u32| t == targets[1];
    let cases: [(usize, Stop); 2] = [(TOKENS, &stop_t1), (2, &|_| false)];
    for (i, (max_emit, stop)) in cases.into_iter().enumerate() {
        let mut r = Report {
            name: format!("case {i}"),
            bad: vec![],
            checked: 0,
        };
        let (mut c, mut cache) = activate(&m, &d, &mut r, seq, &doc, &run, depth);
        assert!(r.bad.is_empty(), "{:?}", r.bad);
        c.test.drafts = cycles[..=at]
            .iter()
            .map(|cy| u32s(&cy["drafts_verified"]))
            .collect();
        let free = Limits {
            max_emit: TOKENS,
            stop: &|_| false,
        };
        for _ in 0..at {
            c.step(&m, &d, &mut cache, &free, &comm).unwrap();
        }
        let before = crate::decode::position(&cache).unwrap();
        let e = c
            .step(&m, &d, &mut cache, &Limits { max_emit, stop }, &comm)
            .unwrap();
        assert_eq!(e.tokens, targets[..2], "case {i}");
        assert!(e.ended, "case {i}");
        let rec = c.records().last().unwrap();
        assert_eq!(rec.accepted, 1, "case {i}");
        assert_eq!(
            rec.accepted_in_graph,
            cycles[at]["accepted_in_graph"].as_u64().unwrap() as usize,
            "case {i}"
        );
        assert!(!rec.adopted, "case {i}");
        assert_eq!(
            crate::decode::position(&cache).unwrap(),
            before + 2,
            "case {i}"
        );
        assert!(
            c.step(&m, &d, &mut cache, &free, &comm).is_err(),
            "case {i}"
        );
        caches.push(cache);
    }
    assert_cache_eq("stop vs max_emit", &caches[0], &caches[1]);
}

/// `clamp` on host values.
#[test]
fn clamp_rules() {
    let t = [10, 11, 12, 13];
    let lim = |max_emit, stop: &'static dyn Fn(u32) -> bool| Limits { max_emit, stop };
    assert_eq!(clamp(&t, 3, &lim(10, &|_| false)), (3, false));
    assert_eq!(clamp(&t, 3, &lim(4, &|_| false)), (3, true));
    assert_eq!(clamp(&t, 3, &lim(2, &|_| false)), (1, true));
    assert_eq!(clamp(&t, 3, &lim(10, &|x| x == 12)), (2, true));
    assert_eq!(clamp(&t, 1, &lim(10, &|x| x == 12)), (1, false));
    assert_eq!(clamp(&t, 3, &lim(2, &|x| x == 10)), (0, true));
    assert_eq!(clamp(&t, 0, &lim(1, &|_| false)), (0, true));
}

/// Context copy in the driver (s2, natural-d5 start, `COPY_TOKENS` tokens): the history the copier sees is made to
/// repeat (prompt + the reference runtime's tokens, then the prompt again and the run's first tokens), so the copier
/// proposes the reference runtime's next tokens. Copy cycles happen: each verifies the whole copy (R = depth + 1, no
/// keep read), prepares no block, and the cycle before it adopts none; the ring/cache invariant holds every cycle
/// (`step` checks it). Two runs (the two ranks' calls) give the same tokens, logprob bits, records and caches. Covers
/// the copy branch of `Cycle::step` (copy-width verify at R = 6, no prepare, no adopt before a copy) in mode B; the run
/// is cut short because every copy cycle takes the same path.
#[test]
fn copy_cycles() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    let (seq, depth) = ("s2", 5);
    let run = format!("{seq}-natural-d{depth}");
    let doc = json(&run_file(&run, "cycles.json"));
    let prompt = u32s(&doc["prompt_ids"]);
    let ref_tokens = u32s(&doc["tokens"]);
    let run = || {
        let mut r = Report {
            name: "copy".into(),
            bad: vec![],
            checked: 0,
        };
        let (mut c, mut cache) = activate(&m, &d, &mut r, seq, &doc, &run, depth);
        assert!(r.bad.is_empty(), "{:?}", r.bad);
        let mut history = prompt.clone();
        history.extend(&ref_tokens);
        history.extend(&prompt);
        history.extend(&ref_tokens[..2]);
        c.history = history;
        let mut emitted = ref_tokens[..2].to_vec();
        let mut lps = vec![];
        while emitted.len() < COPY_TOKENS {
            let e = c
                .step(
                    &m,
                    &d,
                    &mut cache,
                    &Limits {
                        max_emit: COPY_TOKENS - emitted.len(),
                        stop: &|_| false,
                    },
                    &comm,
                )
                .unwrap();
            emitted.extend(&e.tokens);
            lps.extend(e.logprobs.iter().map(|v| v.to_bits()));
            let rec = c.records().last().unwrap();
            if rec.copy {
                let last = c.test.last.as_ref().unwrap();
                assert_eq!((rec.rows, rec.prepared), (depth + 1, false), "{rec:?}");
                assert_eq!(last.drafts.len(), depth);
            }
            if e.ended {
                break;
            }
        }
        let records: Vec<_> = c
            .records()
            .iter()
            .map(|r| {
                (
                    r.rows,
                    r.accepted,
                    r.accepted_in_graph,
                    r.prepared,
                    r.adopted,
                    r.copy,
                )
            })
            .collect();
        (emitted, lps, records, cache)
    };
    let (tokens, lps, records, cache) = run();
    let copies = records.iter().filter(|r| r.5).count();
    let accepted: usize = records.iter().filter(|r| r.5).map(|r| r.1).sum();
    let first_diff = tokens.iter().zip(&ref_tokens).position(|(a, b)| a != b);
    eprintln!(
        "copy run: {} cycles, {copies} copy cycles, {accepted} copied tokens accepted, first token differing from \
         the reference runtime's R = 2 run: {first_diff:?}",
        records.len()
    );
    assert_eq!(tokens.len(), COPY_TOKENS);
    assert!(copies >= 1, "no copy cycle: {records:?}");
    assert!(
        records.iter().skip(1).any(|r| r.5),
        "the copy cycle is the first: the cycle-before check below would not run: {records:?}"
    );
    for w in records.windows(2) {
        if w[1].5 {
            assert!(
                !w[0].4,
                "a prepared block adopted before a copy cycle: {w:?}"
            );
        }
    }
    let (tokens2, lps2, records2, cache2) = run();
    assert_eq!(tokens, tokens2, "tokens differ between the runs");
    assert_eq!(lps, lps2, "logprobs differ between the runs");
    assert_eq!(records, records2, "records differ between the runs");
    assert_cache_eq("copy runs", &cache, &cache2);
}

// ---------------------------------------------------------------------------------------------------------------
// Speculative sampling
// ---------------------------------------------------------------------------------------------------------------

/// A request of depth K on the adaptive depth, also alone.
pub(crate) fn adaptive(depth: usize) -> Policy {
    Policy {
        depth,
        survival: false,
    }
}

fn sampled(seed: u64, temperature: f32, top_p: f32) -> Sampling {
    Sampling::Sampled {
        temperature,
        top_p,
        rng: <ChaCha20Rng as SeedableRng>::seed_from_u64(seed),
    }
}

/// The uniforms a cycle has taken from its RNG (one `next_u64`, two ChaCha words, each).
fn draws(c: &Cycle) -> u128 {
    match &c.sampling {
        Sampling::Sampled { rng, .. } => rng.get_word_pos() / 2,
        Sampling::Greedy => 0,
    }
}

/// A record without its time.
type Rec = (usize, usize, usize, bool, bool, bool, bool, usize);

fn rec(r: &CycleRecord) -> Rec {
    (
        r.rows,
        r.accepted,
        r.accepted_in_graph,
        r.prepared,
        r.adopted,
        r.exact,
        r.copy,
        r.depth,
    )
}

/// The uniforms a sampled cycle must have drawn after its records: 2 + the first block's depth at the start, then
/// per verify cycle its block's depth (accept), 1 (residual) and the next block's depth (draft); so
/// 2 + Σ (2 · depth_c + 1) + the next block's depth.
fn draws_expected(c: &Cycle) -> u128 {
    let cycles: u128 = c.records().iter().map(|r| 2 * r.depth as u128 + 1).sum();
    2 + cycles + c.depth as u128
}

/// A sampled run's tokens, logprob bits, records and final cache.
type Run = (Vec<u32>, Vec<u32>, Vec<Rec>, Cache);

/// A sampled request on s2 from `Cycle::start` (depth 5) for `total` tokens, at a fixed depth or adaptive. After the
/// activation the test hook proposes `copy` once, so the first verify cycle drops its prepared block and the second
/// verifies the copy. Checks the RNG's draw count after every step: 2 + depth at the start (the activation's two
/// picks, the first block's drafts), nothing more for the activation step, then [`draws_expected`].
fn sampled_run(
    m: &Model,
    d: &Draft,
    sampling: Sampling,
    total: usize,
    copy: &[u32],
    fixed_depth: bool,
) -> Run {
    let comm = Identity::new(0, 1);
    let (seq, depth) = ("s2", 5);
    let (mut cache, doc) = refs_sequence(seq, &m.cfg);
    let prompt = u32s(&doc["prompt_ids"]);
    let mut c = Cycle::start(
        m,
        d,
        &mut cache,
        &prompt,
        &prompt_taps(seq),
        adaptive(depth),
        &BIASES,
        sampling,
        &comm,
    )
    .unwrap();
    c.test.fixed_depth = fixed_depth;
    assert_eq!(draws(&c), 2 + depth as u128, "draws after the start");
    let (mut tokens, mut lps) = (vec![], vec![]);
    while tokens.len() < total {
        let lim = Limits {
            max_emit: total - tokens.len(),
            stop: &|_| false,
        };
        let e = c.step(m, d, &mut cache, &lim, &comm).unwrap();
        if tokens.is_empty() {
            c.test.copy = Some(copy.to_vec());
        }
        assert_eq!(e.tokens.len(), e.logprobs.len());
        assert!(
            e.logprobs.iter().all(|l| l.is_finite() && *l <= 0.0),
            "{e:?}"
        );
        tokens.extend(&e.tokens);
        lps.extend(e.logprobs.iter().map(|l| l.to_bits()));
        let cycles = c.records().len();
        assert_eq!(draws(&c), draws_expected(&c), "draws after {cycles} cycles");
        if fixed_depth {
            assert_eq!(
                draws(&c),
                2 + depth as u128 + cycles as u128 * (2 * depth as u128 + 1)
            );
        }
        if e.ended {
            break;
        }
    }
    assert_eq!(tokens.len(), total);
    let records = c.records().iter().map(rec).collect();
    (tokens, lps, records, cache)
}

/// Sampled cycle mechanics (s2, T 1, top_p 0.95, depth 5): the RNG's draw count per step (in
/// `sampled_run`); a dropped prepared block (cycle 1, before the forced copy), a copy cycle (cycle 2: R = 6, no
/// prepare), adopted prepared blocks after it; every packet finite (`exact`); logprobs finite and ≤ 0. The same seed
/// twice gives the same tokens, logprob bits, records and cache (the two ranks' calls); another seed other tokens.
/// Greedy draws nothing.
#[test]
fn sampled_cycle_mechanics() {
    // Both seeds through the copy, dropped and adopted blocks. Full run in check-long.
    sampled_mechanics(10);
}

#[test]
#[ignore = "check-long: sampled copy and adoption through 24 tokens"]
fn sampled_cycle_mechanics_long() {
    sampled_mechanics(24);
}

fn sampled_mechanics(total: usize) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let depth = 5;
    let (_, doc) = refs_sequence("s2", &m.cfg);
    let copy = &u32s(&doc["output_ids"])[10..10 + depth];
    let (tokens, lps, records, cache) =
        sampled_run(&m, &d, sampled(7, 1.0, 0.95), total, copy, true);
    eprintln!(
        "sampled run: tokens {tokens:?}\n  records (R, m, m in graph, prepared, adopted, exact, copy): {records:?}"
    );
    assert!(
        records.iter().all(|r| r.5),
        "a non-finite packet: {records:?}"
    );
    let (r1, r2) = (records[0], records[1]);
    assert!(r1.3 && !r1.4, "cycle 1 prepares and drops: {r1:?}");
    assert_eq!(
        (r2.0, r2.3, r2.6),
        (depth + 1, false, true),
        "cycle 2 the copy: {r2:?}"
    );
    assert!(
        records[2..].iter().any(|r| r.3 && r.4),
        "no adopted prepared block: {records:?}"
    );
    let (tokens2, lps2, records2, cache2) =
        sampled_run(&m, &d, sampled(7, 1.0, 0.95), total, copy, true);
    assert_eq!(tokens, tokens2, "tokens differ between same-seed runs");
    assert_eq!(lps, lps2, "logprobs differ between same-seed runs");
    assert_eq!(records, records2, "records differ between same-seed runs");
    assert_cache_eq("same-seed runs", &cache, &cache2);
    let (tokens3, ..) = sampled_run(&m, &d, sampled(8, 1.0, 0.95), total, copy, true);
    assert_ne!(tokens, tokens3, "seeds 7 and 8 gave the same tokens");
    assert_eq!(
        draws(
            &Cycle::from_parts(
                &d,
                d.rings(),
                &ops::zeros(&[1, 1, 3 * m.cfg.dim() as i32], Dtype::BF16).unwrap(),
                &Array::from_slice(&[5u32], &[1]),
                vec![],
                depth,
                &BIASES,
                Sampling::Greedy,
                &Identity::new(0, 1),
            )
            .unwrap()
        ),
        0
    );
}

/// Sampled cycle mechanics with forced R = 3 and R = 4 (`test.widths` = K = 2, 3 alternating): exercises the
/// sampled wide-tile path at R = 3 and R = 4 end to end; same seed gives the same tokens, logprob bits, records
/// and cache; another seed gives different tokens.
#[test]
fn sampled_cycle_mechanics_r3_r4() {
    // Exercise both alternating widths for both seeds; 24 tokens in check-long.
    forced_mechanics(12);
}

#[test]
#[ignore = "check-long: sampled cycle mechanics r3 r4 over the full trajectory"]
fn sampled_cycle_mechanics_r3_r4_long() {
    forced_mechanics(24);
}

fn forced_mechanics(total: usize) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    let (seq, depth) = ("s2", 5);
    let run = |seed: u64| {
        let (mut cache, doc) = refs_sequence(seq, &m.cfg);
        let prompt = u32s(&doc["prompt_ids"]);
        let mut c = Cycle::start(
            &m,
            &d,
            &mut cache,
            &prompt,
            &prompt_taps(seq),
            adaptive(depth),
            &BIASES,
            sampled(seed, 1.0, 0.95),
            &comm,
        )
        .unwrap();
        c.test.fixed_depth = true;
        c.test.widths = (0..total).map(|i| if i % 2 == 0 { 2 } else { 3 }).collect();
        let (mut tokens, mut lps): (Vec<u32>, Vec<u32>) = (vec![], vec![]);
        while tokens.len() < total {
            let lim = Limits {
                max_emit: total - tokens.len(),
                stop: &|_| false,
            };
            let e = c.step(&m, &d, &mut cache, &lim, &comm).unwrap();
            assert_eq!(e.tokens.len(), e.logprobs.len());
            assert!(
                e.logprobs.iter().all(|l| l.is_finite() && *l <= 0.0),
                "{e:?}"
            );
            tokens.extend(&e.tokens);
            lps.extend(e.logprobs.iter().map(|l| l.to_bits()));
            assert_eq!(draws(&c), draws_expected(&c));
            if e.ended {
                break;
            }
        }
        assert_eq!(tokens.len(), total);
        let records: Vec<_> = c.records().iter().map(rec).collect();
        (tokens, lps, records, cache)
    };
    let (tokens, lps, records, cache) = run(7);
    assert!(
        records.iter().all(|r| r.5),
        "a non-finite packet: {records:?}"
    );
    assert!(
        records
            .iter()
            .enumerate()
            .all(|(i, r)| r.0 == if i % 2 == 0 { 3 } else { 4 }),
        "expected alternating R = 3, 4: {records:?}"
    );
    assert!(records.iter().any(|r| r.0 == 3) && records.iter().any(|r| r.0 == 4));
    let (tokens2, lps2, records2, cache2) = run(7);
    assert_eq!(tokens, tokens2, "tokens differ between same-seed runs");
    assert_eq!(lps, lps2, "logprobs differ between same-seed runs");
    assert_eq!(records, records2, "records differ between same-seed runs");
    assert_cache_eq("same-seed r3_r4 runs", &cache, &cache2);
    let (tokens3, ..) = run(8);
    assert_ne!(tokens, tokens3, "seeds 7 and 8 gave the same tokens");
}

/// The block depths the policy gives for records' final m, driven as `Cycle` drives it (the depth taken at the start
/// of each cycle, observed at its end) on the records' (R, m): what the records' `depth` must be.
fn policy_depths(
    depth: usize,
    sampled: bool,
    cycles: impl IntoIterator<Item = (usize, usize)>,
) -> Vec<usize> {
    let mut a = Adapt::new(depth, sampled);
    let mut block = depth;
    cycles
        .into_iter()
        .map(|(rows, m)| {
            let verified = block;
            block = a.depth();
            a.observe(verified, rows, m);
            verified
        })
        .collect()
}

/// The cycle at which a request that accepts nothing first verifies a depth-1 block: the policy decides after
/// `adapt::WINDOW` cycles, and the cycle after the decision still verifies the old block.
const FIRST_D1: usize = adapt::WINDOW as usize + 1;

/// Adaptive depth, sampled (s2, T 1, top_p 0.95, depth 5, no `fixed_depth`): on the random reduced
/// target the draft is almost never accepted, so the request drops to depth 1 from cycle [`FIRST_D1`] on (the cycles
/// before verify depth-5 blocks); the records' depths are the policy's on their (R, m); the RNG's draw count follows
/// the depths (`sampled_run`: 2 + Σ (2 · depth_c + 1) + the next block's depth); depth-1 cycles verify R = 2. The
/// same seed twice gives the same tokens, logprob bits, records and cache.
#[test]
fn adaptive_sampled_mechanics() {
    // Exercise the depth drop twice with identical RNG, logprob bits and caches. Full run in check-long.
    sampled_depth(21);
}

#[test]
#[ignore = "check-long: adaptive sampled depth through 40 tokens"]
fn adaptive_sampled_mechanics_long() {
    sampled_depth(40);
}

fn sampled_depth(total: usize) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let depth = 5;
    let (_, doc) = refs_sequence("s2", &m.cfg);
    let copy = &u32s(&doc["output_ids"])[10..10 + depth];
    let run = || sampled_run(&m, &d, sampled(11, 1.0, 0.95), total, copy, false);
    let (tokens, lps, records, cache) = run();
    let depths: Vec<usize> = records.iter().map(|r| r.7).collect();
    eprintln!(
        "adaptive sampled run: {} cycles, depths {depths:?}",
        records.len()
    );
    assert!(records.len() > FIRST_D1, "{records:?}");
    assert_eq!(
        depths,
        policy_depths(depth, true, records.iter().map(|r| (r.0, r.1))),
        "{records:?}"
    );
    assert!(depths[..FIRST_D1].iter().all(|&x| x == depth), "{depths:?}");
    assert!(depths[FIRST_D1..].iter().all(|&x| x == 1), "{depths:?}");
    assert!(
        records.iter().filter(|r| r.7 == 1).all(|r| r.0 == 2),
        "{records:?}"
    );
    let (tokens2, lps2, records2, cache2) = run();
    assert_eq!(tokens, tokens2, "tokens differ between same-seed runs");
    assert_eq!(lps, lps2, "logprobs differ between same-seed runs");
    assert_eq!(records, records2, "records differ between same-seed runs");
    assert_cache_eq("same-seed runs", &cache, &cache2);
}

/// Adaptive depth, greedy (s2, depth 5, no `fixed_depth`): the request drops to depth 1 from cycle
/// [`FIRST_D1`], probes depth 5 after 32 depth-1 cycles and drops again; the records' depths are the policy's on
/// their (R, m); and the tokens equal plain greedy decode's (the refs bundle's) bit for bit, before the drop (the
/// reference runtime's d5 natural run equals plain on this target: m = 0 throughout) and after it (d1 = plain).
#[test]
fn adaptive_greedy_matches_plain() {
    // Drop, probe, and drop again. Check-long also runs the remaining depth-1 cycles.
    greedy_depth(64);
}

#[test]
#[ignore = "check-long: adaptive greedy matches plain over all 130 tokens"]
fn adaptive_greedy_matches_plain_long() {
    greedy_depth(TOKENS);
}

fn greedy_depth(total: usize) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    let (seq, depth) = ("s2", 5);
    let (mut cache, doc) = refs_sequence(seq, &m.cfg);
    let prompt = u32s(&doc["prompt_ids"]);
    let plain = u32s(&doc["output_ids"]);
    let mut c = Cycle::start(
        &m,
        &d,
        &mut cache,
        &prompt,
        &prompt_taps(seq),
        depth,
        &BIASES,
        Sampling::Greedy,
        &comm,
    )
    .unwrap();
    let mut tokens = vec![];
    while tokens.len() < total {
        let lim = Limits {
            max_emit: total - tokens.len(),
            stop: &|_| false,
        };
        let e = c.step(&m, &d, &mut cache, &lim, &comm).unwrap();
        tokens.extend(e.tokens);
        if e.ended {
            break;
        }
    }
    let depths: Vec<usize> = c.records().iter().map(|r| r.depth).collect();
    eprintln!(
        "adaptive greedy run: {} cycles, depths {depths:?}",
        depths.len()
    );
    assert_eq!(
        depths,
        policy_depths(
            depth,
            false,
            c.records().iter().map(|r| (r.rows, r.accepted)),
        )
    );
    assert!(depths[..FIRST_D1].iter().all(|&x| x == depth), "{depths:?}");
    let probe = FIRST_D1 + adapt::PROBE_FIRST + 1;
    let probed = probe + adapt::PROBE_WINDOW as usize + 1;
    assert!(depths.len() > probed, "{depths:?}");
    assert!(
        depths[FIRST_D1..probe].iter().all(|&x| x == 1),
        "{depths:?}"
    );
    assert!(
        depths[probe..probed].iter().all(|&x| x == depth),
        "{depths:?}"
    );
    assert_eq!(depths[probed], 1, "{depths:?}");
    assert!(
        plain.len() >= total,
        "the refs bundle has {} tokens",
        plain.len()
    );
    assert_eq!(
        tokens,
        plain[..total],
        "tokens vs the refs bundle's plain decode"
    );
}

/// Clamps inside an accepted sampled block. s1 with the reference runtime's oracle drafts (`drafts_verified`, verified
/// with one-hot q) at T 0.05, where the target's top token has probability ≈ 1: the sampled run follows the reference
/// runtime's greedy cycles (asserted up to the cycle), and the first cycle with the reference runtime's m ≥ 3 accepts
/// several drafts. There a stop token at targets[1] and max_emit 2 each emit targets[..2] and end; the record has m 1,
/// an in-graph m ≥ 2, and no adoption (s1 is in mode A there: nothing is prepared; the sampled drop of a prepared block
/// is `sampled_cycle_mechanics`'); both leave the same cache.
#[test]
fn sampled_clamps_inside_a_block() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    let (seq, depth) = ("s1", 5);
    let run = format!("{seq}-oracle-d{depth}");
    let doc = json(&run_file(&run, "cycles.json"));
    let cycles = doc["cycles"].as_array().unwrap();
    let ref_tokens = u32s(&doc["tokens"]);
    let at = cycles
        .iter()
        .position(|cy| cy["accepted"].as_u64().unwrap() >= 3)
        .expect("a cycle with m >= 3");
    let targets = u32s(&cycles[at]["targets"]);
    let stop_t1 = |t: u32| t == targets[1];
    let cases: [(usize, Stop); 2] = [(TOKENS, &stop_t1), (2, &|_| false)];
    let mut caches = vec![];
    for (i, (max_emit, stop)) in cases.into_iter().enumerate() {
        let (mut cache, _) = refs_sequence(seq, &m.cfg);
        let prompt = u32s(&doc["prompt_ids"]);
        let mut c = Cycle::start(
            &m,
            &d,
            &mut cache,
            &prompt,
            &prompt_taps(seq),
            adaptive(depth),
            &BIASES,
            sampled(3, 0.05, 1.0),
            &comm,
        )
        .unwrap();
        c.test.fixed_depth = true;
        c.test.drafts = cycles[..=at]
            .iter()
            .map(|cy| u32s(&cy["drafts_verified"]))
            .collect();
        let free = Limits {
            max_emit: TOKENS,
            stop: &|_| false,
        };
        let mut emitted = vec![];
        for _ in 0..=at {
            emitted.extend(c.step(&m, &d, &mut cache, &free, &comm).unwrap().tokens);
        }
        assert_eq!(
            emitted,
            ref_tokens[..emitted.len()],
            "case {i}: T 0.05 left the reference runtime's tokens"
        );
        let before = crate::decode::position(&cache).unwrap();
        let e = c
            .step(&m, &d, &mut cache, &Limits { max_emit, stop }, &comm)
            .unwrap();
        assert_eq!(e.tokens, targets[..2], "case {i}");
        assert!(e.ended, "case {i}");
        let rec = c.records().last().unwrap();
        assert_eq!(rec.accepted, 1, "case {i}");
        // the reference runtime's in-graph m is 5 here; sampled, a near-tie row may reject earlier (observed: 3)
        assert!(rec.accepted_in_graph >= 2, "case {i}: {rec:?}");
        assert!(!rec.adopted, "case {i}: {rec:?}");
        assert_eq!(c.test.keys_beside, vec![false; at + 1], "the rings fill");
        assert_eq!(
            crate::decode::position(&cache).unwrap(),
            before + 2,
            "case {i}"
        );
        assert!(
            c.step(&m, &d, &mut cache, &free, &comm).is_err(),
            "case {i}"
        );
        caches.push(cache);
    }
    assert_cache_eq("stop vs max_emit", &caches[0], &caches[1]);
}

/// The f32 logits [V] of `token` decoded from `cache` (a clone), with the references' biases added as the GPU adds
/// them (an f32 add at the index).
fn biased_logits(m: &Model, cache: &Cache, token: u32) -> Vec<f32> {
    let mut c = cache.clone();
    let logits = m
        .decode_lazy(
            &Array::from_slice(&[token], &[1]),
            &mut c,
            &Identity::new(0, 1),
        )
        .unwrap();
    let mut l = logits.0.to_vec::<f32>().unwrap();
    for &(i, v) in &BIASES {
        l[i as usize] += v;
    }
    l
}

/// The f32 logits [V] of `token` on the wide-tile verify path (`R = SAMPLED_TILE_ROWS`, row 0) from `cache` (a clone),
/// plus the cache rolled back to `a = 0`. On the random-weights reduced model, wide-tile accumulation differs from
/// single-token rows by 1 ULP in early layers, which flips MoE router top-k on random weights; row 0 of wide tiles
/// is bit-identical across all R >= `SAMPLED_TILE_ROWS` and independent of the trailing draft tokens.
fn biased_logits_tiles(m: &Model, cache: &Cache, token: u32) -> (Vec<f32>, Cache) {
    let mut c = cache.clone();
    let comm = Identity::new(0, 1);
    let r = crate::kernels::dspark_verify::SAMPLED_TILE_ROWS;
    let drafts = vec![0u32; r - 1];
    let (trunk, stash) = m
        .verify_trunk(
            &Array::from_slice(&[token], &[1]),
            &Array::from_slice(&drafts, &[r as i32 - 1]),
            &BIASES,
            &mut c,
            &comm,
            r,
        )
        .unwrap();
    let row0 = ops::slice(&trunk.half, &[0, 0], &[1, m.cfg.vocab() as i32], &[1, 1]).unwrap();
    let l = row0.to_vec::<f32>().unwrap();
    m.rollback(&mut c, stash, 0).unwrap();
    (l, c)
}

/// The f32 logits [V] of `token` (row 0 of a ragged block of 3 rows, its drafts 0) on the kernels a batched verify
/// call of 3 or 4 rows runs (`Choice::of(3)`: the wide tiles for the projections, the rows kernels for the MoE, a mix
/// no single-sequence block runs), biases added as the head adds them, from `cache` (a clone). Row 0's bits do not
/// depend on the other rows (every kernel of that band is row by row).
fn biased_logits_mixed(m: &Model, cache: &Cache, token: u32) -> Vec<f32> {
    let mut c = cache.clone();
    let comm = Identity::new(0, 1);
    let ids = [Array::from_slice(&[token, 0, 0], &[3])];
    let choice = crate::batch::Choice::of(3);
    assert!(choice.tiles && !choice.mma, "{choice:?}");
    let (t, _) = m.trunk_batch(&ids, &mut [&mut c], &comm, choice).unwrap();
    let row0 = ops::slice(&t.half, &[0, 0], &[1, m.cfg.vocab() as i32], &[1, 1]).unwrap();
    let mut l = row0.to_vec::<f32>().unwrap();
    for &(i, v) in &BIASES {
        l[i as usize] += v;
    }
    l
}

/// The kernel band a verify row ran on, for the expected logits of [`sampled_distribution_batched`]: the rows
/// kernels (taken as the plain decode's logits, as [`sampled_distribution`] does), the projections on the tiles with
/// the rows-kernel MoE (a batched call of 3 or 4 rows), or the wide tiles with the `_mma` MoE (5 ..= 16 rows); with the
/// projections on the tensor unit, those with the `_mma` MoE (9 ..= 32 rows).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Band {
    Rows,
    Mixed,
    Tiles,
    Native,
}

impl Band {
    /// The band of a batched verify call of `n` rows (`Choice::of(n)`), `native` with the projections on the tensor
    /// unit; None above 16 rows without (the matmul band).
    fn of_call(n: usize, native: bool) -> Option<Band> {
        match n {
            n if native && NATIVE_ROWS.contains(&n) => Some(Band::Native),
            0..=2 => Some(Band::Rows),
            3..=4 => Some(Band::Mixed),
            5..=16 => Some(Band::Tiles),
            _ => None,
        }
    }
}

/// [`biased_logits_tiles`] with the projections and the head on the tensor unit.
fn biased_logits_native(on: &On, m: &Model, cache: &Cache, token: u32) -> (Vec<f32>, Cache) {
    on.solo(true);
    let out = biased_logits_tiles(m, cache, token);
    on.solo(false);
    out
}

/// `bins` equal-mass bins of p: tokens by p descending (index ascending on ties), token → bin
/// min(bins − 1, ⌊bins · mass before it⌋). Returns each token's bin (None where p = 0) and each bin's mass.
pub(crate) fn mass_bins(p: &[f64], bins: usize) -> (Vec<Option<usize>>, Vec<f64>) {
    let mut order: Vec<usize> = (0..p.len()).filter(|&i| p[i] > 0.0).collect();
    order.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
    let (mut bin, mut mass) = (vec![None; p.len()], vec![0.0; bins]);
    let mut before = 0.0;
    for i in order {
        let b = ((bins as f64 * before) as usize).min(bins - 1);
        bin[i] = Some(b);
        mass[b] += p[i];
        before += p[i];
    }
    (bin, mass)
}

/// Pearson's chi-square of observed counts against expected counts over bins; bins expected below 5 are pooled
/// (and the pool joins the last kept bin when it is below 5 too). Returns (χ², df).
pub(crate) fn chi2_bins(observed: &[f64], expected: &[f64]) -> (f64, usize) {
    let (mut cats, mut pool) = (vec![], (0.0, 0.0));
    for (&o, &e) in observed.iter().zip(expected) {
        if e >= 5.0 {
            cats.push((o, e));
        } else {
            pool = (pool.0 + o, pool.1 + e);
        }
    }
    if pool.1 >= 5.0 {
        cats.push(pool);
    } else if let Some(last) = cats.last_mut() {
        *last = (last.0 + pool.0, last.1 + pool.1);
    }
    let chi2 = cats.iter().map(|(o, e)| (o - e).powi(2) / e).sum();
    (chi2, cats.len() - 1)
}

/// s2 after an activation with the reference runtime's `main_tok` and `next_main` (fixed): the cache at
/// `next_main`'s position, the rings primed through the last prompt token, `main_tok`'s taps, the committed tokens.
struct Activated {
    base: Cache,
    rings: Rings,
    main_taps: Array,
    next_main: u32,
    history: Vec<u32>,
}

fn activated(m: &Model, d: &Draft) -> Activated {
    let comm = Identity::new(0, 1);
    let seq = "s2";
    let (mut base, doc) = refs_sequence(seq, &m.cfg);
    let prompt = u32s(&doc["prompt_ids"]);
    let out = u32s(&doc["output_ids"]);
    let n = prompt.len();
    let (_, last_taps) = m
        .decode_lazy_taps(&Array::from_slice(&[prompt[n - 1]], &[1]), &mut base, &comm)
        .unwrap();
    let (_, main_taps) = m
        .decode_lazy_taps(&Array::from_slice(&[out[0]], &[1]), &mut base, &comm)
        .unwrap();
    let mut rings = d.rings();
    for (start, taps) in prompt_taps(seq) {
        d.prime(&mut rings, &taps, start).unwrap();
    }
    d.prime(&mut rings, &last_taps, n as i64 - 1).unwrap();
    let mut history = prompt.clone();
    history.extend(&out[..2]);
    Activated {
        base,
        rings,
        main_taps,
        next_main: out[1],
        history,
    }
}

impl Activated {
    /// A request of policy `policy` from this state (`Cycle::from_parts`) and its cache (a clone of `base`).
    fn cycle(&self, d: &Draft, policy: impl Into<Policy>, sampling: Sampling) -> (Cycle, Cache) {
        self.cycle_with(d, policy, &BIASES, sampling)
    }

    /// [`Self::cycle`] with other logit biases.
    fn cycle_with(
        &self,
        d: &Draft,
        policy: impl Into<Policy>,
        biases: &[(u32, f32)],
        sampling: Sampling,
    ) -> (Cycle, Cache) {
        let c = Cycle::from_parts(
            d,
            self.rings.clone(),
            &self.main_taps,
            &Array::from_slice(&[self.next_main], &[1]),
            self.history.clone(),
            policy,
            biases,
            sampling,
            &Identity::new(0, 1),
        )
        .unwrap();
        (c, self.base.clone())
    }
}

/// The keep rule's acceptance of a draft whose `max(lp)` is `lp` (`draft::KEEP_FIT`): below `draft::KEEP_TAU` for the
/// first draft, the keep count is 1 whatever the drafts.
fn keep_accept(lp: f32) -> f32 {
    let [b0, b1, b2] = crate::dspark::draft::KEEP_FIT;
    let lp = lp.min(-1e-6);
    let logit = b0 + b1 * lp + b2 * (-lp.exp()).ln_1p();
    1.0 / (1.0 + (-logit).exp())
}
/// The reduced-model distribution test: speculative sampling through the whole cycle (draft, verify, residual,
/// bonus, prepared next blocks, copy proposals) emits tokens distributed as plain sampling's.
///
/// Setup: s2's prompt; the activation done once with the reference runtime's `main_tok` and `next_main` (fixed), the
/// rings primed; per seed `Cycle::from_parts` on clones of that state (depth 5) runs until it has emitted two tokens
/// t0, t1. Expected: t0 ~ p0 = plain's rule (f64 `sample::tests::reference`) on the logits of one decode of
/// `next_main`; t1 given t0 ~ p1|t0 on the logits of `next_main`, t0 decoded (one decode per distinct t0). Both use the
/// decode path's logits, the verify block's rows' bits may differ by rounding (immaterial at these sample sizes).
///
/// Statistic: `bins` equal-mass bins of each expected distribution (the token's rank in it, so a flat target with
/// thousands of tokens is testable); for t1 each seed's own conditional bins (a probability-integral transform),
/// expected counts summed per seed. Chi-square at α = 1e-3 per test, 4 tests (t0, t1 × {T 1 / top_p 0.95, T 0.6 /
/// top_p 1}): family-wise error ≤ 4e-3 (Bonferroni). Tokens outside the nucleus (p = 0) must never appear. The
/// emitted logprob of t0 is the model's (decode's biased logit − logsumexp, within the verify's rounding).
///
/// Power (long tier, N = 3000, 20 bins of 0.05): a mass shift of 0.02 between two bins has noncentrality
/// λ = N Σ δ²/m = 3000 · 2 · 4e-4 / 0.05 = 48 against χ²₁₉'s 1e-3 critical value ≈ 43.8: power ≈ 0.94 (normal
/// approximation of the noncentral χ²). The trimmed tier (N = 200, 10 bins) is mechanics plus a loose bound.
///
/// On the random reduced target the draft is almost never accepted (Σ min(p, q) ≈ 0): this test mostly covers the
/// residual path and the cycle around it; `sample::tests::spec_sampling_is_lossless` covers acceptance-heavy
/// regimes on synthetic p and q.
fn sampled_distribution(seeds: u64, bins: usize, forced_widths: &[usize], policy: Policy) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    let s2 = activated(&m, &d);
    let (base, next_main) = (&s2.base, s2.next_main);
    let tile_rows = crate::kernels::dspark_verify::SAMPLED_TILE_ROWS;
    // When `forced_widths` is non-empty, both cycles' widths are fixed (independent of sampled drafts x_j and RNG),
    // so every seed's target distribution is determined strictly by `forced_widths`.
    // When `forced_widths` is empty (unforced depth = 5), `draft_keep_from_maxes` computes `top_lps[1]` from
    // `markov(x_0)` (draft.rs:969-1006), so when `accept(conf[0]) >= KEEP_TAU` the chosen width K (and hence rows
    // vs wide-tiles on tp2-random) depends on the sampled draft token x_0. Conditioning the chi² reference on the
    // realized width in that case would condition on x_0. Instead:
    // - `conf[0]` is computed from `anchor` BEFORE sampling x_0, so `accept(conf[0]) < KEEP_TAU` is a pure function
    //   of the pre-acceptance context (t0, cache, rings) that guarantees `draft_keep` returns K = 1 (R = 2, rows)
    //   for every possible x_0 and RNG draw.
    // - Copy proposals (`rec.copy`) are deterministic functions of `history` + `t0`, also independent of x_0.
    // Restricting the unforced `t1 | t0` chi² to context-determined seeds filters only on t0 (zero bias on t1 | t0).
    let forced_c0_tiles = forced_widths.first().is_some_and(|&k| k + 1 >= tile_rows);
    let forced_c1_tiles = forced_widths
        .get(1)
        .or_else(|| forced_widths.first())
        .is_some_and(|&k| k + 1 >= tile_rows);
    let (l0, after_next) = if forced_c0_tiles {
        biased_logits_tiles(&m, base, next_main)
    } else {
        let mut after = base.clone();
        m.decode_lazy(&Array::from_slice(&[next_main], &[1]), &mut after, &comm)
            .unwrap();
        (biased_logits(&m, base, next_main), after)
    };
    let lse0 = crate::dspark::sample::tests::logsumexp(&l0);

    let alpha = 1e-3;
    let mut worst = 1.0f64;
    for (temperature, top_p) in [(1.0f32, 0.95f32), (0.6, 1.0)] {
        let start = std::time::Instant::now();
        let mut t0s = vec![];
        // Context-determined (t0, t1, c1_tiles) samples for t1 | t0.
        let mut t1_samples = vec![];
        let mut skipped_x_dep = 0usize;
        let mut lp_err = 0.0f64;
        for seed in 0..seeds {
            let request = sampled(1000 + seed, temperature, top_p);
            let (mut c, mut cache) = s2.cycle(&d, policy, request);
            if !forced_widths.is_empty() {
                c.test.widths = forced_widths.iter().copied().collect();
            }
            let (mut tokens, mut lps) = (vec![], vec![]);
            while tokens.len() < 2 {
                let lim = Limits {
                    max_emit: 8,
                    stop: &|_| false,
                };
                let e = c.step(&m, &d, &mut cache, &lim, &comm).unwrap();
                tokens.extend(e.tokens);
                lps.extend(e.logprobs);
            }
            let recs = c.records();
            if !forced_widths.is_empty() {
                for (i, r) in recs.iter().enumerate() {
                    if let Some(&k) = forced_widths.get(i) {
                        assert_eq!(r.rows, k + 1, "cycle {i} forced width K = {k}");
                    }
                }
                let c1_tiles = if recs[0].accepted >= 1 {
                    forced_c0_tiles
                } else {
                    forced_c1_tiles
                };
                t1_samples.push((tokens[0], tokens[1], c1_tiles));
            } else {
                // Cycle 0's conf[0] is fixed by (next_main, base, rings) and below KEEP_TAU on s2 -> always R = 2.
                assert!(
                    !recs[0].copy
                        && keep_accept(recs[0].conf[0]) < crate::dspark::draft::KEEP_TAU
                        && recs[0].rows == 2,
                    "seed {seed}: cycle 0 width not context-determined rows: {:?}",
                    recs[0]
                );
                if recs[0].accepted >= 1 {
                    t1_samples.push((tokens[0], tokens[1], false));
                } else if recs[1].copy {
                    t1_samples.push((tokens[0], tokens[1], recs[1].rows >= tile_rows));
                } else if keep_accept(recs[1].conf[0]) < crate::dspark::draft::KEEP_TAU {
                    assert_eq!(
                        recs[1].rows, 2,
                        "seed {seed}: accept(conf[0]) < KEEP_TAU must force R = 2"
                    );
                    t1_samples.push((tokens[0], tokens[1], false));
                } else {
                    // Width depends on top_lps[1] (markov(x_0)): exclude this t0 from the rows t1 | t0 chi².
                    skipped_x_dep += 1;
                }
            }
            lp_err = lp_err.max((lps[0] as f64 - (l0[tokens[0] as usize] as f64 - lse0)).abs());
            t0s.push(tokens[0]);
        }
        let ms = start.elapsed().as_secs_f64() * 1e3 / seeds as f64;
        assert!(
            skipped_x_dep * 4 < seeds as usize,
            "too many seeds ({skipped_x_dep} of {seeds}) had x-dependent cycle-1 width"
        );
        // t0
        let p0 = crate::dspark::sample::tests::reference(&l0, temperature, top_p).p;
        let (bin0, mass0) = mass_bins(&p0, bins);
        let mut obs = vec![0.0; bins];
        for &t0 in &t0s {
            let b = bin0[t0 as usize].unwrap_or_else(|| {
                panic!("T {temperature} top_p {top_p}: t0 {t0} outside p0's nucleus")
            });
            obs[b] += 1.0;
        }
        let exp: Vec<f64> = mass0.iter().map(|x| x * seeds as f64).collect();
        let (chi0, df0) = chi2_bins(&obs, &exp);
        // t1 | t0 (context-determined seeds only)
        let mut by_t0: HashMap<(u32, bool), Vec<u32>> = HashMap::new();
        for &(t0, t1, c1_tiles) in &t1_samples {
            by_t0.entry((t0, c1_tiles)).or_default().push(t1);
        }
        let (mut obs1, mut exp1) = (vec![0.0; bins], vec![0.0; bins]);
        for (&(t0, c1_tiles), t1s) in &by_t0 {
            let l1 = if c1_tiles {
                biased_logits_tiles(&m, &after_next, t0).0
            } else {
                biased_logits(&m, &after_next, t0)
            };
            let p1 = crate::dspark::sample::tests::reference(&l1, temperature, top_p).p;
            let (bin1, mass1) = mass_bins(&p1, bins);
            for &t1 in t1s {
                let b = bin1[t1 as usize].unwrap_or_else(|| {
                    panic!(
                        "T {temperature} top_p {top_p}: t1 {t1} after {t0} (tiles={c1_tiles}) outside the nucleus"
                    )
                });
                obs1[b] += 1.0;
                for (e, x) in exp1.iter_mut().zip(&mass1) {
                    *e += x;
                }
            }
        }
        let (chi1, df1) = chi2_bins(&obs1, &exp1);
        let (pv0, pv1) = (
            crate::dspark::sample::tests::chi2_sf(chi0, df0),
            crate::dspark::sample::tests::chi2_sf(chi1, df1),
        );
        let kept = p0.iter().filter(|&&x| x > 0.0).count();
        eprintln!(
            "T {temperature} top_p {top_p}: {seeds} seeds ({ms:.0} ms each, t1 tested {}/{seeds}, x-dep skipped {skipped_x_dep}), \
             p0 keeps {kept} tokens (top {:.3}), {} distinct t0; t0: χ²_{df0} = {chi0:.2} (p {pv0:.3e}); \
             t1|t0: χ²_{df1} = {chi1:.2} (p {pv1:.3e}); max |t0 logprob − ref| = {lp_err:.2e}",
            t1_samples.len(),
            p0.iter().copied().fold(0.0, f64::max),
            by_t0.len()
        );
        assert!(lp_err < 0.05, "t0's logprob is not the model's: {lp_err}");
        worst = worst.min(pv0).min(pv1);
    }
    assert!(
        worst >= alpha,
        "a distribution test rejected (p {worst:.3e} < {alpha})"
    );
}

/// 200 trials, 10 bins for natural widths. The routine `sampled_cycle_mechanics` checks the
/// mechanics; a handful of seeds would leave too few expected counts for χ².
#[test]
#[ignore = "check-long: 200-trial sampled distribution for natural widths"]
fn sampled_distribution_trimmed() {
    sampled_distribution(200, 10, &[], adaptive(5));
}

/// [`sampled_distribution`]'s full tier: 3000 seeds, 20 bins.
#[test]
#[ignore = "check-long: the reduced-model sampled distribution test at 3000 seeds"]
fn sampled_distribution_long() {
    sampled_distribution(3000, 20, &[], adaptive(5));
}

/// 200 trials, 10 bins for forced R = 3, 4. The routine `sampled_cycle_mechanics_r3_r4` checks the
/// mechanics; a handful of seeds would leave too few expected counts for χ².
#[test]
#[ignore = "check-long: 200-trial sampled distribution for forced R = 3, 4"]
fn sampled_distribution_r3_r4_trimmed() {
    sampled_distribution(200, 10, &[2, 3], adaptive(5));
}

/// [`sampled_distribution`] with forced R = 3 then R = 4 (`test.widths` = [2, 3]), full tier (check-long).
#[test]
#[ignore = "check-long: the reduced-model sampled distribution test at 3000 seeds with forced R = 3, 4"]
fn sampled_distribution_r3_r4_long() {
    sampled_distribution(3000, 20, &[2, 3], adaptive(5));
}

/// 200 trials, 10 bins for a request alone (`survival`) with forced widths: 1 then 4, and 3 then 2.
#[test]
#[ignore = "check-long: 200-trial sampled distribution for a request alone"]
fn sampled_distribution_alone_trimmed() {
    for widths in [[1, 4], [3, 2]] {
        sampled_distribution(200, 10, &widths, 5.into());
    }
}

/// [`sampled_distribution`] for a request alone (`survival`) with forced widths, full tier (check-long).
#[test]
#[ignore = "check-long: the sampled distribution of a request alone at 3000 seeds"]
fn sampled_distribution_alone_long() {
    sampled_distribution(3000, 20, &[4, 3], 5.into());
}

/// A request of the batched tests.
#[derive(Clone)]
struct Spec {
    /// Sampled (temperature, top_p, seed), else greedy.
    sampled: Option<(f32, f32, u64)>,
    depth: usize,
    /// Forced widths, cycled (empty: the keep count).
    widths: &'static [usize],
    /// Drafts to verify per cycle instead of the block's.
    drafts: Vec<Vec<u32>>,
    /// The tokens the request may emit in all.
    total: usize,
    stop: Option<u32>,
    /// From `Cycle::start` on s2 (its first step is the activation's), else from [`activated`]'s state.
    start: bool,
    /// From [`Cycle::join`] on s2's post-prefill cache (its first cycle verifies the last prompt token alone).
    join: bool,
}

impl Spec {
    fn new(sampled: Option<(f32, f32, u64)>, depth: usize, widths: &'static [usize]) -> Spec {
        Spec {
            sampled,
            depth,
            widths,
            drafts: vec![],
            total: 1000,
            stop: None,
            start: false,
            join: false,
        }
    }

    /// The request at a fixed depth with its hooks, and its cache.
    fn cycle(&self, m: &Model, d: &Draft, s2: &Activated) -> (Cycle, Cache) {
        let sampling = match self.sampled {
            Some((t, p, seed)) => sampled(seed, t, p),
            None => Sampling::Greedy,
        };
        let (mut c, cache) = if self.join {
            let (cache, doc) = refs_sequence("s2", &m.cfg);
            let prompt = u32s(&doc["prompt_ids"]);
            let c = Cycle::join(
                m,
                d,
                &cache,
                &prompt,
                &prompt_taps("s2"),
                adaptive(self.depth),
                &BIASES,
                sampling,
            )
            .unwrap();
            (c, cache)
        } else if self.start {
            let (mut cache, doc) = refs_sequence("s2", &m.cfg);
            let prompt = u32s(&doc["prompt_ids"]);
            let c = Cycle::start(
                m,
                d,
                &mut cache,
                &prompt,
                &prompt_taps("s2"),
                adaptive(self.depth),
                &BIASES,
                sampling,
                &Identity::new(0, 1),
            )
            .unwrap();
            (c, cache)
        } else {
            s2.cycle(d, adaptive(self.depth), sampling)
        };
        c.test.fixed_depth = true;
        c.test.widths = self.widths.iter().copied().cycle().take(64).collect();
        c.test.drafts = self.drafts.iter().cloned().collect();
        (c, cache)
    }

    fn stops(&self, t: u32) -> bool {
        self.stop == Some(t)
    }
}

/// A request's steps: its tokens, logprob bits, records, RNG draws (and the count expected), the row count of each
/// verify call it ran in, and its cache.
struct Outcome {
    tokens: Vec<u32>,
    lps: Vec<u32>,
    records: Vec<Rec>,
    draws: (u128, u128),
    block_rows: Vec<usize>,
    ended: bool,
    cache: Cache,
}

impl Outcome {
    /// `spec`'s request `c` (from `Cycle::start`, or from `Cycle::from_parts`: 2 activation draws fewer).
    fn of(spec: &Spec, c: &Cycle, cache: Cache, tokens: Vec<u32>, lps: Vec<u32>) -> Outcome {
        let from_parts = if spec.start { 0 } else { 2 };
        Outcome {
            tokens,
            lps,
            records: c.records().iter().map(rec).collect(),
            draws: (draws(c), draws_expected(c) - from_parts),
            block_rows: c.test.block_rows.clone(),
            ended: c.ended,
            cache,
        }
    }
}

/// `spec` alone for `steps` steps (or until it ends), verifying on `tile_rows`' band when given.
fn solo(
    m: &Model,
    d: &Draft,
    s2: &Activated,
    spec: &Spec,
    steps: usize,
    tile_rows: Option<usize>,
) -> Outcome {
    let comm = Identity::new(0, 1);
    let (mut c, mut cache) = spec.cycle(m, d, s2);
    c.test.tile_rows = tile_rows;
    let (mut tokens, mut lps) = (vec![], vec![]);
    for _ in 0..steps {
        let stop = |t| spec.stops(t);
        let lim = Limits {
            max_emit: spec.total - tokens.len(),
            stop: &stop,
        };
        let e = c.step(m, d, &mut cache, &lim, &comm).unwrap();
        tokens.extend(&e.tokens);
        lps.extend(e.logprobs.iter().map(|l| l.to_bits()));
        if e.ended {
            break;
        }
    }
    Outcome::of(spec, &c, cache, tokens, lps)
}

/// `specs` together through [`Cycle::step_batch`] for `steps` batched steps; a request that ended leaves the batch.
fn batched(m: &Model, d: &Draft, s2: &Activated, specs: &[Spec], steps: usize) -> Vec<Outcome> {
    batched_with(m, d, s2, specs, steps, &mut || {})
}

/// [`batched`], calling `after` after every batched step.
fn batched_with(
    m: &Model,
    d: &Draft,
    s2: &Activated,
    specs: &[Spec],
    steps: usize,
    after: &mut dyn FnMut(),
) -> Vec<Outcome> {
    let comm = Identity::new(0, 1);
    let n = specs.len();
    let mut cs: Vec<(Cycle, Cache)> = specs.iter().map(|s| s.cycle(m, d, s2)).collect();
    let (mut tokens, mut lps) = (vec![vec![]; n], vec![vec![]; n]);
    let stops: Vec<Box<dyn Fn(u32) -> bool>> = specs
        .iter()
        .map(|s| {
            let s = s.clone();
            Box::new(move |t| s.stops(t)) as Box<dyn Fn(u32) -> bool>
        })
        .collect();
    for _ in 0..steps {
        let active: Vec<usize> = (0..n).filter(|&i| !cs[i].0.ended).collect();
        if active.is_empty() {
            break;
        }
        let lims: Vec<Limits> = (0..n)
            .map(|i| Limits {
                max_emit: specs[i].total - tokens[i].len(),
                stop: &*stops[i],
            })
            .collect();
        let mut streams: Vec<CycleStream> = cs
            .iter_mut()
            .zip(&lims)
            .filter(|((c, _), _)| !c.ended)
            .map(|((cycle, cache), lim)| CycleStream { cycle, cache, lim })
            .collect();
        let out = Cycle::step_batch(&mut streams, m, d, &comm).unwrap();
        after();
        drop(streams);
        for (i, e) in active.into_iter().zip(out) {
            let e = e.unwrap_or_else(|e| panic!("stream {i}: {e:#}"));
            tokens[i].extend(&e.tokens);
            lps[i].extend(e.logprobs.iter().map(|l| l.to_bits()));
        }
    }
    cs.into_iter()
        .zip(tokens.into_iter().zip(lps))
        .zip(specs)
        .map(|(((c, cache), (t, l)), s)| Outcome::of(s, &c, cache, t, l))
        .collect()
}

/// The same request's outcomes are equal: tokens, logprob bits, records, draws and cache.
fn assert_same(what: &str, got: &Outcome, want: &Outcome) {
    assert_eq!(got.tokens, want.tokens, "{what}: tokens");
    assert_eq!(got.lps, want.lps, "{what}: logprob bits");
    assert_eq!(got.records, want.records, "{what}: records");
    assert_eq!(got.draws, want.draws, "{what}: draws");
    assert_eq!(got.ended, want.ended, "{what}: ended");
    assert_cache_eq(what, &got.cache, &want.cache);
}

/// [`Cycle::step_batch`] of one request is its [`Cycle::step`]; so is a batch where the other request is refused
/// (it ended: its outcome is an error, the request's own verify block has one stream). A sampled request at depth 5
/// with forced widths 2, 4, 1, 3 (rows and wide tiles): tokens, logprob bits, records, RNG draws (as
/// [`draws_expected`]) and the cache.
#[test]
fn step_batch_b1_is_step() {
    // Two width periods, alone and beside an ended request. Full run in check-long.
    b1_vs_step(8);
}

#[test]
#[ignore = "check-long: B=1 versus solo for 20 tokens"]
fn step_batch_b1_is_step_long() {
    b1_vs_step(20);
}

fn b1_vs_step(total: usize) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    let s2 = activated(&m, &d);
    let spec = Spec {
        total,
        ..Spec::new(Some((1.0, 0.95, 7)), 5, &[2, 4, 1, 3])
    };
    let want = solo(&m, &d, &s2, &spec, 100, None);
    assert_eq!(want.tokens.len(), total);
    assert_eq!(want.draws.0, want.draws.1, "draws");
    let alone = batched(&m, &d, &s2, std::slice::from_ref(&spec), 100);
    assert_same("B = 1", &alone[0], &want);
    // beside an ended request
    let (mut c, mut cache) = spec.cycle(&m, &d, &s2);
    let (mut done, mut done_cache) = s2.cycle(&d, 3, Sampling::Greedy);
    done.ended = true;
    let (mut tokens, mut lps) = (vec![], vec![]);
    while !c.ended {
        let (lim, free) = (
            Limits {
                max_emit: spec.total - tokens.len(),
                stop: &|_| false,
            },
            Limits {
                max_emit: 8,
                stop: &|_| false,
            },
        );
        let mut s = [
            CycleStream {
                cycle: &mut c,
                cache: &mut cache,
                lim: &lim,
            },
            CycleStream {
                cycle: &mut done,
                cache: &mut done_cache,
                lim: &free,
            },
        ];
        let mut out = Cycle::step_batch(&mut s, &m, &d, &comm).unwrap();
        assert!(out.pop().unwrap().is_err(), "an ended request stepped");
        let e = out.pop().unwrap().unwrap();
        tokens.extend(&e.tokens);
        lps.extend(e.logprobs.iter().map(|l| l.to_bits()));
    }
    let got = Outcome::of(&spec, &c, cache, tokens, lps);
    assert_same("beside an ended request", &got, &want);
}

/// Batched cycle mechanics: five requests through [`Cycle::step_batch`], each against its own solo run on
/// the same kernel band (`test.tile_rows` = 1: a batched call of 5 ..= 16 rows runs every row on the wide tiles with
/// the `_mma` MoE). The greedy ones bit for bit: tokens, logprob bits, records and cache. The batched draft pass of
/// several streams rounds its merged sums differently from a single stream's (docs/dspark.md section 2.4), so a sampled
/// request's q, and with it where its accept and residual draws land, is its solo run's only up to rounding: for d and e
/// the RNG draws (= [`draws_expected`]), the verify widths of every cycle and the stop rule (e ends exactly when it
/// emits its stop token), and `sampled_distribution_batched` checks their distribution.
///
/// - a: greedy, depth 5, from `Cycle::start` (its first step is the activation, beside the others' verify cycles),
///   forced widths 4, 1, 2, 3;
/// - b: greedy, depth 3, forced widths 2, 1;
/// - c: greedy, depth 5, the target's own next tokens as drafts (K = 2, all accepted) and 5 tokens in all: its second
///   cycle ends inside the block (m 1 of an in-graph 2);
/// - d: sampled T 1, top_p 0.95, depth 1;
/// - e: sampled T 0.6, top_p 1, depth 3, forced widths 1, 2, with its fifth token (of a free run) as a stop token.
///
/// Every batched verify call has 5 ..= 16 rows (asserted), so every row is on that band (a call of 3 or 4 rows would
/// run the rows-kernel MoE, which no solo block does).
#[test]
fn batched_greedy_mechanics() {
    // Through the stop token, all widths and the clamped oracle. Full run in check-long.
    mixed_batch(5, false);
}

/// [`batched_greedy_mechanics`] with the projections and the verify's head on the tensor unit, solo runs too
/// (`native::tests::On`): two greedy requests for one cycle, in a call of 11 rows. The five requests, over more cycles and
/// in wider blocks, are in the long test.
#[test]
fn native_batched_greedy_mechanics() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let s2 = activated(&m, &d);
    let on = On::new(&m);
    on.solo(true);
    let specs = [Spec::new(None, 5, &[5]), Spec::new(None, 5, &[4])];
    for (i, (spec, got)) in (specs.iter().zip(batched(&m, &d, &s2, &specs, 1))).enumerate() {
        assert_eq!(got.block_rows, [11], "request {i}");
        let want = solo(&m, &d, &s2, spec, 1, Some(1));
        assert_same(&format!("request {i}"), &got, &want);
    }
}

#[test]
#[ignore = "check-long: eight mixed greedy and sampled steps"]
fn batched_greedy_mechanics_long() {
    mixed_batch(8, false);
    mixed_batch(8, true);
}

/// The requests of [`batched_greedy_mechanics`] that change with the kernels of the projections.
struct Wide {
    a: &'static [usize],
    b: (usize, &'static [usize]),
    d: (usize, &'static [usize]),
    e: &'static [usize],
    /// The rows of every call.
    calls: std::ops::RangeInclusive<usize>,
}

fn mixed_batch(steps: usize, native: bool) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let s2 = activated(&m, &d);
    let on = native.then(|| On::new(&m));
    let wide = if let Some(on) = &on {
        on.solo(true);
        Wide {
            a: &[5, 4],
            b: (5, &[5, 4]),
            d: (5, &[3]),
            e: &[2, 3],
            calls: NATIVE_ROWS,
        }
    } else {
        Wide {
            a: &[4, 1, 2, 3],
            b: (3, &[2, 1]),
            d: (1, &[]),
            e: &[1, 2],
            calls: 5..=16,
        }
    };
    let oracle = solo(&m, &d, &s2, &Spec::new(None, 5, &[2]), 6, Some(1)).tokens;
    assert!(oracle.len() >= 5, "{oracle:?}");
    let e_free = Spec::new(Some((0.6, 1.0, 22)), 3, wide.e);
    let stop = solo(&m, &d, &s2, &e_free, steps, Some(1)).tokens[4];
    let specs = [
        Spec {
            start: true,
            ..Spec::new(None, 5, wide.a)
        },
        Spec::new(None, wide.b.0, wide.b.1),
        Spec {
            drafts: vec![oracle[0..2].to_vec(), oracle[3..5].to_vec()],
            total: 5,
            ..Spec::new(None, 5, &[])
        },
        Spec::new(Some((1.0, 0.95, 21)), wide.d.0, wide.d.1),
        Spec {
            stop: Some(stop),
            ..e_free
        },
    ];
    let got = batched(&m, &d, &s2, &specs, steps);
    for (i, (spec, got)) in specs.iter().zip(&got).enumerate() {
        let what = format!("request {}", ['a', 'b', 'c', 'd', 'e'][i]);
        eprintln!(
            "{what}: tokens {:?}, records {:?}, rows per call {:?}",
            got.tokens, got.records, got.block_rows
        );
        assert!(
            got.block_rows.iter().all(|n| wide.calls.contains(n)),
            "{what}: a verify call outside {:?} rows: {:?}",
            wide.calls,
            got.block_rows
        );
        let want = solo(&m, &d, &s2, spec, steps, Some(1));
        if spec.sampled.is_none() {
            assert_same(&what, got, &want);
            continue;
        }
        assert_eq!(got.draws.0, got.draws.1, "{what}: draws");
        let emitted: usize = got.records.iter().map(|r| r.1 + 1).sum();
        assert!(
            got.tokens.len() == emitted || got.ended,
            "{what}: {} tokens for records {:?}",
            got.tokens.len(),
            got.records
        );
        if !spec.widths.is_empty() {
            let widths = |o: &Outcome| o.records.iter().map(|r| r.0).collect::<Vec<_>>();
            let (g, w) = (widths(got), widths(&want));
            let n = g.len().min(w.len());
            assert_eq!(g[..n], w[..n], "{what}: forced widths");
        }
    }
    assert_eq!(got[2].tokens, oracle[..5], "c: the oracle drafts' tokens");
    assert!(got[2].ended, "c ends");
    let last = got[2].records.last().unwrap();
    assert_eq!(
        (last.1, last.2),
        (1, 2),
        "c ends inside its block: {last:?}"
    );
    let e = &got[4];
    assert_eq!(
        e.ended,
        e.tokens.contains(&stop),
        "e ends exactly when it emits its stop token: {:?}",
        e.tokens
    );
    assert!(
        !e.ended || e.tokens.last() == Some(&stop),
        "e ends at its stop token"
    );
    assert!(!got[0].ended && !got[1].ended && !got[3].ended);
}

/// [`Cycle::step_batch`] splits its streams into consecutive verify calls of at most `MAX_BATCH` streams, narrows each
/// call's widest streams to fit `MAX_BATCH_ROWS` rows ([`capped_widths`]), and each call is exactly what `step_batch`
/// on that call's streams alone runs: requests (greedy and sampled alternating, forced widths each cycle)
/// through one `step_batch` against the same requests in `step_batch` calls on the expected subsets, bit for bit
/// (tokens, logprob bits, records, draws, caches), and every request's calls have the expected row count (≤ 32).
///
/// - 9 requests of R 2: 18 rows but more than 8 streams, so calls of 8 (16 rows) and 1 (2 rows);
/// - 6 requests of R 5 and 3 of R 3: calls of 8 streams (36 rows, narrowed to 32: R 5, 5, 4, 4, 4, 4, 3, 3) and 1
///   (3 rows).
#[test]
fn step_batch_splits() {
    // Both splits and both row caps; long repeats on updated caches. Full run in check-long.
    split_batch(1);
}

#[test]
#[ignore = "check-long: both batch splits on two consecutive steps"]
fn step_batch_splits_long() {
    split_batch(2);
}

fn split_batch(steps: usize) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let s2 = activated(&m, &d);

    let spec = |i: usize, depth: usize, widths: &'static [usize]| {
        let sampled = (i % 2 == 1).then_some((1.0, 0.95, 300 + i as u64));
        Spec::new(sampled, depth, widths)
    };
    let wide: Vec<Spec> = (0..9)
        .map(|i| match i < 6 {
            true => spec(i, 5, &[4]),
            false => spec(i, 3, &[2]),
        })
        .collect();
    let many: Vec<Spec> = (0..9).map(|i| spec(i, 3, &[1])).collect();
    for (name, specs, split, rows) in [
        ("9 x R 2", &many, 8, [16, 2]),
        ("6 x R 5 + 3 x R 3", &wide, 8, [32, 3]),
    ] {
        assert!(rows.iter().all(|&n| n <= MAX_BATCH_ROWS) && split <= crate::batch::MAX_BATCH);
        let got = batched(&m, &d, &s2, specs, steps);
        let mut want = batched(&m, &d, &s2, &specs[..split], steps);
        want.extend(batched(&m, &d, &s2, &specs[split..], steps));
        for (i, (got, want)) in got.iter().zip(&want).enumerate() {
            let what = format!("{name}: request {i}");
            let n = rows[usize::from(i >= split)];
            assert_eq!(got.block_rows, vec![n; steps], "{what}: rows per call");
            if specs[i].sampled.is_some() {
                assert_eq!(got.draws.0, got.draws.1, "{what}: draws");
            }
            assert_same(&what, got, want);
        }
    }
}

/// The widths of a call: every block of 8 consecutive streams fits 32 rows, narrowed one draft at a time from the
/// widest stream, the later one on a tie; a block that fits is unchanged.
#[test]
fn capped_widths_fit_one_block() {
    assert_eq!(capped_widths(&[5; 6]), [5, 5, 4, 4, 4, 4]);
    assert_eq!(
        capped_widths(&[4, 4, 4, 4, 4, 4, 2, 2]),
        [4, 4, 3, 3, 3, 3, 2, 2]
    );
    assert_eq!(capped_widths(&[5; 8]), [3; 8]);
    assert_eq!(capped_widths(&[0, 5, 5, 5, 5, 5]), [0, 5, 5, 5, 5, 5]);
    assert_eq!(capped_widths(&[1, 5, 5, 5, 5, 5, 5]), [1, 4, 4, 4, 4, 4, 4]);
    assert_eq!(capped_widths(&[1; 9]), [1; 9]);
    // two blocks of streams: each capped on its own
    let mut nine = vec![5; 8];
    nine.push(5);
    assert_eq!(capped_widths(&nine), [3, 3, 3, 3, 3, 3, 3, 3, 5]);
}

/// The cap never takes one of a stream's first three drafts, whatever two to eight streams bring in whatever order: blocks
/// 3 deep keep the width of their rule beside ones of 4 (drafted alone) and 5 (greedy). Every multiset of widths.
#[test]
fn the_cap_leaves_three_drafts() {
    let mut capped = 0;
    for streams in 2..=crate::batch::MAX_BATCH as u32 {
        for code in 0..6usize.pow(streams) {
            let mut ks: Vec<usize> = (0..streams).map(|i| code / 6usize.pow(i) % 6).collect();
            if !ks.is_sorted() {
                continue;
            }
            for _ in 0..2 {
                let got = capped_widths(&ks);
                let rows: usize = got.iter().map(|k| k + 1).sum();
                assert!(rows <= MAX_BATCH_ROWS, "{ks:?}: {got:?}");
                for (&got, &k) in got.iter().zip(&ks) {
                    assert!(got == k || (3..k).contains(&got), "{ks:?}: {got}");
                }
                capped += usize::from(got != ks);
                ks.reverse();
            }
        }
    }
    assert!(capped > 100, "{capped}");
    assert_eq!(capped_widths(&[3, 5, 3, 4, 3, 5, 3, 3]), [3; 8]);
}

/// The verify-traffic capture ([`verify_traffic`]) off and on gives the same requests: tokens, logprob bits, records,
/// draws and caches bit for bit; off captures nothing. On, every call captures each of its verify blocks once, read
/// after the cycle's host read (none unread or failed): its streams (call slot, verified and uncapped widths, as the
/// records' R), every layer's routes on the block's actual MoE path, in range. A sampled request alone at R 2 (the
/// rows path), and 6 requests of R 5 with 3 of R 3 (a ragged block of 8 streams capped to 32 rows on the grouped
/// path, then one greedy stream of R 3 alone on the rows path), 3 steps.
#[test]
fn verify_traffic_off_on() {
    use crate::verify_traffic::{CallRoutes, Path, set_verify_traffic, take_verify_traffic};
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let s2 = activated(&m, &d);
    let n_layers = m.cfg.n_layers();
    let (topk, ne) = (
        m.cfg.text_config.num_experts_per_tok,
        m.cfg.text_config.n_routed_experts as i32,
    );
    let steps = 3;
    let spec = |i: usize, depth: usize, widths: &'static [usize]| {
        let sampled = (i % 2 == 1).then_some((1.0, 0.95, 400 + i as u64));
        Spec::new(sampled, depth, widths)
    };
    let alone = vec![spec(1, 5, &[1])];
    let wide: Vec<Spec> = (0..9)
        .map(|i| match i < 6 {
            true => spec(i, 5, &[4]),
            false => spec(i, 3, &[2]),
        })
        .collect();
    // per block: (slots, widths, uncapped widths, path)
    type Want = (Vec<usize>, Vec<usize>, Vec<usize>, Path);
    let wants: [(&str, &Vec<Spec>, Vec<Want>); 2] = [
        (
            "sampled alone R 2",
            &alone,
            vec![(vec![0], vec![2], vec![2], Path::Rows)],
        ),
        (
            "6 x R 5 + 3 x R 3",
            &wide,
            vec![
                (
                    (0..8).collect(),
                    vec![5, 5, 4, 4, 4, 4, 3, 3],
                    vec![5, 5, 5, 5, 5, 5, 3, 3],
                    Path::Grouped,
                ),
                (vec![8], vec![3], vec![3], Path::GroupedRows),
            ],
        ),
    ];
    for (name, specs, want) in wants {
        set_verify_traffic(false);
        let mut off_calls = vec![];
        let off = batched_with(&m, &d, &s2, specs, steps, &mut || {
            off_calls.push(take_verify_traffic())
        });
        assert!(
            off_calls.iter().all(|c| *c == CallRoutes::default()),
            "{name}: captured with the capture off"
        );
        set_verify_traffic(true);
        let mut calls = vec![];
        let on = batched_with(&m, &d, &s2, specs, steps, &mut || {
            calls.push(take_verify_traffic())
        });
        set_verify_traffic(false);
        for (i, (on, off)) in on.iter().zip(&off).enumerate() {
            assert_same(&format!("{name}: request {i}"), on, off);
        }
        assert_eq!(calls.len(), steps, "{name}");
        for (s, call) in calls.iter().enumerate() {
            let what = format!("{name}: step {s}");
            assert_eq!((call.unread, call.failed), (0, 0), "{what}");
            assert_eq!(call.blocks.len(), want.len(), "{what}: blocks");
            for (b, (block, (slots, widths, uncapped, path))) in
                call.blocks.iter().zip(&want).enumerate()
            {
                let what = format!("{what} block {b}");
                assert_eq!(block.block, b, "{what}");
                let got = |f: fn(&verify_traffic::StreamSlot) -> usize| -> Vec<usize> {
                    block.streams.iter().map(f).collect()
                };
                assert_eq!(&got(|x| x.slot), slots, "{what}: slots");
                assert_eq!(&got(|x| x.width), widths, "{what}: widths");
                assert_eq!(&got(|x| x.uncapped), uncapped, "{what}: uncapped");
                assert_eq!(block.rows, widths.iter().sum::<usize>(), "{what}: rows");
                for x in &block.streams {
                    let r = &on[x.slot];
                    assert_eq!(r.records[s].0, x.width, "{what}: slot {} R", x.slot);
                    assert_eq!(r.block_rows[s], block.rows, "{what}: slot {} call", x.slot);
                    assert_eq!(x.sampled, specs[x.slot].sampled.is_some(), "{what}");
                    assert!(x.context.is_some(), "{what}: context");
                }
                assert_eq!(block.layers.len(), n_layers, "{what}: layers");
                for (l, layer) in block.layers.iter().enumerate() {
                    assert_eq!((layer.layer, layer.path), (l, *path), "{what}");
                    assert_eq!(layer.ids.len(), block.rows * topk, "{what} layer {l}");
                    assert!(
                        layer.ids.iter().all(|e| (0..ne).contains(e)),
                        "{what} layer {l}: {:?}",
                        layer.ids
                    );
                }
            }
        }
    }
}

/// One run of [`batched_adaptive_depth`]: three requests from s2 (greedy depth 5, sampled T 1 / top_p 0.95 depth 5,
/// sampled T 0.6 / top_p 1 depth 3), adaptive depth on, no forced widths, stepped together `steps` times. Returns each
/// request's tokens, logprob bits, records (the time zeroed), RNG draws (and the count expected) and its depth now.
#[allow(clippy::type_complexity)]
fn adaptive_batch(
    m: &Model,
    d: &Draft,
    s2: &Activated,
    steps: usize,
) -> Vec<(Vec<u32>, Vec<u32>, Vec<CycleRecord>, (u128, u128), usize)> {
    let comm = Identity::new(0, 1);
    let mut cs: Vec<(Cycle, Cache)> = [
        (5, Sampling::Greedy),
        (5, sampled(31, 1.0, 0.95)),
        (3, sampled(32, 0.6, 1.0)),
    ]
    .into_iter()
    .map(|(depth, s)| s2.cycle(d, adaptive(depth), s))
    .collect();
    let mut out = vec![(vec![], vec![]); cs.len()];
    let lim = Limits {
        max_emit: 1000,
        stop: &|_| false,
    };
    for _ in 0..steps {
        let mut streams: Vec<CycleStream> = cs
            .iter_mut()
            .map(|(cycle, cache)| CycleStream {
                cycle,
                cache,
                lim: &lim,
            })
            .collect();
        let (emitted, times) = Cycle::step_batch_timed(&mut streams, m, d, &comm).unwrap();
        drop(streams);
        assert_eq!(times.blocks, 1);
        assert!(
            times.total >= times.begin + times.verify + times.read,
            "{times:?}"
        );
        for (o, e) in out.iter_mut().zip(emitted) {
            let e = e.unwrap();
            o.0.extend(e.tokens);
            o.1.extend(e.logprobs.iter().map(|l| l.to_bits()));
        }
    }
    cs.iter()
        .zip(out)
        .map(|((c, _), (tokens, lps))| {
            let records = c
                .records()
                .iter()
                .map(|r| CycleRecord {
                    ms: 0.0,
                    ..r.clone()
                })
                .collect();
            (
                tokens,
                lps,
                records,
                (draws(c), draws_expected(c) - 2),
                c.depth,
            )
        })
        .collect()
}

/// Adaptive depth in [`Cycle::step_batch`] (no `fixed_depth`), three requests in every call ([`adaptive_batch`]):
/// - each record carries its call: the streams' summed rows, 3 streams, the other two's tokens, the summed depths of
///   the blocks drafted (the next record's depth, the cycle's own at the end);
/// - each request's depths are the policy's, replayed offline from the records with `adapt::call_inputs` in stream
///   order: the batched cost and the others' tokens; on the random target nothing is accepted, so every request
///   drops to depth 1 (the depth-3 one too);
/// - every sampled request's RNG has drawn [`draws_expected`] (2 + Σ (2 · depth_c + 1) + the next depth, from
///   `from_parts`: 2 fewer);
/// - a second run is the same bit for bit (the ranks' twin).
#[test]
fn batched_adaptive_depth() {
    // Both passes through the depth drop in every stream. Full run in check-long.
    check_adaptive_batch(FIRST_D1 + 2);
}

#[test]
#[ignore = "check-long: adaptive batch through six depth-one steps"]
fn batched_adaptive_depth_long() {
    check_adaptive_batch(FIRST_D1 + 6);
}

fn check_adaptive_batch(steps: usize) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let s2 = activated(&m, &d);

    let got = adaptive_batch(&m, &d, &s2, steps);
    for (i, (_, _, recs, draws, depth)) in got.iter().enumerate() {
        assert_eq!(recs.len(), steps, "request {i}");
        // request 0 is greedy: no draws
        let want = if i == 0 { 0 } else { draws.1 };
        assert_eq!(draws.0, want, "request {i}: draws");
        let depths: Vec<usize> = recs.iter().map(|r| r.depth).collect();
        eprintln!("request {i}: depths {depths:?}, now {depth}");
        assert!(depths.contains(&1), "request {i} never dropped: {depths:?}");
    }
    // the depth each request drafted in cycle t: the block cycle t + 1 verifies, or its depth now
    let next = |i: usize, t: usize| got[i].2.get(t + 1).map_or(got[i].4, |r| r.depth);
    let mut policies = [
        Adapt::new(5, false),
        Adapt::new(5, true),
        Adapt::new(3, true),
    ];
    // the depth of the block each request verifies next
    let mut blocks = [5, 5, 3];
    for t in 0..steps {
        let call: Vec<adapt::CallRow> = (0..3)
            .map(|i| adapt::CallRow {
                rows: got[i].2[t].rows,
                accepted: got[i].2[t].accepted,
                depth: next(i, t),
            })
            .collect();
        let inputs = adapt::call_inputs(&call);
        for i in 0..3 {
            let r = &got[i].2[t];
            assert_eq!(r.depth, blocks[i], "request {i} cycle {t}: verified");
            blocks[i] = policies[i].depth();
            assert_eq!(next(i, t), blocks[i], "request {i} cycle {t}: drafted");
            let want = (
                call.iter().map(|c| c.rows).sum::<usize>(),
                3,
                call.iter().map(|c| c.accepted + 1).sum::<usize>() - (r.accepted + 1),
                call.iter().map(|c| c.depth).sum::<usize>(),
            );
            assert_eq!(
                (r.call_rows, r.call_streams, r.others, r.call_draft_rows),
                want,
                "request {i} cycle {t}"
            );
            policies[i].observe_batch(r.depth, r.accepted, inputs[i].0, inputs[i].1);
        }
    }
    let again = adaptive_batch(&m, &d, &s2, steps);
    for (i, (a, b)) in got.iter().zip(&again).enumerate() {
        assert_eq!(a.0, b.0, "request {i}: tokens");
        assert_eq!(a.1, b.1, "request {i}: logprob bits");
        assert_eq!(a.2, b.2, "request {i}: records");
        assert_eq!(a.3, b.3, "request {i}: draws");
    }
}
/// A sampled request whose verify rows are not finite (a NaN logit bias) fails and ends alone in a batch: the two
/// greedy requests beside it run on, each bit for bit its solo run on the tiles band (`test.tile_rows` 1; every call
/// has 5 ..= 16 rows, asserted): tokens, logprob bits, records, draws and cache. The failed request's verify rows
/// shared the call (11 rows) with theirs; its bias is added on its own rows only.
#[test]
fn a_non_finite_stream_ends_alone() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let s2 = activated(&m, &d);
    let comm = Identity::new(0, 1);
    let steps = 3;
    let specs = [
        Spec::new(None, 5, &[4]),
        Spec::new(None, 3, &[2]),
        Spec::new(Some((1.0, 0.95, 31)), 3, &[2]),
    ];
    let mut cs: Vec<(Cycle, Cache)> = specs.iter().map(|s| s.cycle(&m, &d, &s2)).collect();
    cs[2].0.biases = vec![(7, f32::NAN)];
    let (mut tokens, mut lps) = (vec![vec![]; 2], vec![vec![]; 2]);
    let lim = Limits {
        max_emit: 1000,
        stop: &|_| false,
    };
    for step in 0..steps {
        let mut streams: Vec<CycleStream> = cs
            .iter_mut()
            .filter(|(c, _)| !c.ended)
            .map(|(cycle, cache)| CycleStream {
                cycle,
                cache,
                lim: &lim,
            })
            .collect();
        let out = Cycle::step_batch(&mut streams, &m, &d, &comm).unwrap();
        drop(streams);
        assert_eq!(out.len(), if step == 0 { 3 } else { 2 }, "step {step}");
        for (i, e) in out.into_iter().enumerate() {
            match (i, e) {
                (2, Err(e)) => assert!(format!("{e:#}").contains("non-finite"), "{e:#}"),
                (2, Ok(e)) => panic!("the non-finite request emitted {e:?}"),
                (i, e) => {
                    let e = e.unwrap_or_else(|e| panic!("step {step} request {i}: {e:#}"));
                    tokens[i].extend(&e.tokens);
                    lps[i].extend(e.logprobs.iter().map(|l| l.to_bits()));
                }
            }
        }
    }
    assert!(cs[2].0.ended, "the non-finite request ended");
    for (i, ((c, cache), spec)) in cs.into_iter().zip(&specs).take(2).enumerate() {
        let what = format!("request {i}");
        assert!(
            c.test.block_rows.iter().all(|n| (5..=16).contains(n)),
            "{what}: {:?}",
            c.test.block_rows
        );
        assert_eq!(
            c.test.block_rows[0], 11,
            "{what}: the first call holds the failed request's rows"
        );
        let got = Outcome::of(
            spec,
            &c,
            cache,
            std::mem::take(&mut tokens[i]),
            std::mem::take(&mut lps[i]),
        );
        assert_same(&what, &got, &solo(&m, &d, &s2, spec, steps, Some(1)));
    }
}

/// A request of [`sampled_distribution_batched`]'s batch: sampled (T, top_p) or greedy, its depth, its forced widths.
#[derive(Clone, Copy)]
struct Mix {
    sampling: Option<(f32, f32)>,
    depth: usize,
    widths: &'static [usize],
}

const MIX: [Mix; 6] = [
    Mix {
        sampling: Some((1.0, 0.95)),
        depth: 5,
        widths: &[2, 3],
    },
    Mix {
        sampling: Some((0.6, 1.0)),
        depth: 5,
        widths: &[4, 1],
    },
    Mix {
        sampling: Some((1.0, 0.95)),
        depth: 5,
        widths: &[],
    },
    Mix {
        sampling: Some((0.6, 1.0)),
        depth: 3,
        widths: &[],
    },
    Mix {
        sampling: None,
        depth: 5,
        widths: &[1, 2],
    },
    Mix {
        sampling: None,
        depth: 3,
        widths: &[1, 1],
    },
];

/// [`MIX`] with six rows per greedy request.
const WIDE_MIX: [Mix; 6] = {
    let greedy = Mix {
        sampling: None,
        depth: 5,
        widths: &[5],
    };
    [MIX[0], MIX[1], MIX[2], MIX[3], greedy, greedy]
};

/// The greedy pick of logits: the first index of the maximum.
fn argmax(l: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in l.iter().enumerate() {
        if x > l[best] {
            best = i;
        }
    }
    best as u32
}

/// The smaller p-value of two χ² tests, as [`sampled_distribution`]'s, at (T, top_p) `setting`: the first tokens `t0s`
/// against plain's rule on the logits `l0`, and the second ones of `t1s` (t0, t1, band) each against it on `l1` (t0, band).
fn two_tokens(
    l0: &[f32],
    t0s: &[u32],
    t1s: &[(u32, u32, Band)],
    l1: &mut dyn FnMut(u32, Band) -> Vec<f32>,
    (temperature, top_p): (f32, f32),
    bins: usize,
) -> f64 {
    let p0 = crate::dspark::sample::tests::reference(l0, temperature, top_p).p;
    let (bin0, mass0) = mass_bins(&p0, bins);
    let mut obs = vec![0.0; bins];
    for &t0 in t0s {
        let b = bin0[t0 as usize].unwrap_or_else(|| {
            panic!("T {temperature} top_p {top_p}: t0 {t0} outside p0's nucleus")
        });
        obs[b] += 1.0;
    }
    let exp: Vec<f64> = mass0.iter().map(|x| x * t0s.len() as f64).collect();
    let (chi0, df0) = chi2_bins(&obs, &exp);
    let (mut obs1, mut exp1) = (vec![0.0; bins], vec![0.0; bins]);
    for &(t0, t1, band) in t1s {
        let p1 = crate::dspark::sample::tests::reference(&l1(t0, band), temperature, top_p).p;
        let (bin1, mass1) = mass_bins(&p1, bins);
        let b = bin1[t1 as usize].unwrap_or_else(|| {
            panic!(
                "T {temperature} top_p {top_p}: t1 {t1} after {t0} ({band:?}) outside the nucleus"
            )
        });
        obs1[b] += 1.0;
        for (e, x) in exp1.iter_mut().zip(&mass1) {
            *e += x;
        }
    }
    let (chi1, df1) = chi2_bins(&obs1, &exp1);
    let (pv0, pv1) = (
        crate::dspark::sample::tests::chi2_sf(chi0, df0),
        crate::dspark::sample::tests::chi2_sf(chi1, df1),
    );
    eprintln!(
        "T {temperature} top_p {top_p}: {} t0 (χ²_{df0} = {chi0:.2}, p {pv0:.3e}), {} t1 (χ²_{df1} = {chi1:.2}, \
         p {pv1:.3e})",
        t0s.len(),
        t1s.len()
    );
    pv0.min(pv1)
}

/// [`sampled_distribution`] through ragged batched verify: per seed one batch of the six requests of [`MIX`] from
/// clones of the same s2 state (each sampled one with its own seed), stepped together with [`Cycle::step_batch`] until
/// each has emitted two tokens t0, t1 (a request with two leaves the batch). Mixed: sampled at (T 1, top_p 0.95) and
/// (T 0.6, top_p 1), forced widths [2, 3] and [4, 1], unforced at depths 5 and 3, two greedy requests.
///
/// Cycle 0 is one verify call of 3 + 5 + 2 + 2 + 2 + 2 = 16 rows (asserted): every row on the wide tiles with the
/// `_mma` MoE, so the expected t0 is from that band's logits ([`biased_logits_tiles`]). t1 comes from cycle 0 (m ≥ 1:
/// the same band) or from cycle 1, whose band is its call's: shared by several requests, `Choice::of(N)` ([`Band`]:
/// the rows kernels up to 2 rows, the tiles with the rows-kernel MoE at 3 and 4 rows, [`biased_logits_mixed`], the
/// tiles with the `_mma` MoE from 5 to 16 rows); alone, the solo verify's choice (sampled: tiles from R 3; greedy: from
/// R 5); a cycle 1 call above 16 rows (the matmul band) is not tested (another request's width decides it,
/// independent of this request's tokens). The unforced requests' t1 is tested only where its cycle-1 width is
/// context-determined, as in [`sampled_distribution`]. Per setting the two requests' samples are pooled; the same
/// binning, χ² and Bonferroni (4 tests at 1e-3). The greedy requests emit their band's argmax tokens (t0 on the
/// tiles, t1 on its cycle's band), and every sampled request's RNG has drawn [`draws_expected`].
///
/// `native`: the projections and the head on the tensor unit in every call of 9 ..= 32 rows, cycle 0 and the wider cycle 1
/// calls ([`Band::Native`], [`biased_logits_native`]), and the head of every batched draft pass of 9 rows or more, as cycle
/// 0's is (asserted). `rows0`: cycle 0's rows, 16 of [`MIX`] or 24 of [`WIDE_MIX`].
///
/// It counts the t1 that follow a draft of cycle 0's batched pass, by accepted and rejected draft. As in
/// [`sampled_distribution`] almost none is accepted; [`sampled_distribution_draft_head`] has both.
fn sampled_distribution_batched(
    (mix, rows0): (&[Mix; 6], usize),
    native: bool,
    seeds: std::ops::Range<u64>,
    bins: usize,
) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = OnDraft::new(draft(&m), native);
    let comm = Identity::new(0, 1);
    let batches = seeds.end - seeds.start;
    let s2 = activated(&m, &d);
    let next_main = s2.next_main;
    let on = native.then(|| On::new(&m));
    let (first_band, (l0, after_next)) = match &on {
        Some(on) => (
            Band::Native,
            biased_logits_native(on, &m, &s2.base, next_main),
        ),
        None => (Band::Tiles, biased_logits_tiles(&m, &s2.base, next_main)),
    };
    let lse0 = crate::dspark::sample::tests::logsumexp(&l0);
    let g0 = argmax(&l0);
    let mut l1s: HashMap<(u32, Band), Vec<f32>> = HashMap::new();
    let mut l1 = |t0: u32, band: Band| -> Vec<f32> {
        l1s.entry((t0, band))
            .or_insert_with(|| match band {
                Band::Tiles => biased_logits_tiles(&m, &after_next, t0).0,
                Band::Native => {
                    biased_logits_native(on.as_ref().expect("on"), &m, &after_next, t0).0
                }
                Band::Mixed => biased_logits_mixed(&m, &after_next, t0),
                Band::Rows => biased_logits(&m, &after_next, t0),
            })
            .clone()
    };
    let settings = [(1.0f32, 0.95f32), (0.6, 1.0)];
    // per setting: t0s, (t0, t1, band) samples
    let mut t0s = vec![vec![]; 2];
    let mut t1_samples = vec![vec![]; 2];
    let (mut skipped_x_dep, mut skipped_band, mut alone) = (0usize, 0usize, 0usize);
    // tested t1 after a draft of the batched pass: rejected, accepted
    let mut after_draft = [0usize; 2];
    let mut lp_err = 0.0f64;
    let start = std::time::Instant::now();
    for seed in seeds {
        let mut cs: Vec<(Cycle, Cache)> = mix
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let sampling = match x.sampling {
                    Some((t, p)) => sampled(1_000_000 + 8 * seed + i as u64, t, p),
                    None => Sampling::Greedy,
                };
                let (mut c, cache) = s2.cycle(&d, adaptive(x.depth), sampling);
                c.test.widths = x.widths.iter().copied().collect();
                (c, cache)
            })
            .collect();
        let mut emitted: Vec<(Vec<u32>, Vec<f32>)> = vec![(vec![], vec![]); mix.len()];
        let lim = Limits {
            max_emit: 8,
            stop: &|_| false,
        };
        while emitted.iter().any(|e| e.0.len() < 2) {
            let active: Vec<usize> = (0..mix.len()).filter(|&i| emitted[i].0.len() < 2).collect();
            let mut streams: Vec<CycleStream> = cs
                .iter_mut()
                .zip(&emitted)
                .filter(|(_, e)| e.0.len() < 2)
                .map(|((cycle, cache), _)| CycleStream {
                    cycle,
                    cache,
                    lim: &lim,
                })
                .collect();
            HEAD_CALLS.set(0);
            let out = Cycle::step_batch(&mut streams, &m, &d, &comm).unwrap();
            drop(streams);
            if active.len() == mix.len() && emitted.iter().all(|e| e.0.is_empty()) {
                // the verify's head and the draft's, two dispatches each
                assert_eq!(HEAD_CALLS.get(), if native { 4 } else { 0 });
            }
            for (i, e) in active.into_iter().zip(out) {
                let e = e.unwrap();
                emitted[i].0.extend(e.tokens);
                emitted[i].1.extend(e.logprobs);
            }
        }
        for (i, ((c, _), (tokens, lps))) in cs.iter().zip(&emitted).enumerate() {
            let x = &mix[i];
            let (recs, rows) = (c.records(), &c.test.block_rows);
            let what = format!("seed {seed} request {i}");
            assert_eq!(rows[0], rows0, "{what}: cycle 0's call: {rows:?}");
            let r0 = x.widths.first().map_or(2, |k| k + 1);
            assert_eq!(recs[0].rows, r0, "{what}: cycle 0 {:?}", recs[0]);
            // t1's band: cycle 0's, or cycle 1's call's
            let band = if recs[0].accepted >= 1 {
                Some(first_band)
            } else if rows[1] == recs[1].rows {
                alone += 1;
                let from = match x.sampling {
                    Some(_) => crate::kernels::dspark_verify::SAMPLED_TILE_ROWS,
                    None => crate::kernels::dspark_verify::TILE_ROWS,
                };
                Some(if rows[1] >= from {
                    Band::Tiles
                } else {
                    Band::Rows
                })
            } else {
                let band = Band::of_call(rows[1], native);
                if band.is_none() {
                    skipped_band += 1;
                }
                band
            };
            let Some((t, p)) = x.sampling else {
                assert_eq!(tokens[0], g0, "{what}: greedy t0");
                if let Some(band) = band {
                    assert_eq!(
                        tokens[1],
                        argmax(&l1(g0, band)),
                        "{what}: greedy t1 ({band:?})"
                    );
                }
                continue;
            };
            // from_parts: no activation picks
            assert_eq!(draws(c), draws_expected(c) - 2, "{what}: draws");
            let s = settings.iter().position(|&st| st == (t, p)).unwrap();
            lp_err = lp_err.max((lps[0] as f64 - (l0[tokens[0] as usize] as f64 - lse0)).abs());
            t0s[s].push(tokens[0]);
            let determined = if !x.widths.is_empty() || recs[0].accepted >= 1 {
                true
            } else {
                // as sampled_distribution: cycle 0 is context-determined (R 2); cycle 1's width only when its first
                // draft's keep acceptance is below KEEP_TAU, or for a copy
                assert!(
                    !recs[0].copy && keep_accept(recs[0].conf[0]) < crate::dspark::draft::KEEP_TAU,
                    "{what}: cycle 0 width not context-determined: {:?}",
                    recs[0]
                );
                if recs[1].copy || keep_accept(recs[1].conf[0]) < crate::dspark::draft::KEEP_TAU {
                    true
                } else {
                    skipped_x_dep += 1;
                    false
                }
            };
            if let (true, Some(band)) = (determined, band) {
                if recs[0].accepted == 0 && !recs[1].copy {
                    after_draft[usize::from(recs[1].accepted_in_graph >= 1)] += 1;
                }
                t1_samples[s].push((tokens[0], tokens[1], band));
            }
        }
    }
    let per = 2 * batches as usize;
    assert!(
        skipped_x_dep * 4 < per && skipped_band * 4 < per,
        "too many untested t1: {skipped_x_dep} width x-dependent, {skipped_band} above 16 rows"
    );
    let alpha = 1e-3;
    let mut worst = 1.0f64;
    for (s, &setting) in settings.iter().enumerate() {
        worst = worst.min(two_tokens(
            &l0,
            &t0s[s],
            &t1_samples[s],
            &mut l1,
            setting,
            bins,
        ));
    }
    eprintln!(
        "{batches} batches ({:.0} ms each): t1 skipped {skipped_x_dep} (width x-dependent), {skipped_band} (above 16 \
         rows); {alone} cycle-1 calls alone; max |t0 logprob − ref| = {lp_err:.2e}",
        start.elapsed().as_secs_f64() * 1e3 / batches as f64
    );
    eprintln!(
        "t1 after a draft of the batched pass: {} rejected, {} accepted",
        after_draft[0], after_draft[1]
    );
    // the pass's head was on the tensor unit in a `native` run
    let least = if native { 5 * batches as usize / 2 } else { 0 };
    assert!(
        after_draft[0] + after_draft[1] >= least,
        "{after_draft:?} of at least {least}"
    );
    assert!(lp_err < 0.05, "t0's logprob is not the model's: {lp_err}");
    assert!(
        worst >= alpha,
        "a distribution test rejected (p {worst:.3e} < {alpha})"
    );
}

/// 200 trials, 10 bins for ragged batches. The routine `batched_greedy_mechanics` checks the
/// mechanics; a handful of seeds would leave too few expected counts for χ².
#[test]
#[ignore = "check-long: 200-trial sampled distribution for ragged batches"]
fn sampled_distribution_batched_trimmed() {
    sampled_distribution_batched((&MIX, 16), false, 0..200, 10);
}

/// The first two tokens of requests that draft by [`survival`] in calls of three are distributed as plain sampling's, at
/// the widths their own blocks choose: per seed one at (T 1, top_p 0.95), one at (T 0.6, top_p 1) and a greedy one of 5
/// rows, for two calls. The first verifies blocks 4 deep, drafted alone, the second those 3 deep that the first drafted.
/// Whatever the widths, a call has 9 to 15 rows, so every row is on the wide tiles ([`Band::Tiles`]) and no sample is
/// conditioned on a width, which may depend on the first token's draft. χ² as in [`sampled_distribution_batched`].
#[test]
#[ignore = "check-long: 200-trial sampled distribution for groups that draft by survival"]
fn sampled_distribution_groups() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    let s2 = activated(&m, &d);
    let (l0, after_next) = biased_logits_tiles(&m, &s2.base, s2.next_main);
    let mut l1s: HashMap<u32, Vec<f32>> = HashMap::new();
    let mut l1 = |t0: u32, _: Band| -> Vec<f32> {
        l1s.entry(t0)
            .or_insert_with(|| biased_logits_tiles(&m, &after_next, t0).0)
            .clone()
    };
    let settings = [(1.0f32, 0.95f32), (0.6, 1.0)];
    let (mut t0s, mut t1s) = (vec![vec![]; 2], vec![vec![]; 2]);
    let mut widths = std::collections::BTreeMap::<(usize, usize), usize>::new();
    for seed in 0..200 {
        let mut cs: Vec<(Cycle, Cache)> = (0..2)
            .map(|i| {
                let (t, p) = settings[i];
                s2.cycle(&d, 5, sampled(2_000_000 + 8 * seed + i as u64, t, p))
            })
            .collect();
        cs.push(s2.cycle(&d, 5, Sampling::Greedy));
        cs[2].0.test.widths = [4, 4].into();
        let mut tokens = vec![vec![]; 3];
        let lim = Limits {
            max_emit: 8,
            stop: &|_| false,
        };
        for _ in 0..2 {
            let mut streams: Vec<CycleStream> = cs
                .iter_mut()
                .map(|(cycle, cache)| CycleStream {
                    cycle,
                    cache,
                    lim: &lim,
                })
                .collect();
            let out = Cycle::step_batch(&mut streams, &m, &d, &comm).unwrap();
            drop(streams);
            for (tokens, e) in tokens.iter_mut().zip(out) {
                tokens.extend(e.unwrap().tokens);
            }
        }
        for (i, tokens) in tokens[..2].iter().enumerate() {
            let c = &cs[i].0;
            assert!(c.test.block_rows.iter().all(|n| (9..=15).contains(n)));
            for (r, depth) in c.records().iter().zip([4, 3]) {
                assert!(r.survival && !r.copy && r.depth == depth, "{r:?}");
                *widths.entry((depth, r.rows - 1)).or_default() += 1;
            }
            t0s[i].push(tokens[0]);
            t1s[i].push((tokens[0], tokens[1], Band::Tiles));
        }
    }
    eprintln!("(depth, width): {widths:?}");
    for (s, setting) in settings.into_iter().enumerate() {
        let p = two_tokens(&l0, &t0s[s], &t1s[s], &mut l1, setting, 10);
        assert!(p >= 1e-3, "a distribution test rejected (p {p:.3e})");
    }
}

/// Projections and heads on the tensor unit: 16 rows in cycle 0.
#[test]
#[ignore = "check-long: 200-trial sampled distribution on the tensor unit at 16 rows"]
fn sampled_distribution_batched_native_16() {
    sampled_distribution_batched((&MIX, 16), true, 0..200, 10);
}

/// Projections and heads on the tensor unit: 24 rows in cycle 0, on seeds that no other test has.
#[test]
#[ignore = "check-long: 200-trial sampled distribution on the tensor unit at 24 rows"]
fn sampled_distribution_batched_native_24() {
    sampled_distribution_batched((&WIDE_MIX, 24), true, 10_000..10_200, 10);
}

/// The tokens that share nearly all of the mass in [`sampled_distribution_draft_head`], on both ranks' halves of the
/// vocabulary and none in the prompt, and the bias that gives it to them.
const FEW: [u32; 8] = [
    20_011, 33_013, 46_021, 57_037, 71_039, 84_047, 97_001, 110_017,
];
const FEW_BIAS: f32 = 60.0;

/// The emitted tokens follow the target's distribution when the drafts come from the batched pass's head on the tensor unit,
/// whether a draft is accepted or rejected.
///
/// The random reduced models favour different tokens, so [`sampled_distribution_batched`] sees rejected drafts
/// only. Here a bias on [`FEW`] tokens, the same for target and draft as for any request, leaves the choice to those: p
/// and q overlap, and both outcomes are common. Per seed a batch of eight sampled requests, in turn at (T 1, top_p 0.95)
/// and (T 0.6, top_p 1), runs two cycles from clones of s2's state, each verifying `width` drafts per request, so
/// 8 (width + 1) rows. Cycle 0's drafts are each request's own; its next blocks of `depth` drafts come from one batched
/// pass, whose head runs on the tensor unit, as the verify's does (both asserted).
///
/// Tested is x, the first token of cycle 1, given the tokens of cycle 0: x is the pass's first draft when that was
/// accepted, else a draw from the residual (p − q)⁺. Whichever it is, x ~ p (as [`sampled_distribution`]'s t1, with
/// its binning and χ², one test per setting at 1e-3). A context copy instead of the block is left out. About a quarter of
/// the drafts are accepted, so 350 batches give at least `LEAST` of either kind, which is asserted.
fn sampled_distribution_draft_head(
    (width, depth): (usize, usize),
    seeds: std::ops::Range<u64>,
    bins: usize,
) {
    const LEAST: usize = 500;
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = OnDraft::new(draft(&m), true);
    let on = On::new(&m);
    let comm = Identity::new(0, 1);
    let s2 = activated(&m, &d);
    assert!(FEW.iter().all(|t| !s2.history.contains(t)));
    let biases: Vec<(u32, f32)> = (BIASES.into_iter())
        .chain(FEW.map(|t| (t, FEW_BIAS)))
        .collect();
    let settings = [(1.0f32, 0.95f32), (0.6, 1.0)];
    // the logits after `next_main` and the tokens `prefix`, as the verify's rows have them
    let mut after_one: HashMap<u32, Cache> = HashMap::new();
    let (_, start) = biased_logits_native(&on, &m, &s2.base, s2.next_main);
    let mut logits = |prefix: &[u32]| -> Vec<f32> {
        let (first, rest) = prefix.split_first().expect("cycle 0's tokens");
        let mut l = None;
        let mut cache = match after_one.get(first) {
            Some(c) if !rest.is_empty() => c.clone(),
            _ => {
                let (row, c) = biased_logits_native(&on, &m, &start, *first);
                after_one.insert(*first, c.clone());
                l = Some(row);
                c
            }
        };
        for &t in rest {
            let (row, c) = biased_logits_native(&on, &m, &cache, t);
            (l, cache) = (Some(row), c);
        }
        let mut l = l.expect("a token");
        for t in FEW {
            l[t as usize] += FEW_BIAS;
        }
        l
    };
    // per prefix and setting: lse of the logits, the logits, the bins of [`FEW`] and every bin's mass
    type Expected = (f64, [f32; 8], [Option<usize>; 8], Vec<f64>);
    let mut expected: HashMap<(Vec<u32>, usize), Expected> = HashMap::new();
    let (mut obs, mut exp) = (vec![vec![0.0; bins]; 2], vec![vec![0.0; bins]; 2]);
    let (mut counts, mut copies, mut lp_err) = ([[0usize; 2]; 2], 0, 0.0f64);
    for seed in seeds {
        let mut cs: Vec<(Cycle, Cache)> = (0..8)
            .map(|i| {
                let (t, p) = settings[i % 2];
                let sampling = sampled(1_000_000 + 8 * seed + i as u64, t, p);
                let (mut c, cache) = s2.cycle_with(&d, adaptive(depth), &biases, sampling);
                c.test.widths = [width; 2].into();
                (c, cache)
            })
            .collect();
        let lim = Limits {
            max_emit: 100,
            stop: &|_| false,
        };
        let mut steps = [0, 1].map(|step| {
            let mut streams: Vec<CycleStream> = cs
                .iter_mut()
                .map(|(cycle, cache)| CycleStream {
                    cycle,
                    cache,
                    lim: &lim,
                })
                .collect();
            HEAD_CALLS.set(0);
            let out = Cycle::step_batch(&mut streams, &m, &d, &comm).unwrap();
            // the verify's head and the draft's, two dispatches each; in cycle 1 requests that verified a copy may draft
            // once more
            let calls = HEAD_CALLS.get();
            assert!(
                calls == 4 || calls > 4 && step == 1,
                "cycle {step}: {calls}"
            );
            out.into_iter().map(Result::unwrap).collect::<Vec<_>>()
        });
        for (i, (c, _)) in cs.iter().enumerate() {
            let [first, second] = &mut steps;
            let (prefix, x, lp) = (
                std::mem::take(&mut first[i].tokens),
                second[i].tokens[0],
                second[i].logprobs[0],
            );
            let r = &c.records()[1];
            if r.copy {
                copies += 1;
                continue;
            }
            assert_eq!(c.test.block_rows, [8 * (width + 1); 2]);
            assert!(
                c.records()[0].adopted,
                "seed {seed} request {i}: drafted alone"
            );
            let s = i % 2;
            let (lse, l, bin, mass) =
                expected
                    .entry((prefix, s))
                    .or_insert_with_key(|(prefix, s)| {
                        let l = logits(prefix);
                        let (t, top_p) = settings[*s];
                        let p = crate::dspark::sample::tests::reference(&l, t, top_p).p;
                        let (bin, mass) = mass_bins(&p, bins);
                        (
                            crate::dspark::sample::tests::logsumexp(&l),
                            FEW.map(|t| l[t as usize]),
                            FEW.map(|t| bin[t as usize]),
                            mass,
                        )
                    });
            let at = FEW.iter().position(|&t| t == x).expect("one of FEW");
            lp_err = lp_err.max((f64::from(lp) - (f64::from(l[at]) - *lse)).abs());
            obs[s][bin[at].expect("inside the nucleus")] += 1.0;
            for (e, x) in exp[s].iter_mut().zip(mass) {
                *e += *x;
            }
            counts[s][usize::from(r.accepted_in_graph >= 1)] += 1;
        }
    }
    let [rejected, accepted] = [0, 1].map(|a| counts[0][a] + counts[1][a]);
    eprintln!(
        "{} rows: {rejected} rejected and {accepted} accepted drafts of the tensor unit's head, {copies} copies, {} \
         prefixes, max |logprob − ref| = {lp_err:.2e}",
        8 * (width + 1),
        expected.len()
    );
    assert!(
        rejected >= LEAST && accepted >= LEAST,
        "too few of one kind to test: {counts:?}"
    );
    assert!(lp_err < 0.05, "the logprob is not the model's: {lp_err}");
    let mut worst = 1.0f64;
    for (s, &(temperature, top_p)) in settings.iter().enumerate() {
        let (chi, df) = chi2_bins(&obs[s], &exp[s]);
        let p = crate::dspark::sample::tests::chi2_sf(chi, df);
        eprintln!(
            "T {temperature} top_p {top_p}: {} rejected, {} accepted (χ²_{df} = {chi:.2}, p {p:.3e})",
            counts[s][0], counts[s][1]
        );
        worst = worst.min(p);
    }
    assert!(
        worst >= 1e-3,
        "a distribution test rejected (p {worst:.3e})"
    );
}

/// 16 verify rows, 24 draft rows (one tile).
#[test]
#[ignore = "check-long: 350-trial sampled distribution after drafts of the tensor unit's head at 16 rows"]
fn sampled_distribution_draft_head_16() {
    sampled_distribution_draft_head((1, 3), 20_000..20_350, 10);
}

/// 24 verify rows, 40 draft rows (two tiles).
#[test]
#[ignore = "check-long: 350-trial sampled distribution after drafts of the tensor unit's head at 24 rows"]
fn sampled_distribution_draft_head_24() {
    sampled_distribution_draft_head((2, 5), 30_000..30_350, 10);
}

/// [`sampled_distribution_batched`]'s full tier: 3000 batches, 20 bins.
#[test]
#[ignore = "check-long: the ragged batched sampled distribution test at 3000 batches"]
fn sampled_distribution_batched_long() {
    sampled_distribution_batched((&MIX, 16), false, 0..3000, 20);
}

/// A joined request ([`Cycle::join`]): its first cycle verifies the last prompt token alone (one row, depth 0, no
/// accept uniforms) and emits one token; the cache holds the prefill and every emitted token but the last after
/// every step. Greedy, alone, its tokens are [`Cycle::start`]'s (both read the target's argmax; the verify row and
/// the decode round alike on this model); beside two requests in [`Cycle::step_batch`], a sampled joined request's
/// first call has one row more than the others' and its RNG draws are [`draws_expected`] less 2.
#[test]
fn join_mechanics() {
    // Greedy join and subsequent verifies; all six sampled steps. Full run in check-long.
    joined(8);
}

#[test]
#[ignore = "check-long: join versus start through 24 greedy tokens"]
fn join_mechanics_long() {
    joined(24);
}

fn joined(total: usize) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let s2 = activated(&m, &d);
    let prefilled = refs_sequence("s2", &m.cfg).0;
    let n0 = crate::decode::position(&prefilled).unwrap() as usize;
    // greedy, alone, against the activation's start
    let join = Spec {
        join: true,
        total,
        ..Spec::new(None, 5, &[])
    };
    let start = Spec {
        start: true,
        total,
        ..Spec::new(None, 5, &[])
    };
    let comm = Identity::new(0, 1);
    let (mut c, mut cache) = join.cycle(&m, &d, &s2);
    let mut tokens: Vec<u32> = vec![];
    while !c.ended {
        let lim = Limits {
            max_emit: join.total - tokens.len(),
            stop: &|_| false,
        };
        let e = c.step(&m, &d, &mut cache, &lim, &comm).unwrap();
        if tokens.is_empty() {
            assert_eq!(e.tokens.len(), 1, "the joined cycle emits main_tok alone");
        }
        tokens.extend(&e.tokens);
        if !e.ended {
            let pos = crate::decode::position(&cache).unwrap() as usize;
            assert_eq!(
                pos,
                n0 + tokens.len(),
                "the cache after {} tokens",
                tokens.len()
            );
        }
    }
    let r0 = &c.records()[0];
    assert_eq!((r0.rows, r0.depth, r0.accepted), (1, 0, 0), "{r0:?}");
    let want = solo(&m, &d, &s2, &start, 100, None);
    assert_eq!(tokens, want.tokens, "joined vs started, greedy");
    // sampled, beside two requests
    let specs = [
        Spec::new(None, 3, &[2, 1]),
        Spec {
            join: true,
            ..Spec::new(Some((1.0, 0.95, 31)), 5, &[2, 3])
        },
        Spec::new(Some((0.6, 1.0, 32)), 3, &[1, 2]),
    ];
    let out = batched(&m, &d, &s2, &specs, 6);
    let j = &out[1];
    assert_eq!(j.draws.0, j.draws.1, "joined draws");
    assert_eq!(j.records[0].0, 1, "the joined first cycle's rows");
    assert_eq!(j.records[0].7, 0, "the joined first cycle's depth");
    assert_eq!(j.block_rows[0], 1 + 3 + 2, "the first call: 1 + R 3 + R 2");
    assert_eq!(out[0].block_rows[0], j.block_rows[0]);
    let pos = crate::decode::position(&j.cache).unwrap() as usize;
    assert!(pos >= n0 + 6, "6 cycles: at least 6 tokens");
    for o in &out {
        assert_eq!(o.records.len(), 6);
    }
}

/// The joined request's first token is distributed as plain sampling's: per seed, a sampled request joins a call
/// beside a greedy one of R = 5 (6 rows: the wide tiles with the `_mma` MoE), and its first token t0 is binned
/// against plain's rule on the logits of the last prompt token on that band ([`biased_logits_tiles`] of the
/// post-prefill cache). Chi-square at α = 1e-3 per setting (T 1 / top_p 0.95, T 0.6 / top_p 1); the emitted
/// logprob is the model's.
fn sampled_distribution_joined(seeds: u64, bins: usize) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    let s2 = activated(&m, &d);
    let (prefilled, doc) = refs_sequence("s2", &m.cfg);
    let prompt = u32s(&doc["prompt_ids"]);
    let l0 = biased_logits_tiles(&m, &prefilled, prompt[prompt.len() - 1]).0;
    let lse0 = crate::dspark::sample::tests::logsumexp(&l0);
    let mut worst = 1.0f64;
    for (temperature, top_p) in [(1.0f32, 0.95f32), (0.6, 1.0)] {
        let (mut t0s, mut lp_err) = (vec![], 0.0f64);
        for seed in 0..seeds {
            let other = Spec::new(None, 5, &[4]);
            let joined = Spec {
                join: true,
                ..Spec::new(Some((temperature, top_p, 5_000_000 + seed)), 5, &[])
            };
            let (mut a, mut ca) = other.cycle(&m, &d, &s2);
            let (mut b, mut cb) = joined.cycle(&m, &d, &s2);
            let lim = Limits {
                max_emit: 8,
                stop: &|_| false,
            };
            let mut streams = [
                CycleStream {
                    cycle: &mut a,
                    cache: &mut ca,
                    lim: &lim,
                },
                CycleStream {
                    cycle: &mut b,
                    cache: &mut cb,
                    lim: &lim,
                },
            ];
            let mut out = Cycle::step_batch(&mut streams, &m, &d, &comm).unwrap();
            let e = out.pop().unwrap().unwrap();
            assert_eq!(e.tokens.len(), 1);
            assert_eq!(b.test.block_rows, [6], "one call of 6 rows");
            lp_err =
                lp_err.max((e.logprobs[0] as f64 - (l0[e.tokens[0] as usize] as f64 - lse0)).abs());
            t0s.push(e.tokens[0]);
        }
        let p0 = crate::dspark::sample::tests::reference(&l0, temperature, top_p).p;
        let (bin0, mass0) = mass_bins(&p0, bins);
        let mut obs = vec![0.0; bins];
        for &t0 in &t0s {
            let b = bin0[t0 as usize].unwrap_or_else(|| {
                panic!("T {temperature} top_p {top_p}: t0 {t0} outside the nucleus")
            });
            obs[b] += 1.0;
        }
        let exp: Vec<f64> = mass0.iter().map(|x| x * seeds as f64).collect();
        let (chi, df) = chi2_bins(&obs, &exp);
        let pv = crate::dspark::sample::tests::chi2_sf(chi, df);
        eprintln!(
            "joined T {temperature} top_p {top_p}: {seeds} seeds; t0: χ²_{df} = {chi:.2} (p {pv:.3e}); \
             max |t0 logprob − ref| = {lp_err:.2e}"
        );
        assert!(lp_err < 0.05, "t0's logprob is not the model's: {lp_err}");
        worst = worst.min(pv);
    }
    assert!(
        worst >= 1e-3,
        "a distribution test rejected (p {worst:.3e})"
    );
}

/// 200 trials, 10 bins for joined requests. The routine `join_mechanics` checks the
/// mechanics; a handful of seeds would leave too few expected counts for χ².
#[test]
#[ignore = "check-long: 200-trial sampled distribution for joined requests"]
fn sampled_distribution_joined_trimmed() {
    sampled_distribution_joined(200, 10);
}

/// [`sampled_distribution_joined`]'s full tier: 3000 seeds, 20 bins.
#[test]
#[ignore = "check-long: the joined request's sampled distribution at 3000 seeds"]
fn sampled_distribution_joined_long() {
    sampled_distribution_joined(3000, 20);
}

/// The index keys the verify appends to the kv-source layers' slot 3 are queued every cycle, not left as a lazy graph
/// for the first block that scores a selection (position 511 on the ratio-1 layer, 1,023 on the ratio-2 layers, where
/// they were 40,000 ops and ~90 ms in one cycle). After a cycle's `async_eval` the views the verify left are
/// evaluated: below position 511 nothing else reads them.
#[test]
fn index_keys_are_queued_each_cycle() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    let s2 = activated(&m, &d);
    let spec = Spec {
        start: true,
        total: 40,
        ..Spec::new(Some((1.0, 0.95, 5)), 5, &[])
    };
    let (mut c, mut cache) = spec.cycle(&m, &d, &s2);
    let mut checked = 0;
    for _ in 0..8 {
        let lim = Limits {
            max_emit: 40,
            stop: &|_| false,
        };
        c.step(&m, &d, &mut cache, &lim, &comm).unwrap();
        leo_mlx::synchronize().unwrap();
        if c.test.index_views.is_empty() {
            continue; // the activation step runs no verify
        }
        assert_eq!(c.test.index_views.len(), m.cfg.kv_source_layers().len());
        assert!(c.test.index_views.iter().all(|v| v.is_available()));
        checked += 1;
    }
    assert!(checked >= 6, "{checked} verify cycles");
}

/// The same for the batched cycle: every stream's views are queued after its block's verify.
#[test]
fn index_keys_are_queued_each_batched_cycle() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    let s2 = activated(&m, &d);
    let spec = |seed| Spec {
        start: true,
        total: 40,
        ..Spec::new(Some((1.0, 0.95, seed)), 3, &[])
    };
    let (sa, sb) = (spec(5), spec(6));
    let mut a = sa.cycle(&m, &d, &s2);
    let mut b = sb.cycle(&m, &d, &s2);
    let mut checked = 0;
    for _ in 0..6 {
        let lim = Limits {
            max_emit: 40,
            stop: &|_| false,
        };
        let mut s = [
            CycleStream {
                cycle: &mut a.0,
                cache: &mut a.1,
                lim: &lim,
            },
            CycleStream {
                cycle: &mut b.0,
                cache: &mut b.1,
                lim: &lim,
            },
        ];
        for r in Cycle::step_batch(&mut s, &m, &d, &comm).unwrap() {
            r.unwrap();
        }
        leo_mlx::synchronize().unwrap();
        for (c, _) in [&a, &b] {
            if c.test.index_views.is_empty() {
                continue;
            }
            assert!(c.test.index_views.iter().all(|v| v.is_available()));
            checked += 1;
        }
    }
    assert!(checked >= 8, "{checked} verify cycles");
}
