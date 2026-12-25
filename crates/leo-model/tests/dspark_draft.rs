//! The DSpark draft against the one-Mac references (`<data>/dspark-refs/<sha>`, tests/refs.lock line
//! `dspark-refs`; docs/dspark.md sections 9, 10): the real draft stages of test-draft (rank 1's split, identity
//! sums) with the reduced target's embedding and whole head (the references' `head="whole"`), driven by the
//! recorded taps, anchors and accepted counts of the reference runtime's own cycles.
//!
//! - `prime_rebuilds_primed_rings`: the prompt-capture calls rebuild each run's primed ring (c0) bit for bit;
//! - `cycles_replay`: per run, the first draft (d0) and the next draft of every cycle (up to the cut) whose taps are
//!   recorded (cycles 1 ... 16): drafts, their log-probabilities (and the sha256 of the rows), keep, the stage outputs
//!   and draft logits of d0 / d1 / p1, the prepared / adopted decision, and the rings after each cycle (sha256, and
//!   the keys of cycles 1 ... 8) bit for bit. The check cuts each run at cycle 8; `cycles_replay_all` goes to 16.
//!
//! Missing data fails. Both take the GPU lock and load the draft once per process.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use leo_mlx::{Array, Dtype, eval, ops};
use leo_model::Config;
use leo_model::dspark::draft::{Draft, DraftBlock, Rings};
use leo_model::fixtures::{Bundle, WholeHead, bundle, json};
use leo_tp::Identity;
use leo_weights::WeightSource;
use serde_json::Value;
use sha2::{Digest, Sha256};

fn comm() -> WholeHead {
    WholeHead(Identity::new(1, 2))
}

fn draft() -> &'static Mutex<Draft> {
    static DRAFT: OnceLock<Mutex<Draft>> = OnceLock::new();
    DRAFT.get_or_init(|| {
        let dspark = leo_paths::test_draft();

        let cfg = Config::from_dir(&dspark).unwrap();
        let target = leo_model::fixtures::Weights::reduced().unwrap();
        let embed = target.get("language_model.embed.weight").unwrap();
        let head = target.get("language_model.head.weight").unwrap();
        let w = leo_model::fixtures::Weights::draft().unwrap();
        Mutex::new(Draft::load_parts(&w, &cfg, embed, head, 1, 2).unwrap())
    })
}

fn tensors(p: &Path) -> HashMap<String, Array> {
    assert!(p.is_file(), "missing {}", p.display());
    leo_mlx::safetensors::load(p).unwrap()
}

/// The raw bits of an array (bf16 / f16 as u16, f32 as u32, others as they are), as the recorder hashes them.
fn raw(a: &Array) -> Vec<u8> {
    // The shim evaluates and packs strided arrays. Hash the bytes directly,
    // without a host conversion to integers and back.
    const { assert!(cfg!(target_endian = "little")) };
    leo_mlx_sys::shim::array_to_bytes(a.as_ffi()).unwrap()
}

fn same(a: &Array, b: &Array) -> bool {
    a.dtype() == b.dtype() && a.shape() == b.shape() && raw(a) == raw(b)
}

fn sha(a: &Array) -> String {
    Sha256::digest(raw(a))
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn u32s(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn token(v: u32) -> Array {
    Array::from_slice(&[v], &[1])
}

/// The prompt-capture calls of a sequence appended to fresh rings.
fn primed(d: &Draft, refs: &Bundle, seq: &str) -> Rings {
    let meta = json(&refs.file("meta.json"));
    let calls = meta["cycles"]["prime"][seq].as_array().unwrap().clone();
    let t = tensors(&refs.file(&format!("cycles/prime/{seq}.safetensors")));
    let mut rings = d.rings();
    for (i, c) in calls.iter().enumerate() {
        let taps = &t[&format!("call{i}.taps")];
        assert_eq!(taps.shape()[0] as u64, c["rows"].as_u64().unwrap());
        assert_eq!(sha(taps), c["sha256"].as_str().unwrap(), "{seq} call {i}");
        d.prime(&mut rings, taps, c["start"].as_i64().unwrap())
            .unwrap();
    }
    rings
}

/// The references' logit bias (EOS, id 1 in the reduced model): mlx-lm's `logit_bias={eos: -100}`.
const BIAS_EOS: f32 = -100.0;

#[test]
fn prime_rebuilds_primed_rings() {
    let _g = leo_mlx::test::gpu_lock();
    let refs = bundle("dspark-refs");
    let d = draft().lock().unwrap();
    for seq in ["s1", "s2", "s3"] {
        let rings = primed(&d, &refs, seq);
        for run in ["natural-d1", "natural-d5"] {
            let file = |f: &str| refs.file(&format!("cycles/{seq}-{run}/{f}"));
            let doc = json(&file("cycles.json"));
            let t = tensors(&file("cycles.safetensors"));
            let start = &doc["start"]["ring_offsets"];
            assert_eq!(rings.offset(), start[0].as_i64().unwrap(), "{seq}-{run}");
            for (s, k) in rings.keys().iter().enumerate() {
                let want = &t[&format!("c0.ring{s}")];
                assert!(
                    same(k.as_ref().unwrap(), want),
                    "{seq}-{run}: primed ring {s} differs ({:?} vs {:?})",
                    k.as_ref().unwrap().shape(),
                    want.shape()
                );
            }
        }
    }
}

/// Mismatches of one run, as text.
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

/// The block's proposal against a cycle record's (drafts, log-probabilities, keep, rows' sha256).
fn check_proposal(r: &mut Report, at: &str, b: &DraftBlock, cycle: &Value, keep_known: bool) {
    let mut arrays = b.arrays();
    arrays.push(&b.logits);
    eval(&arrays).unwrap();
    let drafts = b.drafts.to_vec::<u32>().unwrap();
    r.eq(
        &format!("{at} drafts"),
        drafts.clone(),
        u32s(&cycle["drafts_proposed"]),
    );
    let lps: Vec<f32> = drafts
        .iter()
        .zip(&b.lps)
        .map(|(&t, row)| row.to_vec::<f32>().unwrap()[t as usize])
        .collect();
    let want: Vec<f32> = cycle["draft_logprobs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    r.eq(
        &format!("{at} draft logprobs (bits)"),
        lps.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want.iter().map(|v| v.to_bits()).collect(),
    );
    let rows = ops::stack(&b.lps.iter().collect::<Vec<_>>(), 0).unwrap();
    r.eq(
        &format!("{at} lps sha256"),
        sha(&rows),
        cycle["draft_lps_sha256"].as_str().unwrap().to_string(),
    );
    if keep_known {
        let keep = b
            .keep
            .as_ref()
            .map(|k| ops::astype(k, Dtype::I32).unwrap().to_vec::<i32>().unwrap()[0] as i64);
        r.eq(&format!("{at} keep"), keep, cycle["keep"].as_i64());
    }
}

/// The block's stage outputs and logits against `<label>.*` of drafts.safetensors.
fn check_details(r: &mut Report, b: &DraftBlock, det: &HashMap<String, Array>, label: &str) {
    for (s, (h, pre)) in b.stages.iter().enumerate() {
        for (what, got) in [("h", h), ("pre", pre)] {
            let key = format!("{label}.stage{s}.{what}");
            let want = det
                .get(&key)
                .unwrap_or_else(|| panic!("{}: no {key}", r.name));
            r.eq(&key, same(got, want), true);
        }
    }
    let key = format!("{label}.draft_logits");
    r.eq(&key, same(&b.logits, &det[&key]), true);
}

fn check_rings(
    r: &mut Report,
    at: &str,
    rings: &Rings,
    cycle: &Value,
    t: &HashMap<String, Array>,
    n: usize,
) {
    r.eq(
        &format!("{at} ring offset"),
        rings.offset(),
        cycle["ring_offsets"][0].as_i64().unwrap(),
    );
    for (s, k) in rings.keys().iter().enumerate() {
        let k = k.as_ref().unwrap();
        r.eq(
            &format!("{at} ring{s} sha256"),
            sha(k),
            cycle["ring_keys_sha256"][s].as_str().unwrap().to_string(),
        );
        if let Some(want) = t.get(&format!("c{n}.ring{s}")) {
            r.eq(&format!("{at} ring{s} keys"), same(k, want), true);
        }
    }
}

fn replay(d: &Draft, refs: &Bundle, seq: &str, config: &str, depth: usize, limit: usize) -> Report {
    let name = format!("{seq}-{config}-d{depth}");
    let file = |f: &str| refs.file(&format!("cycles/{name}/{f}"));
    let doc = json(&file("cycles.json"));
    let t = tensors(&file("cycles.safetensors"));
    let det = tensors(&file("drafts.safetensors"));
    let cycles = doc["cycles"].as_array().unwrap();
    let mut r = Report {
        name: name.clone(),
        bad: vec![],
        checked: 0,
    };
    let keep_known = config == "natural";
    let biases = [(1u32, BIAS_EOS)];
    let c = comm();
    let mut rings = primed(d, refs, seq);
    let start = ops::expand_dims(&t["start.taps"], &[0]).unwrap();
    let anchor = token(cycles[0]["next_main"].as_u64().unwrap() as u32);
    let mut block = d
        .draft(&mut rings, &start, &anchor, depth, &biases, &c)
        .unwrap();
    check_proposal(&mut r, "d0", &block, &cycles[0], keep_known);
    check_details(&mut r, &block, &det, "d0");
    let last = (cycles.len().min(17) - 1).min(limit);
    for n in 1..=last {
        let cy = &cycles[n - 1];
        let next = &cycles[n];
        let at = format!("cycle {n}");
        let taps = ops::expand_dims(&t[&format!("c{n}.taps")], &[0]).unwrap();
        let rows = cy["R"].as_u64().unwrap() as i32;
        r.eq(&format!("{at} taps rows"), taps.shape()[1], rows);
        let m = cy["accepted"].as_u64().unwrap() as usize;
        let mg = cy["accepted_in_graph"].as_u64().unwrap() as usize;
        let targets = u32s(&cy["targets"]);
        let prepared = d
            .prepare(
                &rings,
                &taps,
                &Array::from_slice(&[mg as i32], &[1]),
                &token(targets[mg]),
                depth,
                &biases,
                &c,
            )
            .unwrap();
        r.eq(
            &format!("{at} prepared"),
            prepared.is_some(),
            cy["prepared"].as_bool().unwrap(),
        );
        if n == 1
            && let Some(p) = &prepared
        {
            check_details(&mut r, p, &det, "p1");
        }
        let adopt = prepared.is_some() && m == mg;
        r.eq(
            &format!("{at} adopted"),
            adopt,
            cy["adopted"].as_bool().unwrap(),
        );
        block = match prepared {
            Some(mut p) if adopt => {
                d.adopt(&mut rings, &mut p, m + 1).unwrap();
                p
            }
            _ => {
                let committed = ops::slice(
                    &taps,
                    &[0, 0, 0],
                    &[1, m as i32 + 1, taps.shape()[2]],
                    &[1, 1, 1],
                )
                .unwrap();
                let anchor = token(next["next_main"].as_u64().unwrap() as u32);
                let b = d
                    .draft(&mut rings, &committed, &anchor, depth, &biases, &c)
                    .unwrap();
                if n == 1 {
                    check_details(&mut r, &b, &det, "d1");
                }
                b
            }
        };
        check_rings(&mut r, &at, &rings, cy, &t, n);
        check_proposal(&mut r, &format!("{at} next"), &block, next, keep_known);
    }
    r
}

/// Replays `(seq, config, depth, cycles)`: each run's first `cycles` cycles (ring keys are saved for 1 ... 8, taps
/// for 1 ... 16).
fn replays(cases: &[(&str, &str, usize, usize)]) {
    let _g = leo_mlx::test::gpu_lock();
    let refs = bundle("dspark-refs");
    let d = draft().lock().unwrap();
    let mut bad = vec![];
    for &(seq, config, depth, cycles) in cases {
        let r = replay(&d, &refs, seq, config, depth, cycles);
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

/// The draft against the reference runtime's cycles 1 ... 8 (the cycles with saved ring keys), always with the d0 / d1
/// / p1 stage details. What the draft's output depends on, and the run that covers it:
///
/// | dependence | run |
/// |---|---|
/// | depth 1 / depth 5 | `s2-natural-d1`, `s3-oracle-d1` / the others |
/// | keep known (natural: drafts, keep) | `s1-natural-d5`, `s2-natural-d1` |
/// | in-graph m vs m (oracle: m = 0 and 1 at d1, 0 ... 5 at d5) | `s2-oracle-d5`, `s3-oracle-d1` |
/// | R = 2 ... 6 (keep: committed rows 3 ... 7, the draft's wide tiles) | `s2-keep-d5` |
/// | ring fill: prompt 15 (window filling) / 159 (full) / 1099 (full, top-k) | `s1-natural-d5` / `s2-*` / `s3-oracle-d1` |
/// | prepared (mode B / C, adopted every cycle) and the p1 details | `s2-*`, `s3-oracle-d1` |
/// | not prepared (window filling) and the d1 details | `s1-natural-d5` |
#[test]
fn cycles_replay() {
    replays(&[
        ("s1", "natural", 5, 8),
        ("s2", "natural", 1, 8),
        ("s2", "oracle", 5, 8),
        ("s2", "keep", 5, 8),
        ("s3", "oracle", 1, 8),
    ]);
}

#[test]
#[ignore = "check-long: all 15 runs, cycles 1 ... 16"]
fn cycles_replay_all() {
    let mut cases = vec![];
    for seq in ["s1", "s2", "s3"] {
        for (config, depth) in [
            ("natural", 1),
            ("oracle", 1),
            ("natural", 5),
            ("oracle", 5),
            ("keep", 5),
        ] {
            cases.push((seq, config, depth, 16));
        }
    }
    replays(&cases);
}
