//! `probe prefill-ops`: one served prefill slice, repeated in interleaved arms with its stages marked (docs/ops.md,
//! "Prefill operator profile"). Real tokens of a workload record, the served call, taps and flags, a fresh cache per
//! pass, warm Engram pages.
//!
//! Arms: `R` and `R2` production, traced and marked; `N` production, neither; `S` an encoder per stage; `F` every
//! half-layer after all the GPU work before it, so that no two chunks run at once; `X1` and `X2` one stage issued once
//! and twice more in every layer; `--each` the same for further stages, once, as arms `+STAGE`. Rounds come in pairs of a
//! random order and its mirror; only whole pairs are kept.
//!
//! Records, by `kind`: `stages` (what each stage of a half reads and writes, for the first layer of every type); `case`
//! (the shape, the layers' types, the arms); `plan` (the time a pass took and the pairs that fit); `pass` and `end`. A
//! `pass` has its `arm`, `round` and `index` in the round, `wall_ms`, `host_ms` of it the building thread's CPU time,
//! `window_ns` on the native timeline's clock; the allocator's `active_bytes` before it and the `peak_bytes` in it; whether
//! its final `residuals` (null when unmarked), draft `taps` and every `cache` slot have the bits of the first pass of R;
//! the dispatches `repeated`, and by name those `skipped` and `unmarked`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufRead, BufReader};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use leo_engine::StepModel;
use leo_mlx::ops::{timeline_enabled, timeline_now_ns, timeline_phase, timeline_set_packets};
use leo_mlx::stage::StageCount;
use leo_mlx::{Array, memory};
use leo_model::probe::Timer;
use leo_model::probe::prefill_ops::{
    Pass, Seen, Weights, digest, global_only, layer_types, marked, run_marked, same_bits, slots,
};
use leo_model::{Cache, PREFIX_BLOCK};
use leo_server::ChatFormat;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::Sink;
use super::decode_ops::{LeadIn, agree, order, recording};
use crate::chat::{DeepseekV41Chat, MODEL_ID};
use crate::prefix::keys::ROOT_STATE_ID;
use crate::rank::{DEFAULT_SERVE_MODE, Rank, RankCache, RankModel, min_on_ranks};

/// Rows of the slices that a request alone on the server is prefilled in.
const SLICE: usize = leo_engine::SOLO_SLICE_CHUNKS * PREFIX_BLOCK;
/// Memory that must stay available on both hosts.
const FLOOR: u64 = 24_000_000_000;

#[derive(clap::Args, Clone)]
pub struct Args {
    /// Prefill workload, JSON lines: `id`, `context` (an earlier record's id or null), `messages`, `nonces`, `cell`
    /// (one that starts with "ctx" declares the tool), `cached`, `rows`.
    #[arg(long)]
    workload: PathBuf,
    /// The record to prefill.
    #[arg(long)]
    case: String,
    /// Where a cached prefix is kept between runs (built when missing). Needed when the record has one.
    #[arg(long)]
    prefix_dir: Option<PathBuf>,
    /// Of R, R2, N, S, F, X1 and X2. Always with R.
    #[arg(long, value_delimiter = ',', default_value = "R,R2,N,S,X1,X2")]
    arms: Vec<String>,
    /// The stage that X1 and X2 repeat.
    #[arg(long, default_value = "down")]
    known: String,
    /// An arm +STAGE for each of these stages: issued once more in every layer.
    #[arg(long, value_delimiter = ',')]
    each: Vec<String>,
    /// Pairs of rounds.
    #[arg(long, default_value = "6")]
    pairs: NonZeroUsize,
    /// Start no further pair that would not end within this time from the probe's start.
    #[arg(long, default_value_t = 220)]
    budget_s: u64,
    #[arg(long, default_value_t = 1)]
    seed: u64,
}

#[derive(Deserialize)]
struct Record {
    id: String,
    context: Option<String>,
    messages: Vec<Value>,
    nonces: Vec<String>,
    cell: String,
    cached: usize,
    rows: usize,
}

fn records(path: &Path) -> Result<HashMap<String, Record>> {
    let file = std::fs::File::open(path).with_context(|| path.display().to_string())?;
    BufReader::new(file)
        .lines()
        .map(|line| {
            let r: Record = serde_json::from_str(&line?)?;
            Ok((r.id.clone(), r))
        })
        .collect()
}

/// The request body `tools/prefill-profile.py run` sends for record `id`.
fn body(records: &HashMap<String, Record>, id: &str) -> Result<Value> {
    let r = records.get(id).with_context(|| format!("no record {id}"))?;
    let nonce = r.nonces.first().context("a record without nonces")?;
    let own = serde_json::to_string(&r.messages)?.replace("@@NONCE@@", nonce);
    let own: Vec<Value> = serde_json::from_str(&own)?;
    let mut body = match &r.context {
        Some(context) => body(records, context)?,
        None => {
            json!({"model": MODEL_ID, "reasoning_effort": "high", "temperature": 1.0, "top_p": 0.95,
            "max_tokens": 1, "messages": []})
        }
    };
    if r.cell.starts_with("ctx") {
        body["tools"] = json!([{"type": "function", "function": {
            "name": "shell", "description": "Run a shell command and return its output.",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}}]);
    }
    let messages = body["messages"].as_array_mut().context("messages")?;
    messages.extend(own);
    Ok(body)
}

struct Arm {
    name: String,
    /// None: unmarked and untraced.
    pass: Option<Pass>,
}

/// The arms of the flags, their stages among the pass's `labels`.
fn arms(a: &Args, labels: &[String]) -> Result<Vec<Arm>> {
    let again = |stage: &str, n: i32| {
        ensure!(marked(labels, stage), "no stage {stage} in this prefill");
        let repeat = Some((stage.to_owned(), n));
        Ok(Some(Pass {
            repeat,
            ..Pass::default()
        }))
    };
    let mut arms = Vec::new();
    for name in &a.arms {
        let pass = match name.as_str() {
            "R" | "R2" => Some(Pass::default()),
            "N" => None,
            "S" => Some(Pass {
                split: true,
                ..Pass::default()
            }),
            "F" => Some(Pass {
                serial: true,
                ..Pass::default()
            }),
            "X1" => again(&a.known, 1)?,
            "X2" => again(&a.known, 2)?,
            _ => anyhow::bail!("unknown arm {name}"),
        };
        arms.push((name.clone(), pass));
    }
    for stage in &a.each {
        arms.push((format!("+{stage}"), again(stage, 1)?));
    }
    ensure!(arms.iter().any(|(n, _)| n == "R"), "--arms without R");
    let names: HashSet<&String> = arms.iter().map(|(n, _)| n).collect();
    ensure!(names.len() == arms.len(), "two arms of one name");
    let arm = |(name, pass)| Arm { name, pass };
    Ok(arms.into_iter().map(arm).collect())
}

/// (first position, rows) of the slice's chunks: after a hit the replay of the window, then the chunk grid; from `origin`
/// ([`StepModel::hit_origin`]) the first chunk is that replay and a whole block, and the others count from the hit.
fn chunks(cached: usize, end: usize, window: usize, origin: Option<usize>) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = cached;
    if origin.is_some() {
        out.push((cached - window, window + PREFIX_BLOCK));
        at += PREFIX_BLOCK;
    } else if cached > 0 {
        out.push((cached.saturating_sub(window), cached.min(window)));
    }
    let from = origin.unwrap_or(0);
    while at < end {
        let next = (from + ((at - from) / PREFIX_BLOCK + 1) * PREFIX_BLOCK).min(end);
        out.push((at, next - at));
        at = next;
    }
    out
}

/// What a pass left behind, to be compared.
struct Bits {
    /// None on an unmarked pass.
    residuals: Option<Vec<Array>>,
    taps: Vec<Array>,
    cache: Vec<Array>,
}

struct Done {
    wall_ms: f64,
    host_ms: f64,
    window: [u64; 2],
    /// The allocator's live bytes before the pass, and the most in it.
    active: usize,
    peak: usize,
    bits: Bits,
    seen: Option<Seen>,
}

struct Bench<'a> {
    model: RankModel<'a>,
    lead: LeadIn<'a>,
    /// What every pass starts from, and the tokens it prefills.
    base: RankCache,
    tokens: Vec<u32>,
    /// The hit its chunks count from, as the engine decides it.
    origin: Option<usize>,
    /// The timeline is on, for every arm but N.
    traced: bool,
}

impl Bench<'_> {
    fn pass(
        &mut self,
        pass: Option<&Pass>,
        describe: Option<&Weights>,
        label: &str,
    ) -> Result<Done> {
        let mut cache = self.base.clone();
        recording(self.traced && pass.is_some())?;
        // A vote on the host: both ranks are here, and neither host is short of memory.
        let least = min_on_ranks(self.model.comm, leo_shm::holder::available_bytes())?;
        ensure!(least >= FLOOR, "{least} bytes available on a host");
        self.lead.run()?;
        let (mut took, mut bytes) = ((0.0, 0.0, [0; 2]), (0, 0));
        let (model, tokens, origin) = (&mut self.model, &self.tokens, self.origin);
        let mut run = || {
            memory::reset_peak();
            bytes.0 = memory::active();
            let (timer, start) = (Timer::start(), timeline_now_ns());
            match origin {
                Some(origin) => model.prefill_hit(tokens, origin, &mut cache)?,
                None => model.prefill(tokens, &mut cache)?,
            }
            took = (timer.wall_ms(), timer.cpu_ms(), [start, timeline_now_ns()]);
            bytes.1 = memory::peak();
            Ok(())
        };
        let mut seen = match pass {
            Some(pass) => Some(run_marked(pass, describe, run)?.1),
            None => {
                run()?;
                None
            }
        };
        self.model.comm.check()?;
        let (wall_ms, host_ms, window) = took;
        timeline_phase(&format!("prefill_pass {label}"), window[0], window[1]);
        Ok(Done {
            wall_ms,
            host_ms,
            window,
            active: bytes.0,
            peak: bytes.1,
            bits: Bits {
                residuals: seen.as_mut().map(|s| std::mem::take(&mut s.residuals)),
                taps: cache.prompt_taps.iter().map(|t| t.1.clone()).collect(),
                cache: slots(&cache.cache),
            },
            seen,
        })
    }

    /// What production leaves behind, the same on both ranks.
    fn reference(&mut self) -> Result<Bits> {
        let done = self.pass(Some(&Pass::default()), None, "reference")?;
        let residuals = done.bits.residuals.as_ref().context("marks")?;
        agree(self.model.comm, digest(residuals)?, "residuals")?;
        agree(self.model.comm, digest(&done.bits.cache)?, "cache")?;
        Ok(done.bits)
    }

    /// Pairs of mirrored rounds of `arms`, as many as fit; `pair_s`: about how long one takes. `want`: the
    /// reference.
    fn rounds(
        &mut self,
        a: &Args,
        arms: &[Arm],
        want: &Bits,
        mut pair_s: f64,
        started: Instant,
        sink: &mut Sink,
    ) -> Result<()> {
        let comm = self.model.comm;
        let left = || a.budget_s as f64 - started.elapsed().as_secs_f64();
        let row = json!({"kind": "plan", "seconds_a_pair": pair_s, "seconds_left": left(),
            "pairs": (left() / pair_s).max(0.0) as usize});
        sink.case("plan", row)?;
        let mut pairs = 0;
        while pairs < a.pairs.get() {
            // Rank 0's clock alone decides.
            let go = comm.rank() != 0 || 1.05 * pair_s < left();
            if min_on_ranks(comm, u64::from(go))? == 0 {
                break;
            }
            let begin = Instant::now();
            let mut rows = Vec::new();
            for round in [2 * pairs, 2 * pairs + 1] {
                for (index, id) in order(arms.len(), round, a.seed, false).iter().enumerate() {
                    let arm = &arms[*id];
                    let label = format!("{round} {}", arm.name);
                    let done = self.pass(arm.pass.as_ref(), None, &label)?;
                    let (row, same) = pass_row(arm, round, index, &done, want)?;
                    ensure!(same, "{} changed the bytes: {row}", arm.name);
                    rows.push((format!("pass:{label}"), row));
                }
            }
            for (key, row) in rows {
                sink.case(&key, row)?;
            }
            pairs += 1;
            pair_s = begin.elapsed().as_secs_f64();
        }
        if self.traced {
            recording(true)?;
        }
        sink.case(
            &format!("end:{pairs}"),
            json!({"kind": "end", "pairs": pairs, "planned": a.pairs, "seconds": started.elapsed().as_secs_f64()}),
        )?;
        ensure!(
            pairs > 0,
            "a pair of rounds takes about {pair_s:.0} s, --budget-s left {:.0} s",
            left()
        );
        Ok(())
    }
}

fn hex(bytes: impl AsRef<[u8]>) -> String {
    hex::encode(bytes)
}

fn counts(list: &[StageCount]) -> Value {
    let counts = list.iter().map(|c| (c.name.clone(), json!(c.count)));
    Value::Object(counts.collect())
}

/// The `pass` record, and whether its bits are `want`'s.
fn pass_row(
    arm: &Arm,
    round: usize,
    index: usize,
    done: &Done,
    want: &Bits,
) -> Result<(Value, bool)> {
    let of = |got: &Option<Vec<Array>>| match (got, &want.residuals) {
        (Some(got), Some(want)) => same_bits(got, want).map(Some),
        _ => Ok(None),
    };
    let residuals = of(&done.bits.residuals)?;
    let taps = same_bits(&done.bits.taps, &want.taps)?;
    let cache = same_bits(&done.bits.cache, &want.cache)?;
    let mut row = json!({"kind": "pass", "arm": arm.name, "round": round, "index": index, "wall_ms": done.wall_ms,
        "host_ms": done.host_ms, "window_ns": done.window, "active_bytes": done.active, "peak_bytes": done.peak,
        "residuals": residuals, "taps": taps, "cache": cache});
    if let Some(seen) = &done.seen {
        row["repeated"] = json!(seen.counts.repeated);
        row["skipped"] = counts(&seen.counts.skipped);
        row["unmarked"] = counts(&seen.counts.unmarked);
    }
    Ok((row, residuals != Some(false) && taps && cache))
}

/// The restored form of `prompt`'s first `tokens.len()` tokens: from `dir`, or built and saved there.
fn prefix(model: &mut RankModel<'_>, tokens: &[u32], dir: &Path) -> Result<Cache> {
    let mut sha = Sha256::new();
    sha.update(model.model.cfg.sha());
    tokens.iter().for_each(|t| sha.update(t.to_le_bytes()));
    let path = dir.join(format!(
        "prefix-{}-{}-rank{}.safetensors",
        tokens.len(),
        &hex(sha.finalize())[..16],
        model.comm.rank()
    ));
    if min_on_ranks(model.comm, u64::from(path.is_file()))? == 0 {
        let mut cache = model.new_cache()?;
        let mut at = 0;
        while at < tokens.len() {
            let end = ((at / SLICE + 1) * SLICE).min(tokens.len());
            let next = end..(end + 2 * PREFIX_BLOCK).min(tokens.len());
            model.set_prefill_next((!next.is_empty()).then(|| &tokens[next]));
            model.prefill(&tokens[at..end], &mut cache)?;
            at = end;
        }
        std::fs::create_dir_all(dir)?;
        let part = path.with_extension("part");
        cache.cache.save(&part)?;
        std::fs::rename(&part, &path)?;
    }
    global_only(&Cache::load(&path, model.model)?)
}

pub fn run(rank: &Rank, a: &Args, sink: &mut Sink) -> Result<()> {
    let started = Instant::now();
    let records = records(&a.workload)?;
    let dir = &rank.env.model_dir;
    let chat =
        DeepseekV41Chat::from_file(&dir.join("tokenizer.json"), rank.model.cfg.eos_token_id)?;
    let limit = crate::serve::context_tokens(dir)?;
    let record = records
        .get(&a.case)
        .with_context(|| format!("no record {}", a.case))?;
    let prepared = chat.prepare(&body(&records, &a.case)?, limit);
    let mut prompt = prepared.map_err(|e| anyhow!("{e:?}"))?.prompt;
    prompt.pop(); // The first decode step feeds the last token.
    ensure!(
        prompt.len() == record.cached + record.rows,
        "{} context tokens, the record has {} + {}",
        prompt.len(),
        record.cached,
        record.rows
    );
    let model = rank.decode_model(DEFAULT_SERVE_MODE, &[])?.with_capture();
    measure(model, a, prompt, record.cached, started, sink)
}

/// A `stages` record for the first layer of every type, per chunk and half.
fn write_stages(seen: &Seen, cfg: &leo_model::Config, sink: &mut Sink) -> Result<()> {
    let kind = |layer: usize| {
        let mut kind = layer_types(cfg)[layer].clone();
        kind.as_object_mut().map(|k| k.remove("layer"));
        kind.to_string()
    };
    let mut halves = BTreeMap::<_, Vec<_>>::new();
    for d in &seen.described {
        halves.entry((d.chunk, d.half)).or_default().push(d);
    }
    let mut written = HashSet::new();
    for ((chunk, half), stages) in halves {
        if written.insert((chunk, half % 2, kind(half / 2))) {
            let row = json!({"kind": "stages", "chunk": chunk, "half": half, "stages": stages});
            sink.case(&format!("stages:{chunk}:{half}"), row)?;
        }
    }
    Ok(())
}

fn measure(
    mut model: RankModel<'_>,
    a: &Args,
    prompt: Vec<u32>,
    cached: usize,
    started: Instant,
    sink: &mut Sink,
) -> Result<()> {
    let (comm, cfg) = (model.comm, &model.model.cfg);
    let origin = model.hit_origin(cached, prompt.len(), false);
    let from = origin.unwrap_or(cached / PREFIX_BLOCK * PREFIX_BLOCK);
    ensure!(
        cached < prompt.len() && prompt.len() <= from + SLICE,
        "{cached} + {} tokens are more than one served slice",
        prompt.len() - cached
    );
    agree(comm, serde_json::to_vec(&(&prompt, cached))?, "the prefill")?;
    // Paused but for the passes, and without JACCL's packet rows.
    timeline_set_packets(false);
    let traced = timeline_enabled();
    recording(false)?;
    let base = if cached > 0 {
        let dir = a.prefix_dir.as_ref().context("--prefix-dir")?;
        let restored = prefix(&mut model, &prompt[..cached], dir)?;
        RankCache::prefix_hit(restored, &prompt[..cached], ROOT_STATE_ID)?
    } else {
        model.new_cache()?
    };
    let lead = LeadIn::new(comm, cfg.dim())?;
    let mut bench = Bench {
        model,
        lead,
        base,
        tokens: prompt[cached..].to_vec(),
        origin,
        traced,
    };

    // Kernels, pages, allocator: the first pass counts for nothing. It describes the stages.
    let weights = Weights::of(bench.model.model);
    let warm = bench.pass(Some(&Pass::default()), Some(&weights), "warm-up")?;
    let chunks = chunks(cached, prompt.len(), cfg.window(), origin);
    let ran = warm.bits.residuals.context("marks")?;
    let ran: Vec<_> = ran.iter().map(|r| r.shape()[1] as usize).collect();
    ensure!(
        ran.iter().eq(chunks.iter().map(|(_, rows)| rows)),
        "the pass ran chunks of {ran:?} rows, not {chunks:?}"
    );
    let seen = warm.seen.context("marks")?;
    write_stages(&seen, cfg, sink)?;
    let arms = arms(a, &seen.labels)?;
    let passes = arms.iter().map(|arm| (arm.name.clone(), json!(arm.pass)));
    let passes = Value::Object(passes.collect());
    let what = (&passes, a.seed, a.pairs);
    agree(comm, serde_json::to_vec(&what)?, "the arms")?;
    let row = json!({"kind": "case", "case": a.case, "cached": cached,
        "chunks": chunks, "rows": prompt.len() - cached,
        "tokens_sha256": hex(Sha256::digest(serde_json::to_vec(&prompt)?)), "layers": layer_types(cfg), "arms": passes, "known": a.known, "pairs": a.pairs, "seed": a.seed,
        "traced": traced});
    sink.case(&format!("case:{}", a.case), row)?;

    let begin = Instant::now();
    let want = bench.reference()?;
    let pair_s = begin.elapsed().as_secs_f64() * 2.0 * arms.len() as f64;
    bench.rounds(a, &arms, &want, pair_s, started, sink)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rank::{Mode, decode_model};
    use clap::Parser;
    use leo_mlx::Array;
    use leo_model::fixtures::Weights;
    use leo_tp::{Collective, Identity};

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }

    fn args(extra: &[&str]) -> Args {
        Cli::parse_from(
            ["prefill-ops", "--workload", "w", "--case", "c"]
                .into_iter()
                .chain(extra.iter().copied()),
        )
        .args
    }

    #[test]
    fn arms_of_the_flags() {
        let labels = ["0/1/wq_b", "0/2/down"].map(String::from);
        let names = |flags: &[&str]| -> Result<Vec<String>> {
            let arms = arms(&args(flags), &labels)?;
            Ok(arms.into_iter().map(|a| a.name).collect())
        };
        let got = names(&["--arms", "R,N,F,X2", "--each", "wq_b,down"]);
        assert_eq!(got.unwrap(), ["R", "N", "F", "X2", "+wq_b", "+down"]);
        for bad in [
            &["--arms", "N"][..],
            &["--arms", "R,C9"],
            &["--each", "nothing"],
            &["--each", "down,down"],
            &["--known", "x"],
        ] {
            assert!(names(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn chunks_of_a_slice() {
        let of = |cached, rows| {
            let origin = leo_model::hit_origin(cached, cached + rows, false);
            chunks(cached, cached + rows, 128, origin)
        };
        assert_eq!(of(0, 8192), [(0, 4096), (4096, 4096)]);
        // a deep hit off the grid: two whole blocks count from it, a short suffix stays on the grid
        assert_eq!(of(129_024, 8192), [(128_896, 4224), (133_120, 4096)]);
        assert_eq!(of(129_024, 2000), [(128_896, 128), (129_024, 2000)]);
        assert_eq!(
            of(129_024, 4095),
            [(128_896, 128), (129_024, 2048), (131_072, 2047)]
        );
    }

    #[test]
    fn bodies_take_the_context_before_them() {
        let lines = [
            json!({"id": "x", "context": null, "cell": "ctx-A", "cached": 0, "rows": 9, "nonces": ["1"],
                "messages": [{"role": "user", "content": "a @@NONCE@@"}]}),
            json!({"id": "y", "context": "x", "cell": "tool", "cached": 8, "rows": 9, "nonces": ["4", "3"],
                "messages": [{"role": "tool", "content": "b @@NONCE@@"}]}),
        ];
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("w.jsonl");
        std::fs::write(&path, lines.map(|l| l.to_string()).join("\n")).unwrap();
        let b = body(&records(&path).unwrap(), "y").unwrap();
        assert_eq!(b["messages"][0]["content"], "a 1");
        assert_eq!(b["messages"][1]["content"], "b 4");
        assert_eq!(b["tools"][0]["function"]["name"], "shell");
    }

    /// `Identity` with a peer that gathers what this rank does, so that votes and digests agree.
    struct Echo(Identity);
    impl Collective for Echo {
        fn rank(&self) -> usize {
            self.0.rank()
        }
        fn size(&self) -> usize {
            self.0.size()
        }
        fn exchanges(&self) -> bool {
            false
        }
        fn sum_partial(&self, x: &Array) -> Result<Array> {
            self.0.sum_partial(x)
        }
        fn all_sum(&self, x: &Array) -> Result<Array> {
            self.0.all_sum(x)
        }
        fn all_gather(&self, x: &Array) -> Result<Array> {
            leo_mlx::ops::concatenate(&[x, x], 0)
        }
        fn window(&self) -> leo_tp::WindowCtx {
            self.0.window()
        }
        fn check(&self) -> Result<()> {
            Ok(())
        }
    }

    fn reduced<'a>(m: &'a leo_model::Model, comm: &'a Echo) -> RankModel<'a> {
        let model = decode_model(m, comm, None, Mode::Plain, &[]);
        model.unwrap().with_capture()
    }

    fn prompt(rows: u32) -> Vec<u32> {
        (0..rows).map(|i| 5 + (i * 7) % 90).collect()
    }

    /// A slice after a hit, on one rank: whole mirrored pairs, every pass compared. The arms' own bytes are tested with
    /// the marks (`leo_model::probe::prefill_ops`).
    #[test]
    fn a_run_records_whole_pairs() {
        let _gpu = leo_mlx::test::gpu_lock();
        // Rank 0 decides whether another pair fits.
        let m = Weights::reduced().unwrap().model(0).unwrap();
        let comm = Echo(Identity::new(0, 2));
        let dir = tempfile::tempdir().unwrap();
        let prefixes = dir.path().join("prefixes");
        let out = dir.path().join("probe.jsonl");
        let flags = [
            "--pairs",
            "1",
            "--prefix-dir",
            prefixes.to_str().unwrap(),
            "--arms",
            "R,N",
            "--each",
            "wq_b",
        ];
        let run = |extra: &[&str]| {
            let a = args(&[&flags, extra].concat());
            let mut sink = Sink::create(&out, "prefill-ops", 1).unwrap();
            let model = reduced(&m, &comm);
            measure(model, &a, prompt(160), 128, Instant::now(), &mut sink)
        };
        run(&[]).unwrap();
        let rows: Vec<Value> = std::fs::read_to_string(&out)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let of =
            |kind: &str| -> Vec<&Value> { rows.iter().filter(|r| r["kind"] == kind).collect() };
        assert_eq!(of("case")[0]["chunks"], json!([[0, 128], [128, 32]]));
        let repeat = &of("case")[0]["arms"]["+wq_b"]["repeat"];
        assert_eq!(repeat, &json!(["wq_b", 1]));
        assert!(of("stages").iter().any(|r| r["chunk"] == 1));
        assert_eq!(of("plan").len(), 1);
        let order: Vec<_> = of("pass").iter().map(|r| r["arm"].clone()).collect();
        assert_eq!(order.len(), 6);
        assert!(order[..3].iter().eq(order[3..].iter().rev()), "mirrored");
        for p in of("pass") {
            assert!(p["taps"] == true && p["cache"] == true, "{p}");
            assert!(p["peak_bytes"].as_u64() > p["active_bytes"].as_u64(), "{p}");
            assert_eq!(
                p["residuals"],
                if p["arm"] == "N" {
                    Value::Null
                } else {
                    json!(true)
                }
            );
            let repeats = p["arm"] == "+wq_b";
            assert_eq!(p["repeated"].as_u64().unwrap_or(0) > 0, repeats, "{p}");
        }
        assert_eq!(of("end")[0]["pairs"], 1);
        assert_eq!(std::fs::read_dir(&prefixes).unwrap().count(), 1);

        // No pair fits: it says so instead of starting one. The prefix is not built again.
        let error = run(&["--budget-s", "0"]).unwrap_err().to_string();
        assert!(error.starts_with("a pair of rounds takes about"), "{error}");
        assert_eq!(std::fs::read_dir(&prefixes).unwrap().count(), 1);
    }
}
