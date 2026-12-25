//! `probe spec-policy`: what the one-stream depth and width policy has to be judged on (docs/ops.md, "Measurement
//! tools").
//!
//! Per request of a `tools/decode-profile.py` workload, on both ranks:
//! - **G**, live generation: every verify cycle is the serving cycle, but its width, its next depth and whether the
//!   host reads the confidences before the verify come from a schedule seeded by (seed, request, cycle), blind to the
//!   text and the drafts. Context copies are off. With `--no-anchors` half of the blocks of depth ≥ 2 get the logits of
//!   the checkpoint's confidence head, by the same kind of draw, as a serving draft would: one dispatch behind the last
//!   draw, read with the confidences.
//! - **T** (not with `--no-anchors`), the draft's blocks at every position of the emitted text, for every depth of
//!   `--depths`, in passes of eight anchors (`leo_model::probe::spec_policy`).
//!
//! Files in the rank's run directory. Positions are indices s into the emitted `ids` (from 0; the activation emits
//! two); row j (from 1) of the block anchored at s drafts `ids[s + j]`; log-probabilities and entropies are in nats.
//! - `prompts.jsonl`: id, set, seed, cap, stop ("eos", "stop", "length"), stop_ids (EOS included), prompt_ids, ids.
//! - `cycles.jsonl`, one line per verify cycle: prompt; cycle (from 0); pos (s of the block verified); d, its depth; k,
//!   the drafts verified (k + 1 rows); next, the depth drafted; read (the host read the confidences first; false at
//!   d = 1); prepared, adopted; m (accepted, in the graph), m_final (after the clamps); accept, the accept bits through
//!   the first rejection; conf, the top log-probability of each of the d drafts (empty at d = 1); head, the block was
//!   drafted with the confidence head, and head_live, its d logits (empty without); ms_step, the step's
//!   host time; ms_period, from its begin to the next cycle's (null for the last).
//!   **Leave cycles with `prepared` false out of cost fits:** while a short prompt's rings fill (a context below the
//!   window of 128) every length is a new shape, and first-use kernel compilation is in their times (2026-12-24, two
//!   Macs: 115 of 194 such cycles over 45 ms, none of 3,366 others). The warm-up runs on full rings.
//! - `anchors-<id>.json`: prompt, n = len(ids), depths, and per array its name, dtype ("f32", "i32"), shape, byte
//!   offset and sha256; rank 0 also writes the bytes, `anchors-<id>.bin`, little-endian. The ranks must agree on the
//!   header.
//!
//! Arrays, D = d the depth; NaN (ids: -1) where there is no value, as at s = 0 and past the end of the text:
//! - [n]: `raw_lp`, the raw log-probability of ids[s]; `p_ent` and `p_top`, entropy and top probability of the nucleus
//!   distribution p it was drawn from (none for the activation's).
//! - [n, D], on the text (the rows before j drafted the text): `d<D>.base_lp`, the top log-probability before the
//!   Markov bias; `lp`, after it (the confidence); `lp2`, the second; `ent`, the entropy of the draft's distribution q;
//!   `head`, the checkpoint's confidence head (a logit); and of the text's token `q_t`, `p_t`, with
//!   `A` = Σ min(p, q).
//! - [n, D, D], behind a miss at row i (the second index from 0): `d<D>.off.x`, the rejected draft x_i ~ (q_i − p_i)⁺
//!   at [i, i] and the rows after it drawn as the draft draws at [i, j > i]; `off.q_x`, their q; `off.lp`, `off.lp2`,
//!   `off.ent`, `off.head` for j > i. [n, D]: `off.p_x`, p_i(x_i). No row follows the last, so i < D − 1.
//! - `single.s` [M] and `d<D>.single_A` [M, D]: `A` from a pass of one anchor, for one anchor in a hundred.
//!
//! `probe-spec-policy.jsonl` has a `request` record per request: seconds of the prefill, G, T and the writes, MLX's
//! peak memory, the gap between the live confidences and T's at the same rows, and `live_alone`: every eighth cycle's
//! block drafted again alone, the confidences compared, how many are the live ones bit for bit, and the same for the
//! cycles that follow one with accepted drafts. All must be; the run stops after the first request if one is not
//! ([`EXIT_MISMATCH`]). A `warm-up` record precedes the requests, and nothing else of the warm-up is written: two
//! texts, one in a short and one in a long context, through every depth and width, then a timed pass for the rates the
//! cap is chosen by (`cap` record).

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use leo_engine::{SamplingParams, StepModel};
use leo_mlx::memory;
use leo_model::Config;
use leo_model::dspark::{CycleRecord, Limits};
use leo_model::probe::spec_policy::{Anchors, Column, Forced, Generation, LiveRows, Values};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::Sink;
use super::decode_ops::{agree, ends, prefill, prepare, request};
use crate::rank::{Mode, Rank, RankCache, RankModel, RankSpec, decode_model, min_on_ranks};

/// The warm-up's token cap; its plans end it before.
const WARM_TOKENS: u32 = 1024;

/// The exit code when a live block drafted again differs: the recorded anchors are wrong.
const EXIT_MISMATCH: i32 = 9;
/// The exit code when no `--cap` fits `--budget-s`.
const EXIT_BUDGET: i32 = 10;

/// The probe ended itself, with its own exit code.
#[derive(Debug)]
pub struct Stopped {
    pub code: i32,
    why: String,
}

impl std::fmt::Display for Stopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.why)
    }
}

impl std::error::Error for Stopped {}

/// Memory that must stay available on each Mac.
const FLOOR: u64 = 24_000_000_000;
/// What a request needs beside its kept distributions: its cache and the draft passes' rows.
const WORKING: u64 = 8_000_000_000;

#[derive(clap::Args, Clone)]
pub struct Args {
    /// Cases of `tools/decode-profile.py workload` (or its format), at the same path on both Macs.
    #[arg(long)]
    workload: PathBuf,
    /// The cases to record, in this order.
    #[arg(long, value_delimiter = ',', required = true)]
    ids: Vec<String>,
    /// Tokens per request at most: the largest of these that fits `--budget-s`, one for all requests.
    #[arg(long, value_delimiter = ',', required = true)]
    cap: Vec<u32>,
    /// Seconds the requests may take, projected from the warm-up's rates; unset, the largest `--cap` runs.
    #[arg(long)]
    budget_s: Option<f64>,
    /// Live cycles only: no blocks at every position, no `anchors-<id>` files.
    #[arg(long, conflicts_with = "depths")]
    no_anchors: bool,
    /// Block depths recorded at every position.
    #[arg(long, value_delimiter = ',', default_value = "1,2,3,4,5")]
    depths: Vec<usize>,
    #[arg(long, default_value_t = 1)]
    schedule_seed: u64,
}

/// The probability of each next depth, 1 to 5.
const NEXT: [f64; 5] = [0.15, 0.10, 0.30, 0.10, 0.35];
/// Cycles at depth 2 or more that do not read the draft before the verify, and of those the ones that verify it whole
/// (the others: one draft).
const BLIND: f64 = 0.15;
const BLIND_WHOLE: f64 = 2.0 / 3.0;

/// What a cycle is told: the schedule's choices, and whether the next block gets the confidence head's logits.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Plan {
    forced: Forced,
    next_head: bool,
}

/// The forced schedule of one request: a function of the seed, the request's id and the cycle's number alone.
struct Schedule<'a> {
    seed: u64,
    id: &'a str,
    /// Draw which blocks get the confidence head (else none does, so that no cost cell holds its time).
    heads: bool,
}

impl Schedule<'_> {
    fn uniform(&self, cycle: usize, what: &str) -> f64 {
        let h = Sha256::digest(format!(
            "spec-policy schedule\n{}\n{}\n{cycle} {what}",
            self.seed, self.id
        ));
        let word = u64::from_le_bytes(h.first_chunk().copied().expect("32 bytes"));
        (word >> 11) as f64 / (1u64 << 53) as f64
    }

    /// The depth of the block cycle `cycle` verifies.
    fn depth(&self, cycle: usize) -> usize {
        let u = self.uniform(cycle, "depth");
        let mut sum = 0.0;
        let below = NEXT.iter().take_while(|p| {
            sum += **p;
            u >= sum
        });
        (below.count() + 1).min(NEXT.len())
    }

    /// Whether the block cycle `cycle` verifies was drafted with the confidence head; the first never is.
    fn head(&self, cycle: usize) -> bool {
        let may = self.heads && cycle > 0 && self.depth(cycle) > 1;
        may && self.uniform(cycle, "head") < 0.5
    }

    fn cycle(&self, cycle: usize) -> Plan {
        let depth = self.depth(cycle);
        let read = depth > 1 && self.uniform(cycle, "read") >= BLIND;
        let u = self.uniform(cycle, "width");
        let width = match (read, u < BLIND_WHOLE) {
            (true, _) => 1 + ((u * depth as f64) as usize).min(depth - 1),
            (false, true) => depth,
            (false, false) => 1,
        };
        Plan {
            forced: Forced {
                next_depth: self.depth(cycle + 1),
                width,
                read,
            },
            next_head: self.head(cycle + 1),
        }
    }
}

/// The warm-up's schedule: every (depth, width) with the read, then without, then both again with the confidence head.
/// The first block has depth 1.
fn tour(cycle: usize) -> Option<Plan> {
    let blocks: Vec<(usize, usize)> = (1..=NEXT.len())
        .flat_map(|d| (1..=d).map(move |k| (d, k)))
        .collect();
    let n = blocks.len();
    let (depth, width) = blocks[cycle % n];
    let next_depth = blocks[(cycle + 1) % n].0;
    (cycle < 4 * n).then_some(Plan {
        forced: Forced {
            next_depth,
            width,
            read: depth > 1 && (cycle / n).is_multiple_of(2),
        },
        next_head: next_depth > 1 && cycle + 1 >= 2 * n,
    })
}

/// The warm-up's text, longer than the draft's window; repeated for the long context, past the 1,023 positions from
/// which the verify scores its index.
const TEXT: &str = "The harbour town kept two clocks. The one on the customs house ran four minutes fast, because a \
    captain had once missed the tide and the council had promised it would not happen again. The one on the chapel was \
    right, and nobody trusted it. Visitors who asked for the time were given both, with a short history of each, and \
    most of them missed the ferry while they listened. In winter, when the ferry did not run, the two clocks were the \
    main subject of conversation, together with the price of coal, the state of the sea wall, and the question of who \
    had painted the lifeboat green. Continue this account in the same voice: tell what happened in the year the two \
    clocks agreed, who noticed first, what the council did about it, and why the keeper of the chapel left the town.";
const LONG_REPEATS: usize = 9;
/// The cycles of the warm-up's timed pass.
const TIMED_CYCLES: usize = 48;

/// Seconds of a cold prefill: per request, and per prompt token (served times to the first token of prompts of 52 to
/// 16,415 tokens, two Macs, 2026-12-23: 0.13 to 0.39 s below 100 tokens, 1.6 s at 4,552, 4.7 to 5.3 s at 16,415).
const PREFILL_S: f64 = 0.35;
const PREFILL_TOKEN_S: f64 = 0.000_3;
/// The requests' own text and context against the warm-up's.
const MARGIN: f64 = 1.1;

/// The seconds requests of these `prompts` (tokens) take when each runs to `cap`, at `rate` seconds a token of G and T.
fn projected(prompts: &[usize], cap: u32, rate: f64) -> f64 {
    let prefill = |&n: &usize| PREFILL_S + PREFILL_TOKEN_S * n as f64;
    let run = MARGIN * rate * f64::from(cap);
    prompts.iter().map(|n| prefill(n) + run).sum()
}

/// One cycle in this many has its block drafted again alone.
const LIVE_EVERY: usize = 8;

/// One verify cycle as the host saw it.
struct Row {
    pos: usize,
    forced: Forced,
    conf: Vec<f32>,
    head: Vec<f32>,
    begin: Instant,
}

fn cycle_line(id: &str, cycle: usize, r: &Row, rec: &CycleRecord, end: Option<Instant>) -> Value {
    let k = rec.rows - 1;
    let m = rec.accepted_in_graph;
    let mut accept = vec![1; m];
    if m < k {
        accept.push(0);
    }
    json!({"prompt":id,"cycle":cycle,"pos":r.pos,"d":rec.depth,"k":k,"next":r.forced.next_depth,"read":r.forced.read,
        "prepared":rec.prepared,"adopted":rec.adopted,"m":m,"m_final":rec.accepted,"accept":accept,"conf":r.conf,
        "head":!r.head.is_empty(),"head_live":r.head,
        "ms_period":end.map(|e| (e - r.begin).as_secs_f64() * 1e3),"ms_step":rec.ms})
}

/// The live confidences against T's `lp` at the same block and row, over the rows whose earlier drafts are the text:
/// (rows, mean, largest) absolute difference. T's passes round otherwise; a wrong anchor would not come close.
fn confidence_gap(rows: &[Row], records: &[CycleRecord], columns: &[Column], n: usize) -> Value {
    let mut gaps: Vec<f64> = vec![];
    for (r, rec) in rows.iter().zip(records) {
        let name = format!("d{}.lp", rec.depth);
        let Some(Values::F32(lp)) = columns.iter().find(|c| c.name == name).map(|c| &c.values)
        else {
            continue;
        };
        let known = rec.accepted_in_graph.min(n - 1 - r.pos) + 1;
        gaps.extend(
            r.conf
                .iter()
                .zip(&lp[r.pos * rec.depth..])
                .take(known)
                .map(|(a, b)| f64::from((a - b).abs())),
        );
    }
    if gaps.is_empty() {
        return Value::Null; // no block recorded at these depths
    }
    let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
    json!({"rows":gaps.len(),"mean":mean,"max":gaps.iter().copied().fold(0.0, f64::max)})
}

/// Every [`LIVE_EVERY`]th cycle with confidences, and whether the cycle before it had accepted drafts.
fn live_blocks<'a>(rows: &'a [Row], records: &'a [CycleRecord]) -> Vec<Live<'a>> {
    let after = |i: usize| i > 0 && records[i - 1].accepted > 0;
    let cycles = rows.iter().zip(records).enumerate();
    cycles
        .filter(|(_, (_, rec))| rec.depth > 1)
        .step_by(LIVE_EVERY)
        .map(|(i, (row, record))| Live {
            row,
            record,
            after_accepts: after(i),
        })
        .collect()
}

struct Live<'a> {
    row: &'a Row,
    record: &'a CycleRecord,
    after_accepts: bool,
}

/// The confidences and confidence-head logits of `live` cycles against `alone`, their blocks drafted again in passes of
/// their own, over the rows whose earlier drafts are the text: rows, bit-equal ones, both again for the cycles after
/// accepted drafts and for the logits, and the largest absolute difference. And whether all are equal.
fn live_alone(live: &[Live<'_>], alone: &[LiveRows], n: usize) -> (Value, bool) {
    let (mut all, mut after, mut heads, mut max) = ([0; 2], [0; 2], [0; 2], 0f32);
    for (l, [lp, logits]) in live.iter().zip(alone) {
        let known = l.record.accepted_in_graph.min(n - 1 - l.row.pos) + 1;
        let conf = l.row.conf.iter().zip(lp).take(known).map(|x| (x, false));
        let head = l.row.head.iter().zip(logits).take(known);
        for ((a, b), is_head) in conf.chain(head.map(|x| (x, true))) {
            let one = [1, usize::from(a.to_bits() == b.to_bits())];
            let add = |c: &mut [usize; 2]| c.iter_mut().zip(one).for_each(|(c, x)| *c += x);
            add(if is_head { &mut heads } else { &mut all });
            if l.after_accepts && !is_head {
                add(&mut after);
            }
            max = max.max((a - b).abs());
        }
    }
    let row = json!({"rows":all[0],"equal":all[1],"after_accepts":after[0],"after_accepts_equal":after[1],
        "heads":heads[0],"heads_equal":heads[1],"max":max});
    (row, all[0] == all[1] && heads[0] == heads[1])
}

/// Writes the header `anchors-<id>.json` and, with `bytes`, `anchors-<id>.bin`; returns the header's text.
fn write_columns(
    dir: &Path,
    id: &str,
    n: usize,
    depths: &[usize],
    columns: &[Column],
    bytes: bool,
) -> Result<String> {
    let mut data: Vec<u8> = vec![];
    let mut arrays = vec![];
    for c in columns {
        let offset = data.len();
        let dtype = match &c.values {
            Values::F32(v) => {
                data.extend(v.iter().flat_map(|x| x.to_le_bytes()));
                "f32"
            }
            Values::I32(v) => {
                data.extend(v.iter().flat_map(|x| x.to_le_bytes()));
                "i32"
            }
        };
        ensure!(
            data.len() - offset == 4 * c.shape.iter().product::<usize>(),
            "{} does not have the shape {:?}",
            c.name,
            c.shape
        );
        arrays.push(
            json!({"name":c.name,"dtype":dtype,"shape":c.shape,"offset":offset,
            "sha256":hex::encode(Sha256::digest(&data[offset..]))}),
        );
    }
    let header = json!({"prompt":id,"n":n,"depths":depths,"arrays":arrays});
    let header = format!("{header:#}\n");
    std::fs::write(dir.join(format!("anchors-{id}.json")), &header)?;
    if bytes {
        std::fs::write(dir.join(format!("anchors-{id}.bin")), &data)?;
    }
    Ok(header)
}

/// The output files of a run.
struct Out {
    dir: PathBuf,
    prompts: BufWriter<File>,
    cycles: BufWriter<File>,
}

impl Out {
    fn create(dir: &Path) -> Result<Self> {
        let file = |name: &str| -> Result<BufWriter<File>> {
            let path = dir.join(name);
            let f = File::create(&path).with_context(|| path.display().to_string())?;
            Ok(BufWriter::new(f))
        };
        Ok(Self {
            dir: dir.to_owned(),
            prompts: file("prompts.jsonl")?,
            cycles: file("cycles.jsonl")?,
        })
    }
}

/// What a request is recorded with.
struct Recorder<'a> {
    model: &'a leo_model::Model,
    draft: &'a leo_model::dspark::draft::Draft,
    comm: &'a dyn leo_tp::Collective,
    depths: &'a [usize],
    /// This rank writes the arrays' bytes (every rank their header).
    bytes: bool,
}

impl Recorder<'_> {
    /// G: verify cycles from the activated `replay`, each as `plan` says, until the request ends or `plan` does.
    fn generate(
        &self,
        replay: &mut Replay,
        plan: impl Fn(usize) -> Option<Plan>,
    ) -> Result<(Generation, Vec<Row>)> {
        let (ids, lps) = replay.first.iter().copied().unzip();
        let mut g = Generation::start(replay.spec.cycle_mut(), ids, lps)?;
        let mut rows: Vec<Row> = vec![];
        while replay.left > 0 {
            let begin = Instant::now();
            let Some(Plan { forced, next_head }) = plan(rows.len()) else {
                break;
            };
            let ends = &replay.ends;
            let stop = |t: u32| ends.contains(&t);
            let limits = Limits {
                max_emit: replay.left,
                stop: &stop,
            };
            let pos = g.ids.len() - 1;
            let out = g.step(
                replay.spec.cycle_mut(),
                self.model,
                self.draft,
                &mut replay.cache.cache,
                &limits,
                forced,
                next_head,
                self.comm,
            )?;
            let tokens = replay.spec.emitted(&replay.cache, out.emitted)?;
            replay.count(&tokens);
            rows.push(Row {
                pos,
                forced,
                conf: out.conf,
                head: out.head,
                begin,
            });
        }
        self.comm.check()?;
        Ok((g, rows))
    }

    fn replay(&self, prompt: &[u32], params: &SamplingParams, depth: usize) -> Result<Replay> {
        let mode = Mode::DSpark(depth);
        let mut model = decode_model(self.model, self.comm, Some(self.draft), mode, &[])?;
        // the blocks before the first forced cycle at the depth asked for
        model.dspark.as_mut().context("no draft")?.survival = false;
        Replay::start(model.with_capture(), prompt, params)
    }

    /// Runs `replay` through `plan` and T and keeps nothing: the tokens, and the seconds of G and T.
    fn unrecorded(
        &self,
        params: &SamplingParams,
        mut replay: Replay,
        plan: impl Fn(usize) -> Option<Plan>,
    ) -> Result<(usize, f64, f64)> {
        let start = Instant::now();
        let (g, rows) = self.generate(&mut replay, plan)?;
        let generated = start.elapsed().as_secs_f64();
        let live = live_blocks(&rows, replay.spec.records());
        let live: Vec<(usize, usize)> = live.iter().map(|l| (l.row.pos, l.record.depth)).collect();
        self.anchors("warm-up", params)
            .record(&g, self.depths, &live)?;
        let recorded = start.elapsed().as_secs_f64() - generated;
        Ok((g.ids.len(), generated, recorded))
    }

    fn anchors<'b>(&'b self, key: &'b str, params: &SamplingParams) -> Anchors<'b> {
        Anchors {
            draft: self.draft,
            temperature: params.temperature,
            top_p: params.top_p,
            key,
            comm: self.comm,
        }
    }

    /// Generates under `schedule` from the activated `replay`, records the anchors and writes both; the seconds of
    /// (G, T, writes), the tokens, the cycles and the confidence gaps; and whether every live block drafted again is
    /// the live one.
    fn request(
        &self,
        id: &str,
        r: &Request,
        mut replay: Replay,
        schedule: &Schedule<'_>,
        out: &mut Out,
    ) -> Result<(Value, bool)> {
        let start = Instant::now();
        let (g, rows) = self.generate(&mut replay, |cycle| Some(schedule.cycle(cycle)))?;
        let generated = start.elapsed().as_secs_f64();
        let n = g.ids.len();
        let records = replay.spec.records();
        ensure!(records.len() == rows.len(), "a cycle without its record");
        let live = live_blocks(&rows, records);
        let again: Vec<(usize, usize)> = live.iter().map(|l| (l.row.pos, l.record.depth)).collect();
        let (columns, alone) = self
            .anchors(id, &r.params)
            .record(&g, self.depths, &again)?;
        let recorded = start.elapsed().as_secs_f64();
        for (i, (row, rec)) in rows.iter().zip(records).enumerate() {
            let end = rows.get(i + 1).map(|r| r.begin);
            writeln!(out.cycles, "{}", cycle_line(id, i, row, rec, end))?;
        }
        out.cycles.flush()?;
        let replicated: Vec<_> = rows.iter().map(|r| (r.pos, &r.conf, &r.head)).collect();
        agree(
            self.comm,
            serde_json::to_vec(&(&g.ids, replicated))?,
            "the cycles",
        )?;
        let last = g.ids.last().copied().context("no tokens")?;
        let stop = if !replay.ends.contains(&last) {
            "length"
        } else if r.params.stop_token_ids.contains(&last) {
            "stop"
        } else {
            "eos"
        };
        let line = json!({"id":id,"set":r.set,"seed":r.params.seed,"cap":r.params.max_tokens,"stop":stop,
            "stop_ids":replay.ends,"prompt_ids":r.prompt,"ids":g.ids});
        writeln!(out.prompts, "{line}")?;
        out.prompts.flush()?;
        if !self.depths.is_empty() {
            let header = write_columns(&out.dir, id, n, self.depths, &columns, self.bytes)?;
            agree(self.comm, header, "the recorded arrays")?;
        }
        let (again, equal) = live_alone(&live, &alone, n);
        let row = json!({"tokens":n,"cycles":rows.len(),"generate_s":generated,"record_s":recorded - generated,
            "write_s":start.elapsed().as_secs_f64() - recorded,
            "confidence_gap":confidence_gap(&rows, records, &columns, n),"live_alone":again});
        Ok((row, equal))
    }
}

/// A case of the workload, ready to decode.
struct Request {
    set: String,
    prompt: Vec<u32>,
    params: SamplingParams,
}

/// The case `id` of `workload` as `decode-ops` replays it, with a cap of `cap` tokens.
fn case(dir: &Path, cfg: &Config, workload: &Path, id: &str, cap: u32) -> Result<Request> {
    let (line, prompt, mut params) = request(dir, cfg, workload, id)?;
    params.max_tokens = cap;
    let mut lines = BufReader::new(File::open(workload)?).lines();
    let row: Value = serde_json::from_str(&lines.nth(line).context("no such line")??)?;
    let set = row["set"].as_str().context("a case without a set")?.into();
    Ok(Request {
        set,
        prompt,
        params,
    })
}

/// A request decoding alone, from its activation on.
struct Replay {
    cache: RankCache,
    spec: RankSpec,
    /// The activation's tokens with their log-probabilities.
    first: Vec<(u32, f32)>,
    /// Tokens it may still emit; 0 once it ended.
    left: usize,
    /// The ids that end it.
    ends: Vec<u32>,
}

impl Replay {
    fn start(mut model: RankModel<'_>, prompt: &[u32], params: &SamplingParams) -> Result<Self> {
        let (&input, prefix) = prompt.split_last().context("empty prompt")?;
        let mut cache = model.new_cache()?;
        prefill(&mut model, prefix, &mut cache)?;
        let ends = ends(&model, params);
        let mut spec = model
            .spec_start(input, &mut cache, params)?
            .context("DSpark required")?;
        let left = params.max_tokens as usize;
        // The activation emits the first two tokens without a verify.
        let first = model.spec_step(&mut spec, &mut cache, left, &|t| ends.contains(&t))?;
        let mut replay = Self {
            cache,
            spec,
            first: first.clone(),
            left,
            ends,
        };
        replay.count(&first);
        Ok(replay)
    }

    /// Takes a step's emitted `tokens` off what is left.
    fn count(&mut self, tokens: &[(u32, f32)]) {
        self.left -= tokens.len();
        if tokens.iter().any(|(t, _)| self.ends.contains(t)) {
            self.left = 0;
        }
    }
}

/// A prompt's tokens and its sampling.
type Prompt = (Vec<u32>, SamplingParams);

/// Where a recording takes its prompts from, and what it checks before each.
struct Source<'a> {
    /// The warm-up's prompt of a text.
    warm: &'a dyn Fn(&str) -> Result<Prompt>,
    /// The case of an id with a token cap.
    case: &'a dyn Fn(&str, u32) -> Result<Request>,
    /// The memory available; Err when a request could take the last [`FLOOR`] bytes.
    room: &'a dyn Fn() -> Result<u64>,
    /// The cycles of the warm-up's passes over [`tour`], and of its timed pass.
    warm_cycles: usize,
    timed_cycles: usize,
}

pub fn run(rank: &Rank, a: &Args, sink: &mut Sink) -> Result<()> {
    let dir = rank
        .env
        .run_dir
        .as_ref()
        .context("LEO_RUN_DIR is not set")?;
    let draft = rank.draft.as_ref().context("missing draft")?;
    let mut depths = match a.no_anchors {
        true => vec![],
        false => a.depths.clone(),
    };
    depths.sort_unstable();
    depths.dedup();
    let block = draft.dc.dspark_block_size;
    ensure!(
        block == NEXT.len() && depths.iter().all(|d| (1..=block).contains(d)),
        "--depths {:?}, expected 1 to {block}",
        a.depths
    );
    let least = a.cap.iter().copied().min().unwrap_or(0);
    ensure!(least >= 3, "--cap {least}: no verify cycle");
    let mut names = std::collections::BTreeSet::new();
    for id in &a.ids {
        let plain = |c: char| c.is_ascii_alphanumeric() || "._-".contains(c);
        ensure!(
            id.chars().all(plain) && names.insert(id),
            "--ids {id}: repeated, or not a file name"
        );
    }
    let recorder = Recorder {
        model: &rank.model,
        draft,
        comm: &rank.tp,
        depths: &depths,
        bytes: rank.rank() == 0,
    };
    let mut out = Out::create(dir)?;
    // the rows a verify cycle keeps, at most every one of a six-row block for one token
    let vocab = rank.model.cfg.vocab() as u64;
    let most = a.cap.iter().copied().max().unwrap_or(0);
    let kept = u64::from(most) * 4 * (block as u64 + 1) * vocab;
    let room = || -> Result<u64> {
        memory::clear_cache();
        memory::reset_peak();
        let available = min_on_ranks(&rank.tp, leo_shm::holder::available_bytes())?;
        let need = FLOOR + WORKING + kept;
        ensure!(
            available >= need,
            "{available} bytes available, need {need} to keep {FLOOR} free"
        );
        Ok(available)
    };
    let (dir, cfg) = (&rank.env.model_dir, &rank.model.cfg);
    let source = Source {
        warm: &|text| prepare(dir, cfg, text, 1, WARM_TOKENS),
        case: &|id, cap| case(dir, cfg, &a.workload, id, cap),
        room: &room,
        warm_cycles: usize::MAX,
        timed_cycles: TIMED_CYCLES,
    };
    recorder.run(a, &source, &mut out, sink)
}

impl Recorder<'_> {
    /// The whole recording: the warm-up, the cap, then every request of `a`.
    fn run(&self, a: &Args, source: &Source<'_>, out: &mut Out, sink: &mut Sink) -> Result<()> {
        let start = Instant::now();
        let mut caps = a.cap.clone();
        caps.sort_unstable();
        (source.room)()?;
        let mut contexts = vec![];
        let mut first = None;
        for text in [TEXT.to_owned(), [TEXT; LONG_REPEATS].join("\n\n")] {
            let (prompt, params) = (source.warm)(&text)?;
            agree(self.comm, serde_json::to_vec(&prompt)?, "the warm-up")?;
            contexts.push(prompt.len());
            let plan = |cycle| tour(cycle).filter(|_| cycle < source.warm_cycles);
            self.unrecorded(&params, self.replay(&prompt, &params, 1)?, plan)?;
            first.get_or_insert((prompt, params));
        }
        let warmed = start.elapsed().as_secs_f64();
        let (prompt, params) = first.context("no warm-up")?;
        let schedule = Schedule {
            seed: a.schedule_seed,
            heads: a.no_anchors,
            id: "warm-up",
        };
        let (tokens, generate_s, record_s) = self.unrecorded(
            &params,
            self.replay(&prompt, &params, schedule.depth(0))?,
            |cycle| (cycle < source.timed_cycles).then(|| schedule.cycle(cycle)),
        )?;
        let rate = (generate_s + record_s) / tokens as f64;
        sink.case(
            "warm-up",
            json!({"kind":"warm-up","prompt_tokens":contexts,"warm_s":warmed,"timed_tokens":tokens,
            "timed_cycles":source.timed_cycles,"generate_s":generate_s,"record_s":record_s}),
        )?;

        let lengths = a
            .ids
            .iter()
            .map(|id| Ok((source.case)(id, caps[0])?.prompt.len()))
            .collect::<Result<Vec<_>>>()?;
        let seconds: Vec<f64> = caps
            .iter()
            .map(|&cap| projected(&lengths, cap, rate))
            .collect();
        let fits = |s: f64| a.budget_s.is_none_or(|b| s <= b);
        let own = caps.iter().zip(&seconds).rfind(|(_, s)| fits(**s));
        let cap = min_on_ranks(self.comm, own.map_or(0, |(cap, _)| u64::from(*cap)))?;
        let row = json!({"kind":"cap","cap":cap,"caps":caps,"projected_s":seconds,"budget_s":a.budget_s,
        "rate_s_per_token":rate,"margin":MARGIN,"prompt_tokens":lengths});
        sink.case(&format!("cap:{cap}"), row)?;
        if cap == 0 {
            return Err(anyhow::Error::new(Stopped {
                code: EXIT_BUDGET,
                why: format!("no cap of {caps:?} fits {:?} s: {seconds:?}", a.budget_s),
            }));
        }
        let cap = u32::try_from(cap)?;
        for (i, id) in a.ids.iter().enumerate() {
            let begin = start.elapsed().as_secs_f64();
            let available = (source.room)().with_context(|| id.clone())?;
            let r = (source.case)(id, cap)?;
            agree(
                self.comm,
                serde_json::to_vec(&(&r.prompt, &r.params, self.depths, a.schedule_seed))?,
                "the request",
            )?;
            let schedule = Schedule {
                seed: a.schedule_seed,
                heads: a.no_anchors,
                id,
            };
            let prefill = Instant::now();
            let replay = self.replay(&r.prompt, &r.params, schedule.depth(0))?;
            let prefilled = prefill.elapsed().as_secs_f64();
            let (mut row, equal) = self
                .request(id, &r, replay, &schedule, out)
                .with_context(|| format!("recording {id}"))?;
            for (k, v) in [
                ("kind", json!("request")),
                ("id", json!(id)),
                ("prompt_tokens", json!(r.prompt.len())),
                ("at_s", json!(begin)),
                ("prefill_s", json!(prefilled)),
                ("peak_bytes", json!(memory::peak())),
                ("available_bytes", json!(available)),
            ] {
                row[k] = v;
            }
            let found = row["live_alone"].to_string();
            sink.case(id, row)?;
            if i == 0 && min_on_ranks(self.comm, u64::from(equal))? == 0 {
                return Err(anyhow::Error::new(Stopped {
                    code: EXIT_MISMATCH,
                    why: format!("{id}: a live block drafted again alone differs: {found}"),
                }));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rank::decode_params;
    use leo_mlx::{Array, ops};
    use leo_model::dspark::draft::Draft;
    use leo_model::fixtures::Weights;
    use leo_tp::{Collective, Identity};

    /// Rank 1 of two that hold the same: its sums alone, its gathers twice.
    struct Twins(Identity);

    impl Collective for Twins {
        fn rank(&self) -> usize {
            self.0.rank()
        }
        fn size(&self) -> usize {
            self.0.size()
        }
        fn sum_partial(&self, x: &Array) -> Result<Array> {
            self.0.sum_partial(x)
        }
        fn all_sum(&self, x: &Array) -> Result<Array> {
            self.0.all_sum(x)
        }
        fn all_gather(&self, x: &Array) -> Result<Array> {
            ops::concatenate(&[x, x], 0)
        }
        fn window(&self) -> leo_tp::WindowCtx {
            self.0.window()
        }
        fn check(&self) -> Result<()> {
            self.0.check()
        }
        fn exchanges(&self) -> bool {
            self.0.exchanges()
        }
    }

    /// The shares of depths, widths and reads the schedule names, and that nothing but its keys enters.
    #[test]
    fn schedule_shares() {
        let s = Schedule {
            seed: 3,
            id: "a",
            heads: true,
        };
        let n = 40_000;
        let plans: Vec<Plan> = (0..n).map(|c| s.cycle(c)).collect();
        let cycles: Vec<Forced> = plans.iter().map(|p| p.forced).collect();
        let depth = |c: usize| match c {
            0 => s.depth(0),
            _ => cycles[c - 1].next_depth,
        };
        let share = |what: &dyn Fn(usize) -> bool, of: &dyn Fn(usize) -> bool| {
            let all = (0..n).filter(|&c| of(c)).count();
            (0..n).filter(|&c| of(c) && what(c)).count() as f64 / all as f64
        };
        let near = |got: f64, want: f64| assert!((got - want).abs() < 0.02, "{got}, want {want}");
        for (i, p) in NEXT.iter().enumerate() {
            near(share(&|c| depth(c) == i + 1, &|_| true), *p);
        }
        for d in 2..=5 {
            near(share(&|c| cycles[c].read, &|c| depth(c) == d), 1.0 - BLIND);
            for k in 1..=d {
                let of = |c: usize| depth(c) == d && cycles[c].read;
                near(share(&|c| cycles[c].width == k, &of), 1.0 / d as f64);
            }
        }
        let blind = |c: usize| depth(c) > 1 && !cycles[c].read;
        let whole = |c: usize| cycles[c].width == depth(c);
        near(share(&whole, &blind), BLIND_WHOLE);
        assert!((0..n).all(|c| whole(c) || !blind(c) || cycles[c].width == 1));
        assert!((0..n).all(|c| depth(c) > 1 || (cycles[c].width == 1 && !cycles[c].read)));
        for d in 2..=5 {
            let of = |c: usize| c > 0 && depth(c) == d;
            near(share(&|c| plans[c - 1].next_head, &of), 0.5);
        }
        assert!((1..n).all(|c| depth(c) > 1 || !plans[c - 1].next_head));
        let off = Schedule { heads: false, ..s };
        let same = |c: usize| off.cycle(c).forced == cycles[c] && !off.cycle(c).next_head;
        assert!((0..200).all(same));
        let other = Schedule {
            seed: 3,
            id: "b",
            heads: true,
        };
        assert!((0..20).any(|c| other.cycle(c) != plans[c]));
    }

    /// The warm-up visits every (depth, width), each block at the depth the cycle before drafted.
    #[test]
    fn tour_and_projection() {
        let plan: Vec<Plan> = (0..).map_while(tour).collect();
        assert_eq!(plan.len(), 60);
        let (mut depth, mut head) = (1, false);
        let mut seen = std::collections::BTreeSet::new();
        for Plan {
            forced: f,
            next_head,
        } in &plan
        {
            seen.insert((depth, f.width, f.read, head));
            assert!(f.width <= depth && (depth > 1 || !f.read && !head));
            (depth, head) = (f.next_depth, *next_head);
        }
        assert_eq!(seen.len(), 1 + 4 * 14);
        let s = projected(&[100, 10_100], 100, 0.01);
        assert!((s - (0.7 + 3.06 + 2.2)).abs() < 1e-9, "{s}");
    }

    /// One request of the reduced model through the whole recorder: the files parse, the cycles and the arrays match
    /// the ids and the header.
    #[test]
    fn records_a_request() -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let m = Weights::reduced()?.model(1)?;
        let cfg = Config::from_dir(&leo_paths::test_draft())?;
        let w = Weights::draft()?;
        let d = Draft::load_parts(&w, &cfg, m.embed.clone(), m.head_half.clone(), 1, 2)?;
        let comm = Twins(Identity::new(1, 2));
        let depths = [1, 3];
        let mut params = decode_params(1.0, 0.95, 25100);
        params.max_tokens = 8;
        let r = Request {
            set: "short".into(),
            prompt: (0..=m.cfg.window() as u32).collect(),
            params,
        };
        let recorder = Recorder {
            model: &m,
            draft: &d,
            comm: &comm,
            depths: &depths,
            bytes: true,
        };
        let dir = tempfile::tempdir()?;
        let read = |name: &str| std::fs::read_to_string(dir.path().join(name));
        let schedule = Schedule {
            seed: 1,
            id: "a",
            heads: true,
        };
        let replay = recorder.replay(&r.prompt, &r.params, schedule.depth(0))?;
        let (row, equal) =
            recorder.request("a", &r, replay, &schedule, &mut Out::create(dir.path())?)?;
        assert!(equal && row["live_alone"]["rows"] != 0, "{row}");
        let cycles = read("cycles.jsonl")?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<Vec<Value>, _>>()?;
        let prompt: Value = serde_json::from_str(&read("prompts.jsonl")?)?;
        let ids = prompt["ids"].as_array().context("ids")?;
        assert_eq!((prompt["stop"].as_str(), ids.len()), (Some("length"), 8));
        assert_eq!(row["cycles"], cycles.len());
        let mut pos = 1;
        for (i, c) in cycles.iter().enumerate() {
            assert_eq!((&c["cycle"], &c["pos"]), (&json!(i), &json!(pos)));
            let (m, k) = (c["m"].as_u64().unwrap(), c["k"].as_u64().unwrap());
            assert_eq!(
                c["accept"].as_array().unwrap().len() as u64,
                k.min(m + 1),
                "{c}"
            );
            assert_eq!(c["ms_period"].is_null(), i + 1 == cycles.len());
            pos += c["m_final"].as_u64().unwrap() + 1;
        }
        assert!(cycles.iter().any(|c| c["head"] == true), "no head");
        for c in &cycles {
            let want = if c["head"] == true {
                c["d"].as_u64()
            } else {
                Some(0)
            };
            assert_eq!(Some(c["head_live"].as_array().unwrap().len() as u64), want);
        }
        assert_eq!(pos, 7);
        let header: Value = serde_json::from_str(&read("anchors-a.json")?)?;
        let data = std::fs::read(dir.path().join("anchors-a.bin"))?;
        let mut at = 0;
        for a in header["arrays"].as_array().context("arrays")? {
            let shape = a["shape"].as_array().unwrap();
            let len = 4 * shape.iter().map(|d| d.as_u64().unwrap()).product::<u64>() as usize;
            assert_eq!(a["offset"], at);
            let sha = hex::encode(Sha256::digest(&data[at..at + len]));
            assert_eq!(a["sha256"], sha, "{a}");
            at += len;
        }
        assert_eq!(at, data.len());
        Ok(())
    }

    /// A whole `--no-anchors` run of the reduced model, from the warm-up through two requests to the files. The routine
    /// one is cut to a few cycles of short prompts.
    #[test]
    fn records_a_run_without_anchors() -> Result<()> {
        run_without_anchors([2, 2], 150, 10)
    }

    #[test]
    #[ignore = "check-long: the policy probe's whole warm-up tour, a long prompt and 40 tokens per request"]
    fn records_a_run_without_anchors_long() -> Result<()> {
        run_without_anchors([usize::MAX, TIMED_CYCLES], 1100, 40)
    }

    /// The warm-up's and the timed pass's `cycles`, the `long` warm-up prompt's tokens and each request's tokens.
    fn run_without_anchors(cycles: [usize; 2], long: u32, cap: u32) -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let m = Weights::reduced()?.model(1)?;
        let cfg = Config::from_dir(&leo_paths::test_draft())?;
        let w = Weights::draft()?;
        let d = Draft::load_parts(&w, &cfg, m.embed.clone(), m.head_half.clone(), 1, 2)?;
        let comm = Twins(Identity::new(1, 2));
        let recorder = Recorder {
            model: &m,
            draft: &d,
            comm: &comm,
            depths: &[],
            bytes: true,
        };
        let sampling = |seed, max_tokens| {
            let mut params = decode_params(1.0, 0.95, seed);
            params.max_tokens = max_tokens;
            params
        };
        let warm = |text: &str| {
            let n = if text == TEXT {
                m.cfg.window() as u32 + 1
            } else {
                long
            };
            Ok(((0..n).collect(), sampling(1, WARM_TOKENS)))
        };
        let case = |id: &str, cap| {
            let n = m.cfg.window() as u32 + id.len() as u32;
            Ok(Request {
                set: "short".into(),
                prompt: (0..n).collect(),
                params: sampling(u64::from(n), cap),
            })
        };
        let source = Source {
            warm: &warm,
            case: &case,
            room: &|| Ok(0),
            warm_cycles: cycles[0],
            timed_cycles: cycles[1],
        };
        let args = Args {
            workload: PathBuf::new(),
            ids: vec!["a".into(), "bc".into()],
            cap: vec![cap],
            budget_s: None,
            no_anchors: true,
            depths: vec![],
            schedule_seed: 1,
        };
        let dir = tempfile::tempdir()?;
        let results = dir.path().join("probe.jsonl");
        let mut sink = Sink::create(&results, "spec-policy", 1)?;
        recorder.run(&args, &source, &mut Out::create(dir.path())?, &mut sink)?;

        let read = |name: &str| -> Result<Vec<Value>> {
            let text = std::fs::read_to_string(dir.path().join(name))?;
            Ok(text
                .lines()
                .map(serde_json::from_str)
                .collect::<Result<_, _>>()?)
        };
        let rows = read("probe.jsonl")?;
        let kinds: Vec<_> = rows.iter().map(|r| r["kind"].as_str()).collect();
        let want = ["warm-up", "cap", "request", "request"].map(Some);
        assert_eq!(kinds, want);
        assert_eq!(rows[1]["cap"], cap);
        let (prompts, cycles) = (read("prompts.jsonl")?, read("cycles.jsonl")?);
        assert_eq!(prompts.len(), 2);
        for ((id, row), prompt) in args.ids.iter().zip(&rows[2..]).zip(&prompts) {
            assert_eq!((&row["id"], &prompt["id"]), (&json!(id), &json!(id)));
            assert_eq!(prompt["ids"].as_array().map(Vec::len), Some(cap as usize));
            let own = cycles.iter().filter(|c| c["prompt"] == json!(id));
            assert_eq!(row["cycles"], own.count());
            let live = &row["live_alone"];
            assert!(live["rows"] != 0 && live["rows"] == live["equal"], "{live}");
            assert_eq!(live["heads"], live["heads_equal"]);
            assert!(row["confidence_gap"].is_null(), "{row}");
        }
        let heads = |on: bool| cycles.iter().any(|c| c["d"] != 1 && c["head"] == on);
        assert!(heads(true) && heads(false));
        for f in std::fs::read_dir(dir.path())? {
            let name = f?.file_name();
            assert!(!name.to_string_lossy().starts_with("anchors-"), "{name:?}");
        }
        Ok(())
    }
}
