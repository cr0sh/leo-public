//! `probe draft`: the time of the draft passes of B streams (B = 1..8) at per-stream depths, by entry (the block
//! prepared from the verify's taps, or drafted after the read), pick (greedy or sampled), collective, context length
//! and mode (how the B passes are issued: `serial` is B draft passes in turn, as a serving cycle queues them;
//! `batched` is one batched pass for all streams, `Draft::prepare_batch` / `draft_batch`: serial's bits at B = 1, serial
//! up to rounding from B = 2).
//! Needs the draft (`Rank::open` with it: about 8 GB more per rank).
//!
//! Stream i prefills its own real prompt (`prompts::timed_prompt(chat, ctx, i)`; the rings take its prompt taps), then
//! one verify block of 6 real-text rows on its cache gives the taps; its accepted count cycles through a fixed pattern
//! and its anchor is a real token, so the draft's routing is real text's, not random. Stream i's depth is
//! `--depths[i % len]`. The prompts are prefilled once per `--ctx` (for the largest B); a case with B streams takes the
//! first B. `--mix K_1,K_2,…` (repeatable) names the cases by their streams' depths instead of `--streams` × `--depths`.
//!
//! Per case and mode, in blocking mode (build all B passes, evaluate them, wait; the modes of a case run in turn within
//! each repetition so drift hits them alike) the p10 / p50 / p90 wall time, the graph-build wall and thread-CPU time and
//! the evaluation's wall and thread-CPU time. `out_digest` is the sha256 of the outputs of the case's first pass (every
//! stream's drafts, log-probability rows, keep, conf, sampled distributions, ring keys and draft logits); under TP the
//! ranks must agree on it (the run fails otherwise); modes that must be bit-equal have equal digests. `vs_serial` (when
//! `serial` runs too) compares that first pass with serial's: the largest and mean relative L2 of a stream's draft
//! logits and the drafts that are equal.
//! `experts` lists, per draft stage, the routed experts the pass read (`routes`, `distinct`) from the route trace of
//! that first pass.
//!
//! `--ragged-head rule,rows` (with `--mode batched`) pairs the passes on the serving rule's head and on
//! `leo_head_rows`, in balanced order; the Markov head keeps its kernel. The second one's record (key `… head-rows`) has
//! the difference to the first of every rep (`paired`). `head_on_tensor_unit` says whether a record's head ran there.

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use leo_mlx::{Array, eval};
use leo_model::dspark::draft::Draft;
use leo_model::probe::Timer;
use leo_model::probe::draft::{
    BLOCK_ROWS, Mode, Path, Pick, Spec, Stream, check_depths, distinct_experts, draft, gap,
    head_on_tensor_unit, outputs, pin_head,
};
use leo_model::probe::verify_batch::tensor_unit_qualified;
use leo_model::{set_route_trace, take_routes};
use serde_json::{Value, json};

use super::verify::out_digest;
use super::{
    Collectives, Comm, Common, RaggedHeadArg, Sink, Timings, all_finite, paired, pct, turn,
};
use crate::chat::DeepseekV41Chat;
use crate::prompts;
use crate::rank::{Rank, same_on_ranks};

/// The most streams a case takes.
const MAX_STREAMS: usize = 8;

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum PickArg {
    Greedy,
    Sampled,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum PathArg {
    Prepared,
    AfterRead,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum ModeArg {
    Serial,
    Batched,
}

impl PickArg {
    fn pick(self) -> Pick {
        match self {
            PickArg::Greedy => Pick::Greedy,
            PickArg::Sampled => Pick::Sampled,
        }
    }
}

impl PathArg {
    fn path(self) -> Path {
        match self {
            PathArg::Prepared => Path::Prepared,
            PathArg::AfterRead => Path::AfterRead,
        }
    }

    fn label(self) -> &'static str {
        match self {
            PathArg::Prepared => "prepared",
            PathArg::AfterRead => "after-read",
        }
    }
}

impl ModeArg {
    pub(super) fn mode(self) -> Mode {
        match self {
            ModeArg::Serial => Mode::Serial,
            ModeArg::Batched => Mode::Batched,
        }
    }

    pub(super) fn label(self) -> &'static str {
        match self {
            ModeArg::Serial => "serial",
            ModeArg::Batched => "batched",
        }
    }
}

#[derive(clap::Args)]
pub struct Args {
    #[command(flatten)]
    pub common: Common,
    #[command(flatten)]
    pub collectives: Collectives,
    /// Numbers of streams B (1..=8), one case each.
    #[arg(long, value_delimiter = ',', default_values_t = [1usize, 2, 4, 6])]
    pub streams: Vec<usize>,
    /// Draft depths K: stream i drafts `depths[i % len]` tokens (`5` for all, `5,5,1,5,1,5` for a mix), each
    /// 1..=the draft's block size.
    #[arg(long, value_delimiter = ',', default_values_t = [5usize])]
    pub depths: Vec<usize>,
    /// One case per `--mix`, the depth of each of its streams (e.g. `--mix 5,1,4,2`), instead of `--streams` and
    /// `--depths`; repeat for several.
    #[arg(long)]
    pub mix: Vec<String>,
    /// How each draft is picked.
    #[arg(long, value_delimiter = ',', default_value = "greedy")]
    pub pick: Vec<PickArg>,
    /// Prompt tokens per stream (each stream prefills its own; at least the draft's ring window plus a block).
    #[arg(long, value_delimiter = ',', default_values_t = [512usize])]
    pub ctx: Vec<usize>,
    /// The draft entry: the block prepared from the verify's taps before the host read, or drafted after it.
    #[arg(long, value_delimiter = ',', default_value = "prepared,after-read")]
    pub path: Vec<PathArg>,
    /// How the B passes are issued; several modes run interleaved within each repetition.
    #[arg(long, value_delimiter = ',', default_value = "serial,batched")]
    pub mode: Vec<ModeArg>,
    /// The head product of the batched pass of two or more streams: one for every case, or both to run paired in every
    /// repetition (`--mode batched`).
    #[arg(long, value_delimiter = ',', default_value = "rule")]
    pub ragged_head: Vec<RaggedHeadArg>,
}

/// How a pass is issued, and its head product.
#[derive(Clone, Copy, Debug)]
struct Arm {
    mode: ModeArg,
    head: RaggedHeadArg,
}

/// The arms of every case: each mode, or the batched mode on each head.
fn arms(a: &Args) -> Result<Vec<Arm>> {
    ensure!(
        !a.mode.is_empty() && !a.ragged_head.is_empty(),
        "--mode and --ragged-head need a value each"
    );
    ensure!(
        a.ragged_head == [RaggedHeadArg::Rule] || matches!(a.mode[..], [ModeArg::Batched]),
        "--ragged-head is the batched pass's: --mode batched"
    );
    Ok((a.mode.iter())
        .flat_map(|&mode| a.ragged_head.iter().map(move |&head| Arm { mode, head }))
        .collect())
}

/// The depths of every case's streams: every `--mix`, or without one `--streams` × `--depths`.
fn cases(a: &Args) -> Result<Vec<Vec<usize>>> {
    let cases = match a.mix.is_empty() {
        true => (a.streams.iter())
            .map(|&b| a.depths.iter().copied().cycle().take(b).collect())
            .collect(),
        false => (a.mix.iter())
            .map(|v| {
                (v.split(',').map(|p| p.trim().parse()))
                    .collect::<std::result::Result<Vec<usize>, _>>()
                    .with_context(|| format!("--mix {v:?}"))
            })
            .collect::<Result<Vec<_>>>()?,
    };
    ensure!(
        !cases.is_empty() && cases.iter().all(|c| (1..=MAX_STREAMS).contains(&c.len())),
        "--streams and --mix want 1..={MAX_STREAMS} streams, and --depths a value"
    );
    Ok(cases)
}

/// Blocking-mode timings of `arms`, run in turn within each repetition (on several heads in the order of [`turn`]):
/// `pass(arm)` pins an arm's head and builds its graph, which is then evaluated and waited for. One [`Timings`] per arm.
fn measure_arms(
    comm: &dyn leo_tp::Collective,
    c: &Common,
    arms: &[Arm],
    mut pass: impl FnMut(Arm) -> Result<Vec<Array>>,
) -> Result<Vec<Timings>> {
    ensure!(c.reps >= 1, "--reps 0");
    let warmup = c.warmup.max(1);
    let new = || Timings {
        wall: Vec::new(),
        build: Vec::new(),
        build_cpu: Vec::new(),
        eval: Vec::new(),
        eval_cpu: Vec::new(),
        finite: true,
    };
    let heads = arms.iter().any(|arm| arm.head != arms[0].head);
    let mut out: Vec<Timings> = arms.iter().map(|_| new()).collect();
    for i in 0..warmup + c.reps {
        let order: Vec<usize> = match heads {
            true => turn(i, arms.len()).collect(),
            false => (0..arms.len()).collect(),
        };
        for at in order {
            let t = &mut out[at];
            let b = Timer::start();
            let outs = pass(arms[at])?;
            let (bw, bc) = (b.wall_ms(), b.cpu_ms());
            let e = Timer::start();
            eval(&outs.iter().collect::<Vec<_>>())?;
            let (ew, ec) = (e.wall_ms(), e.cpu_ms());
            comm.check()?;
            if i >= warmup {
                t.wall.push(bw + ew);
                t.build.push(bw);
                t.build_cpu.push(bc);
                t.eval.push(ew);
                t.eval_cpu.push(ec);
            }
            if i + 1 == warmup + c.reps {
                t.finite = all_finite(&outs)?;
            }
        }
    }
    Ok(out)
}

pub fn run(rank: &Rank, a: &Args, comms: &[Comm], sink: &mut Sink) -> Result<()> {
    ensure!(
        !a.pick.is_empty() && !a.path.is_empty() && !a.ctx.is_empty(),
        "--pick, --ctx and --path need a value each"
    );
    let (arms, cases) = (arms(a)?, cases(a)?);
    let draft_model = rank
        .draft
        .as_ref()
        .context("probe draft needs the draft (the rank was opened without it)")?;
    check_depths(draft_model, &cases.concat())?;
    let model = &rank.model;
    ensure!(
        a.ragged_head.len() == 1 || tensor_unit_qualified(model)?,
        "several --ragged-head, but this launch keeps off the tensor unit (the start-up log says why)"
    );
    let chat = DeepseekV41Chat::from_file(
        &rank.env.model_dir.join("tokenizer.json"),
        model.cfg.eos_token_id,
    )?;
    // Real text for the verify blocks and anchors: the chat-encoded stage 0 prompts, cycled.
    let pool: Vec<u32> = prompts::STAGE0
        .iter()
        .map(|(_, t)| prompts::chat_ids(&chat, t))
        .collect::<Result<Vec<_>>>()?
        .concat();
    let most = cases.iter().max_by_key(|c| c.len()).expect("not empty");
    for &ctx in &a.ctx {
        let mut streams: Vec<Stream> = (0..most.len())
            .map(|i| {
                let prompt = prompts::timed_prompt(&chat, ctx, i)?;
                let block: Vec<u32> = (0..BLOCK_ROWS)
                    .map(|j| pool[(i * BLOCK_ROWS + j) % pool.len()])
                    .collect();
                let anchor = pool[(i * 7 + 3) % pool.len()];
                let spec = Spec {
                    index: i,
                    block_ids: &block,
                    anchor,
                    depth: most[i],
                };
                Stream::open(model, draft_model, &rank.tp, &prompt, &spec)
                    .with_context(|| format!("stream {i} at {ctx} prompt tokens"))
            })
            .collect::<Result<_>>()?;
        leo_tp::Collective::check(&rank.tp)?;
        for cm in comms {
            for pick in &a.pick {
                for path in &a.path {
                    for depths in &cases {
                        for (s, &depth) in streams.iter_mut().zip(depths) {
                            s.depth = depth;
                        }
                        let streams = &streams[..depths.len()];
                        case(draft_model, a, &arms, cm, sink, ctx, streams, *pick, *path)?;
                    }
                }
            }
        }
    }
    pin_head(draft_model, RaggedHeadArg::Rule.kernel());
    Ok(())
}

/// One case: the streams' passes in every arm.
#[allow(clippy::too_many_arguments)]
fn case(
    draft_model: &Draft,
    a: &Args,
    arms: &[Arm],
    cm: &Comm,
    sink: &mut Sink,
    ctx: usize,
    streams: &[Stream],
    pick: PickArg,
    path: PathArg,
) -> Result<()> {
    let depths: Vec<usize> = streams.iter().map(|s| s.depth).collect();
    let key = format!(
        "ctx{ctx} {} {pick:?} {} B{} depths{depths:?}",
        cm.name,
        path.label(),
        streams.len()
    );
    let blocks = |arm: Arm| {
        pin_head(draft_model, arm.head.kernel());
        draft(
            arm.mode.mode(),
            draft_model,
            streams,
            path.path(),
            pick.pick(),
            cm.comm,
        )
    };
    let pass = |arm: Arm| -> Result<Vec<Array>> { Ok(outputs(&blocks(arm)?)) };
    // The first pass of each arm, with the route trace on: the digest of its outputs and the experts it read.
    let mut firsts = Vec::new();
    let mut first_blocks = Vec::new();
    for &arm in arms {
        let _ = take_routes();
        set_route_trace(true);
        let bs = blocks(arm);
        let on = matches!(arm.mode, ModeArg::Batched) && head_on_tensor_unit(draft_model, &depths);
        set_route_trace(false);
        let bs = bs?;
        let outs = outputs(&bs);
        eval(&outs.iter().collect::<Vec<_>>())?;
        let recs = take_routes();
        let digest = out_digest(&outs)?;
        ensure!(
            cm.name == "identity" || same_on_ranks(cm.comm, digest)?,
            "{key} {arm:?}: the draft outputs differ on the ranks"
        );
        let experts: Vec<Value> = distinct_experts(&recs)?
            .into_iter()
            .map(|e| json!({"stage": e.layer, "routes": e.routes, "distinct": e.distinct}))
            .collect();
        firsts.push((digest, experts, on));
        first_blocks.push(bs);
    }
    // each arm's first pass against serial's: bit-equal with one stream, rounding-only with several
    let serial = (arms.iter()).position(|arm| matches!(arm.mode, ModeArg::Serial));
    let gaps: Vec<Option<Value>> = first_blocks
        .iter()
        .map(|bs| -> Result<Option<Value>> {
            let Some(s) = serial else { return Ok(None) };
            let g = gap(bs, &first_blocks[s])?;
            Ok(Some(json!({
                "logits_rel_l2_max": g.logits_rel_l2_max,
                "logits_rel_l2_mean": g.logits_rel_l2_mean,
                "drafts_equal": g.drafts_equal,
                "drafts": g.drafts,
            })))
        })
        .collect::<Result<_>>()?;
    drop(first_blocks);
    let timings = measure_arms(cm.comm, &a.common, arms, pass)?;
    for (((arm, t), (digest, experts, on)), vs_serial) in
        arms.iter().zip(&timings).zip(firsts).zip(gaps)
    {
        let mut rec = t.record(json!({
            "ctx": ctx, "collective": cm.name,
            "pick": format!("{pick:?}").to_lowercase(), "path": path.label(),
            "mode": arm.mode.label(), "streams": streams.len(), "depths": depths,
            "reps": a.common.reps,
            "out_digest": hex::encode(digest),
            "experts": experts,
            "vs_serial": vs_serial,
            "ragged_head": arm.head.label(), "head_on_tensor_unit": on,
            "wall_p10_ms": pct(&t.wall, 10.0),
        }));
        let mut key = format!("{key} {}", arm.mode.label());
        if arm.head != arms[0].head {
            key = format!("{key} head-{}", arm.head.label());
            rec["paired"] = json!({
                "minus": arms[0].head.label(),
                "wall": paired(&t.wall, &timings[0].wall),
                "eval": paired(&t.eval, &timings[0].eval),
            });
        }
        sink.case(&key, rec)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }

    fn args(v: &[&str]) -> Args {
        let v = std::iter::once(&"probe").chain(v);
        Cli::try_parse_from(v).unwrap().args
    }

    #[test]
    fn cases_from_streams_and_mixes() {
        let of = |v: &[&str]| cases(&args(v));
        let every = of(&["--streams", "1,3", "--depths", "5,1"]).unwrap();
        assert_eq!(every, [vec![5], vec![5, 1, 5]]);
        let mixes = of(&["--mix", "1,1", "--mix", "5,1,4"]).unwrap();
        assert_eq!(mixes, [vec![1, 1], vec![5, 1, 4]]);
        for bad in ["", "1,x", "1,1,1,1,1,1,1,1,1"] {
            assert!(of(&["--mix", bad]).is_err(), "{bad:?}");
        }
        assert!(of(&["--streams", "9"]).is_err());
    }

    #[test]
    fn arms_vary_the_mode_or_the_head() {
        let of = |v: &[&str]| -> Result<Vec<(&str, &str)>> {
            let arms = arms(&args(v))?;
            let label = |a: &Arm| (a.mode.label(), a.head.label());
            Ok(arms.iter().map(label).collect())
        };
        assert_eq!(of(&[]).unwrap(), [("serial", "rule"), ("batched", "rule")]);
        assert_eq!(
            of(&["--mode", "batched", "--ragged-head", "rule,rows"]).unwrap(),
            [("batched", "rule"), ("batched", "rows")]
        );
        assert!(of(&["--ragged-head", "rule,rows"]).is_err());
        assert!(of(&["--mode", "serial", "--ragged-head", "rows"]).is_err());
    }
}
