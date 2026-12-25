//! `probe verify`: the time of one verify block of R rows (R = 1..32; the per-row kernels to R = 8) by kernel choice
//! (per-row kernels or wide tiles), head (greedy or sampled), collective and context length. The block evaluates what
//! a serving verify cycle evaluates (the trunk, the head's packet and the emitted log-probabilities) plus the taps;
//! see `leo_model::probe::verify::block`. R = 1 also runs the fused plain decode step, evaluating its greedy pick
//! and logprob as serving's plain decode does (`GpuLogits::greedy_eos_biased_lazy`).
//!
//! The prompt of each `--ctx` is prefilled once with TP; every case then continues on its own cheap clone of that
//! cache, with blocks of real text tokens. The cache advances by R per block (every row kept), so a case's context
//! grows by R × the blocks it runs: `ctx_end` records where the pipelined run ended.
//!
//! Per case, in blocking mode (build the block, evaluate it, wait) the p50 / p90 wall time of a block, its graph-build
//! wall and thread-CPU time and the evaluation's wall and thread-CPU time (the CPU time of the evaluation call is the
//! host's encoding work); and in pipelined mode (one block in flight, as the cycle driver runs) the wall ms per block.
//! Logit biases, the draft and the rollback are not part of the block. `out_digest` is the sha256 of the outputs of the
//! case's first block on the prefilled cache; under TP the ranks must agree on it (the run fails otherwise).

use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use leo_mlx::{Array, Dtype, async_eval, eval, ops};
use leo_model::probe::verify::{Head, MAX_ROWS, block};
use leo_model::{Cache, Model};
use serde_json::json;
use sha2::{Digest, Sha256};

use super::{Collectives, Comm, Common, KernelArg, Sink, measure};
use crate::chat::DeepseekV41Chat;
use crate::prompts;
use crate::rank::{GpuLogits, Rank, same_on_ranks};

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum HeadArg {
    Greedy,
    Sampled,
}

#[derive(clap::Args)]
pub struct Args {
    #[command(flatten)]
    pub common: Common,
    #[command(flatten)]
    pub collectives: Collectives,
    /// Block rows R (1..=32; the per-row kernels run to R = 8 and are skipped above it). R = 1 also runs the plain
    /// decode step.
    #[arg(long, value_delimiter = ',', default_values_t = [1usize, 2, 3, 4, 5, 6, 7, 8])]
    pub rows: Vec<usize>,
    /// The verify kernels, forced whatever R: per-row kernels or wide tiles.
    #[arg(long, value_delimiter = ',', default_value = "rows,tiles")]
    pub kernels: Vec<KernelArg>,
    /// The head. `sampled` needs R >= 2.
    #[arg(long, value_delimiter = ',', default_value = "greedy")]
    pub head: Vec<HeadArg>,
    /// Context lengths (prompt tokens, prefilled once each).
    #[arg(long, value_delimiter = ',', default_values_t = [512usize, 16384])]
    pub ctx: Vec<usize>,
}

/// Pipelined mode on a fresh clone of `base`: `warmup` blocks evaluated one by one, then `reps` blocks with one in
/// flight (block k is queued before k - 1 is waited for). Returns the wall ms per block and the cache's final
/// position.
fn pipelined(
    base: &Cache,
    comm: &dyn leo_tp::Collective,
    c: &Common,
    mut build: impl FnMut(&mut Cache, usize) -> Result<Vec<Array>>,
) -> Result<(f64, i32)> {
    let warmup = c.warmup.max(1);
    let mut cache = base.clone();
    for i in 0..warmup {
        eval(&build(&mut cache, i)?.iter().collect::<Vec<_>>())?;
    }
    let t0 = Instant::now();
    let mut prev: Option<Vec<Array>> = None;
    for i in 0..c.reps {
        let out = build(&mut cache, warmup + i)?;
        async_eval(&out.iter().collect::<Vec<_>>())?;
        if let Some(p) = prev.replace(out) {
            eval(&p.iter().collect::<Vec<_>>())?;
        }
    }
    if let Some(p) = prev {
        eval(&p.iter().collect::<Vec<_>>())?;
    }
    comm.check()?;
    Ok((
        t0.elapsed().as_secs_f64() * 1e3 / c.reps as f64,
        cache.layers[0].offset,
    ))
}

pub fn run(rank: &Rank, a: &Args, comms: &[Comm], sink: &mut Sink) -> Result<()> {
    ensure!(
        a.rows.iter().all(|r| (1..=MAX_ROWS).contains(r)),
        "--rows {:?}: want 1..={MAX_ROWS}",
        a.rows
    );
    let model = &rank.model;
    let chat = DeepseekV41Chat::from_file(
        &rank.env.model_dir.join("tokenizer.json"),
        model.cfg.eos_token_id,
    )?;
    // Real text for the blocks: the chat-encoded stage 0 prompts, cycled.
    let pool: Vec<u32> = prompts::STAGE0
        .iter()
        .map(|(_, t)| prompts::chat_ids(&chat, t))
        .collect::<Result<Vec<_>>>()?
        .concat();
    for &ctx in &a.ctx {
        let prompt = prompts::timed_prompt(&chat, ctx, 0)?;
        let mut base = model.new_cache();
        model
            .prefill(&prompt, &mut base, &rank.tp)
            .with_context(|| format!("prefill of {ctx} tokens"))?;
        leo_tp::Collective::check(&rank.tp)?;
        let ids_of = |i: usize, r: usize| -> Vec<u32> {
            (0..r).map(|j| pool[(i * r + j) % pool.len()]).collect()
        };
        for cm in comms {
            for head in &a.head {
                let head = match head {
                    HeadArg::Greedy => Head::Greedy,
                    HeadArg::Sampled => Head::Sampled,
                };
                for &r in &a.rows {
                    if head == Head::Sampled && r < 2 {
                        continue;
                    }
                    // `None`: the plain decode step (R = 1, greedy only).
                    let mut variants: Vec<Option<KernelArg>> = a
                        .kernels
                        .iter()
                        .filter(|k| r <= k.kernels().max_rows())
                        .map(|&k| Some(k))
                        .collect();
                    if r == 1 && head == Head::Greedy {
                        variants.insert(0, None);
                    }
                    for k in variants {
                        let label = k.map_or("decode", KernelArg::label);
                        let key = format!("ctx{ctx} {} {head:?} R{r} {label}", cm.name);
                        let build = |c: &mut Cache, i: usize| -> Result<Vec<Array>> {
                            let ids = ids_of(i, r);
                            match k {
                                Some(k) => block(model, c, cm.comm, &ids, k.kernels(), head),
                                None => decode(model, c, cm.comm, ids[0]),
                            }
                        };
                        let mut cache = base.clone();
                        let t = measure(cm.comm, &a.common, |i| build(&mut cache, i))?;
                        let (pipelined_ms, ctx_end) = pipelined(&base, cm.comm, &a.common, &build)?;
                        // The outputs of the case's first block on the prefilled cache: the same bits on both
                        // ranks under TP (Identity's values differ by design).
                        let digest = out_digest(&build(&mut base.clone(), 0)?)?;
                        ensure!(
                            cm.name == "identity" || same_on_ranks(&rank.tp, digest)?,
                            "{key}: the block's outputs differ on the ranks"
                        );
                        sink.case(
                            &key,
                            t.record(json!({
                                "ctx": ctx, "ctx_end": ctx_end, "collective": cm.name,
                                "head": format!("{head:?}").to_lowercase(), "rows": r,
                                "kernels": label, "reps": a.common.reps,
                                "pipelined_ms_per_block": pipelined_ms,
                                "out_digest": hex::encode(digest),
                            })),
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// One plain decode step of `token`, then serving's greedy pick: the arrays to evaluate (token, logprob).
fn decode(
    model: &Model,
    cache: &mut Cache,
    comm: &dyn leo_tp::Collective,
    token: u32,
) -> Result<Vec<Array>> {
    let logits = GpuLogits(model.decode(token, cache, comm)?.0);
    let pick = logits.greedy_eos_biased_lazy(model.cfg.eos_token_id)?;
    Ok(vec![pick.token, pick.logprob])
}

/// sha256 of the bits of `outs` in order: float arrays as f32 (bf16 widens exactly), the rest as i32.
pub(super) fn out_digest(outs: &[Array]) -> Result<[u8; 32]> {
    let mut h = Sha256::new();
    for a in outs {
        if matches!(a.dtype(), Dtype::F32 | Dtype::BF16 | Dtype::F16) {
            for x in ops::astype(a, Dtype::F32)?.to_vec::<f32>()? {
                h.update(x.to_bits().to_le_bytes());
            }
        } else {
            for x in ops::astype(a, Dtype::I32)?.to_vec::<i32>()? {
                h.update(x.to_le_bytes());
            }
        }
    }
    Ok(h.finalize().into())
}
