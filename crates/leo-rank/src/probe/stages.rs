//! `probe stages`: times each isolated model stage across all layers at real shapes, plus the
//! grouped-MoE proxy (prefill sorted native-block kernels with controlled distinct expert counts).
//! Emits wall/build/eval/CPU timings, bytes read from tensor shapes, and effective GB/s.
//! `--stage-set batch` times the batched-decode diagnostics at R = B rows instead (`all`: both; `Stage::BATCH_DIAG`:
//! the attention mix, the MoE router, the plain head with its B-row pick), each an isolated proxy, labeled with the
//! stage that already contains it (`nested_in`), its closure memberships and the kernels the batched step runs at B.

use std::collections::BTreeSet;

use anyhow::{Context, Result, ensure};
use leo_model::probe::stages::{
    GroupedMoeInputs, Stage, StageInputs, grouped_moe_bytes, run_grouped_moe, run_stage,
    stage_bytes,
};
use leo_model::probe::verify::{Kernels, MAX_ROWS};
use leo_tp::Collective;
use serde_json::json;

use super::{Collectives, Comm, Common, KernelArg, Sink, measure, pct};
use crate::chat::DeepseekV41Chat;
use crate::prompts;
use crate::rank::Rank;

#[derive(clap::Args)]
pub struct Args {
    #[command(flatten)]
    pub common: Common,
    #[command(flatten)]
    pub collectives: Collectives,
    /// Block rows R (1..=32). The sampled head stage needs R >= 2; the per-row kernels of `attn_proj` and `ffn_moe`
    /// run to R = 8 and are skipped above it.
    #[arg(long, value_delimiter = ',', default_values_t = [1usize, 2, 4, 6, 8])]
    pub rows: Vec<usize>,
    /// Verify kernels for stages that switch on kernel choice (`attn_proj`, `ffn_moe`).
    #[arg(long, value_delimiter = ',', default_value = "rows,tiles")]
    pub kernels: Vec<KernelArg>,
    /// Context length prefilled once for the attention-core and compressor/indexer stages (>= window).
    #[arg(long, default_value_t = 2048)]
    pub ctx: usize,
    /// Distinct expert counts D to test in the grouped-MoE proxy (in addition to `min(6 * R, n_experts)`).
    #[arg(long, value_delimiter = ',', default_values_t = [6usize, 12, 18, 24, 36])]
    pub grouped_d: Vec<usize>,
    /// Skip the grouped-MoE proxy.
    #[arg(long, default_value_t = false)]
    pub no_grouped_moe: bool,
    /// Which stages to time: `verify` (the verify block's stages, the default), `batch` (only the batched-decode
    /// diagnostics) or `all`.
    #[arg(long, value_enum, default_value_t = StageSet::Verify)]
    pub stage_set: StageSet,
}

/// The stage list of `--stage-set`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum StageSet {
    Verify,
    Batch,
    All,
}

impl StageSet {
    pub fn stages(self) -> Vec<Stage> {
        match self {
            StageSet::Verify => Stage::ALL.to_vec(),
            StageSet::Batch => Stage::BATCH_DIAG.to_vec(),
            StageSet::All => Stage::ALL.into_iter().chain(Stage::BATCH_DIAG).collect(),
        }
    }
}

fn kernels_label(k: Kernels) -> &'static str {
    match k {
        Kernels::Rows => "rows",
        Kernels::Tiles => "tiles",
    }
}

fn gb_per_s(bytes: u64, ms: f64) -> f64 {
    if ms <= 0.0 {
        0.0
    } else {
        (bytes as f64 / 1e9) / (ms / 1e3)
    }
}

pub fn run(rank: &Rank, a: &Args, comms: &[Comm], sink: &mut Sink) -> Result<()> {
    ensure!(
        !a.rows.is_empty() && a.rows.iter().all(|r| (1..=MAX_ROWS).contains(r)),
        "--rows {:?}: want 1..={MAX_ROWS}",
        a.rows
    );
    ensure!(!a.kernels.is_empty(), "no --kernels");
    let model = &rank.model;
    ensure!(
        a.ctx >= model.cfg.window(),
        "--ctx {} must be >= window ({})",
        a.ctx,
        model.cfg.window()
    );

    let chat = DeepseekV41Chat::from_file(
        &rank.env.model_dir.join("tokenizer.json"),
        model.cfg.eos_token_id,
    )?;
    let prompt = prompts::timed_prompt(&chat, a.ctx, 0)?;
    let mut base = model.new_cache();
    model
        .prefill(&prompt, &mut base, &rank.tp)
        .with_context(|| format!("prefill of {} tokens", a.ctx))?;
    rank.tp.check()?;

    let topk = model.cfg.text_config.num_experts_per_tok;
    let n_experts = model.cfg.text_config.n_routed_experts;

    for cm in comms {
        for &r in &a.rows {
            let inp = StageInputs::new(model, &base, r)?;
            for stage in a.stage_set.stages() {
                if stage == Stage::HeadSampled && r < 2 {
                    continue;
                }
                let bytes = stage_bytes(model, &base, r, stage);
                let variants: Vec<(Kernels, &'static str)> = if stage.uses_kernels() {
                    a.kernels
                        .iter()
                        .filter(|k| r <= k.kernels().max_rows())
                        .map(|k| (k.kernels(), k.label()))
                        .collect()
                } else {
                    vec![(Kernels::Rows, "fixed")]
                };

                for (k, klabel) in variants {
                    let key = format!("ctx{} {} {} R{r} {klabel}", a.ctx, cm.name, stage.name());
                    let s = measure(cm.comm, &a.common, |_| {
                        run_stage(model, &base, &inp, cm.comm, stage, k)
                    })?;
                    let wall_p50 = pct(&s.wall, 50.0);
                    sink.case(
                        &key,
                        s.record(json!({
                            "stage": stage.name(),
                            "in_greedy_closure": stage.in_greedy_closure(),
                            "in_plain_greedy_closure": stage.in_plain_greedy_closure(),
                            "diagnostic": stage.diagnostic(),
                            "nested_in": stage.nested_in().map(Stage::name),
                            "batch_kernels": stage.batch_kernels(r).map(kernels_label),
                            "ctx": a.ctx,
                            "collective": cm.name,
                            "rows": r,
                            "kernels": klabel,
                            "reps": a.common.reps,
                            "bytes": bytes,
                            "gb_s": gb_per_s(bytes, wall_p50),
                        })),
                    )?;
                }
            }

            if !a.no_grouped_moe {
                let max_d = (r * topk).min(n_experts);
                let mut ds = BTreeSet::new();
                if max_d >= topk {
                    ds.insert(max_d);
                }
                for &d in &a.grouped_d {
                    if d >= topk && d <= max_d {
                        ds.insert(d);
                    }
                }
                for d in ds {
                    let ginp = GroupedMoeInputs::new(model, r, d)?;
                    let bytes = grouped_moe_bytes(model, d);
                    let key = format!("ctx{} {} grouped_moe R{r} D{d}", a.ctx, cm.name);
                    let s = measure(cm.comm, &a.common, |_| {
                        run_grouped_moe(model, &ginp, cm.comm)
                    })?;
                    let wall_p50 = pct(&s.wall, 50.0);
                    sink.case(
                        &key,
                        s.record(json!({
                            "stage": "grouped_moe",
                            "in_greedy_closure": false,
                            "ctx": a.ctx,
                            "collective": cm.name,
                            "rows": r,
                            "distinct_experts": d,
                            "kernels": "native_blocks",
                            "reps": a.common.reps,
                            "bytes": bytes,
                            "gb_s": gb_per_s(bytes, wall_p50),
                        })),
                    )?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    #[derive(clap::Parser)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }

    #[test]
    fn stage_set_defaults_to_the_verify_stages() {
        let a = Cli::try_parse_from(["stages"]).unwrap().args;
        assert_eq!(a.stage_set, StageSet::Verify);
        assert_eq!(a.stage_set.stages(), Stage::ALL.to_vec());
        assert!(a.stage_set.stages().iter().all(|s| !s.diagnostic()));

        let a = Cli::try_parse_from(["stages", "--stage-set", "batch", "--rows", "1,4"])
            .unwrap()
            .args;
        assert_eq!(a.rows, [1, 4]);
        assert_eq!(a.stage_set.stages(), Stage::BATCH_DIAG.to_vec());

        let all = Cli::try_parse_from(["stages", "--stage-set", "all"])
            .unwrap()
            .args
            .stage_set
            .stages();
        assert_eq!(all.len(), Stage::ALL.len() + Stage::BATCH_DIAG.len());
        assert!(Cli::try_parse_from(["stages", "--stage-set", "plain"]).is_err());
    }
}
