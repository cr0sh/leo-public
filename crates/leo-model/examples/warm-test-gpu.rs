//! Prime Metal's shader cache using the reduced test fixtures. Run synchronously under the
//! check's GPU holder, before the per-test timeouts. This does not run or replace any tests.

use std::env;
use std::io::{self, Read, Write};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, ensure};
use leo_model::dspark::{Cycle, CycleStream, Limits, Sampling, draft::Draft};
use leo_model::{Config, fixtures::Weights};
use leo_tp::Identity;
use leo_weights::WeightSource;
use rand_core::SeedableRng;

fn requests() -> [Sampling; 2] {
    [
        Sampling::Greedy,
        Sampling::Sampled {
            temperature: 1.0,
            top_p: 0.95,
            rng: rand_chacha::ChaCha20Rng::seed_from_u64(1),
        },
    ]
}

/// The MoE tests instantiate every plan on aligned and odd K steps. Only alignment,
/// not the real expert dimensions or route counts, enters the Metal templates.
fn warm_moe_nax() -> Result<()> {
    use leo_mlx::moe_nax::MoeNax;
    use leo_mlx::ops::{self, Quantized};
    use leo_mlx::{Array, Dtype, eval};

    let nax = MoeNax::new()?;
    let ids = Array::from_slice(&[0u32; 8], &[8]);
    for k in [128, 64] {
        let x = ops::zeros(&[8, 1, k], Dtype::BF16)?;
        let dense = ops::zeros(&[1, 64, k], Dtype::BF16)?;
        let (w, scales, _) = ops::quantize(&dense, 32, 4, "mxfp4")?;
        let q = Quantized {
            w: &w,
            scales: &scales,
            biases: None,
            group_size: 32,
            bits: 4,
            mode: "mxfp4",
        };
        for plan in leo_mlx::test::moe_nax_plans() {
            if k == 64 && plan.bk == 64 {
                continue; // already aligned at K = 128
            }
            let rt = nax.routing(&ids, 1, plan)?;
            let (gate, up) = nax.gate_up(&rt, &x, &ids, &q, &q)?;
            let down = nax.down(&rt, &x, &q)?;
            eval(&[&gate, &up, &down])?;
        }
    }
    Ok(())
}

// Concurrent Metal processes on this host open separate shader-cache files. Keep the
// contexts alive together through the first kernels, so that every worker primes a
// different cache. The holder fd, not a supplied worker count, authorizes each GPU lock.
fn run_workers(n: usize) -> Result<()> {
    let slots = env::var("LEO_GPU_SLOTS")?.parse::<usize>()?;
    ensure!(
        (1..=slots).contains(&n) && n <= 32,
        "invalid GPU warm-up worker count: {n}"
    );
    let exe = env::current_exe()?;
    let mut children = Vec::new();
    let mut result = (|| -> Result<()> {
        for _ in 0..n {
            children.push(
                Command::new(&exe)
                    .arg("--worker")
                    // A missing or mismatched holder must not leave serial workers
                    // waiting on each other at the barrier.
                    .env("LEO_GPU_LOCK_TIMEOUT", "1")
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .spawn()?,
            );
        }
        for child in &mut children {
            child
                .stdout
                .take()
                .unwrap()
                .read_exact(&mut [0])
                .context("GPU warm-up worker exited before readiness")?;
        }
        for child in &mut children {
            child.stdin.take().unwrap().write_all(&[1])?;
        }
        Ok(())
    })();
    // On any error close the pipes before waiting: EOF releases even a worker
    // that has not reached the barrier yet. Reap all workers before nextest.
    for child in &mut children {
        drop(child.stdin.take());
    }
    for mut child in children {
        let status = child
            .wait()
            .context("wait for GPU warm-up worker")
            .and_then(|s| {
                ensure!(s.success(), "GPU warm-up worker: {s}");
                Ok(())
            });
        result = result.and(status);
    }
    result
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let worker = match args.as_slice() {
        [] => false,
        [flag] if flag == "--worker" && env::var_os("LEO_GPU_LOCK_FD").is_some() => true,
        [flag, n] if flag == "--workers" && env::var_os("LEO_GPU_LOCK_FD").is_some() => {
            return run_workers(n.parse()?);
        }
        _ => anyhow::bail!("usage: warm-test-gpu [--workers N (under leo-check gpu-lock)]"),
    };
    let _gpu = leo_mlx::test::gpu_lock();
    if worker {
        ensure!(
            leo_lock::test_gpu::check_context_lock().is_some(),
            "missing GPU holder"
        );
        io::stdout().write_all(&[1])?;
        io::stdout().flush()?;
        io::stdin()
            .read_exact(&mut [0])
            .context("GPU warm-up coordinator exited")?;
    }
    warm_moe_nax()?;
    let weights = Weights::reduced()?;
    let mut model = weights.model(1)?;
    let mut base = model.new_cache();
    let prompt: Vec<_> = (1..=33).collect();
    let taps = model.prefill_taps(&prompt[..prompt.len() - 1], &mut base, &Identity::new(1, 2))?;

    // Like the single-Mac rank fixtures: whole vocabulary for the picks, rank one's weights.
    model.head_half =
        leo_model::load::head_half(&weights.get("language_model.head.weight")?, 0, 1)?;
    let comm = Identity::new(0, 1);
    // The one-stream probe also specializes its projections and grouped MoE on
    // the exact row count. Prime the narrow kernels and both sides of the tile
    // boundaries using the same small prefix, not a reference replay.
    {
        use leo_model::probe::verify::{Head, Kernels, MAX_ROWS, ROWS_MAX_ROWS, block};

        for kernels in [Kernels::Rows, Kernels::Tiles] {
            let wide = [9, 16, 17, MAX_ROWS]
                .into_iter()
                .filter(|&n| n <= kernels.max_rows());
            for n in (1..=ROWS_MAX_ROWS).chain(wide) {
                let out = block(
                    &model,
                    &mut base.clone(),
                    &comm,
                    &vec![1; n],
                    kernels,
                    Head::Greedy,
                )?;
                leo_mlx::eval(&out.iter().collect::<Vec<_>>())?;
            }
        }
    }
    let limits = Limits {
        max_emit: 16,
        stop: &|_| false,
    };
    {
        let mut draft = Draft::load_parts(
            &Weights::draft()?,
            &Config::from_dir(&leo_paths::test_draft())?,
            model.embed.clone(),
            model.head_half.clone(),
            1,
            2,
        )?;
        leo_model::fixtures::warm_moe(&model, &draft)?;
        // Specialize the ragged verification trunk for a three-stream batch (11 rows)
        // and its two-stream continuation (8 rows).
        let token = leo_mlx::Array::from_slice(&[1u32], &[1]);
        let mut caches = [base.clone(), base.clone(), base.clone()];
        let drafts = [4, 2, 2].map(|n| leo_mlx::Array::from_slice(&vec![2u32; n], &[n as i32]));
        for count in [3, 2] {
            let mut blocks = caches
                .iter_mut()
                .zip(&drafts)
                .take(count)
                .map(|(cache, drafts)| leo_model::dspark::verify::VerifyStream {
                    next_main: &token,
                    drafts,
                    biases: &[],
                    sampled: None,
                    cache,
                })
                .collect::<Vec<_>>();
            for (out, _) in model.verify_batch(&mut blocks, &comm)? {
                leo_mlx::eval(&[&out.packet])?;
            }
        }
        let mut batch = Vec::new();
        for sampling in requests() {
            let mut cache = base.clone();
            let cycle = Cycle::start(
                &model,
                &draft,
                &mut cache,
                &prompt,
                &taps,
                5,
                &[],
                sampling,
                &comm,
            )?;
            batch.push((cycle, cache));
        }
        let mut streams = batch
            .iter_mut()
            .map(|(cycle, cache)| CycleStream {
                cycle,
                cache,
                lim: &limits,
            })
            .collect::<Vec<_>>();
        // First emit the activation's picks, then verify and draft again as a batch.
        for _ in 0..2 {
            for output in Cycle::step_batch(&mut streams, &model, &draft, &comm)? {
                output?;
            }
        }
        // The server's load step, whose kernels its tests build. Last: once qualified, the wide verifies above would
        // take other kernels.
        model.qualify_tensor_unit(Some(&mut draft), &comm)?;
        leo_model::fixtures::attach_shortlist(&mut draft, &model.head_half, (0, 1))?;
        let one = Identity::new(0, 1);
        leo_model::served::build(
            &model,
            Some(&draft),
            one,
            &leo_model::fixtures::server_picks,
        )?;
    }
    leo_mlx::synchronize()
}
