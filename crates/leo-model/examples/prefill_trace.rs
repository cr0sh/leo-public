//! One-Mac prefill passes on the reduced model (real per-rank dims, 16 routed experts, random weights) with the
//! `Identity` collective: the whole pass with the MoE on its own path, skipped (zeros, no sum), or cut after its router
//! (`gate`) or its sort (`sort`), at each row count of one chunk. What the MoE half costs besides the routed experts'
//! weight stream, and how the pass splits into command buffers and host waits; the 384-expert kernels are
//! `leo-mlx`'s `moe_nax_bench`. Measurement only.
//!
//! `cargo run --release -p leo-model --example prefill_trace [-- --rows 128,256,512 --reps N --warm N]`
//!
//! Prints the p50 wall ms per pass and variant. With `LEO_TIMELINE=1` and `LEO_RUN_DIR` set (the native timeline,
//! which records every Metal command buffer's commit and GPU start and end), each timed pass's host interval is also
//! written to `$LEO_RUN_DIR/bench-marks.jsonl` (`{"label", "start_ns", "end_ns"}`, the timeline's clock), so a pass's
//! GPU-busy time and command buffers can be read off. Takes the GPU test lock.

use anyhow::Result;
use leo_model::probe::prefill::{Variant, run_prefill};
use leo_model::{Config, Model};
use leo_tp::Identity;
use leo_weights::FileWeights;

/// The reduced model's weights, its working set and the prefill's transients.
const PEAK_BYTES: u64 = 20_000_000_000;

fn main() -> Result<()> {
    let mut rows = vec![128usize, 256, 384, 512, 640, 1024];
    let (mut reps, mut warm) = (5usize, 2usize);
    let v: Vec<String> = std::env::args().skip(1).collect();
    for pair in v.chunks(2) {
        let val = pair.get(1).map(String::as_str).unwrap_or("");
        match pair[0].as_str() {
            "--rows" => rows = val.split(',').map(str::parse).collect::<Result<_, _>>()?,
            "--reps" => reps = val.parse()?,
            "--warm" => warm = val.parse()?,
            o => anyhow::bail!("unknown argument {o}"),
        }
    }
    let marking = std::env::var("LEO_TIMELINE").is_ok_and(|v| v == "1")
        && std::env::var_os("LEO_RUN_DIR").is_some();
    let _g = leo_mlx::test::gpu_lock_for(PEAK_BYTES);
    let dir = leo_paths::reduced_model();
    let cfg = Config::from_dir(&dir)?;
    let m = Model::load_rank(&FileWeights::open(&dir)?, &cfg, 1, 2)?;
    let comm = Identity::new(1, 2);
    let base = m.new_cache();
    let vocab = cfg.vocab() as u64;
    let mut marks = String::new();
    println!("| rows | variant | wall p50 ms | min | max |\n|---|---|---|---|---|");
    for &p in &rows {
        // splitmix64 ids, the same for every variant.
        let mut s = 0x0070_7265_6669_6c6cu64 ^ p as u64;
        let tokens: Vec<u32> = (0..p)
            .map(|_| {
                s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                ((z ^ (z >> 31)) % vocab) as u32
            })
            .collect();
        for variant in [Variant::Own, Variant::Skip, Variant::Gate, Variant::Sort] {
            for _ in 0..warm {
                run_prefill(&m, &tokens, &base, &comm, variant, false)?;
            }
            let mut t = Vec::with_capacity(reps);
            for _ in 0..reps {
                let n0 = leo_tp::engram::now_ns();
                t.push(run_prefill(&m, &tokens, &base, &comm, variant, false)?.wall_ms);
                let n1 = leo_tp::engram::now_ns();
                if marking {
                    marks.push_str(&format!(
                        "{}\n",
                        serde_json::json!({"label": format!("{p} {}", variant.name()), "start_ns": n0, "end_ns": n1})
                    ));
                }
            }
            t.sort_by(f64::total_cmp);
            println!(
                "| {p} | {} | {:.2} | {:.2} | {:.2} |",
                variant.name(),
                t[t.len() / 2],
                t[0],
                t[t.len() - 1]
            );
        }
    }
    if marking {
        let d = std::path::PathBuf::from(std::env::var_os("LEO_RUN_DIR").expect("LEO_RUN_DIR"));
        std::fs::write(d.join("bench-marks.jsonl"), marks)?;
    }
    Ok(())
}
