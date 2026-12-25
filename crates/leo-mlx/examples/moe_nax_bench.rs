//! One-Mac microbench of the routed MoE's sorted expert matmuls: MLX's `gather_qmm(sorted_indices = true)` against
//! leo_mlx::moe_nax at DeepSeek-V4.1's per-rank expert shapes (384 MXFP4 experts, hidden 5120, intermediate 1152),
//! with a byte comparison of every output against MLX's segmented sorted kernel ([`segmented`]: MLX itself takes
//! the per-route `gather_qmv` below 4 routes per expert, i.e. below 256 tokens at 384 experts).
//!
//! `cargo run --release -p leo-mlx --example moe_nax_bench [-- --reps N --sweep-reps N --quick | --real [--quick]]`
//!
//! `--real`: the served prefill's case instead: 64 to 1024 tokens on routes fitted to the distinct expert counts real
//! prompts reach (a Zipf-weighted model; the fit is printed) and 512 tokens of uniform routes, each kernel timed alone
//! with its GB/s over the distinct experts' bytes and its TFLOP/s on the routes' products, the grid's empty
//! threadgroups priced, and a plan sweep with every plan byte-checked. With `--quick` the sweep is skipped.
//!
//! `--roofline`: the ceilings the routed kernels are measured against, at the same per-rank shapes and a 512-token
//! chunk's 3072 routes: a streaming read, MLX's dense bf16 matmul and dense MXFP4 `quantized_matmul` (one expert's
//! weights, so they stay in cache), and the routed kernels on 3072 routes over 16 experts (full tiles, 150 MB of
//! weights: their compute-bound rate on the same products).
//!
//! With `LEO_TIMELINE=1` and `LEO_RUN_DIR` set (the native timeline, which records every Metal command buffer's GPU
//! start and end), each timed rep's host interval is also written to `$LEO_RUN_DIR/bench-marks.jsonl`
//! (`{"label", "start_ns", "end_ns"}`, the timeline's clock), so a rep's GPU time can be told from its wall time.
//!
//! Each rep builds a fresh lazy graph and evaluates it, so each side pays its own pre-pass (MLX's expert offsets, the
//! tile scan). Weights are random MXFP4 codes with e8m0 scales of 2^-9 .. 2^-4 (the checkpoint's range); routes are
//! 6 distinct experts per token, sorted by expert as the prefill sorts them. Takes the GPU test lock.

use std::time::Instant;

use anyhow::Result;
use half::bf16;
use leo_mlx::moe_nax::{MoeNax, Plan, Routing, Sched};
use leo_mlx::ops::{self, Quantized};
use leo_mlx::{Array, Dtype, eval};

const E: i32 = 384;
const HIDDEN: i32 = 5120;
const INTER: i32 = 1152;
const TOPK: usize = 6;
/// The most memory a run needs (`leo_mlx::test::gpu_lock_for`): the 384 experts' gate, up and down (3.6 GB), the
/// `--roofline` read's 2 GiB and its dense operands, the routes' rows and outputs, rounded up.
const PEAK_BYTES: u64 = 9_000_000_000;

/// splitmix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in (0, 1).
    fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// About normal (Irwin-Hall of four 16-bit uniforms), times `scale`.
    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<bf16> {
        (0..n)
            .map(|_| {
                let r = self.next();
                let s: u32 = (0..4).map(|i| ((r >> (16 * i)) & 0xffff) as u32).sum();
                let v = (s as f32 / 65535.0 - 2.0) * 1.732;
                bf16::from_f32(v * scale)
            })
            .collect()
    }
}

struct Weight {
    w: Array,
    s: Array,
}

impl Weight {
    /// Random MXFP4 experts `[E, n, k]`.
    fn new(rng: &mut Rng, n: i32, k: i32) -> Result<Weight> {
        let words = E as usize * n as usize * k as usize / 8;
        let w: Vec<u32> = (0..words).map(|_| rng.next() as u32).collect();
        let s: Vec<u8> = (0..words / 4)
            .map(|_| 118 + (rng.next() % 6) as u8)
            .collect();
        let w = Array::from_slice(&w, &[E, n, k / 8]);
        let s = Array::from_slice(&s, &[E, n, k / 32]);
        eval(&[&w, &s])?;
        Ok(Weight { w, s })
    }

    fn q(&self) -> Quantized<'_> {
        Quantized {
            w: &self.w,
            scales: &self.s,
            biases: None,
            group_size: 32,
            bits: 4,
            mode: "mxfp4",
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Dist {
    /// Token t takes experts 6t .. 6t + 5 (mod E): equal counts.
    Uniform,
    /// 6 distinct experts, iid uniform.
    Multinomial,
    /// 6 distinct experts by Gumbel top-k over the weights `a / E + (1 - a) * zipf(s)` of a fixed expert permutation
    /// (`zipf` normalized, exponent s).
    Zipf(f64, f64),
    /// Multinomial over 70% of the experts.
    Empty30,
    /// Multinomial over n of the experts.
    Pool(usize),
}

impl Dist {
    fn name(self) -> String {
        match self {
            Dist::Uniform => "uniform".into(),
            Dist::Multinomial => "multinomial".into(),
            Dist::Zipf(s, mix) => format!("zipf{s}+{mix}"),
            Dist::Empty30 => "30%empty".into(),
            Dist::Pool(n) => format!("pool{n}"),
        }
    }
}

/// Expert-sorted routes of `tokens` tokens: (ids u32 [R], route -> token map u32 [R], per-expert counts).
fn routes(dist: Dist, tokens: usize, rng: &mut Rng) -> (Array, Array, Vec<i32>) {
    let e = E as usize;
    let mut perm: Vec<usize> = (0..e).collect();
    for i in (1..e).rev() {
        perm.swap(i, rng.below(i + 1));
    }
    let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(tokens * TOPK);
    for t in 0..tokens {
        let chosen: Vec<usize> = match dist {
            Dist::Uniform => (0..TOPK).map(|j| (TOPK * t + j) % e).collect(),
            Dist::Multinomial | Dist::Empty30 | Dist::Pool(_) => {
                let pool = match dist {
                    Dist::Empty30 => e * 7 / 10,
                    Dist::Pool(n) => n,
                    _ => e,
                };
                let mut c = Vec::with_capacity(TOPK);
                while c.len() < TOPK {
                    let x = perm[rng.below(pool)];
                    if !c.contains(&x) {
                        c.push(x);
                    }
                }
                c
            }
            Dist::Zipf(s, mix) => {
                let norm: f64 = perm.iter().map(|&p| ((p + 1) as f64).powf(-s)).sum();
                let mut keys: Vec<(f64, usize)> = (0..e)
                    .map(|x| {
                        let z = ((perm[x] + 1) as f64).powf(-s) / norm;
                        let w = (mix / e as f64 + (1.0 - mix) * z).ln();
                        (w - (-rng.unit().ln()).ln(), x)
                    })
                    .collect();
                keys.sort_by(|a, b| b.0.total_cmp(&a.0));
                keys[..TOPK].iter().map(|k| k.1).collect()
            }
        };
        pairs.extend(chosen.into_iter().map(|x| (x as u32, t as u32)));
    }
    pairs.sort();
    let mut counts = vec![0i32; e];
    for p in &pairs {
        counts[p.0 as usize] += 1;
    }
    let r = pairs.len() as i32;
    let ids: Vec<u32> = pairs.iter().map(|p| p.0).collect();
    let map: Vec<u32> = pairs.iter().map(|p| p.1).collect();
    (
        Array::from_slice(&ids, &[r]),
        Array::from_slice(&map, &[r]),
        counts,
    )
}

thread_local! {
    /// The label of the reps [`time`] runs now, and the marks of the reps run so far (with the timeline on).
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
    static MARKS: std::cell::RefCell<Vec<(String, u64, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn marking() -> bool {
    std::env::var("LEO_TIMELINE").is_ok_and(|v| v == "1")
        && std::env::var_os("LEO_RUN_DIR").is_some()
}

/// Labels the reps of the following [`time`] calls.
fn label(s: impl Into<String>) {
    LABEL.with(|l| *l.borrow_mut() = s.into());
}

/// Writes the reps' marks to `$LEO_RUN_DIR/bench-marks.jsonl` (with the timeline on).
fn write_marks() -> Result<()> {
    if !marking() {
        return Ok(());
    }
    let dir = std::path::PathBuf::from(std::env::var_os("LEO_RUN_DIR").expect("LEO_RUN_DIR"));
    let text: String = MARKS.with(|m| {
        m.borrow()
            .iter()
            .map(|(l, a, b)| {
                format!(
                    "{}\n",
                    serde_json::json!({"label": l, "start_ns": a, "end_ns": b})
                )
            })
            .collect()
    });
    std::fs::write(dir.join("bench-marks.jsonl"), text)?;
    leo_mlx_sys::tp::ffi::timeline_flush();
    Ok(())
}

/// min, median, p90 in ms.
fn time(warm: usize, reps: usize, mut f: impl FnMut() -> Result<Vec<Array>>) -> Result<[f64; 3]> {
    for _ in 0..warm {
        let o = f()?;
        eval(&o.iter().collect::<Vec<_>>())?;
    }
    let mark = marking();
    let mut t = Vec::with_capacity(reps);
    for _ in 0..reps {
        let n0 = if mark {
            leo_mlx_sys::tp::ffi::timeline_now_ns()
        } else {
            0
        };
        let t0 = Instant::now();
        let o = f()?;
        eval(&o.iter().collect::<Vec<_>>())?;
        t.push(t0.elapsed().as_secs_f64() * 1e3);
        if mark {
            let n1 = leo_mlx_sys::tp::ffi::timeline_now_ns();
            let l = LABEL.with(|l| l.borrow().clone());
            MARKS.with(|m| m.borrow_mut().push((l, n0, n1)));
        }
    }
    t.sort_by(f64::total_cmp);
    Ok([t[0], t[reps / 2], t[(reps * 9 / 10).min(reps - 1)]])
}

/// Elements whose bytes differ.
fn diff(a: &Array, b: &Array) -> Result<i64> {
    let ne = ops::not_equal(&ops::view(a, Dtype::U16)?, &ops::view(b, Dtype::U16)?)?;
    // flattened: a sum over no axes reduces nothing
    let n = ops::sum(
        &ops::astype(&ops::reshape(&ne, &[-1])?, Dtype::I32)?,
        &[0],
        false,
    )?;
    Ok(n.to_vec::<i32>()?[0] as i64)
}

/// The byte reference: MLX's `gather_qmm(sorted_indices = true)` on its segmented sorted kernel, which MLX takes
/// only from 4 routes per expert (`B / E >= 4` in `GatherQMM::eval_gpu`; below, the per-route `gather_qmv`, which
/// sums in another order and is what the MLX timings run). Every expert gets 4 more routes (copies of route 0)
/// whose rows are dropped.
fn segmented(a: &Array, w: &Weight, counts: &[i32]) -> Result<Array> {
    let (mut src, mut ids, mut keep) = (Vec::new(), Vec::new(), Vec::new());
    let mut route = 0u32;
    for (e, &c) in counts.iter().enumerate() {
        for _ in 0..c {
            keep.push(src.len() as u32);
            src.push(route);
            ids.push(e as u32);
            route += 1;
        }
        src.extend([0; 4]);
        ids.extend([e as u32; 4]);
    }
    let n = src.len() as i32;
    let padded = ops::take(a, &Array::from_slice(&src, &[n]), 0)?;
    let ids = Array::from_slice(&ids, &[n]);
    let out = ops::gather_qmm(&padded, &w.q(), None, Some(&ids), true, true)?;
    ops::take(&out, &Array::from_slice(&keep, &[keep.len() as i32]), 0)
}

fn all_plans() -> Vec<Plan> {
    let mut v = Vec::new();
    for gx in [0, 32] {
        for (sched, bk) in [(Sched::Seg, 64), (Sched::Seg, 128), (Sched::Db, 64)] {
            for bm in [64, 96, 128] {
                for pad in [0, 8192] {
                    v.push(Plan {
                        sched,
                        bm,
                        bk,
                        gx,
                        pad,
                    });
                }
            }
        }
    }
    v
}

fn padded(counts: &[i32], bm: i32) -> i64 {
    counts
        .iter()
        .map(|&c| ((c + bm - 1) / bm * bm) as i64)
        .sum()
}

struct Args {
    warm: usize,
    reps: usize,
    sweep_reps: usize,
    quick: bool,
    real: bool,
    roofline: bool,
}

fn args() -> Args {
    let mut a = Args {
        warm: 5,
        reps: 30,
        sweep_reps: 10,
        quick: false,
        real: false,
        roofline: false,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let num = |j: usize| -> usize {
            v.get(j)
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(|| panic!("{}: needs a number", v[i]))
        };
        match v[i].as_str() {
            "--reps" => a.reps = num(i + 1),
            "--sweep-reps" => a.sweep_reps = num(i + 1),
            "--warm" => a.warm = num(i + 1),
            "--real" => {
                a.real = true;
                i += 1;
                continue;
            }
            "--roofline" => {
                a.roofline = true;
                i += 1;
                continue;
            }
            "--quick" => {
                a.quick = true;
                i += 1;
                continue;
            }
            o => panic!("unknown argument {o}"),
        }
        i += 2;
    }
    a
}

fn main() -> Result<()> {
    let a = args();
    let _g = leo_mlx::test::gpu_lock_for(PEAK_BYTES);
    let stamp = std::process::Command::new("date")
        .args(["-u", "+%Y%m%dT%H%M%SZ"])
        .output()?;
    println!(
        "# moe_nax_bench {} warm {} reps {} sweep-reps {}",
        String::from_utf8_lossy(&stamp.stdout).trim(),
        a.warm,
        a.reps,
        a.sweep_reps
    );
    let mut rng = Rng(0x4c48_6d6f_655f_6e61);
    let t0 = Instant::now();
    let w1 = Weight::new(&mut rng, INTER, HIDDEN)?;
    let w3 = Weight::new(&mut rng, INTER, HIDDEN)?;
    let w2 = Weight::new(&mut rng, HIDDEN, INTER)?;
    println!("# weights built in {:.1} s", t0.elapsed().as_secs_f64());
    let nax = MoeNax::new()?;
    if a.real || a.roofline {
        let r = if a.real {
            real_like(&a, &mut rng, &nax, [&w1, &w3, &w2])
        } else {
            roofline(&a, &mut rng, &nax, [&w1, &w3, &w2])
        };
        write_marks()?;
        return r;
    }

    let mut cases: Vec<(usize, Dist)> = vec![
        (4096, Dist::Uniform),
        (4096, Dist::Multinomial),
        (4096, Dist::Zipf(0.6, 0.0)),
        (4096, Dist::Zipf(1.0, 0.0)),
        (4096, Dist::Empty30),
        (4095, Dist::Uniform),
        (4095, Dist::Multinomial),
        (2048, Dist::Multinomial),
        (2048, Dist::Zipf(1.0, 0.0)),
        (2047, Dist::Multinomial),
        (512, Dist::Multinomial),
        (171, Dist::Multinomial),
        (128, Dist::Multinomial),
        (64, Dist::Multinomial),
        (32, Dist::Multinomial),
    ];
    if a.quick {
        cases.truncate(2);
    }
    let plans = all_plans();
    let mut summary = Vec::new();
    for (tokens, dist) in cases {
        let (ids, map, counts) = routes(dist, tokens, &mut rng);
        let r = ids.shape()[0];
        let x = Array::from_slice(
            &rng.bf16s(tokens * HIDDEN as usize, 1.0),
            &[tokens as i32, 1, HIDDEN],
        );
        let y = Array::from_slice(&rng.bf16s((r * INTER) as usize, 1.0), &[r, 1, INTER]);
        eval(&[&ids, &map, &x, &y])?;
        let gq = |a: &Array, w: &Weight| ops::gather_qmm(a, &w.q(), None, Some(&ids), true, true);
        let rows = ops::take(&x, &map, 0)?;
        let (g_ref, u_ref, d_ref) = (
            segmented(&rows, &w1, &counts)?,
            segmented(&rows, &w3, &counts)?,
            segmented(&y, &w2, &counts)?,
        );
        let (g_stock, d_stock) = (gq(&rows, &w1)?, gq(&y, &w2)?);
        eval(&[&rows, &g_ref, &u_ref, &d_ref, &g_stock, &d_stock])?;
        let nonempty = counts.iter().filter(|&&c| c > 0).count();
        let stock_bad = [diff(&g_stock, &g_ref)?, diff(&d_stock, &d_ref)?];
        let max = counts.iter().max().copied().unwrap_or(0);
        println!(
            "\n## {tokens} tokens, {} : R {r}, {nonempty} experts used, mean {:.1} max {max} routes/expert",
            dist.name(),
            r as f64 / nonempty as f64
        );
        if r / E < 4 {
            println!(
                "MLX takes gather_qmv here (R / E < 4): gate {} down {} elements differ from its segmented kernel",
                stock_bad[0], stock_bad[1]
            );
        }
        let fl_gu = 2.0 * 2.0 * r as f64 * HIDDEN as f64 * INTER as f64;
        let fl_d = 2.0 * r as f64 * HIDDEN as f64 * INTER as f64;
        let tf = |fl: f64, ms: f64| fl / (ms * 1e-3) / 1e12;

        let mlx_gu = time(a.warm, a.reps, || {
            Ok(vec![gq(&rows, &w1)?, gq(&rows, &w3)?])
        })?;
        let mlx_take_gu = time(a.warm, a.reps, || {
            let rows = ops::take(&x, &map, 0)?;
            Ok(vec![gq(&rows, &w1)?, gq(&rows, &w3)?])
        })?;
        let mlx_d = time(a.warm, a.reps, || Ok(vec![gq(&y, &w2)?]))?;
        let mlx_chain = time(a.warm, a.reps, || {
            let rows = ops::take(&x, &map, 0)?;
            Ok(vec![gq(&rows, &w1)?, gq(&rows, &w3)?, gq(&y, &w2)?])
        })?;
        println!(
            "MLX  gate+up {:7.3} ms ({:5.1} TF)  take+gate+up {:7.3}  down {:7.3} ms ({:5.1} TF)  chain {:7.3} ms  [min/p90 chain {:.3}/{:.3}]",
            mlx_gu[1],
            tf(fl_gu, mlx_gu[1]),
            mlx_take_gu[1],
            mlx_d[1],
            tf(fl_d, mlx_d[1]),
            mlx_chain[1],
            mlx_chain[0],
            mlx_chain[2]
        );

        // Sweep: every plan, gate+up (with its tile scan) and down (on a prepared routing), checked byte for byte.
        let mut best_gu = (f64::MAX, plans[0]);
        let mut best_d = (f64::MAX, plans[0]);
        let mut mism = 0i64;
        for &p in &plans {
            let rt = nax.routing(&ids, E, p)?;
            let (g, u) = nax.gate_up(&rt, &x, &map, &w1.q(), &w3.q())?;
            let d = nax.down(&rt, &y, &w2.q())?;
            let bad = [diff(&g, &g_ref)?, diff(&u, &u_ref)?, diff(&d, &d_ref)?];
            if bad.iter().any(|&b| b != 0) {
                println!(
                    "!!! MISMATCH {}: gate {} up {} down {} elements differ from MLX",
                    p.describe(),
                    bad[0],
                    bad[1],
                    bad[2]
                );
                mism += 1;
            }
            let gu = time(2, a.sweep_reps, || {
                let rt = nax.routing(&ids, E, p)?;
                let (g, u) = nax.gate_up(&rt, &x, &map, &w1.q(), &w3.q())?;
                Ok(vec![g, u])
            })?;
            let dd = time(2, a.sweep_reps, || Ok(vec![nax.down(&rt, &y, &w2.q())?]))?;
            println!(
                "  {:30} gate+up {:7.3} ms ({:5.1} TF, x{:.3} vs MLX take+gate+up)  down {:7.3} ms ({:5.1} TF, x{:.3})  pad {:.1}%",
                p.describe(),
                gu[1],
                tf(fl_gu, gu[1]),
                mlx_take_gu[1] / gu[1],
                dd[1],
                tf(fl_d, dd[1]),
                mlx_d[1] / dd[1],
                100.0 * (padded(&counts, p.bm) - r as i64) as f64 / r as f64
            );
            if gu[1] < best_gu.0 {
                best_gu = (gu[1], p);
            }
            if dd[1] < best_d.0 {
                best_d = (dd[1], p);
            }
        }
        // The full chain at the picked plan and at the sweep's best plans, with full reps.
        let picked = Plan::pick(r, E, HIDDEN, 2 * INTER);
        let chain = |pg: Plan, pd: Plan| -> Result<[f64; 3]> {
            time(a.warm, a.reps, || {
                let rt = nax.routing(&ids, E, pg)?;
                let (g, u) = nax.gate_up(&rt, &x, &map, &w1.q(), &w3.q())?;
                let rd = if pd == pg {
                    None
                } else {
                    Some(nax.routing(&ids, E, pd)?)
                };
                let d = nax.down(rd.as_ref().unwrap_or(&rt), &y, &w2.q())?;
                Ok(vec![g, u, d])
            })
        };
        let c_pick = chain(picked, picked)?;
        let c_best = chain(best_gu.1, best_d.1)?;
        let gu_pick = time(a.warm, a.reps, || {
            let rt: Routing = nax.routing(&ids, E, picked)?;
            let (g, u) = nax.gate_up(&rt, &x, &map, &w1.q(), &w3.q())?;
            Ok(vec![g, u])
        })?;
        let rt = nax.routing(&ids, E, picked)?;
        let d_pick = time(a.warm, a.reps, || Ok(vec![nax.down(&rt, &y, &w2.q())?]))?;
        println!(
            "NAX picked {}: gate+up {:7.3} ms (x{:.3} vs MLX gate+up kernels, x{:.3} vs take+gate+up)  down {:7.3} ms (x{:.3})  chain {:7.3} ms (x{:.3}) [min/p90 {:.3}/{:.3}]",
            picked.describe(),
            gu_pick[1],
            mlx_gu[1] / gu_pick[1],
            mlx_take_gu[1] / gu_pick[1],
            d_pick[1],
            mlx_d[1] / d_pick[1],
            c_pick[1],
            mlx_chain[1] / c_pick[1],
            c_pick[0],
            c_pick[2]
        );
        println!(
            "NAX best gate+up {} / down {}: chain {:7.3} ms (x{:.3})",
            best_gu.1.describe(),
            best_d.1.describe(),
            c_best[1],
            mlx_chain[1] / c_best[1]
        );
        summary.push(format!(
            "| {tokens} | {} | {r} | {:.3} | {:.3} | {:.3} | {:.3} | {} {:.3} | {} {:.3} | {:.3} | {:.3} | x{:.3} | {:.3} | x{:.3} | {} |",
            dist.name(),
            mlx_gu[1],
            mlx_take_gu[1],
            mlx_d[1],
            mlx_chain[1],
            best_gu.1.describe(),
            best_gu.0,
            best_d.1.describe(),
            best_d.0,
            gu_pick[1],
            d_pick[1],
            mlx_chain[1] / c_pick[1],
            c_best[1],
            mlx_chain[1] / c_best[1],
            if mism == 0 { "yes".into() } else { format!("NO ({mism} plans)") }
        ));
    }
    println!(
        "\n| tokens | routing | R | MLX g+u | MLX take+g+u | MLX down | MLX chain | best NAX g+u | best NAX down | picked g+u | picked down | picked chain speedup | best chain | best chain speedup | bytes equal |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    for s in summary {
        println!("{s}");
    }
    Ok(())
}

/// Distinct experts per layer of real GSM8K prompts at 64, 256, 512 and 640 tokens (the probe's route counts).
const REAL_DISTINCT: [(usize, f64); 4] = [(64, 105.0), (256, 169.0), (512, 213.0), (640, 224.0)];

fn distinct(counts: &[i32]) -> usize {
    counts.iter().filter(|&&c| c > 0).count()
}

/// The (exponent, uniform share) of `Dist::Zipf` whose routes touch about [`REAL_DISTINCT`]'s counts at every token
/// count (least squares over a grid, the mean of two draws each).
fn fit_zipf(rng: &mut Rng) -> (f64, f64) {
    let mut best = (f64::MAX, 0.0, 0.0);
    for si in 0..18 {
        let s = 0.3 + 0.1 * si as f64;
        for mix in [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6] {
            let err: f64 = REAL_DISTINCT
                .iter()
                .map(|&(tokens, target)| {
                    let mean = (0..2)
                        .map(|_| distinct(&routes(Dist::Zipf(s, mix), tokens, rng).2) as f64)
                        .sum::<f64>()
                        / 2.0;
                    (mean - target).powi(2)
                })
                .sum();
            if err < best.0 {
                best = (err, s, mix);
            }
        }
    }
    println!(
        "# real-like routes: zipf exponent {:.1}, uniform share {} (rms error {:.1} experts)",
        best.1,
        best.2,
        (best.0 / 4.0).sqrt()
    );
    (best.1, best.2)
}

/// Plans of the `--real` sweep: tile heights 64 to 128 on each schedule, grid layouts and threadgroup padding.
fn real_plans() -> Vec<Plan> {
    let mut v = Vec::new();
    for (sched, bk, bms) in [
        (Sched::Db, 64, &[64, 96][..]),
        (Sched::Seg, 64, &[64][..]),
        (Sched::Seg, 128, &[64, 128][..]),
    ] {
        for &bm in bms {
            for gx in [0, 8, 32, 64] {
                for pad in [0, 8192] {
                    v.push(Plan {
                        sched,
                        bm,
                        bk,
                        gx,
                        pad,
                    });
                }
            }
        }
    }
    v
}

/// Gate+up and down on a prepared routing, ms (median); `tag` labels their reps.
#[allow(clippy::too_many_arguments)]
fn kernels_ms(
    nax: &MoeNax,
    rt: &Routing,
    x: &Array,
    map: &Array,
    y: &Array,
    w: [&Weight; 3],
    a: &Args,
    tag: &str,
) -> Result<(f64, f64)> {
    label(format!("{tag} gate_up"));
    let gu = time(a.warm, a.sweep_reps, || {
        let (g, u) = nax.gate_up(rt, x, map, &w[0].q(), &w[1].q())?;
        Ok(vec![g, u])
    })?;
    label(format!("{tag} down"));
    let d = time(a.warm, a.sweep_reps, || {
        Ok(vec![nax.down(rt, y, &w[2].q())?])
    })?;
    label("");
    Ok((gu[1], d[1]))
}

fn real_like(a: &Args, rng: &mut Rng, nax: &MoeNax, w: [&Weight; 3]) -> Result<()> {
    let plans = real_plans();
    let expert_gu =
        2.0 * (INTER as f64 * HIDDEN as f64 / 2.0 + INTER as f64 * HIDDEN as f64 / 32.0);
    let expert_d = HIDDEN as f64 * INTER as f64 / 2.0 + HIDDEN as f64 * INTER as f64 / 32.0;
    let (s, mix) = fit_zipf(rng);
    // Real-like routes from 64 to 1024 tokens (the fit's targets where measured), then 512 tokens of iid uniform
    // routes, the case the earlier sweeps ran.
    let cases = [64, 128, 256, 384, 512, 640, 1024]
        .map(|t| {
            let target = REAL_DISTINCT.iter().find(|r| r.0 == t).map_or(0.0, |r| r.1);
            (t, target, Dist::Zipf(s, mix))
        })
        .into_iter()
        .chain([(512, 0.0, Dist::Multinomial)]);
    for (tokens, target, dist) in cases {
        let (ids, map, counts) = routes(dist, tokens, rng);
        let r = ids.shape()[0];
        let n_dist = distinct(&counts);
        let x = Array::from_slice(
            &rng.bf16s(tokens * HIDDEN as usize, 1.0),
            &[tokens as i32, 1, HIDDEN],
        );
        let y = Array::from_slice(&rng.bf16s((r * INTER) as usize, 1.0), &[r, 1, INTER]);
        eval(&[&ids, &map, &x, &y])?;
        let rows = ops::take(&x, &map, 0)?;
        let (g_ref, u_ref, d_ref) = (
            segmented(&rows, w[0], &counts)?,
            segmented(&rows, w[1], &counts)?,
            segmented(&y, w[2], &counts)?,
        );
        eval(&[&g_ref, &u_ref, &d_ref])?;
        let max = counts.iter().max().copied().unwrap_or(0);
        println!(
            "\n## {tokens} tokens, {}: R {r}, {n_dist} experts used (target {target}), mean {:.1} max {max} routes/expert",
            dist.name(),
            r as f64 / n_dist as f64
        );
        let gbs = |bytes: f64, ms: f64| bytes * n_dist as f64 / (ms * 1e-3) / 1e9;
        let fl_gu = 2.0 * 2.0 * r as f64 * HIDDEN as f64 * INTER as f64;
        let fl_d = 2.0 * r as f64 * HIDDEN as f64 * INTER as f64;
        let tf = |fl: f64, ms: f64| fl / (ms * 1e-3) / 1e12;
        let tag = format!("{tokens} {}", dist.name());
        let picked = Plan::pick(r, E, HIDDEN, 2 * INTER);
        // The picked plan: each kernel alone.
        label(format!("{tag} scan"));
        let scan = time(a.warm, a.reps, || {
            let rt = nax.routing(&ids, E, picked)?;
            Ok(rt.outputs().to_vec())
        })?;
        let rt = nax.routing(&ids, E, picked)?;
        let (gu, d) = kernels_ms(nax, &rt, &x, &map, &y, w, a, &tag)?;
        let rt_exact = rt.trimmed()?;
        let (gu_t, d_t) = kernels_ms(nax, &rt_exact, &x, &map, &y, w, a, &format!("{tag} exact"))?;
        println!(
            "picked {}: scan {:.3} ms  gate+up {:.3} ms ({:.0} GB/s, {:.1} TF/s)  down {:.3} ms ({:.0} GB/s, {:.1} TF/s)  routed {:.3} ms",
            picked.describe(),
            scan[1],
            gu,
            gbs(expert_gu, gu),
            tf(fl_gu, gu),
            d,
            gbs(expert_d, d),
            tf(fl_d, d),
            scan[1] + gu + d
        );
        println!(
            "  exact grid ({} of {} tiles): gate+up {:.3} ms  down {:.3} ms  (empty threadgroups cost {:.3} ms)",
            rt_exact.tile_bound(),
            rt.tile_bound(),
            gu_t,
            d_t,
            gu + d - gu_t - d_t
        );
        if a.quick {
            continue;
        }
        // The sweep, each plan byte-checked.
        let mut best = (f64::MAX, plans[0], 0.0, 0.0);
        let mut mism = 0;
        for &p in &plans {
            let rt = nax.routing(&ids, E, p)?;
            let (g, u) = nax.gate_up(&rt, &x, &map, &w[0].q(), &w[1].q())?;
            let dd = nax.down(&rt, &y, &w[2].q())?;
            let bad = [diff(&g, &g_ref)?, diff(&u, &u_ref)?, diff(&dd, &d_ref)?];
            if bad.iter().any(|&b| b != 0) {
                println!("!!! MISMATCH {}: {bad:?}", p.describe());
                mism += 1;
            }
            let sc = time(2, a.sweep_reps, || {
                Ok(nax.routing(&ids, E, p)?.outputs().to_vec())
            })?;
            let rt = nax.routing(&ids, E, p)?;
            let (gu, d) = kernels_ms(nax, &rt, &x, &map, &y, w, a, "sweep")?;
            let tot = sc[1] + gu + d;
            println!(
                "  {:30} scan {:.3} gate+up {:7.3} ({:4.0} GB/s) down {:7.3} ({:4.0} GB/s) routed {:7.3} ms",
                p.describe(),
                sc[1],
                gu,
                gbs(expert_gu, gu),
                d,
                gbs(expert_d, d),
                tot
            );
            if tot < best.0 {
                best = (tot, p, gu, d);
            }
        }
        println!(
            "best {}: routed {:.3} ms vs picked {:.3} ms ({:+.1} %); {}",
            best.1.describe(),
            best.0,
            scan[1] + gu + d,
            100.0 * (best.0 / (scan[1] + gu + d) - 1.0),
            if mism == 0 {
                "all plans byte-equal".into()
            } else {
                format!("{mism} plans MISMATCH")
            }
        );
    }
    Ok(())
}

/// One expert of `w` as a dense MXFP4 matrix: (packed words [n, k / 8], scales [n, k / 32]).
fn expert0(w: &Weight) -> Result<(Array, Array)> {
    let one = |a: &Array| -> Result<Array> {
        let s = a.shape();
        ops::contiguous(&ops::reshape(
            &ops::slice(a, &[0, 0, 0], &[1, s[1], s[2]], &[1, 1, 1])?,
            &[s[1], s[2]],
        )?)
    };
    let (q, s) = (one(&w.w)?, one(&w.s)?);
    eval(&[&q, &s])?;
    Ok((q, s))
}

/// `--roofline`: the ceilings at a 512-token chunk's 3072 routes (see the module doc).
fn roofline(a: &Args, rng: &mut Rng, nax: &MoeNax, w: [&Weight; 3]) -> Result<()> {
    const TOKENS: usize = 512;
    let r = (TOKENS * TOPK) as i32;
    let tf = |fl: f64, ms: f64| fl / (ms * 1e-3) / 1e12;
    let (fl_gu, fl_d) = (
        2.0 * 2.0 * f64::from(r) * f64::from(HIDDEN) * f64::from(INTER),
        2.0 * f64::from(r) * f64::from(HIDDEN) * f64::from(INTER),
    );

    // A streaming read: 2 GiB of f32 summed. The input is computed (0, 1, 2, ...), so it is a materialized buffer
    // (a broadcast constant would be summed without reading 2 GiB); the sum is checked against n (n - 1) / 2.
    {
        let n = 1i32 << 29;
        let big = ops::arange(0.0, f64::from(n), 1.0, Dtype::F32)?;
        eval(&[&big])?;
        let total = ops::sum(&big, &[0], false)?;
        let got = f64::from(total.to_vec::<f32>()?[0]);
        let want = f64::from(n) * (f64::from(n) - 1.0) / 2.0;
        anyhow::ensure!(
            (got / want - 1.0).abs() < 1e-2,
            "read check: sum {got:e}, expected {want:e}"
        );
        label("read 2GiB");
        let t = time(a.warm, a.reps, || Ok(vec![ops::sum(&big, &[0], false)?]))?;
        let gb = 4.0 * f64::from(n) / 1e9;
        println!(
            "read: 2 GiB f32 sum min {:.3} ms ({:.0} GB/s), median {:.3} ms ({:.0} GB/s) [sum {got:e}, expected {want:e}]",
            t[0],
            gb / (t[0] * 1e-3),
            t[1],
            gb / (t[1] * 1e-3)
        );
    }

    // MLX's dense products at the routed shapes: bf16 x bf16, and bf16 x one expert's MXFP4 weights.
    let xa = Array::from_slice(&rng.bf16s(r as usize * HIDDEN as usize, 1.0), &[r, HIDDEN]);
    let ya = Array::from_slice(&rng.bf16s(r as usize * INTER as usize, 1.0), &[r, INTER]);
    let wgu = Array::from_slice(
        &rng.bf16s(HIDDEN as usize * 2 * INTER as usize, 0.02),
        &[HIDDEN, 2 * INTER],
    );
    let wd = Array::from_slice(
        &rng.bf16s(INTER as usize * HIDDEN as usize, 0.02),
        &[INTER, HIDDEN],
    );
    eval(&[&xa, &ya, &wgu, &wd])?;
    label("dense bf16 gate_up");
    let bgu = time(a.warm, a.reps, || Ok(vec![ops::matmul(&xa, &wgu)?]))?;
    label("dense bf16 down");
    let bd = time(a.warm, a.reps, || Ok(vec![ops::matmul(&ya, &wd)?]))?;
    println!(
        "dense bf16 matmul [{r}, {HIDDEN}] x [{HIDDEN}, {}]: {:.3} ms ({:.1} TF/s); [{r}, {INTER}] x [{INTER}, {HIDDEN}]: {:.3} ms ({:.1} TF/s)",
        2 * INTER,
        bgu[1],
        tf(fl_gu, bgu[1]),
        bd[1],
        tf(fl_d, bd[1])
    );
    let (q1, s1) = expert0(w[0])?;
    let (q2, s2) = expert0(w[2])?;
    let qm = |x: &Array, q: &Array, s: &Array| {
        ops::quantized_matmul(
            x,
            &Quantized {
                w: q,
                scales: s,
                biases: None,
                group_size: 32,
                bits: 4,
                mode: "mxfp4",
            },
            true,
        )
    };
    label("dense mxfp4 gate");
    let qg = time(a.warm, a.reps, || Ok(vec![qm(&xa, &q1, &s1)?]))?;
    label("dense mxfp4 down");
    let qd = time(a.warm, a.reps, || Ok(vec![qm(&ya, &q2, &s2)?]))?;
    println!(
        "dense mxfp4 quantized_matmul, one expert: [{r}, {HIDDEN}] x [{INTER}, {HIDDEN}]^T {:.3} ms ({:.1} TF/s); [{r}, {INTER}] x [{HIDDEN}, {INTER}]^T {:.3} ms ({:.1} TF/s)",
        qg[1],
        tf(fl_gu / 2.0, qg[1]),
        qd[1],
        tf(fl_d, qd[1])
    );

    // The routed kernels on the same 3072 routes over 16 experts (192 routes each): full tiles, weights mostly in
    // cache. The picked plan, then the plan a real 512-token chunk picks (64-row db tiles).
    let (ids, map, counts) = routes(Dist::Pool(16), TOKENS, rng);
    let x = Array::from_slice(
        &rng.bf16s(TOKENS * HIDDEN as usize, 1.0),
        &[TOKENS as i32, 1, HIDDEN],
    );
    let y = Array::from_slice(&rng.bf16s(r as usize * INTER as usize, 1.0), &[r, 1, INTER]);
    eval(&[&ids, &map, &x, &y])?;
    let rows = ops::take(&x, &map, 0)?;
    let (g_ref, d_ref) = (
        segmented(&rows, w[0], &counts)?,
        segmented(&y, w[2], &counts)?,
    );
    eval(&[&g_ref, &d_ref])?;
    for plan in [
        Plan::pick(r, E, HIDDEN, 2 * INTER),
        Plan {
            sched: Sched::Seg,
            bm: 128,
            bk: 128,
            gx: 32,
            pad: 8192,
        },
    ] {
        let rt = nax.routing(&ids, E, plan)?;
        let (g, _) = nax.gate_up(&rt, &x, &map, &w[0].q(), &w[1].q())?;
        let d = nax.down(&rt, &y, &w[2].q())?;
        let bad = [diff(&g, &g_ref)?, diff(&d, &d_ref)?];
        let tag = format!("hot16 {}", plan.describe());
        let (gu, dd) = kernels_ms(nax, &rt, &x, &map, &y, w, a, &tag)?;
        println!(
            "routed kernels, 3072 routes on 16 experts, {} ({} tiles): gate+up {:.3} ms ({:.1} TF/s)  down {:.3} ms ({:.1} TF/s)  [gate/down elements differing from MLX: {bad:?}]",
            plan.describe(),
            rt.trimmed()?.tile_bound(),
            gu,
            tf(fl_gu, gu),
            dd,
            tf(fl_d, dd)
        );
    }
    Ok(())
}
