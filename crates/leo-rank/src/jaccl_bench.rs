//! `leo-rank jaccl-bench`: the JACCL collectives alone at the prefill's and the logits' sizes, on the RDMA devices of the
//! launch (`leoctl run [--rdma-dev a[,b]] -- jaccl-bench`; with two devices JACCL stripes from [`ROW_BYTES`] across both
//! links; with one, every size takes the path a smaller message takes with two).
//!
//! all_sum of bf16 buffers of [`SUM_BYTES`] (a bf16 [L, 5120] is L × 10 KiB) and all_gather of [`GATHER_BYTES`] per
//! rank, each op evaluated on its own: `--warmup` untimed, then `--reps` timed evaluations. Every result (warm-ups
//! included) is compared bit for bit with the exact answer: the partials are integer-valued bf16 (0 ... 63, a
//! hash of rank and index, so a misplaced chunk shows), whose sums bf16 holds exactly. Both ranks check, so both
//! hold the same bits; the counts of wrong results are gathered and rank 0 reports them.
//!
//! `--with-tp` then starts the TpAllSum transport ([`Tp::init`]: on each of the launch's devices one more QP for
//! TpAllSum and one for its keep-alive, next to JACCL's), which probes the QP budget; a failed init is printed as
//! `TP INIT FAILED: ...`, naming the devices. It times TpAllSum and JACCL all_sum side by side on bf16 [R, 5120], R in
//! [`TP_ROWS`] (from `leo_tp::dense_min()` rows TpAllSum is dense and split across the links), each
//! evaluated on its own, then (`tp_chain`) [`CHAIN`] TpAllSums of R messages evaluated as one graph, each the
//! input of the next (times one half: the chain's value stays the first sum's), as a verify block runs them; its time
//! over [`CHAIN`] is the in-graph cost of one sum.
//!
//! Each rank prints one JSON line per row (`"event":"jaccl_bench"`); rank 0 prints the table too. GB/s is the
//! buffer's bytes (all_gather: one rank's) over the p50 time. After the TpAllSum rows each rank prints the transport's
//! stats as one line (`"event":"tp_stats"`: counters, and per link the proxy post and send-CQE latency histograms).
//! Exits 1 when any result was wrong.

use std::time::Instant;

use crate::env::RankEnv;
use anyhow::{Context, Result, bail};
use clap::Args as ClapArgs;
use half::bf16;
use leo_mlx::{Array, ops};
use leo_mlx_sys::tp as tp_ffi;
use leo_tp::{Collective, Tp, TpConfig};
use serde_json::json;

const KIB: usize = 1024;
const MIB: usize = 1024 * KIB;
/// One row of a rank's half of the logits, 64,640 f32: the smallest message JACCL stripes
/// (leo-mlx-sys/mlx-patches/0006-jaccl-two-wire-logits.patch).
const ROW_BYTES: usize = 64_640 * 4;
/// all_sum buffer sizes. The sums of a prefill slice of 26 to 51 rows (10 KiB each) lie between [`ROW_BYTES`] and
/// 512 KiB, from which unpatched MLX stripes.
const SUM_BYTES: [usize; 11] = [
    10 * KIB,
    64 * KIB,
    256 * KIB,
    26 * 10 * KIB,
    40 * 10 * KIB,
    51 * 10 * KIB,
    512 * KIB,
    640 * KIB,
    5 * MIB,
    10 * MIB,
    20 * MIB,
];
/// all_gather sizes per rank: one and two rows of logits, and 128, 192 and 255 rows of a split index selection.
const GATHER_BYTES: [usize; 7] = [
    ROW_BYTES,
    256 * KIB,
    384 * KIB,
    2 * ROW_BYTES,
    510 * KIB,
    MIB,
    4 * MIB,
];
/// The model's hidden size: TpAllSum's message is one bf16 row of it.
const DIM: usize = 5120;
/// `--with-tp`: rows of the TpAllSum (and JACCL) sums, 1 ... 32 messages (a verify block's rows), dense enough at the
/// small end to place the crossover between the LL and dense paths.
const TP_ROWS: [usize; 12] = [1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 30, 32];
/// `--with-tp`: TpAllSums per chain, as many as a verify block has of R messages (40 layers x attention and FFN,
/// 2 Engram layers).
const CHAIN: usize = 82;

#[derive(ClapArgs)]
pub struct Args {
    /// Timed evaluations per row.
    #[arg(long, default_value_t = 50)]
    reps: usize,
    /// Untimed evaluations before them.
    #[arg(long, default_value_t = 5)]
    warmup: usize,
    /// After the JACCL rows, start TpAllSum and time it against JACCL at KB sizes.
    #[arg(long)]
    with_tp: bool,
    /// Only the two-rank Engram exchange, on time and with rank 1 delayed by 10 or 100 ms.
    #[arg(long, conflicts_with = "with_tp")]
    engram: bool,
}

/// Rank `rank`'s element `i`: an integer 0 ... 63 (sums of up to 4 ranks stay exact in bf16).
fn value(rank: usize, i: usize) -> f32 {
    let mut x = (i as u64) << 8 | rank as u64;
    x = (x ^ (x >> 31)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 29;
    (x % 64) as f32
}

fn partial(rank: usize, n: usize) -> Vec<bf16> {
    (0..n).map(|i| bf16::from_f32(value(rank, i))).collect()
}

/// The exact sum over `size` ranks.
fn sum_bits(size: usize, n: usize) -> Vec<u16> {
    (0..n)
        .map(|i| bf16::from_f32((0..size).map(|r| value(r, i)).sum()).to_bits())
        .collect()
}

/// Every rank's partial, in rank order.
fn gather_bits(size: usize, n: usize) -> Vec<u16> {
    (0..size)
        .flat_map(|r| partial(r, n))
        .map(bf16::to_bits)
        .collect()
}

/// Each of these bf16 values halved (exact for the sums of the partials).
fn half_bits(bits: &[u16]) -> Vec<u16> {
    bits.iter()
        .map(|&b| bf16::from_f32(bf16::from_bits(b).to_f32() / 2.0).to_bits())
        .collect()
}

/// One table row.
struct Row {
    op: &'static str,
    bytes: usize,
    shape: Vec<i32>,
    /// Timed evaluations, µs.
    us: Vec<f64>,
    wrong: usize,
}

fn percentile(samples: &[f64], p: f64) -> f64 {
    let mut a = samples.to_vec();
    a.sort_by(f64::total_cmp);
    a[((p / 100.0) * (a.len() - 1) as f64).round() as usize]
}

impl Row {
    /// Nearest-rank percentile of the timed evaluations.
    fn pct(&self, p: f64) -> f64 {
        percentile(&self.us, p)
    }

    fn gbps(&self) -> f64 {
        self.bytes as f64 / (self.pct(50.0) * 1e-6) / 1e9
    }
}

/// Evaluates `op()` `warmup + reps` times, each on its own; the timed part is the evaluation (the graph is built
/// before). Every result is compared with `want`.
fn time(
    a: &Args,
    op_name: &'static str,
    bytes: usize,
    x: &Array,
    want: &[u16],
    op: impl Fn(&Array) -> Result<Array>,
    check: impl Fn() -> Result<()>,
) -> Result<Row> {
    leo_mlx::eval(&[x])?;
    let mut row = Row {
        op: op_name,
        bytes,
        shape: x.shape(),
        us: Vec::with_capacity(a.reps),
        wrong: 0,
    };
    for i in 0..a.warmup + a.reps {
        let y = op(x)?;
        let t = Instant::now();
        leo_mlx::eval(&[&y])?;
        let us = t.elapsed().as_secs_f64() * 1e6;
        check()?;
        let got = y.to_vec::<bf16>()?;
        row.wrong += usize::from(got.iter().map(|v| v.to_bits()).ne(want.iter().copied()));
        if i >= a.warmup {
            row.us.push(us);
        }
    }
    Ok(row)
}

fn report(rank: usize, phase: &str, rows: &[Row]) {
    for r in rows {
        leo_obs::data_line(
            json!({"event": "jaccl_bench", "phase": phase, "rank": rank, "op": r.op, "bytes": r.bytes,
            "shape": r.shape, "reps": r.us.len(), "p50_us": r.pct(50.0), "p90_us": r.pct(90.0),
            "gbps": r.gbps(), "wrong": r.wrong}),
        );
    }
    if rank != 0 {
        return;
    }
    tracing::info!(
        "{phase}: {:<10} {:>10} {:>14} {:>10} {:>10} {:>8} {:>6}",
        "op",
        "bytes",
        "shape",
        "p50_us",
        "p90_us",
        "GB/s",
        "wrong"
    );
    for r in rows {
        let shape = format!("{:?}", r.shape).replace(' ', "");
        tracing::info!(
            "{phase}: {:<10} {:>10} {:>14} {:>10.1} {:>10.1} {:>8.2} {:>6}",
            r.op,
            human(r.bytes),
            shape,
            r.pct(50.0),
            r.pct(90.0),
            r.gbps(),
            r.wrong
        );
    }
}

fn human(b: usize) -> String {
    if b >= MIB && b.is_multiple_of(MIB) {
        format!("{} MiB", b / MIB)
    } else if b.is_multiple_of(KIB) {
        format!("{} KiB", b / KIB)
    } else {
        format!("{b} B")
    }
}

/// The wrong results of every rank (an all_gather of the local counts).
fn wrong_everywhere(g: &tp_ffi::Group, rows: &[Row]) -> Result<Vec<i32>> {
    let local: i32 = rows.iter().map(|r| r.wrong as i32).sum();
    let all = Array::from_ffi(tp_ffi::group_all_gather(
        Array::from_slice(&[local], &[1]).as_ffi(),
        g,
    )?);
    all.to_vec::<i32>()
}

/// Exchange synthetic pre-read shards. A prefill-sized sum aligns the ranks
/// before each sample. Time local packing (including a repeat of the last row
/// on rank 1), both ordered CPU gathers and the two GPU takes; not SSD or hash.
fn engram(a: &Args, g: &tp_ffi::Group, rank: usize) -> Result<()> {
    let reps = i32::try_from(a.reps)?;
    let sum = Array::from_slice(&vec![bf16::ONE; 4096 * DIM], &[4096, DIM as i32]);
    let mut rows = Vec::new();
    for bytes in [3_200_000usize, 6_400_000, 8_900_000] {
        let m = bytes.div_ceil(288);
        let w_shape = [m as i32, 256];
        let s_shape = [m as i32, 8];
        let weights: Vec<_> = (0..2 * m * 256)
            .map(|i| value(i / (m * 256), i) as u8)
            .collect();
        let scales: Vec<_> = (0..2 * m * 8)
            .map(|i| {
                f32::from_bits(match i % 256 {
                    0 => 0x0040_0000,
                    255 => 0x7fc0_0000,
                    e => (e as u32) << 23,
                })
            })
            .collect();
        let mut w = weights[rank * m * 256..(rank + 1) * m * 256].to_vec();
        let mut s = scales[rank * m * 8..(rank + 1) * m * 8].to_vec();
        // Restore interleaved rows, excluding rank 1's padding.
        let ids: Vec<_> = (0..2 * m - 1)
            .map(|i| ((i % 2) * m + i / 2) as i32)
            .collect();
        let want_w: Vec<_> = ids
            .iter()
            .flat_map(|&i| &weights[i as usize * 256..][..256])
            .copied()
            .collect();
        let want_s: Vec<_> = ids
            .iter()
            .flat_map(|&i| &scales[i as usize * 8..][..8])
            .map(|v| v.to_bits())
            .collect();
        let gather = |x: Array| -> Result<Array> {
            let y = Array::from_ffi(tp_ffi::group_all_gather(x.as_ffi(), g)?);
            leo_mlx::async_eval(&[&y])?;
            Ok(y)
        };
        for (delay, op) in [
            (0, "engram"),
            (10_000, "engram_late"),
            (100_000, "engram_late_100ms"),
        ] {
            let mut injected = Vec::with_capacity(a.reps);
            let mut row = Row {
                op,
                bytes: m * 288,
                shape: w_shape.to_vec(),
                us: Vec::new(),
                wrong: 0,
            };
            for rep in 0..a.warmup + a.reps {
                let y = Array::from_ffi(tp_ffi::group_all_sum(sum.as_ffi(), g)?);
                leo_mlx::eval(&[&y])?;
                // One late local producer, after the sum and before either gather.
                // A requested sleep is a lower bound, not a measured delay.
                let ready = Instant::now();
                let start = if rank == 1 && delay != 0 {
                    std::thread::sleep(std::time::Duration::from_micros(delay));
                    Instant::now()
                } else {
                    ready
                };
                if rank == 1 {
                    w.copy_within((m - 2) * 256..(m - 1) * 256, (m - 1) * 256);
                    s.copy_within((m - 2) * 8..(m - 1) * 8, (m - 1) * 8);
                }
                let gw = gather(Array::from_slice(&w, &w_shape))?;
                let gs = gather(Array::from_slice(&s, &s_shape))?;
                let ix = Array::from_slice(&ids, &[ids.len() as i32]);
                let out = (ops::take(&gw, &ix, 0)?, ops::take(&gs, &ix, 0)?);
                leo_mlx::eval(&[&out.0, &out.1])?;
                let us = start.elapsed().as_secs_f64() * 1e6;
                if rep >= a.warmup {
                    row.us.push(us);
                    injected.push(i64::try_from(start.duration_since(ready).as_nanos())?);
                }
                row.wrong += usize::from(
                    out.0.to_vec::<u8>()? != want_w
                        || out
                            .1
                            .to_vec::<f32>()?
                            .iter()
                            .map(|v| v.to_bits())
                            .ne(want_s.iter().copied()),
                );
            }
            // Pair by repetition after the timed block; no extra synchronization
            // between samples and no comparison of clocks across machines.
            if delay != 0 {
                let all = gather(Array::from_slice(&injected, &[reps]))?.to_vec::<i64>()?;
                if rank == 0 {
                    let mut adjusted = Vec::with_capacity(a.reps);
                    for (rep, (&early, &ns)) in row.us.iter().zip(&all[a.reps..]).enumerate() {
                        let actual = ns as f64 / 1e3;
                        adjusted.push(early - actual);
                        leo_obs::data_line(json!({"event":"engram_skew_sample", "rank":rank,
                            "bytes":row.bytes, "rep":rep, "delay_us":delay, "actual_delay_us":actual,
                            "early_us":early, "early_minus_actual_us":early - actual}));
                    }
                    leo_obs::data_line(
                        json!({"event":"engram_skew", "rank":rank, "bytes":row.bytes,
                        "delay_us":delay, "p50_minus_actual_us":percentile(&adjusted, 50.),
                        "p90_minus_actual_us":percentile(&adjusted, 90.)}),
                    );
                }
            }
            rows.push(row);
        }
    }
    report(rank, "engram", &rows);
    let wrong = wrong_everywhere(g, &rows)?;
    anyhow::ensure!(
        wrong == [0, 0],
        "Engram exchange errors per rank: {wrong:?}"
    );
    Ok(())
}
pub fn run(a: Args) -> Result<()> {
    anyhow::ensure!(a.reps > 0, "--reps must be at least 1");
    let g = tp_ffi::jaccl_init()?;
    let rank = usize::try_from(tp_ffi::group_rank(&g))?;
    let size = usize::try_from(tp_ffi::group_size(&g))?;
    if rank == 0 {
        let devs = std::env::var("MLX_IBV_DEVICES")
            .ok()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .unwrap_or_else(|| "?".into());
        tracing::info!(
            "jaccl-bench: {size} ranks, MLX_IBV_DEVICES {}, warmup {}, reps {}",
            devs.trim(),
            a.warmup,
            a.reps
        );
    }
    if a.engram {
        anyhow::ensure!(
            size == 2 && a.reps >= 30,
            "--engram needs two ranks and >=30 reps"
        );
        return engram(&a, &g, rank);
    }
    let none = || Ok(());
    let mut rows = Vec::new();
    for &bytes in &SUM_BYTES {
        let n = bytes / 2;
        let x = Array::from_slice(&partial(rank, n), &[n as i32]);
        let op = |x: &Array| Ok(Array::from_ffi(tp_ffi::group_all_sum(x.as_ffi(), &g)?));
        rows.push(time(
            &a,
            "all_sum",
            bytes,
            &x,
            &sum_bits(size, n),
            op,
            none,
        )?);
    }
    for &bytes in &GATHER_BYTES {
        let n = bytes / 2;
        let x = Array::from_slice(&partial(rank, n), &[n as i32]);
        let op = |x: &Array| Ok(Array::from_ffi(tp_ffi::group_all_gather(x.as_ffi(), &g)?));
        rows.push(time(
            &a,
            "all_gather",
            bytes,
            &x,
            &gather_bits(size, n),
            op,
            none,
        )?);
    }
    report(rank, "jaccl", &rows);
    let mut wrong = wrong_everywhere(&g, &rows)?;

    if a.with_tp {
        let env = RankEnv::from_env()?;
        let tp = match Tp::init(&TpConfig::new(&env.rank0_addr, (DIM * 2) as u32)) {
            Ok(tp) => tp,
            Err(e) => {
                let devs = std::env::var("MLX_IBV_DEVICES")
                    .ok()
                    .and_then(|p| std::fs::read_to_string(p).ok())
                    .and_then(|j| leo_tp::ibv_devices(&j, rank, 1 - rank).ok())
                    .map_or_else(|| "?".to_string(), |d| d.join(","));
                tracing::error!(rank, "TP INIT FAILED (rank {rank}, devices {devs}): {e:#}");
                return Err(e).context("TpAllSum init after the JACCL rows");
            }
        };
        if rank == 0 {
            tracing::info!(
                "tp: TpAllSum up next to JACCL on {} (each: TpAllSum + keep-alive QPs); dense from {} rows",
                tp.devices().join(","),
                leo_tp::dense_min()
            );
        }
        let one = Array::from_slice(&[bf16::from_f32(1.0)], &[1]);
        let half = Array::from_slice(&[bf16::from_f32(0.5)], &[1]);
        let mut rows = Vec::new();
        for &r in &TP_ROWS {
            let n = r * DIM;
            let shape = if r == 1 {
                vec![DIM as i32]
            } else {
                vec![r as i32, DIM as i32]
            };
            let x = Array::from_slice(&partial(rank, n), &shape);
            let want = sum_bits(size, n);
            // TpAllSum takes a fresh kernel output, as in the model
            let op = |x: &Array| tp.sum_partial(&ops::multiply(x, &one)?);
            rows.push(time(&a, "tp_all_sum", n * 2, &x, &want, op, || tp.check())?);
            let op = |x: &Array| tp.all_sum(x);
            rows.push(time(&a, "all_sum", n * 2, &x, &want, op, || tp.check())?);
            // A verify block's sums: each the input of the next, so the time is the in-graph cost of a sum
            let want = half_bits(&want);
            let op = |x: &Array| {
                let mut y = x.clone();
                for _ in 0..CHAIN {
                    y = tp.sum_partial(&ops::multiply(&y, &half)?)?;
                }
                Ok(y)
            };
            rows.push(time(&a, "tp_chain", CHAIN * n * 2, &x, &want, op, || {
                tp.check()
            })?);
        }
        report(rank, "tp", &rows);
        let stats: serde_json::Value = serde_json::from_str(&tp.stats_json()?)?;
        leo_obs::data_line(json!({"event": "tp_stats", "rank": rank, "stats": stats}));
        for (w, more) in wrong.iter_mut().zip(wrong_everywhere(&g, &rows)?) {
            *w += more;
        }
    }

    if rank == 0 {
        tracing::info!("wrong results per rank: {wrong:?}");
    }
    if wrong.iter().any(|&w| w != 0) {
        bail!("jaccl-bench: wrong results per rank {wrong:?}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns_are_exact_and_differ_by_rank() {
        let n = 4096;
        for r in 0..2 {
            assert!(partial(r, n).iter().all(|v| {
                let f = v.to_f32();
                f.fract() == 0.0 && (0.0..64.0).contains(&f)
            }));
        }
        assert_ne!(partial(0, n), partial(1, n));
        for (i, s) in sum_bits(2, n).into_iter().enumerate() {
            assert_eq!(bf16::from_bits(s).to_f32(), value(0, i) + value(1, i));
        }
        assert_eq!(
            gather_bits(2, 3)[3..],
            partial(1, 3)
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()[..]
        );
        // not periodic at the sizes JACCL splits at
        assert_ne!(partial(0, 2 * n)[..n], partial(0, 2 * n)[n..]);
    }

    #[test]
    fn percentiles_are_nearest_rank() {
        let r = Row {
            op: "all_sum",
            bytes: 1000,
            shape: vec![500],
            us: (1..=10).rev().map(f64::from).collect(),
            wrong: 0,
        };
        assert_eq!(r.pct(50.0), 6.0);
        assert_eq!(r.pct(90.0), 9.0);
        assert!((r.gbps() - 1000.0 / 6e-6 / 1e9).abs() < 1e-12);
    }

    /// Every size of a table has its own label.
    #[test]
    fn sizes_are_told_apart() {
        assert_eq!(human(ROW_BYTES), "258560 B");
        assert_eq!(human(2 * ROW_BYTES), "505 KiB");
        for sizes in [&SUM_BYTES[..], &GATHER_BYTES] {
            let labels: std::collections::BTreeSet<_> = sizes.iter().map(|&b| human(b)).collect();
            assert_eq!(labels.len(), sizes.len());
        }
    }
}
