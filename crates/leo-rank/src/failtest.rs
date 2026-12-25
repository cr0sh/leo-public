//! `leo-rank failtest`: two-Mac failure tests of TpAllSum and JACCL (no model). Does a rank whose peer fails
//! stop in bounded time with an error, instead of hanging or returning wrong results?
//! The TpAllSum cases are a port of the reference runtime's failure test.
//!
//! Each case runs in a fresh launch (one transport per process), both ranks started by `leoctl run`:
//!   `ok`    `--sums` sums of bf16 [5120], every result checked against x0 + x1: the baseline.
//!   `exit`  rank 1 exits hard after `--fail-at` sums; rank 0 must fail (control connection closed).
//!   `hang`  rank 1's proxy stops serving doorbells from sum `--fail-at` on, as a stuck peer would; both ranks'
//!           GPU spins give up at their poll bound and both must fail.
//!   `hang1` the same on link 1 alone (rank 1's second proxy stops from its next seq on): needs two links and
//!           rows that take the dense path (at least `leo_tp::dense_min()`), which split across the links.
//!   `drop1` rank 1's link-1 proxy never posts its next message (served, not sent), as a message lost on the wire:
//!           rank 0's next dense consumer finds the following message in that slot and both ranks must fail (ring skew)
//!           with no wrong sum. Same needs as `hang1`.
//!   `jaccl-sum`, `jaccl-gather` rank 1 stops after warm-up; rank 0 must time out in the next collective, of the size of
//!           a two-row verify's logits (517,120 bytes per rank), which takes both links.
//! `--rows R,...` are the sums' rows (1 ... 32), cycled sum by sum (1: [5120]; R > 1: [R, 5120], R messages in one
//! dispatch).
//! `--gap-ms G` pauses both ranks G ms before every 50th sum (the proxies nap after 200 ms idle); `--late-ms L`
//! pauses rank 0 alone, so rank 1's GPU spins wait L ms for its message (above the spin bound, about 1.6 s, both fail).
//! Prints one JSON line per rank and writes it to `$LEO_RUN_DIR/failtest-<case>-rank<r>.json`.

use std::collections::BTreeMap;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use clap::{Args as ClapArgs, ValueEnum};
use half::bf16;
use leo_mlx::{Array, ops};
use leo_paths::config::Hosts;
use leo_tp::{Collective, Tp, TpConfig};
use serde_json::{Value, json};

const DIM: usize = 5120;

#[derive(Clone, Copy, ValueEnum)]
enum Case {
    Ok,
    Exit,
    Hang,
    Hang1,
    Drop1,
    JacclSum,
    JacclGather,
}

impl Case {
    fn name(self) -> &'static str {
        match self {
            Case::Ok => "ok",
            Case::Exit => "exit",
            Case::Hang => "hang",
            Case::Hang1 => "hang1",
            Case::Drop1 => "drop1",
            Case::JacclSum => "jaccl-sum",
            Case::JacclGather => "jaccl-gather",
        }
    }
}

#[derive(ClapArgs)]
pub struct Args {
    #[arg(long, value_enum)]
    case: Case,
    #[arg(long, default_value_t = 2000)]
    sums: usize,
    /// The sum at which rank 1 fails (exit, hang).
    #[arg(long, default_value_t = 500)]
    fail_at: usize,
    /// Rows of each sum, cycled sum by sum.
    #[arg(long, default_value = "1", value_delimiter = ',')]
    rows: Vec<usize>,
    /// Both ranks pause this long before every 50th sum (an idle link: the proxies nap after 200 ms).
    #[arg(long, default_value_t = 0)]
    gap_ms: u64,
    /// Rank 0 alone pauses this long before every 50th sum: rank 1's spins wait that long for its message.
    #[arg(long, default_value_t = 0)]
    late_ms: u64,
}

/// Rank 0's en4 address: leo.toml's host with rank 0 (`leo_paths::config_file`; leoctl sets `$LEO_CONFIG`).
fn rank0_addr() -> Result<String> {
    let paths = leo_paths::Paths::from_env()?;
    let hosts = Hosts::load(paths.config_file()).map_err(anyhow::Error::msg)?;
    Ok(hosts.hosts[0].addr.clone())
}

/// Rank `r`'s partial, row j: (r + 1) / 2 + j (a row delivered in another row's message is wrong). Exact in bf16.
fn partial(rank: usize, n: usize) -> Vec<bf16> {
    (0..n)
        .flat_map(|j| vec![bf16::from_f32((rank + 1) as f32 * 0.5 + j as f32); DIM])
        .collect()
}

fn shape(n: usize) -> Vec<i32> {
    if n == 1 {
        vec![DIM as i32]
    } else {
        vec![n as i32, DIM as i32]
    }
}

fn record(case: Case, rank: usize, rec: &Value) -> Result<()> {
    if let Ok(dir) = std::env::var("LEO_RUN_DIR") {
        let path = format!("{dir}/failtest-{}-rank{rank}.json", case.name());
        leo_paths::host::write_atomic(path.as_ref(), rec.to_string().as_bytes())
            .with_context(|| format!("writing {path}"))?;
    }
    leo_obs::data_line(rec);
    Ok(())
}

fn jaccl_stall(tp: &Tp, case: Case) -> Result<()> {
    ensure!(tp.devices().len() == 2, "JACCL stall needs two links");
    let rank = tp.rank();
    // A rank's half of two rows of logits, 2 x 64,640 x 4 bytes: both links carry it.
    let x = Array::from_slice(&[bf16::ONE; 258_560], &[1, 258_560]);
    let collective = || match case {
        Case::JacclSum => tp.all_sum(&x),
        Case::JacclGather => tp.all_gather(&x),
        _ => unreachable!(),
    };
    leo_mlx::eval(&[&collective()?])?;
    record(
        case,
        rank,
        &json!({
            "event": "failtest", "case": case.name(), "rank": rank, "pid": std::process::id(),
            "phase": if rank == 1 { "sigstop" } else { "waiting" },
            "unix_ms": SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis(),
        }),
    )?;
    if rank == 1 {
        // SAFETY: raise targets this process only. The launcher must kill the stopped rank.
        unsafe { libc::raise(libc::SIGSTOP) };
        bail!("rank 1 did not stay stopped");
    }
    leo_mlx::eval(&[&collective()?])?;
    bail!("{} returned without rank 1", case.name())
}

pub fn run(a: Args) -> Result<()> {
    ensure!(
        !a.rows.is_empty() && a.rows.iter().all(|r| (1..=32).contains(r)),
        "--rows: each 1 ... 32"
    );
    let tp = Tp::init(&TpConfig::new(&rank0_addr()?, (DIM * 2) as u32))?;
    let rank = tp.rank();
    if let Case::JacclSum | Case::JacclGather = a.case {
        return jaccl_stall(&tp, a.case);
    }
    if let Case::Hang1 | Case::Drop1 = a.case {
        ensure!(
            tp.devices().len() == 2 && a.rows.iter().all(|&r| r as u32 >= leo_tp::dense_min()),
            "hang1, drop1: need two links (rdma_en4,rdma_en3) and every --rows at least {} (split across them)",
            leo_tp::dense_min()
        );
    }
    let one = Array::from_slice(&[bf16::from_f32(1.0)], &[1]);
    let mut xs = BTreeMap::new();
    for &n in &a.rows {
        let x = Array::from_slice(&partial(rank, n), &shape(n));
        let want: Vec<bf16> = partial(0, n)
            .iter()
            .zip(partial(1, n))
            .map(|(p, q)| bf16::from_f32(p.to_f32() + q.to_f32()))
            .collect();
        leo_mlx::eval(&[&x])?;
        xs.insert(n, (x, want));
    }
    let (mut sums, mut wrong) = (0usize, 0usize);
    let mut raised: Option<String> = None;
    let mut t_fail = None;
    let mut body = || -> Result<()> {
        for i in 0..a.sums {
            if i == a.fail_at {
                if rank == 1 {
                    match a.case {
                        Case::Exit => {
                            leo_obs::data_line(
                                json!({"event": "failtest", "case": "exit", "rank": rank,
                                "sums": i, "note": "exiting hard now"}),
                            );
                            // SAFETY: _exit ends the process at once, as a crash would.
                            unsafe { libc::_exit(9) }
                        }
                        Case::Hang => tp.inject_hang(0, tp.encoded(0)? + 1)?,
                        Case::Hang1 => tp.inject_hang(1, tp.encoded(1)? + 1)?,
                        Case::Drop1 => tp.inject_drop(1, tp.encoded(1)? + 1)?,
                        Case::Ok => {}
                        Case::JacclSum | Case::JacclGather => unreachable!(),
                    }
                }
                t_fail = Some(Instant::now());
            }
            if i % 50 == 49 {
                let pause = a.gap_ms + if rank == 0 { a.late_ms } else { 0 };
                std::thread::sleep(std::time::Duration::from_millis(pause));
            }
            let n = a.rows[i % a.rows.len()];
            let (x, want) = &xs[&n];
            // a fresh kernel output, as in the model
            let y = tp.sum_partial(&ops::multiply(x, &one)?)?;
            leo_mlx::eval(&[&y])?;
            tp.check()?;
            let got = y.to_vec::<bf16>()?;
            wrong += usize::from(
                got.iter()
                    .map(|v| v.to_bits())
                    .ne(want.iter().map(|v| v.to_bits())),
            );
            sums = i + 1;
        }
        Ok(())
    };
    if let Err(e) = body() {
        raised = Some(format!("{e:#}").chars().take(300).collect());
    }
    let stats: Value = serde_json::from_str(&tp.stats_json()?)?;
    let counts = &stats["counts"];
    let pick: serde_json::Map<String, Value> = [
        "gpu_spin_timeouts",
        "gpu_poison",
        "gpu_spin_aborted",
        "transport_timeouts",
        "host_timeouts",
        "aborted",
        "gpu_polls_max",
        "lost_wakeups",
        "late_peers",
        "gpu_skew",
        "ring_skew",
    ]
    .iter()
    .map(|k| (k.to_string(), counts[*k].clone()))
    .collect();
    let rec = json!({
        "event": "failtest", "case": a.case.name(), "rank": rank, "rows": a.rows,
        "gap_ms": a.gap_ms, "late_ms": a.late_ms,
        "sums": sums, "wrong": wrong, "raised": raised,
        "s_after_failure": raised.as_ref().and(t_fail).map(|t: Instant| (t.elapsed().as_secs_f64() * 1000.0).round() / 1000.0),
        "abort_reason": counts["abort_reason"], "counts": pick,
    });
    record(a.case, rank, &rec)?;
    leo_obs::data_line(json!({"event": "done", "rank": rank}));
    let expect_raise = match a.case {
        Case::Ok => false,
        Case::Exit => rank == 0,
        Case::Hang | Case::Hang1 | Case::Drop1 => true,
        Case::JacclSum | Case::JacclGather => unreachable!(),
    };
    if wrong != 0 || raised.is_some() != expect_raise {
        bail!(
            "failtest {}: {sums} sums, {wrong} wrong, raised {raised:?}",
            a.case.name()
        );
    }
    // a failed transport is not shut down in order (its drop could wait on the dead peer)
    // SAFETY: as the reference's os._exit(0): everything is printed and written.
    unsafe { libc::_exit(0) }
}
