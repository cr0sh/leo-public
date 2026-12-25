//! `probe retention`: how long the memory system keeps lines that were read once. One Mac, synthetic weights at the
//! verify's shapes, in rotation, each set in memory of its own.
//!
//! Records, by `case`, with `wall_us` per round of a chain of `calls` dependent steps, evaluated right after a read of
//! other memory:
//! - `pair`: a `first` read of a set, `filler_mb` MB of other data at the MoE up's launch, then production's kernels on
//!   the `target`: the same set (`reuse`), or one that was not read before. The two differ by what the first read saves.
//! - `chain`: `what` alone, over rotating sets, at two lengths, so that launch and wait drop out of the difference:
//!   production's kernels, the copy that links the steps, and touches. `bytes`: of the weights.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, Dtype, eval, ops};
use leo_model::Config;
use leo_model::probe::controls::{ReadSpans, Spans, read_spans};
use leo_model::probe::retention::DenseSets;
use leo_model::probe::touch::{LOOKAHEAD, Launch, touch};
use leo_shm::holder;
use serde_json::{Value, json};

use super::Sink;
use super::decode_ops::order;
use crate::rank::on_mlx_thread;

#[derive(clap::Args, Clone)]
pub struct Args {
    /// JSON lines file.
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 60)]
    rounds: usize,
    /// Start no further pair of rounds after this much time.
    #[arg(long, default_value_t = 90)]
    budget_s: u64,
    /// Mirror the order within each round, for a replication.
    #[arg(long)]
    reverse: bool,
}

/// Weight sets, 60.5 MB each.
const SETS: usize = 16;
/// Steps of a pair chain: no set or filler is read twice in it, but for the reuse.
const STEPS: usize = 5;
/// Steps of the two chains of one kind.
const CHAIN: [usize; 2] = [5, 15];
const FILLER_MB: [usize; 6] = [0, 20, 40, 60, 100, 190];
const FILLER_BYTES: usize = 1 << 30;
const LEAD_BYTES: usize = 512 << 20;
/// The weights, the filler, the lead-in and what the kernels write.
const PEAK_BYTES: u64 = 3_500_000_000;
/// Memory a run leaves available (AGENTS.md).
const MIN_FREE: u64 = 24_000_000_000;

/// The first touch of the pairs, a word per line.
const FIRST: Launch = Launch {
    groups: 256,
    ..LOOKAHEAD
};
const TOUCHES: [Launch; 2] = [LOOKAHEAD, FIRST];

#[derive(Clone, Copy)]
enum Work {
    Pair {
        /// None: production's kernels.
        first: Option<Launch>,
        all: bool,
        filler_mb: usize,
        reuse: bool,
    },
    Dense {
        all: bool,
    },
    Link,
    Touch {
        at: Launch,
        load: bool,
    },
}

struct Case {
    work: Work,
    calls: usize,
    us: Vec<f64>,
}

fn target(all: bool) -> &'static str {
    if all { "all" } else { "wq_b" }
}

impl Case {
    fn record(&self, bytes: impl Fn(bool) -> usize) -> Value {
        let mut row = match self.work {
            Work::Pair {
                first,
                all,
                filler_mb,
                reuse,
            } => {
                let first = first.map_or("read".into(), |t| format!("touch-{}", t.stride));
                json!({"case": "pair", "first": first, "target": target(all), "filler_mb": filler_mb, "reuse": reuse,
                    "bytes": bytes(all)})
            }
            Work::Dense { all } => {
                json!({"case": "chain", "what": target(all), "bytes": bytes(all)})
            }
            Work::Link => json!({"case": "chain", "what": "link", "bytes": 0}),
            Work::Touch { at, load } => {
                let what = if load { "touch" } else { "touch-none" };
                let what = format!("{what}-{}x{}-{}", at.groups, at.threads, at.stride);
                json!({"case": "chain", "what": what, "bytes": if load { bytes(true) } else { 0 }})
            }
        };
        row["calls"] = json!(self.calls);
        row["wall_us"] = json!(self.us);
        row
    }
}

fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    let mut add = |work, calls| {
        out.push(Case {
            work,
            calls,
            us: Vec::new(),
        });
    };
    for first in [None, Some(FIRST)] {
        for all in [false, true] {
            for filler_mb in FILLER_MB {
                for reuse in [false, true] {
                    let work = Work::Pair {
                        first,
                        all,
                        filler_mb,
                        reuse,
                    };
                    add(work, STEPS);
                }
            }
        }
    }
    for calls in CHAIN {
        add(Work::Dense { all: false }, calls);
        add(Work::Dense { all: true }, calls);
        add(Work::Link, calls);
        for at in TOUCHES {
            add(Work::Touch { at, load: true }, calls);
        }
        let (at, load) = (LOOKAHEAD, false);
        add(Work::Touch { at, load }, calls);
    }
    out
}

struct Bench {
    sets: DenseSets,
    /// Per size in MB, reads of distinct parts of the filler.
    fillers: Vec<(usize, Vec<ReadSpans>)>,
    lead: ReadSpans,
    seed: Array,
}

/// `bytes` of memory of its own, written on the GPU.
fn memory(bytes: usize) -> Result<Array> {
    let a = ops::arange(0., (bytes / 4) as f64, 1., Dtype::U32)?;
    eval(&[&a])?;
    Ok(a)
}

impl Bench {
    fn new(sets: usize, filler: usize, lead: usize, sizes_mb: &[usize]) -> Result<Self> {
        let data = memory(filler)?;
        let mut fillers = Vec::new();
        for &mb in sizes_mb.iter().filter(|&&mb| mb > 0) {
            let width = mb * 1_000_000;
            let read = |i: usize| {
                let span = Spans {
                    data: &data,
                    offsets: vec![i * width],
                    width,
                };
                read_spans(vec![span], [3328, 36, 1], [256, 1, 1])
            };
            let n = STEPS.min(filler / width);
            ensure!(n > 0, "{mb} MB of a filler of {filler} bytes");
            fillers.push((mb, (0..n).map(read).collect::<Result<_>>()?));
        }
        let cfg = Config::from_dir(&leo_paths::model_meta())?;
        let lead = memory(lead)?;
        Ok(Self {
            sets: DenseSets::new(&cfg, 2, sets)?,
            fillers,
            lead: read_spans(vec![Spans::whole(&lead)], [256 * 4096, 1, 1], [256, 1, 1])?,
            seed: Array::from_slice(&[0u32; 8], &[8]),
        })
    }

    fn bytes(&self, all: bool) -> usize {
        let size = |a: &Array| a.shape().iter().product::<i32>() as usize * a.dtype().size();
        self.sets.weights(0, all).iter().map(size).sum()
    }

    /// One step on set `i` of `n` after `dep`.
    fn step(&self, work: Work, at: usize, i: usize, n: usize, dep: &Array) -> Result<Array> {
        Ok(match work {
            Work::Pair {
                first,
                all,
                filler_mb,
                reuse,
            } => {
                let j = if reuse { i } else { (i + n / 2) % n };
                let mut x = match first {
                    None => self.sets.read(j, all, dep)?,
                    Some(at) => touch(&self.sets.weights(j, all), at, &[dep], true)?,
                };
                if filler_mb > 0 {
                    let (_, reads) = self
                        .fillers
                        .iter()
                        .find(|(mb, _)| *mb == filler_mb)
                        .context("no such filler")?;
                    x = reads[at % reads.len()].call(Some(&ops::view(&x, Dtype::U32)?))?;
                }
                self.sets.read(i, all, &x)?
            }
            Work::Dense { all } => self.sets.read(i, all, dep)?,
            Work::Link => self.sets.link(dep)?,
            Work::Touch { at, load } => touch(&self.sets.weights(i, true), at, &[dep], load)?,
        })
    }

    /// The chain's time from its submission to its end, behind a read that leaves no weights in a cache.
    fn time(&self, c: &Case, first: usize, n: usize) -> Result<f64> {
        let mut x = self.seed.clone();
        for at in 0..c.calls {
            x = self.step(c.work, at, (first + at) % n, n, &x)?;
        }
        eval(&[&self.lead.call(None)?])?;
        let start = Instant::now();
        eval(&[&x])?;
        Ok(start.elapsed().as_secs_f64() * 1e6)
    }

    /// Every launch of a touch reads the same words.
    fn check_touches(&self) -> Result<()> {
        let sum = |at: Launch, load| -> Result<u32> {
            let out = touch(&self.sets.weights(0, true), at, &[], load)?;
            Ok(out.to_vec::<u32>()?.into_iter().fold(0, u32::wrapping_add))
        };
        let want = sum(TOUCHES[0], true)?;
        ensure!(want != 0 && sum(TOUCHES[0], false)? == 0, "touch sums");
        for at in TOUCHES {
            ensure!(sum(at, true)? == want, "{at:?} read other words");
        }
        Ok(())
    }
}

pub fn run(a: Args) -> Result<()> {
    ensure!(
        std::env::var_os("LEO_LOCK_HOST_HOME").is_none(),
        "run retention directly under acquire, not leoctl run"
    );
    on_mlx_thread(move || {
        let started = Instant::now();
        let _lock = leo_mlx::test::gpu_lock_for(PEAK_BYTES);
        ensure!(
            holder::leaves_min_free(holder::available_bytes(), PEAK_BYTES, MIN_FREE),
            "retention needs {PEAK_BYTES} bytes with {MIN_FREE} left"
        );
        // A chain is one command buffer.
        ops::set_buffer_limits(1000, 8192);
        let mut sink = Sink::create(&a.out, "retention", 0)?;
        let bench = Bench::new(SETS, FILLER_BYTES, LEAD_BYTES, &FILLER_MB)?;
        bench.check_touches()?;
        let mut cases = cases();
        for c in &cases {
            bench.time(c, 0, SETS)?;
        }
        let mut done = 0;
        while done < a.rounds && (done % 2 == 1 || started.elapsed().as_secs() < a.budget_s) {
            for i in order(cases.len(), done, 0x5e75, a.reverse) {
                let us = bench.time(&cases[i], done * STEPS + i, SETS)?;
                cases[i].us.push(us);
            }
            done += 1;
        }
        ops::set_buffer_limits(0, 0);
        for (i, c) in cases.iter().enumerate() {
            sink.case(&i.to_string(), c.record(|all| bench.bytes(all)))?;
        }
        sink.case("end", json!({"case": "end", "rounds": done}))?;
        sink.finish()?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_of_every_kind_runs() -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let bench = Bench::new(2, 40_000_000, 1 << 20, &[0, 20])?;
        bench.check_touches()?;
        assert_eq!(bench.fillers[0].1.len(), 2);
        let mut names = std::collections::BTreeSet::new();
        for mut c in cases() {
            if matches!(c.work, Work::Pair { filler_mb, .. } if filler_mb > 20) || c.calls == 15 {
                continue;
            }
            c.calls = 1;
            assert!(bench.time(&c, 0, 2)? > 0.0);
            let row = c.record(|all| bench.bytes(all));
            names.insert(format!(
                "{} {} {} {} {}",
                row["what"], row["first"], row["target"], row["filler_mb"], row["reuse"]
            ));
        }
        // Two first reads, two targets, two fillers, with and without reuse; then the chains.
        assert_eq!(names.len(), 16 + 6);
        Ok(())
    }
}
