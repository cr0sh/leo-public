//! One-Mac bench of the prefill MoE's steps at a rank's real shapes (384 MXFP4 experts, dim 5120, intermediate 1152
//! at TP = 2): the router's matmul and its tail, the act-quant, the shared expert, the sort of the routes, `moe_nax`'s
//! tile scan, gate and up, the SwiGLU, down, the combine, and the whole MoE of a chunk (no sum), each timed alone as a
//! chain over the model's layers (`leo_model::probe::prefill_moe` has the method). Measurement only.
//!
//! ```text
//! cargo run --release -p leo-model --example prefill_moe_bench -- \
//!     [--routes DIR [--set K] [--chunk-rows R]] [--plan SCHED,BM,GX,PAD] [--rows 4096] [--zipf-distinct 276] [--copies 2] [--acts 2] \
//!     [--size 2] [--reps 5] [--warm 2] [--no-stages] [--stage NAME] \
//!     [--sweep [--sweep-reps 3] [--sweep-sched db,staged,seg64,seg128] [--sweep-bm 64,96,128] [--sweep-gx 0,32] \
//!      [--sweep-pad 0,8192]]
//! ```
//!
//! - `--routes DIR`: the routes of `probe prefill --dump-routes DIR` (index.json and one u32 file per chunk and
//!   layer). A set is one chunk of one pass through every layer; the bench takes the distinct sets of `--chunk-rows`
//!   rows (default: the most, full chunks; a tail chunk's row count picks the tails) and runs set `--set K` (default
//!   0), layer l on that chunk's layer l routes. Without `--routes`: synthetic routes of `--rows` rows, per layer 6
//!   distinct experts per token by Gumbel top-k over Zipf weights on a random permutation of the experts, the exponent
//!   fitted so a layer touches about `--zipf-distinct` experts.
//! - Weights: `--copies` sets of random weights the layers cycle through; activations: `--acts` copies.
//! - The stage table: per stage and per call (one layer), the wall time of the chain's evaluation over the layers
//!   (median of `--reps` after `--warm`), its links alone, and the net; with `LEO_TIMELINE=1` and `LEO_RUN_DIR` set,
//!   also the GPU-busy time of each (the union of the native timeline's command buffers in the evaluation, net of the
//!   links'; marks in `$LEO_RUN_DIR/bench-marks.jsonl`). Bytes and FLOPs are analytic: every MLX op's reads and
//!   writes (unfused ops each pay their pass), the weights of the layer's distinct experts once; GB/s and TF/s are on
//!   the net time (GPU when measured, else wall). `sum` adds the steps, and `whole - sum` is what the whole MoE costs
//!   beyond its steps timed alone.
//! - Tile accounting per tile height (64, 96, 128 rows): tiles, partial tiles, padded rows, 16-row fragments without
//!   rows (the db kernel skips them, every other padded cost stays), and the weight-tile dequantizations per distinct
//!   expert (tiles / distinct: each tile dequantizes its expert's whole weight slice).
//! - `--sweep`: the routed experts (scan, gate and up, SwiGLU, down) on every combination of the `--sweep-*` lists
//!   (and the picked plan), each byte-checked against the picked plan on every layer (elements differing, counted on
//!   the GPU), then timed as chains in `--sweep-reps` interleaved rounds: per plan the median, min and max per call.
//!   `--no-stages` skips the stage table. `--plan` sets the plan of the scan, gate-up and down stages
//!   (default: the picked one; `whole` always runs `moe_joint`'s own pick); the sweep's baseline and byte reference
//!   are always the picked plan.
//! - `--stage NAME`: only that stage's chain, `--reps` times after `--warm` (for an Instruments counter capture).
//!   Names: router-mm, router-tail, act-quant, shared, sort, scan, gate-up, swiglu, down, combine, whole.
//!
//! Takes the GPU test lock with the run's peak memory.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use leo_mlx::moe_nax::{Plan, Sched};
use leo_mlx::{Array, Dtype, eval, ops};
use leo_model::Config;
use leo_model::probe::prefill_moe::{MoeBench, Shape, Stage};
use serde_json::Value;

/// Bytes of one copy of the weights (the experts' 3.6 GB and the rest), rounded up.
const WEIGHT_BYTES: u64 = 3_900_000_000;
/// Bytes of one activation copy at 4096 rows (rows, logits, gate, up, SwiGLU, down, shared), rounded up.
const ACT_BYTES: u64 = 700_000_000;
/// The chains' transients (a few down outputs and links) and the sweep's byte checks.
const WORK_BYTES: u64 = 4_000_000_000;

struct Args {
    routes: Option<PathBuf>,
    set: usize,
    rows: usize,
    zipf_distinct: f64,
    copies: usize,
    acts: usize,
    size: usize,
    reps: usize,
    warm: usize,
    sweep: bool,
    sweep_reps: usize,
    /// The sweep's schedules (with their K step), tile heights, grid layouts and paddings.
    sweep_sched: Vec<(Sched, i32)>,
    sweep_bm: Vec<i32>,
    sweep_gx: Vec<i32>,
    sweep_pad: Vec<i32>,
    /// Skip the stage table (a sweep alone).
    no_stages: bool,
    /// Take the dump's chunks of this many rows (default: the most, full chunks).
    chunk_rows: Option<usize>,
    /// The plan of the scan, gate-up and down stages (default: the picked one).
    plan: Option<Plan>,
    stage: Option<Stage>,
}

fn args() -> Result<Args> {
    let mut a = Args {
        routes: None,
        set: 0,
        rows: 4096,
        zipf_distinct: 276.0,
        copies: 2,
        acts: 2,
        size: 2,
        reps: 5,
        warm: 2,
        sweep: false,
        sweep_reps: 3,
        sweep_sched: vec![
            (Sched::Db, 64),
            (Sched::Staged, 64),
            (Sched::Seg, 64),
            (Sched::Seg, 128),
        ],
        sweep_bm: vec![64, 96, 128],
        sweep_gx: vec![0, 32],
        sweep_pad: vec![0, 8192],
        no_stages: false,
        chunk_rows: None,
        plan: None,
        stage: None,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let flag = v[i].as_str();
        if flag == "--sweep" || flag == "--no-stages" {
            if flag == "--sweep" {
                a.sweep = true;
            } else {
                a.no_stages = true;
            }
            i += 1;
            continue;
        }
        let val = v
            .get(i + 1)
            .with_context(|| format!("{flag}: needs a value"))?;
        let num = || -> Result<usize> { val.parse().with_context(|| format!("{flag} {val}")) };
        let nums = || -> Result<Vec<i32>> {
            val.split(',')
                .map(|x| x.parse().with_context(|| format!("{flag} {val}")))
                .collect()
        };
        match flag {
            "--routes" => a.routes = Some(PathBuf::from(val)),
            "--set" => a.set = num()?,
            "--rows" => a.rows = num()?,
            "--zipf-distinct" => a.zipf_distinct = val.parse()?,
            "--copies" => a.copies = num()?,
            "--acts" => a.acts = num()?,
            "--size" => a.size = num()?,
            "--reps" => a.reps = num()?,
            "--warm" => a.warm = num()?,
            "--sweep-reps" => a.sweep_reps = num()?,
            "--sweep-sched" => {
                a.sweep_sched = val.split(',').map(sched_of).collect::<Result<_>>()?
            }
            "--sweep-bm" => a.sweep_bm = nums()?,
            "--sweep-gx" => a.sweep_gx = nums()?,
            "--sweep-pad" => a.sweep_pad = nums()?,
            "--chunk-rows" => a.chunk_rows = Some(num()?),
            "--plan" => a.plan = Some(parse_plan(val)?),
            "--stage" => {
                a.stage = Some(Stage::parse(val).with_context(|| format!("unknown stage {val}"))?)
            }
            o => bail!("unknown argument {o}"),
        }
        i += 2;
    }
    ensure!(
        a.reps >= 1 && a.copies >= 1 && a.acts >= 1,
        "--reps, --copies and --acts need at least 1"
    );
    Ok(a)
}

/// A plan as `SCHED,BM,GX,PAD` (SCHED: db, staged, seg64 or seg128).
fn parse_plan(v: &str) -> Result<Plan> {
    let f: Vec<&str> = v.split(',').collect();
    ensure!(f.len() == 4, "--plan {v}: SCHED,BM,GX,PAD");
    let (sched, bk) = sched_of(f[0])?;
    Ok(Plan {
        sched,
        bm: f[1].parse()?,
        bk,
        gx: f[2].parse()?,
        pad: f[3].parse()?,
    })
}

/// A schedule name and its K step.
fn sched_of(s: &str) -> Result<(Sched, i32)> {
    Ok(match s {
        "db" => (Sched::Db, 64),
        "staged" => (Sched::Staged, 64),
        "seg64" => (Sched::Seg, 64),
        "seg128" => (Sched::Seg, 128),
        o => bail!("schedule {o}: db, staged, seg64 or seg128"),
    })
}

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
}

/// One layer's synthetic routes: per token `topk` distinct experts by Gumbel top-k over Zipf(`s`) weights on a random
/// permutation of the experts (ids rows x topk, token-major).
fn zipf_layer(rng: &mut Rng, rows: usize, sh: &Shape, s: f64) -> Vec<u32> {
    let e = sh.n_experts;
    let mut perm: Vec<usize> = (0..e).collect();
    for i in (1..e).rev() {
        perm.swap(i, (rng.next() % (i as u64 + 1)) as usize);
    }
    let logw: Vec<f64> = (0..e).map(|x| -s * ((perm[x] + 1) as f64).ln()).collect();
    let mut ids = Vec::with_capacity(rows * sh.topk);
    let mut keys: Vec<(f64, u32)> = vec![(0.0, 0); e];
    for _ in 0..rows {
        for (x, k) in keys.iter_mut().enumerate() {
            *k = (logw[x] - (-rng.unit().ln()).ln(), x as u32);
        }
        keys.select_nth_unstable_by(sh.topk - 1, |a, b| b.0.total_cmp(&a.0));
        ids.extend(keys[..sh.topk].iter().map(|k| k.1));
    }
    ids
}

fn distinct(ids: &[u32], n_experts: usize) -> usize {
    let mut seen = vec![false; n_experts];
    ids.iter().for_each(|&e| seen[e as usize] = true);
    seen.iter().filter(|&&s| s).count()
}

/// Synthetic routes of every layer, the Zipf exponent bisected so a layer touches about `target` experts.
fn zipf_routes(rows: usize, sh: &Shape, target: f64) -> Vec<Vec<u32>> {
    let (mut lo, mut hi) = (0.0f64, 4.0f64);
    for i in 0..16 {
        let s = (lo + hi) / 2.0;
        let mut rng = Rng(0x7a69_7066 + i);
        let d: f64 = (0..2)
            .map(|_| distinct(&zipf_layer(&mut rng, rows, sh, s), sh.n_experts) as f64)
            .sum::<f64>()
            / 2.0;
        if d > target { lo = s } else { hi = s }
    }
    let s = (lo + hi) / 2.0;
    println!(
        "# synthetic routes: Zipf exponent {s:.3} (target {target} distinct experts per layer)"
    );
    let mut rng = Rng(0x726f_7574_6573);
    (0..sh.layers)
        .map(|_| zipf_layer(&mut rng, rows, sh, s))
        .collect()
}

/// A dumped chunk's layers: layer -> (file, rows).
type Layers = BTreeMap<usize, (String, usize)>;
/// A dumped chunk's key: (collective, prompt rows, ctx, chunk).
type ChunkKey = (String, u64, u64, u64);

/// The routes of one chunk of a `--dump-routes` directory: its rows and the ids per layer. The candidates are the
/// complete chunks (every layer) of `rows` rows (default: the most, full chunks), duplicates dropped (prompts that
/// share a head route their first chunk alike); `set` picks one.
fn dumped_routes(
    dir: &Path,
    set: usize,
    rows: Option<usize>,
    sh: &Shape,
) -> Result<(usize, Vec<Vec<u32>>)> {
    let path = dir.join("index.json");
    let index: Value = serde_json::from_slice(
        &std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?,
    )?;
    let entries = index["entries"]
        .as_array()
        .context("index.json: no entries")?;
    // (collective, prompt rows, ctx, chunk) -> layer -> (file, rows)
    let mut sets: BTreeMap<ChunkKey, Layers> = BTreeMap::new();
    for e in entries {
        let s = |k: &str| {
            e[k].as_str()
                .map(str::to_string)
                .context(format!("entry {k}"))
        };
        let n = |k: &str| e[k].as_u64().context(format!("entry {k}"));
        ensure!(
            n("topk")? as usize == sh.topk,
            "{}: topk {} (the model's {})",
            s("file")?,
            n("topk")?,
            sh.topk
        );
        sets.entry((s("collective")?, n("prompt_rows")?, n("ctx")?, n("chunk")?))
            .or_default()
            .insert(n("layer")? as usize, (s("file")?, n("rows")? as usize));
    }
    let complete: Vec<_> = sets
        .into_iter()
        .filter(|(_, layers)| layers.len() == sh.layers)
        .collect();
    let rows_of = |l: &Layers| l.values().map(|v| v.1).max().unwrap_or(0);
    let want = match rows {
        Some(r) => r,
        None => complete
            .iter()
            .map(|(_, l)| rows_of(l))
            .max()
            .context("no complete chunk in the dump")?,
    };
    let read = |layers: &Layers| {
        layers
            .values()
            .map(|(file, rows)| {
                let b = std::fs::read(dir.join(file)).with_context(|| format!("reading {file}"))?;
                ensure!(
                    *rows == want && b.len() == rows * sh.topk * 4,
                    "{file}: {} bytes",
                    b.len()
                );
                Ok(b.chunks(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                    .collect())
            })
            .collect::<Result<Vec<Vec<u32>>>>()
    };
    let mut unique: Vec<(&ChunkKey, Vec<Vec<u32>>)> = Vec::new();
    for (key, layers) in complete.iter().filter(|(_, l)| rows_of(l) == want) {
        let ids = read(layers)?;
        if !unique.iter().any(|u| u.1 == ids) {
            unique.push((key, ids));
        }
    }
    let n = unique.len();
    ensure!(
        set < n,
        "--set {set}: {n} distinct chunks of {want} rows in {}",
        dir.display()
    );
    let (key, ids) = unique.swap_remove(set);
    println!(
        "# routes: {n} distinct chunks of {want} rows through all {} layers in {}; set {set}: {} P{} ctx{} chunk {}",
        sh.layers,
        dir.display(),
        key.0,
        key.1,
        key.2,
        key.3
    );
    Ok((want, ids))
}

/// Expert-sorted route counts per layer.
fn counts(ids: &[u32], n_experts: usize) -> Vec<i64> {
    let mut c = vec![0i64; n_experts];
    ids.iter().for_each(|&e| c[e as usize] += 1);
    c
}

/// Tile accounting per tile height, means (and the max of tiles per distinct expert) over the layers.
fn tiles(routes: &[Vec<u32>], sh: &Shape) {
    let cs: Vec<Vec<i64>> = routes.iter().map(|r| counts(r, sh.n_experts)).collect();
    let n = cs.len() as f64;
    let mean = |f: &dyn Fn(&[i64]) -> f64| cs.iter().map(|c| f(c)).sum::<f64>() / n;
    let dist = |c: &[i64]| c.iter().filter(|&&x| x > 0).count() as f64;
    let ds: Vec<f64> = cs.iter().map(|c| dist(c)).collect();
    let maxc = cs.iter().map(|c| *c.iter().max().unwrap()).max().unwrap();
    println!(
        "\n## routes: {} layers, distinct experts mean {:.1} min {} max {}, routes per distinct expert {:.1}, most on one expert {maxc}",
        cs.len(),
        mean(&dist),
        ds.iter().copied().fold(f64::MAX, f64::min),
        ds.iter().copied().fold(0.0, f64::max),
        mean(&|c| c.iter().sum::<i64>() as f64 / dist(c)),
    );
    println!(
        "\n| tile rows | tiles | full | partial | padded rows % | empty 16-row fragments | tiles / distinct (mean, max) |\n|---|---|---|---|---|---|---|"
    );
    for bm in [64i64, 96, 128] {
        let t = |c: &[i64]| c.iter().map(|&x| (x + bm - 1) / bm).sum::<i64>() as f64;
        let ratio: Vec<f64> = cs.iter().map(|c| t(c) / dist(c)).collect();
        println!(
            "| {bm} | {:.1} | {:.1} | {:.1} | {:.2} | {:.1} | {:.3}, {:.3} |",
            mean(&t),
            mean(&|c| c.iter().map(|&x| x / bm).sum::<i64>() as f64),
            mean(&|c| c.iter().filter(|&&x| x % bm != 0).count() as f64),
            mean(
                &|c| 100.0 * (t(c) * bm as f64 - c.iter().sum::<i64>() as f64)
                    / c.iter().sum::<i64>() as f64
            ),
            mean(&|c| c
                .iter()
                .map(|&x| (x + bm - 1) / bm * bm / 16 - (x + 15) / 16)
                .sum::<i64>() as f64),
            ratio.iter().sum::<f64>() / n,
            ratio.iter().copied().fold(0.0, f64::max),
        );
    }
}

/// Analytic bytes and FLOPs of one call of `stage` (see the module doc) at `l` rows with `n` distinct experts.
fn cost(stage: Stage, sh: &Shape, l: f64, n: f64) -> (f64, f64) {
    let (d, i, e) = (sh.dim as f64, sh.inter as f64, sh.n_experts as f64);
    let r = l * sh.topk as f64;
    // MXFP4: half a byte per value and a scale per 32; MXFP8: a byte and a scale per 32
    let (fp4, fp8) = (0.5 + 1.0 / 32.0, 1.0 + 1.0 / 32.0);
    match stage {
        // from a third of dim rows on, one kernel: x and the weight read, the logits written
        Stage::RouterMm if 3.0 * l > d => {
            (2.0 * l * d + 2.0 * e * d + 4.0 * l * e, 2.0 * l * d * e)
        }
        // x read, cast to f32 (write, read), the weight's cast likewise, the logits written and divided
        Stage::RouterMm => (
            2.0 * l * d + 8.0 * l * d + 2.0 * e * d + 8.0 * e * d + 12.0 * l * e,
            2.0 * l * d * e,
        ),
        // the logits read
        Stage::RouterTail => (4.0 * l * e, 0.0),
        Stage::ActQuant => (4.0 * l * d, 0.0),
        // weights, q read by two projections, gate and up written, SwiGLU, its output read, the output written
        Stage::Shared => (
            3.0 * i * d * fp8 + 4.0 * l * d + 4.0 * l * i + 6.0 * l * i + 2.0 * l * i + 2.0 * l * d,
            6.0 * l * d * i,
        ),
        // an argsort of u32 [R], then the scatter: three arrays read, four written
        Stage::Sort => (36.0 * r, 0.0),
        Stage::Scan => (4.0 * r, 0.0),
        Stage::GateUp => (
            2.0 * n * i * d * fp4 + 2.0 * r * d + 4.0 * r * i,
            4.0 * r * d * i,
        ),
        Stage::Swiglu => (6.0 * r * i + 4.0 * r, 0.0),
        Stage::Down => (n * i * d * fp4 + 2.0 * r * i + 2.0 * r * d, 2.0 * r * d * i),
        Stage::Combine => (2.0 * r * d + 4.0 * r + 4.0 * l * d, 0.0),
        Stage::Whole => Stage::ALL[..10]
            .iter()
            .map(|&s| cost(s, sh, l, n))
            .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1)),
    }
}

fn marking() -> bool {
    std::env::var("LEO_TIMELINE").is_ok_and(|v| v == "1")
        && std::env::var_os("LEO_RUN_DIR").is_some()
}

/// The timed evaluations so far: (label, wall ms, timeline start and end ns).
#[derive(Default)]
struct Timings(Vec<(String, f64, u64, u64)>);

impl Timings {
    /// `warm` + `reps` evaluations of `build`'s outputs (built before each, untimed); returns the reps' median wall ms.
    fn time(
        &mut self,
        label: &str,
        warm: usize,
        reps: usize,
        mut build: impl FnMut() -> Result<Vec<Array>>,
    ) -> Result<f64> {
        let mut walls = Vec::with_capacity(reps);
        for i in 0..warm + reps {
            let out = build()?;
            let n0 = leo_tp::engram::now_ns();
            let t0 = Instant::now();
            eval(&out.iter().collect::<Vec<_>>())?;
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let n1 = leo_tp::engram::now_ns();
            if i >= warm {
                walls.push(ms);
                self.0.push((label.to_string(), ms, n0, n1));
            }
        }
        Ok(median(walls))
    }

    /// Per label, the GPU-busy ms of each of its evaluations: the union of the timeline's command buffers within it.
    /// None without the timeline.
    fn gpu(&self) -> Result<Option<HashMap<String, Vec<f64>>>> {
        if !marking() {
            return Ok(None);
        }
        let dir = PathBuf::from(std::env::var_os("LEO_RUN_DIR").context("LEO_RUN_DIR")?);
        let marks: String = self
            .0
            .iter()
            .map(|(l, _, a, b)| {
                format!(
                    "{}\n",
                    serde_json::json!({"label": l, "start_ns": a, "end_ns": b})
                )
            })
            .collect();
        std::fs::write(dir.join("bench-marks.jsonl"), marks)?;
        leo_mlx_sys::tp::ffi::timeline_flush();
        let path = dir.join("native-timeline.jsonl");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let mut cbs: Vec<(u64, u64)> = text
            .lines()
            .filter(|l| l.contains("\"gpu_command_buffer\""))
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter_map(|v| Some((v["start_ns"].as_u64()?, v["end_ns"].as_u64()?)))
            .filter(|&(a, b)| a > 0 && b > a)
            .collect();
        cbs.sort_unstable();
        let mut per: HashMap<String, Vec<f64>> = HashMap::new();
        for (label, _, a, b) in &self.0 {
            let (mut busy, mut until) = (0u64, *a);
            for &(s, e) in cbs.iter().filter(|&&(s, e)| e > *a && s < *b) {
                let (s, e) = (s.max(until), e.min(*b));
                if e > s {
                    busy += e - s;
                    until = e;
                }
            }
            per.entry(label.clone())
                .or_default()
                .push(busy as f64 / 1e6);
        }
        Ok(Some(per))
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The sweep's plans: every combination of `a`'s schedules, tile heights, grid layouts and paddings.
fn plans(a: &Args) -> Vec<Plan> {
    let mut v = Vec::new();
    for &(sched, bk) in &a.sweep_sched {
        for &bm in &a.sweep_bm {
            for &gx in &a.sweep_gx {
                for &pad in &a.sweep_pad {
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

/// The elements of `a` and `b` (bf16, same shape) whose bits differ, counted on the GPU (lazy: i32 []).
fn ndiff(a: &Array, b: &Array) -> Result<Array> {
    let ne = ops::not_equal(&ops::view(a, Dtype::U16)?, &ops::view(b, Dtype::U16)?)?;
    // flattened: a sum over no axes reduces nothing
    ops::sum(
        &ops::astype(&ops::reshape(&ne, &[-1])?, Dtype::I32)?,
        &[0],
        false,
    )
}

fn main() -> Result<()> {
    let a = args()?;
    let peak = a.copies as u64 * WEIGHT_BYTES + a.acts as u64 * ACT_BYTES + WORK_BYTES;
    let _g = leo_mlx::test::gpu_lock_for(peak);
    let stamp = std::process::Command::new("date")
        .args(["-u", "+%Y-%m-%dT%H:%M:%SZ"])
        .output()?;
    println!(
        "# prefill_moe_bench {}: TP size {}, {} weight copies, {} activation copies, reps {} warm {}",
        String::from_utf8_lossy(&stamp.stdout).trim(),
        a.size,
        a.copies,
        a.acts,
        a.reps,
        a.warm
    );
    let cfg = Config::from_dir(&leo_paths::Paths::from_env()?.model_meta())?;
    let t0 = Instant::now();
    let b = MoeBench::synthetic(&cfg, a.size, a.copies, 0x6d6f_6562)?;
    let sh = b.shape();
    println!(
        "# weights built in {:.1} s: {} layers, {} experts, top-{}, dim {}, inter {} per rank",
        t0.elapsed().as_secs_f64(),
        sh.layers,
        sh.n_experts,
        sh.topk,
        sh.dim,
        sh.inter
    );
    let (rows, routes) = match &a.routes {
        Some(dir) => dumped_routes(dir, a.set, a.chunk_rows, &sh)?,
        None => (a.rows, zipf_routes(a.rows, &sh, a.zipf_distinct)),
    };
    let p = b.prepare(rows, &routes, a.acts, 0x6163_7473, a.plan)?;
    println!(
        "# {rows} rows per chunk, plan {} ({}; `whole` runs the pick {})",
        p.plan().describe(),
        if a.plan.is_some() { "--plan" } else { "picked" },
        b.picked(rows).describe()
    );
    let mut t = Timings::default();
    let layers = sh.layers as f64;

    if let Some(stage) = a.stage {
        let ms = t.time(stage.name(), a.warm, a.reps, || b.chain(&p, stage, false))?;
        println!(
            "{}: {:.3} ms per call (wall, median of {} chains of {} layers)",
            stage.name(),
            ms / layers,
            a.reps,
            sh.layers
        );
        if let Some(g) = t.gpu()? {
            println!(
                "{}: {:.3} ms per call (GPU busy)",
                stage.name(),
                median(g[stage.name()].clone()) / layers
            );
        }
        return Ok(());
    }

    tiles(&routes, &sh);
    let n_mean = routes
        .iter()
        .map(|r| distinct(r, sh.n_experts) as f64)
        .sum::<f64>()
        / routes.len() as f64;
    let mut walls = Vec::new();
    for stage in Stage::ALL.into_iter().filter(|_| !a.no_stages) {
        let link = t.time(&format!("link {}", stage.name()), a.warm, a.reps, || {
            b.chain(&p, stage, true)
        })?;
        let wall = t.time(stage.name(), a.warm, a.reps, || b.chain(&p, stage, false))?;
        walls.push((stage, wall, link));
    }
    // The sweep: every plan byte-checked against the picked plan on every layer, then timed in interleaved rounds
    // (one chain of each plan per round, after one warm-up chain each), so drift hits every plan alike.
    let pick = b.picked(rows);
    let mut sweep: Vec<(Plan, String, Vec<f64>, i64)> = Vec::new();
    if a.sweep {
        // the checker's own check: the picked plan's output against zeros differs
        let out = b.experts_of(&p, 0, pick)?;
        let zero = ops::zeros(&out.shape(), Dtype::BF16)?;
        let n = ndiff(&out, &zero)?;
        eval(&[&n])?;
        ensure!(
            n.to_vec::<i32>()?[0] > 0,
            "the byte check finds no difference from zeros"
        );
        let mut all = plans(&a);
        if !all.contains(&pick) {
            all.insert(0, pick);
        }
        for plan in all {
            // eight layers per evaluation: each holds both outputs of its layers until the counts are read
            let mut bad = 0i64;
            for l0 in (0..sh.layers).step_by(8) {
                let counts = (l0..(l0 + 8).min(sh.layers))
                    .map(|l| ndiff(&b.experts_of(&p, l, plan)?, &b.experts_of(&p, l, pick)?))
                    .collect::<Result<Vec<_>>>()?;
                eval(&counts.iter().collect::<Vec<_>>())?;
                for c in &counts {
                    bad += i64::from(c.to_vec::<i32>()?[0]);
                }
            }
            let label = format!("experts {}", plan.describe());
            let warm = b.experts_chain(&p, plan)?;
            eval(&warm.iter().collect::<Vec<_>>())?;
            sweep.push((plan, label, Vec::new(), bad));
        }
        for _ in 0..a.sweep_reps {
            for s in &mut sweep {
                let plan = s.0;
                s.2.push(t.time(&s.1, 0, 1, || b.experts_chain(&p, plan))?);
            }
        }
    }
    let gpu = t.gpu()?;
    let g = |label: &str| gpu.as_ref().map(|g| median(g[label].clone()) / layers);

    if !walls.is_empty() {
        println!(
            "\n## stages per call (one layer, {rows} rows, {n_mean:.1} distinct experts mean): ms are medians over {} chains of {} layers; bytes and FLOPs analytic\n",
            a.reps, sh.layers
        );
        println!(
            "| stage | wall ms | link ms | net wall ms | GPU ms | link GPU ms | net GPU ms | MB | GB/s | GFLOP | TF/s |"
        );
        println!("|---|---|---|---|---|---|---|---|---|---|---|");
    }
    let mut sum = (0.0, 0.0);
    let mut whole = (0.0, 0.0);
    for (stage, wall, link) in &walls {
        let (wall, link) = (wall / layers, link / layers);
        let (gs, gl) = (g(stage.name()), g(&format!("link {}", stage.name())));
        let net_g = gs.zip(gl).map(|(s, l)| s - l);
        let net = net_g.unwrap_or(wall - link);
        let (by, fl) = cost(*stage, &sh, rows as f64, n_mean);
        let f = |x: Option<f64>| x.map_or("-".into(), |x| format!("{x:.3}"));
        println!(
            "| {} | {wall:.3} | {link:.3} | {:.3} | {} | {} | {} | {:.1} | {:.0} | {:.1} | {} |",
            stage.name(),
            wall - link,
            f(gs),
            f(gl),
            f(net_g),
            by / 1e6,
            by / 1e9 / (net * 1e-3),
            fl / 1e9,
            if fl > 0.0 {
                format!("{:.1}", fl / 1e12 / (net * 1e-3))
            } else {
                "-".into()
            },
        );
        let pair = (wall - link, net_g.unwrap_or(f64::NAN));
        if *stage == Stage::Whole {
            whole = pair;
        } else {
            sum = (sum.0 + pair.0, sum.1 + pair.1);
        }
    }
    if !walls.is_empty() {
        println!(
            "| sum of steps | | | {:.3} | | | {:.3} | | | | |",
            sum.0, sum.1
        );
        println!(
            "| whole - sum | | | {:.3} | | | {:.3} | | | | |",
            whole.0 - sum.0,
            whole.1 - sum.1
        );
    }

    if !sweep.is_empty() {
        // per plan: the reps' per-call ms (GPU busy with the timeline, else wall), sorted
        let per_call = |s: &(Plan, String, Vec<f64>, i64)| -> Vec<f64> {
            let mut v: Vec<f64> = match &gpu {
                Some(g) => g[&s.1].iter().map(|x| x / layers).collect(),
                None => s.2.iter().map(|x| x / layers).collect(),
            };
            v.sort_by(f64::total_cmp);
            v
        };
        let base = median(per_call(
            sweep
                .iter()
                .find(|s| s.0 == pick)
                .context("the picked plan is not in the sweep")?,
        ));
        println!(
            "\n## plan sweep: routed experts (scan, gate+up, SwiGLU, down) per call, {} ms over {} interleaved rounds; bytes checked on all {} layers against the picked plan\n",
            if gpu.is_some() { "GPU-busy" } else { "wall" },
            a.sweep_reps,
            sh.layers
        );
        println!(
            "| plan | median ms | min | max | vs picked ms | vs picked % | elements differing |\n|---|---|---|---|---|---|---|"
        );
        for s in &sweep {
            let v = per_call(s);
            let m = median(v.clone());
            println!(
                "| {}{} | {m:.3} | {:.3} | {:.3} | {:+.3} | {:+.1} | {} |",
                s.0.describe(),
                if s.0 == pick { " (picked)" } else { "" },
                v[0],
                v[v.len() - 1],
                m - base,
                100.0 * (m / base - 1.0),
                s.3
            );
        }
        ensure!(
            sweep.iter().all(|s| s.3 == 0),
            "a plan's bytes differ from the picked plan's"
        );
    }
    Ok(())
}
