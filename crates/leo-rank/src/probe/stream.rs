//! Sustained bandwidth on one GPU, measured by blocking MLX eval. Synthetic inputs are initialized
//! once on the GPU; the weight pass reads the model's existing no-copy expert weights and scales.

use std::time::Instant;

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, eval, ops};
use leo_shm::holder;
use leo_weights::WeightSource;
use serde_json::{Value, json};

use super::{Common, Sink};
use crate::rank::{Rank, min_on_ranks};

const GB: u64 = 1_000_000_000;
const VECTOR_BYTES: u64 = 16;
const MIN_FREE: u64 = 24 * GB;
// Allow for the reduction partials, scalar buffers, page rounding and small driver allocations.
const SCRATCH: u64 = 64 * 1024 * 1024;

#[derive(clap::Args)]
pub struct Args {
    #[command(flatten)]
    pub common: Common,
    /// Synthetic input sizes, in decimal GB (comma separated). A size whose input and copy would leave less than
    /// 24 GB available on any rank is skipped (a `skipped` case line), not run.
    #[arg(long, value_delimiter = ',', default_value = "1,4,8")]
    sizes_gb: Vec<u64>,
    /// Read every routed expert's weights and scales from these first layers (0 disables).
    #[arg(long, default_value_t = 10)]
    weight_layers: usize,
}

#[derive(Clone, Copy)]
struct Launch {
    threads: u32,
    groups: u32,
}

const LAUNCHES: [Launch; 4] = [
    Launch {
        threads: 128,
        groups: 1024,
    },
    Launch {
        threads: 256,
        groups: 1024,
    },
    Launch {
        threads: 256,
        groups: 4096,
    },
    Launch {
        threads: 512,
        groups: 4096,
    },
];

// Each group reads a disjoint contiguous span; each SIMD group accesses consecutive uint4s
// at each iteration. A reduction of the four independent accumulators is done after the loop.
const READ: &str = r"
    const device uint4* data = reinterpret_cast<const device uint4*>(x);
    const uint size = n[0];
    const uint count = (size - 1) / threadgroups_per_grid.x + 1;
    const uint start = threadgroup_position_in_grid.x * count;
    const uint end = min(start + count, size);
    const uint lid = thread_position_in_threadgroup.x;
    uint4 acc = uint4(0);
    for (uint i = start + lid; i < end; i += threads_per_threadgroup.x) {
        acc += data[i];
    }
    uint sum = simd_sum(acc.x + acc.y + acc.z + acc.w);
    threadgroup uint partial[32];
    if (thread_index_in_simdgroup == 0) {
        partial[simdgroup_index_in_threadgroup] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup_index_in_threadgroup == 0) {
        sum = simd_sum(lid < simdgroups_per_threadgroup ? partial[lid] : 0u);
        if (lid == 0) {
            out[threadgroup_position_in_grid.x] = sum;
        }
    }
";

const COPY: &str = r"
    const device uint4* src = reinterpret_cast<const device uint4*>(x);
    device uint4* dst = reinterpret_cast<device uint4*>(out);
    const uint size = n[0];
    const uint count = (size - 1) / threadgroups_per_grid.x + 1;
    const uint start = threadgroup_position_in_grid.x * count;
    const uint end = min(start + count, size);
    for (uint i = start + thread_position_in_threadgroup.x; i < end;
         i += threads_per_threadgroup.x) {
        dst[i] = src[i];
    }
";

const FILL: &str = r"
    device uint4* dst = reinterpret_cast<device uint4*>(out);
    for (uint i = thread_position_in_grid.x; i < n[0];
         i += threadgroups_per_grid.x * threads_per_threadgroup.x) {
        // Nonuniform, nonzero data; materialize every page without a CPU-side input copy.
        dst[i] = uint4(i, i ^ 0x12345678u, i * 1664525u + 1013904223u, ~i);
    }
";

struct Kernels {
    read: MetalKernel,
    copy: MetalKernel,
    fill: MetalKernel,
}

impl Kernels {
    fn new() -> Result<Self> {
        Ok(Self {
            read: MetalKernel::new(
                "leo_stream_read",
                &["x", "n"],
                &["out"],
                READ,
                "",
                true,
                false,
            )?,
            copy: MetalKernel::new(
                "leo_stream_copy",
                &["x", "n"],
                &["out"],
                COPY,
                "",
                true,
                false,
            )?,
            fill: MetalKernel::new("leo_stream_fill", &["n"], &["out"], FILL, "", true, false)?,
        })
    }
}

impl Launch {
    fn call(self, k: &MetalKernel, inputs: &[&Array], shape: &[i32]) -> Result<Array> {
        k.call(&KernelCall {
            inputs,
            template: &[],
            grid: [self.threads * self.groups, 1, 1],
            threadgroup: [self.threads, 1, 1],
            out_shapes: &[shape],
            out_dtypes: &[Dtype::U32],
            init_value: None,
        })?
        .pop()
        .context("bandwidth kernel returned no output")
    }
}

struct Input<'a> {
    data: &'a Array,
    vectors: Array,
    bytes: u64,
}

impl<'a> Input<'a> {
    fn new(data: &'a Array) -> Result<Self> {
        let bytes = data
            .shape()
            .iter()
            .fold(data.dtype().size() as u64, |n, &d| n * d as u64);
        let n = vector_count(bytes)?;
        Ok(Self {
            data,
            vectors: scalar_count(n),
            bytes,
        })
    }

    fn read(&self, k: &Kernels, launch: Launch) -> Result<Array> {
        launch.call(
            &k.read,
            &[self.data, &self.vectors],
            &[launch.groups as i32],
        )
    }

    fn copy(&self, k: &Kernels, launch: Launch) -> Result<Array> {
        launch.call(&k.copy, &[self.data, &self.vectors], &self.data.shape())
    }
}

fn vector_count(bytes: u64) -> Result<i32> {
    ensure!(
        bytes > 0 && bytes.is_multiple_of(VECTOR_BYTES),
        "{bytes} bytes is not a positive multiple of {VECTOR_BYTES}"
    );
    (bytes / VECTOR_BYTES)
        .try_into()
        .context("buffer too large for the stream kernel")
}

fn scalar_count(vectors: i32) -> Array {
    Array::from_slice(&[vectors as u32], &[1])
}

/// The input and one whole copy of a synthetic case can be live at once.
fn synthetic_need(bytes: u64) -> u64 {
    bytes.saturating_mul(2).saturating_add(SCRATCH)
}

/// Whether a synthetic size fits with 24 GB left of `available`.
fn fits(available: u64, bytes: u64) -> bool {
    holder::leaves_min_free(available, synthetic_need(bytes), MIN_FREE)
}

fn check_headroom(extra: u64) -> Result<()> {
    let available = holder::available_bytes();
    ensure!(
        holder::leaves_min_free(available, extra, MIN_FREE),
        "stream needs {:.2} GB with 24 GB left available (only {:.2} GB available)",
        extra as f64 / GB as f64,
        available as f64 / GB as f64
    );
    Ok(())
}

/// The record of a synthetic size skipped because it does not fit the headroom on some rank (`available`: the
/// smallest available memory over the ranks).
fn skipped(bytes: u64, available: u64) -> Value {
    json!({
        "source": "synthetic",
        "kernel": "skipped",
        "bytes_read": bytes,
        "need_bytes": synthetic_need(bytes),
        "available_bytes": available,
        "min_free_bytes": MIN_FREE,
        "skipped": true,
    })
}

impl Common {
    // Always do one untimed pass, so compilation, first use of input pages and allocation of
    // the first copy buffer don't dominate a case even if --warmup=0.
    fn stream_warmup(&self) -> usize {
        self.warmup.max(1)
    }
}

struct Case<'a> {
    source: &'a str,
    kernel: &'a str,
    bytes_read: u64,
    bytes_written: u64,
    launch: Option<Launch>,
    weight_layers: Option<usize>,
    inputs: usize,
}

impl Case<'_> {
    fn measure(&self, a: &Common, build: impl Fn() -> Result<Vec<Array>>) -> Result<Value> {
        let mut rates = Vec::with_capacity(a.reps);
        for i in 0..a.stream_warmup().saturating_add(a.reps) {
            let results = build()?;
            let refs: Vec<_> = results.iter().collect();
            let start = Instant::now();
            eval(&refs)?;
            if i >= a.stream_warmup() {
                rates.push(
                    (self.bytes_read + self.bytes_written) as f64
                        / GB as f64
                        / start.elapsed().as_secs_f64(),
                );
            }
        }
        rates.sort_unstable_by(f64::total_cmp);
        let median = (rates[(rates.len() - 1) / 2] + rates[rates.len() / 2]) / 2.0;
        Ok(json!({
            "source": self.source,
            "kernel": self.kernel,
            "bytes_read": self.bytes_read,
            // Count useful bulk traffic only, not the small reduction partials or scalar outputs.
            "bytes_written": self.bytes_written,
            "threads_per_group": self.launch.map(|l| l.threads),
            "threadgroups": self.launch.map(|l| l.groups),
            "weight_layers": self.weight_layers,
            "inputs": self.inputs,
            "warmup": a.stream_warmup(),
            "reps": a.reps,
            "gb_s_p50": median,
            "gb_s_max": rates[rates.len() - 1],
        }))
    }
}

fn synthetic(
    k: &Kernels,
    a: &Common,
    bytes: u64,
    mut record: impl FnMut(&str, Value) -> Result<()>,
) -> Result<()> {
    let vectors = vector_count(bytes)?;
    // The input and one whole copy can be live at once. Check before creating either.
    check_headroom(synthetic_need(bytes))?;
    let data = LAUNCHES[2].call(&k.fill, &[&scalar_count(vectors)], &[vectors, 4])?;
    eval(&[&data])?;
    let x = Input::new(&data)?;
    let mut case = Case {
        source: "synthetic",
        kernel: "mlx-sum",
        bytes_read: bytes,
        bytes_written: 0,
        launch: None,
        weight_layers: None,
        inputs: 1,
    };
    record(
        &format!("synthetic/{bytes}/mlx-sum"),
        case.measure(a, || Ok(vec![ops::sum(&data, &[0, 1], false)?]))?,
    )?;
    for copy in [false, true] {
        case.kernel = if copy { "copy" } else { "read" };
        case.bytes_written = if copy { bytes } else { 0 };
        for l in LAUNCHES {
            case.launch = Some(l);
            let key = format!(
                "synthetic/{bytes}/{}/{}/{}",
                case.kernel, l.threads, l.groups
            );
            record(
                &key,
                case.measure(a, || {
                    Ok(vec![if copy { x.copy(k, l)? } else { x.read(k, l)? }])
                })?,
            )?;
        }
    }
    Ok(())
}

/// The weight pass reads a resident segment's weights, not a copy loaded from the files.
fn check_weights(weights: &dyn WeightSource, layers: usize) -> Result<()> {
    ensure!(
        layers == 0 || weights.segment_bytes().is_some(),
        "the weight pass needs weights from a resident segment: `leoctl hold`, then run under `leoctl acquire --shm \
         attach`; or --weight-layers 0"
    );
    Ok(())
}

pub fn run(rank: &Rank, a: &Args, sink: &mut Sink) -> Result<()> {
    ensure!(a.common.reps > 0, "--reps must be positive");
    ensure!(
        a.weight_layers <= rank.model.layers.len(),
        "--weight-layers exceeds model depth"
    );
    check_weights(rank.weights.as_ref(), a.weight_layers)?;
    let k = Kernels::new()?;
    for &gb in &a.sizes_gb {
        let bytes = gb
            .checked_mul(GB)
            .context("synthetic size overflows bytes")?;
        // Every rank takes the same decision (the ranks must run the same cases): the smallest available memory.
        let available = min_on_ranks(&rank.tp, holder::available_bytes())?;
        if !fits(available, bytes) {
            tracing::warn!(
                "probe stream: skipping {gb} GB: needs {:.2} GB with 24 GB left available (only {:.2} GB on the \
                 tightest rank)",
                synthetic_need(bytes) as f64 / GB as f64,
                available as f64 / GB as f64
            );
            sink.case(
                &format!("synthetic/{bytes}/skipped"),
                skipped(bytes, available),
            )?;
            continue;
        }
        synthetic(&k, &a.common, bytes, |key, row| sink.case(key, row))?;
    }
    if a.weight_layers > 0 {
        check_headroom(SCRATCH)?;
        let mut inputs = Vec::new();
        for l in &rank.model.layers[..a.weight_layers] {
            for p in [&l.ffn.experts_w1, &l.ffn.experts_w3, &l.ffn.experts_w2] {
                inputs.push(Input::new(&p.weight)?);
                inputs.push(Input::new(&p.scales)?);
            }
        }
        for l in LAUNCHES {
            let case = Case {
                source: "resident-experts",
                kernel: "read",
                bytes_read: inputs.iter().map(|x| x.bytes).sum(),
                bytes_written: 0,
                launch: Some(l),
                weight_layers: Some(a.weight_layers),
                inputs: inputs.len(),
            };
            sink.case(
                &format!(
                    "resident-experts/{}/{}/{}",
                    a.weight_layers, l.threads, l.groups
                ),
                case.measure(&a.common, || inputs.iter().map(|x| x.read(&k, l)).collect())?,
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_that_miss_the_headroom_are_skipped() {
        // The session's case: 55.46 GB available, so 16 GB (32 GB live) is skipped and 8 GB runs.
        let available = 55_460_000_000;
        assert!(fits(available, GB));
        assert!(fits(available, 8 * GB));
        assert!(!fits(available, 16 * GB));
        assert!(!fits(u64::MAX / 2, u64::MAX));
        let row = skipped(16 * GB, available);
        assert_eq!(row["skipped"], true);
        assert_eq!(row["need_bytes"], 32 * GB + SCRATCH);
        assert_eq!(row["available_bytes"], available);
    }

    /// Weights whose segment has this size (None: files).
    struct Weights(Option<u64>);

    impl WeightSource for Weights {
        fn get(&self, name: &str) -> Result<Array> {
            anyhow::bail!("{name}: the check loads no weight")
        }

        fn layout_sha(&self) -> [u8; 32] {
            [0; 32]
        }

        fn segment_bytes(&self) -> Option<u64> {
            self.0
        }
    }

    #[test]
    fn the_weight_pass_needs_a_segment() {
        check_weights(&Weights(Some(160 * GB)), 10).unwrap();
        check_weights(&Weights(None), 0).unwrap();
        let e = check_weights(&Weights(None), 10).unwrap_err().to_string();
        for want in [
            "`leoctl hold`",
            "`leoctl acquire --shm attach`",
            "--weight-layers 0",
        ] {
            assert!(e.contains(want), "{want:?} missing in {e}");
        }
    }

    #[test]
    fn small_buffer_matches_cpu() -> Result<()> {
        let _gpu = leo_mlx::test::gpu_lock();
        let k = Kernels::new()?;
        let launch = Launch {
            threads: 64,
            groups: 8,
        };
        let n = 3457;
        let data = launch.call(&k.fill, &[&scalar_count(n)], &[n, 4])?;
        let cpu: Vec<u32> = (0..n as u32)
            .flat_map(|i| {
                [
                    i,
                    i ^ 0x12345678,
                    i.wrapping_mul(1664525).wrapping_add(1013904223),
                    !i,
                ]
            })
            .collect();
        assert_eq!(data.to_vec::<u32>()?, cpu);
        let input = Input::new(&data)?;
        let sum = cpu.iter().copied().fold(0u32, u32::wrapping_add);
        let bytes: Vec<u8> = cpu.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let u8_data = Array::from_slice(&bytes, &[bytes.len() as i32]);
        for l in [launch].into_iter().chain(LAUNCHES) {
            assert_eq!(input.copy(&k, l)?.to_vec::<u32>()?, cpu);
            for arr in [&data, &u8_data] {
                let partials = Input::new(arr)?.read(&k, l)?.to_vec::<u32>()?;
                assert_eq!(partials.into_iter().fold(0u32, u32::wrapping_add), sum);
            }
        }
        assert_eq!(ops::sum(&data, &[0, 1], false)?.to_vec::<u32>()?, [sum]);
        Ok(())
    }

    /// One-Mac synthetic numbers without loading a model, under `leoctl acquire`.
    #[test]
    #[ignore = "timed GPU bandwidth; run under leoctl acquire"]
    fn synthetic_bandwidth() -> Result<()> {
        let _gpu = leo_mlx::test::gpu_lock();
        let common = Common { reps: 8, warmup: 2 };
        let k = Kernels::new()?;
        for gb in [1, 4, 8] {
            synthetic(&k, &common, gb * GB, |_, row| {
                leo_obs::data_line(row);
                Ok(())
            })?;
        }
        Ok(())
    }
}
