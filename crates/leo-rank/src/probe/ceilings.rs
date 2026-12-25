//! `probe ceilings`: read, multiply and dependent-load rates at the decode path's shapes, on the resident weights.
//!
//! Records, by `case`: `read` (a weight `class` at a launch; `path_geometry`: the operator's own) with `rotating` over
//! four layers and `repeated` on one; `ladder` (one buffer, by size); `multiply` (by `kind` and rows `r`, with the
//! `pipeline`s that ran); `chase` (dependent loads); `fingerprint`. A timing holds `eval_us` of `calls` = n, 2n, 4n calls
//! and their slope `us_per_call`, so launch and wait drop out. Times are blocking evals; bytes are logical, not DRAM
//! traffic.

use anyhow::{Context, Result, ensure};
use half::bf16;
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, eval, ops};
use leo_mlx_sys::tp;
use leo_model::{
    Model,
    probe::controls::{ReadSpans, Spans, fingerprint, read_spans},
};
use leo_shm::holder;
use serde_json::{Value, json};
use std::{collections::HashMap, path::Path, time::Instant};

use super::Sink;
use crate::rank::Rank;

pub fn run(rank: &Rank, sink: &mut Sink) -> Result<()> {
    ensure!(
        rank.weights.segment_bytes().is_some(),
        "ceilings reads the resident weights"
    );
    ensure!(
        holder::leaves_min_free(holder::available_bytes(), 6_000_000_000, 24_000_000_000),
        "ceilings needs 6 GB with 24 GB left"
    );
    ensure!(
        !ops::timeline_enabled(),
        "leave LEO_TIMELINE off: ceilings traces its multiply pipelines itself, apart from the timing"
    );
    let dir = rank.env.run_dir.as_ref().context("LEO_RUN_DIR")?;
    let trace = &dir.join("ceilings-pipelines.jsonl");
    let model = &rank.model;
    tp::timeline_start(trace.to_str().context("timeline path")?, 100_000)?;
    ops::timeline_set_recording(false);
    let mut bench = Bench::new(sink)?;
    for class in [
        "routed-up",
        "routed-down",
        "shared-up",
        "shared-down",
        "gate",
        "pair",
        "qb",
        "woa",
        "wob",
        "head",
    ] {
        reads(&mut bench, model, class)?;
    }
    ladder(&mut bench, model)?;
    multiply(&mut bench, trace)?;
    latency(&mut bench)?;
    Ok(())
}

pub(super) struct Bench<'a> {
    pub(super) sink: &'a mut Sink,
    reference: ReadSpans,
    lead: ReadSpans,
    block: usize,
}

impl<'a> Bench<'a> {
    pub(super) fn new(sink: &'a mut Sink) -> Result<Self> {
        let reference = fingerprint()?;
        reference.validate()?;
        let data = synthetic(256 << 20)?;
        let lead = read_spans(vec![Spans::whole(&data)], [256 * 4096, 1, 1], [256, 1, 1])?;
        lead.validate()?;
        let mut bench = Self {
            sink,
            reference,
            lead,
            block: 0,
        };
        bench.reference(0)?;
        Ok(bench)
    }

    // Build the measured graph first. Stream 2 GiB through a separate 256 MiB
    // operand immediately before submission, so graph build cannot idle the GPU.
    pub(super) fn timed(&self, roots: &[&Array]) -> Result<f64> {
        let mut x = self.lead.call(None)?;
        for _ in 1..8 {
            x = self.lead.call(Some(&x))?;
        }
        eval(&[&x])?;
        let start = Instant::now();
        eval(roots)?;
        Ok(start.elapsed().as_secs_f64() * 1e6)
    }

    // Calls that take about `us` together, from the difference of two chains: most of the blocking cost drops out.
    pub(super) fn calls_for(
        &self,
        us: f64,
        range: [usize; 2],
        dependent: bool,
        pilot: [usize; 2],
        mut build: impl FnMut(usize, &[Array]) -> Result<Vec<Array>>,
    ) -> Result<usize> {
        eval(&build(0, &[])?.iter().collect::<Vec<_>>())?;
        let mut time = |count| -> Result<f64> {
            let mut best = f64::MAX;
            for _ in 0..3 {
                let roots = chain(count, dependent, &mut build)?;
                best = best.min(self.timed(&roots.iter().collect::<Vec<_>>())?);
            }
            Ok(best)
        };
        let short = time(pilot[0])?;
        let per = (time(pilot[1])? - short) / (pilot[1] - pilot[0]) as f64;
        Ok((us / per.max(us / 1e6))
            .round()
            .clamp(range[0] as f64, range[1] as f64) as usize)
    }

    fn reference(&mut self, round: usize) -> Result<()> {
        let us = self.timed(&[&self.reference.call(None)?])?;
        self.sink.case("fingerprint", json!({"case":"fingerprint", "block":self.block, "round":round, "logical_bytes":self.reference.bytes(), "eval_us":us}))
    }

    // Williams order (0, 1, n-1, 2, n-2, ...) and its reversal balance position and predecessor.
    // Fixed counts agree across ranks without any communication inside a block.
    fn rounds(
        &mut self,
        n: usize,
        one: impl FnMut(&Self, usize, usize) -> Result<Value>,
    ) -> Result<()> {
        self.some_rounds(n, 2 * n, one)
    }

    // The first `n` rounds alone balance an even number of cases.
    pub(super) fn some_rounds(
        &mut self,
        n: usize,
        rounds: usize,
        mut one: impl FnMut(&Self, usize, usize) -> Result<Value>,
    ) -> Result<()> {
        self.block += 1;
        for round in 0..rounds {
            self.reference(round)?;
            for pos in 0..n {
                let p = if round < n { pos } else { n - 1 - pos };
                let offset = if p.is_multiple_of(2) {
                    n - p / 2
                } else {
                    p.div_ceil(2)
                };
                let i = (round + offset) % n;
                let mut row = one(self, i, round)?;
                row["round"] = json!(round);
                row["position"] = json!(pos);
                row["block"] = json!(self.block);
                self.sink
                    .case(&format!("{}/{i}/{round}", self.block), row)?;
            }
        }
        Ok(())
    }
}

// A read class's matrices with their scales. `reads` takes twelve experts spread over the stacks; decode-ops has the
// served routes.
fn weights(m: &Model, layer: usize, class: &str) -> Vec<Array> {
    let l = &m.layers[layer];
    let (a, f) = (&l.attn, &l.ffn);
    let projs = match class {
        "routed-up" => vec![&f.experts_w1, &f.experts_w3],
        "routed-down" => vec![&f.experts_w2],
        "shared-up" => vec![&f.shared_experts_w1, &f.shared_experts_w3],
        "shared-down" => vec![&f.shared_experts_w2],
        "gate" => return vec![f.gate_weight.clone()],
        "pair" => vec![&a.wq_a, &a.wkv],
        "qb" => vec![&a.wq_b],
        "woa" => vec![&a.wo_a_mx],
        "wob" => vec![&a.wo_b],
        "head" => return vec![m.head_half.clone()],
        _ => unreachable!(),
    };
    projs
        .into_iter()
        .flat_map(|p| [p.weight.clone(), p.scales.clone()])
        .collect()
}

fn synthetic(size: usize) -> Result<Array> {
    let a = ops::arange(0., (size / 4) as f64, 1., Dtype::U32)?;
    let a = ops::multiply(&a, &Array::from_slice(&[1664525u32], &[1]))?;
    eval(&[&a])?;
    Ok(a)
}

// Aim for a few milliseconds at the long end; cap tiny dispatches at 448
// calls, where fixed GPU and host encode work matters more than input bytes.
fn read_base(bytes: usize) -> usize {
    (1usize << 30).div_ceil(bytes).min(112)
}

fn slope(us: [f64; 3], base: usize) -> f64 {
    (-4. * us[0] - us[1] + 5. * us[2]) / (14. * base as f64)
}
// The arrays to evaluate for `n` calls: of a dependent chain only the last call's, so that MLX frees and reuses the
// others' memory as it does in the model.
fn chain(
    n: usize,
    dependent: bool,
    build: &mut impl FnMut(usize, &[Array]) -> Result<Vec<Array>>,
) -> Result<Vec<Array>> {
    let mut roots = Vec::new();
    for j in 0..n {
        if dependent {
            roots = build(j, &roots)?;
        } else {
            roots.extend(build(j, &[])?);
        }
    }
    Ok(roots)
}

// Fit t = intercept + n * slope within one round. Keep even negative slopes, raw
// samples and the middle-point residual so that nonlinearity/noise remain visible.
pub(super) fn series(
    bench: &Bench,
    base: usize,
    round: usize,
    dependent: bool,
    mut build: impl FnMut(usize, &[Array]) -> Result<Vec<Array>>,
) -> Result<Value> {
    let mut us = [0.; 3];
    let calls = [base, 2 * base, 4 * base];
    for pos in 0..3 {
        let i = if round.is_multiple_of(2) {
            pos
        } else {
            2 - pos
        };
        let roots = chain(calls[i], dependent, &mut build)?;
        let refs: Vec<_> = roots.iter().collect();
        us[i] = bench.timed(&refs)?;
    }
    let slope = slope(us, base);
    Ok(
        json!({"dependent":dependent,"calls":calls,"eval_us":us,"us_per_call":slope,
              "middle_residual_us":us[1]-(2.*us[0]+us[2])/3.}),
    )
}
fn reads(bench: &mut Bench, model: &Model, class: &str) -> Result<()> {
    let count = if class == "head" { 1 } else { 4 };
    let mut launches = Vec::new();
    for layer in 0..count {
        let arrays = weights(model, layer, class);
        let mut checksum = None;
        let path = match class {
            "routed-up" | "shared-up" => ([3328, 36, 1], 256),
            "routed-down" | "shared-down" => ([573440, 1, 1], 448),
            "gate" => ([51200, 1, 1], 1024),
            "pair" => ([59392, 1, 1], 1024),
            "qb" => ([131072, 1, 1], 64),
            "woa" => ([32768, 1, 1], 256),
            "wob" => ([40960, 1, 1], 64),
            "head" => ([1034240, 1, 1], 64),
            _ => unreachable!(),
        };
        let sweep = [128, 256, 512]
            .into_iter()
            .flat_map(|t| [1024, 4096].map(|g| ([t * g, 1, 1], t)));
        for (grid, threads) in std::iter::once(path).chain(sweep) {
            let spans = arrays
                .iter()
                .map(|a| {
                    let mut s = Spans::whole(a);
                    if class.starts_with("routed") {
                        let experts = a.shape()[0] as usize;
                        s.width /= experts;
                        s.offsets = (0..12).map(|i| i * experts / 12 * s.width).collect();
                    }
                    s
                })
                .collect();
            let read = read_spans(spans, grid, [threads, 1, 1])?;
            let expected = match checksum {
                Some(c) => c,
                None => {
                    let c = read.checksum()?;
                    checksum = Some(c);
                    c
                }
            };
            read.check(expected)?;
            // The dependent form can compile a different pipeline (constant
            // seed vs device predecessor). Warm both on every physical layer.
            let seed = read.call(None)?;
            eval(&[&read.call(Some(&seed))?])?;
            launches.push((threads, grid, read));
        }
    }
    let configs = launches.len() / count;
    bench.rounds(configs, |bench, i, round| {
        let layer = round % count;
        let (threads, grid, read) = &launches[layer * configs + i];
        let measure = |rotate: bool| {
            series(bench, read_base(read.bytes()), round, true, |j, dep| {
                let l = if rotate { (layer + j) % count } else { layer };
                Ok(vec![launches[l * configs + i].2.call(dep.first())?])
            })
        };
        let (rotating, repeated) = if count == 1 {
            (Value::Null, measure(false)?)
        } else if round.is_multiple_of(2) {
            (measure(true)?, measure(false)?)
        } else {
            let repeated = measure(false)?;
            (measure(true)?, repeated)
        };
        Ok(
            json!({"case":"read", "class":class, "layer":layer, "layers":count, "threads":threads,
                  "grid":grid, "path_geometry":i==0, "logical_bytes":read.bytes(),
                  "rotating":rotating, "repeated":repeated}),
        )
    })
}

fn kernel_call(
    kernel: &MetalKernel,
    inputs: &[&Array],
    threads: u32,
    groups: u32,
    size: i32,
    dtype: Dtype,
) -> Result<Array> {
    kernel
        .call(&KernelCall {
            inputs,
            template: &[],
            grid: [threads * groups, 1, 1],
            threadgroup: [threads, 1, 1],
            out_shapes: &[&[size]],
            out_dtypes: &[dtype],
            init_value: None,
        })?
        .pop()
        .context("missing control output")
}

fn ladder(bench: &mut Bench, model: &Model) -> Result<()> {
    let mut cases = Vec::new();
    for power in 12..=28 {
        let width = 1 << power;
        let read = read_spans(
            vec![Spans {
                data: &model.head_half,
                offsets: vec![0],
                width,
            }],
            [256 * 4096, 1, 1],
            [256, 1, 1],
        )?;
        read.validate()?;
        cases.push(read);
    }
    bench.rounds(cases.len(), |bench, i, round| {
        let read = &cases[i];
        let base = read_base(read.bytes());
        let time = series(bench, base, round, false, |_, _| Ok(vec![read.call(None)?]))?;
        Ok(json!({"case":"ladder", "logical_bytes":read.bytes(), "read":time}))
    })
}

const SIMD: &str = r"
    uint lane = thread_index_in_simdgroup, col = thread_position_in_grid.x / 32;
    uint K = dims[0], R = dims[1];
    for (uint row = 0; row < R; ++row) {
        float4 acc = 0;
        for (uint j = lane * 4; j < K; j += 128) {
            float4 a = float4(*(const device bfloat4*)(x + row*K + j));
            float4 b = float4(*(const device bfloat4*)(w + col*K + j));
            acc = fma(a,b,acc);
        }
        float sum = simd_sum(acc.x + acc.y + acc.z + acc.w);
        if (lane == 0) out[col*R + row] = sum;
    }
";

// The same 16 x 32 x 16 cooperative fragment layout as Leo's packed index scorer.
// Padding burns real tensor work; only the requested R rows count towards logical throughput.
const NAX: &str = r"
    constexpr auto desc = matmul2d_descriptor(16,32,16,false,true,true,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<bfloat16_t,bfloat16_t,float>();
    auto b = op.template get_right_input_cooperative_tensor<bfloat16_t,bfloat16_t,float>();
    auto c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>,metal::remove_addrspace_t<decltype(b)>,float>();
    uint lane = thread_index_in_simdgroup, base = (thread_position_in_grid.x / 32)*32;
    uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3), fn = (((lane >> 2) & 2) | (lane & 1))*4;
    uint K = dims[0], R = dims[1];
    for (short i=0; i<16; ++i) c[i] = 0.0f;
    for (uint j=0; j<K; j+=16) {
        for (short p=0; p<4; ++p) {
            a[p] = fm < R ? x[fm*K+j+fn+p] : bfloat16_t(0);
            a[p+4] = bfloat16_t(0);
            for (short h=0; h<4; ++h) b[4*h+p] = w[(base+fm+8*h)*K+j+fn+p];
        }
        op.run(a,b,c);
    }
    float sum = 0;
    for (short i=0; i<16; ++i) sum += c[i];
    out[base+lane] = sum;
";

struct Multiply {
    x: Array,
    w: Array,
    wt: Array,
    q: Array,
    scales: Array,
    dims: Array,
    r: i32,
    n: i32,
}

impl Multiply {
    fn new(r: i32, k: i32, n: i32) -> Result<Self> {
        let ones = |m| Array::from_slice(&vec![bf16::ONE; (m * k) as usize], &[m, k]);
        let x = ones(r);
        let w = ones(n);
        let wt = ops::transpose(&w, &[1, 0])?;
        let (q, scales, _) = ops::quantize(&w, 32, 4, "mxfp4")?;
        let dims = Array::from_slice(&[k as u32, r as u32], &[2]);
        eval(&[&x, &w, &wt, &q, &scales, &dims])?;
        Ok(Self {
            x,
            w,
            wt,
            q,
            scales,
            dims,
            r,
            n,
        })
    }

    fn call(&self, kind: usize, custom: &[MetalKernel; 2]) -> Result<Array> {
        let n = self.n;
        match kind {
            0 => kernel_call(
                &custom[0],
                &[&self.x, &self.w, &self.dims],
                32,
                n as u32,
                self.r * n,
                Dtype::F32,
            ),
            1 => kernel_call(
                &custom[1],
                &[&self.x, &self.w, &self.dims],
                32,
                n as u32 / 32,
                n,
                Dtype::F32,
            ),
            2 => ops::matmul(&self.x, &self.wt),
            _ => ops::quantized_matmul(
                &self.x,
                &ops::Quantized {
                    w: &self.q,
                    scales: &self.scales,
                    biases: None,
                    group_size: 32,
                    bits: 4,
                    mode: "mxfp4",
                },
                true,
            ),
        }
    }
}

fn multiply_kernels() -> Result<[MetalKernel; 2]> {
    let kernel = |name, src, header| {
        MetalKernel::new(
            name,
            &["x", "w", "dims"],
            &["out"],
            src,
            header,
            true,
            false,
        )
    };
    Ok([
        kernel("leo_probe_simd", SIMD, "")?,
        kernel(
            "leo_probe_nax",
            NAX,
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n",
        )?,
    ])
}

/// Evaluates with the timeline on; the interval finds the dispatches in [`dispatched`].
pub(super) fn traced(roots: &[&Array]) -> Result<[u64; 2]> {
    ops::timeline_set_recording(true);
    let start = ops::timeline_now_ns();
    let done = eval(roots);
    let end = ops::timeline_now_ns();
    ops::timeline_set_recording(false);
    done?;
    Ok([start, end])
}

/// The pipelines dispatched in each interval, in order.
pub(super) fn dispatched(trace: &Path, intervals: &[[u64; 2]]) -> Result<Vec<Vec<Value>>> {
    tp::timeline_flush();
    let events = std::fs::read_to_string(trace)?
        .lines()
        .map(serde_json::from_str::<Value>)
        .collect::<Result<Vec<_>, _>>()?;
    let names: HashMap<_, _> = events
        .iter()
        .filter(|e| e["name"] == "gpu_op_name")
        .map(|e| (e["id"].as_u64(), e["op"].clone()))
        .collect();
    let dispatches: Vec<_> = events
        .iter()
        .filter(|e| e["name"] == "gpu_dispatch")
        .map(|e| {
            (
                e["start_ns"].as_u64().unwrap_or_default(),
                e["kernel"].as_u64(),
            )
        })
        .collect();
    intervals
        .iter()
        .map(|[start, end]| {
            dispatches
                .iter()
                .filter(|(t, _)| (*start..=*end).contains(t))
                .map(|(_, kernel)| names.get(kernel).cloned().context("missing pipeline name"))
                .collect()
        })
        .collect()
}

fn pipelines(custom: &[MetalKernel; 2], trace: &Path, k: i32, n: i32) -> Result<Vec<Vec<Value>>> {
    let mut cases = Vec::new();
    for r in [1, 2, 3, 4, 6, 8] {
        let m = Multiply::new(r, k, n)?;
        for kind in 0..4 {
            let calls = (0..4)
                .map(|_| m.call(kind, custom))
                .collect::<Result<Vec<_>>>()?;
            cases.push(traced(&calls.iter().collect::<Vec<_>>())?);
            let got = ops::astype(&calls[0], Dtype::F32)?
                .to_vec::<f32>()?
                .into_iter()
                .sum::<f32>();
            ensure!(
                got == (r * k * n) as f32,
                "multiply checksum at R={r}, kind {kind}: {got}"
            );
        }
    }
    let mut pipelines = Vec::new();
    for pipeline in dispatched(trace, &cases)? {
        ensure!(
            !pipeline.is_empty() && pipeline.len().is_multiple_of(4),
            "missing multiply dispatch"
        );
        let one = &pipeline[..pipeline.len() / 4];
        ensure!(
            pipeline.chunks(one.len()).all(|p| p == one),
            "inconsistent multiply pipelines"
        );
        pipelines.push(one.to_vec());
    }
    Ok(pipelines)
}

fn multiply(bench: &mut Bench, trace: &Path) -> Result<()> {
    let custom = multiply_kernels()?;
    for (k, n) in [(256, 128), (5120, 1152)] {
        let pipelines = pipelines(&custom, trace, k, n)?;
        for (j, r) in [1, 2, 3, 4, 6, 8].into_iter().enumerate() {
            let m = Multiply::new(r, k, n)?;
            // Calibrate outside the balanced rounds after touching the actual operands.
            let mut bases = [0; 4];
            for (i, base) in bases.iter_mut().enumerate() {
                *base = bench.calls_for(750., [4, 256], false, [16, 80], |_, _| {
                    Ok(vec![m.call(i, &custom)?])
                })?;
            }
            bench.rounds(4, |bench, i, round| {
                let timing = series(bench, bases[i], round, false, |_, _| {
                    Ok(vec![m.call(i, &custom)?])
                })?;
                let kind = ["simd-fp32", "tensor-bf16", "mlx-bf16", "mlx-mxfp4"][i];
                Ok(
                    json!({"case":"multiply", "kind":kind, "pipeline":pipelines[4*j+i],
                          "r":r,"k":k,"n":n,"logical_flops":2*r*k*n,"timing":timing}),
                )
            })?;
        }
    }
    Ok(())
}

// Sattolo's shuffle produces one cycle, not a permutation with an unknown short orbit.
fn chase(n: usize) -> Vec<u32> {
    let mut a: Vec<_> = (0..n as u32).collect();
    let mut x = 0x12345678abcdef01u64;
    for i in (1..n).rev() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        a.swap(i, ((u128::from(x) * i as u128) >> 64) as usize);
    }
    a
}

fn chase_kernel() -> Result<MetalKernel> {
    MetalKernel::new(
        "leo_probe_chase",
        &["next", "params"],
        &["out"],
        r"
        uint p = params[0];
        for (uint i=0; i<min(params[1],32768u); ++i) p = next[p];
        out[0] = p;
    ",
        "",
        true,
        false,
    )
}

fn latency(bench: &mut Bench) -> Result<()> {
    let kernel = chase_kernel()?;
    for (n, step) in [(1 << 14, 8192), (1 << 28, 2048)] {
        let links = chase(n);
        let data = Array::from_slice(&links, &[n as i32]);
        // Touch every page, not only the first few thousand random links.
        let touch = read_spans(vec![Spans::whole(&data)], [256 * 4096, 1, 1], [256, 1, 1])?;
        touch.check(links.iter().copied().fold(0u32, u32::wrapping_add))?;
        let mut p = 0;
        let mut one = |bench: &Bench, hops| -> Result<_> {
            let params = Array::from_slice(&[p, hops], &[2]);
            let out = kernel_call(&kernel, &[&data, &params], 1, 1, 1, Dtype::U32)?;
            let us = bench.timed(&[&out])?;
            for _ in 0..hops {
                p = links[p as usize];
            }
            ensure!(out.to_vec::<u32>()?[0] == p, "chase endpoint");
            Ok(json!({"case":"chase", "bytes":n*4, "hops":hops, "eval_us":us}))
        };
        one(bench, step)?;
        bench.rounds(4, |bench, i, _| {
            one(bench, [0, step, 2 * step, 4 * step][i])
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scaled_series_removes_fixed_cost() {
        for bytes in [4096, 6 << 20, 256 << 20, 64640 * 5120 * 2] {
            let base = read_base(bytes);
            assert!((1..=112).contains(&base));
            let times = [base, 2 * base, 4 * base].map(|n| 180. + n as f64 * 3.25);
            assert_eq!(slope(times, base), 3.25);
        }
    }
    #[test]
    fn chase_visits_all() -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let a = chase(1 << 14);
        let mut seen = vec![false; a.len()];
        let mut p = 0;
        let kernel = chase_kernel()?;
        let data = Array::from_slice(&a, &[a.len() as i32]);
        let mut gpu = 0u32;
        for i in 0..a.len() {
            if i.is_multiple_of(4096) {
                assert_eq!(gpu as usize, p);
                let params = Array::from_slice(&[gpu, 4096], &[2]);
                gpu = kernel_call(&kernel, &[&data, &params], 1, 1, 1, Dtype::U32)?
                    .to_vec::<u32>()?[0];
            }
            assert!(!seen[p]);
            seen[p] = true;
            p = a[p] as usize;
        }
        assert_eq!(p, 0);
        assert_eq!(gpu, 0);
        Ok(())
    }

    #[test]
    fn multiply_pipelines() -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let trace = super::super::test_timeline();
        let custom = multiply_kernels()?;
        assert_eq!(pipelines(&custom, &trace, 256, 128)?.len(), 24);
        Ok(())
    }
}
