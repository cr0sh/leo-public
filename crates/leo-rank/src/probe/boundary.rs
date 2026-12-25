//! `probe boundary`: K dispatches in a chain on one Mac, without weights: what one more dispatch, barrier, encoder split
//! or command-buffer split costs at the verify's launches.
//!
//! One record per launch, kind of chain (`case`) and K: `shape`, `k`, `bytes` (the total read, whatever K; 0: empty
//! dispatches), `wall_us` per repetition: build, eval and the final wait. `split-buffer` evaluates every link by itself.
//! `kind: "fingerprint"`: two fixed chains to compare launches by.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, ops};
use serde::Serialize;
use serde_json::json;

use super::{Common, Sink};
use crate::rank::on_mlx_thread;

#[derive(clap::Args, Clone)]
pub struct Args {
    #[command(flatten)]
    common: Common,
    /// JSON lines file.
    #[arg(long)]
    out: PathBuf,
}

/// A launch (grid in threads) and what it writes.
#[derive(Serialize)]
struct Shape {
    name: &'static str,
    grid: [u32; 3],
    tg: [u32; 3],
    output_bytes: u32,
}

const fn shape(name: &'static str, grid: [u32; 3], tg: u32, output_bytes: u32) -> Shape {
    Shape {
        name,
        grid,
        tg: [tg, 1, 1],
        output_bytes,
    }
}

/// The R = 2 verify's launches.
const SHAPES: [Shape; 8] = [
    shape("mix_partial", [5120, 2, 1], 64, 20480),
    shape("mix_pair", [59392, 1, 1], 1024, 7360),
    shape("mix_gate", [51200, 1, 1], 1024, 44224),
    shape("wo_b", [40960, 1, 1], 64, 20480),
    shape("scores", [4096, 10, 2], 1024, 166400),
    shape("moe_up", [3328, 36, 1], 256, 64512),
    shape("moe_down", [573440, 1, 1], 448, 20480),
    shape("hc_post", [20480, 2, 1], 256, 81920),
];

/// Dispatches in a chain.
const K: [u32; 7] = [1, 2, 4, 8, 16, 32, 64];

/// What a read ladder reads in total, whatever its K.
const BYTES: u32 = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Link {
    Dep,
    Indep,
    Encoder,
    Buffer,
}

const LINKS: [Link; 4] = [Link::Dep, Link::Indep, Link::Encoder, Link::Buffer];

impl Link {
    fn case(self, work: bool) -> &'static str {
        match (work, self) {
            (false, Self::Dep) => "empty-dep",
            (false, Self::Indep) => "empty-indep",
            (false, Self::Encoder) => "split-encoder",
            (false, Self::Buffer) => "split-buffer",
            (true, Self::Dep) => "work-dep",
            (true, Self::Encoder) => "work-split-encoder",
            (true, Self::Buffer) => "work-split-buffer",
            (true, Self::Indep) => unreachable!(),
        }
    }
}

// Empty dispatches copy a single word, irrespective of the output allocation. The work kernel reduces the
// payload by index modulo the output length. Slice boundaries can fall anywhere; the result is bit-identical
// across K (unsigned arithmetic). Keep the ranges runtime values, not K separate pipeline specializations.
const EMPTY: &str = "if (all(thread_position_in_grid == uint3(0))) dst[0] = prev[0];";
const READ: &str = r#"
    uint3 p = thread_position_in_grid, g = threads_per_grid;
    uint tid = p.x + g.x * (p.y + g.y * p.z);
    uint n = uint(prev_shape[0]), lo = bounds[0], hi = bounds[1];
    for (uint i = tid; i < n; i += g.x * g.y * g.z) {
        uint sum = prev[i];
        for (uint j = lo + ((n + i - lo % n) % n); j < hi; j += n) sum += data[j];
        dst[i] = sum;
    }
"#;

struct Chain<'a> {
    shape: &'a Shape,
    kernel: MetalKernel,
    seed: Array,
    data: &'a Array,
    bounds: Vec<Array>,
}

impl<'a> Chain<'a> {
    fn new(shape: &'a Shape, data: &'a Array, bytes: u32, k: u32) -> Result<Self> {
        let kernel = if bytes == 0 {
            MetalKernel::new(
                "boundary_empty",
                &["prev"],
                &["dst"],
                EMPTY,
                "",
                true,
                false,
            )?
        } else {
            MetalKernel::new(
                "boundary_read",
                &["prev", "data", "bounds"],
                &["dst"],
                READ,
                "",
                true,
                false,
            )?
        };
        let seed = ops::full(&[(shape.output_bytes / 4) as i32], 7., Dtype::U32)?;
        leo_mlx::eval(&[&seed])?;
        let chunk = bytes / 4 / k;
        let bounds = (0..k)
            .map(|i| Array::from_slice(&[i * chunk, (i + 1) * chunk], &[2]))
            .collect();
        Ok(Self {
            shape,
            kernel,
            seed,
            data,
            bounds,
        })
    }

    fn run(&self, link: Link) -> Result<(f64, Vec<Array>)> {
        let mut out = Vec::with_capacity(self.bounds.len());
        let start = Instant::now();
        for bounds in &self.bounds {
            let prev = match (link, out.last()) {
                (Link::Indep, _) | (_, None) => &self.seed,
                (Link::Encoder, Some(x)) => &ops::encoder_split(x)?,
                (Link::Buffer, Some(x)) => {
                    leo_mlx::async_eval(&[x])?;
                    x
                }
                (_, Some(x)) => x,
            };
            let inputs = [prev, self.data, bounds];
            let mut v = self.kernel.call(&KernelCall {
                inputs: &inputs[..self.kernel.inputs().len()],
                template: &[],
                grid: self.shape.grid,
                threadgroup: self.shape.tg,
                out_shapes: &[&[(self.shape.output_bytes / 4) as i32]],
                out_dtypes: &[Dtype::U32],
                init_value: None,
            })?;
            out.push(v.remove(0));
        }
        // Keep all intermediates alive equally. Evaluate every independent root, otherwise only the tail.
        let roots = if link == Link::Indep {
            &out[..]
        } else {
            &out[out.len() - 1..]
        };
        leo_mlx::eval(&roots.iter().collect::<Vec<_>>())?;
        Ok((start.elapsed().as_secs_f64() * 1e6, out))
    }

    fn check(&self, link: Link, expected: &[u32]) -> Result<()> {
        let (_, out) = self.run(link)?;
        if self.kernel.inputs().len() == 1 {
            for x in out {
                ensure!(
                    ops::slice(&x, &[0], &[1], &[1])?.to_vec::<u32>()? == [7],
                    "empty dispatch changed its link"
                );
            }
        } else {
            ensure!(
                out.last().unwrap().to_vec::<u32>()? == expected,
                "read reduction mismatch: {link:?}"
            );
        }
        Ok(())
    }
}

// Interleave links and alternate their order. Validate all results before measuring any of them.
fn measure(
    sink: &mut Sink,
    shape: &Shape,
    data: &Array,
    bytes: u32,
    k: u32,
    common: &Common,
    fingerprint: bool,
) -> Result<()> {
    let chain = Chain::new(shape, data, bytes, k)?;
    let mut expected = vec![7u32; shape.output_bytes as usize / 4];
    let n = expected.len();
    for i in 0..bytes / 4 {
        let x = &mut expected[i as usize % n];
        *x = x.wrapping_add(i);
    }
    let links: Vec<_> = LINKS
        .into_iter()
        .filter(|&l| {
            if fingerprint {
                l == Link::Dep
            } else {
                bytes == 0 || l != Link::Indep
            }
        })
        .collect();
    for &l in &links {
        chain.check(l, &expected)?;
    }
    let mut times = vec![Vec::new(); links.len()];
    for i in 0..common.warmup + common.reps {
        for j in 0..links.len() {
            let idx = if i % 2 == 0 { j } else { links.len() - 1 - j };
            let (us, _) = chain.run(links[idx])?;
            if i >= common.warmup {
                times[idx].push(us);
            }
        }
    }
    for (l, wall) in links.into_iter().zip(times) {
        let case = l.case(bytes != 0);
        sink.case(
            case,
            json!({
                "kind": if fingerprint { "fingerprint" } else { "boundary" },
                "case": case, "shape": shape, "k": k, "bytes": bytes, "wall_us": wall,
            }),
        )?;
    }
    Ok(())
}

pub fn run(a: Args) -> Result<()> {
    ensure!(
        std::env::var_os("LEO_LOCK_HOST_HOME").is_none(),
        "run boundary directly under acquire, not leoctl run"
    );
    on_mlx_thread(move || {
        let _lock = leo_mlx::test::gpu_lock_for(3_000_000_000);
        // Keep both automatic limits above the largest ladder, including all distinct output buffers.
        ops::set_buffer_limits(1000, 4096);
        let mut sink = Sink::create(&a.out, "boundary", 0)?;
        let data = ops::arange(0., (1 << 24) as f64, 1., Dtype::U32)?;
        leo_mlx::eval(&[&data])?;
        let tiny = shape("single", [1; 3], 1, 4);
        let read = shape("read64", [65536, 1, 1], 256, 65536 * 4);
        let fp = Common {
            reps: 20,
            warmup: 3,
        };
        measure(&mut sink, &tiny, &data, 0, 32, &fp, true)?;
        measure(&mut sink, &read, &data, 64 << 20, 1, &fp, true)?;
        for k in K {
            measure(&mut sink, &tiny, &data, 0, k, &a.common, false)?;
            for s in &SHAPES {
                for bytes in [0, BYTES] {
                    measure(&mut sink, s, &data, bytes, k, &a.common, false)?;
                }
            }
        }
        ops::set_buffer_limits(0, 0);
        sink.finish()?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::super::test_timeline;
    use super::*;
    use leo_mlx_sys::tp;

    #[test]
    fn ladders_have_the_claimed_boundaries() -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let path = test_timeline();
        let shape = shape("tiny", [8, 2, 1], 8, 68);
        let data = ops::arange(0., 128., 1., Dtype::U32)?;
        leo_mlx::eval(&[&data])?;
        ops::timeline_set_recording(true);
        for bytes in [0, 512] {
            let chain = Chain::new(&shape, &data, bytes, 4)?;
            let mut expected = vec![7u32; 17];
            for i in 0..bytes / 4 {
                expected[i as usize % 17] += i;
            }
            for link in LINKS {
                if bytes != 0 && link == Link::Indep {
                    continue;
                }
                chain.check(link, &expected)?;
                let start = ops::timeline_now_ns();
                chain.run(link)?;
                tp::timeline_flush();
                let rows = std::fs::read_to_string(&path)?
                    .lines()
                    .map(serde_json::from_str::<serde_json::Value>)
                    .collect::<Result<Vec<_>, _>>()?;
                let count = |name: &str| {
                    rows.iter()
                        .filter(|r| {
                            r["start_ns"].as_u64().unwrap() >= start
                                && r["name"] == name
                                && (name != "gpu_commit" || r["aux"] != 0)
                        })
                        .count()
                };
                let barriers = rows
                    .iter()
                    .filter(|r| {
                        r["start_ns"].as_u64().unwrap() >= start
                            && r["name"] == "gpu_dispatch"
                            && r["aux"] == 1
                    })
                    .count();
                let want = match link {
                    Link::Dep => (3, 1, 1),
                    Link::Indep => (0, 1, 1),
                    Link::Encoder => (0, 4, 1),
                    Link::Buffer => (0, 4, 4),
                };
                assert_eq!(count("gpu_dispatch"), 4);
                assert_eq!(
                    (barriers, count("gpu_encoder_end"), count("gpu_commit")),
                    want,
                    "{bytes} {link:?}"
                );
                if link == Link::Encoder {
                    assert_eq!(count("gpu_encoder_wait"), 3);
                }
            }
        }
        ops::timeline_set_recording(false);
        Ok(())
    }
}
