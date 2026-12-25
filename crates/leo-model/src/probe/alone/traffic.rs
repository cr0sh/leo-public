//! Memory traffic: what an intermediate costs to write and to read back ([`transit`]), and the fastest plain reads,
//! writes and copies ([`roofs`]). Bytes are logical, not DRAM traffic.

use std::rc::Rc;

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, TArg, eval, ops};
use serde_json::json;

use super::{Case, Layers, bytes};
use crate::Config;

/// One launch of `kernels/leo/probe/traffic`.
#[derive(Clone, Copy)]
struct Launch {
    read: bool,
    write: bool,
    /// Compute every vector's expected value as well, so that a launch does the same arithmetic with and without its
    /// loads.
    generate: bool,
    /// A thread's vectors are adjacent (else those of neighbouring threads are).
    block: bool,
    grid: [u32; 3],
    group: [u32; 3],
}

impl Launch {
    /// Moves nothing yet, on one thread per vector, at most 2^20, in groups of 256.
    fn over(vectors: usize) -> Self {
        let threads = (vectors.next_multiple_of(256) as u32).min(1 << 20);
        Self::on([threads, 1, 1], [256, 1, 1])
    }

    /// Moves nothing yet, on this grid of threads.
    fn on(grid: [u32; 3], group: [u32; 3]) -> Self {
        Self {
            read: false,
            write: false,
            generate: false,
            block: false,
            grid,
            group,
        }
    }
}

/// Where a launch reads and writes, in 16-byte vectors.
#[derive(Clone, Copy)]
struct Span<'a> {
    src: &'a Array,
    /// The first vector read.
    at: usize,
    /// The generator's index of the first vector.
    base: usize,
    vectors: usize,
    /// Allocate the destination, stored to or not.
    dst: bool,
}

impl<'a> Span<'a> {
    /// `vectors` from `at` on, without a destination.
    fn new(src: &'a Array, at: usize, vectors: usize) -> Self {
        Self {
            src,
            at,
            base: 0,
            vectors,
            dst: false,
        }
    }
}

pub(super) struct Traffic(MetalKernel);

impl Traffic {
    pub(super) fn new() -> Result<Self> {
        Ok(Self(MetalKernel::new(
            "leo_probe_traffic",
            &["src", "params", "dep"],
            &["dst", "fold"],
            include_str!("../../../../../kernels/leo/probe/traffic/traffic.metal"),
            "",
            true,
            false,
        )?))
    }

    /// (destination, fold): the fold's words add up to the same sum at every launch shape.
    fn call(&self, l: Launch, s: Span<'_>, dep: &Array) -> Result<[Array; 2]> {
        ensure!(
            !l.read || (s.at + s.vectors) * 16 <= bytes(s.src),
            "traffic: read past the source"
        );
        // A word per SIMD group. Only a line of threads may end in a smaller threadgroup: its words are the last ones.
        let line = l.grid[1..] == [1, 1] && l.group[0].is_multiple_of(32);
        ensure!(
            line || (0..3).all(|i| l.grid[i].is_multiple_of(l.group[i])),
            "traffic: grid {:?} in groups of {:?}",
            l.grid,
            l.group
        );
        let folds = if line {
            l.grid[0].div_ceil(32)
        } else {
            let groups: u32 = (0..3).map(|i| l.grid[i] / l.group[i]).product();
            groups * l.group.iter().product::<u32>().div_ceil(32)
        };
        let [vectors, base, at] = [s.vectors, s.base, s.at].map(|v| v as u32);
        let params = [vectors, base, at, 0, 0, 0, 0, 0];
        self.0
            .call(&KernelCall {
                inputs: &[s.src, &Array::from_slice(&params, &[8]), dep],
                template: &[
                    ("READ", TArg::Bool(l.read)),
                    ("WRITE", TArg::Bool(l.write)),
                    ("GEN", TArg::Bool(l.generate)),
                    ("BLOCK", TArg::Bool(l.block)),
                ],
                grid: l.grid,
                threadgroup: l.group,
                out_shapes: &[
                    &[if s.dst { s.vectors as i32 * 4 } else { 4 }],
                    &[folds as i32],
                ],
                out_dtypes: &[Dtype::U32, Dtype::U32],
                init_value: None,
            })?
            .try_into()
            .ok()
            .context("traffic outputs")
    }

    /// `size` bytes holding the generator's values from index 0.
    pub(super) fn pool(&self, size: usize) -> Result<Array> {
        let none = Array::from_slice(&[0u32; 8], &[8]);
        let l = Launch {
            write: true,
            generate: true,
            ..Launch::over(size / 16)
        };
        let s = Span {
            dst: true,
            ..Span::new(&none, 0, size / 16)
        };
        let [pool, _] = self.call(l, s, &none)?;
        eval(&[&pool])?;
        Ok(pool)
    }

    /// The fold of `vectors` generated values: no loads, no stores but the fold.
    pub(super) fn arithmetic(&self, any: &Array, vectors: usize, dep: &Array) -> Result<Array> {
        let l = Launch {
            generate: true,
            ..Launch::over(vectors)
        };
        let s = Span::new(any, 0, vectors);
        let [_, fold] = self.call(l, s, dep)?;
        Ok(fold)
    }

    /// The fold of a read of `vectors` of `a` from `at` on, on this grid and group.
    pub(super) fn read_on(
        &self,
        (grid, group): ([u32; 3], [u32; 3]),
        a: &Array,
        at: usize,
        vectors: usize,
        dep: &Array,
    ) -> Result<Array> {
        let l = Launch {
            read: true,
            ..Launch::on(grid, group)
        };
        let [_, fold] = self.call(l, Span::new(a, at, vectors), dep)?;
        Ok(fold)
    }
}

/// The sum of a fold's words.
pub(super) fn total(fold: &Array) -> Result<u32> {
    Ok(fold.to_vec::<u32>()?.into_iter().fold(0, u32::wrapping_add))
}

/// The intermediates of a chunk of `l` rows on one rank, (name, bytes).
fn intermediates(cfg: &Config, l: usize) -> Vec<(&'static str, usize)> {
    let (t, size) = (&cfg.text_config, cfg.omlx_deepseek_v41.tensor_shard.size);
    let (dim, hc, routes) = (cfg.dim(), cfg.hc_mult(), t.num_experts_per_tok * l);
    let (heads, inter) = (cfg.heads_local(size), cfg.moe_inter_local(size));
    vec![
        ("hc mixes", l * hc * (hc + 2) * 4),
        ("wkv output, kv norm", l * cfg.head_dim() * 2),
        ("router scores", l * t.n_routed_experts * 4),
        ("wq_a output, q norm", l * t.q_lora_rank * 2),
        (
            "wo_a output",
            l * cfg.o_groups_local(size) * t.o_lora_rank * 2,
        ),
        ("x, its fp8 round trip, a partial", l * dim * 2),
        ("gate, up or swiglu output", routes * inter * 2),
        ("gate and up", 2 * routes * inter * 2),
        ("q, attention output", l * heads * cfg.head_dim() * 2),
        ("h", l * hc * dim * 2),
        ("down output", routes * dim * 2),
    ]
}

/// The transit sizes: every intermediate at each of `rows` and the unpacked keys of 65,536 and 131,072 compressed rows;
/// equal sizes once.
fn sizes(cfg: &Config, rows: &[usize]) -> Vec<(usize, Vec<String>)> {
    let mut all = std::collections::BTreeMap::<usize, Vec<String>>::new();
    for &l in rows {
        for (name, b) in intermediates(cfg, l) {
            all.entry(b).or_default().push(format!("{name} @{l}"));
        }
    }
    for n in [65_536, 131_072] {
        for (name, width) in [
            ("index keys", cfg.index_head_dim()),
            ("compressed KV", cfg.head_dim()),
        ] {
            all.entry(n * width * 2)
                .or_default()
                .push(format!("unpacked {name}, {n} rows"));
        }
    }
    all.into_iter().collect()
}

/// A producer that stores X or only generates it, then a consumer that loads X or generates it: four cases per size,
/// `w` and `r` saying which. All four bind and allocate the same buffers, do the same arithmetic and end in the same
/// fold (checked here). With `r` alone the consumer loads an older copy of X, from another place in `pool` each time.
pub fn transit(cfg: &Config, pool: &Array, rows: &[usize]) -> Result<Vec<Case>> {
    let k = Rc::new(Traffic::new()?);
    let mut cases = Vec::new();
    for (size, names) in sizes(cfg, rows) {
        let vectors = size / 16;
        let places = bytes(pool) / size;
        ensure!(
            places >= 2,
            "transit: {size} bytes need a pool twice as big"
        );
        let mut want = None;
        for (w, r) in [(false, false), (false, true), (true, false), (true, true)] {
            let k = k.clone();
            let l = Launch {
                write: w,
                generate: true,
                ..Launch::over(vectors)
            };
            let case = Case::new(
                format!("{size}/w{}r{}", u8::from(w), u8::from(r)),
                "control",
                json!({"bytes": size, "w": w, "r": r, "threads": l.grid[0], "names": names}),
                vec![vec![pool.clone()]],
                move |rep, x, tag| {
                    let at = rep % places * vectors;
                    let old = Span {
                        src: &x[0],
                        at,
                        base: at,
                        vectors,
                        dst: true,
                    };
                    let [made, first] = k.call(l, old, tag)?;
                    // What the producer stored starts at 0 in a buffer of its own.
                    let (src, at) = if w { (&made, 0) } else { (&x[0], at) };
                    let l = Launch {
                        read: r,
                        write: false,
                        ..l
                    };
                    let s = Span {
                        src,
                        at,
                        dst: false,
                        ..old
                    };
                    let [_, fold] = k.call(l, s, &first)?;
                    Ok(vec![fold, made])
                },
            )?;
            let sum = total(&case.outputs(1)?[0])?;
            ensure!(
                *want.get_or_insert(sum) == sum,
                "transit {}: the folds differ",
                case.key
            );
            cases.push(case);
        }
    }
    Ok(cases)
}

/// The launches of a roof: (threads, threads per group).
const LAUNCHES: [(u32, u32); 6] = [
    (1 << 18, 256),
    (1 << 20, 256),
    (1 << 22, 256),
    (1 << 20, 128),
    (1 << 20, 512),
    (1 << 20, 1024),
];

/// What a roof moves, whatever the launch.
struct Work {
    what: &'static str,
    size: usize,
    read: bool,
    write: bool,
    copies: Vec<Vec<Array>>,
}

/// Plain reads of `weights` (256 MiB pieces of the routed experts' codes, another layer and matrix each time) and reads,
/// writes and copies of residual-sized arrays, each at every launch and in both orders. The folds of one operation agree
/// over all of them (checked here).
pub fn roofs(pool: &Array, weights: Option<&Layers>, residuals: &[usize]) -> Result<Vec<Case>> {
    let mut work = Vec::new();
    if let Some(w) = weights {
        let codes: Vec<Vec<Array>> = w
            .layers
            .iter()
            .flat_map(|(_, l)| [&l.ffn.experts_w1, &l.ffn.experts_w3, &l.ffn.experts_w2])
            .map(|p| Ok(vec![ops::reshape(&p.weight, &[-1])?]))
            .collect::<Result<_>>()?;
        let size = codes
            .iter()
            .map(|c| bytes(&c[0]))
            .min()
            .context("no weights")?
            .min(256 << 20);
        work.push(Work {
            what: "weights",
            size: size / 4096 * 4096,
            read: true,
            write: false,
            copies: codes,
        });
    }
    for &size in residuals {
        for (read, write) in [(true, false), (false, true), (true, true)] {
            work.push(Work {
                what: "array",
                size,
                read,
                write,
                copies: vec![vec![pool.clone()]],
            });
        }
    }
    let k = Rc::new(Traffic::new()?);
    let mut cases = Vec::new();
    for Work {
        what,
        size,
        read,
        write,
        copies,
    } in work
    {
        let vectors = size / 16;
        let mut want = None;
        for (threads, group) in LAUNCHES {
            for block in [false, true] {
                let k = k.clone();
                let l = Launch {
                    read,
                    write,
                    block,
                    ..Launch::on([threads, 1, 1], [group, 1, 1])
                };
                let op = match (read, write) {
                    (true, true) => "copy",
                    (true, false) => "read",
                    _ => "write",
                };
                let order = if block { "block" } else { "wave" };
                let case = Case::new(
                    format!("{what}/{op}/{size}/{threads}x{group}/{order}"),
                    "control",
                    json!({"what": what, "op": op, "bytes": size, "threads": threads, "group": group, "order": order,
                           "read_bytes": if read { size } else { 0 }, "write_bytes": if write { size } else { 0 }}),
                    copies.clone(),
                    move |rep, x, tag| {
                        let places = (bytes(&x[0]) / size).max(1);
                        let s = Span {
                            dst: write,
                            ..Span::new(&x[0], rep % places * vectors, vectors)
                        };
                        let [dst, fold] = k.call(l, s, tag)?;
                        Ok(vec![fold, dst])
                    },
                )?;
                let sum = total(&case.outputs(0)?[0])?;
                ensure!(
                    *want.get_or_insert(sum) == sum,
                    "{}: the fold differs from another launch's",
                    case.key
                );
                cases.push(case);
            }
        }
    }
    Ok(cases)
}

#[cfg(test)]
mod tests {
    use super::super::tests::check;
    use super::*;

    #[test]
    fn traffic_moves_what_it_says() -> Result<()> {
        let _g = leo_mlx::test::gpu_lock();
        let k = Traffic::new()?;
        let pool = k.pool(1 << 20)?;
        let want: Vec<u32> = (0..1u32 << 18).map(|j| j.wrapping_mul(1664525)).collect();
        assert_eq!(pool.to_vec::<u32>()?, want);
        let sum = want.iter().fold(0u32, |a, b| a.wrapping_add(*b));
        // full threadgroups, then a last one of 224 threads
        for threads in [1 << 14, (1 << 14) - 32] {
            let launch = ([threads, 1, 1], [256, 1, 1]);
            let read = k.read_on(launch, &pool, 0, 1 << 16, &pool)?;
            assert_eq!(total(&read)?, sum, "{threads}");
        }
        // A copy from the middle, in both orders and with more threads than vectors.
        for (block, threads) in [(false, 256), (true, 256), (true, 4096), (false, 512)] {
            let l = Launch {
                read: true,
                write: true,
                block,
                ..Launch::on([threads, 1, 1], [256, 1, 1])
            };
            let s = Span {
                dst: true,
                ..Span::new(&pool, 100, 1000)
            };
            let [dst, fold] = k.call(l, s, &pool)?;
            assert_eq!(dst.to_vec::<u32>()?, want[400..4400]);
            let part = want[400..4400].iter().fold(0u32, |a, b| a.wrapping_add(*b));
            assert_eq!(total(&fold)?, part, "{block} {threads}");
        }
        Ok(())
    }

    /// The four forms of every size fold alike (checked by `transit`) and run as chains.
    #[test]
    fn transit_and_roofs() -> Result<()> {
        let _g = leo_mlx::test::gpu_lock_for(4_000_000_000);
        let pool = Traffic::new()?.pool(768 << 20)?;
        let cfg = Config::from_dir(&leo_paths::model_meta())?;
        let t = transit(&cfg, &pool, &[128])?;
        assert_eq!(t.len(), 4 * (11 + 4));
        check(&t[..8])?;
        let r = roofs(&pool, None, &[1 << 20])?;
        assert_eq!(r.len(), 36);
        check(&r)
    }
}
