//! `probe moe`: the verify MoE's kernel paths ([`Path`]) timed alone over every layer on replayed routes. The routes
//! of a [`Routes`] set are injected as gate scores (a chosen expert scores 1 - slot / 64, the others 0, bias 0), so
//! the gate GEMV is not timed and every path routes the rows to the recorded experts in the recorded slot order. The
//! weights are the model's layers, or random MXFP4 / MXFP8 weights at the model's per-rank shapes in a few copies
//! that the layers cycle through, so consecutive layers read different memory as in the model. Measurement only.

use std::path::Path as FsPath;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use leo_mlx::{Array, Dtype, eval, ops};

use super::Rng;
use crate::kernels::dspark_verify::VerifyKernels;
use crate::kernels::dspark_verify::ffn::{
    MMA_MAX_ROWS, MoePath, MoeWeights, MxRef, VerifyFfnKernels,
};
use crate::kernels::moe_grouped::Shared;
use crate::{Config, Model};

/// The most rows a case takes (the verify block's).
pub const MAX_ROWS: usize = 32;

/// The kernels of a timed case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    /// `moe_up_nb`, `moe_down_routed_nb`, `moe_down_shared_nb` (`mma = false`).
    Rows,
    /// The `_mma` tiles (at most 16 rows).
    Tiles,
    /// The expert-grouped routed MoE with the shared expert on the tiles' helpers.
    Grouped,
    /// The expert-grouped routed MoE with the shared expert on the rows kernels' arithmetic: bitwise [`Path::Rows`].
    GroupedRows,
    /// The grouped path's prefixes: `plan` (routing and work items, the same for both shared-expert arithmetics); +
    /// `up` (routed and shared); + `down` (all but the shared down and the slot sum). The shared expert of `up` and
    /// `down` is on the tiles' helpers.
    GroupedPlan,
    GroupedUp,
    GroupedDown,
}

impl Path {
    pub const ALL: [Path; 7] = [
        Path::Rows,
        Path::Tiles,
        Path::Grouped,
        Path::GroupedRows,
        Path::GroupedPlan,
        Path::GroupedUp,
        Path::GroupedDown,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Path::Rows => "rows",
            Path::Tiles => "tiles",
            Path::Grouped => "grouped",
            Path::GroupedRows => "grouped-rows",
            Path::GroupedPlan => "grouped-plan",
            Path::GroupedUp => "grouped-up",
            Path::GroupedDown => "grouped-down",
        }
    }

    /// Whether it runs a block of `rows` rows (the tiles take at most 16).
    pub fn takes(self, rows: usize) -> bool {
        (1..=MAX_ROWS).contains(&rows) && (self != Path::Tiles || rows <= MMA_MAX_ROWS as usize)
    }
}

/// A route set: u16 little-endian expert ids [samples, layers, rows, topk] (`docs/ops.md`, "Measurement tools").
pub struct Routes {
    pub rows: usize,
    pub layers: usize,
    pub topk: usize,
    ids: Vec<u16>,
}

impl Routes {
    /// The rows of a route set named `b<R>` (R rows of independent decode streams) or `v<S>x<K>` (S sequences of K
    /// adjacent verify rows each: S · K rows).
    pub fn rows_of_name(name: &str) -> Option<usize> {
        let num = |s: &str| s.parse::<usize>().ok().filter(|&n| n >= 1);
        if let Some(r) = name.strip_prefix('b') {
            return num(r);
        }
        let (s, k) = name.strip_prefix('v')?.split_once('x')?;
        Some(num(s)? * num(k)?)
    }

    /// The set in `path` (`<name>.bin`, its rows from the name) for `layers` layers of `topk` experts.
    pub fn read(path: &FsPath, layers: usize, topk: usize) -> Result<Self> {
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .with_context(|| format!("route set {}: no name", path.display()))?;
        let rows = Self::rows_of_name(name)
            .with_context(|| format!("route set {name}: want b<R> or v<S>x<K>"))?;
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_bytes(&bytes, rows, layers, topk).with_context(|| format!("route set {name}"))
    }

    pub fn from_bytes(bytes: &[u8], rows: usize, layers: usize, topk: usize) -> Result<Self> {
        let per = rows * layers * topk * 2;
        ensure!(
            per > 0 && !bytes.is_empty() && bytes.len().is_multiple_of(per),
            "{} bytes is no whole number of samples of [{layers}, {rows}, {topk}] u16",
            bytes.len()
        );
        let ids: Vec<u16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        for (i, set) in ids.chunks(topk).enumerate() {
            let mut s = set.to_vec();
            s.sort_unstable();
            s.dedup();
            ensure!(s.len() == topk, "route {i}: repeated expert in {set:?}");
        }
        Ok(Self {
            rows,
            layers,
            topk,
            ids,
        })
    }

    pub fn samples(&self) -> usize {
        self.ids.len() / (self.layers * self.rows * self.topk)
    }

    /// The rows' experts of sample `s`, layer `l`: [rows · topk].
    fn set(&self, s: usize, l: usize) -> &[u16] {
        let n = self.rows * self.topk;
        let o = (s * self.layers + l) * n;
        &self.ids[o..o + n]
    }

    /// Distinct experts per layer, the mean over samples and layers.
    pub fn mean_distinct(&self) -> f64 {
        let mut total = 0usize;
        for s in 0..self.samples() {
            for l in 0..self.layers {
                let mut u = self.set(s, l).to_vec();
                u.sort_unstable();
                u.dedup();
                total += u.len();
            }
        }
        total as f64 / (self.samples() * self.layers) as f64
    }
}

/// Random MoE weights at the per-rank shapes.
struct Synthetic {
    w1: (Array, Array),
    w3: (Array, Array),
    w2: (Array, Array),
    sw1: (Array, Array),
    sw3: (Array, Array),
    sw2: (Array, Array),
}

/// The layers' weights.
enum Layers<'a> {
    Model(&'a Model),
    Synthetic(Vec<Synthetic>),
}

/// Routes prepared as kernel inputs: per sample and layer, the gate scores f32 [rows · ne] and random act-quantized
/// rows f32 [rows · dim].
pub struct Prepared {
    pub rows: usize,
    pub samples: usize,
    pub layers: usize,
    inputs: Vec<Vec<(Array, Array)>>,
}

/// The verify MoE kernels and the weights of every layer.
pub struct MoeProbe<'a> {
    k: VerifyFfnKernels,
    layers: Layers<'a>,
    zero_bias: Array,
    /// Unused: the gate is not run (scores are injected).
    no_gate: Array,
}

impl<'a> MoeProbe<'a> {
    /// On the model's own layers (this rank's experts).
    pub fn of_model(m: &'a Model) -> Result<Self> {
        Self::new(&m.cfg, m.size, Layers::Model(m))
    }

    /// On `copies` sets of random weights at the per-rank shapes of rank of `size`; layer l reads copy l % copies.
    pub fn synthetic(
        cfg: &Config,
        size: usize,
        copies: usize,
        seed: u64,
    ) -> Result<MoeProbe<'static>> {
        ensure!(copies >= 1, "synthetic weights: 0 copies");
        let k = VerifyKernels::new(cfg, size)?.ffn;
        let d = k.dims().clone();
        let (dim, inter, ne) = (d.dim, d.inter, d.n_experts);
        let mut r = Rng::new(seed);
        let mut fp4 = |shape: &[i32]| -> Result<(Array, Array)> {
            let n: usize = shape.iter().map(|&x| x as usize).product();
            let w: Vec<u32> = (0..n).map(|_| r.next_u64() as u32).collect();
            let mut s_shape = shape.to_vec();
            *s_shape.last_mut().unwrap() = shape[shape.len() - 1] * 8 / 32;
            let ns = n * 8 / 32;
            // e8m0 scales from 2^-8 to 2^-1, as the kernel tests'
            let s: Vec<u8> = (0..ns).map(|_| 119 + (r.next_u64() % 8) as u8).collect();
            let (w, s) = (
                Array::from_slice(&w, shape),
                Array::from_slice(&s, &s_shape),
            );
            eval(&[&w, &s])?;
            Ok((w, s))
        };
        let mut copies_v = Vec::with_capacity(copies);
        for _ in 0..copies {
            let w1 = fp4(&[ne, inter, dim / 8])?;
            let w3 = fp4(&[ne, inter, dim / 8])?;
            let w2 = fp4(&[ne, dim, inter / 8])?;
            copies_v.push((w1, w3, w2));
        }
        let mut fp8 = |rows: i32, k: i32| -> Result<(Array, Array)> {
            let n = (rows * k / 4) as usize;
            // e4m3 bytes without the NaN codes
            let w: Vec<u32> = (0..n)
                .map(|_| {
                    let b = (r.next_u64() as u32)
                        .to_le_bytes()
                        .map(|b| if b & 0x7f == 0x7f { b - 1 } else { b });
                    u32::from_le_bytes(b)
                })
                .collect();
            let s: Vec<u8> = (0..(rows * k / 32) as usize)
                .map(|_| 119 + (r.next_u64() % 8) as u8)
                .collect();
            let (w, s) = (
                Array::from_slice(&w, &[rows, k / 4]),
                Array::from_slice(&s, &[rows, k / 32]),
            );
            eval(&[&w, &s])?;
            Ok((w, s))
        };
        let mut layers = Vec::with_capacity(copies);
        for (w1, w3, w2) in copies_v {
            layers.push(Synthetic {
                w1,
                w3,
                w2,
                sw1: fp8(inter, dim)?,
                sw3: fp8(inter, dim)?,
                sw2: fp8(dim, inter)?,
            });
        }
        MoeProbe::with_kernels(k, Layers::Synthetic(layers))
    }

    fn new(cfg: &Config, size: usize, layers: Layers<'a>) -> Result<Self> {
        Self::with_kernels(VerifyKernels::new(cfg, size)?.ffn, layers)
    }

    fn with_kernels(k: VerifyFfnKernels, layers: Layers<'a>) -> Result<Self> {
        let ne = k.dims().n_experts;
        let zero_bias = Array::from_slice(&vec![0.0f32; ne as usize], &[ne]);
        let no_gate = Array::from_slice(&[0.0f32], &[1]);
        eval(&[&zero_bias, &no_gate])?;
        Ok(Self {
            k,
            layers,
            zero_bias,
            no_gate,
        })
    }

    /// The bytes of one routed expert's weights and scales (w1, w3, w2), and of the shared expert's.
    pub fn expert_bytes(&self) -> (u64, u64) {
        let d = self.k.dims();
        let (dim, inter) = (d.dim as u64, d.inter as u64);
        // MXFP4: half a byte per value plus one scale byte per 32; MXFP8: one byte plus one per 32
        let routed = 3 * dim * inter / 2 + 3 * dim * inter / 32;
        let shared = 3 * dim * inter + 3 * dim * inter / 32;
        (routed, shared)
    }

    /// The model's routed experts per token (`topk`) and expert count.
    pub fn routing(&self) -> (usize, usize) {
        let d = self.k.dims();
        (d.topk as usize, d.n_experts as usize)
    }

    fn weights(&self, l: usize) -> MoeWeights<'_> {
        fn mx(p: &(Array, Array)) -> MxRef<'_> {
            MxRef {
                weight: &p.0,
                scales: &p.1,
            }
        }
        let w = match &self.layers {
            Layers::Model(m) => MoeWeights::of(&m.layers[l % m.layers.len()].ffn),
            Layers::Synthetic(c) => {
                let s = &c[l % c.len()];
                MoeWeights {
                    gate_w: &self.no_gate,
                    gate_bias: &self.zero_bias,
                    w1: mx(&s.w1),
                    w3: mx(&s.w3),
                    w2: mx(&s.w2),
                    sw1: mx(&s.sw1),
                    sw3: mx(&s.sw3),
                    sw2: mx(&s.sw2),
                }
            }
        };
        MoeWeights {
            gate_bias: &self.zero_bias,
            ..w
        }
    }

    /// The route set as kernel inputs (evaluated); the rows' activations are random (`seed`).
    pub fn prepare(&self, routes: &Routes, seed: u64) -> Result<Prepared> {
        let (topk, ne) = self.routing();
        ensure!(
            routes.topk == topk,
            "route set of top-{}, the model routes to {topk}",
            routes.topk
        );
        ensure!(
            (1..=MAX_ROWS).contains(&routes.rows),
            "route set of {} rows (want 1..={MAX_ROWS})",
            routes.rows
        );
        if let Some(&e) = routes.ids.iter().find(|&&e| usize::from(e) >= ne) {
            bail!("expert {e} of {ne}");
        }
        let (rows, dim) = (routes.rows, self.k.dims().dim);
        let mut r = Rng::new(seed);
        let mut inputs = Vec::with_capacity(routes.samples());
        for s in 0..routes.samples() {
            let mut layers = Vec::with_capacity(routes.layers);
            for l in 0..routes.layers {
                let mut sc = vec![0.0f32; rows * ne];
                for (i, &e) in routes.set(s, l).iter().enumerate() {
                    sc[(i / topk) * ne + usize::from(e)] = 1.0 - (i % topk) as f32 / 64.0;
                }
                let scores = Array::from_slice(&sc, &[(rows * ne) as i32]);
                let xq = r.f32_array(&[rows as i32 * dim], 1.0);
                eval(&[&scores, &xq])?;
                layers.push((scores, xq));
            }
            inputs.push(layers);
        }
        Ok(Prepared {
            rows,
            samples: routes.samples(),
            layers: routes.layers,
            inputs,
        })
    }

    /// Every layer's MoE of sample `s` on `path` (lazy), the layers in sequence as in the model: layer l + 1's rows
    /// depend on layer l's output (its first value times 0 added to them, which leaves them unchanged), so no two
    /// layers' kernels run at once. Returns every layer's outputs.
    pub fn build(&self, p: &Prepared, s: usize, path: Path) -> Result<Vec<Array>> {
        ensure!(path.takes(p.rows), "{} at {} rows", path.name(), p.rows);
        let zero = Array::from_slice(&[0.0f32], &[1]);
        let mut outs: Vec<Array> = Vec::with_capacity(p.layers);
        for (l, (scores, xq)) in p.inputs[s].iter().enumerate() {
            let xq = match outs.last() {
                None => xq.clone(),
                Some(o) => {
                    let n: i32 = o.shape().iter().product();
                    let first = ops::slice(&ops::reshape(o, &[n])?, &[0], &[1], &[1])?;
                    ops::add(
                        xq,
                        &ops::multiply(&ops::astype(&first, Dtype::F32)?, &zero)?,
                    )?
                }
            };
            let xq = &xq;
            let w = self.weights(l);
            let moe = |m: MoePath| -> Result<Array> { Ok(self.k.moe_on(scores, xq, &w, m)?.0) };
            let stages = || self.k.grouped().stages(scores, xq, &w, Shared::Tiles);
            match path {
                Path::Rows => outs.push(moe(MoePath::Rows)?),
                Path::Tiles => outs.push(moe(MoePath::Tiles)?),
                Path::Grouped => outs.push(moe(MoePath::Grouped)?),
                Path::GroupedRows => outs.push(moe(MoePath::GroupedRows)?),
                Path::GroupedPlan => outs.push(stages()?.order),
                Path::GroupedUp => {
                    let s = stages()?;
                    outs.extend([s.hqs, s.hq]);
                }
                Path::GroupedDown => {
                    let s = stages()?;
                    outs.extend([s.sd, s.y]);
                }
            }
        }
        Ok(outs)
    }

    /// A grouped path against the per-slot path of its band, every layer of sample `s`: `Grouped` against the tiles
    /// (in blocks of at most 16 rows), `GroupedRows` against the rows kernels (the whole block). Returns the number
    /// of outputs whose bits differ, and whether every layer's routed experts are equal.
    pub fn compare(&self, p: &Prepared, s: usize, grouped: Path) -> Result<(usize, bool)> {
        let (got_path, want_path, chunk) = match grouped {
            Path::Grouped => (MoePath::Grouped, MoePath::Tiles, MMA_MAX_ROWS),
            Path::GroupedRows => (MoePath::GroupedRows, MoePath::Rows, p.rows as i32),
            _ => bail!("compare: {} is no grouped path", grouped.name()),
        };
        let (dim, ne) = (self.k.dims().dim, self.k.dims().n_experts);
        let (mut diff, mut idx_equal) = (0usize, true);
        let rows = |a: &Array, width: i32, r0: i32, r1: i32| {
            ops::slice(a, &[r0 * width], &[r1 * width], &[1])
        };
        let nb = p.rows as i32;
        for (l, (scores, xq)) in p.inputs[s].iter().enumerate() {
            let w = self.weights(l);
            let (got, got_idx) = self.k.moe_on(scores, xq, &w, got_path)?;
            let (mut want, mut want_idx) = (Vec::new(), Vec::new());
            for r0 in (0..nb).step_by(chunk as usize) {
                let r1 = (r0 + chunk).min(nb);
                let (o, i) = self.k.moe_on(
                    &rows(scores, ne, r0, r1)?,
                    &rows(xq, dim, r0, r1)?,
                    &w,
                    want_path,
                )?;
                want.extend(bits(&o)?);
                want_idx.extend(i.to_vec::<i32>()?);
            }
            let g = bits(&got)?;
            ensure!(
                g.len() == want.len(),
                "compare: {} against {} outputs",
                g.len(),
                want.len()
            );
            diff += g.iter().zip(&want).filter(|(a, b)| a != b).count();
            idx_equal &= got_idx.to_vec::<i32>()? == want_idx;
        }
        Ok((diff, idx_equal))
    }

    /// `warmup` untimed and `reps` timed evaluations of every path in `paths`, interleaved: each rep runs every path
    /// once on sample rep % samples, in order on even reps and in reverse on odd ones, so a drift during the run
    /// weighs on every path alike. The graph is built before each timed evaluation. Returns, per path, the ms per
    /// layer of each timed rep.
    pub fn time(
        &self,
        p: &Prepared,
        paths: &[Path],
        warmup: usize,
        reps: usize,
    ) -> Result<Vec<Vec<f64>>> {
        ensure!(reps >= 1, "0 reps");
        let mut t = vec![Vec::with_capacity(reps); paths.len()];
        for rep in 0..warmup.max(1) + reps {
            let order: Vec<usize> = if rep % 2 == 0 {
                (0..paths.len()).collect()
            } else {
                (0..paths.len()).rev().collect()
            };
            for i in order {
                let outs = self.build(p, rep % p.samples, paths[i])?;
                let t0 = Instant::now();
                eval(&outs.iter().collect::<Vec<_>>())?;
                let ms = t0.elapsed().as_secs_f64() * 1e3 / p.layers as f64;
                if rep >= warmup.max(1) {
                    t[i].push(ms);
                }
            }
        }
        Ok(t)
    }
}

fn bits(a: &Array) -> Result<Vec<u16>> {
    ops::view(a, Dtype::U16)?.to_vec::<u16>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_set_names_and_layout() {
        assert_eq!(Routes::rows_of_name("b1"), Some(1));
        assert_eq!(Routes::rows_of_name("b32"), Some(32));
        assert_eq!(Routes::rows_of_name("v6x5"), Some(30));
        assert_eq!(Routes::rows_of_name("v1x8"), Some(8));
        assert_eq!(Routes::rows_of_name("v4x2"), Some(8));
        for bad in ["b0", "b", "v6", "vx5", "routes", "c4"] {
            assert_eq!(Routes::rows_of_name(bad), None, "{bad}");
        }
        // 2 samples, 2 layers, 3 rows, top-2
        let ids: Vec<u16> = (0..24).map(|i| i as u16).collect();
        let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        let r = Routes::from_bytes(&bytes, 3, 2, 2).unwrap();
        assert_eq!(r.samples(), 2);
        assert_eq!(r.set(1, 0), &[12, 13, 14, 15, 16, 17]);
        assert_eq!(r.mean_distinct(), 6.0);
        assert!(Routes::from_bytes(&bytes[..22], 3, 2, 2).is_err());
        let rep: Vec<u8> = [1u16, 1].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!(
            Routes::from_bytes(&rep, 1, 1, 2).is_err(),
            "a repeated expert"
        );
        assert!(Path::Tiles.takes(16) && !Path::Tiles.takes(17));
        assert!(Path::Grouped.takes(32) && !Path::Grouped.takes(33) && !Path::Rows.takes(0));
        assert!(Path::GroupedRows.takes(2) && !Path::GroupedRows.takes(33));
        let names: Vec<_> = Path::ALL.iter().map(|p| p.name()).collect();
        assert_eq!(
            names,
            [
                "rows",
                "tiles",
                "grouped",
                "grouped-rows",
                "grouped-plan",
                "grouped-up",
                "grouped-down"
            ]
        );
    }

    /// Every grouped path is byte-equal to the per-slot path of its band on small blocks (2..=8 rows and 12), on
    /// route sets of recorded shape (distinct experts, mixed overlap), and each path builds and times.
    #[test]
    fn grouped_paths_equal_their_bands() {
        let _g = leo_mlx::test::gpu_lock();
        let cfg = Config::from_dir(&leo_paths::reduced_model()).unwrap();
        let probe = MoeProbe::synthetic(&cfg, 2, 1, 7).unwrap();
        let (topk, ne) = probe.routing();
        let mut rng = Rng::new(11);
        for rows in [1usize, 2, 3, 4, 5, 6, 8, 12] {
            // 2 samples x 3 layers; every row draws topk distinct experts from a pool of 10 (heavy overlap) or
            // from all (little overlap)
            let layers = 3;
            let mut ids: Vec<u16> = Vec::new();
            for sample in 0..2 {
                let pool = if sample == 0 { 10.min(ne) } else { ne };
                for _ in 0..layers * rows {
                    let mut row: Vec<u16> = Vec::new();
                    while row.len() < topk {
                        let e = (rng.next_u64() % pool as u64) as u16;
                        if !row.contains(&e) {
                            row.push(e);
                        }
                    }
                    ids.extend(row);
                }
            }
            let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
            let routes = Routes::from_bytes(&bytes, rows, layers, topk).unwrap();
            let p = probe.prepare(&routes, 5).unwrap();
            for s in 0..2 {
                for path in [Path::Grouped, Path::GroupedRows] {
                    let (diff, idx_equal) = probe.compare(&p, s, path).unwrap();
                    assert!(
                        diff == 0 && idx_equal,
                        "{} {rows} rows sample {s}: {diff} outputs differ, idx equal {idx_equal}",
                        path.name()
                    );
                }
            }
            let paths: Vec<Path> = Path::ALL.into_iter().filter(|x| x.takes(rows)).collect();
            let t = probe.time(&p, &paths, 0, 2).unwrap();
            assert!(
                t.iter()
                    .all(|v| v.len() == 2 && v.iter().all(|&ms| ms > 0.0))
            );
            assert!(probe.compare(&p, 0, Path::Rows).is_err());
        }
    }
}
