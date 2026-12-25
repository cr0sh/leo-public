//! The routed MoE's sorted MXFP4 expert matmuls on the tensor units (NAX), as JIT `MetalKernel`s: oMLX's segmented
//! sorted `gather_qmm` (kernels/leo/moe_nax, adapted from `omlx/patches/m5_gather_qmm_nax.py`; PROVENANCE.md there).
//!
//! A one-threadgroup pre-pass ([`MoeNax::routing`]) cuts the expert-sorted routes into single-expert tiles of at most
//! `BM` rows; [`MoeNax::gate_up`] computes both projections of a tile from the token rows through the route -> token
//! row map (no `take` copy) with the gate and up weights paired in one tile, and [`MoeNax::down`] is the plain sorted
//! product. Every output element is the same `bf16(e8m0) * e2m1` dequantization and the same 16x32x16 tensor ops in
//! ascending K order, accumulated in fp32 and rounded once, as MLX 0.33.0's `gather_qmm(sorted_indices = true)`:
//! byte-identical (tests/moe_nax.rs). [`Plan`] only changes which threadgroup computes which element.

use anyhow::{Result, ensure};

use crate::ops::Quantized;
use crate::{Array, Dtype, KernelCall, MetalKernel, TArg};

macro_rules! moe_nax_file {
    ($name:literal) => {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../kernels/leo/moe_nax/",
            $name
        ))
    };
}

/// Output tile width and column simdgroups (fixed in gqmm.h).
const BN: i32 = 64;
const WN: u32 = 2;
/// The largest expert count the pre-pass handles (its run bounds live in threadgroup memory).
const MAX_EXPERTS: i32 = 2048;

/// The matmul's schedule: `Seg` dequantizes each BK-deep weight tile between two barriers (MLX's segmented
/// kernel); `Db` double-buffers 64-deep weight tiles with one barrier per K step; `Staged` is `Db` with MLX's
/// staged split (`fp_qmm_t_nax_staged`: each simdgroup 16 rows by all 64 columns, or by 32 in a tile at most half
/// full, the next K step's activations read ahead), byte-identical to `Db`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sched {
    Seg,
    Db,
    Staged,
}

/// One kernel configuration: schedule, tile rows (64, 96 or 128), K step (64 or 128), row tiles per grid-x group
/// (0: MLX's (column, tile) grid) and extra threadgroup memory in bytes (fewer resident threadgroups).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub sched: Sched,
    pub bm: i32,
    pub bk: i32,
    pub gx: i32,
    pub pad: i32,
}

/// [`Plan::pick`]'s table: (fewest mean routes per expert, plan), ascending.
const PICKS: [(f64, Plan); 2] = [
    (0.0, Plan::new(Sched::Staged, 64, 64, 32, 0)),
    (96.0, Plan::new(Sched::Seg, 128, 128, 32, 8192)),
];
/// The plan for K or N not a multiple of 64.
const RAGGED: Plan = Plan::new(Sched::Seg, 64, 64, 0, 0);

impl Plan {
    const fn new(sched: Sched, bm: i32, bk: i32, gx: i32, pad: i32) -> Plan {
        Plan {
            sched,
            bm,
            bk,
            gx,
            pad,
        }
    }

    /// The plan for a call from the mean routes per expert, at DeepSeek-V4.1's expert shapes (K 5120 / N 2304
    /// gate+up, K 1152 / N 5120 down, 384 experts): below 96 routes per expert 64-row staged tiles (every prefill
    /// chunk of the real model: measured on real routes from 246 to 4096 rows, docs/kernels.md), else 128-row seg
    /// tiles with 128-deep K steps, all with the tile-on-x layout. Ragged K or N keeps 64-row seg tiles. A
    /// function of the shapes only, so both ranks pick the same plan.
    pub fn pick(routes: i32, experts: i32, k: i32, n: i32) -> Plan {
        if k % 64 != 0 || n % 64 != 0 {
            return RAGGED;
        }
        let per_expert = routes as f64 / experts.max(1) as f64;
        PICKS
            .iter()
            .rev()
            .find(|(min, _)| per_expert >= *min)
            .map_or(PICKS[0].1, |&(_, p)| p)
    }

    /// Every plan [`Plan::pick`] can return for K and N, to compile the kernels before the first call.
    pub fn picks(k: i32, n: i32) -> Vec<Plan> {
        if k % 64 != 0 || n % 64 != 0 {
            vec![RAGGED]
        } else {
            PICKS.iter().map(|&(_, p)| p).collect()
        }
    }

    pub fn describe(&self) -> String {
        let s = match self.sched {
            Sched::Seg => "seg",
            Sched::Db => "db",
            Sched::Staged => "staged",
        };
        let mut d = format!("{s} {}x{BN} bk{}", self.bm, self.bk);
        if self.gx > 0 {
            d += &format!(" gx{}", self.gx);
        }
        if self.pad > 0 {
            d += &format!(" pad{}", self.pad);
        }
        d
    }

    fn check(&self, k: i32, n: i32) -> Result<()> {
        ensure!(
            matches!(self.bm, 64 | 96 | 128) && matches!(self.bk, 64 | 128),
            "moe_nax: plan {self:?}"
        );
        ensure!(
            self.sched == Sched::Seg || (self.bk == 64 && k % 64 == 0 && n % 64 == 0),
            "moe_nax: db and staged need 64-deep K steps and K, N multiples of 64 ({self:?}, K {k}, N {n})"
        );
        ensure!(
            self.gx >= 0 && self.pad >= 0 && self.pad % 2 == 0,
            "moe_nax: plan {self:?}"
        );
        Ok(())
    }
}

/// The tile list of one expert-sorted route list: `(row_start, expert, rows, 0)` per tile, expert-major.
pub struct Routing {
    tiles: Array,
    count: Array,
    plan: Plan,
    routes: i32,
    experts: i32,
    max_tiles: i32,
}

impl Routing {
    /// The tile list and its count (a benchmark times the tile scan alone through them).
    pub fn outputs(&self) -> [Array; 2] {
        [self.tiles.clone(), self.count.clone()]
    }

    /// The grid's bound on the tile count.
    pub fn tile_bound(&self) -> i32 {
        self.max_tiles
    }

    /// This routing with the kernel grids cut to the real tile count, to price the empty threadgroups of the
    /// bound. Reads the count back (a host sync), so only a benchmark calls it.
    pub fn trimmed(&self) -> Result<Routing> {
        crate::eval(&[&self.count])?;
        let n = self.count.to_vec::<u32>()?[0] as i32;
        Ok(Routing {
            tiles: self.tiles.clone(),
            count: self.count.clone(),
            plan: self.plan,
            routes: self.routes,
            experts: self.experts,
            max_tiles: n,
        })
    }

    pub fn plan(&self) -> Plan {
        self.plan
    }
}

/// The kernels (compiled by MLX on first use per template instantiation).
pub struct MoeNax {
    scan: MetalKernel,
    gate_up: MetalKernel,
    down: MetalKernel,
}

fn int(v: &[i32]) -> Array {
    Array::from_slice(v, &[v.len() as i32])
}

fn check_mxfp4(q: &Quantized, experts: i32, k: i32) -> Result<(i32, i32)> {
    ensure!(
        q.mode == "mxfp4" && q.bits == 4 && q.group_size == 32 && q.biases.is_none(),
        "moe_nax: MXFP4 (group 32) weights only, got {} {}-bit group {}",
        q.mode,
        q.bits,
        q.group_size
    );
    let ws = q.w.shape();
    ensure!(
        ws.len() == 3 && q.w.dtype() == Dtype::U32 && ws[2] * 8 == k,
        "moe_nax: weight {ws:?} {:?} for K {k}",
        q.w.dtype()
    );
    ensure!(
        q.scales.dtype() == Dtype::U8 && q.scales.shape() == [ws[0], ws[1], k / 32],
        "moe_nax: scales {:?} for weight {ws:?}",
        q.scales.shape()
    );
    ensure!(
        ws[0] == experts,
        "moe_nax: {} experts in the weight, {experts} routed",
        ws[0]
    );
    Ok((ws[0], ws[1]))
}

impl MoeNax {
    pub fn new() -> Result<Self> {
        let header = format!(
            "{}\n{}",
            leo_mlx_sys::MLX_NAX_HEADER,
            moe_nax_file!("gqmm.h")
        );
        Ok(Self {
            scan: MetalKernel::new(
                "leo_moe_nax_tile_scan",
                &["idx", "params"],
                &["tiles", "tile_count"],
                moe_nax_file!("tile_scan.metal"),
                moe_nax_file!("tile_scan.h"),
                true,
                false,
            )?,
            gate_up: MetalKernel::new(
                "leo_moe_nax_mxfp4_gate_up",
                &[
                    "x",
                    "w",
                    "scales",
                    "wu",
                    "su",
                    "tiles",
                    "tile_count",
                    "params",
                    "rmap",
                ],
                &["y", "yu"],
                moe_nax_file!("gate_up.metal"),
                &header,
                true,
                false,
            )?,
            down: MetalKernel::new(
                "leo_moe_nax_mxfp4",
                &["x", "w", "scales", "tiles", "tile_count", "params"],
                &["y"],
                moe_nax_file!("down.metal"),
                &header,
                true,
                false,
            )?,
        })
    }

    /// The tiles of `ids` (u32 `[R]`, R >= 8, each expert's routes one contiguous run, as a sort by expert
    /// gives) for `plan` (usually [`Plan::pick`]).
    pub fn routing(&self, ids: &Array, experts: i32, plan: Plan) -> Result<Routing> {
        let s = ids.shape();
        ensure!(
            s.len() == 1 && ids.dtype() == Dtype::U32,
            "moe_nax: ids {s:?} {:?}, want u32 [R]",
            ids.dtype()
        );
        let routes = s[0];
        // Fewer than 8 values would be bound as a constant buffer.
        ensure!(routes >= 8, "moe_nax: {routes} routes, want at least 8");
        ensure!(
            (1..=MAX_EXPERTS).contains(&experts),
            "moe_nax: {experts} experts"
        );
        let max_tiles = (routes + plan.bm - 1) / plan.bm + experts.min(routes);
        let out = self.scan.call(&KernelCall {
            inputs: &[ids, &int(&[routes, experts, max_tiles])],
            template: &[("BM", TArg::Int(plan.bm)), ("MAXE", TArg::Int(MAX_EXPERTS))],
            grid: [1024, 1, 1],
            threadgroup: [1024, 1, 1],
            out_shapes: &[&[max_tiles * 4], &[1]],
            out_dtypes: &[Dtype::U32, Dtype::U32],
            init_value: None,
        })?;
        let [tiles, count]: [Array; 2] = out
            .try_into()
            .map_err(|_| anyhow::anyhow!("moe_nax: tile scan outputs"))?;
        crate::tap::stage("tile_scan", &[&tiles, &count])?;
        Ok(Routing {
            tiles,
            count,
            plan,
            routes,
            experts,
            max_tiles,
        })
    }

    fn grid(rt: &Routing, n: i32) -> ([u32; 3], [u32; 3]) {
        let n_cols = ((n + BN - 1) / BN) as u32;
        let (p, t) = (rt.plan, rt.max_tiles as u32);
        let (gx, gy) = if p.gx > 0 {
            let g = p.gx as u32;
            (g, t.div_ceil(g) * n_cols)
        } else {
            (n_cols, t)
        };
        let wm = (p.bm / 32) as u32;
        ([gx * 32, gy * WN, wm], [32, WN, wm])
    }

    fn plan_args(p: Plan, k: i32) -> [(&'static str, TArg); 7] {
        [
            ("T", TArg::Dtype(Dtype::BF16)),
            ("GS", TArg::Int(32)),
            (
                "SCHED",
                TArg::Int(match p.sched {
                    Sched::Seg => 0,
                    Sched::Db => 1,
                    Sched::Staged => 2,
                }),
            ),
            ("ALIGN_K", TArg::Bool(k % p.bk == 0)),
            ("BM", TArg::Int(p.bm)),
            ("BK", TArg::Int(p.bk)),
            ("GX", TArg::Int(p.gx)),
        ]
    }

    /// The gate and up projections of the routed rows: `x` bf16 `[T, 1, K]` token rows, `map` u32 `[R]` route ->
    /// token row, `w1`, `w3` MXFP4 `[E, N, K]`. Returns (gate, up), bf16 `[R, 1, N]` each, byte-identical to
    /// `gather_qmm(take(x, map), w, ids, sorted)` of each.
    pub fn gate_up(
        &self,
        rt: &Routing,
        x: &Array,
        map: &Array,
        w1: &Quantized,
        w3: &Quantized,
    ) -> Result<(Array, Array)> {
        let xs = x.shape();
        ensure!(
            xs.len() == 3 && xs[1] == 1 && x.dtype() == Dtype::BF16,
            "moe_nax: x {xs:?} {:?}, want bf16 [T, 1, K]",
            x.dtype()
        );
        let k = xs[2];
        ensure!(
            (xs[0] as u64) * (k as u64) < 1 << 32,
            "moe_nax: x {xs:?} needs 32-bit offsets"
        );
        ensure!(
            map.shape() == [rt.routes] && map.dtype() == Dtype::U32,
            "moe_nax: map {:?} {:?} for {} routes",
            map.shape(),
            map.dtype(),
            rt.routes
        );
        let (_, n) = check_mxfp4(w1, rt.experts, k)?;
        ensure!(
            check_mxfp4(w3, rt.experts, k)? == (rt.experts, n),
            "moe_nax: w1 {:?} and w3 {:?}",
            w1.w.shape(),
            w3.w.shape()
        );
        // Every 64-column tile pairs 32 gate with 32 up columns.
        ensure!(n % 32 == 0, "moe_nax: gate/up N {n} not a multiple of 32");
        let n2 = 2 * n;
        rt.plan.check(k, n2)?;
        let (grid, threadgroup) = Self::grid(rt, n2);
        let mut template = Self::plan_args(rt.plan, k).to_vec();
        template.push(("PAD", TArg::Int(rt.plan.pad)));
        let out = self.gate_up.call(&KernelCall {
            inputs: &[
                x,
                w1.w,
                w1.scales,
                w3.w,
                w3.scales,
                &rt.tiles,
                &rt.count,
                &int(&[n2, k]),
                map,
            ],
            template: &template,
            grid,
            threadgroup,
            out_shapes: &[&[rt.routes, 1, n], &[rt.routes, 1, n]],
            out_dtypes: &[Dtype::BF16, Dtype::BF16],
            init_value: None,
        })?;
        let [g, u]: [Array; 2] = out
            .try_into()
            .map_err(|_| anyhow::anyhow!("moe_nax: gate_up outputs"))?;
        Ok((g, u))
    }

    /// The sorted product of `y` bf16 `[R, 1, K]` (route rows) and MXFP4 `w` `[E, N, K]`: bf16 `[R, 1, N]`,
    /// byte-identical to `gather_qmm(y, w, ids, sorted)`.
    pub fn down(&self, rt: &Routing, y: &Array, w: &Quantized) -> Result<Array> {
        let ys = y.shape();
        ensure!(
            ys.len() == 3 && ys[0] == rt.routes && ys[1] == 1 && y.dtype() == Dtype::BF16,
            "moe_nax: y {ys:?} {:?}, want bf16 [{}, 1, K]",
            y.dtype(),
            rt.routes
        );
        let k = ys[2];
        let (_, n) = check_mxfp4(w, rt.experts, k)?;
        ensure!(n % 32 == 0, "moe_nax: N {n} not a multiple of 32");
        rt.plan.check(k, n)?;
        let (grid, threadgroup) = Self::grid(rt, n);
        let mut template = Self::plan_args(rt.plan, k).to_vec();
        template.push(("ALIGN_N", TArg::Bool(n % BN == 0)));
        template.push(("PAD", TArg::Int(rt.plan.pad)));
        let out = self.down.call(&KernelCall {
            inputs: &[y, w.w, w.scales, &rt.tiles, &rt.count, &int(&[n, k])],
            template: &template,
            grid,
            threadgroup,
            out_shapes: &[&[rt.routes, 1, n]],
            out_dtypes: &[Dtype::BF16],
            init_value: None,
        })?;
        out.into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("moe_nax: down output"))
    }
}
