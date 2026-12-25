//! Prefill feed-forward stage: the MoE half of oMLX's generic `LG.Block.__call__` on a chunk of L rows
//! (docs/kernels-prefill.md, "MoE and gate"; `omlx:patches/deepseek_v41/language.py` `Gate`, `MoE`, `Expert`).
//!
//! In: x = `hc_pre_norm(h, ap, ffn_norm)` bf16 [1, L, dim] and its fp8 round trip, as the half starts on the residual
//! streams (`super::turn`). Out: `all_sum(moe(x))`, which the chunk's next half puts into them. The router runs on all
//! L rows, replicated on every rank; each rank computes its half of every chosen expert's neurons and of the shared
//! expert, and JACCL's `all_sum` adds the partials.
//!
//! MoE paths, chosen by L as oMLX chooses them on an M5 (NAX) GPU (`LG.MoE.__call__`, `LG.Expert.__call__`,
//! `deepseek_v4/switch_layers.py`), but for the sorted path's kernels:
//! - 1 ≤ L ≤ 8: the decode-sized path: the L rows [L, 1, dim] against the 6 L routes (`lhs_indices` = route // 6),
//!   unsorted `mx.gather_qmm`s and the SwiGLU kernel run as one native `grouped_expert` primitive;
//! - 9 ≤ L < 32: the unsorted `mx.gather_qmm` path (rows [1, L, 1, 1, dim] against the [1, L, 6] expert ids);
//!   both then take the fp32 sum of the six routed rows and the shared row;
//! - L ≥ 32: the sorted path: routes sorted by expert, and `v41_unpermute_reduce` for the fp32 combine, the experts on
//!   Leo's tensor-unit kernels (`leo_mlx::moe_nax`): byte-identical to MLX's `gather_qmm` with `sorted_indices` on
//!   its segmented kernel, with gate and up in one kernel that reads the token rows in place. oMLX takes that
//!   `gather_qmm` from 1024 routes (`_nax_prefers_stock`) and below (L ≤ 170) gathers the rows to route order for its
//!   native mxfp4 block kernels (the block list, `mxfp4_gather_qmm_pair_concat_blocks` for gate and up, the paired
//!   SwiGLU, `mxfp4_gather_qmm_blocks` for down); Leo departs there: chunks of 32 to 170 rows
//!   are within rounding of oMLX's, not byte-equal. Above, MLX itself leaves its segmented kernel for the per-route
//!   `gather_qmv` below 4 routes per expert (`GatherQMM::eval_gpu`; at 384 experts below 256 rows), so oMLX's
//!   171 to 255-row chunks are also within rounding of Leo's, not byte-equal. The native blocks stay as
//!   [`MoePath::Native`], reachable only when explicitly forced.
//!
//! The shared expert's dense MXFP8 projections take `mxfp8_gemv`'s one-row kernel at L = 1 and its 4/5-row kernel at
//! L = 4, 5. A prompt's 1-row last chunk runs here too: the reference runtime's pipelined prefill (its `_layers`) takes
//! the generic block path for every chunk, never `decode_fused`.
use anyhow::{Result, ensure};
use leo_mlx::moe_nax::{MoeNax, Plan};
use leo_mlx::ops::{self, Quantized};
use leo_mlx::tap::stage;
use leo_mlx::{Array, Dtype};
use leo_tp::Collective;

use super::turn::round_input;
use crate::decode::ffn::FfnWeights;
use crate::kernels::ffn::{FfnDims, Mx};
use crate::kernels::prefill_attn::round::RoundKernel;
use crate::kernels::prefill_attn::turn::HalfInput;
use crate::kernels::prefill_ffn::PrefillFfnKernels;
use crate::kernels::prefill_router::RouterProduct;
use crate::kernels::prefill_routes::RouteKernels;

/// Fewest rows of the sorted path (`LG.MoE.__call__`: `x.shape[1] >= 32`).
const SORT_MIN_ROWS: i32 = 32;
/// Most rows of the `grouped_expert` path (`LG.Expert.__call__`: `1 <= rows <= 8`).
const GROUPED_MAX_ROWS: i32 = 8;

/// The MoE kernels a prefill chunk of some row count runs ([`MoePath::of`]); the probe forces each in turn
/// ([`with_forced`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MoePath {
    /// `grouped_expert` on the unsorted routes (1 to 8 rows).
    Grouped,
    /// The unsorted `gather_qmm`s (up to 31 rows).
    Unsorted,
    /// Sorted routes on oMLX's native block kernels, forced only for probes, the exactness gate and native byte replay.
    Native,
    /// Sorted routes on the tensor-unit kernels (`leo_mlx::moe_nax`).
    Nax,
}

impl MoePath {
    /// The path for `rows` rows. Every sorted chunk (from [`SORT_MIN_ROWS`]) uses the tensor unit. Unlike Leo,
    /// oMLX uses native block kernels below 1024 routes (`switch_layers.py` `_NAX_STOCK_MIN_ROUTES`, up to 170 rows
    /// at top-6). The native and segmented sorted kernels sum the same fp32 products in a different order
    /// (`nax_on_recorded_rows`).
    pub(crate) fn of(rows: i32) -> Self {
        if rows <= GROUPED_MAX_ROWS {
            MoePath::Grouped
        } else if rows < SORT_MIN_ROWS {
            MoePath::Unsorted
        } else {
            MoePath::Nax
        }
    }
}

/// What [`PrefillFfn`] runs in place of its own choice, for the probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Forced {
    /// This path whatever the row count (the bits are those of that path).
    Path(MoePath),
    /// No MoE at all, no sum: the half returns zeros (what the rest of a prefill costs).
    Skip,
    /// Only the MoE's first steps, submitted as built, then zeros and no sum as [`Forced::Skip`] (what those steps
    /// cost: the difference to `Skip`, or to the shorter prefix).
    Upto(Prefix),
}

/// The first steps of the MoE a [`Forced::Upto`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Prefix {
    /// The router ([`PrefillFfn::gate`]) of every row group.
    Gate,
    /// The router, then the sort of the routes by expert ([`PrefillFfn::sort_routes`]: an argsort and a scatter).
    Sort,
}

thread_local! {
    static FORCED: std::cell::Cell<Option<Forced>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with the calling thread's prefill MoE forced to `forced` (`None`: its own choice). Measurement only;
/// serving never calls it.
pub(crate) fn with_forced<R>(forced: Option<Forced>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Forced>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(FORCED.with(|c| c.replace(forced)));
    f()
}

thread_local! {
    static ROUTE_COUNTS: std::cell::RefCell<Option<Vec<usize>>> = const { std::cell::RefCell::new(None) };
}

/// Runs `f` and returns its result with the number of distinct experts the router chose in each MoE call it made, in
/// order (the calls read their routes back, which synchronizes: a measurement, never a timing). Probe only.
pub(crate) fn with_route_counts<R>(f: impl FnOnce() -> R) -> (R, Vec<usize>) {
    let before = ROUTE_COUNTS.with(|c| c.replace(Some(Vec::new())));
    let out = f();
    let counts = ROUTE_COUNTS.with(|c| c.replace(before)).unwrap_or_default();
    (out, counts)
}

/// Adds the distinct experts of `idx` to the open [`with_route_counts`], if any.
fn record_routes(idx: &Array, n_experts: i32) -> Result<()> {
    if ROUTE_COUNTS.with(|c| c.borrow().is_none()) {
        return Ok(());
    }
    let mut seen = vec![false; usize::try_from(n_experts)?];
    for e in idx.to_vec::<u32>()? {
        seen[e as usize] = true;
    }
    let n = seen.iter().filter(|&&s| s).count();
    ROUTE_COUNTS.with(|c| c.borrow_mut().as_mut().map(|v| v.push(n)));
    Ok(())
}

thread_local! {
    static ROUTE_DUMP: std::cell::RefCell<Option<Vec<RouteCall>>> = const { std::cell::RefCell::new(None) };
}

/// One MoE call's routes in a [`with_route_dump`]: the layer weights it ran on (an identity, never dereferenced: the
/// probe matches it against the model's layers) and the router's expert ids u32 [1, L, topk], row-major as the
/// router chose them.
pub(crate) struct RouteCall {
    pub weights: *const FfnWeights,
    pub idx: Array,
}

/// Runs `f` and returns its result with the routes of every MoE call it made, in call order (the ids stay lazy
/// arrays, read back by the caller after `f`). Probe only.
pub(crate) fn with_route_dump<R>(f: impl FnOnce() -> R) -> (R, Vec<RouteCall>) {
    let before = ROUTE_DUMP.with(|c| c.replace(Some(Vec::new())));
    let out = f();
    let calls = ROUTE_DUMP.with(|c| c.replace(before)).unwrap_or_default();
    (out, calls)
}

/// Adds a MoE call's routes to the open [`with_route_dump`], if any.
fn dump_routes(w: &FfnWeights, idx: &Array) {
    ROUTE_DUMP.with(|c| {
        if let Some(v) = c.borrow_mut().as_mut() {
            v.push(RouteCall {
                weights: std::ptr::from_ref(w),
                idx: idx.clone(),
            });
        }
    });
}

pub(crate) fn mxfp4(m: &Mx) -> Quantized<'_> {
    Quantized {
        w: &m.weight,
        scales: &m.scales,
        biases: None,
        group_size: 32,
        bits: 4,
        mode: "mxfp4",
    }
}

/// The router's choice for L rows: expert ids u32 [1, L, topk] and route weights f32 [1, L, topk].
pub(crate) struct Routes {
    pub idx: Array,
    pub weights: Array,
}

/// The image rows of a router call (`docs/vision-reference.md` section 3): `mask` bool [1, L, 1], true on the rows a
/// span replaced (delimiters included), and the layer's `gate.bias_vl` f32 [n_experts], which those rows' expert
/// selection adds in place of `gate.bias`. The route weights stay those of the unbiased scores.
#[derive(Clone, Copy)]
pub(crate) struct ImageRows<'a> {
    pub mask: &'a Array,
    pub bias_vl: &'a Array,
}
/// Routes sorted by expert ([`PrefillFfn::sort_routes`]), each [6 L]: `inverse` u32 (each route's place in the sorted
/// order, in token-major route order), `token` u32 (a sorted route's row), `ids` u32 (its expert), `weights` f32.
pub(crate) struct SortedRoutes {
    pub inverse: Array,
    pub token: Array,
    pub ids: Array,
    pub weights: Array,
}

/// The row groups' arrays joined along the rows (axis 1); one group as it is.
fn join(v: Vec<Array>) -> Result<Array> {
    match v.as_slice() {
        [one] => Ok(one.clone()),
        _ => ops::concatenate(&v.iter().collect::<Vec<_>>(), 1),
    }
}

/// The prefill FFN's per-model state: dims, kernels and scalar constants (every layer shares it). The fields are
/// crate-visible for the MoE stage probe (`probe::prefill_moe`), which times the steps one by one.
pub(crate) struct PrefillFfn {
    pub(crate) dims: FfnDims,
    pub(crate) kernels: PrefillFfnKernels,
    pub(crate) router: RouterProduct,
    pub(crate) routes: RouteKernels,
    pub(crate) nax: MoeNax,
    /// The activation's fp8 round trip.
    pub(crate) act: RoundKernel,
    /// swiglu_limit, f32 [1] (`mx.array([limit], mx.float32)`).
    pub(crate) limit: Array,
    /// route_scale, f32 [1].
    pub(crate) route_scale: Array,
}

impl PrefillFfn {
    /// The state, with the router, route, SwiGLU and `moe_nax` kernels compiled ([`Self::warm`]).
    pub(crate) fn new(dims: FfnDims) -> Result<Self> {
        ensure!(
            dims.hc == 4,
            "prefill FFN: hc_mult {} (the census's hc_post kernel mixes 4 streams)",
            dims.hc
        );
        ensure!(
            dims.topk > 1 && dims.topk <= dims.n_experts,
            "prefill FFN: top-{} of {} experts",
            dims.topk,
            dims.n_experts
        );
        let f = Self {
            limit: Array::from_slice(&[dims.swiglu_limit], &[1]),
            route_scale: Array::from_slice(&[dims.route_scale], &[1]),
            kernels: PrefillFfnKernels::new(dims.n_experts)?,
            router: RouterProduct::new(dims.gate_temp)?,
            routes: RouteKernels::new()?,
            nax: MoeNax::new()?,
            dims,
            act: RoundKernel::new()?,
        };
        let t0 = std::time::Instant::now();
        f.warm()?;
        tracing::info!(
            ms = t0.elapsed().as_millis() as u64,
            "prefill FFN: router, route, SwiGLU and moe_nax kernels compiled"
        );
        Ok(f)
    }

    /// Runs every plan [`Self::nax_experts`] can pick once on 8 zero routes of one zero expert, the SwiGLU with and
    /// without route weights, the router's kernel, the route selection on 8 zero rows of text and of image, and the
    /// route scatter, so MLX compiles these kernels at load and not in the first long prefill. (Inputs of fewer than 8
    /// elements would compile other variants.)
    fn warm(&self) -> Result<()> {
        let (dim, inter) = (self.dims.dim, self.dims.inter);
        let expert = |n: i32, k: i32| -> Result<Mx> {
            Ok(Mx {
                weight: ops::zeros(&[1, n, k / 8], Dtype::U32)?,
                scales: ops::zeros(&[1, n, k / 32], Dtype::U8)?,
            })
        };
        let (w13, w2) = (expert(inter, dim)?, expert(dim, inter)?);
        let ids = ops::zeros(&[8], Dtype::U32)?;
        let x = ops::zeros(&[1, 1, dim], Dtype::BF16)?;
        let y = ops::zeros(&[8, 1, inter], Dtype::BF16)?;
        for plan in Plan::picks(dim, 2 * inter) {
            let rt = self.nax.routing(&ids, 1, plan)?;
            let (gate, up) = self
                .nax
                .gate_up(&rt, &x, &ids, &mxfp4(&w13), &mxfp4(&w13))?;
            let down = self.nax.down(&rt, &y, &mxfp4(&w2))?;
            leo_mlx::eval(&[&gate, &up, &down])?;
        }
        let weights = ops::zeros(&[8], Dtype::F32)?;
        let routed = self.kernels.swiglu(&y, &y, Some(&weights), &self.limit)?;
        let shared = self.kernels.swiglu(&y, &y, None, &self.limit)?;
        leo_mlx::eval(&[&routed, &shared])?;
        let (experts, topk) = (self.dims.n_experts, self.dims.topk);
        self.router.warm(experts, dim)?;
        let raw = ops::zeros(&[1, 8, experts], Dtype::F32)?;
        let bias = ops::zeros(&[experts], Dtype::F32)?;
        let mask = ops::zeros(&[1, 8, 1], Dtype::Bool)?;
        for image in [None, Some((&mask, &bias))] {
            let scale = &self.route_scale;
            let (idx, weights) = self.routes.select(&raw, &bias, image, topk, scale)?;
            leo_mlx::eval(&[&idx, &weights])?;
        }
        let order = ops::arange(0.0, 8.0, 1.0, Dtype::U32)?;
        let s = self.routes.scatter(&order, &ids, &weights, topk)?;
        leo_mlx::eval(&[&s.inverse, &s.token, &s.expert, &s.weight])
    }

    /// `LG.Gate.__call__` on x bf16 [1, L, dim]: fp32 logits / gate_temp, sqrtsoftplus scores, the top-k of scores +
    /// bias, their scores normalised (+1e-20) and scaled by route_scale.
    pub(crate) fn gate(&self, w: &FfnWeights, x: &Array) -> Result<Routes> {
        self.gate_image(w, x, None)
    }

    /// [`Self::gate`] with `image`'s rows selecting their experts by `bias_vl` ([`Self::gate_routes_image`]).
    pub(crate) fn gate_image(
        &self,
        w: &FfnWeights,
        x: &Array,
        image: Option<ImageRows<'_>>,
    ) -> Result<Routes> {
        self.gate_routes_image(w, &self.gate_logits(w, x)?, image)
    }

    /// The router's product: fp32 logits / gate_temp f32 [1, L, n_experts] of x bf16 [1, L, dim] ([`RouterProduct`]).
    pub(crate) fn gate_logits(&self, w: &FfnWeights, x: &Array) -> Result<Array> {
        let raw = self.router.logits(x, &w.gate_weight)?;
        stage("router", &[&raw])?;
        Ok(raw)
    }

    /// The router after its matmul: the routes of the logits `raw` f32 [1, L, n_experts] ([`Self::gate`]).
    pub(crate) fn gate_routes(&self, w: &FfnWeights, raw: &Array) -> Result<Routes> {
        self.gate_routes_image(w, raw, None)
    }

    /// [`Self::gate_routes`] where the rows of `image` (if any) select their top-k by scores + `bias_vl` instead of
    /// scores + `gate_bias`; every row's route weights come from its unbiased scores ([`RouteKernels::select`]).
    pub(crate) fn gate_routes_image(
        &self,
        w: &FfnWeights,
        raw: &Array,
        image: Option<ImageRows<'_>>,
    ) -> Result<Routes> {
        let (idx, weights) = self.routes.select(
            raw,
            &w.gate_bias,
            image.map(|im| (im.mask, im.bias_vl)),
            self.dims.topk,
            &self.route_scale,
        )?;
        stage("routes", &[&idx, &weights])?;
        Ok(Routes { idx, weights })
    }

    /// The shared expert's half on the act-quantized rows q bf16 [1, L, dim] -> bf16 [1, L, dim] (dense MXFP8
    /// projections: `quantized_matmul`, or `mxfp8_gemv`'s kernel where oMLX takes it).
    pub(crate) fn shared(&self, w: &FfnWeights, q: &Array) -> Result<Array> {
        let k = &self.kernels;
        let gate = k.gemv.project(q, &w.shared_experts_w1)?;
        let up = k.gemv.project(q, &w.shared_experts_w3)?;
        let y = k.swiglu(&gate, &up, None, &self.limit)?;
        let y = k.gemv.project(&y, &w.shared_experts_w2)?;
        stage("shared", &[&y])?;
        Ok(y)
    }

    /// The MoE's input from its normed rows x bf16 [1, L, dim] alone, as the probe and the tests have them.
    pub(crate) fn input(&self, x: &Array) -> Result<HalfInput> {
        round_input(&self.act, x.clone(), true)
    }

    /// This rank's MoE partial for x bf16 [1, L, dim] (`LG.MoE.__call__`): bf16 [1, L, dim].
    pub(crate) fn moe(&self, w: &FfnWeights, x: &Array) -> Result<Array> {
        self.moe_groups(w, &[self.input(x)?], &[None])
    }

    /// [`Self::moe`] with `image`'s rows routed by `bias_vl` ([`Self::gate_routes_image`]); None is [`Self::moe`].
    #[cfg(test)]
    pub(crate) fn moe_image(
        &self,
        w: &FfnWeights,
        x: &Array,
        image: Option<ImageRows<'_>>,
    ) -> Result<Array> {
        self.moe_groups(w, &[self.input(x)?], &[image])
    }

    /// [`Self::moe_groups`] of text rows.
    #[cfg(test)]
    pub(crate) fn moe_joint(&self, w: &FfnWeights, xs: &[Array]) -> Result<Array> {
        let xs: Vec<_> = xs.iter().map(|x| self.input(x)).collect::<Result<_>>()?;
        self.moe_groups(w, &xs, &vec![None; xs.len()])
    }

    /// This rank's MoE partial of row groups `xs` (each bf16 [1, L_i, dim]) at once: bf16 [1, Σ L_i, dim], the groups'
    /// rows in order. The routed experts run once over all rows, on the path of Σ L_i rows; the router and the shared
    /// expert run per group, as [`Self::moe`] of that group alone (the shared expert's projections take kernels by row
    /// count, so a group's shared rows are its own MoE's bits). One group is [`Self::moe`]. `images[i]` are the image
    /// rows of `xs[i]`.
    fn moe_groups(
        &self,
        w: &FfnWeights,
        xs: &[HalfInput],
        images: &[Option<ImageRows<'_>>],
    ) -> Result<Array> {
        let d = &self.dims;
        ensure!(images.len() == xs.len(), "image rows of each MoE group");
        let mut l = 0;
        for x in xs.iter().map(|x| &x.a) {
            let s = x.shape();
            ensure!(
                x.dtype() == Dtype::BF16 && s.len() == 3 && s[0] == 1 && s[2] == d.dim,
                "prefill MoE input {:?} {s:?}, expected bf16 [1, L, {}]",
                x.dtype(),
                d.dim
            );
            l += s[1];
        }
        ensure!(!xs.is_empty(), "a prefill MoE of no rows");
        let path = match FORCED.with(|c| c.get()) {
            Some(Forced::Skip) => return ops::zeros(&[1, l, d.dim], Dtype::BF16),
            Some(Forced::Upto(prefix)) => return self.moe_prefix(w, xs, images, l, prefix),
            Some(Forced::Path(p)) => p,
            None => MoePath::of(l),
        };
        let (mut idx, mut weights, mut qs, mut shared) = (vec![], vec![], vec![], vec![]);
        for (x, image) in xs.iter().zip(images) {
            let r = self.gate_image(w, x.x()?, *image)?;
            // the rows were rounded once, before routing duplicates them
            shared.push(self.shared(w, &x.a)?);
            idx.push(r.idx);
            weights.push(r.weights);
            qs.push(x.a.clone());
        }
        let r = Routes {
            idx: join(idx)?,
            weights: join(weights)?,
        };
        record_routes(&r.idx, d.n_experts)?;
        dump_routes(w, &r.idx);
        let (q, shared) = (join(qs)?, join(shared)?);
        let y = match path {
            MoePath::Grouped => self.grouped(w, &q, &r, &shared),
            MoePath::Unsorted => self.unsorted(w, &q, &r, &shared),
            MoePath::Native => self.sorted(w, &q, &r, &shared, false),
            MoePath::Nax => self.sorted(w, &q, &r, &shared, true),
        }?;
        // All of the experts on the short paths, on the sorted one what follows them.
        stage("experts_out", &[&y])?;
        Ok(y)
    }

    /// [`Forced::Upto`]: the MoE of row groups `xs` ([`Self::moe_groups`], `l` rows in all) up to `prefix`, submitted
    /// as built; then zeros bf16 [1, l, dim]. Probe only.
    fn moe_prefix(
        &self,
        w: &FfnWeights,
        xs: &[HalfInput],
        images: &[Option<ImageRows<'_>>],
        l: i32,
        prefix: Prefix,
    ) -> Result<Array> {
        let (mut idx, mut weights) = (vec![], vec![]);
        for (x, image) in xs.iter().zip(images) {
            let r = self.gate_image(w, x.x()?, *image)?;
            idx.push(r.idx);
            weights.push(r.weights);
        }
        let r = Routes {
            idx: join(idx)?,
            weights: join(weights)?,
        };
        let built = match prefix {
            Prefix::Gate => vec![r.idx, r.weights],
            Prefix::Sort => {
                let s = self.sort_routes(&r)?;
                vec![s.inverse, s.token, s.ids, s.weights]
            }
        };
        leo_mlx::async_eval(&built.iter().collect::<Vec<_>>())?;
        ops::zeros(&[1, l, self.dims.dim], Dtype::BF16)
    }

    /// The routes `r` sorted by expert id: a stable `argsort` of the flat ids (the order), then in one scatter its
    /// inverse permutation, each sorted route's token row and expert, and its weight ([`RouteKernels::scatter`]).
    pub(crate) fn sort_routes(&self, r: &Routes) -> Result<SortedRoutes> {
        let ids = ops::reshape(&r.idx, &[-1])?;
        let weights = ops::reshape(&r.weights, &[-1])?;
        let order = ops::argsort(&ids, 0)?;
        let s = self
            .routes
            .scatter(&order, &ids, &weights, self.dims.topk)?;
        stage("route_sort", &[&s.inverse, &s.token, &s.expert, &s.weight])?;
        Ok(SortedRoutes {
            inverse: s.inverse,
            token: s.token,
            ids: s.expert,
            weights: s.weight,
        })
    }

    /// `(routed.f32.sum(-2) + shared.f32).bf16` for routed [1, L, 6, dim].
    fn combine(routed: &Array, shared: &Array) -> Result<Array> {
        let sum = ops::add(
            &ops::sum(&ops::astype(routed, Dtype::F32)?, &[-2], false)?,
            &ops::astype(shared, Dtype::F32)?,
        )?;
        ops::astype(&sum, Dtype::BF16)
    }

    /// 1 ≤ L ≤ 8 (`Expert.__call__`'s decode-sized branch): inp [L, 1, dim], ids [6 L], lhs = arange(6 L) // 6;
    /// gate / up `gather_qmm(inp, w, lhs, ids)`, the weighted SwiGLU, down `gather_qmm(y, w2, arange(6 L), ids)`,
    /// all four run as `grouped_expert`, reshaped to [1, L, 6, dim].
    fn grouped(&self, w: &FfnWeights, q: &Array, r: &Routes, shared: &Array) -> Result<Array> {
        let (dim, k) = (self.dims.dim, self.dims.topk);
        let inp = ops::reshape(q, &[-1, 1, dim])?;
        let ids = ops::reshape(&r.idx, &[-1])?;
        let n = ids.shape()[0];
        let routes = ops::arange(0.0, f64::from(n), 1.0, Dtype::U32)?;
        let lhs = ops::floor_divide(&routes, &Array::from_slice(&[k as u32], &[]))?;
        let gather = |x: &Array, m: &Mx, left: &Array| {
            ops::gather_qmm(x, &mxfp4(m), Some(left), Some(&ids), true, false)
        };
        let gate = gather(&inp, &w.experts_w1, &lhs)?;
        let up = gather(&inp, &w.experts_w3, &lhs)?;
        let weights = ops::reshape(&r.weights, &[-1])?;
        let y = self
            .kernels
            .swiglu(&gate, &up, Some(&weights), &self.limit)?;
        let down = gather(&y, &w.experts_w2, &routes)?;
        let routed = leo_mlx::omlx_qmm::grouped_expert(&gate, &up, &y, &down)?;
        let l = q.shape()[1];
        Self::combine(&ops::reshape(&routed, &[1, l, k, dim])?, shared)
    }

    /// L < 32: `Expert.__call__(q[..., None, None, :], idx, weights)`, then
    /// `(routed.f32.sum(-2) + shared.f32).bf16`.
    fn unsorted(&self, w: &FfnWeights, q: &Array, r: &Routes, shared: &Array) -> Result<Array> {
        let x5 = ops::expand_dims(q, &[2, 3])?;
        let idx = Some(&r.idx);
        let gate = ops::gather_qmm(&x5, &mxfp4(&w.experts_w1), None, idx, true, false)?;
        let up = ops::gather_qmm(&x5, &mxfp4(&w.experts_w3), None, idx, true, false)?;
        let y = self
            .kernels
            .swiglu(&gate, &up, Some(&r.weights), &self.limit)?;
        let down = ops::gather_qmm(&y, &mxfp4(&w.experts_w2), None, idx, true, false)?;
        Self::combine(&ops::squeeze(&down, &[-2])?, shared)
    }

    /// L ≥ 32: the routes sorted by expert id (`argsort` of the flat ids), the experts on the sorted routes (the
    /// tensor-unit kernels with `nax`, else the native blocks), and `combine_sorted_experts` through the inverse
    /// permutation.
    pub(crate) fn sorted(
        &self,
        w: &FfnWeights,
        q: &Array,
        r: &Routes,
        shared: &Array,
        nax: bool,
    ) -> Result<Array> {
        let (dim, k) = (self.dims.dim, self.dims.topk);
        let s = self.sort_routes(r)?;
        let routed = if !nax {
            let rows = ops::take(&ops::reshape(q, &[-1, dim])?, &s.token, 0)?;
            let selected = ops::expand_dims(&rows, &[1])?;
            self.native_blocks(w, &selected, &s.ids, &s.weights)?
        } else {
            let (w1, w3, w2) = (&w.experts_w1, &w.experts_w3, &w.experts_w2);
            self.nax_experts((w1, w3, w2), q, &s.token, &s.ids, &s.weights)?
        };
        self.kernels
            .unpermute_reduce(&routed, &s.inverse, shared, k)
    }

    /// MLX's `gather_qmm(sorted_indices = True)` for gate, up and down on its segmented sorted kernel, run as
    /// `leo_mlx::moe_nax` (byte-identical at any route count; MLX itself leaves that kernel for the per-route
    /// `gather_qmv` below 4 routes per expert): the tile list of the sorted `ids` for [`Plan::pick`]'s plan, gate and
    /// up in one kernel from the act-quantized rows q bf16 [1, L, dim] through `token` (route -> row, no gathered
    /// copy), the SwiGLU weighted by `weights`, and down -> bf16 [routes, 1, dim].
    fn nax_experts(
        &self,
        (w1, w3, w2): (&Mx, &Mx, &Mx),
        q: &Array,
        token: &Array,
        ids: &Array,
        weights: &Array,
    ) -> Result<Array> {
        let d = &self.dims;
        let plan = Plan::pick(ids.shape()[0], d.n_experts, d.dim, 2 * d.inter);
        self.nax_experts_on(plan, (w1, w3, w2), q, token, ids, weights)
    }

    /// [`Self::nax_experts`] on `plan` (the probe's plan sweep; every plan gives the same bytes).
    pub(crate) fn nax_experts_on(
        &self,
        plan: Plan,
        (w1, w3, w2): (&Mx, &Mx, &Mx),
        q: &Array,
        token: &Array,
        ids: &Array,
        weights: &Array,
    ) -> Result<Array> {
        let d = &self.dims;
        let rt = self.nax.routing(ids, d.n_experts, plan)?;
        let x = ops::reshape(q, &[-1, 1, d.dim])?;
        let (gate, up) = self.nax.gate_up(&rt, &x, token, &mxfp4(w1), &mxfp4(w3))?;
        stage("gate_up", &[&gate, &up])?;
        let y = self
            .kernels
            .swiglu(&gate, &up, Some(weights), &self.limit)?;
        stage("swiglu", &[&y])?;
        let out = self.nax.down(&rt, &y, &mxfp4(w2))?;
        stage("down", &[&out])?;
        Ok(out)
    }

    /// oMLX's path below 1024 sorted routes ([`MoePath::Native`]): the block list of the sorted ids (blocks of 16
    /// routes, variant 1:
    /// `_block_config`), gate and up from one `mxfp4_gather_qmm_pair_concat_blocks` [R, 1, 2 inter], the paired
    /// SwiGLU, and down from `mxfp4_gather_qmm_blocks` -> [R, 1, dim].
    fn native_blocks(
        &self,
        w: &FfnWeights,
        selected: &Array,
        ids: &Array,
        weights: &Array,
    ) -> Result<Array> {
        use crate::kernels::prefill_ffn::BLOCK_VARIANT;
        use leo_mlx::omlx_qmm as qmm;
        let (meta, count) = self.kernels.block_list(ids)?;
        let (w1, w3, w2) = (&w.experts_w1, &w.experts_w3, &w.experts_w2);
        let pair = qmm::mxfp4_gather_qmm_pair_concat_blocks(
            selected,
            &w1.weight,
            &w1.scales,
            &w3.weight,
            &w3.scales,
            &meta,
            &count,
            BLOCK_VARIANT,
        )?;
        let y = self
            .kernels
            .paired_swiglu(&pair, Some(weights), &self.limit)?;
        qmm::mxfp4_gather_qmm_blocks(&y, &w2.weight, &w2.scales, &meta, &count, BLOCK_VARIANT)
    }

    /// The FFN half-block from its start (`PrefillAttn::start`) to its rank sum: `all_sum(moe(x))` bf16 [1, L, dim],
    /// with `image`'s rows routed by `bias_vl` ([`Self::gate_routes_image`]; None: a text chunk). The chunk's next half
    /// puts it into the streams.
    pub(crate) fn stage_sum(
        &self,
        w: &FfnWeights,
        x: &HalfInput,
        image: Option<ImageRows<'_>>,
        comm: &dyn Collective,
    ) -> Result<Array> {
        self.summed(self.moe_groups(w, std::slice::from_ref(x), &[image])?, comm)
    }

    /// [`Self::stage_sum`] of the text row groups `xs` at once ([`Self::moe_groups`]): bf16 [1, Σ L_i, dim], one sum.
    pub(crate) fn stage_sum_joint(
        &self,
        w: &FfnWeights,
        xs: &[HalfInput],
        comm: &dyn Collective,
    ) -> Result<Array> {
        self.summed(self.moe_groups(w, xs, &vec![None; xs.len()])?, comm)
    }

    /// The rank sum of a MoE partial `y`; `y` itself under [`Forced::Skip`] and [`Forced::Upto`] (no sum).
    fn summed(&self, y: Array, comm: &dyn Collective) -> Result<Array> {
        if matches!(
            FORCED.with(|c| c.get()),
            Some(Forced::Skip | Forced::Upto(_))
        ) {
            return Ok(y);
        }
        comm.all_sum(&y)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::dspark::verify::tests::{assert_bits, raw};
    use crate::fixtures::{Bundle, json};
    use crate::kernels::ffn::tests::reduced_dims;
    use crate::kernels::prefill_attn::hc::HcKernels;
    use leo_weights::WeightSource;
    use std::collections::HashMap;
    use std::path::PathBuf;

    pub(crate) fn model_dir() -> PathBuf {
        leo_paths::reduced_model()
    }

    /// The prefill FFN oracle bundle (recorded from oMLX) and its index.json.
    pub(crate) fn bundle() -> (Bundle, serde_json::Value) {
        let refs = crate::fixtures::bundle("prefill_ffn");
        let index = json(&refs.file("index.json"));
        (refs, index)
    }

    /// oMLX's fewest routes of its stock sorted `gather_qmm` on a NAX GPU (`_NAX_STOCK_MIN_ROUTES`): the bundle's sorted
    /// entries below it were recorded on the native block kernels.
    const OMLX_NAX_MIN_ROUTES: i32 = 1024;

    /// Bit-exactness against oMLX for the recorded entries `max_rows` selects ((layer, most rows) per layer), covering
    /// every MoE path: tail1 (a 1-row last chunk through the pipelined prefill: grouped_expert, the shared expert on
    /// mxfp8_gemv's one-row kernel), rows3 / rows5 (3 and 5 rows: grouped_expert; at 5 rows the shared expert on
    /// mxfp8_gemv's 4/5-row kernel), repeat1 / repeat2 and s1 (11 and 15 rows: unsorted gather_qmm), s2 (159 rows: the
    /// native mxfp4 block kernels), s3 (1099 rows: sorted gather_qmm). The router's ids and weights, the MoE partial,
    /// hc_post on the recorded sum, and the whole stage under Identity are byte-equal to the recording. s2's MoE runs
    /// on the forced native path ([`MoePath::Native`], which Leo's own choice no longer takes); Leo's own path there
    /// is `nax_on_recorded_rows`.
    fn replay_ffn_bundle(max_rows: &[(u64, i32)]) {
        let _gpu = leo_mlx::test::gpu_lock();
        let (refs, index) = bundle();
        let w = crate::fixtures::Weights::reduced().unwrap();
        let f = PrefillFfn::new(reduced_dims()).unwrap();
        let hc = HcKernels::new().unwrap();
        let comm = leo_tp::Identity::new(1, 2);
        let mut layers: HashMap<u64, FfnWeights> = HashMap::new();
        let mut checked = std::collections::BTreeSet::new();
        for e in index["entries"].as_array().expect("entries") {
            let in_cases = |layer: u64, rows: i64| {
                max_rows
                    .iter()
                    .any(|&(l, max)| l == layer && rows <= i64::from(max))
            };
            if e["kind"] != "ffn"
                || !in_cases(e["layer"].as_u64().unwrap(), e["rows"].as_i64().unwrap())
            {
                continue;
            }
            let (file, layer, rows) = (
                e["file"].as_str().unwrap(),
                e["layer"].as_u64().unwrap(),
                e["rows"].as_i64().unwrap() as i32,
            );
            let wl = layers.entry(layer).or_insert_with(|| {
                let prefix = format!("language_model.layers.{layer}.");
                FfnWeights::load(&w as &dyn WeightSource, &prefix, &reduced_dims()).unwrap()
            });
            let t = leo_mlx::safetensors::load(&refs.file(file)).unwrap();
            let get = |n: &str| t.get(n).unwrap_or_else(|| panic!("{file}: no tensor {n}"));
            let x = get("moe.in.x");
            assert_eq!(x.shape(), [1, rows, 5120], "{file}");
            let r = f.gate(wl, x).unwrap();
            assert_bits(&format!("{file} gate idx"), &r.idx, get("gate.out.idx"));
            assert_bits(
                &format!("{file} gate weights"),
                &r.weights,
                get("gate.out.weights"),
            );
            // the identity sum: hc_post's input is the MoE partial
            assert_bits(
                &format!("{file} sum"),
                get("hc_post.in.x"),
                get("moe.out.y"),
            );
            let hp = hc
                .hc_post(
                    get("hc_post.in.x"),
                    get("hc_post.in.residual"),
                    get("hc_post.in.post"),
                    get("hc_post.in.comb"),
                )
                .unwrap();
            assert_bits(&format!("{file} hc_post"), &hp, get("hc_post.out.h"));
            let topk = reduced_dims().topk;
            let native = rows >= SORT_MIN_ROWS && rows * topk < OMLX_NAX_MIN_ROUTES;
            let recorded = native.then_some(Forced::Path(MoePath::Native));
            let (moe, sum) = with_forced(recorded, || {
                (
                    f.moe(wl, x).unwrap(),
                    f.stage_sum(wl, &f.input(x).unwrap(), None, &comm).unwrap(),
                )
            });
            assert_bits(&format!("{file} moe"), &moe, get("moe.out.y"));
            let h = hc
                .hc_post(
                    &sum,
                    get("hc_post.in.residual"),
                    get("hc_post.in.post"),
                    get("hc_post.in.comb"),
                )
                .unwrap();
            assert_bits(&format!("{file} stage"), &h, get("hc_post.out.h"));
            checked.insert(rows);
        }
        assert_eq!(
            checked.into_iter().collect::<Vec<_>>(),
            [1, 3, 5, 11, 15, 159, 1099],
            "row counts compared"
        );
    }

    /// Bit-exactness against oMLX on the trimmed cases: layer 0 for every recorded row count (1, 3, 5, 11, 15, 159,
    /// 1099: each is its own MoE path) and layer 20 for rows <= 15. `PrefillFfn` does not branch on the layer index
    /// (a layer is only its weights), so layer 20's larger prompts add no path; they are
    /// `matches_omlx_bundle_all`.
    #[test]
    fn matches_omlx_bundle() {
        replay_ffn_bundle(&[(0, i32::MAX), (20, 15)]);
    }

    #[test]
    #[ignore = "check-long: layer 20 at 159 and 1099 rows (same paths as layer 0, other weights)"]
    fn matches_omlx_bundle_all() {
        replay_ffn_bundle(&[(0, i32::MAX), (20, i32::MAX)]);
    }

    /// Row counts at the paths' boundaries (and 33, 100, 170, 171: oMLX's former native-block range and past it) run
    /// with finite outputs (rank symmetry is by construction: every rank runs the same graph).
    #[test]
    fn row_ranges() {
        let _gpu = leo_mlx::test::gpu_lock();
        let w = crate::fixtures::Weights::reduced().unwrap();
        let d = reduced_dims();
        let wl = FfnWeights::load(&w as &dyn WeightSource, "language_model.layers.3.", &d).unwrap();
        let f = PrefillFfn::new(d).unwrap();
        for rows in [1, 2, 4, 8, 9, 31, 32, 33, 100, 170, 171] {
            let v: Vec<f32> = (0..rows as u64 * 5120)
                .map(|i| (i * 7919 % 1999) as f32 / 999.5 - 1.0)
                .collect();
            let x = ops::astype(&Array::from_slice(&v, &[1, rows, 5120]), Dtype::BF16).unwrap();
            let y = f.moe(&wl, &x).unwrap();
            assert_eq!(y.shape(), [1, rows, 5120]);
            let v = ops::astype(&y, Dtype::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert!(
                v.iter().all(|v| v.is_finite()),
                "{rows} rows: non-finite output"
            );
        }
    }

    /// Two and three row groups at once, each past `SORT_MIN_ROWS`: the joint call sorts the groups' routes together,
    /// and each group's rows are the bytes of its own MoE.
    #[test]
    fn joint_groups_match_each_alone() {
        let _gpu = leo_mlx::test::gpu_lock();
        let w = crate::fixtures::Weights::reduced().unwrap();
        let d = reduced_dims();
        let wl = FfnWeights::load(&w as &dyn WeightSource, "language_model.layers.3.", &d).unwrap();
        let f = PrefillFfn::new(d).unwrap();
        let group = |rows: i32| {
            let v: Vec<f32> = (0..rows as u64 * 5120)
                .map(|i| ((i + rows as u64) * 7919 % 1999) as f32 / 999.5 - 1.0)
                .collect();
            ops::astype(&Array::from_slice(&v, &[1, rows, 5120]), Dtype::BF16).unwrap()
        };
        for sizes in [&[33, 159][..], &[64, 32, 129]] {
            let xs: Vec<Array> = sizes.iter().map(|&n| group(n)).collect();
            let joint = f.moe_joint(&wl, &xs).unwrap();
            let alone = xs.iter().map(|x| f.moe(&wl, x).unwrap()).collect();
            assert_bits(&format!("groups {sizes:?}"), &joint, &join(alone).unwrap());
        }
    }

    /// The route dump holds every MoE call's router ids in call order, with the layer weights the call ran on, on
    /// each path (100 and 40 rows sorted, 5 rows grouped); a closed dump records nothing.
    #[test]
    fn route_dump_is_the_routers_ids() {
        let _gpu = leo_mlx::test::gpu_lock();
        let w = crate::fixtures::Weights::reduced().unwrap();
        let d = reduced_dims();
        let layer = |i: usize| {
            let prefix = format!("language_model.layers.{i}.");
            FfnWeights::load(&w as &dyn WeightSource, &prefix, &d).unwrap()
        };
        let (l3, l5) = (layer(3), layer(5));
        let f = PrefillFfn::new(d).unwrap();
        let x = |rows: i32, seed: u64| {
            let v: Vec<f32> = (0..rows as u64 * 5120)
                .map(|i| ((i + seed) * 7919 % 1999) as f32 / 999.5 - 1.0)
                .collect();
            ops::astype(&Array::from_slice(&v, &[1, rows, 5120]), Dtype::BF16).unwrap()
        };
        let cases = [(&l3, x(100, 1)), (&l5, x(5, 2)), (&l3, x(40, 3))];
        let (outs, calls) = with_route_dump(|| {
            cases
                .iter()
                .map(|(wl, x)| f.moe(wl, x).unwrap())
                .collect::<Vec<_>>()
        });
        leo_mlx::eval(&outs.iter().collect::<Vec<_>>()).unwrap();
        assert_eq!(calls.len(), cases.len());
        for ((wl, x), c) in cases.iter().zip(&calls) {
            assert!(std::ptr::eq(c.weights, *wl));
            assert_bits("dumped ids", &c.idx, &f.gate(wl, x).unwrap().idx);
        }
        let (_, none) = with_route_dump(|| ());
        assert!(none.is_empty());
    }

    /// Experts a forced `bias_vl` (`gate.bias` + 1e3 on them) gives every image row (the reduced model: top-6 of 16).
    const FORCED_EXPERTS: [u32; 6] = [0, 3, 7, 8, 11, 14];

    /// Row `p` of routes ([1, L, k] ids and weights) as (ids, weight bits), from host copies.
    fn route_rows(r: &Routes) -> Vec<(Vec<u32>, Vec<u32>)> {
        let k = r.idx.shape()[2] as usize;
        let ids = r.idx.to_vec::<u32>().unwrap();
        let w: Vec<u32> = r
            .weights
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        ids.chunks(k)
            .zip(w.chunks(k))
            .map(|(a, b)| (a.to_vec(), b.to_vec()))
            .collect()
    }

    /// Image rows select their experts by `bias_vl` on every MoE path (1, 5, 8 rows grouped; 9, 20, 31 unsorted; 32,
    /// 100, 159 on the tensor unit, and forced native from 32), for a random `bias_vl` and one forcing six experts,
    /// with masks all false, all true, the first half, and alternating rows: each text row's ids and weights are the
    /// text router's bytes, each image row's those of the router with `gate.bias` = `bias_vl`; the MoE partial and
    /// the stage sum under Identity are the path's kernels on those spliced routes, bit for bit; an all-false mask is
    /// the text MoE.
    #[test]
    fn image_rows_route_by_bias_vl() {
        let _gpu = leo_mlx::test::gpu_lock();
        let w = crate::fixtures::Weights::reduced().unwrap();
        let d = reduced_dims();
        let prefix = "language_model.layers.3.";
        let load = || FfnWeights::load(&w as &dyn WeightSource, prefix, &d).unwrap();
        let wl = load();
        let f = PrefillFfn::new(d.clone()).unwrap();
        let comm = leo_tp::Identity::new(1, 2);
        let ne = d.n_experts;
        let mut next = rng(11);
        let random: Vec<f32> = (0..ne)
            .map(|_| (next() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let mut forced = wl.gate_bias.to_vec::<f32>().unwrap();
        for &e in &FORCED_EXPERTS {
            forced[e as usize] += 1e3;
        }
        let mut moved = false;
        for (kind, vl) in [("random", random), ("forced", forced)] {
            let bias_vl = Array::from_slice(&vl, &[ne]);
            let mut wv = load();
            wv.gate_bias = bias_vl.clone();
            for rows in [1, 5, 8, 9, 20, 31, 32, 100, 159] {
                let v: Vec<f32> = (0..rows as u64 * 5120)
                    .map(|i| ((i + rows as u64) * 7919 % 1999) as f32 / 999.5 - 1.0)
                    .collect();
                let x = ops::astype(&Array::from_slice(&v, &[1, rows, 5120]), Dtype::BF16).unwrap();
                let (text, vlr) = (f.gate(&wl, &x).unwrap(), f.gate(&wv, &x).unwrap());
                let (text_rows, vl_rows) = (route_rows(&text), route_rows(&vlr));
                let n = rows as usize;
                let masks: [(&str, Vec<bool>); 4] = [
                    ("none", vec![false; n]),
                    ("all", vec![true; n]),
                    ("first half", (0..n).map(|p| p < n / 2).collect()),
                    ("alternating", (0..n).map(|p| p % 2 == 1).collect()),
                ];
                for (mname, mask) in &masks {
                    let what = format!("{kind} bias_vl, {rows} rows, mask {mname}");
                    let m = Array::from_slice(mask, &[1, rows, 1]);
                    let image = Some(ImageRows {
                        mask: &m,
                        bias_vl: &bias_vl,
                    });
                    let r = f.gate_image(&wl, &x, image).unwrap();
                    let got = route_rows(&r);
                    let (mut idx, mut wts) = (vec![], vec![]);
                    for p in 0..n {
                        let want = if mask[p] { &vl_rows[p] } else { &text_rows[p] };
                        assert_eq!(got[p], *want, "{what}: row {p}");
                        if mask[p] {
                            moved |= vl_rows[p].0 != text_rows[p].0;
                            if kind == "forced" {
                                let mut s = got[p].0.clone();
                                s.sort_unstable();
                                assert_eq!(s, FORCED_EXPERTS, "{what}: row {p}");
                            }
                        }
                        idx.extend(&want.0);
                        wts.extend(want.1.iter().map(|&b| f32::from_bits(b)));
                    }
                    let spliced = Routes {
                        idx: Array::from_slice::<u32>(&idx, &[1, rows, d.topk]),
                        weights: Array::from_slice(&wts, &[1, rows, d.topk]),
                    };
                    let mut paths = vec![MoePath::of(rows)];
                    if rows >= SORT_MIN_ROWS {
                        paths.push(MoePath::Native);
                    }
                    for path in paths {
                        let what = format!("{what}, {path:?}");
                        let (moe, sum, text_moe) = with_forced(Some(Forced::Path(path)), || {
                            (
                                f.moe_image(&wl, &x, image).unwrap(),
                                f.stage_sum(&wl, &f.input(&x).unwrap(), image, &comm)
                                    .unwrap(),
                                f.moe(&wl, &x).unwrap(),
                            )
                        });
                        let q = f.act.call(&x).unwrap();
                        let shared = f.shared(&wl, &q).unwrap();
                        let want = match path {
                            MoePath::Grouped => f.grouped(&wl, &q, &spliced, &shared),
                            MoePath::Unsorted => f.unsorted(&wl, &q, &spliced, &shared),
                            MoePath::Native => f.sorted(&wl, &q, &spliced, &shared, false),
                            MoePath::Nax => f.sorted(&wl, &q, &spliced, &shared, true),
                        }
                        .unwrap();
                        assert_bits(&format!("{what}: moe"), &moe, &want);
                        assert_bits(&format!("{what}: stage sum"), &sum, &want);
                        if *mname == "none" {
                            assert_bits(&format!("{what}: the text moe"), &moe, &text_moe);
                        }
                    }
                }
            }
        }
        assert!(moved, "the random bias_vl moved no image row's experts");
    }
    /// Deterministic u64 stream (splitmix64).
    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed;
        move || {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    /// Random MXFP4 experts [n, rows, cols]: every packed nibble pattern, e8m0 scales 2^-7 .. 2^3.
    fn random_experts(next: &mut impl FnMut() -> u64, n: i32, rows: i32, cols: i32) -> Mx {
        let elems = n as usize * rows as usize * cols as usize;
        let w: Vec<u32> = (0..elems / 8).map(|_| next() as u32).collect();
        let s: Vec<u8> = (0..elems / 32).map(|_| 120 + (next() % 11) as u8).collect();
        Mx {
            weight: Array::from_slice(&w, &[n, rows, cols / 8]),
            scales: Array::from_slice(&s, &[n, rows, cols / 32]),
        }
    }

    /// The sorted routes of `rows` tokens with `topk` experts each (uniform, or skewed toward low ids) and a random
    /// bf16 activation: (q [1, rows, dim], token, ids, weights) of the routes sorted by expert.
    struct Case {
        q: Array,
        token: Array,
        ids: Array,
        weights: Array,
    }

    fn case(next: &mut impl FnMut() -> u64, d: &FfnDims, rows: i32, skewed: bool) -> Case {
        let mut routes: Vec<(u32, u32, f32)> = (0..rows as u32 * d.topk as u32)
            .map(|i| {
                let u = (next() >> 11) as f64 / (1u64 << 53) as f64;
                let u = if skewed { u * u * u } else { u };
                let e = ((u * f64::from(d.n_experts)) as u32).min(d.n_experts as u32 - 1);
                (e, i / d.topk as u32, (next() % 1000) as f32 / 1000.0)
            })
            .collect();
        routes.sort_by_key(|r| r.0);
        let q: Vec<half::bf16> = (0..rows as usize * d.dim as usize)
            .map(|_| half::bf16::from_f32((next() % 2001) as f32 / 1000.0 - 1.0))
            .collect();
        let n = routes.len() as i32;
        Case {
            q: Array::from_slice(&q, &[1, rows, d.dim]),
            ids: Array::from_slice(&routes.iter().map(|r| r.0).collect::<Vec<_>>(), &[n]),
            token: Array::from_slice(&routes.iter().map(|r| r.1).collect::<Vec<_>>(), &[n]),
            weights: Array::from_slice(&routes.iter().map(|r| r.2).collect::<Vec<_>>(), &[n]),
        }
    }

    fn dims(n_experts: i32) -> FfnDims {
        FfnDims {
            n_experts,
            ..reduced_dims()
        }
    }

    /// The stock chain `nax_experts` replaces: the rows of q [1, L, dim] gathered to route order, MLX's sorted
    /// `gather_qmm` for gate, up and down, the same SwiGLU -> bf16 [routes, 1, dim]. MLX takes its segmented sorted
    /// kernel (the one `moe_nax` reproduces) only from 4 routes per expert (`GatherQMM::eval_gpu`: `B / E >= 4`) and
    /// the per-route `gather_qmv` below, which sums in another order; so every expert gets 4 more routes (copies of
    /// route 0) whose rows are dropped: the segmented kernel at any counts, a row's output independent of the others.
    fn stock_experts(
        f: &PrefillFfn,
        (w1, w3, w2): (&Mx, &Mx, &Mx),
        q: &Array,
        token: &Array,
        ids: &Array,
        weights: &Array,
    ) -> Array {
        let dim = f.dims.dim;
        let (mut src, mut padded, mut keep) = (Vec::new(), Vec::new(), Vec::new());
        let ids_host = ids.to_vec::<u32>().unwrap();
        for e in 0..f.dims.n_experts as u32 {
            for (route, _) in ids_host.iter().enumerate().filter(|(_, id)| **id == e) {
                keep.push(src.len() as u32);
                src.push(route as u32);
                padded.push(e);
            }
            src.extend([0; 4]);
            padded.extend([e; 4]);
        }
        let n = src.len() as i32;
        let (src, padded) = (
            Array::from_slice(&src, &[n]),
            Array::from_slice(&padded, &[n]),
        );
        let keep = Array::from_slice(&keep, &[keep.len() as i32]);
        let stock = |m: &Mx, x: &Array| {
            let x = ops::take(x, &src, 0).unwrap();
            let out = ops::gather_qmm(&x, &mxfp4(m), None, Some(&padded), true, true).unwrap();
            ops::take(&out, &keep, 0).unwrap()
        };
        let gathered = ops::take(&ops::reshape(q, &[-1, dim]).unwrap(), token, 0).unwrap();
        let selected = ops::expand_dims(&gathered, &[1]).unwrap();
        let (gate, up) = (stock(w1, &selected), stock(w3, &selected));
        let y = f
            .kernels
            .swiglu(&gate, &up, Some(weights), &f.limit)
            .unwrap();
        stock(w2, &y)
    }

    /// `nax_experts` is byte-equal to the stock chain it replaces ([`stock_experts`]) on the routes of each of `rows`
    /// tokens, uniform and skewed, and the row counts reach every plan `Plan::pick` has for these shapes. Every
    /// sorted row count (from `SORT_MIN_ROWS`, the tensor unit's whole range) is checked: down to a fraction of a route
    /// per expert.
    fn nax_equals_stock(n_experts: i32, rows: &[i32], peak: u64) {
        let _gpu = leo_mlx::test::gpu_lock_for(peak);
        let d = dims(n_experts);
        let mut next = rng(7);
        let (w1, w3) = (
            random_experts(&mut next, n_experts, d.inter, d.dim),
            random_experts(&mut next, n_experts, d.inter, d.dim),
        );
        let w2 = random_experts(&mut next, n_experts, d.dim, d.inter);
        let f = PrefillFfn::new(dims(n_experts)).unwrap();
        let mut plans = Vec::new();
        for &rows in rows {
            let routes = rows * d.topk;
            assert!(rows >= SORT_MIN_ROWS, "{rows} rows: below the sorted path");
            let plan = Plan::pick(routes, n_experts, d.dim, 2 * d.inter);
            if !plans.contains(&plan) {
                plans.push(plan);
            }
            for skewed in [false, true] {
                let c = case(&mut next, &d, rows, skewed);
                let want = stock_experts(&f, (&w1, &w3, &w2), &c.q, &c.token, &c.ids, &c.weights);
                let got = f
                    .nax_experts((&w1, &w3, &w2), &c.q, &c.token, &c.ids, &c.weights)
                    .unwrap();
                leo_mlx::eval(&[&want, &got]).unwrap();
                assert_eq!(got.shape(), [routes, 1, d.dim]);
                assert_bits(
                    &format!("{rows} rows, skewed {skewed}, {}", plan.describe()),
                    &got,
                    &want,
                );
            }
        }
        assert_eq!(plans, Plan::picks(d.dim, 2 * d.inter), "plans covered");
    }

    /// The trimmed twin of `nax_matches_stock_full`: 32 experts, 200, 300 and 700 rows (37.5, 56.25 and 131.25
    /// routes per expert: both plans), and the chunks below 1024 routes, oMLX's native-block range: 32, 33, 64, 100,
    /// 159 and 170 rows (6 to 31.9 routes per expert).
    #[test]
    fn nax_matches_stock() {
        nax_equals_stock(32, &[200, 300, 700, 32, 33, 64, 100, 159, 170], 0);
    }

    #[test]
    #[ignore = "check-long: 384 experts at the real sizes (3.4 GB of random MXFP4 weights)"]
    fn nax_matches_stock_full() {
        // 2047 and 4095 rows: the last chunks of a prompt (32.0 and 64.0 routes per expert); 6200: the 128-row
        // plan (96.9 per expert); 32, 64, 128 and 170 rows: 0.5 to 2.7 routes per expert, most experts empty; 512
        // and 640 rows: served prompt sizes (8.0 and 10.0 routes per expert)
        nax_equals_stock(
            384,
            &[2047, 4095, 6200, 32, 64, 128, 170, 512, 640],
            13_000_000_000,
        );
    }

    /// Relative L2 distance |a - b| / |b| of two arrays (any float dtype) and the count of differing bytes.
    fn distance(a: &Array, b: &Array) -> (f64, usize, usize) {
        let f = |x: &Array| ops::astype(x, Dtype::F32).unwrap().to_vec::<f32>().unwrap();
        let (va, vb) = (f(a), f(b));
        let (num, den) = va.iter().zip(&vb).fold((0.0, 0.0), |(n, d), (&x, &y)| {
            let e = f64::from(x) - f64::from(y);
            (n + e * e, d + f64::from(y) * f64::from(y))
        });
        let (ba, bb) = (raw(a), raw(b));
        let diff = ba.iter().zip(&bb).filter(|(x, y)| x != y).count();
        ((num / den).sqrt(), diff, bb.len())
    }

    /// Leo's own path on the recorded 159-row prompt (954 routes over 16 experts, which oMLX ran on its native block
    /// kernels): the tensor unit ([`MoePath::of`]), whose routed experts are byte-equal to the stock chain on the
    /// router's real routes, its MoE partial that chain's combine, and the partial and the stage under Identity within
    /// rounding of the oMLX recording (the native blocks sum the same fp32 products in another order).
    #[test]
    fn nax_on_recorded_rows() {
        let _gpu = leo_mlx::test::gpu_lock();
        let (refs, index) = bundle();
        let w = crate::fixtures::Weights::reduced().unwrap();
        let d = reduced_dims();
        let f = PrefillFfn::new(d.clone()).unwrap();
        let mut seen = 0;
        for e in index["entries"].as_array().expect("entries") {
            if e["kind"] != "ffn" || e["rows"] != 159 {
                continue;
            }
            let (file, layer) = (e["file"].as_str().unwrap(), e["layer"].as_u64().unwrap());
            let prefix = format!("language_model.layers.{layer}.");
            let wl = FfnWeights::load(&w as &dyn WeightSource, &prefix, &d).unwrap();
            let t = leo_mlx::safetensors::load(&refs.file(file)).unwrap();
            let get = |n: &str| t.get(n).unwrap_or_else(|| panic!("{file}: no tensor {n}"));
            let x = get("moe.in.x");
            assert_eq!(MoePath::of(159), MoePath::Nax);
            // `sorted` up to its routed experts, on the stock chain
            let r = f.gate(&wl, x).unwrap();
            let q = f.act.call(x).unwrap();
            let shared = f.shared(&wl, &q).unwrap();
            let flat = ops::reshape(&r.idx, &[-1]).unwrap();
            let order = ops::argsort(&flat, 0).unwrap();
            let inverse = ops::argsort(&order, 0).unwrap();
            let k = Array::from_slice(&[d.topk as u32], &[]);
            let token = ops::floor_divide(&order, &k).unwrap();
            let ids = ops::take(&flat, &order, 0).unwrap();
            let weights = ops::take(&ops::reshape(&r.weights, &[-1]).unwrap(), &order, 0).unwrap();
            let ws = (&wl.experts_w1, &wl.experts_w3, &wl.experts_w2);
            let nax = f.nax_experts(ws, &q, &token, &ids, &weights).unwrap();
            let stock = stock_experts(&f, ws, &q, &token, &ids, &weights);
            assert_bits(&format!("{file} nax vs stock"), &nax, &stock);
            let chain = f
                .kernels
                .unpermute_reduce(&stock, &inverse, &shared, d.topk)
                .unwrap();
            let moe = f.moe(&wl, x).unwrap();
            assert_bits(&format!("{file} moe vs the stock chain"), &moe, &chain);
            let comm = leo_tp::Identity::new(1, 2);
            let h = HcKernels::new()
                .unwrap()
                .hc_post(
                    &f.stage_sum(&wl, &f.input(x).unwrap(), None, &comm).unwrap(),
                    get("hc_post.in.residual"),
                    get("hc_post.in.post"),
                    get("hc_post.in.comb"),
                )
                .unwrap();
            for (what, got, want) in [
                ("moe", &moe, get("moe.out.y")),
                ("stage", &h, get("hc_post.out.h")),
            ] {
                let (rel, diff, n) = distance(got, want);
                eprintln!(
                    "{file} {what} on NAX vs the recording: {diff} of {n} bytes differ, rel L2 {rel:.3e}"
                );
                // measured 2026-12-06: at most 2 bytes differ, rel L2 <= 5.2e-6
                assert!(rel <= 1e-4, "{file} {what}: rel L2 {rel:.3e}");
                assert!(
                    diff * 1000 <= n,
                    "{file} {what}: {diff} of {n} bytes differ"
                );
            }
            seen += 1;
        }
        assert_eq!(seen, 2, "159-row entries (layers 0 and 20)");
    }
}
