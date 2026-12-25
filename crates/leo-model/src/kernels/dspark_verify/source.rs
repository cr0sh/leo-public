//! The compressor and index-key kernels of a one-stream verify's kv-source layers (`kernels/leo/verify_source`), each
//! output bit for bit that of the MLX steps and census kernels it replaces, each row that of the row alone:
//!
//! - [`SourceKernels::row`]: from the compressor's raw projections to the packed compressed KV row: the pool of a group
//!   of two rows (softmax over the gates, weighted sum, bf16), the latent's norm, RoPE and the 4-bit pack; without the
//!   pool at ratio 1. The latent, before RoPE, is an output as well, for the index key.
//! - [`SourceKernels::key`]: from the latent to the packed index key: `wk`, the key's norm, RoPE and the pack.
//! - [`SourceKernels::project`]: the projections of every row from one pass over the bf16 weights.
//!
//! No row count is a template constant: [`SourceKernels::warm`] compiles every pipeline a verify can reach.

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, TArg, ops};

use super::attn::{outs, threads};
use crate::kernels::def::{KernelDef, Spec, int_template, kernel_file};

/// The draft stage's arithmetic (the norm, the rotation), then the source layers'.
const HEADER: Option<(&str, &str)> = Some((
    "leo/verify_source/verify_source.h",
    concat!(
        include_str!("../../../../../kernels/leo/draft_stage/draft_stage.h"),
        include_str!("../../../../../kernels/leo/verify_source/verify_source.h")
    ),
));

const ROW: KernelDef = KernelDef {
    name: "leo_source_row",
    inputs: &[
        "pend_kv",
        "pend_gate",
        "kv",
        "gate",
        "w",
        "cosv",
        "sinv",
        "eps",
    ],
    outputs: &["latent", "packed"],
    source: kernel_file!("leo/verify_source/row.metal"),
    header: HEADER,
};
const KEY: KernelDef = KernelDef {
    name: "leo_source_key",
    inputs: &["latent", "wk", "w", "cosv", "sinv", "eps"],
    outputs: &["packed"],
    source: kernel_file!("leo/verify_source/key.metal"),
    header: HEADER,
};
const PROJECT: KernelDef = KernelDef {
    name: "leo_source_proj",
    inputs: &["x", "wkv", "wgate"],
    outputs: &["kv", "gate"],
    source: kernel_file!("leo/verify_source/proj.metal"),
    header: HEADER,
};

/// The rows and width of an array [1, n, width].
pub(super) fn rows(what: &str, a: &Array) -> Result<(i32, i32)> {
    let s = a.shape();
    ensure!(
        s.len() == 3 && s[0] == 1 && s[1] > 0,
        "{what} {s:?}, expected [1, n, width]"
    );
    Ok((s[1], s[2]))
}

/// The widths of the source layers' tensors.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SourceDims {
    /// The hidden state.
    pub dim: i32,
    /// A compressor row.
    pub head: i32,
    /// An index key.
    pub index: i32,
    /// The rotated values of either.
    pub rope: i32,
}

/// The token rows [`SourceKernels::project`] takes per read of a weight row, a template constant: the least that holds a
/// block, or the most, over several reads, for a longer one. The bits do not depend on it.
pub(super) const PER_READ: [i32; 3] = [2, 4, 8];

pub(super) fn per_read(rows: i32) -> i32 {
    let most = PER_READ[PER_READ.len() - 1];
    PER_READ.into_iter().find(|&n| rows <= n).unwrap_or(most)
}

impl SourceDims {
    /// Fails on widths that the kernels of `verify_source.h` do not take.
    pub(super) fn check(&self) -> Result<()> {
        let SourceDims {
            dim,
            head,
            index,
            rope,
        } = *self;
        ensure!(
            dim % 128 == 0 && (128..=512).contains(&head) && head % 128 == 0 && index == 128,
            "source layers of {self:?}: whole steps of a simdgroup, keys of 32 simdgroups with whole weight rows"
        );
        ensure!(
            dim < 16 * head,
            "source layers of {self:?}: from 16 values per output on MLX's one-row GEMV sums in another order"
        );
        ensure!(
            (16..=index).contains(&rope) && rope % 4 == 0,
            "source layers of {self:?}: MLX binds a RoPE row of fewer than 8 values otherwise"
        );
        Ok(())
    }

    /// The bytes of a packed compressed row.
    pub(super) fn kv_row(&self) -> i32 {
        self.head / 2 + self.head / 16
    }

    /// The bytes of a packed index key.
    pub(super) fn key_row(&self) -> i32 {
        self.index / 2 + self.index / 32
    }

    pub(super) fn rope_rows(&self, e: i32) -> (Vec<i32>, Dtype) {
        (vec![e, self.rope / 2], Dtype::F32)
    }

    /// `leo_source_row` on `n` new compressor rows after `pending` ones (0 or 1), `gated` (ratio 2) or not (ratio 1).
    fn row_spec(&self, n: i32, pending: i32, gated: bool) -> Result<Spec> {
        let (ratio, dtype) = if gated {
            (2, Dtype::F32)
        } else {
            (1, Dtype::BF16)
        };
        ensure!(
            n > 0 && (0..ratio).contains(&pending) && (pending + n) % ratio == 0,
            "{pending} pending and {n} new compressor rows in groups of {ratio}"
        );
        let (d, e) = (self.head, (pending + n) / ratio);
        let new = (vec![1, n, d], dtype);
        // without a pending row its inputs bind the new ones, which the kernel then does not read there
        let old = (vec![1, if pending > 0 { pending } else { n }, d], dtype);
        let mut template = vec![("T", TArg::Dtype(dtype))];
        template.extend(int_template([
            ("D", d),
            ("RD", self.rope),
            ("RATIO", ratio),
            ("REM", pending),
        ]));
        Ok(Spec {
            inputs: vec![
                old.clone(),
                old,
                new.clone(),
                new,
                (vec![d], Dtype::BF16),
                self.rope_rows(e),
                self.rope_rows(e),
                (vec![1], Dtype::F32),
            ],
            template,
            grid: [32, threads(e as usize)?, 1],
            threadgroup: [32, 1, 1],
            outputs: vec![
                (vec![1, e, d], Dtype::BF16),
                (vec![1, e, d / 2 + d / 16], Dtype::U8),
            ],
        })
    }

    /// `leo_source_key` on `e` latents.
    fn key_spec(&self, e: i32) -> Result<Spec> {
        let (k, n) = (self.head, self.index);
        Ok(Spec {
            inputs: vec![
                (vec![1, e, k], Dtype::BF16),
                (vec![n, k], Dtype::BF16),
                (vec![n], Dtype::BF16),
                self.rope_rows(e),
                self.rope_rows(e),
                (vec![1], Dtype::F32),
            ],
            template: int_template([("K", k), ("N", n), ("RD", self.rope)]),
            grid: [1024, threads(e as usize)?, 1],
            threadgroup: [1024, 1, 1],
            outputs: vec![(vec![1, e, n / 2 + n / 32], Dtype::U8)],
        })
    }

    /// `leo_source_proj` on `r` token rows, `per` a read: both projections in f32 when `gated` (ratio 2), else kv in
    /// bf16 (ratio 1).
    fn project_spec(&self, r: i32, per: i32, gated: bool) -> Result<Spec> {
        let (k, n) = (self.dim, self.head);
        ensure!(r > 0, "projection of {r} rows");
        let dtype = if gated { Dtype::F32 } else { Dtype::BF16 };
        let mut template = vec![("T", TArg::Dtype(dtype))];
        template.extend(int_template([("K", k), ("N", n), ("CB", per)]));
        template.push(("GATED", TArg::Bool(gated)));
        let weight = (vec![n, k], Dtype::BF16);
        Ok(Spec {
            inputs: vec![(vec![r, k], Dtype::BF16), weight.clone(), weight],
            template,
            grid: [32 * threads(n as usize)? * (1 + u32::from(gated)), 1, 1],
            threadgroup: [128, 1, 1],
            outputs: vec![
                (vec![1, r, n], dtype),
                // unwritten without a gate
                (if gated { vec![1, r, n] } else { vec![1] }, dtype),
            ],
        })
    }
}

pub(crate) struct SourceKernels {
    dims: SourceDims,
    row: MetalKernel,
    key: MetalKernel,
    project: MetalKernel,
    eps: Array,
    /// The pipelines of every call so far.
    #[cfg(test)]
    pub ran: std::cell::RefCell<std::collections::BTreeSet<String>>,
}

impl SourceKernels {
    pub fn new(dims: SourceDims, norm_eps: f32) -> Result<Self> {
        dims.check()?;
        Ok(Self {
            dims,
            row: ROW.build()?,
            key: KEY.build()?,
            project: PROJECT.build()?,
            eps: Array::from_slice(&[norm_eps], &[1]),
            #[cfg(test)]
            ran: Default::default(),
        })
    }

    /// Runs every pipeline once on zeros, so that MLX compiles them at load and not in a request: the row kernel at
    /// ratio 1 and at ratio 2 with and without a pending row, the key kernel, and the projections of either ratio at each
    /// [`PER_READ`]. The draft's load calls it: without a draft there is no one-stream verify, and a plain decode step of
    /// several sequences, which builds these kernels too, would pay for pipelines it never runs.
    pub fn warm(&self) -> Result<()> {
        let start = std::time::Instant::now();
        let d = &self.dims;
        let mut calls = vec![
            (&self.row, d.row_spec(1, 0, false)?),
            (&self.row, d.row_spec(2, 0, true)?),
            (&self.row, d.row_spec(1, 1, true)?),
            (&self.key, d.key_spec(1)?),
        ];
        for rows in PER_READ {
            for gated in [false, true] {
                calls.push((&self.project, d.project_spec(rows, rows, gated)?));
            }
        }
        let mut out = Vec::new();
        for (kernel, spec) in &calls {
            let zeros = spec
                .inputs
                .iter()
                .map(|(shape, dt)| ops::zeros(shape, *dt))
                .collect::<Result<Vec<_>>>()?;
            out.extend(self.call(kernel, spec, &zeros.iter().collect::<Vec<_>>())?);
        }
        leo_mlx::eval(&out.iter().collect::<Vec<_>>())?;
        tracing::info!(
            ms = start.elapsed().as_millis() as u64,
            "verify source layers: projection, row and key kernels compiled"
        );
        Ok(())
    }

    fn call(&self, kernel: &MetalKernel, spec: &Spec, inputs: &[&Array]) -> Result<Vec<Array>> {
        #[cfg(test)]
        self.ran.borrow_mut().insert(tests::pipeline(kernel, spec));
        spec.call(kernel, inputs)
    }

    /// The compressor of the complete groups of a layer: the latents bf16 [1, E, D] and the packed KV rows u8
    /// [1, E, D / 2 + D / 16].
    /// - Without `gate` (ratio 1), of each row kv bf16 [1, E, D].
    /// - With it, of each two rows of [`pending` | `kv`], [`pending` | `gate`]: kv and gate f32 [1, n, D], the pending row
    ///   f32 [1, 1, D] each, 2 E rows in all.
    ///
    /// `w` bf16 [D] is the norm's weight; cos / sin f32 [E, RD / 2] the RoPE rows at the emitted rows' positions.
    pub fn row(
        &self,
        pending: Option<(&Array, &Array)>,
        kv: &Array,
        gate: Option<&Array>,
        w: &Array,
        (cos, sin): (&Array, &Array),
    ) -> Result<(Array, Array)> {
        let (n, _) = rows("compressor rows", kv)?;
        let rem = i32::from(pending.is_some());
        let spec = self.dims.row_spec(n, rem, gate.is_some())?;
        let gate = gate.unwrap_or(kv);
        let (pend_kv, pend_gate) = pending.unwrap_or((kv, gate));
        let inputs = [pend_kv, pend_gate, kv, gate, w, cos, sin, &self.eps];
        let [latent, packed] = outs(&self.row, self.call(&self.row, &spec, &inputs)?)?;
        Ok((latent, packed))
    }

    /// The packed index keys u8 [1, E, N / 2 + N / 32] of the latents bf16 [1, E, K]: `wk` bf16 [N, K], the key norm's
    /// weight `w` bf16 [N], cos / sin f32 [E, RD / 2] as [`SourceKernels::row`]'s.
    pub fn key(
        &self,
        latent: &Array,
        wk: &Array,
        w: &Array,
        (cos, sin): (&Array, &Array),
    ) -> Result<Array> {
        let (e, _) = rows("latents", latent)?;
        let spec = self.dims.key_spec(e)?;
        let inputs = [latent, wk, w, cos, sin, &self.eps];
        let [packed] = outs(&self.key, self.call(&self.key, &spec, &inputs)?)?;
        Ok(packed)
    }

    /// The compressor's projections of the rows x bf16 [R, K] on the checkpoint's bf16 weights [N, K], each row as MLX's
    /// GEMV of that row alone: kv and gate f32 [1, R, N] (ratio 2), or without `wgate` kv bf16 [1, R, N] (ratio 1).
    pub fn project(
        &self,
        x: &Array,
        wkv: &Array,
        wgate: Option<&Array>,
    ) -> Result<(Array, Option<Array>)> {
        self.project_by(per_read(x.shape()[0]), x, wkv, wgate)
    }

    /// [`SourceKernels::project`] with `per` token rows per read of a weight row.
    fn project_by(
        &self,
        per: i32,
        x: &Array,
        wkv: &Array,
        wgate: Option<&Array>,
    ) -> Result<(Array, Option<Array>)> {
        let gated = wgate.is_some();
        let spec = self.dims.project_spec(x.shape()[0], per, gated)?;
        let inputs = [x, wkv, wgate.unwrap_or(wkv)];
        let [kv, gate] = outs(&self.project, self.call(&self.project, &spec, &inputs)?)?;
        Ok((kv, gated.then_some(gate)))
    }
}

#[cfg(test)]
pub(super) mod tests;
