//! The MoE's shared expert on the tensor unit: each of its matrices read once for all rows of a ragged verify instead of
//! once per 16 rows. Three dispatches of the grouped MoE ([`GroupedMoeKernels::stages`]): the gate's act_quant rows as an
//! operand ([`NativeProj::pack`]), `w1` and `w3` with the SwiGLU and act_quant ([`UP`]), and `w2` ([`DOWN`]). The routed
//! experts and the sum of both keep their kernels.
//!
//! It runs exactly where the projections do: calls of two or more streams with [`NATIVE_ROWS`](super::NATIVE_ROWS) rows,
//! once every rank has passed the start-up check, to which [`qualify`] adds the shared expert's matrices. Everywhere else
//! the grouped MoE keeps its own kernels ([`Shared`](crate::kernels::moe_grouped::Shared)).
//!
//! Unlike the projections it has two tile sets, one up to 16 rows and one above, because one for all rows was slower. A row
//! must have the same bits on both. Apple documents no such thing, so the tests compare the two on the same rows, and the
//! start-up check compares a row's bytes across calls of either.
//!
//! [`GroupedMoeKernels::stages`]: crate::kernels::moe_grouped::GroupedMoeKernels::stages

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, eval, ops};
use sha2::{Digest, Sha256};

use super::qualify::{CALLS, one_shape, rows, same_rows, stored, weights};
use super::{HEADER, NativeProj, Operand, TILE_OUTPUTS, Tile, dispatch, operand, tile};
use crate::kernels::def::{KernelDef, Spec, int_template, kernel_file};
use crate::kernels::dspark_verify::ffn::MxRef;
use crate::kernels::dspark_verify::proj::{int, mx_inputs, v};
use crate::load::Proj;

#[cfg(test)]
mod tests;

/// The tiles of all three matrices, up to 16 rows and above.
const TILES: [Tile; 2] = [tile(16, 32, 4), tile(32, 32, 4)];
/// Their names in the errors.
const NAMES: [&str; 3] = [
    "shared_experts.w1",
    "shared_experts.w2",
    "shared_experts.w3",
];

fn tile_of(rows: usize) -> &'static Tile {
    &TILES[usize::from(rows > TILES[0].m)]
}

/// `w1` and `w3`, SwiGLU, act_quant: writes `w2`'s operand. The last input, plan's `counts`, is never read: it makes MLX
/// run this kernel behind plan's barrier beside the routed `up`, which else waits for it
/// ([`shared_up_spec`](crate::kernels::moe_grouped::shared_up_spec)).
pub(crate) const UP: KernelDef = KernelDef {
    name: "leo_native_shared_up",
    inputs: &[
        "x", "xs", "sw1", "ss1", "sw3", "ss3", "limit", "rows", "counts",
    ],
    outputs: &["y", "ys"],
    source: kernel_file!("leo/native_proj/shared_up.metal"),
    header: Some(HEADER),
};

/// `w2`: fp32 sums, unrounded.
pub(super) const DOWN: KernelDef = KernelDef {
    name: "leo_native_shared_down",
    inputs: &["x", "xs", "sw2", "ss2", "rows"],
    outputs: &["sd"],
    source: kernel_file!("leo/native_proj/shared_down.metal"),
    header: Some(HEADER),
};

fn template(t: &Tile, dim: usize, inter: usize) -> Vec<(&'static str, leo_mlx::TArg)> {
    let mut template = vec![("DIM", int(dim)), ("INTER", int(inter))];
    template.extend(t.template());
    int_template(template)
}

/// [`UP`] for `r` rows. Its threadgroup has the SIMD groups of a tile for `w1` and as many for `w3`.
fn up_spec(t: &Tile, dim: usize, inter: usize, r: usize) -> Spec {
    let mut inputs = operand(dim).to_vec();
    inputs.extend(mx_inputs(inter, dim));
    inputs.extend(mx_inputs(inter, dim));
    inputs.extend([
        v(&[1], Dtype::F32),
        v(&[1], Dtype::I32),
        v(&[2], Dtype::I32),
    ]);
    let (mut grid, mut threadgroup) = t.launch(inter, r);
    grid[0] *= 2;
    threadgroup[0] *= 2;
    Spec {
        inputs,
        template: template(t, dim, inter),
        grid,
        threadgroup,
        outputs: operand(inter).to_vec(),
    }
}

/// [`DOWN`] for `r` rows.
fn down_spec(t: &Tile, dim: usize, inter: usize, r: usize) -> Spec {
    let mut inputs = operand(inter).to_vec();
    inputs.extend(mx_inputs(dim, inter));
    inputs.push(v(&[1], Dtype::I32));
    let (grid, threadgroup) = t.launch(dim, r);
    Spec {
        inputs,
        template: template(t, dim, inter),
        grid,
        threadgroup,
        outputs: vec![v(&[r * dim], Dtype::F32)],
    }
}

impl NativeProj {
    /// The shared expert's `up` of act_quant's rows `xq` f32 [N · dim] on `w` = [w1, w3], each [inter, dim]: the operand
    /// of [`NativeProj::shared_down`]. `limit` f32 [1]: the SwiGLU's; `counts`: plan's, unread ([`UP`]).
    pub fn shared_up(
        &self,
        xq: &Array,
        w: [MxRef<'_>; 2],
        limit: &Array,
        counts: &Array,
    ) -> Result<Operand> {
        let (_, dim) = TILES[0].covers_codes(NAMES[0], w[0].weight)?;
        let x = self.pack_rows(xq, dim)?;
        self.shared_up_on(tile_of(x.rows), &x, w, limit, counts)
    }

    fn shared_up_on(
        &self,
        t: &Tile,
        x: &Operand,
        [w1, w3]: [MxRef<'_>; 2],
        limit: &Array,
        counts: &Array,
    ) -> Result<Operand> {
        let (inter, dim) = t.covers_codes(NAMES[0], w1.weight)?;
        let inputs = [
            &x.codes,
            &x.scales,
            w1.weight,
            w1.scales,
            w3.weight,
            w3.scales,
            limit,
            &self.rows[x.rows],
            counts,
        ];
        let spec = up_spec(t, dim, inter, x.rows);
        let [codes, scales] = dispatch(&spec, &self.shared_up, &inputs)?;
        Ok(Operand {
            codes,
            scales,
            rows: x.rows,
        })
    }

    /// The shared expert's `down` of the operand `x` of `inter` columns on `w2` [dim, inter]: f32 [N · dim], unrounded.
    pub fn shared_down(&self, x: &Operand, w2: MxRef<'_>) -> Result<Array> {
        self.shared_down_on(tile_of(x.rows), x, w2)
    }

    fn shared_down_on(&self, t: &Tile, x: &Operand, w2: MxRef<'_>) -> Result<Array> {
        let (dim, inter) = t.covers_codes(NAMES[1], w2.weight)?;
        let inputs = [
            &x.codes,
            &x.scales,
            w2.weight,
            w2.scales,
            &self.rows[x.rows],
        ];
        let spec = down_spec(t, dim, inter, x.rows);
        let [sd] = dispatch(&spec, &self.shared_down, &inputs)?;
        Ok(sd)
    }
}

/// The start-up check of the shared experts' matrices `[w1, w2, w3]`, each layer's with its number: their limits, and the
/// fixture on their shapes. Returns `digest`, that of the other fixtures, extended by this one's.
pub(super) fn qualify(
    k: &NativeProj,
    layers: &[(usize, [&Proj; 3])],
    digest: [u8; 32],
) -> Result<[u8; 32]> {
    let mut shapes = Vec::with_capacity(NAMES.len());
    for (i, what) in NAMES.into_iter().enumerate() {
        let all: Vec<_> = layers.iter().map(|(l, w)| (*l, w[i])).collect();
        // both tiles cover the same shapes: they differ in their rows only
        shapes.extend(one_shape(what, &TILES[1], &all)?);
    }
    let [up, down, other] = shapes[..] else {
        return Ok(digest);
    };
    let (inter, dim) = up;
    ensure!(
        other == up && down == (dim, inter),
        "{NAMES:?} are {shapes:?}"
    );
    let mut d = Sha256::new();
    d.update(digest);
    fixture(k, dim, inter, &mut d)?;
    Ok(d.finalize().into())
}

/// The limit of the fixture's SwiGLU, the released model's.
const LIMIT: f32 = 10.0;

/// [`weights`] [inter, dim] as `w1` and `w3`, at scales where the epilogue shows the sums. The random rows' are of the size
/// of [`LIMIT`], and what a cancelling sum keeps of its small products is 2^-6 or more. `w3` has `w1`'s rows 32 on, so that a
/// gate that cancels meets an `up` that does not, and the other way round.
fn up_weights(dim: usize, inter: usize) -> Result<[Proj; 2]> {
    let mut w1 = weights(inter, dim)?;
    let mut scales = w1.scales.to_vec::<u8>()?;
    for (i, s) in scales.iter_mut().enumerate() {
        let random = (i / (dim / 32) / TILE_OUTPUTS).is_multiple_of(2);
        *s = if random { *s - 19 } else { *s + 12 };
    }
    w1.scales = Array::from_slice(&scales, &w1.scales.shape());
    let on: Vec<i32> = (0..inter)
        .map(|o| int((o + TILE_OUTPUTS) % inter))
        .collect();
    let on = Array::from_slice(&on, &[int(inter)]);
    let w3 = Proj {
        weight: ops::take(&w1.weight, &on, 0)?,
        scales: ops::take(&w1.scales, &on, 0)?,
        spec: w1.spec,
    };
    eval(&[&w3.weight, &w3.scales])?;
    Ok([w1, w3])
}

/// The start-up fixture on matrices of these shapes: what [`UP`] writes and the unrounded sums of [`DOWN`]. [`CALLS`] has
/// rows for either of [`TILES`].
fn fixture(k: &NativeProj, dim: usize, inter: usize, digest: &mut Sha256) -> Result<()> {
    let [w1, w3] = up_weights(dim, inter)?;
    let limit = Array::from_slice(&[LIMIT], &[1]);
    let counts = Array::from_slice(&[0i32; 2], &[2]);
    let up = [&w1, &w3].map(MxRef::from);
    same_rows("shared up", &rows(dim), &CALLS, digest, |x, _| {
        stored(k.shared_up(x, up, &limit, &counts)?)
    })?;
    let w2 = weights(dim, inter)?;
    same_rows("shared down", &rows(inter), &CALLS, digest, |x, _| {
        Ok(vec![k.shared_down(&k.pack(x)?, (&w2).into())?])
    })
}
