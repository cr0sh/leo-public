//! Prefill attention kernels: the `mx.fast.metal_kernel`s of the prefill census (`kernels/omlx/prefill`,
//! `kernels/manifest-prefill.json`, `docs/kernels-prefill.md`) on the attention side of a layer.
//!
//! Every call is described by a [`Spec`]: its template, grid, threadgroup, inputs (arrays the caller passes and
//! constants the spec carries, such as `meta` vectors) and outputs. The same spec is checked against the census's
//! recorded calls (tests) and validates the inputs at run time.
//!
//! - [`hc`]: the hyper-connection kernels (projection, Sinkhorn, pre-norm, post), shared with the FFN half;
//! - [`attn`]: RoPE + activation, KV packing, unpacking, and the sparse attention kernels;
//! - [`norm`]: the RMS norm of the projected queries and keys/values;
//! - [`round`]: the fp8 activation, eight values per thread;
//! - [`turn`]: the residual update with the next half's norm, activation and mixing projection;
//! - [`mma`]: `fused_mma_attention`'s simdgroup matrix attention and its f32 row decoders;
//! - [`index`]: the indexer's scoring and top-k kernels;
//! - [`index_int8`]: Leo's scorer with its dot products in int8.

pub(crate) mod attn;
#[cfg(test)]
mod exact;
pub(crate) mod hc;
pub(crate) mod index;
pub(crate) mod index_int8;
pub(crate) mod mma;
pub(crate) mod norm;
pub(crate) mod round;
#[cfg(test)]
pub(crate) mod stock;
pub(crate) mod turn;

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, TArg};

use super::def::{check_tensor, with_call};

/// One input of a call: an array the caller passes (shape, dtype), or a constant the spec carries.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum In {
    Array(Vec<i32>, Dtype),
    I32(Vec<i32>),
    U32(Vec<u32>),
    F32(Vec<f32>),
}

#[cfg(test)]
impl In {
    pub(crate) fn shape(&self) -> Vec<i32> {
        match self {
            In::Array(s, _) => s.clone(),
            In::I32(v) => vec![v.len() as i32],
            In::U32(v) => vec![v.len() as i32],
            In::F32(v) => vec![v.len() as i32],
        }
    }

    pub(crate) fn dtype(&self) -> Dtype {
        match self {
            In::Array(_, dt) => *dt,
            In::I32(_) => Dtype::I32,
            In::U32(_) => Dtype::U32,
            In::F32(_) => Dtype::F32,
        }
    }
}

/// One kernel call's arguments, apart from the arrays the caller passes.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Spec {
    pub template: Vec<(&'static str, TArg)>,
    pub grid: [u32; 3],
    pub threadgroup: [u32; 3],
    pub inputs: Vec<In>,
    pub outputs: Vec<(Vec<i32>, Dtype)>,
}

/// A dimension as a launch size (dimensions are checked non-negative before a spec is built).
pub(crate) fn u(v: i32) -> u32 {
    u32::try_from(v).expect("checked dimension")
}

/// The number of elements of `shape`, failing past i32 (MLX's kernel grids and the kernels' indices are 32-bit).
pub(crate) fn numel(shape: &[i32]) -> Result<i32> {
    shape
        .iter()
        .try_fold(1i32, |n, &d| if d < 0 { None } else { n.checked_mul(d) })
        .with_context(|| format!("shape {shape:?}: too many elements"))
}

impl Spec {
    /// Calls `k`: `arrays` are the [`In::Array`] inputs in order (checked against the spec); the constants are
    /// built from the spec.
    pub(crate) fn call(&self, k: &MetalKernel, arrays: &[&Array]) -> Result<Vec<Array>> {
        ensure!(
            self.inputs.len() == k.inputs().len(),
            "{}: spec has {} inputs, kernel {}",
            k.name(),
            self.inputs.len(),
            k.inputs().len()
        );
        let consts: Vec<Option<Array>> = self
            .inputs
            .iter()
            .map(|i| match i {
                In::Array(..) => None,
                In::I32(v) => Some(Array::from_slice(v, &[v.len() as i32])),
                In::U32(v) => Some(Array::from_slice(v, &[v.len() as i32])),
                In::F32(v) => Some(Array::from_slice(v, &[v.len() as i32])),
            })
            .collect();
        let mut given = arrays.iter();
        let mut inputs = Vec::with_capacity(self.inputs.len());
        for ((i, c), name) in self.inputs.iter().zip(&consts).zip(k.inputs()) {
            match (i, c) {
                (In::Array(shape, dt), _) => {
                    let a = given
                        .next()
                        .with_context(|| format!("{}: missing input {name}", k.name()))?;
                    check_tensor(&format!("{} input {name}", k.name()), a, shape, *dt)?;
                    inputs.push(*a);
                }
                (_, Some(c)) => inputs.push(c),
                (_, None) => unreachable!("constants are built above"),
            }
        }
        ensure!(
            given.next().is_none(),
            "{}: {} arrays for {} array inputs",
            k.name(),
            arrays.len(),
            self.inputs
                .iter()
                .filter(|i| matches!(i, In::Array(..)))
                .count()
        );
        let out = with_call(
            &inputs,
            &self.template,
            self.grid,
            self.threadgroup,
            &self.outputs,
            |c| k.call(c),
        )?;
        ensure!(
            out.len() == self.outputs.len(),
            "{}: {} outputs",
            k.name(),
            out.len()
        );
        Ok(out)
    }

    /// [`Self::call`] for a kernel with exactly `N` outputs.
    pub(crate) fn call_n<const N: usize>(
        &self,
        k: &MetalKernel,
        arrays: &[&Array],
    ) -> Result<[Array; N]> {
        let v = self.call(k, arrays)?;
        let n = v.len();
        v.try_into()
            .map_err(|_| anyhow::anyhow!("{}: {n} outputs, expected {N}", k.name()))
    }
}

/// Test support: the prefill attention oracle bundle (`tests/refs.lock` line `prefill_attn <sha>`, recorded from
/// the reference runtime: oMLX's attention half per layer on the reduced model, rank 1) and the
/// reduced model's weights. A missing bundle or checkpoint fails.
#[cfg(test)]
pub(crate) mod oracle {
    use crate::fixtures::{Bundle, json};
    use leo_mlx::{Array, Dtype, ops};
    use leo_weights::WeightSource;
    use serde_json::Value;
    use std::collections::HashMap;
    use std::sync::OnceLock;

    fn bundle() -> &'static Bundle {
        static B: OnceLock<Bundle> = OnceLock::new();
        B.get_or_init(|| crate::fixtures::bundle("prefill_attn"))
    }

    /// The bundle's index.json.
    pub(crate) fn index() -> &'static Value {
        static I: OnceLock<Value> = OnceLock::new();
        I.get_or_init(|| json(&bundle().file("index.json")))
    }

    /// Every recorded (scenario, chunk, layer) file of the bundle.
    pub(crate) fn entries() -> &'static [Value] {
        index()["entries"].as_array().expect("entries")
    }

    /// The tensors of an entry's file.
    pub(crate) fn load(e: &Value) -> HashMap<String, Array> {
        let p = bundle().file(e["file"].as_str().expect("file"));
        leo_mlx::safetensors::load(&p).unwrap_or_else(|e| panic!("load {}: {e}", p.display()))
    }

    /// A where-recorded label of an entry.
    pub(crate) fn label(e: &Value) -> String {
        format!(
            "{} (start {}, {} rows)",
            e["file"].as_str().unwrap(),
            e["start"],
            e["rows"]
        )
    }

    /// A weight of the reduced model (`leo_paths::reduced_model()`, rank 1), by its name without the
    /// `language_model.` prefix (as index.json names them).
    pub(crate) fn weight(name: &str) -> Array {
        crate::test_models::shards()
            .get(&format!("language_model.{name}"))
            .unwrap_or_else(|e| panic!("weight {name}: {e}"))
    }

    /// How far `got` is from `want` (same shape and dtype): differing elements and the largest |Δ| (as f32).
    #[derive(Debug)]
    pub(crate) struct Diff {
        pub elems: usize,
        pub differ: usize,
        pub max_abs: f64,
    }

    pub(crate) fn diff(what: &str, got: &Array, want: &Array) -> Diff {
        assert_eq!(
            (got.shape(), got.dtype()),
            (want.shape(), want.dtype()),
            "{what}: shape/dtype"
        );
        // compare the bits on the GPU: an unsigned view of each element's width
        let bits = |a: &Array| {
            let ut = match a.dtype().size() {
                1 => Dtype::U8,
                2 => Dtype::U16,
                4 => Dtype::U32,
                n => panic!("{what}: {n}-byte elements"),
            };
            ops::view(&ops::reshape(a, &[-1]).unwrap(), ut).unwrap()
        };
        let (gb, wb) = (bits(got), bits(want));
        let elems = gb.shape()[0] as usize;
        let ne = ops::astype(&ops::not_equal(&gb, &wb).unwrap(), Dtype::I32).unwrap();
        let differ = ops::sum(&ne, &[0], false).unwrap().to_vec::<i32>().unwrap()[0] as usize;
        let max_abs = if differ == 0 {
            0.0
        } else {
            let f = |a: &Array| ops::astype(&ops::reshape(a, &[-1]).unwrap(), Dtype::F32).unwrap();
            let d = ops::abs(&ops::subtract(&f(got), &f(want)).unwrap()).unwrap();
            f64::from(ops::max(&d, &[0], false).unwrap().to_vec::<f32>().unwrap()[0])
        };
        Diff {
            elems,
            differ,
            max_abs,
        }
    }

    /// `got` and `want` are byte-equal.
    pub(crate) fn assert_same(what: &str, got: &Array, want: &Array) {
        let d = diff(what, got, want);
        assert_eq!(d.differ, 0, "{what}: {d:?}");
    }

    /// How close `got` is to `want` (same shape and dtype), as f32: the relative L2 error ‖got − want‖ / ‖want‖
    /// (‖got‖ when `want` is zero) and the largest |Δ|. For the outputs that are close but not byte-equal: the
    /// window-only layers' tensor-unit attention (`attn::takes_nax`).
    pub(crate) fn rel_l2(what: &str, got: &Array, want: &Array) -> (f64, f64) {
        assert_eq!(
            (got.shape(), got.dtype()),
            (want.shape(), want.dtype()),
            "{what}: shape/dtype"
        );
        let f = |a: &Array| {
            ops::astype(&ops::reshape(a, &[-1]).unwrap(), Dtype::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
        };
        let (g, w) = (f(got), f(want));
        let (mut diff2, mut ref2, mut max_abs) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in g.iter().zip(&w) {
            let d = (f64::from(a) - f64::from(b)).abs();
            diff2 += d * d;
            ref2 += f64::from(b) * f64::from(b);
            max_abs = max_abs.max(d);
        }
        let rel = if ref2 == 0.0 {
            diff2.sqrt()
        } else {
            (diff2 / ref2).sqrt()
        };
        (rel, max_abs)
    }
}
