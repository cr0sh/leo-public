//! Custom Metal kernels (`mlx::core::fast::metal_kernel`).

use anyhow::{Result, ensure};
use cxx::UniquePtr;
use leo_mlx_sys::shim;

use crate::{Array, Dtype};

/// A template argument of a kernel call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TArg {
    Int(i32),
    Bool(bool),
    Dtype(Dtype),
}

/// A Metal kernel; MLX compiles it on first use per template instantiation.
pub struct MetalKernel {
    name: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    source: String,
    header: String,
    row_contiguous: bool,
    atomic_outputs: bool,
    raw: UniquePtr<shim::MetalKernel>,
}

// SAFETY: the kernel function holds only immutable strings and MLX's thread-safe kernel cache.
unsafe impl Send for MetalKernel {}

/// One call of a kernel. `grid` counts threads (dispatchThreads), not threadgroups.
pub struct KernelCall<'a> {
    pub inputs: &'a [&'a Array],
    pub template: &'a [(&'a str, TArg)],
    pub grid: [u32; 3],
    pub threadgroup: [u32; 3],
    pub out_shapes: &'a [&'a [i32]],
    pub out_dtypes: &'a [Dtype],
    pub init_value: Option<f32>,
}

impl MetalKernel {
    /// `source` is the kernel body; inputs and outputs are its buffer names, in call order.
    pub fn new(
        name: &str,
        inputs: &[&str],
        outputs: &[&str],
        source: &str,
        header: &str,
        row_contiguous: bool,
        atomic_outputs: bool,
    ) -> Result<Self> {
        let inputs: Vec<String> = inputs.iter().map(|s| s.to_string()).collect();
        let outputs: Vec<String> = outputs.iter().map(|s| s.to_string()).collect();
        let raw = shim::metal_kernel_new(
            name,
            &inputs,
            &outputs,
            source,
            header,
            row_contiguous,
            atomic_outputs,
        )?;
        Ok(Self {
            name: name.to_string(),
            inputs,
            outputs,
            source: source.to_string(),
            header: header.to_string(),
            row_contiguous,
            atomic_outputs,
            raw,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn inputs(&self) -> &[String] {
        &self.inputs
    }

    pub fn outputs(&self) -> &[String] {
        &self.outputs
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn header(&self) -> &str {
        &self.header
    }

    pub fn row_contiguous(&self) -> bool {
        self.row_contiguous
    }

    pub fn atomic_outputs(&self) -> bool {
        self.atomic_outputs
    }

    /// Builds the kernel's outputs (lazy, like any op).
    pub fn call(&self, c: &KernelCall) -> Result<Vec<Array>> {
        crate::tap::kernel(self, c, |c| self.build_untapped(c))
    }

    /// [`MetalKernel::call`] past an armed tap: the operator probe's own dispatches.
    pub fn build_untapped(&self, c: &KernelCall) -> Result<Vec<Array>> {
        ensure!(
            c.inputs.len() == self.inputs.len(),
            "{}: {} inputs for {}",
            self.name,
            c.inputs.len(),
            self.inputs.len()
        );
        ensure!(
            c.out_shapes.len() == self.outputs.len() && c.out_dtypes.len() == self.outputs.len(),
            "{}: {} out shapes and {} out dtypes for {} outputs",
            self.name,
            c.out_shapes.len(),
            c.out_dtypes.len(),
            self.outputs.len()
        );
        let mut a = shim::kernel_args_new();
        for x in c.inputs {
            shim::add_input(a.pin_mut(), x.as_ffi());
        }
        for (s, dt) in c.out_shapes.iter().zip(c.out_dtypes) {
            shim::add_output(a.pin_mut(), s, dt.to_ffi());
        }
        for (name, t) in c.template {
            match *t {
                TArg::Int(v) => shim::add_template_int(a.pin_mut(), name, v),
                TArg::Bool(v) => shim::add_template_bool(a.pin_mut(), name, v),
                TArg::Dtype(v) => shim::add_template_dtype(a.pin_mut(), name, v.to_ffi()),
            }
        }
        let [gx, gy, gz] = c.grid.map(i32::try_from);
        let [tx, ty, tz] = c.threadgroup.map(i32::try_from);
        shim::set_launch(a.pin_mut(), gx?, gy?, gz?, tx?, ty?, tz?);
        if let Some(v) = c.init_value {
            shim::set_init(a.pin_mut(), v);
        }
        let out = shim::metal_kernel_call(&self.raw, &a)?;
        let out = (0..shim::list_len(&out))
            .map(|i| Ok(Array::from_ffi(shim::list_get(&out, i)?)))
            .collect::<Result<Vec<_>>>()?;
        crate::pipelines::note(self, c, &out)?;
        Ok(out)
    }
}
