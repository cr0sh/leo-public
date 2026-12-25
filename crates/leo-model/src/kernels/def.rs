//! Kernel files, buffer names and checked launches shared by the model stages.

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, TArg};
use leo_tp::{WindowCtx, WindowRole, window_kernel};

/// The path relative to `kernels/` and the embedded file text.
macro_rules! kernel_file {
    ($path:expr) => {
        (
            $path,
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../kernels/",
                $path
            )),
        )
    };
}
pub(crate) use kernel_file;

/// Buffer names in call order. A window kernel has a complete source and no header.
pub(crate) struct KernelDef {
    pub name: &'static str,
    pub inputs: &'static [&'static str],
    pub outputs: &'static [&'static str],
    pub source: (&'static str, &'static str),
    pub header: Option<(&'static str, &'static str)>,
}

impl KernelDef {
    pub(crate) fn build(&self) -> Result<MetalKernel> {
        MetalKernel::new(
            self.name,
            self.inputs,
            self.outputs,
            self.source.1,
            self.header.map_or("", |h| h.1),
            true,
            false,
        )
        .with_context(|| format!("build {}", self.name))
    }
}

/// One kernel call's setup: input and output (shape, dtype) in call order, template in recorded order, grid in
/// threads.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Spec {
    pub inputs: Vec<(Vec<i32>, Dtype)>,
    pub template: Vec<(&'static str, TArg)>,
    pub grid: [u32; 3],
    pub threadgroup: [u32; 3],
    pub outputs: Vec<(Vec<i32>, Dtype)>,
}

pub(crate) fn int_template(
    args: impl IntoIterator<Item = (&'static str, i32)>,
) -> Vec<(&'static str, TArg)> {
    args.into_iter().map(|(n, v)| (n, TArg::Int(v))).collect()
}

/// Fails unless `a` has `shape` and `dt`.
pub(crate) fn check_tensor(what: &str, a: &Array, shape: &[i32], dt: Dtype) -> Result<()> {
    ensure!(
        a.shape() == shape && a.dtype() == dt,
        "{what}: {:?} {:?}, expected {shape:?} {dt:?}",
        a.shape(),
        a.dtype()
    );
    Ok(())
}

impl Spec {
    fn check_inputs(&self, k: &MetalKernel, inputs: &[&Array]) -> Result<()> {
        ensure!(
            inputs.len() == self.inputs.len(),
            "{}: {} inputs, spec has {}",
            k.name(),
            inputs.len(),
            self.inputs.len()
        );
        for ((a, (shape, dt)), name) in inputs.iter().zip(&self.inputs).zip(k.inputs()) {
            check_tensor(name, a, shape, *dt)
                .with_context(|| format!("{} input {name}", k.name()))?;
        }
        Ok(())
    }

    pub(crate) fn call(&self, k: &MetalKernel, inputs: &[&Array]) -> Result<Vec<Array>> {
        self.check_inputs(k, inputs)?;
        with_call(
            inputs,
            &self.template,
            self.grid,
            self.threadgroup,
            &self.outputs,
            |c| k.call(c),
        )
    }

    /// [`Spec::call`] past an armed tap, for the operator probes.
    pub(crate) fn untapped(&self, k: &MetalKernel, inputs: &[&Array]) -> Result<Vec<Array>> {
        self.check_inputs(k, inputs)?;
        with_call(
            inputs,
            &self.template,
            self.grid,
            self.threadgroup,
            &self.outputs,
            |c| k.build_untapped(c),
        )
    }

    pub(crate) fn call_window(
        &self,
        k: &MetalKernel,
        inputs: &[&Array],
        w: &WindowCtx,
        role: WindowRole,
    ) -> Result<Vec<Array>> {
        self.check_inputs(k, inputs)?;
        with_call(
            inputs,
            &self.template,
            self.grid,
            self.threadgroup,
            &self.outputs,
            |c| window_kernel(k, c, w, role),
        )
    }
}

/// Assemble the borrowed MLX call after the stage has checked or materialized the inputs.
pub(crate) fn with_call(
    inputs: &[&Array],
    template: &[(&str, TArg)],
    grid: [u32; 3],
    threadgroup: [u32; 3],
    outputs: &[(Vec<i32>, Dtype)],
    f: impl FnOnce(&KernelCall) -> Result<Vec<Array>>,
) -> Result<Vec<Array>> {
    let shapes: Vec<&[i32]> = outputs.iter().map(|(s, _)| s.as_slice()).collect();
    let dtypes: Vec<Dtype> = outputs.iter().map(|&(_, dt)| dt).collect();
    f(&KernelCall {
        inputs,
        template,
        grid,
        threadgroup,
        out_shapes: &shapes,
        out_dtypes: &dtypes,
        init_value: None,
    })
}

/// One call's template, grid, threadgroup and outputs.
#[derive(Debug, PartialEq)]
pub(crate) struct Launch {
    pub template: Vec<(&'static str, TArg)>,
    pub grid: [u32; 3],
    pub threadgroup: [u32; 3],
    pub outputs: Vec<(Vec<i32>, Dtype)>,
}

impl Launch {
    pub(crate) fn call(&self, k: &MetalKernel, inputs: &[&Array]) -> Result<Vec<Array>> {
        with_call(
            inputs,
            &self.template,
            self.grid,
            self.threadgroup,
            &self.outputs,
            |c| k.call(c),
        )
    }
}
