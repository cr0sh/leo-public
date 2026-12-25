//! oMLX's native quant_matmul kernels of the prefill MoE (`omlx.custom_kernels.quant_matmul.fast`, compiled from its
//! csrc in leo-mlx-sys): the MXFP4 block-list gather matmuls (routes < 1024 on a NAX GPU) and `grouped_expert`
//! (1..=8 rows). Every function loads the embedded metallib once per process first.

use std::sync::OnceLock;

use anyhow::{Context, Result, anyhow};
use leo_mlx_sys::omlx_qmm as ffi;

use crate::Array;

/// FNV-1a 64 of the metallib: the name of its directory, so processes of other builds never share a file.
fn fnv1a(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325, |h, &x| {
        (h ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Writes the embedded metallib to `$TMPDIR/leo-omlx-qmm-<fnv>/omlx_quant_matmul_kernels.metallib` (MLX loads
/// metallibs from files) and loads it into MLX's library cache, once per process.
fn load() -> Result<()> {
    static LOADED: OnceLock<std::result::Result<(), String>> = OnceLock::new();
    LOADED
        .get_or_init(|| {
            let load = || -> Result<()> {
                let lib = ffi::QMM_METALLIB;
                let dir = std::env::temp_dir().join(format!("leo-omlx-qmm-{:016x}", fnv1a(lib)));
                let path = dir.join(ffi::METALLIB);
                if std::fs::read(&path).ok().as_deref() != Some(lib) {
                    std::fs::create_dir_all(&dir)?;
                    // write, then rename: a concurrent process never loads half a file
                    let tmp = dir.join(format!("{}.{}", ffi::METALLIB, std::process::id()));
                    std::fs::write(&tmp, lib)?;
                    std::fs::rename(&tmp, &path)?;
                }
                let d = dir
                    .to_str()
                    .ok_or_else(|| anyhow!("temp dir is not UTF-8"))?;
                ffi::ffi::qmm_load_metallib(d)
                    .with_context(|| format!("loading {}", path.display()))
            };
            load().map_err(|e| format!("{e:#}"))
        })
        .clone()
        .map_err(|e| anyhow!("oMLX quant_matmul metallib: {e}"))
}

/// `mxfp4_gather_qmm_blocks(x, weight, scales, block_meta, block_count, variant)`: x bf16 [routes, 1, K] (sorted by
/// expert) against MXFP4 experts weight u32 [E, N, K / 8], scales u8 [E, N, K / 32], over the block list of
/// `deepseek_v4_mxfp4_block_builder` -> bf16 [routes, 1, N].
pub fn mxfp4_gather_qmm_blocks(
    x: &Array,
    weight: &Array,
    scales: &Array,
    block_meta: &Array,
    block_count: &Array,
    variant: i32,
) -> Result<Array> {
    load()?;
    Ok(Array::from_ffi(ffi::ffi::qmm_mxfp4_gather_qmm_blocks(
        x.as_ffi(),
        weight.as_ffi(),
        scales.as_ffi(),
        block_meta.as_ffi(),
        block_count.as_ffi(),
        variant,
    )?))
}

/// `mxfp4_gather_qmm_pair_concat_blocks`: the same for two experts' matrices (gate, up) at once -> bf16
/// [routes, 1, 2 N], gate then up.
#[allow(clippy::too_many_arguments)]
pub fn mxfp4_gather_qmm_pair_concat_blocks(
    x: &Array,
    weight0: &Array,
    scales0: &Array,
    weight1: &Array,
    scales1: &Array,
    block_meta: &Array,
    block_count: &Array,
    variant: i32,
) -> Result<Array> {
    load()?;
    Ok(Array::from_ffi(
        ffi::ffi::qmm_mxfp4_gather_qmm_pair_concat_blocks(
            x.as_ffi(),
            weight0.as_ffi(),
            scales0.as_ffi(),
            weight1.as_ffi(),
            scales1.as_ffi(),
            block_meta.as_ffi(),
            block_count.as_ffi(),
            variant,
        )?,
    ))
}

/// `grouped_expert(gate, up, activation, down)`: the unevaluated gate/up `gather_qmm`s, the SwiGLU activation kernel
/// on them and the down `gather_qmm`, run as one primitive (the same kernels, one dispatch chain) -> down's value.
pub fn grouped_expert(gate: &Array, up: &Array, activation: &Array, down: &Array) -> Result<Array> {
    load()?;
    // the primitive hides its four operations from the graph of what it returns
    crate::pipelines::take(&[down])?;
    Ok(Array::from_ffi(ffi::ffi::qmm_grouped_expert(
        gate.as_ffi(),
        up.as_ffi(),
        activation.as_ffi(),
        down.as_ffi(),
    )?))
}
