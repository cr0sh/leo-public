//! Weight kernels at another launch: fewer or more matrix rows per SIMD group and threadgroups of another size. The lanes'
//! columns and the order they add them in stay, so the outputs keep their bytes.

use std::{cell::RefCell, collections::HashMap};

use anyhow::Result;
use leo_mlx::{Array, KernelCall, MetalKernel, TArg};

/// Matrix rows per SIMD group of the production kernels.
const ROWS: u32 = 4;

/// A launch: every SIMD group takes `rows * passes` matrix rows, `rows` in one loop over the columns, and a threadgroup
/// has `wider` times production's threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Form {
    /// The arm in the block, and the operator alone.
    pub arm: &'static str,
    pub alone: &'static str,
    rows: u32,
    passes: u32,
    wider: u32,
}

const fn form(arm: &'static str, alone: &'static str, launch: [u32; 3]) -> Form {
    Form {
        arm,
        alone,
        rows: launch[0],
        passes: launch[1],
        wider: launch[2],
    }
}

const FEWER_ROWS: [Form; 2] = [
    form("relaunch-2", "iso-relaunch-2", [2, 1, 2]),
    form("relaunch-1", "iso-relaunch-1", [1, 1, 4]),
];

/// wq_b by heads of 512 rows: a threadgroup of 1,024 threads per head, with 16 rows per SIMD group in four of production's
/// loops. All 16 rows in one loop take 7.5 times as long as production (one Mac, synthetic weights, 2026-12-23).
const BY_HEAD: [Form; 1] = [form(
    "relaunch-32x1024-4x4",
    "iso-relaunch-32x1024-4x4",
    [4, 4, 16],
)];

/// The launches of a kernel besides production's.
pub(super) fn forms(kernel: &str) -> &'static [Form] {
    match kernel {
        "leo_moe_rows_up" | "v41_decode_gemv_fp8_nb_m8g32_m8g32" => &FEWER_ROWS,
        "v41_decode_wqb_rope_nb_m8g32" => &BY_HEAD,
        _ => &[],
    }
}

/// (source, header) of a kernel's relaunch.
fn text(kernel: &str) -> (&'static str, &'static str) {
    match kernel {
        "leo_moe_rows_up" => (
            include_str!("../../../../../kernels/leo/probe/relaunch/up.metal"),
            concat!(
                include_str!("../../../../../kernels/omlx/headers/decode_moe_fp4_fp8.h"),
                include_str!("../../../../../kernels/leo/moe_rows/moe_rows.h")
            ),
        ),
        "v41_decode_gemv_fp8_nb_m8g32_m8g32" => (
            include_str!("../../../../../kernels/leo/probe/relaunch/pair.metal"),
            include_str!("../../../../../kernels/omlx/headers/decode_ab_fp8.h"),
        ),
        "v41_decode_wqb_rope_nb_m8g32" => (
            include_str!("../../../../../kernels/leo/probe/relaunch/qb.metal"),
            include_str!("../../../../../kernels/omlx/headers/decode_w_fp8.h"),
        ),
        _ => unreachable!("{kernel} has no relaunch"),
    }
}

thread_local! {
    static KERNELS: RefCell<HashMap<String, MetalKernel>> = RefCell::new(HashMap::new());
}

pub(super) fn call(k: &MetalKernel, c: &KernelCall<'_>, at: Form) -> Result<Vec<Array>> {
    KERNELS.with(|cache| {
        let mut cache = cache.borrow_mut();
        if !cache.contains_key(k.name()) {
            let (source, header) = text(k.name());
            let kernel = MetalKernel::new(
                &format!("probe_relaunch_{}", k.name()),
                &k.inputs().iter().map(String::as_str).collect::<Vec<_>>(),
                &k.outputs().iter().map(String::as_str).collect::<Vec<_>>(),
                source,
                header,
                k.row_contiguous(),
                k.atomic_outputs(),
            )?;
            cache.insert(k.name().to_owned(), kernel);
        }
        let mut template = c.template.to_vec();
        template.push(("ROWS", TArg::Int(at.rows as i32)));
        template.push(("PASSES", TArg::Int(at.passes as i32)));
        let ([x, y, z], [tx, ty, tz]) = (c.grid, c.threadgroup);
        // As many SIMD groups as rows need, in whole threadgroups: rows past the end return at once.
        let threads = (x * ROWS).div_ceil(at.rows * at.passes);
        cache[k.name()].build_untapped(&KernelCall {
            template: &template,
            grid: [threads.next_multiple_of(tx * at.wider), y, z],
            threadgroup: [tx * at.wider, ty, tz],
            ..*c
        })
    })
}
