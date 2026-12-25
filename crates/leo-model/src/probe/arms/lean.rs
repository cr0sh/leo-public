//! The two-row verify's mixes without their hyper-connection coefficients: POST, the mixed row and its norm stay, the 24
//! mixing columns and the Sinkhorn threadgroups go. The coefficients come from the recording.

use std::cell::RefCell;
use std::thread::LocalKey;

use anyhow::{Result, ensure};
use leo_mlx::{Array, KernelCall, MetalKernel, TArg};

const PARTIAL: &str = "v41_decode_mix_partial_b";

/// Whether a call is part of the attention's mix (`Some(true)`) or the FFN's (`Some(false)`).
pub(super) fn attention(kernel: &str, template: &[(String, TArg)]) -> Option<bool> {
    match kernel {
        PARTIAL => Some(
            !template
                .iter()
                .any(|(n, t)| n == "POST" && *t == TArg::Bool(true)),
        ),
        "leo_verify_fold_pair" => Some(true),
        "leo_verify_fold_gate" => Some(false),
        _ => None,
    }
}

/// Whether the kernel is the partial sums and the mixed row, not the fold behind them.
pub(super) fn is_partial(kernel: &str) -> bool {
    kernel == PARTIAL
}

/// Which kernel runs the attention's fold.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Pair {
    /// Its own, without the Sinkhorn threadgroups.
    Own,
    /// The same, with two more inputs that it only waits for: the residual and its weights.
    Behind,
    /// One that makes the mixed rows and their norms from those two.
    Folded,
}

thread_local! {
    static PARTIALS: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static BEHIND: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static FOLDED: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
}

/// `k` with another source and `more` inputs behind its own, on `c`.
fn call_as(
    cache: &'static LocalKey<RefCell<Option<MetalKernel>>>,
    k: &MetalKernel,
    c: &KernelCall<'_>,
    name: &str,
    source: &str,
    more: &[&str],
) -> Result<Vec<Array>> {
    cache.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.is_none() {
            let inputs = k.inputs().iter().map(String::as_str);
            *cache = Some(MetalKernel::new(
                name,
                &inputs.chain(more.iter().copied()).collect::<Vec<_>>(),
                &k.outputs().iter().map(String::as_str).collect::<Vec<_>>(),
                source,
                k.header(),
                k.row_contiguous(),
                k.atomic_outputs(),
            )?);
        }
        cache.as_ref().expect("built").build_untapped(c)
    })
}

pub(super) fn call(
    k: &MetalKernel,
    c: &KernelCall<'_>,
    saved: &[Array],
    pair: Pair,
) -> Result<Vec<Array>> {
    if k.name() == PARTIAL {
        let source = include_str!("../../../../../kernels/leo/probe/lean/mix_partial.metal");
        return call_as(&PARTIALS, k, c, "probe_lean_mix_partial", source, &[]);
    }
    // The folds' last threadgroups, one per row, are the Sinkhorn's.
    let int = |name: &str| {
        c.template.iter().find_map(|(n, t)| match t {
            TArg::Int(v) if *n == name => u32::try_from(*v).ok(),
            _ => None,
        })
    };
    let (matrix, rows) = (int("MATRIX_TG"), int("NR"));
    let groups = c.grid[0] / c.threadgroup[0];
    ensure!(
        matrix.is_some() && matrix.zip(rows).map(|(m, r)| m + r) == Some(groups),
        "{}: {groups} threadgroups, not {matrix:?} + {rows:?}",
        k.name()
    );
    let c = KernelCall {
        grid: [matrix.unwrap_or(0) * c.threadgroup[0], 1, 1],
        ..*c
    };
    let more = ["res", "pre_in"];
    let mut out = match pair {
        Pair::Own => k.build_untapped(&c)?,
        Pair::Behind => call_as(&BEHIND, k, &c, "probe_lean_pair", k.source(), &more)?,
        Pair::Folded => {
            let source = include_str!("../../../../../kernels/leo/probe/lean/pair.metal");
            call_as(&FOLDED, k, &c, "probe_lean_pair_folded", source, &more)?
        }
    };
    out[0] = saved[0].clone();
    Ok(out)
}
