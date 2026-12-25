//! First-step weight traffic (or none) for the verify rows kernels. The real bindings and launch stay in place.

use std::{cell::RefCell, collections::HashMap};

use anyhow::Result;
use leo_mlx::{Array, KernelCall, MetalKernel, TArg};

const HELPERS: &str = r#"
template <class T>
inline void touch(const device T* p) {
    (void) *reinterpret_cast<const volatile device T*>(p);
}
template <uint Width, uint Q, uint Rows, class W, class S>
inline void first(const device W* w, const device S* s, uint row, uint lane) {
    constexpr uint Pack = Q == 4 ? 8 : 4;
    constexpr uint N = Q == 8 || Width % 512 == 0 ? 2 : 1;
    constexpr uint Pos = Pack * N;
    const uint k = lane * Pos;
    if (k >= Width) return;
    for (uint r = 0; r < Rows; ++r) {
        const size_t base = size_t(row + r) * Width;
        for (uint j = 0; j < N; ++j) touch(w + (base + k) / Pack + j);
        touch(s + (base + k) / 32);
    }
}
"#;

/// The first iteration of the production weight-address calculation, before math and epilogue.
fn reads(kernel: &str) -> Option<&'static str> {
    Some(match kernel {
        "v41_decode_mix_partial_b" => {
            r#"
            // One real float4 of the first MIX projection, at each lane's original column.
            uint t = thread_index_in_threadgroup;
            uint col = t / 16 * DIM + threadgroup_position_in_grid.x * 64 + (t % 16) * 4;
            for (uint j = 0; j < 4; ++j) touch(fn + col + j);
        "#
        }
        "v41_decode_gemv_fp8_nb_m8g32_m8g32" => {
            r#"
            uint row = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
            uint lane = thread_index_in_simdgroup;
            if (row < NA) first<K, 8, 4>(wa, sa, row, lane);
            else if (row < NA + NB_ROWS) first<K, 8, 4>(wb, sb, row - NA, lane);
        "#
        }
        "v41_decode_wqb_rope_nb_m8g32" => {
            r#"
            uint row = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
            if (row < N) first<K, 8, 4>(w, sc, row, thread_index_in_simdgroup);
        "#
        }
        "v41_decode_woa_nb" => {
            r#"
            uint row = threadgroup_position_in_grid.x * 32 + simdgroup_index_in_threadgroup * 4;
            first<K, 8, 4>(w, sc, row, thread_index_in_simdgroup);
        "#
        }
        "leo_moe_rows_up" => {
            r#"
            uint slot = threadgroup_position_in_grid.x;
            uint row = threadgroup_position_in_grid.y * 32 + simdgroup_index_in_threadgroup * 4;
            uint lane = thread_index_in_simdgroup;
            if (slot < NB * TOPK) {
                size_t expert = size_t(saved2[slot]);
                first<DIM, 4, 4>(w1 + expert * INTER * (DIM / 8), s1p + expert * INTER * (DIM / 32), row, lane);
                first<DIM, 4, 4>(w3 + expert * INTER * (DIM / 8), s3p + expert * INTER * (DIM / 32), row, lane);
            } else {
                first<DIM, 8, 4>(sw1, ss1, row, lane);
                first<DIM, 8, 4>(sw3, ss3, row, lane);
            }
        "#
        }
        "leo_moe_rows_down" => {
            r#"
            uint sg = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * 4;
            uint batch = threadgroup_position_in_grid.y * G;
            uint bh = min(uint(G), uint(NB) - batch);
            uint lane = thread_index_in_simdgroup;
            if (sg < bh * TOPK) {
                size_t expert = size_t(idx[batch * TOPK + sg]);
                first<INTER, 4, 4>(w2 + expert * DIM * (INTER / 8), s2p + expert * DIM * (INTER / 32), row, lane);
            } else if (sg >= G * TOPK) {
                first<INTER, 8, 2>(sw2, ss2, row + 2 * (sg - G * TOPK), lane);
            }
        "#
        }
        _ => return None,
    })
}

pub(super) fn supported(name: &str) -> bool {
    reads(name).is_some()
}

thread_local! {
    static KERNELS: RefCell<HashMap<(String, bool), MetalKernel>> = RefCell::new(HashMap::new());
}

/// Copy `saved` at the kernel's own launch, after each lane's first weight read when `touch`.
pub(super) fn call(
    k: &MetalKernel,
    c: &KernelCall<'_>,
    saved: &[Array],
    touch: bool,
) -> Result<Vec<Array>> {
    KERNELS.with(|cache| {
        let mut cache = cache.borrow_mut();
        let id = (k.name().to_owned(), touch);
        if !cache.contains_key(&id) {
            let extra = (0..saved.len())
                .map(|i| format!("saved{i}"))
                .collect::<Vec<_>>();
            let ins = k
                .inputs()
                .iter()
                .chain(&extra)
                .map(String::as_str)
                .collect::<Vec<_>>();
            let outs = k.outputs().iter().map(String::as_str).collect::<Vec<_>>();
            let reads = reads(k.name()).expect("supported skeleton kernel");
            let mut source = String::from(if touch { reads } else { "" });
            source.push_str(
                r#"
                uint3 p = thread_position_in_grid;
                uint3 g = threads_per_grid;
                uint tid = p.x + g.x * (p.y + g.y * p.z);
                uint step = g.x * g.y * g.z;
            "#,
            );
            for (i, dst) in outs.iter().enumerate() {
                source.push_str(&format!(
                    "for (uint j = tid; j < SAVE{i}; j += step) {dst}[j] = saved{i}[j];\n"
                ));
            }
            let copy = MetalKernel::new(
                &format!(
                    "probe_skeleton{}_{}",
                    if touch { "" } else { "0" },
                    k.name()
                ),
                &ins,
                &outs,
                &source,
                HELPERS,
                k.row_contiguous(),
                k.atomic_outputs(),
            )?;
            cache.insert(id.clone(), copy);
        }
        let names = (0..saved.len())
            .map(|i| format!("SAVE{i}"))
            .collect::<Vec<_>>();
        let mut tmpl = c.template.to_vec();
        for (name, shape) in names.iter().zip(c.out_shapes) {
            tmpl.push((name.as_str(), TArg::Int(shape.iter().product())));
        }
        let inputs = c.inputs.iter().copied().chain(saved).collect::<Vec<_>>();
        cache[&id].build_untapped(&KernelCall {
            inputs: &inputs,
            template: &tmpl,
            ..*c
        })
    })
}
