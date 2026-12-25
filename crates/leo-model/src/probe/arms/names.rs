//! Names of operators that hold while the kernels change with the row count.

/// The operator that a call of `kernel` does under `role` (`tap::role`, else the stage). A product is named by its role
/// alone: it runs in chunks, or on another kernel, at other row counts.
pub(super) fn operator(role: &str, kernel: &str) -> String {
    const PRODUCTS: [&str; 13] = [
        "leo_tile_",
        "leo_native_sums",
        "leo_native_wqb_rope",
        "leo_native_woa",
        "mlx_quantized_matmul",
        "mlx_sdpa",
        "mlx_einsum",
        "sum_partial",
        "all_gather",
        "v41_decode_gemv_",
        "v41_decode_wqb_",
        "v41_decode_woa",
        "v41_mxfp8_gemv_",
    ];
    // MoE and attention kernels say what they do, whatever the band.
    const WORK: [(&str, &str); 31] = [
        ("leo_moe_grouped_plan", "moe plan"),
        ("leo_moe_grouped_shared_up", "shared up"),
        ("leo_moe_grouped_shared_down", "shared down"),
        ("leo_native_shared_up", "shared up"),
        ("leo_native_shared_down", "shared down"),
        ("leo_moe_grouped_up", "routed up"),
        ("leo_moe_grouped_down", "routed down"),
        ("leo_moe_grouped_combine", "moe combine"),
        // Slot by slot: the router's choice, the shared and the routed expert in one dispatch.
        ("leo_moe_rows_up", "moe up"),
        ("v41_decode_moe_up", "moe up"),
        ("leo_moe_rows_down", "moe down"),
        ("v41_decode_moe_down_routed", "routed down"),
        ("v41_decode_moe_down_shared", "shared down"),
        ("v41_decode_moe_gate", "gate"),
        ("v41_decode_hc_post", "hc_post"),
        ("v41_decode_attn_scores_bq", "attention scores"),
        ("leo_vmq_scores", "attention scores"),
        ("v41_decode_attn_pv_bq", "attention pv"),
        ("leo_vmq_pv", "attention pv"),
        ("v41_decode_o_merge_bq", "attention merge"),
        ("leo_native_merge", "attention merge"),
        ("leo_batch_window", "window"),
        ("leo_index_ragged_", "index scores"),
        ("deepseek_v41_packed_index", "index scores"),
        ("deepseek_v41_index_select", "index select"),
        ("deepseek_v41_tile_topk", "index candidates"),
        ("leo_draft_last", "final norm"),
        ("leo_native_head_pack", "head pack"),
        ("leo_native_head", ""),
        ("leo_head_rows", ""),
        ("v41_bf16_head_fp32_output", ""),
    ];
    // The layer that chooses the candidates selects twice: its keys, then the blocks.
    if role == "index candidates" && kernel.starts_with("deepseek_v41_index_select") {
        return "index candidates select".to_owned();
    }
    if let Some((_, work)) = WORK.iter().find(|(k, _)| kernel.starts_with(k)) {
        return if work.is_empty() {
            format!("{role} head")
                .trim_start()
                .replace("head head", "head")
        } else {
            (*work).to_owned()
        };
    }
    if !role.is_empty() && PRODUCTS.iter().any(|k| kernel.starts_with(k)) {
        return role.to_owned();
    }
    // Those that write the operands of the products on the tensor unit do the work of the kernels below its band.
    let kernel = match kernel {
        "leo_native_mix" => "leo_verify_mix_final_parts",
        "leo_native_mid" => "v41_decode_attn_mid_b",
        _ => kernel,
    };
    let kernel = ["v41_decode_", "v41_", "leo_", "deepseek_v41_", "mlx_"]
        .iter()
        .find_map(|p| kernel.strip_prefix(p))
        .unwrap_or(kernel);
    format!("{role} {kernel}").trim_start().to_owned()
}

/// An input's name without the stream it belongs to.
pub(super) fn input(name: &str) -> &str {
    name.trim_end_matches(|c: char| c.is_ascii_digit())
}

#[test]
fn operators_keep_their_name() {
    for kernel in [
        "leo_tile_wqb_rope",
        "mlx_quantized_matmul",
        "leo_native_wqb_rope",
    ] {
        assert_eq!(operator("wq_b", kernel), "wq_b");
    }
    for (role, kernels) in [
        ("attn mix", ["leo_native_mix", "leo_verify_mix_final_parts"]),
        ("attn mid", ["leo_native_mid", "v41_decode_attn_mid_b"]),
        ("attention", ["leo_native_merge", "v41_decode_o_merge_bq"]),
    ] {
        let [native, below] = kernels.map(|k| operator(role, k));
        assert_eq!(native, below);
    }
    assert_eq!(operator("wo_a", "leo_native_pack"), "wo_a native_pack");
    assert_eq!(operator("moe", "leo_native_shared_down"), "shared down");
    assert_eq!(operator("wq_b", "leo_rope_rows"), "wq_b rope_rows");
    assert_eq!(operator("moe", "leo_moe_grouped_up"), "routed up");
    assert_eq!(
        operator("moe", "leo_moe_grouped_shared_up_rows"),
        "shared up"
    );
    assert_eq!(
        operator("moe", "v41_decode_moe_up_nb_mma_m8g32_m8g32"),
        "moe up"
    );
    assert_eq!(operator("window", "leo_batch_window"), "window");
    assert_eq!(operator("head", "leo_head_rows"), "head");
    assert_eq!(operator("head", "leo_native_head"), "head");
    assert_eq!(operator("head", "leo_native_head_pack"), "head pack");
    assert_eq!(operator("markov", "leo_head_rows"), "markov head");
    assert_eq!(operator("", "leo_sample_max"), "sample_max");
    let select = "deepseek_v41_index_select";
    assert_eq!(operator("index select", select), "index select");
    assert_eq!(
        operator("index candidates", select),
        "index candidates select"
    );
    assert_eq!(operator("", "leo_draft_last"), "final norm");
}
