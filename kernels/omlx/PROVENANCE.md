# Provenance of kernels/omlx

oMLX's Metal kernel texts (https://github.com/jundot/omlx, v0.8.4, commit bc55984ab090682c2ea90876f5e64afe5cfd67a4),
Apache-2.0; `LICENSE` is oMLX's licence, verbatim. oMLX defines these kernels as Python string constants passed to
`mx.fast.metal_kernel`; each `.metal` file holds a kernel's `source` and its `.h` the kernel's `header`, extracted
unmodified as the kernel was built (templates are given per call, not substituted). The manifests
(`kernels/manifest*.json`, `"origin": "omlx"`) name each kernel's defining file and line in `defined_at`
(`omlx:<path>:<line>`, relative to the `omlx/` package) and its `sha256` over the recorded kernel specification. The
defining files are unmodified upstream files at that commit. Never edit these texts here; any change is its own
commit saying why.

A header that several of these kernels have, byte for byte, is stored once in `headers/`, unmodified; the manifests'
`header` names the file. A header only one kernel has stays next to its `.metal`. The file names in `headers/` are
Leo's. The table lists each shared header, the upstream files that define the kernels built with it (relative to the
`omlx/` package, with the lines of the manifests' `defined_at`) and those kernels.

| file | sha256 | defining files of its kernels | kernels |
|---|---|---|---|
| `headers/decode_ab_fp8.h` | `5d6537fbfcb17988401741cad5e86180e26b22ab4cf5803036e268557ca37a7d` | `patches/deepseek_v41/decode_layer.py` (:702) | `v41_decode_gemv_fp8_m8g32_m8g32`, `v41_decode_gemv_fp8_nb_m8g32_m8g32` |
| `headers/decode_helpers.h` | `5cc2936f54ab60db37dab9fb550ee772bd0c424327d1c742d26328cb61a5d540` | `patches/deepseek_v41/decode_layer.py` (:702) | `v41_decode_hc_post`, `v41_decode_hc_post_b`, `v41_decode_mix_final_b`, `v41_decode_mix_partial_b`, `v41_decode_o_merge_bq`, `v41_decode_woa`, `v41_decode_woa_nb` |
| `headers/decode_kv.h` | `653befb68bf950e28acfe646343d47f8596545f60ed54b2aa3ef51b03ffe7a82` | `patches/deepseek_v41/decode_layer.py` (:702) | `v41_decode_attn_mid`, `v41_decode_attn_mid_b`, `v41_decode_attn_pv_bq`, `v41_decode_attn_scores`, `v41_decode_attn_scores_bq` |
| `headers/decode_moe_fp4_fp8.h` | `9d904032e1fec965bf52f052858c0950784bae369dfa8816f9d208a24c892526` | `patches/deepseek_v41/decode_moe.py` (:1086, :1089, :1092, :1096, :1099, :1157) | `v41_decode_moe_down`, `v41_decode_moe_down_routed_nb`, `v41_decode_moe_down_shared_nb`, `v41_decode_moe_down_shared_nb_mma`, `v41_decode_moe_up_nb`, `v41_decode_moe_up_nb_mma` (each with the suffix `_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32`) |
| `headers/decode_w_fp8.h` | `de8f45b2b496b991795eebaddb901d1f44e018db08067f72a6f1cef20f10b1f7` | `patches/deepseek_v41/decode_layer.py` (:702) | `v41_decode_wqb_rope_m8g32`, `v41_decode_wqb_rope_nb_m8g32` |
| `headers/fp4_fp8_decode.h` | `d8df842decccedd898676dd833e5387e3140effc4d3bd8ca9e771862f0f244ca` | `patches/deepseek_v41/kernels.py` (:363, :448, :687, :759) | `deepseek_v41_packed_index_mma`, `deepseek_v41_sorted_topk_merge`, `deepseek_v41_tile_topk`, `deepseek_v41_unpack_index_keys` |
| `headers/fp8_qdot.h` | `9d2cc9351d82f6f5d58a0673e8801b504b8244af732d9e45ace15505d6c96dde` | `patches/deepseek_v41/gemv.py` (:159) | `v41_mxfp8_gemv_each_row`, `v41_mxfp8_gemv_one_row`, `v41_mxfp8_gemv_rows` |
| `headers/mpp_tensor_ops.h` | `de26ebc9e90ed2ec207e3da812d68651305ba32aaa095cf1cef0124469e5b648` | `patches/deepseek_v4/sparse_attention_nax.py` (:368), `patches/glm_moe_dsa/indexer_nax.py` (:188) | `omlx_dsv4_sparse_attention_nax`, `omlx_glm_dsa_indexer_scores_nax` |
| `headers/no_contract.h` | `f9bcd26518172218fe76a8e7db9808813a8367835c420affec5aa01242587dc1` | `patches/deepseek_v41/hyper_connection.py` (:125, :184) | `deepseek_v41_hc_post`, `deepseek_v41_hc_pre_norm` |
| `headers/no_contract_no_reassociate.h` | `b123bba51f9effd85f4dba1f2abb192c816446ec4655564e9f2adabc0990b0a3` | `patches/deepseek_v41/hyper_connection.py` (:64) | `deepseek_v41_sinkhorn`, `deepseek_v41_sinkhorn_lanes` |
| `headers/read_kv.h` | `7efac14556d71142964c0c42dbb4bf6275405d817f75cf5d18789b0a6ca7b2ef` | `patches/deepseek_v41/fused_attention.py` (:183), `patches/deepseek_v41/packed_attention.py` (:234, :307) | `deepseek_v41_decode_gather_f32`, `deepseek_v41_decode_rows_f32`, `deepseek_v41_online_fused`, `deepseek_v41_online_merge`, `deepseek_v41_unpack_kv_rows` |
| `headers/read_kv_simdgroup.h` | `012458f595a0ed20cb136c92ba5eb49c726b1e7433f30964f965f3d51c78b35c` | `patches/deepseek_v41/fused_attention.py` (:183) | `deepseek_v41_fused_attention`, `deepseek_v41_fused_attention_gathered` |
| `headers/score_key.h` | `ab9f4b433b99610128f0b14b655d95a928aff6e73c75b274caf5984ae4b9f954` | `patches/deepseek_v41/kernels.py` (:1038, :1150) | `deepseek_v41_index_select`, `deepseek_v41_radix_topk` |
