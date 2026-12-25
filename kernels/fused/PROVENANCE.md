# Provenance of kernels/fused

The kernel texts here were generated once by an earlier internal tool, from the reference runtime Leo's references
were recorded with, and are now maintained here by hand; `kernels/manifest.json` and `kernels/manifest-dspark.json`
record each kernel (`"origin": "leo"`), its buffer names and the calls the census saw (docs/kernels.md says how to
keep them in step).

Most of them are derived from oMLX's kernel sources (https://github.com/jundot/omlx, v0.8.4, commit
bc55984ab090682c2ea90876f5e64afe5cfd67a4), Apache-2.0; `../omlx/LICENSE` is oMLX's licence. Apache-2.0 section 4(b):
these files were modified, as listed.

| files | derived from | changes |
|---|---|---|
| `fkp_*.metal`, `fkc_*.metal`, `dspark/fkp_*.metal` (window kernels) | the text MLX generates from oMLX's `v41_decode_gemv_fp8`, `v41_decode_gemv_fp8_nb`, `v41_decode_moe_down`, `v41_decode_mix_partial_b`, `v41_decode_hc_post` (their unmodified texts are in `../omlx/`, the manifests' `edit_of`) | renamed; the template baked in; the TpAllSum producer (store of this rank's partial as wire lines and the doorbell) or consumer (bounded spin on the peer's message, then the sum) fused into the kernel, with the window parameters at four extra buffers |
| `fold_*.metal` / `.h`, `dspark/tile_*.metal`, `dspark/verify_mix_final_parts.metal`, `headers/*.h` | oMLX's DeepSeek-V4.1 decode helper headers (MXFP8/MXFP4 dot products, rows kernels) | the helpers reused as they are, with `wide_mma` added after them in `headers/decode_wide_mma.h`; the kernel bodies are new: several oMLX decode steps folded into one dispatch (`fold_*`), wide-tile verify projections (`tile_*`), the R-row verify `mix_final` (its row count read from `y_all`'s shape since 2026-12-24, a template value `NR` in the reference runtime) |
| `fp4_act.metal` | - | written for the reference runtime (no oMLX text) |

A header that several kernels here have, byte for byte, is stored once in `headers/`; the manifests' `header` names the
file. A header only one kernel has stays next to its `.metal`. No file is shared with `../omlx/`: a text both trees
need has a copy in each.

| file | sha256 | kernels |
|---|---|---|
| `headers/decode_helpers.h` (the text of `../omlx/headers/decode_helpers.h`) | `5cc2936f54ab60db37dab9fb550ee772bd0c424327d1c742d26328cb61a5d540` | `leo_fold_ffn_gate`, `leo_verify_mix_final_parts` |
| `headers/decode_wide_mma.h` (`decode_helpers.h` followed by `wide_mma`) | `e79bbdbce009e2a706041af686e2d14db854c8b22c7aca48faa3fc406fb8f08d` | `leo_tile_pair`, `leo_tile_woa`, `leo_tile_wqb_rope` |
