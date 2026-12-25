# Relaunched weight kernels

Leo sources, based on these files (SHA-256):

- `up.metal`: `kernels/leo/moe_rows/up.metal` 5bf070e330db4f5b8d6d4b11af15b8cc2000fb5ea248a11a37b4345b480f3342
- `pair.metal`: `kernels/omlx/dspark/v41_decode_gemv_fp8_nb_m8g32_m8g32.metal`
  59432f4f236a4b228bdb9191d1fd5537a30307dd337fbc7403116365a1d9fa4e (oMLX v0.8.4, Apache-2.0; see
  ../../moe_rows/PROVENANCE.md and ../../../omlx/LICENSE).
- `qb.metal`: `kernels/omlx/dspark/v41_decode_wqb_rope_nb_m8g32.metal`
  2be776fbe0a2b057e127864b676aabefe7fcb83f113588b78c542e5523a003a1 (likewise).

All are built with the headers of the kernel they copy. Which lane reads which columns, the order a lane adds them in and
the sum over the lanes stay, so every output keeps its bytes. Changes:

- `up.metal`, `pair.metal`: a SIMD group takes `ROWS` (1 or 2) matrix rows instead of 4, with 4 / `ROWS` times the SIMD
  groups per threadgroup and the same threadgroups.
- `up.metal` leaves out the `R2_OQH` branch (the header sets it to 0, so production does not compile it either).
- `qb.metal`: a SIMD group takes `ROWS` matrix rows in each of `PASSES` loops over the columns, in threadgroups of any
  number of SIMD groups; the RoPE epilogue takes the lanes that `ROWS` rows need.
