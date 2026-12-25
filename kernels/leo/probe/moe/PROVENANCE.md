# Rows MoE measurement controls

Leo sources, based on these files (SHA-256):

- `kernels/leo/moe_rows/up.metal` 5bf070e330db4f5b8d6d4b11af15b8cc2000fb5ea248a11a37b4345b480f3342
- `kernels/leo/moe_rows/down.metal` dca55f93e78d262bc5207b74fbf787de0ba1c6f315645562837bf870df2c0074
- `kernels/leo/moe_rows/moe_rows.h` 45a4a13ea959bc58d569bff567872d6173a862486b4eb31994d1e9f528a9d239
- `kernels/omlx/headers/decode_moe_fp4_fp8.h` 9d904032e1fec965bf52f052858c0950784bae369dfa8816f9d208a24c892526
  (oMLX v0.8.4, Apache-2.0; see ../../moe_rows/PROVENANCE.md and ../../../omlx/LICENSE).

Changes, by file:

- `select.metal`, `given.metal`: the up in two dispatches, one group per row that chooses the experts, and the rest given
  their indices and weights. Same output bytes.
- `up.metal`, `down.metal`: every read of a weight or scale buffer wraps inside its first 64 KiB. Other outputs.
- `loads_up.metal`, `loads_down.metal`: the same reads in the same order, folded into checksums instead of products.
  `loads_down` takes one group of input rows only.
- `control.h`: the 64 KiB window and the checksums.
