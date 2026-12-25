# Provenance of kernels/leo/native_head

Leo's own kernels: the vocabulary head of batched verifies and drafts on the tensor unit
(`crates/leo-model/src/kernels/dspark_verify/native_head.rs`), outside the recorded census. The product uses Apple's Metal
Performance Primitives (`matmul2d`), which are part of the Metal toolchain and not in this tree.

| file | what |
|---|---|
| `native_head.h` | the tile and the product loop, shared by `sums.metal` and `parts.metal` |
| `pack.metal` | the normed rows as bf16 in whole tiles |
| `sums.metal` | the logits |
| `weights.metal` | the start-up scan of the weights |
| `parts.metal` | the unrounded parts, for the tests only |

The unit test `sources_are_qualified` of `native_head/tests.rs` pins `pack.metal`, `sums.metal`, the header and the tile.
docs/kernels.md, "The head on the tensor unit", has the exactness and says what to run before changing the pin.
