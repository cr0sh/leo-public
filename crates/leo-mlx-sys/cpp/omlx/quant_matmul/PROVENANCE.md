# Provenance of cpp/omlx/quant_matmul

Verbatim copies from oMLX v0.8.4 (https://github.com/jundot/omlx, commit bc55984ab090682c2ea90876f5e64afe5cfd67a4;
the files are also byte-identical at its ancestor 0d0e8896b1914ddeafc16852bc60d95911c91c4f), Apache-2.0:
`omlx/custom_kernels/quant_matmul/csrc/{gather_qmm.cpp,gather_qmm.h,gather_qmm.metal,grouped_expert.cpp,grouped_expert.h,MLX_LICENSE.txt}`,
`omlx/custom_kernels/include/omlx/binary_dir.h` (as `include/omlx/binary_dir.h` here) and oMLX's `LICENSE`.
`MLX_LICENSE.txt` is MLX's MIT licence (Copyright © 2023 Apple Inc.), which oMLX ships for the MLX-derived parts of
these sources. Byte-identical: never edit them here; any change is its own commit saying why. `bindings.cpp` (oMLX's
nanobind module) is not copied: `cpp/omlx_qmm.cc` exposes the three functions the prefill MoE calls
(`mxfp4_gather_qmm_blocks`, `mxfp4_gather_qmm_pair_concat_blocks`, `grouped_expert`; docs/kernels-prefill.md, native
kernels) through the cxx bridge (`src/omlx_qmm.rs`). Only `gather_qmm.metal` of oMLX's `omlx_quant_matmul_kernels`
sources is built into the metallib (build.rs; oMLX's setup.py flags: MLX's mlx_build_metallib at deployment target
15.0): the other sources hold kernels this path does not call.

`tests/omlx_verbatim.rs` checks these sha256 sums (they equal the upstream files' at the commit above).

| file | sha256 |
|---|---|
| LICENSE | de69b4352c9952cd5f0f4b8cb4584782a07f02c9ba82aeb5d496aa2b7fe5457d |
| MLX_LICENSE.txt | ccfab7ccb2ea306f71531c8ca77bb55507606cd90768b1e32b8b52ab5b48cf01 |
| gather_qmm.cpp | d5a09d9d709e734ec7b345434dccb741f202913140e44ce31b8c1fa2b65d665d |
| gather_qmm.h | 5cc1a6ae7599e209a8acf8741c3eb2cac05373999ae86b96afe78525a154d918 |
| gather_qmm.metal | af621764a88d26001590ae2f5a498951d42a15b268a09d2fa7a2359e2f88584c |
| grouped_expert.cpp | c11a8dbbf4572a02b6fb074c1bc4793e7d9e850dd3ebeefb49d9081d059040ac |
| grouped_expert.h | 4bf467133bfa2f837f5bd5ac313aca6ef5efb4eb1909b07695b1313f80c8b1c0 |
| include/omlx/binary_dir.h | a0c2c70320fd94192eeae7864c7d3ec443988bde4718b0c3b9390d52aa225621 |
