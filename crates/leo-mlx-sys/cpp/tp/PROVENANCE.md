# Origin of cpp/tp

Leo's own C++ and Metal for the RDMA transport, TpAllSum, the window (fused producer/consumer) kernels and the
Engram CPU-stream ops. They were first written for an earlier internal Python runtime on MLX (as an extension
module) and are now maintained here; `cpp/tp.cc` exposes them through the cxx bridge (`src/tp.rs`).

`engram.cpp` defines its primitives in an anonymous namespace, so `cpp/tp.cc` includes it (one translation unit).

Third-party text:

- `tpc.metal`'s block between `begin verbatim MLX v0.33.0 (kernels/fence.metal)` and its end marker is MLX's
  `mlx/backend/metal/kernels/fence.metal`, and `window_kernel.cpp` mirrors MLX v0.33.0's `CustomKernel::eval_gpu`.
  MLX (https://github.com/ml-explore/mlx) is MIT licensed, Copyright © 2023 Apple Inc.; the licence text is
  `../omlx/quant_matmul/MLX_LICENSE.txt`.
