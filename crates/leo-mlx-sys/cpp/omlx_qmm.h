// oMLX's native quant_matmul kernels the prefill MoE uses (cpp/omlx/quant_matmul, verbatim), as cxx functions
// (src/omlx_qmm.rs): the mxfp4 block-list gather_qmm (pair concat for gate/up, single for down) and grouped_expert.
#pragma once

#include <cstdint>
#include <memory>

#include "leo-mlx-sys/cpp/shim.h"

namespace leo {

// Loads `dir`/omlx_quant_matmul_kernels.metallib into MLX's library cache under the name gather_qmm.cpp asks for.
void qmm_load_metallib(rust::Str dir);
std::unique_ptr<array> qmm_mxfp4_gather_qmm_blocks(const array& x, const array& weight, const array& scales,
                                                   const array& block_meta, const array& block_count,
                                                   std::int32_t variant);
std::unique_ptr<array> qmm_mxfp4_gather_qmm_pair_concat_blocks(const array& x, const array& weight0,
                                                               const array& scales0, const array& weight1,
                                                               const array& scales1, const array& block_meta,
                                                               const array& block_count, std::int32_t variant);
std::unique_ptr<array> qmm_grouped_expert(const array& gate, const array& up, const array& activation,
                                          const array& down);

}  // namespace leo
