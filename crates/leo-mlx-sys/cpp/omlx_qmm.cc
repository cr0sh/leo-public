#include "leo-mlx-sys/cpp/omlx_qmm.h"

#include <string>

#include "leo-mlx-sys/cpp/omlx/quant_matmul/gather_qmm.h"
#include "leo-mlx-sys/cpp/omlx/quant_matmul/grouped_expert.h"
#include "mlx/backend/metal/device.h"

namespace leo {

namespace qm = omlx::quant_matmul;

// MLX's Device::get_library returns a cached library by name before it looks at the path, so loading
// "omlx_quant_matmul_kernels" from `dir` here makes gather_qmm.cpp's get_library(..., binary_dir()) find it.
void qmm_load_metallib(rust::Str dir) {
  mlx::core::metal::device(mlx::core::Device::gpu)
      .get_library("omlx_quant_matmul_kernels", std::string(dir.data(), dir.size()));
}

std::unique_ptr<array> qmm_mxfp4_gather_qmm_blocks(const array& x, const array& weight, const array& scales,
                                                   const array& block_meta, const array& block_count,
                                                   std::int32_t variant) {
  return std::make_unique<array>(qm::mxfp4_gather_qmm_blocks(x, weight, scales, block_meta, block_count, variant));
}

std::unique_ptr<array> qmm_mxfp4_gather_qmm_pair_concat_blocks(const array& x, const array& weight0,
                                                               const array& scales0, const array& weight1,
                                                               const array& scales1, const array& block_meta,
                                                               const array& block_count, std::int32_t variant) {
  return std::make_unique<array>(qm::mxfp4_gather_qmm_pair_concat_blocks(x, weight0, scales0, weight1, scales1,
                                                                         block_meta, block_count, variant));
}

std::unique_ptr<array> qmm_grouped_expert(const array& gate, const array& up, const array& activation,
                                          const array& down) {
  return std::make_unique<array>(qm::grouped_expert(gate, up, activation, down));
}

}  // namespace leo
