// WindowKernel: a JIT Metal kernel (the text of an mx.fast.metal_kernel, edited)
// that also gets the tpc window, so a model kernel can produce or consume a TpAllSum message
// itself (fused sum: no extra dispatches).
#pragma once

#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "mlx/array.h"

namespace tpc {

enum WindowRole : int {
  ROLE_PRODUCE = 0,  // stores this rank's partial in the LL wire format; the last threadgroup rings TPC_I_POSTED
  ROLE_CONSUME = 1,  // spins on the receive slot of its producer's seq
};

// The source MLX's CustomKernel compiles in front of every metal_kernel (metal::utils(), not
// exported by libmlx): Python reads it from the wheel's libmlx.dylib and hands it over once.
void set_jit_prefix(const std::string& prefix);

// `source`: a complete kernel source as mx.fast.metal_kernel generates it (verbose=True), with the
// window parameters added at buffer(k) .. buffer(k + 3), k = inputs + outputs:
//   k     volatile coherent(system) device uint*  control words (window base)
//   k + 1 device atomic_uint*                      the same base, for atomics (stats, counter)
//   k + 2 volatile coherent(system) device uint4*  the send slot (produce) / receive slot (consume) of seq
//   k + 3 constant tpc_fk_params&
// Inputs are bound as MLX binds a metal_kernel's (no _shape / _strides / _ndim buffers: the caller
// checks the source uses none). Context mode (window = none): seq from the context (produce) or from
// the producer (consume: `producer` is the producer's first output); offsets from the context's layout.
// Unit mode (window given): that array is the window, seq / offsets / maxpolls as given.
std::vector<mlx::core::array> window_kernel(
    const std::string& name, const std::string& source, const std::vector<mlx::core::array>& inputs,
    const std::vector<std::vector<int>>& output_shapes, const std::vector<std::string>& output_dtypes,
    std::tuple<int, int, int> grid, std::tuple<int, int, int> threadgroup, int role,
    const std::optional<mlx::core::array>& window, const std::optional<mlx::core::array>& producer, uint32_t seq,
    uint64_t send_off, uint64_t recv_off, uint32_t maxpolls, uint32_t count_per_tg = 1, uint32_t messages = 1,
    uint32_t unit_stride = 0, uint32_t unit_slots = 1);
// count_per_tg (produce): leo_fk_produce calls per threadgroup (_DOWN: 1; gemv_fp8: 2, one per simdgroup; with
// several messages, the calls of all of them). messages: standard messages in the dispatch (seqs seq ... seq +
// messages - 1, the producer takes them all from the context; the verify rows). unit_stride / unit_slots: the ring
// geometry of unit mode (16 B lines between slots, slots), from the context's layout otherwise.

// A window kernel's function name, MLX's key for its library, and the text MLX compiles.
struct KernelText {
  std::string name, library, source;
};
// The text of the window kernel that computes `output`, still to run; none for another operation's output.
std::optional<KernelText> window_kernel_text(const mlx::core::array& output);

}  // namespace tpc
