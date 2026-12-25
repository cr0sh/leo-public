// The vocabulary head of a batched verify or draft on the tensor unit (kernels/leo/native_head): bf16 rows times bf16 weight
// rows, both read where they lie in memory, with fp32 sums.
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

namespace leo_native_head {

// A tile: ROWS rows of the operand by OUTPUTS weight rows. KS simdgroups take the columns in turns of STEP: part q sums the
// columns whose number / STEP is q mod KS.
constant int ROWS = 32;
constant int OUTPUTS = 32;
constant int STEP = 64;
constant int KS = 4;
constant int THREADS = KS * 32;

// Part `ks` of the sums of the operand's rows x [ROWS, K] with the weight rows w [OUTPUTS, K], unrounded at
// red[(ks ROWS + row) OUTPUTS + output]. The tensor unit sums the products of one step from zero, and every such sum is
// added to the part's in fp32, by rising column from +0: added straight onto the part's sum, the products would each be
// rounded at its size. The barriers keep the simdgroups together, so that they share what they load.
template <int K>
inline void product(const device bfloat* x, const device bfloat* w, int ks, threadgroup float* red) {
    using namespace mpp::tensor_ops;
    static_assert(K % (KS * STEP) == 0, "whole steps");
    using operand = tensor<device bfloat, extents<int, STEP, ROWS>, tensor_inline>;
    using weights = tensor<device bfloat, extents<int, STEP, OUTPUTS>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(ROWS, OUTPUTS, STEP, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto part = op.template get_destination_cooperative_tensor<operand, weights, float>();
    auto step = op.template get_destination_cooperative_tensor<operand, weights, float>();
#pragma clang loop unroll(full)
    for (ushort e = 0; e < part.get_capacity(); ++e) part[e] = 0.0f;
    for (int i = 0; i < K / (KS * STEP); ++i) {
        const int k = (i * KS + ks) * STEP;
        auto a = operand((device bfloat*)x + k, extents<int, STEP, ROWS>(), array<int, 2>{1, K});
        auto b = weights((device bfloat*)w + k, extents<int, STEP, OUTPUTS>(), array<int, 2>{1, K});
        if (i % 4 == 0) threadgroup_barrier(mem_flags::mem_none);
        auto held = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        held.load(a);
        op.run(held, b, step);
#pragma clang loop unroll(full)
        for (ushort e = 0; e < part.get_capacity(); ++e) part[e] += step[e];
    }
#pragma clang loop unroll(full)
    for (ushort e = 0; e < part.get_capacity(); ++e)
        if (part.is_valid_element(e)) {
            const auto id = part.get_multidimensional_index(e);
            red[(ks * ROWS + id[1]) * OUTPUTS + id[0]] = part[e];
        }
}

// A threadgroup's tile: the tiles of the same weight rows are neighbours, so that they too share what they load.
struct tile {
    int row;     // its first row of the operand
    int output;  // its first weight row
    tile(uint group, int rows) {
        const int across = (rows + ROWS - 1) / ROWS;
        row = int(group) % across * ROWS;
        output = int(group) / across * OUTPUTS;
    }
};

}  // namespace leo_native_head

