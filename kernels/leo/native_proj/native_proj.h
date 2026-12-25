
// The product loop of the dense projections on the tensor unit (kernels/leo/native_proj): MXFP8 activation rows times
// MXFP8 weight rows, both read where they lie in memory. It follows decode_wide_mma.h, whose act_scale, round_e4m3 and
// e4m3_code the stores use.
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

namespace leo_native {

// Rows of an activation operand, always: rows past the call's N are code 0 at scale byte PAD_SCALE.
constant int ROWS = 32;
constant uchar PAD_SCALE = 127;
// The scale byte of a group with a non-finite value (e8m0's NaN).
constant uchar NAN_SCALE = 255;
// Outputs of a tile: one simdgroup, and one act_quant group of wo_a.
constant int NT = 32;

using scales = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
template <int KT, int R>
using operand = tensor<device metal_fp8_e4m3_format, extents<int, KT, R>, tensor_inline, scales>;

// KT values of R rows (stride `row` values) from column k of codes `v` with one scale byte per 32 values in `s`.
template <int KT, int R>
inline operand<KT, R> values(const device uchar* v, const device uchar* s, int k, int row) {
    return operand<KT, R>((device uchar*)v + k, extents<int, KT, R>(), array<int, 2>{1, row},
                          scales((device uchar*)s + k / 32));
}

// Part `ks` of the tile's K sums: columns ks K / KS .. of M activation rows (stride LDX) times NT weight rows (stride
// K), KT columns per step, from +0 by rising column, unrounded at red[(ks M + row) NT + output].
template <int K, int LDX, int M, int KT, int KS>
inline void product(const device uchar* x, const device uchar* xs, const device uchar* w, const device uchar* s, int ks,
                    threadgroup float* red) {
    using namespace mpp::tensor_ops;
    constexpr int KP = K / KS;
    static_assert(K % KS == 0 && KP % KT == 0 && KT % 32 == 0 && LDX % 32 == 0 && ROWS % M == 0, "whole tiles");
    constexpr auto desc =
        matmul2d_descriptor(M, NT, KT, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto c = op.template get_destination_cooperative_tensor<operand<KT, M>, operand<KT, NT>, float>();
#pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0.0f;
    for (int k = ks * KP; k < (ks + 1) * KP; k += KT) {
        auto a = values<KT, M>(x, xs, k, LDX);
        auto b = values<KT, NT>(w, s, k, K);
        op.run(a, b, c);
    }
#pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i)
        if (c.is_valid_element(i)) {
            const auto id = c.get_multidimensional_index(i);
            red[(ks * M + id[1]) * NT + id[0]] = c[i];
        }
}

// The parts of one output, after a barrier: +0, then part 0, 1, ...
template <int M, int KS>
inline float total(const threadgroup float* red, int row, int output) {
    float sum = 0.0f;
    for (int q = 0; q < KS; ++q) sum += red[(q * M + row) * NT + output];
    return sum;
}

inline bool non_finite(float v) { return (as_type<uint>(v) & 0x7F800000u) == 0x7F800000u; }

inline uchar scale_byte(float s) { return uchar(as_type<uint>(s) >> 23); }

}  // namespace leo_native
