// Operands of a tensor-unit product that reads the weights as they lie in memory: KT values of M activation rows (row
// stride lda values) and of NT weight rows (K values each). The primary template takes MXFP8 activations and weights,
// both with their e8m0 scales per 32 values.
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

using leo_scales = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;

template <int BITS, int KT, int M, int NT>
struct leo_operands {
    using EA = extents<int, KT, M>;
    using EB = extents<int, KT, NT>;
    using A = tensor<device metal_fp8_e4m3_format, EA, tensor_inline, leo_scales>;
    using B = tensor<device metal_fp8_e4m3_format, EB, tensor_inline, leo_scales>;
    static A a(const device uchar* x, const device uchar* s, int k, int lda) {
        return A((device uchar*)x + k, EA(), array<int, 2>{1, lda}, leo_scales((device uchar*)s + k / 32));
    }
    static B b(const device uchar* w, const device uchar* s, int k, int K) {
        return B((device uchar*)w + k, EB(), array<int, 2>{1, K}, leo_scales((device uchar*)s + k / 32));
    }
};

// bf16 weights and activations.
template <int KT, int M, int NT>
struct leo_operands<16, KT, M, NT> {
    using EA = extents<int, KT, M>;
    using EB = extents<int, KT, NT>;
    using A = tensor<device bfloat, EA, tensor_inline>;
    using B = tensor<device bfloat, EB, tensor_inline>;
    static A a(const device uchar* x, const device uchar*, int k, int lda) {
        return A((device bfloat*)x + k, EA(), array<int, 2>{1, lda});
    }
    static B b(const device uchar* w, const device uchar*, int k, int K) {
        return B((device bfloat*)w + k, EB(), array<int, 2>{1, K});
    }
};
