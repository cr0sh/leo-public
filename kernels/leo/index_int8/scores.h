
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// This lane's part of one head's 32 x 32 dot products of 128 values, summed in A on the tensor unit: two halves of 16 rows
// of q (offsets a[half][i], and at for the head) against 32 rows of k (b[half][i]). Its tensors live only in here. The
// loads go through pointers: an index that is a sum of uints wraps, is formed anew for every load and halves the speed.
template <typename T, typename A>
inline void index_dots(
    const device T* q, thread const uint (&a)[2][2], const device T* k, thread const uint (&b)[2][2], int at,
    thread A (&dot)[2][16]
) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a0 = op.template get_left_input_cooperative_tensor<T, T, A>();
    auto ct_a1 = op.template get_left_input_cooperative_tensor<T, T, A>();
    auto ct_b = op.template get_right_input_cooperative_tensor<T, T, A>();
    auto c0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, A>();
    auto c1 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, A>();
    for (short e = 0; e < 16; ++e) {
        c0[e] = A(0);
        c1[e] = A(0);
    }
    const device T* qp[2][2];
    const device T* kp[2][2];
    for (short t = 0; t < 2; ++t) {
        for (short i = 0; i < 2; ++i) {
            qp[t][i] = q + ulong(a[t][i]) + at;
            kp[t][i] = k + ulong(b[t][i]);
        }
    }
    for (short kk = 0; kk < 128; kk += 16) {
        for (short i = 0; i < 2; ++i) {
            for (short j = 0; j < 4; ++j) {
                ct_a0[i * 4 + j] = qp[0][i][kk + j];
                ct_a1[i * 4 + j] = qp[1][i][kk + j];
                ct_b[i * 4 + j] = kp[0][i][kk + j];
                ct_b[8 + i * 4 + j] = kp[1][i][kk + j];
            }
        }
        op.run(ct_a0, ct_b, c0);
        op.run(ct_a1, ct_b, c1);
    }
    for (short e = 0; e < 16; ++e) {
        dot[0][e] = c0[e];
        dot[1][e] = c1[e];
    }
}
