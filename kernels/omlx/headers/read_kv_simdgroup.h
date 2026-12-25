
#include <metal_stdlib>
using namespace metal;
inline float rounded_fp4(uchar code) {
    const float table[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (code & 8 ? -1.0f : 1.0f) * table[code & 7];
}
inline float rounded_fp8(uchar code) {
    const uint a = code & 127, exponent = a >> 3, mantissa = a & 7;
    const float value = exponent == 0 ? float(mantissa) * 0x1p-9f
        : as_type<float>(((exponent + 120u) << 23) | (mantissa << 20));
    return code & 128 ? -value : value;
}
template <typename W, typename P>
inline float read_kv(W window, P pooled,
                     int row, int d, int dim, bool compressed, float pooled_scale, int window_exp, bool reuse) {
    if (compressed) {
        const size_t base = size_t(row) * (dim / 2 + dim / 16);
        const uchar code = (pooled[base + d / 2] >> ((d % 2) * 4)) & 15;
        return rounded_fp4(code) * (reuse ? pooled_scale : rounded_fp8(pooled[base + dim / 2 + d / 16]));
    }
    const size_t base = size_t(row) * (dim + dim / 32);
    return ldexp(rounded_fp8(window[base + d]), reuse ? window_exp : int(window[base + dim + d / 32]) - 127);
}

#include <metal_simdgroup_matrix>
