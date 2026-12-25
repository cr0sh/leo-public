// Header of the prefill's residual turn (project.metal, norm.metal). Only what is written as fma may be fused: the
// kernels these replace are built with contraction off.
#pragma clang fp contract(off)

// Before project.metal's loops over streams and accumulators: fully unrolled, so that no array is indexed at run time.
#define UNROLL _Pragma("clang loop unroll(full)")

// The scale of a row's RMS norm from each thread's sum of squares, 256 threads per row: the order of
// deepseek_v41_hc_pre_norm.
inline float rms_scale(float total, threadgroup float* sums, uint lane, uint simd, float width, float eps) {
    total = simd_sum(total);
    if (lane == 0) sums[simd] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        float sum = lane < 8 ? sums[lane] : 0.0f;
        sum = simd_sum(sum);
        if (lane == 0) sums[0] = rsqrt(sum / width + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sums[0];
}

// The fp8 round trip of the 32 values v of a SIMD group: v41_fp8_activation. Its two divisors are powers of two, so the
// products with their reciprocals are its quotients.
inline float fp8_round_trip(float v) {
    const float amax = max(simd_max(abs(v)), 1e-4f);
    const uint scale_bits = as_type<uint>(amax * (1.0f / 448.0f));
    const int scale_exponent = int((scale_bits >> 23) & 0xFFu) - 127 + int((scale_bits & 0x7FFFFFu) != 0u);
    const float scale = as_type<float>(uint(scale_exponent + 127) << 23);
    const float scaled = clamp(v * (1.0f / scale), -448.0f, 448.0f);
    const float a = abs(scaled);
    const int step_exponent = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_exponent + 127) << 23);
    const float per_step = as_type<float>(uint(127 - step_exponent) << 23);
    return sign(scaled) * min(rint(a * per_step) * step, 448.0f) * scale;
}
