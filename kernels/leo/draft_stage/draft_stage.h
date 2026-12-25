// Shared parts of the draft stage kernels (kernels/leo/draft_stage/PROVENANCE.md). Every function keeps the rounding
// points and the summation order of the separate dispatches it stands for.

// MLX's row reduction of the squares of the W values at x (`row_reduce_looped`, reduce.cpp and
// kernels/reduction/reduce_row.h), run by a threadgroup of TG threads: thread `tid` adds values 4 tid .. 4 tid + 3 of
// each block of 4 TG in order, then simd_sum per simdgroup, then simd_sum over the simdgroups' sums (`part`). Only
// simdgroup 0 returns the sum when TG > 32. Each square is rounded before it is added, as MLX's separate multiply does.
template <int W, int TG, typename X>
inline float mlx_sum_of_squares(X x, uint tid, uint sg, uint lane, threadgroup float* part) {
    #pragma clang fp contract(off)
    static_assert(W % 4 == 0 && TG % 32 == 0, "whole reads and simdgroups");
    float total = 0.0f;
    for (uint i = tid * 4; i < uint(W); i += TG * 4) {
        for (uint j = 0; j < 4; ++j) {
            const float v = float(x[i + j]);
            const float square = v * v;
            total = square + total;
        }
    }
    total = simd_sum(total);
    if (TG > 32) {
        if (lane == 0) part[sg] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        total = simd_sum(tid < uint(TG / 32) ? part[tid] : 0.0f);
    }
    return total;
}

// rsqrt(mean + eps) with MLX's mean: the sum times the rounded 1 / W.
inline float mlx_inverse_rms(float sum, float inverse_width, float eps) {
    #pragma clang fp contract(off)
    const float mean = sum * inverse_width;
    return metal::precise::rsqrt(mean + eps);
}

// One value of the norm: ((x * inverse) * weight) in bf16.
inline float norm_value(float x, float inverse, float weight) {
    #pragma clang fp contract(off)
    const float scaled = x * inverse;
    return float(bfloat16_t(scaled * weight));
}

// RoPE of the pair (v[0], v[1]), rounded to bf16: v41_rope_activation's expression, contraction as there.
inline void rope_pair(thread float* v, float cs, float sn) {
    const float a = v[0], b = v[1];
    v[0] = float(bfloat16_t(a * cs - b * sn));
    v[1] = float(bfloat16_t(a * sn + b * cs));
}

// v41_fp8_activation's scale of a group whose largest magnitude is amax.
inline float fp8_scale(float amax) {
    const uint bits = as_type<uint>(max(amax, 1e-4f) * (1.0f / 448.0f));
    const int e = int((bits >> 23) & 0xFFu) - 127 + int((bits & 0x7FFFFFu) != 0u);
    return as_type<float>(uint(e + 127) << 23);
}

// v41_fp8_activation's value (it keeps the sign of a zero).
inline bfloat16_t fp8_value(float v, float scale) {
    const float scaled = clamp(v / scale, -448.0f, 448.0f);
    const float a = abs(scaled);
    const int step_e = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_e + 127) << 23);
    return bfloat16_t(sign(scaled) * min(rint(a / step) * step, 448.0f) * scale);
}

// The largest magnitude of a group of 32 values that adjacent lanes hold, N values each.
template <int N>
inline float group_amax(thread const float* v) {
    float amax = 0.0f;
    for (int j = 0; j < N; ++j) amax = max(amax, abs(v[j]));
    for (uint off = 1; off < uint(32 / N); off <<= 1) amax = max(amax, simd_shuffle_xor(amax, off));
    return amax;
}

// act_quant(rope(norm(x, w))) of one key row x bf16 [D], by a simdgroup, written to out: the last RD values rotated at
// cosv / sinv [RD / 2]. MLX reduces up to 512 values on one simdgroup.
template <int D, int RD, typename X, typename W, typename C, typename Y>
inline void key_row(X x, W w, C cosv, C sinv, float eps, uint lane, Y out) {
    static_assert(D <= 512 && D % 128 == 0, "one simdgroup, 4 values per lane and step");
    const float sum = mlx_sum_of_squares<D, 32>(x, lane, 0, lane, (threadgroup float*)nullptr);
    const float inverse = mlx_inverse_rms(sum, 1.0f / float(D), eps);
    for (uint i = lane * 4; i < uint(D); i += 128) {
        float v[4];
        for (uint j = 0; j < 4; ++j) v[j] = norm_value(float(x[i + j]), inverse, float(w[i + j]));
        if (i >= uint(D - RD)) {
            const uint p = (i - (D - RD)) / 2;
            rope_pair(v, cosv[p], sinv[p]);
            rope_pair(v + 2, cosv[p + 1], sinv[p + 1]);
        }
        const float scale = fp8_scale(group_amax<4>(v));
        for (uint j = 0; j < 4; ++j) out[i + j] = fp8_value(v[j], scale);
    }
}
