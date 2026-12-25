// Shared parts of the source layers' kernels (kernels/leo/verify_source/PROVENANCE.md), after
// kernels/leo/draft_stage/draft_stage.h: MLX's sum of squares, inverse RMS and norm value, and the census rotation.
// Every function keeps the rounding points and the summation order of the separate dispatches it stands for.

// x @ w.T of one weight row w [K] for the NB rows x [last + 1, K] (rows past `last` repeat it), each as MLX's one-row
// GEMV sums it (gemv.h, GEMVKernel with SN = 32 and TN = 4): a lane adds values 4 lane .. 4 lane + 3 of each 128 in
// order, then the halving shuffles. Contraction stays on, as there. Lane 0 has the sums. A bf16 weight has the value of
// its f32 copy, so the sums are those on either.
template <int K, int NB, typename W, typename X>
inline void mlx_gemv_row(W w, X x, uint last, uint lane, thread float* acc) {
    static_assert(K % 128 == 0, "whole steps of a simdgroup");
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;
    for (uint k = lane * 4; k < uint(K); k += 128) {
        float wv[4];
        for (uint j = 0; j < 4; ++j) wv[j] = float(w[k + j]);
        for (int b = 0; b < NB; ++b) {
            const X xb = x + size_t(min(uint(b), last)) * K + k;
            for (uint j = 0; j < 4; ++j) acc[b] += wv[j] * float(xb[j]);
        }
    }
    for (int b = 0; b < NB; ++b)
        for (ushort n = 16; n >= 1; n >>= 1) acc[b] += simd_shuffle_down(acc[b], n);
}

// One value of the pool of a group of two rows, values v0 and v1 with gates g0 and g1: sum(v * softmax(g)) as MLX's
// separate steps, each rounded on its own: the maximum (row 1 against row 0), subtract, exp, their sum, two divisions,
// two products and their sum. col_reduce_small starts each row's total from 0 and adds row 1's to row 0's, so -0 and -0
// give +0.
inline float pool_pair(float v0, float v1, float g0, float g1) {
    #pragma clang fp contract(off)
    const float m = isnan(g0) || isnan(g1) ? NAN : (g1 > g0 ? g1 : g0);
    const float e0 = metal::precise::exp(g0 - m);
    const float e1 = metal::precise::exp(g1 - m);
    const float s = (e1 + 0.0f) + (e0 + 0.0f);
    const float w0 = e0 / s, w1 = e1 / s;
    const float p0 = v0 * w0, p1 = v1 * w1;
    return (p1 + 0.0f) + (p0 + 0.0f);
}

// v41_pack_kv_exact's 4-bit scale of a group with the largest magnitude `amax` (floored here), and its byte: e4m3 of
// amax / 6 (E4S), or the power of two at or above amax * (1 / 6) (e8m0).
template <bool E4S>
inline float fp4_scale(float amax, thread uchar& byte) {
    if (E4S) {
        const float b = min(max(amax, as_type<float>(0x3C400000u)) / 6.0f, 448.0f);  // the floor: 6 * 2^-9
        const int e = max(int((as_type<uint>(b) >> 23) & 255u) - 127 - 3, -9);
        const float step = as_type<float>(uint(e + 127) << 23);
        const float scale = min(rint(b / step) * step, 448.0f);
        const uint bits = as_type<uint>(scale), x = (bits >> 23) & 255u;
        byte = x <= 120u ? uchar(int(rint(scale * 512.0f))) : uchar(((x - 120u) << 3) | ((bits >> 20) & 7u));
        return scale;
    }
    const uint bits = as_type<uint>(max(amax, as_type<float>(0x01C00000u)) * (1.0f / 6.0f));  // the floor: 6 * 2^-126
    const int e = int((bits >> 23) & 255u) - 127 + int((bits & 0x7FFFFFu) != 0u);
    byte = uchar(e + 127);
    return as_type<float>(uint(e + 127) << 23);
}

// v41_pack_kv_exact's 4-bit code of a value over its scale.
inline uchar fp4_code(float r) {
    const float scaled = clamp(r, -6.0f, 6.0f), a = abs(scaled);
    const uchar code = uchar(a > 0.25f) + uchar(a >= 0.75f) + uchar(a > 1.25f) + uchar(a >= 1.75f) + uchar(a > 2.5f)
                     + uchar(a >= 3.5f) + uchar(a > 5.0f);
    return code | (uchar(scaled < 0.0f) << 3);
}

// norm(x, w) of one row x bf16 [D], written to `latent` unless that is null, then RoPE of its last RD values, then the
// 4-bit row of v41_pack_kv_exact in groups of G: D / 2 code bytes and D / G scale bytes. Run by one simdgroup, as MLX
// reduces a row of up to 512 values.
template <int D, int RD, int G, bool E4S, typename X, typename W, typename C>
inline void norm_rope_pack(
    X x, W w, C cosv, C sinv, float eps, uint lane, device bfloat16_t* latent, device uchar* out) {
    static_assert(D <= 512 && D % 128 == 0 && (G == 16 || G == 32), "one simdgroup, 4 values per lane and step");
    const float sum = mlx_sum_of_squares<D, 32>(x, lane, 0, lane, (threadgroup float*)nullptr);
    const float inverse = mlx_inverse_rms(sum, 1.0f / float(D), eps);
    for (uint i = lane * 4; i < uint(D); i += 128) {
        float v[4];
        for (uint j = 0; j < 4; ++j) v[j] = norm_value(float(x[i + j]), inverse, float(w[i + j]));
        if (latent)
            for (uint j = 0; j < 4; ++j) latent[i + j] = bfloat16_t(v[j]);
        if (i >= uint(D - RD)) {
            const uint p = (i - (D - RD)) / 2;
            rope_pair(v, cosv[p], sinv[p]);
            rope_pair(v + 2, cosv[p + 1], sinv[p + 1]);
        }
        float amax = max(max(abs(v[0]), abs(v[1])), max(abs(v[2]), abs(v[3])));
        for (uint off = 1; off < uint(G / 4); off <<= 1) amax = max(amax, simd_shuffle_xor(amax, off));
        uchar byte;
        const float scale = fp4_scale<E4S>(amax, byte);
        for (uint j = 0; j < 4; j += 2)
            out[(i + j) / 2] = fp4_code(v[j] / scale) | uchar(fp4_code(v[j + 1] / scale) << 4);
        if (i % G == 0) out[D / 2 + i / G] = byte;
    }
}
