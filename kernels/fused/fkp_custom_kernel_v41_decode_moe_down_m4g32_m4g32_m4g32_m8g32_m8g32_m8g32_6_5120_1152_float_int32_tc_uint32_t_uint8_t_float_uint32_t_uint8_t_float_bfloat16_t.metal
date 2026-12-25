#define R1_WPR(K_) ((K_) / 8)
#define R1_SPR(K_) ((K_) / 32)
#define R1_ROWS(K_, R_, w_, s_, b_, r0_, x_, l_, acc_) fp4_rows<K_, R_>(w_, s_, r0_, x_, l_, acc_)
#define R1_ROWS_NB(K_, R_, NB_, w_, s_, b_, r0_, x_, xs_, l_, acc_) static_assert(false, "no MXFP4 multi-vector rows")
#define R1_MMA8(K_, KS_, NB_, w_, s_, b_, r0_, x_, xs_, l_, ks_, red_, tile_) static_assert(false, "no MXFP4 matrix rows")
#define R1_MMA16(K_, KS_, NB_, w_, s_, b_, r0_, x_, xs_, l_, ks_, red_, t0_, t1_) static_assert(false, "no MXFP4 matrix rows")
#define R1_OQH 0
#define R3_WPR(K_) ((K_) / 8)
#define R3_SPR(K_) ((K_) / 32)
#define R3_ROWS(K_, R_, w_, s_, b_, r0_, x_, l_, acc_) fp4_rows<K_, R_>(w_, s_, r0_, x_, l_, acc_)
#define R3_ROWS_NB(K_, R_, NB_, w_, s_, b_, r0_, x_, xs_, l_, acc_) static_assert(false, "no MXFP4 multi-vector rows")
#define R3_MMA8(K_, KS_, NB_, w_, s_, b_, r0_, x_, xs_, l_, ks_, red_, tile_) static_assert(false, "no MXFP4 matrix rows")
#define R3_MMA16(K_, KS_, NB_, w_, s_, b_, r0_, x_, xs_, l_, ks_, red_, t0_, t1_) static_assert(false, "no MXFP4 matrix rows")
#define R3_OQH 0
#define R2_WPR(K_) ((K_) / 8)
#define R2_SPR(K_) ((K_) / 32)
#define R2_ROWS(K_, R_, w_, s_, b_, r0_, x_, l_, acc_) fp4_rows<K_, R_>(w_, s_, r0_, x_, l_, acc_)
#define R2_ROWS_NB(K_, R_, NB_, w_, s_, b_, r0_, x_, xs_, l_, acc_) static_assert(false, "no MXFP4 multi-vector rows")
#define R2_MMA8(K_, KS_, NB_, w_, s_, b_, r0_, x_, xs_, l_, ks_, red_, tile_) static_assert(false, "no MXFP4 matrix rows")
#define R2_MMA16(K_, KS_, NB_, w_, s_, b_, r0_, x_, xs_, l_, ks_, red_, t0_, t1_) static_assert(false, "no MXFP4 matrix rows")
#define R2_OQH 0
#define S1_WPR(K_) ((K_) / 4)
#define S1_SPR(K_) ((K_) / 32)
#define S1_ROWS(K_, R_, w_, s_, b_, r0_, x_, l_, acc_) fp8_rows<K_, R_>(w_, s_, r0_, x_, l_, acc_)
#define S1_ROWS_NB(K_, R_, NB_, w_, s_, b_, r0_, x_, xs_, l_, acc_) fp8_rows_nb<K_, R_, NB_>(w_, s_, r0_, x_, xs_, l_, acc_)
#define S1_MMA8(K_, KS_, NB_, w_, s_, b_, r0_, x_, xs_, l_, ks_, red_, tile_) fp8_mma8<K_, KS_, NB_>(w_, s_, r0_, x_, xs_, l_, ks_, red_, tile_)
#define S1_MMA16(K_, KS_, NB_, w_, s_, b_, r0_, x_, xs_, l_, ks_, red_, t0_, t1_) fp8_mma16<K_, KS_, NB_>(w_, s_, r0_, x_, xs_, l_, ks_, red_, t0_, t1_)
#define S1_OQH 0
#define S3_WPR(K_) ((K_) / 4)
#define S3_SPR(K_) ((K_) / 32)
#define S3_ROWS(K_, R_, w_, s_, b_, r0_, x_, l_, acc_) fp8_rows<K_, R_>(w_, s_, r0_, x_, l_, acc_)
#define S3_ROWS_NB(K_, R_, NB_, w_, s_, b_, r0_, x_, xs_, l_, acc_) fp8_rows_nb<K_, R_, NB_>(w_, s_, r0_, x_, xs_, l_, acc_)
#define S3_MMA8(K_, KS_, NB_, w_, s_, b_, r0_, x_, xs_, l_, ks_, red_, tile_) fp8_mma8<K_, KS_, NB_>(w_, s_, r0_, x_, xs_, l_, ks_, red_, tile_)
#define S3_MMA16(K_, KS_, NB_, w_, s_, b_, r0_, x_, xs_, l_, ks_, red_, t0_, t1_) fp8_mma16<K_, KS_, NB_>(w_, s_, r0_, x_, xs_, l_, ks_, red_, t0_, t1_)
#define S3_OQH 0
#define S2_WPR(K_) ((K_) / 4)
#define S2_SPR(K_) ((K_) / 32)
#define S2_ROWS(K_, R_, w_, s_, b_, r0_, x_, l_, acc_) fp8_rows<K_, R_>(w_, s_, r0_, x_, l_, acc_)
#define S2_ROWS_NB(K_, R_, NB_, w_, s_, b_, r0_, x_, xs_, l_, acc_) fp8_rows_nb<K_, R_, NB_>(w_, s_, r0_, x_, xs_, l_, acc_)
#define S2_MMA8(K_, KS_, NB_, w_, s_, b_, r0_, x_, xs_, l_, ks_, red_, tile_) fp8_mma8<K_, KS_, NB_>(w_, s_, r0_, x_, xs_, l_, ks_, red_, tile_)
#define S2_MMA16(K_, KS_, NB_, w_, s_, b_, r0_, x_, xs_, l_, ks_, red_, t0_, t1_) fp8_mma16<K_, KS_, NB_>(w_, s_, r0_, x_, xs_, l_, ks_, red_, t0_, t1_)
#define S2_OQH 0
#define R1_X xq
#define R2_H hq

#include <metal_simdgroup_matrix>
constant float FP4_VALUES[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                 -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
inline float e8m0(uchar s) { return s == 0 ? 0x1p-127f : as_type<float>(uint(s) << 23); }
inline float e4m3(uint code) {
    const uint a = code & 127u, e = a >> 3, m = a & 7u;
    const float v = e == 0 ? float(m) * 0x1p-9f : as_type<float>(((e + 120u) << 23) | (m << 20));
    return (code & 128u) ? -v : v;
}
// act_quant scale for an amax already floored at 1e-4 (kernel.py fast_round_scale).
inline float act_scale(float amax) {
    const uint b = as_type<uint>(amax * (1.0f / 448.0f));
    const int e = int((b >> 23) & 0xFFu) - 127 + int((b & 0x7FFFFFu) != 0u);
    return as_type<float>(uint(e + 127) << 23);
}
// E4M3FN round-to-nearest-even of a value already clamped to [-448, 448].
inline float round_e4m3(float v) {
    const float a = abs(v);
    const int step_e = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_e + 127) << 23);
    const float q = min(rint(a / step) * step, 448.0f);
    return v < 0.0f ? -q : q;
}
// One act_quant(inplace) element: x / s clamped, cast to fp8, times s, cast to bf16.
inline float act_quant_value(float x, float s) {
    return float(bfloat16_t(round_e4m3(clamp(x / s, -448.0f, 448.0f)) * s));
}
// Exact FP8 E4M3 / FP4 E2M1 decode via fp16 bit patterns: shifting the code's exponent and
// mantissa bits into an fp16 encoding gives value * 2^-8 (E4M3) or value * 2^-14 (E2M1) for
// normal and subnormal codes alike. Products with act_quant-ed inputs (<= 4 significant bits,
// magnitude >= 2^-31) are exact in fp32 either way, and multiplying the group partial by 2^8 /
// 2^14 before the e8m0 scale is exact (no overflow or underflow at these magnitudes), so the
// per-group partial equals the reference's partial * scale for the same summation order.
// Codes are decoded two at a time: two codes 16 bits apart in a packed word become the two
// fp16 halves of one half2 with the same 32-bit masks and shifts, half the integer work of
// decoding them one by one (decode issue bounds these GEMVs: B=1..8 decode +4..9%).
// v[j] = E2M1 code j (bits 4j..4j+3) of p, times 2^-14.
inline void fp4_decode8(uint p, thread float* v) {
    for (int j = 0; j < 4; ++j) {
        const uint q = p >> (4 * j);
        const float2 f = float2(as_type<half2>(((q & 0x00080008u) << 12) | ((q & 0x00070007u) << 9)));
        v[j] = f.x; v[j + 4] = f.y;
    }
}
// v[j] = E4M3 code j (bits 8j..8j+7) of p, times 2^-8.
inline void fp8_decode4(uint p, thread float* v) {
    const float2 f02 = float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7)));
    const uint q = p >> 8;
    const float2 f13 = float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7)));
    v[0] = f02.x; v[1] = f13.x; v[2] = f02.y; v[3] = f13.y;
}
// ROWS rows of an MXFP8 matrix ([*, K] bytes as uint32, one e8m0 scale per 32) dotted with an
// fp32 vector; each lane covers 8 contiguous values per step (MLX qmv_fast layout), x is
// loaded once per step and reused for all ROWS rows. fp32 accumulation order is free.
// The last step may cover fewer lanes (a tensor-parallel 1152-wide down projection).
template <int K, int ROWS, typename W, typename S, typename X>
inline void fp8_rows(W w, S s, uint row0, X x, uint lane, thread float* acc) {
    static_assert(K % 32 == 0, "K must be a multiple of the 32-wide scale groups");
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint k = lane * 8; k < uint(K); k += 256) {
        float xv[8];
        for (int i = 0; i < 8; ++i) xv[i] = x[k + i];
        for (int r = 0; r < ROWS; ++r) {
            const auto wr = w + size_t(row0 + r) * (K / 4) + k / 4;
            const uint p0 = wr[0], p1 = wr[1];
            float a = 0.0f;
            float wv[8];
            fp8_decode4(p0, wv); fp8_decode4(p1, wv + 4);
            for (int j = 0; j < 8; ++j) a += wv[j] * xv[j];
            acc[r] += (a * 256.0f) * e8m0(s[size_t(row0 + r) * (K / 32) + k / 32]);
        }
    }
    for (int r = 0; r < ROWS; ++r) acc[r] = simd_sum(acc[r]);
}
// fp8_rows for NB activation vectors (x + b * XS) sharing each weight load: the per-vector
// arithmetic is fp8_rows' (same lane split, same in-group order), so each vector's result
// is the single-vector result. acc[r * NB + b]. The ROWS weight groups are decoded once per
// step and each vector's 8 values are loaded once and applied to all ROWS rows: loading x
// per (row, vector) made the activation loads 4x the needed ones, which bound the kernel
// from NB = 4 up (wo_b at NB = 8: 35 GB/s).
template <int K, int ROWS, int NB, typename W, typename S, typename X>
inline void fp8_rows_nb(W w, S s, uint row0, X x, uint XS, uint lane, thread float* acc) {
    static_assert(K % 32 == 0, "K must be a multiple of the 32-wide scale groups");
    for (int i = 0; i < ROWS * NB; ++i) acc[i] = 0.0f;
    for (uint k = lane * 8; k < uint(K); k += 256) {
        float wv[ROWS][8], sc[ROWS];
        for (int r = 0; r < ROWS; ++r) {
            const auto wr = w + size_t(row0 + r) * (K / 4) + k / 4;
            const uint p0 = wr[0], p1 = wr[1];
            fp8_decode4(p0, wv[r]); fp8_decode4(p1, wv[r] + 4);
            sc[r] = e8m0(s[size_t(row0 + r) * (K / 32) + k / 32]);
        }
        for (int b = 0; b < NB; ++b) {
            const auto xb = x + size_t(b) * XS + k;
            float xv[8];
            for (int j = 0; j < 8; ++j) xv[j] = float(xb[j]);
            for (int r = 0; r < ROWS; ++r) {
                float a = 0.0f;
                for (int j = 0; j < 8; ++j) a += wv[r][j] * xv[j];
                acc[r * NB + b] += (a * 256.0f) * sc[r];
            }
        }
    }
    for (int i = 0; i < ROWS * NB; ++i) acc[i] = simd_sum(acc[i]);
}
// fp8_rows_nb on simdgroup matrices, for batches (NB >= 2): rows r0..r0+7 of an MXFP8 matrix
// against NB <= 8 activation vectors (x + b * XS; vectors >= NB read as 0), written to
// tile[row * 8 + vector] in threadgroup memory. Per 32-wide scale group a lane loads 8
// contiguous weight bytes and float4 slices of two vectors feeding 4 MMAs (k-columns
// base + 4c + j); the group sum is scaled by the row's e8m0 scale and accumulated, and the KS
// simdgroups splitting K are summed in order. Why this is correct: every product is the
// same exact fp8 x act_quant product as in fp8_rows; only the fp32 summation order differs,
// which the reference leaves free (tensor-core order). Versus fp8_rows_nb it is not bitwise
// equal: on real 1017 weights both match bf16(exact float64 dot) on >= 99.9% of outputs and
// stay far inside the fp32 accumulation bound K * 2^-24 * sum|w x| (mma_accuracy.py).
// It has threadgroup barriers: every simdgroup of the threadgroup must call it.
template <int K, int KS, int NB, typename W, typename S, typename X>
inline void fp8_mma8(W w, S s, uint r0, X x, uint XS, uint lane, uint ks,
                     threadgroup float* red, threadgroup float* tile) {
    constexpr int G = K / 32;
    static_assert(K % 32 == 0 && G % KS == 0, "K split must cover whole scale groups");
    constexpr int GPS = G / KS;
    const uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint fn = (((lane >> 2) & 2) << 1) + ((lane & 1) << 1);
    simdgroup_matrix<float, 8, 8> acc, part, a, b;
    acc.thread_elements()[0] = 0.0f; acc.thread_elements()[1] = 0.0f;
    const device uchar* wrow = reinterpret_cast<const device uchar*>(w + size_t(r0 + fm) * (K / 4));
    const auto srow = s + size_t(r0 + fm) * G;
    const bool v0 = int(fn) < NB, v1 = int(fn + 1) < NB;
    const auto x0 = x + size_t(v0 ? fn : 0) * XS;
    const auto x1 = x + size_t(v1 ? fn + 1 : 0) * XS;
    for (int g = int(ks) * GPS; g < int(ks + 1) * GPS; ++g) {
        const uint base = uint(g) * 32;
        const uint2 wb = *reinterpret_cast<const device uint2*>(wrow + base + 4 * fn);
        const float4 xa = v0 ? float4(x0[base + 4 * fm], x0[base + 4 * fm + 1], x0[base + 4 * fm + 2], x0[base + 4 * fm + 3]) : float4(0.0f);
        const float4 xb = v1 ? float4(x1[base + 4 * fm], x1[base + 4 * fm + 1], x1[base + 4 * fm + 2], x1[base + 4 * fm + 3]) : float4(0.0f);
        part.thread_elements()[0] = 0.0f; part.thread_elements()[1] = 0.0f;
        float wx[4], wy[4];
        fp8_decode4(wb.x, wx); fp8_decode4(wb.y, wy);
        for (int j = 0; j < 4; ++j) {
            a.thread_elements()[0] = wx[j];
            a.thread_elements()[1] = wy[j];
            b.thread_elements()[0] = xa[j];
            b.thread_elements()[1] = xb[j];
            simdgroup_multiply_accumulate(part, a, b, part);
        }
        const float sc = e8m0(srow[g]) * 256.0f;
        acc.thread_elements()[0] += part.thread_elements()[0] * sc;
        acc.thread_elements()[1] += part.thread_elements()[1] * sc;
    }
    red[ks * 64 + fm * 8 + fn] = acc.thread_elements()[0];
    red[ks * 64 + fm * 8 + fn + 1] = acc.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0) {
        for (int e = 0; e < 2; ++e) {
            float t = 0.0f;
            for (int q = 0; q < KS; ++q) t += red[q * 64 + fm * 8 + fn + e];
            tile[fm * 8 + fn + e] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
// Same for MXFP4 (8 values per uint32): 16 contiguous values per lane per step when K allows
// (K % 512 == 0), else 8 (e.g. the 2304-wide expert down projection).
template <int K, int ROWS, typename W, typename S, typename X>
inline void fp4_rows(W w, S s, uint row0, X x, uint lane, thread float* acc) {
    constexpr int NW = (K % 512 == 0) ? 2 : 1;      // uint32 words per lane per step
    static_assert(K % 32 == 0, "K must be a multiple of the 32-wide scale groups");
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint k = lane * 8 * NW; k < uint(K); k += 256 * NW) {
        float xv[8 * NW];
        for (int i = 0; i < 8 * NW; ++i) xv[i] = x[k + i];
        for (int r = 0; r < ROWS; ++r) {
            const auto wr = w + size_t(row0 + r) * (K / 8) + k / 8;
            float a = 0.0f;
            for (int q = 0; q < NW; ++q) {
                float wv[8];
                fp4_decode8(wr[q], wv);
                for (int j = 0; j < 8; ++j) a += wv[j] * xv[8 * q + j];
            }
            acc[r] += (a * 16384.0f) * e8m0(s[size_t(row0 + r) * (K / 32) + k / 32]);
        }
    }
    for (int r = 0; r < ROWS; ++r) acc[r] = simd_sum(acc[r]);
}
// oQh rows (w = rscale * (q - center), MLX code packing) read as affine rows of one group: the
// row scale, and bias -center * scale.
template <int BITS, typename S>
struct oqh_bias {
    S s;
    float operator[](size_t g) const { return -0.5f * float((1 << BITS) - 1) * float(s[g]); }
};
template <int BITS, typename S>
inline oqh_bias<BITS, S> oqh_biases(S s) { return {s}; }
// Affine weights (MLX layout, as oQ exports store them) at 3 or 5 bits, read like MLX's qdot: x is
// pre-scaled per term so each code is multiplied masked in place; a code that straddles a byte
// gives two terms. A lane covers 16 contiguous values: aff_x16 gives their terms' x and their sum,
// aff_w16 one row's masked codes. Their dot is order-fixed (explicit fma), so the one- and
// multi-vector helpers give a vector the same value.
template <int BITS>
constexpr int aff_terms16() {
    static_assert(BITS == 3 || BITS == 5, "other widths are read by aff8_rows");
    return BITS == 3 ? 20 : 24;
}
template <int BITS, typename X>
inline float aff_x16(X x, thread float* t) {
    float xv[16], sum = 0.0f;
    for (int i = 0; i < 16; ++i) { xv[i] = float(x[i]); sum += xv[i]; }
    if (BITS == 3) {
        for (int i = 0, o = 0; i < 16; i += 8, o += 10) {
            t[o] = xv[i]; t[o + 1] = xv[i + 1] / 8.0f; t[o + 2] = xv[i + 2] / 64.0f; t[o + 3] = xv[i + 2] * 4.0f;
            t[o + 4] = xv[i + 3] / 2.0f; t[o + 5] = xv[i + 4] / 16.0f; t[o + 6] = xv[i + 5] / 128.0f; t[o + 7] = xv[i + 5] * 2.0f;
            t[o + 8] = xv[i + 6] / 4.0f; t[o + 9] = xv[i + 7] / 32.0f;
        }
    } else {
        for (int i = 0, o = 0; i < 16; i += 8, o += 12) {
            t[o] = xv[i]; t[o + 1] = xv[i + 1] / 32.0f; t[o + 2] = xv[i + 1] * 8.0f; t[o + 3] = xv[i + 2] / 4.0f;
            t[o + 4] = xv[i + 3] / 128.0f; t[o + 5] = xv[i + 3] * 2.0f; t[o + 6] = xv[i + 4] / 16.0f; t[o + 7] = xv[i + 4] * 16.0f;
            t[o + 8] = xv[i + 5] / 2.0f; t[o + 9] = xv[i + 6] / 64.0f; t[o + 10] = xv[i + 6] * 4.0f; t[o + 11] = xv[i + 7] / 8.0f;
        }
    }
    return sum;
}
template <int BITS>
inline void aff_w16(const device uchar* p, thread float* m) {
    if (BITS == 3) {
        for (int i = 0; i < 2; ++i) {
            const uint b0 = p[3 * i], b1 = p[3 * i + 1], b2 = p[3 * i + 2];
            thread float* o = m + 10 * i;
            o[0] = float(b0 & 0x07u); o[1] = float(b0 & 0x38u); o[2] = float(b0 & 0xc0u); o[3] = float(b1 & 0x01u);
            o[4] = float(b1 & 0x0eu); o[5] = float(b1 & 0x70u); o[6] = float(b1 & 0x80u); o[7] = float(b2 & 0x03u);
            o[8] = float(b2 & 0x1cu); o[9] = float(b2 & 0xe0u);
        }
    } else {
        for (int i = 0; i < 2; ++i) {
            const device uchar* q = p + 5 * i;
            thread float* o = m + 12 * i;
            o[0] = float(q[0] & 0x1fu); o[1] = float(q[0] & 0xe0u); o[2] = float(q[1] & 0x03u); o[3] = float(q[1] & 0x7cu);
            o[4] = float(q[1] & 0x80u); o[5] = float(q[2] & 0x0fu); o[6] = float(q[2] & 0xf0u); o[7] = float(q[3] & 0x01u);
            o[8] = float(q[3] & 0x3eu); o[9] = float(q[3] & 0xc0u); o[10] = float(q[4] & 0x07u); o[11] = float(q[4] & 0xf8u);
        }
    }
}
// ROWS rows of an affine matrix (MLX layout: K * BITS / 32 uint32 words per row, a scale and
// bias per GS values) dotted with an fp32 vector: scale * sum(q x) + bias * sum(x) per lane slice.
template <int K, int ROWS, int BITS, int GS, typename W, typename S, typename B, typename X>
inline void aff16_rows(W w, S s, B b, uint row0, X x, uint lane, thread float* acc) {
    static_assert(K % GS == 0 && GS % 16 == 0, "K must be a multiple of whole 16-value groups");
    constexpr int NT = aff_terms16<BITS>();
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint k = lane * 16; k < uint(K); k += 512) {
        float t[NT];
        const float xs = aff_x16<BITS>(x + k, t);
        for (int r = 0; r < ROWS; ++r) {
            float m[NT];
            aff_w16<BITS>(reinterpret_cast<const device uchar*>(w + size_t(row0 + r) * (K * BITS / 32)) + k * BITS / 8, m);
            float a = 0.0f;
            for (int i = 0; i < NT; ++i) a = fma(m[i], t[i], a);
            const size_t g = size_t(row0 + r) * (K / GS) + k / GS;
            acc[r] = fma(float(s[g]), a, fma(float(b[g]), xs, acc[r]));
        }
    }
    for (int r = 0; r < ROWS; ++r) acc[r] = simd_sum(acc[r]);
}
// aff16_rows for NB vectors (x + v * XS) sharing each row's masked codes.
template <int K, int ROWS, int NB, int BITS, int GS, typename W, typename S, typename B, typename X>
inline void aff16_rows_nb(W w, S s, B b, uint row0, X x, uint XS, uint lane, thread float* acc) {
    static_assert(K % GS == 0 && GS % 16 == 0, "K must be a multiple of whole 16-value groups");
    constexpr int NT = aff_terms16<BITS>();
    for (int i = 0; i < ROWS * NB; ++i) acc[i] = 0.0f;
    for (uint k = lane * 16; k < uint(K); k += 512) {
        float m[ROWS][NT], sc[ROWS], bi[ROWS];
        for (int r = 0; r < ROWS; ++r) {
            aff_w16<BITS>(reinterpret_cast<const device uchar*>(w + size_t(row0 + r) * (K * BITS / 32)) + k * BITS / 8, m[r]);
            const size_t g = size_t(row0 + r) * (K / GS) + k / GS;
            sc[r] = float(s[g]);
            bi[r] = float(b[g]);
        }
        for (int v = 0; v < NB; ++v) {
            float t[NT];
            const float xs = aff_x16<BITS>(x + size_t(v) * XS + k, t);
            for (int r = 0; r < ROWS; ++r) {
                float a = 0.0f;
                for (int i = 0; i < NT; ++i) a = fma(m[r][i], t[i], a);
                acc[r * NB + v] = fma(sc[r], a, fma(bi[r], xs, acc[r * NB + v]));
            }
        }
    }
    for (int i = 0; i < ROWS * NB; ++i) acc[i] = simd_sum(acc[i]);
}
// Affine weights read with shifts, 8 contiguous values per lane per step (rows at 6 or 8 bits,
// matrix tiles at every width). q[j] = code of value j of the 8 values starting at byte p.
template <int BITS>
inline void affine_codes8(const device uchar* p, thread float* q) {
    constexpr uint MASK = (1u << BITS) - 1u;
    if (BITS == 8) {
        const uint2 v = *reinterpret_cast<const device uint2*>(p);
        for (int j = 0; j < 4; ++j) { q[j] = float((v.x >> (8 * j)) & MASK); q[j + 4] = float((v.y >> (8 * j)) & MASK); }
    } else if (BITS == 4) {
        const uint v = *reinterpret_cast<const device uint*>(p);
        for (int j = 0; j < 8; ++j) q[j] = float((v >> (4 * j)) & MASK);
    } else if (BITS == 2) {
        const uint v = *reinterpret_cast<const device ushort*>(p);
        for (int j = 0; j < 8; ++j) q[j] = float((v >> (2 * j)) & MASK);
    } else if (BITS == 6) {   // 6 bytes
        const device ushort* h = reinterpret_cast<const device ushort*>(p);
        const uint lo = uint(h[0]) | (uint(h[1]) << 16), hi = h[2];
        for (int j = 0; j < 5; ++j) q[j] = float((lo >> (6 * j)) & MASK);
        q[5] = float(((lo >> 30) | (hi << 2)) & MASK);
        q[6] = float((hi >> 4) & MASK);
        q[7] = float((hi >> 10) & MASK);
    } else {   // 3 or 5 bits: 3 or 5 bytes, byte aligned
        uint lo = 0, hi = 0;
        for (int i = 0; i < min(BITS, 4); ++i) lo |= uint(p[i]) << (8 * i);
        if (BITS > 4) hi = p[4];
        for (int j = 0; j < 8; ++j) {
            const int bit = BITS * j;
            const uint v = bit + BITS <= 32 ? lo >> bit : bit >= 32 ? hi >> (bit - 32) : (lo >> bit) | (hi << (32 - bit));
            q[j] = float(v & MASK);
        }
    }
}
// The codes one lane reads per step in aff8_rows / aff8_rows_nb: 16 at 2 bits (one uint32), else 8.
template <int BITS>
constexpr int aff_lane_codes() { return BITS == 2 ? 16 : 8; }
// 2- and 4-bit codes are masked in place, as MLX's qdot does: q[j] = code j * 2^e(j), against x
// pre-scaled by aff_unit<BITS>(j) = 2^-e(j). Power-of-two scaling is exact, so q[j] * x[j] = code * x.
// At 2 bits one half2 takes codes j and j + 8 in its 10-bit mantissas; codes 5..7 are shifted down first.
template <int BITS>
inline int aff_exp(int j) { const int p = j % 8; return BITS == 2 ? 2 * (p < 5 ? p : p - 5) : BITS * j; }
template <int BITS>
inline float aff_unit(int j) { return (BITS == 2 || BITS == 4) ? as_type<float>(uint(127 - aff_exp<BITS>(j)) << 23) : 1.0f; }
template <int BITS>
inline void affine_codes_lane(const device uchar* p, thread float* q) {
    constexpr uint MASK = (1u << BITS) - 1u;
    if (BITS == 2) {
        const uint v = *reinterpret_cast<const device uint*>(p);
        for (int t = 0; t < 8; ++t) {
            const uint src = t < 5 ? v : v >> 10;
            const half2 h = as_type<half2>((src & (0x00030003u << aff_exp<2>(t))) | 0x64006400u) - half2(1024.0h);
            q[t] = float(h.x);
            q[t + 8] = float(h.y);
        }
    } else if (BITS == 4) {
        const uint v = *reinterpret_cast<const device uint*>(p);
        for (int j = 0; j < aff_lane_codes<BITS>(); ++j) q[j] = float(v & (MASK << (BITS * j)));
    } else {
        affine_codes8<BITS>(p, q);
    }
}
template <int K, int ROWS, int BITS, int GS, typename W, typename S, typename B, typename X>
inline void aff8_rows(W w, S s, B b, uint row0, X x, uint lane, thread float* acc) {
    constexpr int N = aff_lane_codes<BITS>();
    static_assert(K % GS == 0 && GS % N == 0, "K must be a multiple of whole lane steps");
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint k = lane * N; k < uint(K); k += 32 * N) {
        float xv[N], xs = 0.0f;
        for (int i = 0; i < N; ++i) { xv[i] = float(x[k + i]); xs += xv[i]; }
        for (int i = 0; i < N; ++i) xv[i] *= aff_unit<BITS>(i);
        for (int r = 0; r < ROWS; ++r) {
            const auto wr = reinterpret_cast<const device uchar*>(w + size_t(row0 + r) * (K * BITS / 32)) + k * BITS / 8;
            float q[N];
            affine_codes_lane<BITS>(wr, q);
            float a = 0.0f;
            for (int j = 0; j < N; ++j) a = fma(q[j], xv[j], a);
            const size_t g = size_t(row0 + r) * (K / GS) + k / GS;
            acc[r] = fma(float(s[g]), a, fma(float(b[g]), xs, acc[r]));
        }
    }
    for (int r = 0; r < ROWS; ++r) acc[r] = simd_sum(acc[r]);
}
// aff8_rows for NB vectors sharing each weight decode; per vector the arithmetic is aff8_rows'.
template <int K, int ROWS, int NB, int BITS, int GS, typename W, typename S, typename B, typename X>
inline void aff8_rows_nb(W w, S s, B b, uint row0, X x, uint XS, uint lane, thread float* acc) {
    constexpr int N = aff_lane_codes<BITS>();
    static_assert(K % GS == 0 && GS % N == 0, "K must be a multiple of whole lane steps");
    for (int i = 0; i < ROWS * NB; ++i) acc[i] = 0.0f;
    for (uint k = lane * N; k < uint(K); k += 32 * N) {
        float q[ROWS][N], sc[ROWS], bi[ROWS];
        for (int r = 0; r < ROWS; ++r) {
            const auto wr = reinterpret_cast<const device uchar*>(w + size_t(row0 + r) * (K * BITS / 32)) + k * BITS / 8;
            affine_codes_lane<BITS>(wr, q[r]);
            const size_t g = size_t(row0 + r) * (K / GS) + k / GS;
            sc[r] = float(s[g]);
            bi[r] = float(b[g]);
        }
        for (int v = 0; v < NB; ++v) {
            const auto xb = x + size_t(v) * XS + k;
            float xv[N], xs = 0.0f;
            for (int i = 0; i < N; ++i) { xv[i] = float(xb[i]); xs += xv[i]; }
            for (int i = 0; i < N; ++i) xv[i] *= aff_unit<BITS>(i);
            for (int r = 0; r < ROWS; ++r) {
                float a = 0.0f;
                for (int j = 0; j < N; ++j) a = fma(q[r][j], xv[j], a);
                acc[r * NB + v] = fma(sc[r], a, fma(bi[r], xs, acc[r * NB + v]));
            }
        }
    }
    for (int i = 0; i < ROWS * NB; ++i) acc[i] = simd_sum(acc[i]);
}
// fp8_mma8 for affine weights: rows r0..r0+7 against NB <= 8 vectors on simdgroup matrices, with
// fp8_mma8's k mapping (column c of a 32-value sub-block is k = base + 4c + j for MMA j), so a lane
// decodes 8 contiguous codes of its row. Per GS-group: scale * sum(q x) (MMA) + bias * sum(x). A
// vector's result does not depend on NB, so one-token decode and verify blocks agree bitwise.
template <int K, int KS, int NB, int BITS, int GS, typename W, typename S, typename B, typename X>
inline void aff_mma8(W w, S s, B b, uint r0, X x, uint XS, uint lane, uint ks,
                     threadgroup float* red, threadgroup float* tile) {
    constexpr int G = K / GS;
    static_assert(GS % 32 == 0 && G % KS == 0, "K split must cover whole groups");
    constexpr int GPS = G / KS;
    const uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint fn = (((lane >> 2) & 2) << 1) + ((lane & 1) << 1);
    simdgroup_matrix<float, 8, 8> part, a, bm;
    float acc0 = 0.0f, acc1 = 0.0f;
    const device uchar* wrow = reinterpret_cast<const device uchar*>(w + size_t(r0 + fm) * (K * BITS / 32));
    const bool v0 = int(fn) < NB, v1 = int(fn + 1) < NB;
    const auto x0 = x + size_t(v0 ? fn : 0) * XS;
    const auto x1 = x + size_t(v1 ? fn + 1 : 0) * XS;
    for (int g = int(ks) * GPS; g < int(ks + 1) * GPS; ++g) {
        part.thread_elements()[0] = 0.0f; part.thread_elements()[1] = 0.0f;
        float xs0 = 0.0f, xs1 = 0.0f;
        for (int sb = 0; sb < GS / 32; ++sb) {
            const uint base = uint(g) * GS + uint(sb) * 32;
            float q[8], xa[4], xb[4];
            affine_codes8<BITS>(wrow + (base + 4 * fn) * BITS / 8, q);
            for (int j = 0; j < 4; ++j) {
                xa[j] = v0 ? float(x0[base + 4 * fm + j]) : 0.0f;
                xb[j] = v1 ? float(x1[base + 4 * fm + j]) : 0.0f;
                xs0 += xa[j]; xs1 += xb[j];
            }
            for (int j = 0; j < 4; ++j) {
                a.thread_elements()[0] = q[j];
                a.thread_elements()[1] = q[j + 4];
                bm.thread_elements()[0] = xa[j];
                bm.thread_elements()[1] = xb[j];
                simdgroup_multiply_accumulate(part, a, bm, part);
            }
        }
        xs0 += simd_shuffle_xor(xs0, 2u); xs0 += simd_shuffle_xor(xs0, 4u); xs0 += simd_shuffle_xor(xs0, 16u);
        xs1 += simd_shuffle_xor(xs1, 2u); xs1 += simd_shuffle_xor(xs1, 4u); xs1 += simd_shuffle_xor(xs1, 16u);
        const size_t gi = size_t(r0 + fm) * G + g;
        const float sc = float(s[gi]), bi = float(b[gi]);
        acc0 = fma(sc, part.thread_elements()[0], fma(bi, xs0, acc0));
        acc1 = fma(sc, part.thread_elements()[1], fma(bi, xs1, acc1));
    }
    red[ks * 64 + fm * 8 + fn] = acc0;
    red[ks * 64 + fm * 8 + fn + 1] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0) {
        for (int e = 0; e < 2; ++e) {
            float t = 0.0f;
            for (int q = 0; q < KS; ++q) t += red[q * 64 + fm * 8 + fn + e];
            tile[fm * 8 + fn + e] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
// fp8_mma8 / aff_mma8 for 9..16 vectors: each weight fragment is decoded once and multiplied
// into two column tiles (vectors 0..7 -> tile0, 8..15 -> tile1). Each tile keeps the 8-vector
// helper's per-vector arithmetic, so a vector gets the same value as from fp8_mma8 / aff_mma8.
// red holds 2 * KS * 64 floats. Every simdgroup of the threadgroup must call it.
template <int K, int KS, int NB, typename W, typename S, typename X>
inline void fp8_mma16(W w, S s, uint r0, X x, uint XS, uint lane, uint ks,
                      threadgroup float* red, threadgroup float* tile0, threadgroup float* tile1) {
    constexpr int G = K / 32;
    static_assert(K % 32 == 0 && G % KS == 0 && NB > 8 && NB <= 16, "K split must cover whole scale groups");
    constexpr int GPS = G / KS;
    const uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint fn = (((lane >> 2) & 2) << 1) + ((lane & 1) << 1);
    simdgroup_matrix<float, 8, 8> part0, part1, a, b0, b1;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device uchar* wrow = reinterpret_cast<const device uchar*>(w + size_t(r0 + fm) * (K / 4));
    const auto srow = s + size_t(r0 + fm) * G;
    const bool v2 = int(fn + 8) < NB, v3 = int(fn + 9) < NB;
    const auto x0 = x + size_t(fn) * XS, x1 = x + size_t(fn + 1) * XS;
    const auto x2 = x + size_t(v2 ? fn + 8 : 0) * XS, x3 = x + size_t(v3 ? fn + 9 : 0) * XS;
    for (int g = int(ks) * GPS; g < int(ks + 1) * GPS; ++g) {
        const uint base = uint(g) * 32;
        const uint2 wb = *reinterpret_cast<const device uint2*>(wrow + base + 4 * fn);
        const uint xo = base + 4 * fm;
        const float4 xa = float4(x0[xo], x0[xo + 1], x0[xo + 2], x0[xo + 3]);
        const float4 xb = float4(x1[xo], x1[xo + 1], x1[xo + 2], x1[xo + 3]);
        const float4 xc = v2 ? float4(x2[xo], x2[xo + 1], x2[xo + 2], x2[xo + 3]) : float4(0.0f);
        const float4 xd = v3 ? float4(x3[xo], x3[xo + 1], x3[xo + 2], x3[xo + 3]) : float4(0.0f);
        part0.thread_elements()[0] = 0.0f; part0.thread_elements()[1] = 0.0f;
        part1.thread_elements()[0] = 0.0f; part1.thread_elements()[1] = 0.0f;
        float wx[4], wy[4];
        fp8_decode4(wb.x, wx); fp8_decode4(wb.y, wy);
        for (int j = 0; j < 4; ++j) {
            a.thread_elements()[0] = wx[j];
            a.thread_elements()[1] = wy[j];
            b0.thread_elements()[0] = xa[j];
            b0.thread_elements()[1] = xb[j];
            b1.thread_elements()[0] = xc[j];
            b1.thread_elements()[1] = xd[j];
            simdgroup_multiply_accumulate(part0, a, b0, part0);
            simdgroup_multiply_accumulate(part1, a, b1, part1);
        }
        const float sc = e8m0(srow[g]) * 256.0f;
        acc[0] += part0.thread_elements()[0] * sc;
        acc[1] += part0.thread_elements()[1] * sc;
        acc[2] += part1.thread_elements()[0] * sc;
        acc[3] += part1.thread_elements()[1] * sc;
    }
    for (int e = 0; e < 4; ++e) red[(e / 2) * (KS * 64) + ks * 64 + fm * 8 + fn + e % 2] = acc[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0) {
        for (int e = 0; e < 4; ++e) {
            float t = 0.0f;
            for (int q = 0; q < KS; ++q) t += red[(e / 2) * (KS * 64) + q * 64 + fm * 8 + fn + e % 2];
            (e < 2 ? tile0 : tile1)[fm * 8 + fn + e % 2] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
template <int K, int KS, int NB, int BITS, int GS, typename W, typename S, typename B, typename X>
inline void aff_mma16(W w, S s, B b, uint r0, X x, uint XS, uint lane, uint ks,
                      threadgroup float* red, threadgroup float* tile0, threadgroup float* tile1) {
    constexpr int G = K / GS;
    static_assert(GS % 32 == 0 && G % KS == 0 && NB > 8 && NB <= 16, "K split must cover whole groups");
    constexpr int GPS = G / KS;
    const uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint fn = (((lane >> 2) & 2) << 1) + ((lane & 1) << 1);
    simdgroup_matrix<float, 8, 8> part0, part1, a, b0, b1;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device uchar* wrow = reinterpret_cast<const device uchar*>(w + size_t(r0 + fm) * (K * BITS / 32));
    const bool v2 = int(fn + 8) < NB, v3 = int(fn + 9) < NB;
    const auto x0 = x + size_t(fn) * XS, x1 = x + size_t(fn + 1) * XS;
    const auto x2 = x + size_t(v2 ? fn + 8 : 0) * XS, x3 = x + size_t(v3 ? fn + 9 : 0) * XS;
    for (int g = int(ks) * GPS; g < int(ks + 1) * GPS; ++g) {
        part0.thread_elements()[0] = 0.0f; part0.thread_elements()[1] = 0.0f;
        part1.thread_elements()[0] = 0.0f; part1.thread_elements()[1] = 0.0f;
        float xs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int sb = 0; sb < GS / 32; ++sb) {
            const uint base = uint(g) * GS + uint(sb) * 32;
            float q[8], xa[4], xb[4], xc[4], xd[4];
            affine_codes8<BITS>(wrow + (base + 4 * fn) * BITS / 8, q);
            for (int j = 0; j < 4; ++j) {
                xa[j] = float(x0[base + 4 * fm + j]);
                xb[j] = float(x1[base + 4 * fm + j]);
                xc[j] = v2 ? float(x2[base + 4 * fm + j]) : 0.0f;
                xd[j] = v3 ? float(x3[base + 4 * fm + j]) : 0.0f;
                xs[0] += xa[j]; xs[1] += xb[j]; xs[2] += xc[j]; xs[3] += xd[j];
            }
            for (int j = 0; j < 4; ++j) {
                a.thread_elements()[0] = q[j];
                a.thread_elements()[1] = q[j + 4];
                b0.thread_elements()[0] = xa[j];
                b0.thread_elements()[1] = xb[j];
                b1.thread_elements()[0] = xc[j];
                b1.thread_elements()[1] = xd[j];
                simdgroup_multiply_accumulate(part0, a, b0, part0);
                simdgroup_multiply_accumulate(part1, a, b1, part1);
            }
        }
        for (int e = 0; e < 4; ++e) {
            xs[e] += simd_shuffle_xor(xs[e], 2u); xs[e] += simd_shuffle_xor(xs[e], 4u); xs[e] += simd_shuffle_xor(xs[e], 16u);
        }
        const size_t gi = size_t(r0 + fm) * G + g;
        const float sc = float(s[gi]), bi = float(b[gi]);
        acc[0] = fma(sc, part0.thread_elements()[0], fma(bi, xs[0], acc[0]));
        acc[1] = fma(sc, part0.thread_elements()[1], fma(bi, xs[1], acc[1]));
        acc[2] = fma(sc, part1.thread_elements()[0], fma(bi, xs[2], acc[2]));
        acc[3] = fma(sc, part1.thread_elements()[1], fma(bi, xs[3], acc[3]));
    }
    for (int e = 0; e < 4; ++e) red[(e / 2) * (KS * 64) + ks * 64 + fm * 8 + fn + e % 2] = acc[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0) {
        for (int e = 0; e < 4; ++e) {
            float t = 0.0f;
            for (int q = 0; q < KS; ++q) t += red[(e / 2) * (KS * 64) + q * 64 + fm * 8 + fn + e % 2];
            (e < 2 ? tile0 : tile1)[fm * 8 + fn + e % 2] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
// Top-k of scores + bias with ties to the lower index (any tie order is spec-conformant).
template <int NE, int K>
inline void topk_select(const device float* scores, const device float* bias, threadgroup int* chosen, uint tid) {
    // Simdgroup 0 keeps the biased scores in registers (lane l holds experts l + 32 i) and takes
    // the K maxima in turn, ties to the lower index; taken experts read as -inf.
    constexpr int PER = (NE + 31) / 32;
    if (tid < 32) {
        float v[PER];
        for (int i = 0; i < PER; ++i) {
            const uint e = tid + 32 * i;
            v[i] = e < uint(NE) ? scores[e] + bias[e] : -INFINITY;
        }
        for (int k = 0; k < K; ++k) {
            float best = -INFINITY; int bi = 0x7FFFFFFF;
            for (int i = 0; i < PER; ++i) {
                const int e = int(tid) + 32 * i;
                if (e < NE && (v[i] > best || (v[i] == best && e < bi))) { best = v[i]; bi = e; }
            }
            for (uint off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(best, off); const int oi = simd_shuffle_xor(bi, off);
                if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
            }
            if (tid == 0) chosen[k] = bi;
            for (int i = 0; i < PER; ++i) if (int(tid) + 32 * i == bi) v[i] = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ---- fused TpAllSum helpers ----
#pragma METAL internals : enable
namespace leo_fk {
constexpr constant metal::thread_scope scope_system = static_cast<metal::thread_scope>(3);
}
struct tpc_fk_params { uint seq; uint maxpolls; uint ntg; uint flags; uint msgs; uint stride; uint nslots; };
typedef volatile coherent(system) device uint* leo_cptr;
typedef volatile coherent(system) device uint4* leo_lptr;
static inline void leo_fence() {
  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, leo_fk::scope_system);
}
static inline bool leo_dead(leo_cptr ctl) { return ctl[4096u] != 0u || ctl[16u] != 0u; }
static inline void leo_count(device atomic_uint* st, uint id) {
  atomic_fetch_add_explicit(&st[32u + id], 1u, memory_order_relaxed);
}
static inline void leo_poison(leo_cptr ctl, uint seq, uint why) {
  ctl[17u] = why;
  leo_fence();
  ctl[16u] = seq;
  leo_fence();
}
static inline bool leo_ahead(uint v, uint seq) { return v > seq && v - seq < 0x40000000u; }
// Message m's slot (seq p.seq + m) from the bound slot of p.seq: `stride` lines on, modulo the ring.
static inline leo_lptr leo_msg_slot(leo_lptr slot, constant tpc_fk_params& p, uint m) {
  if (m == 0u) return slot;
  return (p.seq - 1u) % p.nslots + m < p.nslots ? slot + m * p.stride : slot - (p.nslots - m) * p.stride;
}
// Producer: line g of message m (seq p.seq + m) of this rank's dispatch; the producer call that completes the
// count (all messages' calls) rings the doorbell with the dispatch's last seq. Called by one thread per producer
// call, after its data is final.
static inline void leo_fk_produce_m(leo_cptr ctl, device atomic_uint* at, leo_lptr tx, constant tpc_fk_params& p,
                                     uint m, uint g, uint d0, uint d1) {
  const uint seq = p.seq + m;
  leo_msg_slot(tx, p, m)[g] = uint4(d0, seq, d1, seq);
  leo_fence();
  const uint prev = atomic_fetch_add_explicit(&at[48u], 1u, memory_order_relaxed);
  if (prev + 1u == p.ntg) {
    atomic_store_explicit(&at[48u], 0u, memory_order_relaxed);
    leo_fence();
    ctl[0u] = p.seq + p.msgs - 1u;
    leo_fence();
  }
}
static inline void leo_fk_produce(leo_cptr ctl, device atomic_uint* at, leo_lptr tx, constant tpc_fk_params& p,
                                   uint g, uint d0, uint d1) {
  leo_fk_produce_m(ctl, at, tx, p, 0u, g, d0, d1);
}
// Consumer: TpAllSum's bounded spin on line g of message m's receive slot; false = no data (the poll bound, the
// abort word, the poison word or a seq ahead of ours: the host's check() raises).
static inline bool leo_fk_wait_m(leo_cptr ctl, device atomic_uint* st, leo_lptr rx0, constant tpc_fk_params& p,
                                  uint m, uint g, thread uint4& v) {
  const uint seq = p.seq + m;
  const leo_lptr rx = leo_msg_slot(rx0, p, m);
  v = uint4(0u);
  if (leo_dead(ctl)) {
    leo_count(st, 3u);
    return false;
  }
  uint polls = 0u;
  bool ok = false;
  while (1) {
    leo_fence();
    v = rx[g];
    if (v.y == seq && v.w == seq) {
      ok = true;
      break;
    }
    if (v.y == v.w && leo_ahead(v.y, seq)) {
      leo_count(st, 4u);
      leo_poison(ctl, seq, 3u);
      break;
    }
    if (++polls >= p.maxpolls) {
      leo_count(st, 0u);
      atomic_fetch_min_explicit(&st[32u + 1u], seq, memory_order_relaxed);
      leo_poison(ctl, seq, 1u);
      break;
    }
    if ((polls & 1023u) == 0u && leo_dead(ctl)) {
      leo_count(st, 3u);
      break;
    }
  }
  atomic_fetch_max_explicit(&st[32u + 2u], polls, memory_order_relaxed);
  return ok;
}
static inline bool leo_fk_wait(leo_cptr ctl, device atomic_uint* st, leo_lptr rx, constant tpc_fk_params& p,
                                uint g, thread uint4& v) {
  return leo_fk_wait_m(ctl, st, rx, p, 0u, g, v);
}
// bf16 elements [base, base + n) of a threadgroup array, indexed by the global element (hc_post_value's `sub`)
struct leo_tg_view {
  threadgroup const bfloat16_t* p;
  uint base;
  bfloat16_t operator[](uint d) const { return p[d - base]; }
};
// ---- end fused TpAllSum helpers ----
template <int TOPK, int DIM, int INTER>
[[kernel]] void leo_fkp_custom_kernel_v41_decode_moe_down_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32_6_5120_1152_float_int32_tc_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t(
  leo_cptr leo_ctl [[buffer(9)]],
  device atomic_uint* leo_at [[buffer(10)]],
  leo_lptr leo_slot [[buffer(11)]],
  constant tpc_fk_params& leo_p [[buffer(12)]],
  const device float* hq [[buffer(0)]],
  const constant int32_t* idx [[buffer(1)]],
  const device uint32_t* w2 [[buffer(2)]],
  const device uint8_t* s2p [[buffer(3)]],
  const device float* b2p [[buffer(4)]],
  const device uint32_t* sw2 [[buffer(5)]],
  const device uint8_t* ss2 [[buffer(6)]],
  const device float* sb2 [[buffer(7)]],
  device bfloat16_t* out [[buffer(8)]],
  uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
  uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
  uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {

    // simdgroup s computes expert slot s (s == TOPK: shared expert) for 4 output rows; the
    // per-expert bf16 outputs are then summed in slot order, as in the serial formulation.
    threadgroup float part[(TOPK + 1) * 4];
    const uint lane = thread_index_in_simdgroup, slot = simdgroup_index_in_threadgroup;
    const uint row0 = threadgroup_position_in_grid.x * 4;
    if (slot <= uint(TOPK)) {
        float acc[4];
        const device float* hrow = hq + slot * INTER;
        if (slot < uint(TOPK)) {
            const uint e = uint(idx[slot]);
            R2_ROWS(INTER, 4, w2 + size_t(e) * DIM * R2_WPR(INTER), s2p + size_t(e) * DIM * R2_SPR(INTER), b2p + size_t(e) * DIM * R2_SPR(INTER), row0, R2_H + slot * INTER, lane, acc);
        } else {
            S2_ROWS(INTER, 4, sw2, ss2, sb2, row0, hrow, lane, acc);
        }
        if (lane < 4) part[slot * 4 + lane] = float(bfloat16_t(acc[lane]));   // each expert's w2 output is bf16
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot == 0) {
        bfloat16_t leo_ob = bfloat16_t(0.0f);
        if (lane < 4) {
            float total = 0.0f;
            for (int s = 0; s <= TOPK; ++s) total += part[s * 4 + lane];
            out[row0 + lane] = bfloat16_t(total);
            leo_ob = bfloat16_t(total);
        }
        // fused: this threadgroup's 4 rows = LL line threadgroup_position_in_grid.x
        const uint leo_u = uint(as_type<ushort>(leo_ob));
        const uint leo_u1 = simd_shuffle(leo_u, 1u), leo_u2 = simd_shuffle(leo_u, 2u), leo_u3 = simd_shuffle(leo_u, 3u);
        if (lane == 0) leo_fk_produce(leo_ctl, leo_at, leo_slot, leo_p, threadgroup_position_in_grid.x,
                                       leo_u | (leo_u1 << 16), leo_u2 | (leo_u3 << 16));
    }

}

template [[host_name("leo_fkp_custom_kernel_v41_decode_moe_down_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32_6_5120_1152_float_int32_tc_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t")]] [[kernel]] decltype(leo_fkp_custom_kernel_v41_decode_moe_down_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32_6_5120_1152_float_int32_tc_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t<6, 5120, 1152>) leo_fkp_custom_kernel_v41_decode_moe_down_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32_6_5120_1152_float_int32_tc_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t<6, 5120, 1152>;
