
// Leo's ragged index scorer (kernels/leo/index_ragged/): helpers shared by full.metal and cand.metal. Built after
// kernels/leo/leo_packed_index_nax_cand.h (leo_fp4_pair, leo_fp4_ldexp, leo_nax_cand_dots).

// meta: [0] streams, [1] rows, [2] the output row stride MS, [3] full.metal's key groups per threadgroup (cand.metal: 0);
// then per stream (8 slots) first row, rows, key rows N, key_start; then per row its stream and position.
constant int LEO_IR_SEQS = 8;
constant int LEO_IR_STREAM = 4;   // the first stream entry
constant int LEO_IR_ROW = 36;     // the first row entry: 4 + 4 * LEO_IR_SEQS

// The packed keys of stream s (one input per stream; placeholders past the batch).
inline const device uchar* leo_ir_keys(
    int s, const device uchar* k0, const device uchar* k1, const device uchar* k2, const device uchar* k3,
    const device uchar* k4, const device uchar* k5, const device uchar* k6, const device uchar* k7) {
    switch (s) {
        case 0: return k0;
        case 1: return k1;
        case 2: return k2;
        case 3: return k3;
        case 4: return k4;
        case 5: return k5;
        case 6: return k6;
        default: return k7;
    }
}

// The four bf16 at bits v (low half first) as the cooperative tensor's elements e .. e + 3.
template <typename CT>
inline void leo_ir_put4(thread CT& ct, short e, uint2 v) {
    ct[e] = as_type<bfloat16_t>(ushort(v.x));
    ct[e + 1] = as_type<bfloat16_t>(ushort(v.x >> 16));
    ct[e + 2] = as_type<bfloat16_t>(ushort(v.y));
    ct[e + 3] = as_type<bfloat16_t>(ushort(v.y >> 16));
}

// Row `row`'s left-input elements for every step of the ragged full-scan kernel: qa[ht * 8 + s] holds heads
// 16 ht + fm (xy) and 16 ht + fm + 8 (zw), dims fn * 8 + 4 s .. + 3 (K permuted as in nax_cand: step s takes dims
// g * 32 + 4 s + j of each scale group g = fn / 4); w[ht * 2 + i] the weight of head 16 ht + 8 i + fm. Returns the
// row's visible key count (pos + 1) / RATIO.
template <int HEADS, int HT, int RATIO>
inline int leo_ir_load_row(
    thread uint4* qa, thread float* w, const device bfloat16_t* q, const device float* weights,
    const device int* meta, int row, short fm, short fn) {
    constexpr int D = 128;
    const device bfloat16_t* qrow = q + ulong(row) * HEADS * D;
    for (short ht = 0; ht < HT; ++ht) {
        const int h0 = ht * 16 + fm, h1 = h0 + 8;
        for (short s = 0; s < 8; ++s) {
            const int d = fn * 8 + s * 4;
            const uint2 a0 = h0 < HEADS ? *(const device uint2*)(qrow + h0 * D + d) : uint2(0u);
            const uint2 a1 = h1 < HEADS ? *(const device uint2*)(qrow + h1 * D + d) : uint2(0u);
            qa[ht * 8 + s] = uint4(a0, a1);
        }
        for (short i = 0; i < 2; ++i) {
            const int h = ht * 16 + fm + i * 8;
            w[ht * 2 + i] = h < HEADS ? weights[ulong(row) * HEADS + h] : 0.0f;
        }
    }
    return (meta[LEO_IR_ROW + 2 * row + 1] + 1) / RATIO;
}

// One 32-key tile's score for this lane's column, from the two 16-head accumulators of nax_cand's layout (c0: heads
// 0 .. 15, c1: 16 .. 31; element tn * 8 + i * 4 + j = head 16 ht + 8 i + fm, column tn * 16 + fn + j): the per-head
// term bf16(relu(bf16(dot)) * w), the native kernel's 8-head trees over fm (lane bits xor 2, 4, 16) and its
// cross-tree order. w[ht * 2 + i] is head 16 ht + 8 i + fm's weight. The lane ends with column
// (fm >> 2) * 16 + fn + (fm & 3).
template <int HEADS, int HT, typename CC>
inline float leo_ir_total(thread CC& c0, thread CC& c1, thread const float* w, short fm) {
    float x[8][2 * HT];
    for (short ht = 0; ht < HT; ++ht) {
        for (short i = 0; i < 2; ++i) {
            for (short tn = 0; tn < 2; ++tn) {
                for (short j = 0; j < 4; ++j) {
                    const short e = tn * 8 + i * 4 + j;
                    const float dot = ht == 0 ? c0[e] : c1[e];
                    x[tn * 4 + j][ht * 2 + i] = float(bfloat16_t(max(float(bfloat16_t(dot)), 0.0f) * w[ht * 2 + i]));
                }
            }
        }
    }
    for (short b = 0; b < 3; ++b) {
        const ushort mask = b == 0 ? 2 : (b == 1 ? 4 : 16);
        const bool hi = (fm >> b) & 1;
        const short n = 4 >> b;
        for (short p = 0; p < n; ++p) {
            for (short k = 0; k < 2 * HT; ++k) {
                const float lo_v = x[2 * p][k], hi_v = x[2 * p + 1][k];
                const float keep = hi ? hi_v : lo_v;
                const float send = hi ? lo_v : hi_v;
                x[p][k] = keep + simd_shuffle_xor(send, mask);
            }
        }
    }
    if (HEADS >= 32) {
        float half0 = 0.0f, half8 = 0.0f;
        for (short ht = 0; ht < HT; ++ht) {
            half0 += x[0][ht * 2];
            half8 += x[0][ht * 2 + 1];
        }
        return half0 + half8;
    }
    float total = 0.0f;
    for (short k = 0; k < 2 * HT; ++k) {
        if (k * 8 < HEADS) {
            total += x[0][k];
        }
    }
    return total;
}
