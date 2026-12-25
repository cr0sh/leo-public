
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// A packed key byte (two fp4 e2m1 codes, low nibble first) as two bf16 at e8m0 scale 1 (2^-126), and the mask
// of its nonzero magnitudes: x + (y & s) with s = (sb - 1) << 7 in both halves is the pair at scale sb, exactly
// bf16(ldexp(v41_fp4(code), sb - 127)), for sb in 2 .. 252 (the exponent fields sb - 1 .. sb + 2 are normal and
// no half carries into the other).
inline uint2 leo_fp4_pair(uint byte) {
    uint2 r = uint2(0u);
    for (uint h = 0; h < 2; ++h) {
        const uint c = (byte >> (4 * h)) & 15, m = c & 7;
        // magnitudes 0.5 (field 0), 1, 1.5 (field 1), 2, 3, 4, 6: steps of 64 from 1.0 (128)
        const uint mag = m < 2 ? 0u : 128u + (m - 2) * 64u;
        r.x |= (((c & 8) << 12) | mag) << (16 * h);
        r.y |= (m == 0 ? 0u : 0xffffu) << (16 * h);
    }
    return r;
}

// The fp4 code c at e8m0 scale sb as the native kernel computes it (bf16 holds it exactly).
inline bfloat16_t leo_fp4_ldexp(uint c, uint sb) {
    const float table[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return bfloat16_t(ldexp((c & 8 ? -1.0f : 1.0f) * table[c & 7], int(sb) - 127));
}

// One 32-key tile's dot products on the NAX matmul: c0 (heads 0 .. 15) and c1 (16 .. 31) over the 8 permuted
// 16-dim steps. Lane (fm, fn) holds B rows r (code, scales) and reads the staged Q rows from qs; FAST takes the
// bit-built keys (every scale of the tile in 2 .. 252), else ldexp.
template <bool FAST, int HT, int QSTRIDE, typename Op, typename CA, typename CB, typename CC>
inline void leo_nax_cand_dots(
    thread Op& op, thread CA& ct_a, thread CB& ct_b, thread CC& c0, thread CC& c1,
    const threadgroup bfloat16_t* qs, const threadgroup uint2* pairs,
    thread const uint4* code, thread const uint* scales, short fm, short fn) {
    for (short s = 0; s < 8; ++s) {
        for (short r = 0; r < 4; ++r) {
            const uint sb = scales[r];
            const uint c4 = (code[r][s / 2] >> ((s % 2) * 16)) & 0xffff;
            const short e = (r / 2) * 8 + (r % 2) * 4;
            if (FAST) {
                const uint add = (sb - 1) << 7;
                const uint2 b0 = pairs[c4 & 255], b1 = pairs[c4 >> 8];
                const uint v0 = b0.x + (b0.y & (add | (add << 16)));
                const uint v1 = b1.x + (b1.y & (add | (add << 16)));
                ct_b[e] = as_type<bfloat16_t>(ushort(v0));
                ct_b[e + 1] = as_type<bfloat16_t>(ushort(v0 >> 16));
                ct_b[e + 2] = as_type<bfloat16_t>(ushort(v1));
                ct_b[e + 3] = as_type<bfloat16_t>(ushort(v1 >> 16));
            } else {
                for (short j = 0; j < 4; ++j) {
                    ct_b[e + j] = leo_fp4_ldexp((c4 >> (4 * j)) & 15, sb);
                }
            }
        }
        for (short ht = 0; ht < HT; ++ht) {
            const threadgroup bfloat16_t* a0 = qs + (ht * 16 + fm) * QSTRIDE + fn * 8 + s * 4;
            const threadgroup bfloat16_t* a1 = a0 + 8 * QSTRIDE;
            for (short j = 0; j < 4; ++j) {
                ct_a[j] = a0[j];
                ct_a[4 + j] = a1[j];
            }
            if (ht == 0) {
                op.run(ct_a, ct_b, c0);
            } else {
                op.run(ct_a, ct_b, c1);
            }
        }
    }
}
