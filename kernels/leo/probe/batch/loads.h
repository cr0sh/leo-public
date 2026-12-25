// The loads of the grouped `up` and `down` without their products: the same lanes load the same values in the same order and
// add the loaded words up: uint3(weight words, scale bytes, activation words).

// fp4_rows_mnv (moe_grouped.h): ROWS rows of M matrices, NV activation rows at x + xo[v].
typedef const device uint* leo_weights;
typedef const device uchar* leo_scale_bytes;
template <int K, int ROWS, int NV, int M>
inline uint3 leo_loads_fp4(thread const leo_weights* w, thread const leo_scale_bytes* s, uint row0,
                           const device float* x, thread const uint* xo, uint lane) {
    constexpr int NW = (K % 512 == 0) ? 2 : 1, STEP = 256 * NW, NS = (K + STEP - 1) / STEP;
    uint3 f = 0;
    for (int st = 0; st < NS; ++st) {
        const uint k = lane * 8 * NW + uint(st) * STEP;
        if (K % STEP != 0 && k >= uint(K)) break;
        for (int v = 0; v < NV; ++v)
            for (int i = 0; i < 8 * NW; ++i) f.z += as_type<uint>(x[xo[v] + k + i]);
        for (int m = 0; m < M; ++m)
            for (int r = 0; r < ROWS; ++r) {
                const device uint* wr = w[m] + size_t(row0 + r) * (K / 8) + k / 8;
                for (int q = 0; q < NW; ++q) f.x += wr[q];
                f.y += s[m][size_t(row0 + r) * (K / 32) + k / 32];
            }
    }
    return f;
}

// SIMD group `at`'s sums, and the read that chains the calls.
inline void leo_emit(device uint* out, uint at, uint lane, uint3 f, uint chained) {
    const uint4 sums = uint4(simd_sum(f.x), simd_sum(f.y), simd_sum(f.z), chained);
    if (lane == 0) *reinterpret_cast<device uint4*>(out + 4 * at) = sums;
}
