
// Helpers of the verify's folded hyper-connection mix (kernels/leo/verify_fold: pair.metal, gate.metal), appended to
// the census decode_helpers.h.

// Column `col` of one token row's threadgroup partials ([columns][NPART]) summed by one simdgroup, as mix_final sums it.
template <int NPART, typename P>
inline float mix_column(P partial, uint col, uint lane) {
    float t = 0.0f;
    for (uint p = lane; p < uint(NPART); p += 32) t += partial[col * NPART + p];
    return simd_sum(t);
}

// The Sinkhorn threadgroup of token row `b`: leo_verify_mix_final_parts' coefficients of that row from its partials,
// written to mix_out in the parts layout [pre of every row | post of every row | comb of every row]. It has
// threadgroup barriers: every thread of the threadgroup must call it.
template <int HC, int DIM, int MIX, int NPART, int ITERS, int NR, typename P, typename S, typename B, typename E>
inline void sinkhorn_row(P partial, S scale, B base, E eps, E hc_eps, device float* mix_out, uint b,
                         uint tid, uint lane, uint sg, threadgroup float* mixes, threadgroup float* coef) {
    static_assert(HC == 4, "lane layout assumes hc_mult == 4");
    // Load the constants first so their latency overlaps the partial sums.
    const float e0 = eps[0], he = hc_eps[0], sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];
    const uint l = lane & 15u, j = l >> 2, k = l & 3u;
    const float b0 = base[lane & 3u], b1 = base[HC + (lane & 3u)], b2 = base[2 * HC + l];
    if (sg <= uint(MIX)) {
        const float t = mix_column<NPART>(partial, sg, lane);
        if (lane == 0) mixes[sg] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float r = rsqrt_mean_eps(mixes[MIX], float(HC * DIM), e0);
        if (lane < uint(HC)) {
            const float z = mixes[lane] * r * sc0 + b0;
            coef[lane] = 1.0f / (1.0f + metal::precise::exp(-z)) + he;
            const float z2 = mixes[lane + HC] * r * sc1 + b1;
            coef[HC + lane] = 2.0f * (1.0f / (1.0f + metal::precise::exp(-z2)));
        }
        float c = mixes[2 * HC + l] * r * sc2 + b2;
        float mrow = max(c, simd_shuffle_xor(c, 1u));
        mrow = max(mrow, simd_shuffle_xor(mrow, 2u));
        c = metal::precise::exp(c - mrow);
        float srow = c + simd_shuffle_xor(c, 1u);
        srow = srow + simd_shuffle_xor(srow, 2u);
        c = c / srow + he;
        float scol = c + simd_shuffle_xor(c, 4u);
        scol = scol + simd_shuffle_xor(scol, 8u);
        c = c / (scol + he);
        for (int it = 0; it < ITERS - 1; ++it) {
            srow = c + simd_shuffle_xor(c, 1u);
            srow = srow + simd_shuffle_xor(srow, 2u);
            c = c / (srow + he);
            scol = c + simd_shuffle_xor(c, 4u);
            scol = scol + simd_shuffle_xor(scol, 8u);
            c = c / (scol + he);
        }
        if (lane < 16u) coef[2 * HC + j * HC + k] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(MIX)) {
        const uint at = tid < uint(HC) ? b * HC + tid
            : tid < uint(2 * HC) ? NR * HC + b * HC + (tid - HC)
            : 2 * NR * HC + b * (MIX - 2 * HC) + (tid - 2 * HC);
        mix_out[at] = coef[tid];
    }
}
