
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup, tgx = threadgroup_position_in_grid.x;
    static_assert(TPG / 32 > MIX, "one simdgroup per mixing column in the sinkhorn threadgroup");
    threadgroup float mixes[MIX + 1];
    threadgroup float coef[MIX];
    threadgroup bfloat16_t xq_tg[DIM];

    if (tgx == SINKHORN_TG) {
        const float e0 = eps[0], he = hc_eps[0], sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];
        const uint l = lane & 15u, j = l >> 2, k = l & 3u;
        const float b0 = base[lane & 3u], b1 = base[HC + (lane & 3u)], b2 = base[2 * HC + l];
        if (sg <= uint(MIX)) {
            float t = 0.0f;
            for (uint p = lane; p < uint(NPART); p += 32) t += partial[sg * NPART + p];
            t = simd_sum(t);
            if (lane == 0) mixes[sg] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float r = rsqrt_mean_eps(mixes[MIX], float(HC * DIM), e0);
            static_assert(HC == 4, "lane layout assumes hc_mult == 4");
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
        if (tid < uint(MIX)) mix_out[tid] = coef[tid];
        return;
    }

    if (sg == 0) {
        float t = 0.0f;
        for (uint p = lane; p < uint(NPART); p += 32) t += partial[(MIX + 1) * NPART + p];
        t = simd_sum(t);
        if (lane == 0) mixes[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = rsqrt_mean_eps(mixes[0], float(DIM), eps[0]);
#define XN_VALUE(d) bfloat16_t(float(norm_w[d]) * (float(y[d]) * r))

    for (uint d = tid; d < uint(DIM); d += TPG) {
        const bfloat16_t xv = XN_VALUE(d);
        if (WRITE_XN && d / 1024 == tgx) xn[d] = xv;
        // act_quant groups of 32 = one simdgroup (d = 32 sg + lane + TPG i)
        const float xb = float(xv);
        const float s = act_scale(max(simd_max(abs(xb)), 1e-4f));
        xq_tg[d] = bfloat16_t(act_quant_value(xb, s));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = tgx * (TPG / 32) + sg;
    if (row >= uint(NA + NB)) return;
    float acc[1];
    if (row >= uint(NA)) {
        B_ROWS(K, 1, wb, sb, bb, row - NA, xq_tg, lane, acc);
        if (lane == 0) yb[row - NA] = bfloat16_t(acc[0]);
    } else {
        A_ROWS(K, 1, wa, sa, ba, row, xq_tg, lane, acc);
        if (lane == 0) ya[row] = bfloat16_t(acc[0]);
    }
