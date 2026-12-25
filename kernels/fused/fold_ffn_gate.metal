
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup, tgx = threadgroup_position_in_grid.x;
    static_assert(TPG / 32 > MIX, "one simdgroup per mixing column in the sinkhorn threadgroup");
    threadgroup float mixes[MIX + 1];
    threadgroup float coef[MIX];
    threadgroup bfloat16_t xn_tg[DIM];
    threadgroup float pdot[TPG / 32];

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

    for (uint d = tid; d < uint(DIM); d += TPG) xn_tg[d] = XN_VALUE(d);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint part = sg % KS;
    const uint row = tgx * (TPG / 32 / KS) + sg / KS;
    if (row < uint(NE)) {
        float dot = 0.0f;
        const device bfloat16_t* wr = w + row * DIM;
        for (uint k = part * (DIM / KS) + lane * 8; k < (part + 1) * (DIM / KS); k += 256) {
            const float4 w0 = float4(*(const device packed_bfloat4*)(wr + k));
            const float4 w1 = float4(*(const device packed_bfloat4*)(wr + k + 4));
            const float4 a0 = float4(*(const threadgroup packed_bfloat4*)(xn_tg + k));
            const float4 a1 = float4(*(const threadgroup packed_bfloat4*)(xn_tg + k + 4));
            dot += a0.x * w0.x; dot += a0.y * w0.y; dot += a0.z * w0.z; dot += a0.w * w0.w;
            dot += a1.x * w1.x; dot += a1.y * w1.y; dot += a1.z * w1.z; dot += a1.w * w1.w;
        }
        const float dp = simd_sum(dot);
        if (lane == 0) pdot[sg] = dp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row < uint(NE) && part == 0 && lane == 0) {
        float d = 0.0f;
        for (uint p = 0; p < KS; ++p) d += pdot[sg + p];
        const float raw = d / temp[0];
        // torch F.softplus: x above threshold 20, else log1p(exp(x)) (accurate for tiny exp(x)).
        const float ye = metal::precise::exp(raw);
        const float sp = raw > 20.0f ? raw
            : (ye < 1e-4f ? ye * (1.0f - ye * (0.5f - ye * (1.0f / 3.0f))) : metal::precise::log(1.0f + ye));
        scores[row] = metal::precise::sqrt(sp);
    }
    // act_quant(xn) for the expert GEMMs: groups of 32, spread over the gate threadgroups.
    for (uint g = tgx * (TPG / 32) + sg; g < uint(DIM / 32); g += SINKHORN_TG * (TPG / 32)) {
        const float v = float(xn_tg[g * 32 + lane]);
        const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
        xq[g * 32 + lane] = act_quant_value(v, s);
    }
