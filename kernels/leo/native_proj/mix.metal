
    // leo_verify_mix_final_parts, its act_quant output written as the operand xq [32, DIM], xqs [32, DIM / 32] of wq_a and
    // wkv.
    const uint BROW = threadgroup_position_in_grid.y;
    auto partial = partial_all + size_t(BROW) * size_t(NPART * (MIX + 2));
    auto y = y_all + size_t(BROW) * size_t(DIM);
    auto xn = xn_all + size_t(BROW) * size_t(DIM);

    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup, tg = threadgroup_position_in_grid.x;
    threadgroup float mixes[MIX + 1];
    threadgroup float coef[MIX];
    threadgroup float rs[1];
    if (tg == 0) {
        // Load the constants first so their latency overlaps the partial sums.
        const float e0 = eps[0], he = hc_eps[0], sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];
        const uint l = lane & 15u, j = l >> 2, k = l & 3u;
        const float b0 = base[lane & 3u], b1 = base[HC + (lane & 3u)], b2 = base[2 * HC + l];
        // partial dot products -> mixes: simdgroup r sums column r over the NPART threadgroup
        // partials (fp32, order free: F.linear's accumulation in the reference)
        if (sg <= uint(MIX)) {
            float t = 0.0f;
            for (uint p = lane; p < uint(NPART); p += 32) t += partial[sg * NPART + p];
            t = simd_sum(t);
            if (lane == 0) mixes[sg] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            // mixes = F.linear(x, hc_fn) * rsqrt(mean(x^2) + norm_eps)
            const float r = rsqrt_mean_eps(mixes[MIX], float(HC * DIM), e0);
            // kernel.py hc_split_sinkhorn with one lane per comb element (lane & 15 = j * HC + k;
            // lanes 16..31 mirror 0..15). The 4-term row / column sums are T.reduce_sum in the
            // reference (order free); here they are xor-butterfly sums, |error| <= gamma_4 * sum.
            // Every other operation is the reference's, in its order.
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
        if (tid < uint(MIX)) {
            const int NR = y_all_shape[0] / DIM;  // the block's rows
            const uint at = tid < uint(HC) ? BROW * HC + tid
                : tid < uint(2 * HC) ? NR * HC + BROW * HC + (tid - HC)
                : 2 * NR * HC + BROW * (MIX - 2 * HC) + (tid - 2 * HC);
            mix_out[at] = coef[tid];
        }
        return;
    }
    // RMSNorm(norm_w) of hc_pre -> bf16, then act_quant
    const uint d = (tg - 1) * TPG + tid;
    const float e0 = eps[0], w = float(norm_w[d]), yv = float(y[d]);
    if (sg == 0) {
        float t = 0.0f;
        for (uint p = lane; p < uint(NPART); p += 32) t += partial[(MIX + 1) * NPART + p];
        t = simd_sum(t);
        if (lane == 0) rs[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = rsqrt_mean_eps(rs[0], float(DIM), e0);
    const float xb = float(bfloat16_t(w * (yv * r)));
    xn[d] = bfloat16_t(xb);
    // act_quant groups of 32 = one simdgroup
    const float s = act_scale(max(simd_max(abs(xb)), 1e-4f));
    leo_native::store_operand(xq, xqs, DIM, int(BROW), rows[0], int(d), lane, act_quant_value(xb, s));
