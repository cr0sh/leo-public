
    // Every threadgroup makes the mixed rows and their norms itself, then one output row of wq_a or wkv per simdgroup.
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup, tgx = threadgroup_position_in_grid.x;
    static_assert(NR <= TPG / 32, "one simdgroup per token row");
    static_assert(NR * 4 + NR * NPART * 8 + NR * DIM * 2 <= 32768, "threadgroup memory");
    threadgroup float mixes[NR];
    threadgroup float half_sums[NR * NPART * 2];
    threadgroup bfloat16_t xq[NR * DIM];

    // hc_pre(h, pre_in) -> bf16, and the squares of 32 dims in the lanes that mix_partial has them in
    for (uint b = 0; b < uint(NR); ++b) {
        for (uint d = tid; d < uint(DIM); d += TPG) {
            float y = 0.0f;
            for (uint j = 0; j < uint(HC); ++j) y += pre_in[b * HC + j] * float(res[(b * HC + j) * DIM + d]);
            const float xm = float(bfloat16_t(y));
            xq[b * DIM + d] = bfloat16_t(xm);
            const float s2 = simd_sum(xm * xm);
            if (lane == 0) half_sums[b * NPART * 2 + d / 32] = s2;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < uint(NR)) {
        // mix_column over the partials: a partial is the sum of its two halves
        float t = 0.0f;
        for (uint p = lane; p < uint(NPART); p += 32) {
            const uint at = (sg * NPART + p) * 2;
            t += half_sums[at] + half_sums[at + 1];
        }
        t = simd_sum(t);
        if (lane == 0) mixes[sg] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0; b < uint(NR); ++b) {
        const float r = rsqrt_mean_eps(mixes[b], float(DIM), eps[0]);
        for (uint d = tid; d < uint(DIM); d += TPG) {
            const uint at = b * DIM + d;
            const float xb = float(bfloat16_t(float(norm_w[d]) * (float(xq[at]) * r)));
            if (WRITE_XN && at / 1024 == tgx) xn[at] = bfloat16_t(xb);
            const float s = act_scale(max(simd_max(abs(xb)), 1e-4f));
            xq[at] = bfloat16_t(act_quant_value(xb, s));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = tgx * (TPG / 32) + sg;
    if (row >= uint(NA + NB_ROWS)) return;
    float acc[NR];
    if (row >= uint(NA)) {
        fp8_rows_nb<DIM, 1, NR>(wb, sb, row - NA, xq, uint(DIM), lane, acc);
        if (lane == 0) for (int b = 0; b < NR; ++b) yb[b * NB_ROWS + row - NA] = bfloat16_t(acc[b]);
    } else {
        fp8_rows_nb<DIM, 1, NR>(wa, sa, row, xq, uint(DIM), lane, acc);
        if (lane == 0) for (int b = 0; b < NR; ++b) ya[b * NA + row] = bfloat16_t(acc[b]);
    }
