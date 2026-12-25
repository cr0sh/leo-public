
    // Threadgroups 0 .. MATRIX_TG - 1: one output row of wq_a, then wkv, per simdgroup, for all NR token rows from
    // one weight read. Threadgroup MATRIX_TG + b: the Sinkhorn coefficients of token row b.
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup, tgx = threadgroup_position_in_grid.x;
    static_assert(TPG / 32 > MIX && NR <= TPG / 32, "one simdgroup per mixing column and per token row");
    static_assert((2 * MIX + 1) * 4 + NR * DIM * 2 <= 32768, "threadgroup memory");
    threadgroup float mixes[MIX + 1];
    threadgroup float coef[MIX];
    threadgroup bfloat16_t xq[NR * DIM];

    if (tgx >= MATRIX_TG) {
        const uint b = tgx - MATRIX_TG;
        sinkhorn_row<HC, DIM, MIX, NPART, ITERS, NR>(partial + size_t(b) * size_t(NPART * (MIX + 2)), scale, base, eps,
                                                     hc_eps, mix_out, b, tid, lane, sg, mixes, coef);
        return;
    }

    if (sg < uint(NR)) {
        const float t = mix_column<NPART>(partial + size_t(sg) * size_t(NPART * (MIX + 2)), MIX + 1, lane);
        if (lane == 0) mixes[sg] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0; b < uint(NR); ++b) {
        const float r = rsqrt_mean_eps(mixes[b], float(DIM), eps[0]);
        for (uint d = tid; d < uint(DIM); d += TPG) {
            const uint at = b * DIM + d;
            const float xb = float(bfloat16_t(float(norm_w[d]) * (float(y[at]) * r)));
            // each 1024-element chunk of xn has one writer: matrix threadgroup at / 1024
            if (WRITE_XN && at / 1024 == tgx) xn[at] = bfloat16_t(xb);
            // act_quant groups of 32 = one simdgroup (d = 32 sg + lane + TPG i)
            const float s = act_scale(max(simd_max(abs(xb)), 1e-4f));
            xq[at] = bfloat16_t(act_quant_value(xb, s));   // exact: act_quant_value rounds to bf16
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
