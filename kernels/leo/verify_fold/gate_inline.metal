
    // gate.metal without the normed rows in threadgroup memory: each lane makes the values of its dots, and of its
    // act_quant groups, from y, norm_w and the row's inverse root mean square where it needs them.
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup, tgx = threadgroup_position_in_grid.x;
    static_assert(TPG / 32 > MIX && NR <= TPG / 32, "one simdgroup per mixing column and per token row");
    threadgroup float mixes[MIX + 1];
    threadgroup float coef[MIX];
    threadgroup float pdot[TPG / 32][NR];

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
    float r[NR];
    for (int b = 0; b < NR; ++b) r[b] = rsqrt_mean_eps(mixes[b], float(DIM), eps[0]);
    const uint part = sg % KS;
    const uint row = tgx * (TPG / 32 / KS) + sg / KS;
    if (row < uint(NE)) {
        float dot[NR];
        for (int b = 0; b < NR; ++b) dot[b] = 0.0f;
        const device bfloat16_t* wr = w + row * DIM;
        for (uint k = part * (DIM / KS) + lane * 8; k < (part + 1) * (DIM / KS); k += 256) {
            const float4 w0 = float4(*(const device packed_bfloat4*)(wr + k));
            const float4 w1 = float4(*(const device packed_bfloat4*)(wr + k + 4));
            const float4 n0 = float4(*(const device packed_bfloat4*)(norm_w + k));
            const float4 n1 = float4(*(const device packed_bfloat4*)(norm_w + k + 4));
            for (int b = 0; b < NR; ++b) {
                const device bfloat16_t* yb = y + b * DIM;
                const float4 y0 = float4(*(const device packed_bfloat4*)(yb + k));
                const float4 y1 = float4(*(const device packed_bfloat4*)(yb + k + 4));
                const float s = r[b];
                float4 a0, a1;
                a0.x = float(bfloat16_t(n0.x * (y0.x * s))); a0.y = float(bfloat16_t(n0.y * (y0.y * s)));
                a0.z = float(bfloat16_t(n0.z * (y0.z * s))); a0.w = float(bfloat16_t(n0.w * (y0.w * s)));
                a1.x = float(bfloat16_t(n1.x * (y1.x * s))); a1.y = float(bfloat16_t(n1.y * (y1.y * s)));
                a1.z = float(bfloat16_t(n1.z * (y1.z * s))); a1.w = float(bfloat16_t(n1.w * (y1.w * s)));
                dot[b] += a0.x * w0.x; dot[b] += a0.y * w0.y; dot[b] += a0.z * w0.z; dot[b] += a0.w * w0.w;
                dot[b] += a1.x * w1.x; dot[b] += a1.y * w1.y; dot[b] += a1.z * w1.z; dot[b] += a1.w * w1.w;
            }
        }
        for (int b = 0; b < NR; ++b) {
            const float dp = simd_sum(dot[b]);
            if (lane == 0) pdot[sg][b] = dp;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row < uint(NE) && part == 0 && lane == 0) {
        for (int b = 0; b < NR; ++b) {
            float d = 0.0f;
            for (uint p = 0; p < KS; ++p) d += pdot[sg + p][b];
            const float raw = d / temp[0];
            // torch F.softplus: x above threshold 20, else log1p(exp(x)) (accurate for tiny exp(x)).
            const float ye = metal::precise::exp(raw);
            const float sp = raw > 20.0f ? raw
                : (ye < 1e-4f ? ye * (1.0f - ye * (0.5f - ye * (1.0f / 3.0f))) : metal::precise::log(1.0f + ye));
            scores[b * NE + row] = metal::precise::sqrt(sp);
        }
    }
    // act_quant(xn) for the expert GEMMs: groups of 32, one simdgroup each, dealt out over the matrix threadgroups.
    for (uint g = sg * MATRIX_TG + tgx; g < uint(NR * (DIM / 32)); g += MATRIX_TG * (TPG / 32)) {
        const uint b = g / (DIM / 32), d = g % (DIM / 32) * 32 + lane;
        const float v = float(bfloat16_t(float(norm_w[d]) * (float(y[b * DIM + d]) * r[b])));
        const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
        xq[g * 32 + lane] = act_quant_value(v, s);
    }
