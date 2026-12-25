
    threadgroup int chosen[8];
    threadgroup float hblock[NB][32];
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint ys = threadgroup_position_in_grid.x, rb = threadgroup_position_in_grid.y;
    const uint row0 = rb * 32 + sg * 4;
    if (ys < uint(NB * TOPK)) {
        const uint b = ys / TOPK, slot = ys % TOPK;
        const device float* sc_b = scores + b * NE;
        topk_select<NE, TOPK>(sc_b, bias, chosen, tid);
        float wsum = 0.0f;
        for (int j = 0; j < TOPK; ++j) wsum += sc_b[chosen[j]];
        const float rw = sc_b[chosen[slot]] / (wsum + 1e-20f) * route_scale[0];
        if (tid == 0 && rb == 0 && slot == 0)
            for (int j = 0; j < TOPK; ++j) {
                out_idx[b * TOPK + j] = chosen[j];
                out_w[b * TOPK + j] = sc_b[chosen[j]] / (wsum + 1e-20f) * route_scale[0];
            }
        const uint e = uint(chosen[slot]);
        float g4[4], u4[4];
        R1_ROWS(DIM, 4, w1 + size_t(e) * INTER * R1_WPR(DIM), s1p + size_t(e) * INTER * R1_SPR(DIM), b1p + size_t(e) * INTER * R1_SPR(DIM), row0, R1_X + b * DIM, lane, g4);
        R3_ROWS(DIM, 4, w3 + size_t(e) * INTER * R3_WPR(DIM), s3p + size_t(e) * INTER * R3_SPR(DIM), b3p + size_t(e) * INTER * R3_SPR(DIM), row0, R1_X + b * DIM, lane, u4);
        if (lane < 4) {
            float gate = float(bfloat16_t(g4[lane])), up = float(bfloat16_t(u4[lane]));
            if (limit[0] > 0.0f) { up = clamp(up, -limit[0], limit[0]); gate = min(gate, limit[0]); }
            float h = gate / (1.0f + metal::precise::exp(-gate)) * up;
            h = rw * h;
            hblock[0][sg * 4 + lane] = float(bfloat16_t(h));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float v = hblock[0][lane];
            const uint at = (b * TOPK + slot) * INTER + rb * 32 + lane;
#if R2_OQH
            hb[at] = bfloat16_t(v);
#else
            hq[at] = act_quant_value(v, act_scale(max(simd_max(abs(v)), 1e-4f)));
#endif
        }
    } else {
        float g4[4 * NB], u4[4 * NB];
        S1_ROWS_NB(DIM, 4, NB, sw1, ss1, sb1, row0, xq, uint(DIM), lane, g4);
        S3_ROWS_NB(DIM, 4, NB, sw3, ss3, sb3, row0, xq, uint(DIM), lane, u4);
        if (lane < 4)
            for (int b = 0; b < NB; ++b) {
                float gate = float(bfloat16_t(g4[lane * NB + b])), up = float(bfloat16_t(u4[lane * NB + b]));
                if (limit[0] > 0.0f) { up = clamp(up, -limit[0], limit[0]); gate = min(gate, limit[0]); }
                hblock[b][sg * 4 + lane] = float(bfloat16_t(gate / (1.0f + metal::precise::exp(-gate)) * up));
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint v = sg; v < uint(NB); v += 8) {
            const float y = hblock[v][lane];
            const float s = act_scale(max(simd_max(abs(y)), 1e-4f));
            hqs[v * INTER + rb * 32 + lane] = act_quant_value(y, s);
        }
    }
