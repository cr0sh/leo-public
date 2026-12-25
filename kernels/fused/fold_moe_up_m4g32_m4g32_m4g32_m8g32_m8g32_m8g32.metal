
    threadgroup int chosen[8];
    threadgroup float hblock[64];
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    if (threadgroup_position_in_grid.y < uint(TOPK)) topk_select<NE, TOPK>(scores, bias, chosen, tid);
    const uint slot = threadgroup_position_in_grid.y;           // 0..TOPK-1 routed, TOPK shared
    // routing weights (unbiased scores, normalized, scaled) -- identical in every threadgroup
    float wsum = 0.0f;
    if (threadgroup_position_in_grid.y < uint(TOPK)) for (int j = 0; j < TOPK; ++j) wsum += scores[chosen[j]];
    const float rw = slot < uint(TOPK) ? scores[chosen[slot]] / (wsum + 1e-20f) * route_scale[0] : 1.0f;
    if (tid == 0 && threadgroup_position_in_grid.x == 0 && slot == 0)
        for (int j = 0; j < TOPK; ++j) {
            out_idx[j] = chosen[j];
            out_w[j] = scores[chosen[j]] / (wsum + 1e-20f) * route_scale[0];
        }
    float g4[2], u4[2];
    const uint row0 = threadgroup_position_in_grid.x * 64 + sg * 2;
    if (slot < uint(TOPK)) {
        const uint e = uint(chosen[slot]);
        R1_ROWS(DIM, 2, w1 + size_t(e) * INTER * R1_WPR(DIM), s1p + size_t(e) * INTER * R1_SPR(DIM), b1p + size_t(e) * INTER * R1_SPR(DIM), row0, R1_X, lane, g4);
        R3_ROWS(DIM, 2, w3 + size_t(e) * INTER * R3_WPR(DIM), s3p + size_t(e) * INTER * R3_SPR(DIM), b3p + size_t(e) * INTER * R3_SPR(DIM), row0, R1_X, lane, u4);
    } else {
        S1_ROWS(DIM, 2, sw1, ss1, sb1, row0, xq, lane, g4);
        S3_ROWS(DIM, 2, sw3, ss3, sb3, row0, xq, lane, u4);
    }
    if (lane < 2) {
        float gate = float(bfloat16_t(g4[lane])), up = float(bfloat16_t(u4[lane]));   // bf16 GEMM outputs
        if (limit[0] > 0.0f) { up = clamp(up, -limit[0], limit[0]); gate = min(gate, limit[0]); }
        float h = gate / (1.0f + metal::precise::exp(-gate)) * up;               // F.silu(gate) * up
        if (slot < uint(TOPK)) h = rw * h;                                       // weights * x
        hblock[sg * 2 + lane] = float(bfloat16_t(h));                            // x.to(dtype)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2) {   // act_quant per 32-row block (the w2 input's quantization group)
        const float v = hblock[sg * 32 + lane];
        const uint at = slot * INTER + threadgroup_position_in_grid.x * 64 + sg * 32 + lane;
#if R2_OQH
        if (slot < uint(TOPK)) hb[at] = bfloat16_t(v);   // oQh w2 reads it rotated, unquantized
        else
#endif
        hq[at] = act_quant_value(v, act_scale(max(simd_max(abs(v)), 1e-4f)));
    }
