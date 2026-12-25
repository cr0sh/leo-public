    threadgroup int chosen[8];
    const uint b = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup;
    const device float* sc_b = scores + b * NE;
    topk_select<NE, TOPK>(sc_b, bias, chosen, tid);
    if (tid == 0) {
        float wsum = 0.0f;
        for (int j = 0; j < TOPK; ++j) wsum += sc_b[chosen[j]];
        for (int j = 0; j < TOPK; ++j) {
            selected[b * TOPK + j] = chosen[j];
            routing[b * TOPK + j] = sc_b[chosen[j]] / (wsum + 1e-20f) * route_scale[0];
        }
    }
