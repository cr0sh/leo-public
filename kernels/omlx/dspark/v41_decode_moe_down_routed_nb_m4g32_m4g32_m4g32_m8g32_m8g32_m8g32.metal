
    threadgroup float part[TOPK * 4];
    const uint lane = thread_index_in_simdgroup, slot = simdgroup_index_in_threadgroup;
    const uint b = threadgroup_position_in_grid.x, row0 = threadgroup_position_in_grid.y * 4;
    float acc[4];
    const uint e = uint(idx[b * TOPK + slot]);
    R2_ROWS(INTER, 4, w2 + size_t(e) * DIM * R2_WPR(INTER), s2p + size_t(e) * DIM * R2_SPR(INTER),
            b2p + size_t(e) * DIM * R2_SPR(INTER), row0, R2_H + (b * TOPK + slot) * INTER, lane, acc);
    if (lane < 4) part[slot * 4 + lane] = float(bfloat16_t(acc[lane]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot == 0 && lane < 4) {
        float total = 0.0f;
        for (int s = 0; s < TOPK; ++s) total += part[s * 4 + lane];
        partial[b * DIM + row0 + lane] = total;
    }
