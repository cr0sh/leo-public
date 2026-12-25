
    // simdgroup s computes expert slot s (s == TOPK: shared expert) for 4 output rows; the
    // per-expert bf16 outputs are then summed in slot order, as in the serial formulation.
    threadgroup float part[(TOPK + 1) * 4];
    const uint lane = thread_index_in_simdgroup, slot = simdgroup_index_in_threadgroup;
    const uint row0 = threadgroup_position_in_grid.x * 4;
    if (slot <= uint(TOPK)) {
        float acc[4];
        const device float* hrow = hq + slot * INTER;
        if (slot < uint(TOPK)) {
            const uint e = uint(idx[slot]);
            R2_ROWS(INTER, 4, w2 + size_t(e) * DIM * R2_WPR(INTER), s2p + size_t(e) * DIM * R2_SPR(INTER), b2p + size_t(e) * DIM * R2_SPR(INTER), row0, R2_H + slot * INTER, lane, acc);
        } else {
            S2_ROWS(INTER, 4, sw2, ss2, sb2, row0, hrow, lane, acc);
        }
        if (lane < 4) part[slot * 4 + lane] = float(bfloat16_t(acc[lane]));   // each expert's w2 output is bf16
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot == 0 && lane < 4) {
        float total = 0.0f;
        for (int s = 0; s <= TOPK; ++s) total += part[s * 4 + lane];
        out[row0 + lane] = bfloat16_t(total);
    }
