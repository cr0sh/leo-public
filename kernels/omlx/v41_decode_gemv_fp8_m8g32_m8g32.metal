
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
    if (row0 >= uint(NA + NB)) return;
    float acc[4];
    if (row0 >= uint(NA)) {
        B_ROWS(K, 4, wb, sb, bb, row0 - NA, x, lane, acc);
        if (lane < 4) yb[row0 - NA + lane] = bfloat16_t(acc[lane]);
    } else {
        A_ROWS(K, 4, wa, sa, ba, row0, x, lane, acc);
        if (lane < 4) ya[row0 + lane] = bfloat16_t(acc[lane]);
    }
