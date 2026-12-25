
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
    if (row0 >= uint(NA + NB_ROWS)) return;
    float acc[4 * NB];
    if (row0 >= uint(NA)) {
        B_ROWS_NB(K, 4, NB, wb, sb, bb, row0 - NA, x, uint(K), lane, acc);
        if (lane < 4) for (int b = 0; b < NB; ++b) yb[b * NB_ROWS + row0 - NA + lane] = bfloat16_t(acc[lane * NB + b]);
    } else {
        A_ROWS_NB(K, 4, NB, wa, sa, ba, row0, x, uint(K), lane, acc);
        if (lane < 4) for (int b = 0; b < NB; ++b) ya[b * NA + row0 + lane] = bfloat16_t(acc[lane * NB + b]);
    }
