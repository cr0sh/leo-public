    // Threadgroup (c, rb): the shared expert's up on moe_up_nb_mma's tiles for rows c * 16 .. + 15 (the last
    // column: the remaining rows) on inter rows rb * 32 .. + 31.
    constexpr int SC = NB < 16 ? NB : 16, FULL = NB / SC, REM = NB - FULL * SC;
    // red[t] holds 2 * KS * 64 floats (the most fp8_mma16 takes); tg_g / tg_u one 8-row column tile each
    threadgroup float red[4][2 * 2 * 64], tg_g[2][4][64], tg_u[2][4][64], hblock[SC][32];
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_index_in_threadgroup;
    const int c = int(threadgroup_position_in_grid.x);
    const uint rb = threadgroup_position_in_grid.y;
    if (c < FULL)
        shared_up_chunk<DIM, INTER, SC>(sw1, ss1, sb1, sw3, ss3, sb3, xq, uint(c * SC), limit[0], rb, lane, sg, tid,
                                        red, tg_g, tg_u, hblock, hqs);
    else
        shared_up_chunk<DIM, INTER, (REM > 0 ? REM : 1)>(sw1, ss1, sb1, sw3, ss3, sb3, xq, uint(FULL * SC), limit[0],
                                                         rb, lane, sg, tid, red, tg_g, tg_u, hblock, hqs);
