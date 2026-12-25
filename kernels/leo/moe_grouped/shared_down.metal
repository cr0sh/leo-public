    // Threadgroup (r, c): dim rows r * 8 .. + 7 of rows c * 16 .. + 15 (the last column: the remaining rows): the
    // shared expert's down on moe_down_shared_nb_mma's tiles, unrounded (shared_down_chunk).
    constexpr int SC = NB < 16 ? NB : 16, FULL = NB / SC, REM = NB - FULL * SC;
    threadgroup float red[2 * 2 * 64], tile[2][64];
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_index_in_threadgroup;
    const uint r0 = threadgroup_position_in_grid.x * 8;
    const int c = int(threadgroup_position_in_grid.y);
    if (c < FULL)
        shared_down_chunk<DIM, INTER, SC>(sw2, ss2, sb2, hqs, uint(c * SC), r0, lane, sg, tid, red, tile, sd);
    else
        shared_down_chunk<DIM, INTER, (REM > 0 ? REM : 1)>(sw2, ss2, sb2, hqs, uint(FULL * SC), r0, lane, sg, tid, red,
                                                           tile, sd);
