    // Threadgroup (c, rb): the shared expert's up on moe_up_nb's rows for rows c * CS .. + CS - 1 (the last column of an
    // odd row count: its one row) on inter rows rb * 32 .. + 31.
    static_assert(CS == 2, "a column holds two rows or the last one");
    threadgroup float hblock[CS][32];
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const int c = int(threadgroup_position_in_grid.x);
    const uint rb = threadgroup_position_in_grid.y;
    if ((c + 1) * CS <= xq_shape[0] / DIM)
        shared_up_rows_chunk<DIM, INTER, CS>(sw1, ss1, sb1, sw3, ss3, sb3, xq, uint(c * CS), limit[0], rb, lane, sg,
                                             hblock, hqs);
    else
        shared_up_rows_chunk<DIM, INTER, 1>(sw1, ss1, sb1, sw3, ss3, sb3, xq, uint(c * CS), limit[0], rb, lane, sg,
                                            hblock, hqs);
