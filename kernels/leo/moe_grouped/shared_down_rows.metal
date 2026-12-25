    // Threadgroup (r, c): dim rows r * 8 .. + 7 (simdgroup sg: 4 rows) of rows c * CS .. + CS - 1 (the last column of
    // an odd row count: its one row): the shared expert's down on moe_down_shared_nb's rows, unrounded.
    static_assert(CS == 2, "a column holds two rows or the last one");
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
    const int c = int(threadgroup_position_in_grid.y);
    if ((c + 1) * CS <= hqs_shape[0] / INTER)
        shared_down_rows_chunk<DIM, INTER, CS>(sw2, ss2, sb2, hqs, uint(c * CS), row0, lane, sd);
    else
        shared_down_rows_chunk<DIM, INTER, 1>(sw2, ss2, sb2, hqs, uint(c * CS), row0, lane, sd);
