
    // The shared expert's down: N rows of the operand x [32, INTER] times w2 [DIM, INTER], every sum fp32 and unrounded:
    // combine.metal rounds and adds it. Threadgroup (n, m): dim rows 32 n .., rows M m ..
    threadgroup float red[KS * M * leo_native::NT];
    const int ks = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup);
    const int first = int(threadgroup_position_in_grid.x) * leo_native::NT;
    const int row0 = int(threadgroup_position_in_grid.y) * M;
    leo_native::product<INTER, INTER, M, KT, KS>(x + row0 * INTER, xs + row0 * (INTER / 32),
                                                 (const device uchar*)sw2 + size_t(first) * INTER,
                                                 ss2 + size_t(first) * (INTER / 32), ks, red);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int m = ks; m < M && row0 + m < rows[0]; m += KS)
        sd[size_t(row0 + m) * DIM + first + lane] = leo_native::total<M, KS>(red, m, lane);
