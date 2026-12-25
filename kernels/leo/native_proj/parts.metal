
    // For the tests only: the unrounded parts of N rows of the operand x [32, G K] times w [G NG, K], as the other
    // kernels add them: parts [N, KS, G NG].
    threadgroup float red[KS * M * leo_native::NT];
    const int ks = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup);
    const int first = int(threadgroup_position_in_grid.x) * leo_native::NT;
    const int row0 = int(threadgroup_position_in_grid.y) * M, col = first / NG * K;
    leo_native::product<K, G * K, M, KT, KS>(x + row0 * (G * K) + col, xs + (row0 * (G * K) + col) / 32,
                                             (const device uchar*)w + size_t(first) * K,
                                             s + size_t(first) * (K / 32), ks, red);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int m = 0; m < M && row0 + m < rows[0]; ++m)
        parts[(size_t(row0 + m) * KS + ks) * (G * NG) + first + lane] = red[(ks * M + m) * leo_native::NT + lane];
