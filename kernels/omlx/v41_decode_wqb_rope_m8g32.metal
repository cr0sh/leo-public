
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
    if (row0 >= uint(N)) return;
    float acc[4];
    W_ROWS(K, 4, w, sc, bi, row0, x, lane, acc);
    if (lane < 2) {
        // rows (row0 + 2*lane, +1) form one RoPE pair; GEMM output is bf16 first
        float a = float(bfloat16_t(acc[2 * lane])), b = float(bfloat16_t(acc[2 * lane + 1]));
        const uint d = (row0 + 2 * lane) % HD;
        if (d >= uint(HD - RD)) {
            const uint p = (d - (HD - RD)) / 2;
            const float cs = cosv[p], sn = sinv[p];
            const float ra = a * cs - b * sn, rb = a * sn + b * cs;
            a = ra; b = rb;
        }
        y[row0 + 2 * lane] = bfloat16_t(a);
        y[row0 + 2 * lane + 1] = bfloat16_t(b);
    }
