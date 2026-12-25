
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
    if (row0 >= uint(N)) return;
    float acc[4 * NB];
    W_ROWS_NB(K, 4, NB, w, sc, bi, row0, x, uint(K), lane, acc);
    if (lane < 2 * NB) {
        const uint b = lane / 2, pr = lane % 2;      // request b, RoPE pair (row0 + 2 pr, +1)
        float a = float(bfloat16_t(acc[(2 * pr) * NB + b])), c = float(bfloat16_t(acc[(2 * pr + 1) * NB + b]));
        const uint d = (row0 + 2 * pr) % HD;
        if (d >= uint(HD - RD)) {
            const uint p = (d - (HD - RD)) / 2;
            const float cs = cosv[b * (RD / 2) + p], sn = sinv[b * (RD / 2) + p];
            const float ra = a * cs - c * sn, rc = a * sn + c * cs;
            a = ra; c = rc;
        }
        y[b * N + row0 + 2 * pr] = bfloat16_t(a);
        y[b * N + row0 + 2 * pr + 1] = bfloat16_t(c);
    }
