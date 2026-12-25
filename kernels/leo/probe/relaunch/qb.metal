
    const uint lane = thread_index_in_simdgroup;
    static_assert(ROWS / 2 * NB <= 32, "a lane per RoPE pair and request");
    const uint first = (threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup) * ROWS * PASSES;
    for (uint row0 = first; row0 < min(first + ROWS * PASSES, uint(N)); row0 += ROWS) {
        float acc[ROWS * NB];
        W_ROWS_NB(K, ROWS, NB, w, sc, bi, row0, x, uint(K), lane, acc);
        if (lane < uint(ROWS / 2 * NB)) {
            const uint b = lane / (ROWS / 2), pr = lane % (ROWS / 2);      // request b, RoPE pair (row0 + 2 pr, +1)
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
    }
