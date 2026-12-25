
    constexpr int TPG = HT / 8 * SL * 32;
    constexpr int NSG = TPG / 32;
    constexpr int CHAINS = HT / 8 * 8 * 4;                 // head groups x 8 tiles x 4 quarters
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint query = threadgroup_position_in_grid.y;
    const uint head0 = threadgroup_position_in_grid.x * HT;
    const int H = meta[0], W = meta[1], C = meta[2], NW = meta[3], NC = meta[4];
    const int count = W + C, NB = (count + 63) / 64;
    const uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint fn = (((lane >> 2) & 2) << 1) + ((lane & 1) << 1);
    threadgroup float dots[CHAINS * 64];
    threadgroup float sblock[HT * 64];
    threadgroup float probability[HT * 64], praw[HT * 64];
    threadgroup int rowidx[64];
    threadgroup float running_max[HT], block_max[HT], correction[HT], den_block[HT], den_run[HT];
    if (tid < uint(HT)) { running_max[tid] = -1e30f; den_run[tid] = 0.0f; }
    const uint hg = sg / SL, slice = sg % SL;              // PV role
    const uint head = head0 + hg * 8 + fm;
    simdgroup_matrix<float, 8, 8> acc[D / (8 * SL)], pv[D / (8 * SL)];
    _Pragma("unroll") for (int v = 0; v < D / (8 * SL); ++v) {
        acc[v].thread_elements()[0] = 0.0f; acc[v].thread_elements()[1] = 0.0f;
    }
    for (int b = 0; b < NB; ++b) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64) {
            const int j = b * 64 + int(tid);
            const bool compressed = j >= W;
            const int row = j >= count ? -1 : compressed ? ci[query * C + j - W] : wi[query * W + j];
            const bool ok = row >= 0 && row < (compressed ? NC : NW);
            rowidx[tid] = ok ? (compressed ? NW + row : row) : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // ---- score chains: chain = (head group, tile, quarter) ----
        for (uint chain = sg; chain < uint(CHAINS); chain += NSG) {
            const uint cg = chain / 32, tile = (chain / 4) % 8, quarter = chain % 4;
            const uint chead = head0 + cg * 8 + fm;
            const int r0 = rowidx[tile * 8 + fn], r1 = rowidx[tile * 8 + fn + 1];
            simdgroup_matrix<float, 8, 8> score, a, bm;
            score.thread_elements()[0] = 0.0f; score.thread_elements()[1] = 0.0f;
            for (int k = quarter * (D / 4); k < int(quarter + 1) * (D / 4); k += 8) {
                a.thread_elements()[0] = chead < uint(H) ? float(q[(query * H + chead) * D + k + fn]) : 0.0f;
                a.thread_elements()[1] = chead < uint(H) ? float(q[(query * H + chead) * D + k + fn + 1]) : 0.0f;
                bm.thread_elements()[0] = r0 >= 0 ? float(kv[size_t(r0) * D + k + fm]) : 0.0f;
                bm.thread_elements()[1] = r1 >= 0 ? float(kv[size_t(r1) * D + k + fm]) : 0.0f;
                simdgroup_multiply_accumulate(score, a, bm, score);
            }
            dots[chain * 64 + fm * 8 + fn] = score.thread_elements()[0];
            dots[chain * 64 + fm * 8 + fn + 1] = score.thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < uint(HT * 64); i += TPG) {
            const uint hh = i / 64, key = i % 64, tile = key / 8, r = key % 8;
            const uint base = (((hh / 8) * 8 + tile) * 4) * 64 + (hh % 8) * 8 + r;
            float sum = dots[base] + dots[base + 64] + dots[base + 128] + dots[base + 192];
            sblock[hh * 64 + key] = (rowidx[key] >= 0 && head0 + hh < uint(H)) ? sum * scalep[0] : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(HT)) {
            float m = running_max[tid];
            for (int s = 0; s < 64; ++s) m = max(m, sblock[tid * 64 + s]);
            block_max[tid] = m;
            correction[tid] = exp(running_max[tid] - m);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < uint(HT * 64); i += TPG) {
            const uint hh = i / 64, key = i % 64;
            const float p = head0 + hh < uint(H) && rowidx[key] >= 0 ? exp(sblock[hh * 64 + key] - block_max[hh]) : 0.0f;
            praw[hh * 64 + key] = p;
            probability[hh * 64 + key] = float(bfloat16_t(p));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(HT)) {
            float total = 0.0f;
            for (uint key = 0; key < 64; ++key) total += praw[tid * 64 + key];
            den_block[tid] = total;
        }
        _Pragma("unroll") for (int v = 0; v < D / (8 * SL); ++v) {
            pv[v].thread_elements()[0] = 0.0f; pv[v].thread_elements()[1] = 0.0f;
        }
        simdgroup_matrix<float, 8, 8> a, bm;
        for (uint tile = 0; tile < 8; ++tile) {
            a.thread_elements()[0] = probability[(hg * 8 + fm) * 64 + tile * 8 + fn];
            a.thread_elements()[1] = probability[(hg * 8 + fm) * 64 + tile * 8 + fn + 1];
            const int r = rowidx[tile * 8 + fm];
            _Pragma("unroll") for (int v = 0; v < D / (8 * SL); ++v) {
                const uint d = slice * (D / SL) + v * 8 + fn;
                bm.thread_elements()[0] = r >= 0 ? float(kv[size_t(r) * D + d]) : 0.0f;
                bm.thread_elements()[1] = r >= 0 ? float(kv[size_t(r) * D + d + 1]) : 0.0f;
                simdgroup_multiply_accumulate(pv[v], a, bm, pv[v]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float corr = correction[hg * 8 + fm];
        _Pragma("unroll") for (int v = 0; v < D / (8 * SL); ++v) {
            acc[v].thread_elements()[0] = acc[v].thread_elements()[0] * corr + pv[v].thread_elements()[0];
            acc[v].thread_elements()[1] = acc[v].thread_elements()[1] * corr + pv[v].thread_elements()[1];
        }
        if (tid < uint(HT)) {
            den_run[tid] = den_run[tid] * correction[tid] + den_block[tid];
            running_max[tid] = block_max[tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (head < uint(H)) {
        const float denominator = den_run[hg * 8 + fm] + exp(float(sink[head]) - running_max[hg * 8 + fm]);
        _Pragma("unroll") for (int v = 0; v < D / (8 * SL); ++v) {
            const uint d = slice * (D / SL) + v * 8 + fn;
            out[(query * H + head) * D + d] = T(acc[v].thread_elements()[0] / denominator);
            out[(query * H + head) * D + d + 1] = T(acc[v].thread_elements()[1] / denominator);
        }
    }
