
    const uint REQ = threadgroup_position_in_grid.z;
    const device int* meta = meta_all + REQ * 8;
    if (int(threadgroup_position_in_grid.y) >= meta[4]) return;
    const size_t cmax = size_t(meta[6]), nbmax = size_t(meta[7]);
    auto window = window_all + size_t(REQ) * size_t(WSTRIDE);
    auto pooled = pooled_all + size_t(meta[5]) * size_t(D / 2 + D / 16);
    auto wi = wi_all + size_t(REQ) * size_t(WIS);
    auto ci = ci_all + size_t(REQ) * cmax;

    auto q = q_all + size_t(REQ) * size_t(H * D);
    auto S = S_all + size_t(REQ) * size_t(H) * nbmax * 64;
    auto BMAX = BMAX_all + size_t(REQ) * size_t(H) * nbmax;

    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint hg = threadgroup_position_in_grid.x, b = threadgroup_position_in_grid.y;
    const int W = meta[0], C = meta[1], NW = meta[2], NC = meta[3], NB = meta[4];
    const int count = W + C;
    const uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint fn = (((lane >> 2) & 2) << 1) + ((lane & 1) << 1);
    threadgroup int rowidx[64];
    threadgroup uchar iscomp[64];
    if (sg == 0 || sg == 1) {
        const uint t = sg * 32 + lane;
        const int j = int(b) * 64 + int(t);
        const bool compressed = j >= W;
        const int row = j >= count ? -1 : compressed ? ci[j - W] : wi[j];
        const bool ok = row >= 0 && row < (compressed ? NC : NW);
        rowidx[t] = ok ? row : -1;
        iscomp[t] = compressed ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // S^T = K Q^T on 8x8 tiles. 32 simdgroups: key tile = sg % 8, D quarter = sg / 8. Thread (fm, fn)
    // holds key fm of the tile and the CH = D / 16 consecutive dims of chunk fn / 2 of the quarter
    // (one vector read of the row); MMA step s takes dims 2 s, 2 s + 1 of every chunk.
    constexpr int CH = D / 16;
    threadgroup float dots[4 * 8 * 64];
    threadgroup float sblock[8 * 64];
    threadgroup bfloat16_t qs[8 * D];
    const uint tid = thread_index_in_threadgroup;
    for (uint i = tid * 4; i < 8 * D; i += 4096) *(threadgroup packed_bfloat4*)(qs + i) = *(const device packed_bfloat4*)(q + hg * 8 * D + i);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tile = sg % 8, quarter = sg / 8;
    const int r = rowidx[tile * 8 + fm];
    const bool cmp = iscomp[tile * 8 + fm];
    float kv[CH];
    if (r >= 0) read_kv_run<CH>(window, pooled, r, int(quarter * (D / 4) + (fn / 2) * CH), D, cmp, kv);
    else for (int j = 0; j < CH; ++j) kv[j] = 0.0f;
    simdgroup_matrix<float, 8, 8> score, a, bm;
    score.thread_elements()[0] = 0.0f; score.thread_elements()[1] = 0.0f;
    const uint qd = quarter * (D / 4) + (fm / 2) * CH + (fm & 1);
    for (int s = 0; s < CH / 2; ++s) {
        a.thread_elements()[0] = kv[2 * s];
        a.thread_elements()[1] = kv[2 * s + 1];
        bm.thread_elements()[0] = float(qs[fn * D + qd + 2 * s]);
        bm.thread_elements()[1] = float(qs[(fn + 1) * D + qd + 2 * s]);
        simdgroup_multiply_accumulate(score, a, bm, score);
    }
    dots[(quarter * 8 + fn) * 64 + tile * 8 + fm] = score.thread_elements()[0];
    dots[(quarter * 8 + fn + 1) * 64 + tile * 8 + fm] = score.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 512) {   // (head, key): q.k = sum of the 4 quarter partials; * scale; -inf if invalid
        const uint hh = tid / 64, key = tid % 64;
        const float dot = dots[hh * 64 + key] + dots[(8 + hh) * 64 + key] + dots[(16 + hh) * 64 + key] + dots[(24 + hh) * 64 + key];
        const float sv = rowidx[key] >= 0 ? dot * scalep[0] : -INFINITY;
        S[size_t(hg * 8 + hh) * (NB * 64) + b * 64 + key] = sv;
        sblock[hh * 64 + key] = sv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 8) {   // rowmax over the block's 64 keys for head hg*8+sg
        const float m = simd_max(max(sblock[sg * 64 + lane], sblock[sg * 64 + 32 + lane]));
        if (lane == 0) BMAX[(hg * 8 + sg) * NB + b] = m;
    }
