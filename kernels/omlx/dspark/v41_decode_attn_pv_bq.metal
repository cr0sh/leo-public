
    const uint REQ = threadgroup_position_in_grid.z;
    const device int* meta = meta_all + REQ * 8;
    if (int(threadgroup_position_in_grid.y) >= meta[4]) return;
    const size_t cmax = size_t(meta[6]), nbmax = size_t(meta[7]);
    auto window = window_all + size_t(REQ) * size_t(WSTRIDE);
    auto pooled = pooled_all + size_t(meta[5]) * size_t(D / 2 + D / 16);
    auto wi = wi_all + size_t(REQ) * size_t(WIS);
    auto ci = ci_all + size_t(REQ) * cmax;

    auto S = S_all + size_t(REQ) * size_t(H) * nbmax * 64;
    auto BMAX = BMAX_all + size_t(REQ) * size_t(H) * nbmax;
    auto PV = PV_all + size_t(REQ) * size_t(H) * nbmax * size_t(D);
    auto DEN = DEN_all + size_t(REQ) * size_t(H) * nbmax;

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

    threadgroup float mb[8];
    threadgroup float prob[8 * 64];
    if (sg == 0 && lane < 8) {   // M_b: prefix max of block maxima from -1e30 (exact)
        float m = -1e30f;
        for (uint j = 0; j <= b; ++j) m = max(m, BMAX[(hg * 8 + lane) * NB + j]);
        mb[lane] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 8) {   // head hg*8+sg: p = exp(s - M_b); den_b = sum(p) unrounded; bf16(p) for PV
        const uint head = hg * 8 + sg;
        float psum = 0.0f;
        for (uint t = lane; t < 64; t += 32) {
            const float p = rowidx[t] >= 0 ? exp(S[size_t(head) * (NB * 64) + b * 64 + t] - mb[sg]) : 0.0f;
            psum += p;
            prob[sg * 64 + t] = float(bfloat16_t(p));
        }
        psum = simd_sum(psum);
        if (lane == 0) DEN[head * NB + b] = psum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // PV: simdgroup sg takes dims [sg D/32, (sg + 1) D/32), K = 64 keys (8 tiles of 8). In output
    // tile v, MMA column n is dim sg D/32 + (n / 2) 2 TILES + 2 v + (n & 1), so a thread's
    // 2 TILES values of a key row are consecutive (one read per tile).
    constexpr int TILES = D / 256;
    simdgroup_matrix<float, 8, 8> pv[TILES], a, bm;
    for (int v = 0; v < TILES; ++v) { pv[v].thread_elements()[0] = 0.0f; pv[v].thread_elements()[1] = 0.0f; }
    const int d0 = int(sg) * (D / 32) + int(fn / 2) * 2 * TILES;
    for (uint tile = 0; tile < 8; ++tile) {
        a.thread_elements()[0] = prob[fm * 64 + tile * 8 + fn];
        a.thread_elements()[1] = prob[fm * 64 + tile * 8 + fn + 1];
        const int r = rowidx[tile * 8 + fm];
        float vv[2 * TILES];
        if (r >= 0) read_kv_run<2 * TILES>(window, pooled, r, d0, D, iscomp[tile * 8 + fm], vv);
        else for (int j = 0; j < 2 * TILES; ++j) vv[j] = 0.0f;
        for (int v = 0; v < TILES; ++v) {
            bm.thread_elements()[0] = vv[2 * v];
            bm.thread_elements()[1] = vv[2 * v + 1];
            simdgroup_multiply_accumulate(pv[v], a, bm, pv[v]);
        }
    }
    for (int v = 0; v < TILES; ++v) {
        const size_t o = (size_t(hg * 8 + fm) * NB + b) * D + d0 + 2 * v;
        PV[o] = pv[v].thread_elements()[0];
        PV[o + 1] = pv[v].thread_elements()[1];
    }
