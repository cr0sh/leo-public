
    const uint lane = thread_index_in_simdgroup, block = simdgroup_index_in_threadgroup;
    const uint head = threadgroup_position_in_grid.x, query = threadgroup_position_in_grid.y;
    const int H = meta[0], W = meta[1], C = meta[2], NW = meta[3], NC = meta[4];
    threadgroup float scores[NB * CHUNK], maxima[NB], probabilities[NB * CHUNK];
    float qv[D / 32];
    for (int v = 0; v < D / 32; ++v) qv[v] = float(q[(query * H + head) * D + lane * (D / 32) + v]);
    float maximum = -1e30f;
    for (int j = 0; j < CHUNK; ++j) {
        const int slot = int(block) * CHUNK + j;
        const bool compressed = slot >= W;
        const int row = slot >= W + C ? -1 : compressed ? ci[query * C + slot - W] : wi[query * W + slot];
        float score = -INFINITY;
        if (row >= 0 && row < (compressed ? NC : NW)) {
            constexpr bool REUSE = D == 32 || D == 64 || D == 128 || D == 256 || D == 512;
            const int first = lane * (D / 32);
            const size_t row_base = size_t(row) * (compressed ? (D / 2 + D / 16) : (D + D / 32));
            const float pooled_scale = REUSE && compressed ? rounded_fp8(pooled[row_base + D / 2 + first / 16]) : 0.0f;
            const int window_exp = REUSE && !compressed ? int(window[row_base + D + first / 32]) - 127 : 0;
            float dot = 0.0f;
            for (int v = 0; v < D / 32; ++v) dot = fma(qv[v], read_kv(window, pooled, row, first + v, D, compressed, pooled_scale, window_exp, REUSE), dot);
            score = simd_sum(dot) * scalep[0];
        }
        maximum = max(maximum, score);
        if (lane == 0) scores[block * CHUNK + j] = score;
    }
    if (lane == 0) maxima[block] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum = -1e30f;
    for (uint b = lane; b <= min(block | uint(64 / CHUNK - 1), uint(NB - 1)); b += 32) maximum = max(maximum, maxima[b]);
    maximum = simd_max(maximum);
    float denominator = 0.0f;
    for (uint j = lane; j < CHUNK; j += 32) {
        const float p = exp(scores[block * CHUNK + j] - maximum);
        denominator += p;
        probabilities[block * CHUNK + j] = float(bfloat16_t(p));
    }
    denominator = simd_sum(denominator);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float acc[D / 32];
    for (int v = 0; v < D / 32; ++v) acc[v] = 0.0f;
    for (int j = 0; j < CHUNK; ++j) {
        const int slot = int(block) * CHUNK + j;
        const bool compressed = slot >= W;
        const int row = slot >= W + C ? -1 : compressed ? ci[query * C + slot - W] : wi[query * W + slot];
        if (row < 0 || row >= (compressed ? NC : NW)) continue;
        constexpr bool REUSE = D == 32 || D == 64 || D == 128 || D == 256 || D == 512;
        const int first = lane * (D / 32);
        const size_t row_base = size_t(row) * (compressed ? (D / 2 + D / 16) : (D + D / 32));
        const float pooled_scale = REUSE && compressed ? rounded_fp8(pooled[row_base + D / 2 + first / 16]) : 0.0f;
        const int window_exp = REUSE && !compressed ? int(window[row_base + D + first / 32]) - 127 : 0;
        const float p = probabilities[block * CHUNK + j];
        for (int v = 0; v < D / 32; ++v) acc[v] = fma(p, read_kv(window, pooled, row, first + v, D, compressed, pooled_scale, window_exp, REUSE), acc[v]);
    }
    const size_t out_base = ((size_t(query) * H + head) * NB + block) * (D + 2);
    for (int v = 0; v < D / 32; ++v) partial[out_base + lane * (D / 32) + v] = acc[v];
    if (lane == 0) { partial[out_base + D] = maximum; partial[out_base + D + 1] = denominator; }
