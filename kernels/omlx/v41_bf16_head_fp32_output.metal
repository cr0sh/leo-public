
    const uint row = thread_position_in_grid.x / KL;
    if (row >= N) return;
    const uint lane = thread_index_in_simdgroup % KL;
    float sum[NQ];
    for (int q = 0; q < NQ; ++q) sum[q] = 0;
    for (uint k = lane * 4; k < K; k += KL * 4) {
        const size_t offset = size_t(row) * K + k;
        const float4 a = float4(w[offset], w[offset + 1],
                                w[offset + 2], w[offset + 3]);
        for (int q = 0; q < NQ; ++q) {
            const float4 b = float4(x[q * K + k], x[q * K + k + 1], x[q * K + k + 2], x[q * K + k + 3]);
            sum[q] += dot(a, b);
        }
    }
    for (uint offset = KL / 2; offset > 0; offset /= 2) {
        for (int q = 0; q < NQ; ++q) sum[q] += simd_shuffle_down(sum[q], offset);
    }
    if (lane == 0) for (int q = 0; q < NQ; ++q) y[q * N + row] = sum[q];
