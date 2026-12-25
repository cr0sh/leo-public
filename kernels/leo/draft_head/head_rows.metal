    // leo_head_rows: oMLX's v41_bf16_head_fp32_output with RW weight rows per 16-lane group (Leo's own kernel).
    // x f32 [NQ, K], w bf16 [N, K] -> y f32 [NQ, N]. Group g (KL = 16 lanes) computes rows g * RW .. + RW - 1 for every
    // query; each weight float4 and each query float4 is loaded once per step (one vector load each) and used for all
    // RW x NQ dot products. Per (row, query) the arithmetic is the census kernel's: lane l sums dot(a, b) over
    // k = l * 4, l * 4 + KL * 4, ... in order, then the same shuffle-down tree over the 16 lanes, so each output has
    // its bits. N % RW == 0, K % 4 == 0.
    const uint row0 = thread_position_in_grid.x / KL * RW;
    if (row0 >= N) return;
    const uint lane = thread_index_in_simdgroup % KL;
    float sum[RW][NQ];
    for (int r = 0; r < RW; ++r)
        for (int q = 0; q < NQ; ++q) sum[r][q] = 0;
    for (uint k = lane * 4; k < K; k += KL * 4) {
        float4 a[RW];
        for (int r = 0; r < RW; ++r)
            a[r] = float4(*reinterpret_cast<const device vec<bfloat16_t, 4>*>(w + size_t(row0 + r) * K + k));
        for (int q = 0; q < NQ; ++q) {
            const float4 b = *reinterpret_cast<const device float4*>(x + q * K + k);
            for (int r = 0; r < RW; ++r) sum[r][q] += dot(a[r], b);
        }
    }
    for (uint offset = KL / 2; offset > 0; offset /= 2) {
        for (int r = 0; r < RW; ++r)
            for (int q = 0; q < NQ; ++q) sum[r][q] += simd_shuffle_down(sum[r][q], offset);
    }
    if (lane == 0)
        for (int q = 0; q < NQ; ++q)
            for (int r = 0; r < RW; ++r) y[q * N + row0 + r] = sum[r][q];
