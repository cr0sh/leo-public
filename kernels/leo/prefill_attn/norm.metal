
    // leo_prefill_norm: `norm` (prefill/index.rs), the RMS norm of rows of D bf16 values, in one pass:
    // y = bf16((x * rsqrt(sum(x * x) * mean + eps)) * w), every step in fp32 and rounded on its own (the header turns
    // contraction off: MLX runs these as separate kernels). x bf16 [rows, D], w bf16 [D], params = [1 / D, eps].
    //
    // The sum is MLX's row reduction of more than 64 values: TH threads per row, thread t adding x[4 t .. 4 t + 4) of
    // each block of 4 TH values in order, simd_sum, and with more than one simdgroup a second simd_sum of their sums,
    // zeros on the lanes past them. A threadgroup holds one row, or several of one simdgroup each.
    constexpr int BLOCKS = D / (4 * TH);
    const uint t = thread_position_in_grid.x % TH;
    const ulong first = ulong(thread_position_in_grid.x / TH) * D + 4 * t;

    float v[BLOCKS][4];
    float total = 0.0f;
    for (int b = 0; b < BLOCKS; ++b) {
        for (int j = 0; j < 4; ++j) {
            v[b][j] = float(x[first + b * 4 * TH + j]);
            total = v[b][j] * v[b][j] + total;
        }
    }
    total = simd_sum(total);
    threadgroup float sums[32];
    if (TH > 32) {
        const uint lane = thread_index_in_simdgroup;
        if (lane == 0) sums[simdgroup_index_in_threadgroup] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        total = simd_sum(lane < TH / 32 ? sums[lane] : 0.0f);
    }
    const float r = metal::precise::rsqrt(total * params[0] + params[1]);
    for (int b = 0; b < BLOCKS; ++b) {
        for (int j = 0; j < 4; ++j) {
            const uint d = b * 4 * TH + 4 * t + j;
            y[first + b * 4 * TH + j] = bfloat16_t((v[b][j] * r) * float(w[d]));
        }
    }
