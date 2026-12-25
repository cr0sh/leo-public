
    // leo_prefill_turn_norm: the RMS norm of a half's input and its fp8 round trip. In: mix bf16 [1, L, D], which
    // leo_prefill_turn_project stored, and the norm weight [D]. Out: the round trip a and, with WRITE_X, the normed x,
    // both bf16 [1, L, D]. One threadgroup of 256 threads per row; thread `tid` owns the values tid + 256 t. The
    // roundings and the order of the sum are those of deepseek_v41_hc_pre_norm and v41_fp8_activation (PROVENANCE.md).
    static_assert(D % 256 == 0, "a thread owns every 256th value");
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    threadgroup float sums[8];
    float values[D / 256];
    float total = 0.0f;
    for (uint t = 0; t < D / 256; ++t) {
        const uint d = tid + 256 * t;
        const float value = float(mix[row * D + d]);
        values[t] = value;
        total = total + value * value;
    }
    const float scale =
        rms_scale(total, sums, thread_index_in_simdgroup, simdgroup_index_in_threadgroup, float(D), eps[0]);
    for (uint t = 0; t < D / 256; ++t) {
        const uint d = tid + 256 * t;
        const bfloat16_t out = bfloat16_t((values[t] * scale) * float(weight[d]));
        if (WRITE_X) x[row * D + d] = out;
        a[row * D + d] = bfloat16_t(fp8_round_trip(float(out)));
    }
