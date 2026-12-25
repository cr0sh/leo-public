
    // leo_prefill_round: the fp8 round trip per 32 values of bf16 x, eight values per thread. The bytes are those of
    // v41_fp8_activation (one value per thread); the arithmetic is v41_rope_activation's (PROVENANCE.md). Shapes are
    // read at run time, so that one pipeline serves every row count.
    // As it lies: grid (values / 8). GROUP_MAJOR: x [1, G, L, D] -> y [1, L, G, D], grid (D / 8, G, L).
    ulong from = ulong(thread_position_in_grid.x) * 8, to = from;
    if (GROUP_MAJOR) {
        const uint g = thread_position_in_grid.y, l = thread_position_in_grid.z;
        const uint G = x_shape[1], L = x_shape[2], D = x_shape[3];
        from += ulong(g * L + l) * D;
        to += ulong(l * G + g) * D;
    }
    typedef vec<bfloat16_t, 4> bfloat4x;
    const device bfloat4x* in = reinterpret_cast<const device bfloat4x*>(x + from);
    const float4 a = float4(in[0]), b = float4(in[1]);
    // 4 adjacent lanes hold a group.
    float amax = largest(a, b);
    amax = max(amax, simd_shuffle_xor(amax, 1u));
    amax = max(max(amax, simd_shuffle_xor(amax, 2u)), 1e-4f);
    const float scale = fp8_scale(amax), per_scale = 1.0f / scale;
    device bfloat4x* res = reinterpret_cast<device bfloat4x*>(y + to);
    res[0] = bfloat4x(fp8_round(a, scale, per_scale));
    res[1] = bfloat4x(fp8_round(b, scale, per_scale));
