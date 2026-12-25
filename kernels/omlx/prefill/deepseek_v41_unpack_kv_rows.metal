
    const uint i = thread_position_in_grid.x;
    const uint local_n = uint(meta[0]) * 512u;
    const uint pooled_n = uint(meta[1]) * 512u;
    if (i < local_n) {
        const uint row = i / 512u, d = i % 512u;
        const size_t base = size_t(row) * 528u;
        local_out[i] = bfloat16_t(
            ldexp(rounded_fp8(window[base + d]), int(window[base + 512u + d / 32u]) - 127));
    } else if (i < local_n + pooled_n) {
        const uint j = i - local_n, row = j / 512u, d = j % 512u;
        const size_t base = size_t(row) * 288u;
        const uchar code = (pooled[base + d / 2u] >> ((d % 2u) * 4u)) & 15u;
        pooled_out[j] = bfloat16_t(rounded_fp4(code) * rounded_fp8(pooled[base + 256u + d / 16u]));
    }
