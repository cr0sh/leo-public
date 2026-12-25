
    const uint i = thread_position_in_grid.x;
    if (i >= uint(rows[0]) * D) return;
    const uint row = i / D, d = i % D;
    const size_t base = size_t(row) * (D / 2 + D / 32);
    const uchar code = (keys[base + d / 2] >> ((d % 2) * 4)) & 15;
    out[i] = bfloat16_t(ldexp(v41_fp4(code), int(keys[base + D / 2 + d / 32]) - 127));
