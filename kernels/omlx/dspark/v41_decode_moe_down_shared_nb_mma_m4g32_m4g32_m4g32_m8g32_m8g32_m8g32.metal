
    constexpr int CT = (NB + 7) / 8, NB0 = NB < 8 ? NB : 8, NB16 = NB > 8 ? NB : 9;
    threadgroup float red[CT * 2 * 64], tile[CT][64];
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_index_in_threadgroup;
    const uint r0 = threadgroup_position_in_grid.x * 8;
    if (CT > 1) S2_MMA16(INTER, 2, NB16, sw2, ss2, sb2, r0, hqs, uint(INTER), lane, sg, red, tile[0], tile[CT - 1]);
    else S2_MMA8(INTER, 2, NB0, sw2, ss2, sb2, r0, hqs, uint(INTER), lane, sg, red, tile[0]);
    for (uint i = tid; i < uint(8 * NB); i += 64) {
        const uint r = i % 8, b = i / 8;
        out[b * DIM + r0 + r] = bfloat16_t(partial[b * DIM + r0 + r] + float(bfloat16_t(tile[b / 8][r * 8 + b % 8])));
    }
