
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int G = K / 32;
    const int out_row = tid.y * 2 + simd_gid;
    const device uint8_t* ws =
        (const device uint8_t*)w + size_t(out_row) * K + simd_lid * 8;
    const device uint8_t* sl = scales + size_t(out_row) * G + simd_lid / 4;
    const device T* xp = x + simd_lid * 8;
    float result = 0;
    for (int k = 0; k < K; k += 256) {
        float x_thread[8];
        for (int i = 0; i < 8; i++) x_thread[i] = xp[i];
        const float s = v41_e8m0(sl[0]);
        result += v41_qdot8(ws, x_thread, s);
        ws += 256;
        sl += 8;
        xp += 256;
    }
    result = simd_sum(result);
    if (simd_lid == 0) y[out_row] = static_cast<T>(result);
