
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int G = K / 32;
    constexpr int R = 2;
    const short k_lane = simd_lid % 16;
    const short half_id = simd_lid / 16;
    const int row0 = tid.y * (4 * R) + simd_gid * (2 * R) + half_id * R;
    const device uint8_t* wrow[R];
    const device uint8_t* srow[R];
    for (int r = 0; r < R; r++) {
        const int row = min(row0 + r, N - 1);
        wrow[r] = (const device uint8_t*)w + size_t(row) * K;
        srow[r] = scales + size_t(row) * G;
    }
    const device T* xv[M];
    for (int v = 0; v < M; v++) xv[v] = x + v * K;
    float result[R][M];
    for (int r = 0; r < R; r++) for (int v = 0; v < M; v++) result[r][v] = 0;
    for (int g = k_lane; g < G; g += 16) {
        const int k0 = g * 32;
        float s[R];
        for (int r = 0; r < R; r++) s[r] = v41_e8m0(srow[r][g]);
        float acc[R][M];
        for (int r = 0; r < R; r++) for (int v = 0; v < M; v++) acc[r][v] = 0;
        for (int j = 0; j < 8; j++) {
            float4 xq[M];
            for (int v = 0; v < M; v++)
                xq[v] = float4(((const device vec<T, 4>*)(xv[v] + k0))[j]);
            for (int r = 0; r < R; r++) {
                const device uint8_t* wg = wrow[r] + k0 + 4 * j;
                const float4 w4 = float4(
                    v41_fp8_e4m3(wg[0]), v41_fp8_e4m3(wg[1]),
                    v41_fp8_e4m3(wg[2]), v41_fp8_e4m3(wg[3]));
                for (int v = 0; v < M; v++) acc[r][v] += dot(w4, xq[v]);
            }
        }
        for (int r = 0; r < R; r++)
            for (int v = 0; v < M; v++) result[r][v] += s[r] * acc[r][v];
    }
    for (int r = 0; r < R; r++) {
        for (int v = 0; v < M; v++) {
            result[r][v] += simd_shuffle_down(result[r][v], 8);
            result[r][v] += simd_shuffle_down(result[r][v], 4);
            result[r][v] += simd_shuffle_down(result[r][v], 2);
            result[r][v] += simd_shuffle_down(result[r][v], 1);
        }
    }
    if (k_lane == 0)
        for (int r = 0; r < R; r++)
            if (row0 + r < N)
                for (int v = 0; v < M; v++)
                    y[v * N + row0 + r] = static_cast<T>(result[r][v]);
