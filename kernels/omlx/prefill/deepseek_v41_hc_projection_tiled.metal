
    constexpr int NSG = NT / 32;
    constexpr int RT = RM / 8;
    constexpr int KS = K / NSG;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_position_in_threadgroup.x;
    const int row0 = int(threadgroup_position_in_grid.x) * RM;
    int rows = 1;
    for (int dim = 0; dim + 2 < x_ndim; ++dim) rows *= x_shape[dim];
    threadgroup float part[NSG][RM][24];
    threadgroup float square_part[NSG][RM];

    // This lane's two elements of an 8x8 matrix: (fm, fc) and (fm, fc + 1).
    const short qid = short(lane / 4);
    const short fm = (qid & 4) + short((lane / 2) % 4);
    const short fc = (qid & 2) * 2 + short(lane % 2) * 2;
    bool valid[RT];
    const device T* xa[RT];
    for (int t = 0; t < RT; ++t) {
        const int row = row0 + t * 8 + fm;
        valid[t] = row < rows;
        xa[t] = x + (size_t)(valid[t] ? row : row0) * K + fc;
    }
    // B[k][n] = fn[n][k].
    const device float* fb = fn + fc * K + fm;
    simdgroup_matrix<float, 8, 8> a, b0, b1, b2;
    simdgroup_matrix<float, 8, 8> c[RT][3];
    float square[RT];
    for (int t = 0; t < RT; ++t) {
        square[t] = 0.0f;
        for (int j = 0; j < 3; ++j) c[t][j] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
    const int k_begin = int(sg) * KS;
    for (int k0 = k_begin; k0 < k_begin + KS; k0 += 8) {
        reinterpret_cast<thread float2&>(b0.thread_elements()) =
            float2(fb[k0], fb[K + k0]);
        reinterpret_cast<thread float2&>(b1.thread_elements()) =
            float2(fb[8 * K + k0], fb[9 * K + k0]);
        reinterpret_cast<thread float2&>(b2.thread_elements()) =
            float2(fb[16 * K + k0], fb[17 * K + k0]);
        for (int t = 0; t < RT; ++t) {
            const float2 value = valid[t]
                ? float2(*(const device vec<T, 2>*)(xa[t] + k0)) : float2(0.0f);
            square[t] = fma(value.x, value.x, square[t]);
            square[t] = fma(value.y, value.y, square[t]);
            reinterpret_cast<thread float2&>(a.thread_elements()) = value;
            simdgroup_multiply_accumulate(c[t][0], a, b0, c[t][0]);
            simdgroup_multiply_accumulate(c[t][1], a, b1, c[t][1]);
            simdgroup_multiply_accumulate(c[t][2], a, b2, c[t][2]);
        }
    }
    for (int t = 0; t < RT; ++t) {
        // Lane bits 0 and 3 select the column, so these lanes share row fm.
        float total = square[t];
        total += simd_shuffle_xor(total, 1);
        total += simd_shuffle_xor(total, 8);
        if ((lane & 9) == 0) square_part[sg][t * 8 + fm] = total;
        for (int j = 0; j < 3; ++j)
            simdgroup_store(c[t][j], &part[sg][t * 8][j * 8], 24);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int o = int(tid); o < RM * 24; o += NT) {
        const int m = o / 24, j = o % 24;
        if (row0 + m >= rows) continue;
        float value = 0.0f, total = 0.0f;
        for (int s = 0; s < NSG; ++s) {
            value += part[s][m][j];
            total += square_part[s][m];
        }
        y[(row0 + m) * 24 + j] = value * rsqrt(total / float(K) + eps[0]);
    }
