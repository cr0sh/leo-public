    // out = x · wᵀ in fp32 on SIMD groups: each computes 16 rows by 16 columns over the whole depth, in 2 × 2 tiles of 8 × 8
    // (4 × 4 ran at a twentieth of the rate). Rows past the last are repeated and land in the output's padding.
    constexpr int T = 2;
    const int rows = dims[0], depth = dims[1], columns = dims[2];
    const int tile = int(thread_position_in_grid.x) / 32, down = (rows + 31) / 32 * 4 / T;
    const int row0 = tile % down * 8 * T, col0 = tile / down * 8 * T;
    const uint lane = thread_index_in_simdgroup;
    // This lane's two elements of an 8 × 8 matrix: (i, j) and (i, j + 1).
    const short q = short(lane / 4);
    const short i = (q & 4) + short((lane / 2) % 4);
    const short j = (q & 2) * 2 + short(lane % 2) * 2;
    const device float* xs[T];
    const device float* ws[T];
    simdgroup_matrix<float, 8, 8> a[T], b[T], c[T][T];
    for (int t = 0; t < T; ++t) {
        xs[t] = x + size_t(min(row0 + t * 8 + i, rows - 1)) * depth + j;
        ws[t] = w + size_t(col0 + t * 8 + j) * depth + i;
        for (int u = 0; u < T; ++u) c[t][u] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (int k = 0; k < depth; k += 8) {
        for (int t = 0; t < T; ++t) {
            reinterpret_cast<thread float2&>(a[t].thread_elements()) = float2(*(const device packed_float2*)(xs[t] + k));
            reinterpret_cast<thread float2&>(b[t].thread_elements()) = float2(ws[t][k], ws[t][depth + k]);
        }
        for (int t = 0; t < T; ++t)
            for (int u = 0; u < T; ++u) simdgroup_multiply_accumulate(c[t][u], a[t], b[u], c[t][u]);
    }
    for (int t = 0; t < T; ++t)
        for (int u = 0; u < T; ++u)
            simdgroup_store(c[t][u], out + size_t(row0 + t * 8) * columns + col0 + u * 8, columns);
