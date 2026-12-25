
    // One lane per matrix entry, 16 lanes per row. Each lane repeats the
    // serial per-row and per-column sum order, so results match exactly.
    const uint lane = thread_index_in_simdgroup;
    const uint first = lane & ~15u;
    const uint row = thread_position_in_grid.x / 16;
    const uint entry = lane % 16, r = entry / 4, c = entry % 4;
    uint rows = 1;
    for (int dim = 0; dim + 2 < x_ndim; ++dim) rows *= x_shape[dim];
    float value = x[(row < rows ? row : 0) * 16 + entry];
    for (int iteration = 0; iteration < ITERS; ++iteration) {
        if (iteration > 0) {
            float total = 0.0f;
            for (uint i = 0; i < 4; ++i)
                total = simd_shuffle(value, first + r * 4 + i) + total;
            total = total + eps[0];
            value /= total;
        }
        float total = 0.0f;
        for (uint i = 0; i < 4; ++i)
            total = simd_shuffle(value, first + i * 4 + c) + total;
        total = total + eps[0];
        value /= total;
    }
    if (row < rows) y[row * 16 + entry] = value;
