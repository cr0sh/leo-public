
    const uint i = thread_position_in_grid.x;
    if (i >= shared_shape[0] * shared_shape[1] * D) return;
    const uint row = i / D, d = i % D;
    float sum = 0.0f;
    for (uint j = 0; j < K; j++) {
        sum += float(x[size_t(order[row * K + j]) * D + d]);
    }
    y[i] = T(sum + float(shared[i]));
