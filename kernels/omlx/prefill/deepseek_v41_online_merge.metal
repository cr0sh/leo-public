
    const uint lane = thread_index_in_simdgroup;
    const uint part = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    const uint head = part / (D / 32), d = (part % (D / 32)) * 32 + lane;
    const uint query = threadgroup_position_in_grid.y;
    const int H = meta[0], NB = meta[1];
    if (head >= H) return;
    const size_t base = (size_t(query) * H + head) * NB * (D + 2);
    float maximum = -1e30f, denominator = 0.0f, acc = 0.0f;
    for (int b = 0; b < NB; ++b) {
        const size_t pos = base + b * (D + 2);
        const float next_maximum = partial[pos + D];
        const float correction = (b % (64 / CHUNK) == 0) ? exp(maximum - next_maximum) : 1.0f;
        denominator = denominator * correction + partial[pos + D + 1];
        acc = acc * correction + partial[pos + d];
        maximum = next_maximum;
    }
    denominator += exp(float(sink[head]) - maximum);
    out[(query * H + head) * D + d] = T(acc / denominator);
