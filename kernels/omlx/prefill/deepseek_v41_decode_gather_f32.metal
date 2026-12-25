
    const uint e = thread_position_in_grid.x;               // (query, slot, 8 dims)
    const int W = meta[0], C = meta[1], NW = meta[2], NC = meta[3], L = meta[4];
    const int count = W + C;
    const uint per_query = uint(count) * (D / 8);
    const uint query = e / per_query, rem = e % per_query, slot = rem / (D / 8), d0 = (rem % (D / 8)) * 8;
    if (query >= uint(L)) return;
    const int j = int(slot);
    const bool compressed = j >= W;
    const int row = compressed ? ci[query * C + j - W] : wi[query * W + j];
    const bool ok = row >= 0 && row < (compressed ? NC : NW);
    for (uint d = d0; d < d0 + 8; ++d)
        out[(size_t(query) * count + slot) * D + d] = ok ? read_kv(window, pooled, row, d, D, compressed, 0.0f, 0, false) : 0.0f;
