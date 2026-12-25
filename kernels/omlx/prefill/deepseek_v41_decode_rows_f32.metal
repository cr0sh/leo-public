
    const uint e = thread_position_in_grid.x;               // one thread per (row, 8 dims)
    const int NW = meta[0], NC = meta[1];
    const uint row = e / (D / 8), d0 = (e % (D / 8)) * 8;
    if (row >= uint(NW + NC)) return;
    const bool compressed = row >= uint(NW);
    const int r = compressed ? int(row) - NW : int(row);
    for (uint d = d0; d < d0 + 8; ++d)
        out[size_t(row) * D + d] = read_kv(window, pooled, r, d, D, compressed, 0.0f, 0, false);
