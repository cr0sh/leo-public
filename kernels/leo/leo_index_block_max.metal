
    // The largest of each BLOCK scores of a row; the block of the row's newest visible key counts as +inf.
    const uint pos = thread_position_in_grid.x, row = thread_position_in_grid.y;
    const uint n = uint(meta[0]), width = threads_per_grid.x;
    const int visible = (meta[1] + int(row) + 1) / RATIO;
    float value = -INFINITY;
    for (uint i = pos * BLOCK; i < min((pos + 1) * BLOCK, n); ++i)
        value = max(value, float(scores[size_t(row) * n + i]));
    if (visible > 0 && int(pos) == (visible - 1) / BLOCK) value = INFINITY;
    maxima[size_t(row) * width + pos] = bfloat16_t(value);
