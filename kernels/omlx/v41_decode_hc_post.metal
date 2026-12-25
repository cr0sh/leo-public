
    const uint col = thread_position_in_grid.x;
    if (col >= uint(HC * DIM)) return;
    out[col] = hc_post_value(post, comb, sub, res, col / DIM, col % DIM, HC, DIM);
