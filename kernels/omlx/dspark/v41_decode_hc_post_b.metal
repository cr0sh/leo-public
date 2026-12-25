    const uint BROW = threadgroup_position_in_grid.y;
    auto sub = sub_all + size_t(BROW) * size_t(DIM);
    auto res = res_all + size_t(BROW) * size_t(HC * DIM);
    auto post = post_all + size_t(BROW) * size_t(HC);
    auto comb = comb_all + size_t(BROW) * size_t(HC * HC);
    auto out = out_all + size_t(BROW) * size_t(HC * DIM);

    const uint col = thread_position_in_grid.x;
    if (col >= uint(HC * DIM)) return;
    out[col] = hc_post_value(post, comb, sub, res, col / DIM, col % DIM, HC, DIM);
