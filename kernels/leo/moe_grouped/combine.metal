    // out[b][d]: the row's TOPK routed slot outputs summed in slot order (moe_down_routed_nb's sum), plus the shared
    // expert's down as moe_down_shared_nb_mma adds it: bf16(partial + bf16(shared)).
    const uint i = thread_position_in_grid.x;
    if (i >= uint(sd_shape[0])) return;
    const uint b = i / DIM, d = i % DIM;
    float total = 0.0f;
    for (int s = 0; s < TOPK; ++s) total += y[size_t(b * TOPK + s) * DIM + d];
    out[i] = bfloat16_t(total + float(bfloat16_t(sd[i])));
