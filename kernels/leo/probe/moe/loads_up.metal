    threadgroup int chosen[8];
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint ys = threadgroup_position_in_grid.x, rb = threadgroup_position_in_grid.y;
    const uint row0 = rb * 32 + sg * 4;
    uint3 a, b;
    uint route = as_type<uint>(limit[0]);
    if (ys < uint(NB * TOPK)) {
        const uint row = ys / TOPK, slot = ys % TOPK;
        const device float* sc = scores + row * NE;
        topk_select<NE, TOPK>(sc, bias, chosen, tid);
        float sum = 0;
        for (int j = 0; j < TOPK; ++j) sum += sc[chosen[j]];
        const uint e = uint(chosen[slot]);
        route ^= e ^ as_type<uint>(sc[e] / (sum + 1e-20f) * route_scale[0]);
        const size_t off = size_t(e) * INTER * DIM;
        a = fold4<DIM>(w1 + off/8, s1p + off/32, row0, xq + row * DIM, lane);
        b = fold4<DIM>(w3 + off/8, s3p + off/32, row0, xq + row * DIM, lane);
    } else {
        a = fold8<DIM, 4, NB>(sw1, ss1, row0, xq, lane);
        b = fold8<DIM, 4, NB>(sw3, ss3, row0, xq, lane);
    }
    emit_fold(fold, (ys * (INTER/4) + row0/4) * 2, lane, a, route);
    emit_fold(fold, (ys * (INTER/4) + row0/4) * 2 + 1, lane, b, route);
