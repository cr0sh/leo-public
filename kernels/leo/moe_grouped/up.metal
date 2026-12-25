    // Threadgroup (i, rb): up work item i (n <= CH routes of one expert) on inter rows rb * 32 .. + 31
    // (simdgroup sg: UR rows); items past counts[0] exit.
    static_assert(CH >= 1 && CH <= 8 && 32 % UR == 0, "1 to 8 routes per item; whole act_quant blocks");
    threadgroup float hblock[CH][32];
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint i = threadgroup_position_in_grid.x, rb = threadgroup_position_in_grid.y;
    if (int(i) >= counts[0]) return;
    const uint e = uint(items[i * 3]);
    const int start = items[i * 3 + 1], n = items[i * 3 + 2];
    int rr[CH];
    for (int v = 0; v < CH; ++v) rr[v] = order[start + (v < n ? v : 0)];
    const auto w1e = w1 + size_t(e) * INTER * (DIM / 8);
    const auto s1e = s1p + size_t(e) * INTER * (DIM / 32);
    const auto w3e = w3 + size_t(e) * INTER * (DIM / 8);
    const auto s3e = s3p + size_t(e) * INTER * (DIM / 32);
    const float lim = limit[0];
#define LEO_UP_ITEM(N_) grouped_up_item<DIM, INTER, TOPK, ((N_) < CH ? (N_) : CH), UR>(w1e, s1e, w3e, s3e, rb, xq, rr, rw, lim, lane, sg, hblock, hq)
    switch (n) {
        case 1: LEO_UP_ITEM(1); break;
        case 2: LEO_UP_ITEM(2); break;
        case 3: LEO_UP_ITEM(3); break;
        case 4: LEO_UP_ITEM(4); break;
        case 5: LEO_UP_ITEM(5); break;
        case 6: LEO_UP_ITEM(6); break;
        case 7: LEO_UP_ITEM(7); break;
        default: LEO_UP_ITEM(8); break;
    }
#undef LEO_UP_ITEM
