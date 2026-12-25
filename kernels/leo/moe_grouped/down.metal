    // Threadgroup (rt, i): down work item i (n <= CH routes of one expert) on dim rows rt * SG * ROWS ..
    // (simdgroup sg: ROWS rows), each route's bf16-rounded rows to y[route][DIM]; items past counts[1] exit.
    static_assert(CH >= 1 && CH <= 8 && DIM % (SG * ROWS) == 0, "1 to 8 routes per item; whole row blocks");
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint i = threadgroup_position_in_grid.y;
    if (int(i) >= counts[1]) return;
    const uint e = uint(items[i * 3]);
    const int start = items[i * 3 + 1], n = items[i * 3 + 2];
    const uint row0 = (threadgroup_position_in_grid.x * SG + sg) * ROWS;
    int rr[CH];
    for (int v = 0; v < CH; ++v) rr[v] = order[start + (v < n ? v : 0)];
    const auto w2e = w2 + size_t(e) * DIM * (INTER / 8);
    const auto s2e = s2p + size_t(e) * DIM * (INTER / 32);
#define LEO_DOWN_ITEM(N_) grouped_down_item<DIM, INTER, ROWS, ((N_) < CH ? (N_) : CH)>(w2e, s2e, row0, hq, rr, lane, y)
    switch (n) {
        case 1: LEO_DOWN_ITEM(1); break;
        case 2: LEO_DOWN_ITEM(2); break;
        case 3: LEO_DOWN_ITEM(3); break;
        case 4: LEO_DOWN_ITEM(4); break;
        case 5: LEO_DOWN_ITEM(5); break;
        case 6: LEO_DOWN_ITEM(6); break;
        case 7: LEO_DOWN_ITEM(7); break;
        default: LEO_DOWN_ITEM(8); break;
    }
#undef LEO_DOWN_ITEM
