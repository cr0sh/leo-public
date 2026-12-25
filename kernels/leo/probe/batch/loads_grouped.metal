    // The loads of the grouped `up` (LAST = INTER rows, two matrices; threadgroup (item, rows)) and `down` (LAST = DIM
    // rows, one matrix; threadgroup (rows, item)): SG simdgroups of ROWS rows per threadgroup, K values per row. Work
    // items past the count write zeros.
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint2 tg = threadgroup_position_in_grid.xy;
    const uint i = UPS ? tg.x : tg.y, block = UPS ? tg.y : tg.x;
    const uint at = (i * (LAST / (SG * ROWS)) + block) * SG + sg, chained = previous[0];
    if (int(i) >= counts[UPS ? 0 : 1]) {
        leo_emit(sums, at, lane, 0, chained);
        return;
    }
    const uint e = uint(items[i * 3]), row0 = (block * SG + sg) * ROWS;
    const int start = items[i * 3 + 1], n = items[i * 3 + 2];
    uint xo[CH];
    for (int v = 0; v < CH; ++v) xo[v] = uint(order[start + (v < n ? v : 0)] / PER) * uint(K);
    const leo_weights w[2] = {wa + size_t(e) * LAST * (K / 8), wb + size_t(UPS ? e : 0) * LAST * (K / 8)};
    const leo_scale_bytes s[2] = {sa + size_t(e) * LAST * (K / 32), sb + size_t(UPS ? e : 0) * LAST * (K / 32)};
    uint3 f;
#define LEO_LOADS(N_) f = leo_loads_fp4<K, ROWS, ((N_) < CH ? (N_) : CH), (UPS ? 2 : 1)>(w, s, row0, x, xo, lane)
    switch (n) {
        case 1: LEO_LOADS(1); break;
        case 2: LEO_LOADS(2); break;
        case 3: LEO_LOADS(3); break;
        case 4: LEO_LOADS(4); break;
        case 5: LEO_LOADS(5); break;
        case 6: LEO_LOADS(6); break;
        case 7: LEO_LOADS(7); break;
        default: LEO_LOADS(8); break;
    }
#undef LEO_LOADS
    leo_emit(sums, at, lane, f, chained);
