    using Q = omlx_gqmm::Fp4Q<GS>;
    using G = omlx_gqmm::Geo<BM, BK>;
    using WT = typename Q::WT;
    constexpr int BKP = BK + 16 / sizeof(WT);
    threadgroup WT Ws[(SCHED != 0 ? 2 : 1) * omlx_gqmm::kBN * BKP +
                      PAD / sizeof(WT)];
    uint4 desc;
    int y_col;
    if (!omlx_gqmm::tile_of<GX>(
            tiles, tile_count[0], threadgroup_position_in_grid, params[0],
            desc, y_col)) {
        return;
    }
    const bool up_row = omlx_gqmm::loads_up<G>(
        simdgroup_index_in_threadgroup * 32 + thread_index_in_simdgroup);
    Q q{up_row ? su : scales};
    const device uint8_t* w_sel = (const device uint8_t*)(up_row ? wu : w);
    if constexpr (SCHED == 2) {
        omlx_gqmm::gather_staged<T, Q, G, 4, true, true>(
            x, rmap, w_sel, q, desc, y_col, y, params[0],
            params[1], Ws, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup, yu);
    } else if constexpr (SCHED == 1) {
        omlx_gqmm::gather_db<T, Q, G, 4, true, true>(
            x, rmap, w_sel, q, desc, y_col, y, params[0],
            params[1], Ws, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup, yu);
    } else {
        omlx_gqmm::gather_seg<T, Q, G, true, ALIGN_K, 4, true, true>(
            x, rmap, w_sel, q, desc, y_col, y, params[0],
            params[1], Ws, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup, yu);
    }
