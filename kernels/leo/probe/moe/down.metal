
    // The routed experts' down and the shared expert's down in one dispatch. A threadgroup is one block of 4 output
    // rows for a group of up to G input rows: one simdgroup per (row, slot) running fp4_rows_x on 4 rows, and two
    // simdgroups splitting the shared expert's 4 rows (2 each, fp8_rows_nb over the group's rows); the group's slots
    // are then summed in slot order and the shared result added as moe_down_shared_nb does:
    // bf16(partial + float(bf16(shared))).
    static_assert(G >= 1 && G <= 5, "a threadgroup holds (G * TOPK + 2) simdgroups, at most 32");
    threadgroup float part[G * TOPK * 4];
    threadgroup float shacc[G * 4];
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint row0 = threadgroup_position_in_grid.x * 4;
    const uint b0 = threadgroup_position_in_grid.y * G;
    const uint rh = min(uint(G), uint(NB) - b0);
    if (sg < uint(G * TOPK)) {
        if (sg < rh * TOPK) {
            const uint b = b0 + sg / TOPK, slot = sg % TOPK;
            float acc[4];
            const uint e = uint(idx[b * TOPK + slot]);
            fp4_rows_x<INTER, 4>(window(w2) + size_t(e) * DIM * R2_WPR(INTER), window(s2p) + size_t(e) * DIM * R2_SPR(INTER), row0,
                                 R2_H + (b * TOPK + slot) * INTER, lane, acc);
            if (lane < 4) part[sg * 4 + lane] = float(bfloat16_t(acc[lane]));
        }
    } else {
        const uint sh = sg - uint(G * TOPK);
        float sacc[10];
#define SHARED_ROWS(N_)                                                                                         \
    S2_ROWS_NB(INTER, 2, N_, window(sw2), window(ss2), sb2, row0 + sh * 2, hqs + b0 * INTER, uint(INTER), lane, sacc);          \
    if (lane < 2)                                                                                               \
        for (int b = 0; b < N_; ++b) shacc[b * 4 + sh * 2 + lane] = float(bfloat16_t(sacc[lane * N_ + b]));
        switch (rh) {
            case 1: SHARED_ROWS(1) break;
            case 2: SHARED_ROWS(2) break;
            case 3: SHARED_ROWS(3) break;
            case 4: SHARED_ROWS(4) break;
            default: SHARED_ROWS(5) break;
        }
#undef SHARED_ROWS
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < rh && lane < 4) {
        float total = 0.0f;
        for (int s = 0; s < TOPK; ++s) total += part[(sg * TOPK + s) * 4 + lane];
        out[(b0 + sg) * DIM + row0 + lane] = bfloat16_t(total + shacc[sg * 4 + lane]);
    }
