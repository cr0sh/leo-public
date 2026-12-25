    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint row0 = threadgroup_position_in_grid.x * 4;
    uint3 v;
    uint e = 0;
    if (sg < uint(NB * TOPK)) {
        e = uint(idx[sg]);
        const size_t off = size_t(e) * DIM * INTER;
        v = fold4<INTER>(w2 + off/8, s2p + off/32, row0, hq + sg * INTER, lane);
    } else {
        v = fold8<INTER, 2, NB>(sw2, ss2, row0 + (sg - NB * TOPK) * 2, hqs, lane);
    }
    emit_fold(fold, (sg < uint(NB * TOPK) ? sg * (DIM/4) + row0/4 :
              NB * TOPK * (DIM/4) + row0/2 + sg - NB * TOPK), lane, v, e);
