
    threadgroup float yb[NB][32];
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint row0 = threadgroup_position_in_grid.x * 32 + sg * 4;    // 8 simdgroups x 4 rows
    const uint g = row0 / R;
    float acc[4 * NB];
    fp8_rows_nb<K, 4, NB>(w, sc, row0, x + g * K, uint(G * K), lane, acc);
    if (lane < 4) for (int b = 0; b < NB; ++b) yb[b][sg * 4 + lane] = float(bfloat16_t(acc[lane * NB + b]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint v = sg; v < uint(NB); v += 8) {
        const float y = yb[v][lane];
        const float s = act_scale(max(simd_max(abs(y)), 1e-4f));
        yq[v * (G * R) + threadgroup_position_in_grid.x * 32 + lane] = act_quant_value(y, s);
    }
