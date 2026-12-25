    // One threadgroup of 1024 threads (32 simdgroups). Route: simdgroup b runs moe_up_nb's top-k selection and
    // routing weights for row b (rows b0 + sg in turns of 32). Plan: the NR = NB * TOPK routes grouped by expert:
    // order holds each expert's routes (b * TOPK + slot) ascending, the experts ascending; the work items cut each
    // expert's routes into chunks of at most CHU (up) / CHD (down) routes, items_*[i] = (expert, start in order,
    // count), in expert order; counts = (up items, down items). Thread e has expert e (NE <= 1024). ROUTES: the
    // routes the threadgroup memory holds.
    const int NB = scores_shape[0] / NE, NR = NB * TOPK;
    threadgroup int chosen[32][8];
    threadgroup int ids[ROUTES];
    threadgroup int tot[3][32];
    threadgroup atomic_int routed[NE];  // each expert's routes
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    if (tid < uint(NE)) atomic_store_explicit(&routed[tid], 0, memory_order_relaxed);
    for (int b0 = 0; b0 < NB; b0 += 32) {
        const int b = b0 + int(sg) < NB ? b0 + int(sg) : 0;
        const device float* sc_b = scores + b * NE;
        topk_select<NE, TOPK>(sc_b, bias, chosen[sg], lane);
        if (lane == 0 && b0 + int(sg) < NB) {
            float wsum = 0.0f;
            for (int j = 0; j < TOPK; ++j) wsum += sc_b[chosen[sg][j]];
            for (int j = 0; j < TOPK; ++j) {
                out_idx[b * TOPK + j] = chosen[sg][j];
                out_w[b * TOPK + j] = sc_b[chosen[sg][j]] / (wsum + 1e-20f) * route_scale[0];
                ids[b * TOPK + j] = chosen[sg][j];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // (a row of NaN scores chooses no expert: topk_select's ids are then past NE)
    for (int r = int(tid); r < NR; r += 1024)
        if (uint(ids[r]) < uint(NE)) atomic_fetch_add_explicit(&routed[ids[r]], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int e = int(tid), c = e < NE ? atomic_load_explicit(&routed[e], memory_order_relaxed) : 0;
    const int cu = (c + CHU - 1) / CHU, cd = (c + CHD - 1) / CHD;
    // exclusive prefix sums over the experts: within the simdgroup, then over the simdgroups' totals
    int s = simd_prefix_exclusive_sum(c), su = simd_prefix_exclusive_sum(cu), sd = simd_prefix_exclusive_sum(cd);
    if (lane == 31) { tot[0][sg] = s + c; tot[1][sg] = su + cu; tot[2][sg] = sd + cd; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = 0; q < sg; ++q) { s += tot[0][q]; su += tot[1][q]; sd += tot[2][q]; }
    if (tid == 1023) { counts[0] = su + cu; counts[1] = sd + cd; }
    if (c == 0) return;
    int k = 0;
    // without the hint a loop of a run-time count costs microseconds here
    #pragma clang loop unroll_count(16)
    for (int r = 0; r < NR; ++r) if (ids[r] == e) order[s + k++] = r;
    for (int i = 0; i < cu; ++i) {
        items_u[(su + i) * 3] = e; items_u[(su + i) * 3 + 1] = s + i * CHU; items_u[(su + i) * 3 + 2] = min(CHU, c - i * CHU);
    }
    for (int i = 0; i < cd; ++i) {
        items_d[(sd + i) * 3] = e; items_d[(sd + i) * 3 + 1] = s + i * CHD; items_d[(sd + i) * 3 + 2] = min(CHD, c - i * CHD);
    }
