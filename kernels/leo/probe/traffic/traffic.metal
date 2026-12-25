    // Memory traffic with a checked fold: vectors of 16 bytes, read from `src` or generated, stored in `dst` or not.
    // params: vectors, first index of the generator, first vector in `src`.
    // `dep` is bound for the hazard only.
    const uint3 pos = thread_position_in_grid, dims = threads_per_grid;
    const uint tid = pos.x + dims.x * (pos.y + dims.y * pos.z);
    const uint nthreads = dims.x * dims.y * dims.z;
    const uint n = params[0], base = params[1], at = params[2];
    const device uint4* in = (const device uint4*)src;
    device uint4* out = (device uint4*)dst;
    const uint span = (n + nthreads - 1) / nthreads;
    uint4 acc = uint4(0);
    for (uint s = 0; s < span; ++s) {
        // BLOCK: a thread's vectors are adjacent; else neighbouring threads take adjacent vectors.
        const uint i = BLOCK ? tid * span + s : tid + s * nthreads;
        if (i >= n) break;
        const uint4 made = GEN ? (4u * (base + i) + uint4(0, 1, 2, 3)) * 1664525u : uint4(i);
        const uint4 v = READ ? in[at + i] : made;
        if (WRITE) out[i] = v;
        acc += GEN ? v * 3u + made : v;
    }
    const uint sum = simd_sum(acc.x + acc.y + acc.z + acc.w);
    if (thread_index_in_simdgroup == 0) {
        const uint3 g = threadgroup_position_in_grid, gs = threadgroups_per_grid;
        const uint group = g.x + gs.x * (g.y + gs.y * g.z);
        // the last threadgroup of a line may hold fewer
        fold[group * dispatch_simdgroups_per_threadgroup + simdgroup_index_in_threadgroup] = sum;
    }
