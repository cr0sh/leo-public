
    constexpr uint TPG = 1024, BINS = 4096;
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup, row = threadgroup_position_in_grid.x;
    // Row width n and count K; SN / KS: the row strides of scores (and cand) / ids.
    const uint n = meta[0], K = meta[1], SN = n, KS = K;
    const uint k = min(K, n);
    const auto s = scores + size_t(row) * SN;
    device int* out = ids + size_t(row) * KS;
    threadgroup atomic_uint hist[BINS];
    threadgroup uint part[32];
    threadgroup uint found_bin, found_above;
    uint prefix = 0, above = 0;
    for (uint p = 0; p < 3; ++p) {
        const uint shift = p == 0 ? 20u : p == 1 ? 8u : 0u, bits = p == 2 ? 8u : 12u, nb = 1u << bits;
        for (uint b = tid; b < nb; b += TPG) atomic_store_explicit(hist + b, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n; i += TPG) {
            const uint key = v41_score_key(s[i]);
            if (p == 0 || (key >> (shift + bits)) == prefix)
                atomic_fetch_add_explicit(hist + ((key >> shift) & (nb - 1u)), 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Thread t owns bins counted down from the top: nb - 1 - (t * per) - j.
        const uint per = nb / TPG > 0 ? nb / TPG : 1u;
        uint local = 0;
        if (tid * per < nb)
            for (uint j = 0; j < per; ++j) local += atomic_load_explicit(hist + (nb - 1u - (tid * per + j)), memory_order_relaxed);
        const uint incl = simd_prefix_inclusive_sum(local);
        if (lane == 31) part[sg] = incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint before = incl - local;
        for (uint q = 0; q < sg; ++q) before += part[q];
        const uint want = k - above;
        if (tid * per < nb && before < want && before + local >= want) {
            uint acc = before;
            for (uint j = 0; j < per; ++j) {
                const uint bin = nb - 1u - (tid * per + j);
                const uint c = atomic_load_explicit(hist + bin, memory_order_relaxed);
                if (acc + c >= want) { found_bin = bin; found_above = acc; break; }
                acc += c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = (prefix << bits) | found_bin;
        above += found_above;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // prefix = T, the k-th largest key; above = keys > T; take k - above ties at T by position.
    const uint kinf = v41_score_key(-INFINITY);
    const uint ties = prefix == kinf ? 0u : k - above;
    const uint lead = (K - k) + (prefix == kinf ? k - above : 0u);
    const uint first = uint((ulong(n) * tid) / TPG), last = uint((ulong(n) * (tid + 1)) / TPG);
    uint ng = 0, ne = 0;
    for (uint i = first; i < last; ++i) {
        const uint key = v41_score_key(s[i]);
        ng += key > prefix;
        ne += key == prefix;
    }
    const uint ig = simd_prefix_inclusive_sum(ng), ie = simd_prefix_inclusive_sum(ne);
    threadgroup uint pg[32], pe[32];
    if (lane == 31) { pg[sg] = ig; pe[sg] = ie; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gb = ig - ng, eb = ie - ne;
    for (uint q = 0; q < sg; ++q) { gb += pg[q]; eb += pe[q]; }
    for (uint i = tid; i < lead; i += TPG) out[i] = -1;
    uint o = lead + gb + min(eb, ties), r = eb;
    for (uint i = first; i < last; ++i) {
        const uint key = v41_score_key(s[i]);
        const bool take = key > prefix || (key == prefix && r < ties);
        r += key == prefix;
        if (take) out[o++] = CAND ? cand[size_t(row) * SN + i] : int(i);
    }
