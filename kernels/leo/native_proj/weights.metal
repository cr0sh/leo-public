
    // Whether the MXFP8 matrix of `groups` 32-value groups (codes w, scale bytes s) keeps the products' limits:
    // bad[t] = the groups of threadgroup t with an E4M3 NaN code, or a scale byte outside LO ..= HI. Byte 0 is taken for
    // a group of zeros. One simdgroup per group.
    const uint i = thread_position_in_grid.x, g = i / 32;
    const uchar mag = ((const device uchar*)w)[i] & 127, scale = s[g];
    const bool nan = simd_any(mag == 127), zero = simd_all(mag == 0);
    const bool bad_scale = !((scale >= LO && scale <= HI) || (scale == 0 && zero));
    const uint sum = simd_sum(uint(thread_index_in_simdgroup == 0 && (nan || bad_scale)));
    threadgroup uint counts[32];
    if (thread_index_in_simdgroup == 0) counts[simdgroup_index_in_threadgroup] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index_in_threadgroup < 32) {
        const uint sg = thread_index_in_threadgroup;
        const uint t = simd_sum(sg < simdgroups_per_threadgroup ? counts[sg] : 0u);
        if (sg == 0) bad[threadgroup_position_in_grid.x] = t;
    }
