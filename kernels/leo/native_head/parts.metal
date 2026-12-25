    // The unrounded parts [N, KS, O] of the sums that sums.metal adds up, for the tests.
    using namespace leo_native_head;
    threadgroup float red[KS * ROWS * OUTPUTS];
    const int ks = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup);
    const tile t(threadgroup_position_in_grid.x, dims[0]);
    product<K>((const device bfloat*)x + size_t(t.row) * K, (const device bfloat*)w + size_t(t.output) * K, ks, red);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int m = 0; m < ROWS && t.row + m < dims[0]; ++m)
        parts[(size_t(t.row + m) * KS + ks) * dims[1] + t.output + lane] = red[(ks * ROWS + m) * OUTPUTS + lane];
