    // y f32 [N, O] = the operand's first N rows x [.., K] times w bf16 [O, K]; dims = [N, O]. The parts of a sum are added in
    // fp32 from +0, part 0 first.
    using namespace leo_native_head;
    threadgroup float red[KS * ROWS * OUTPUTS];
    const int ks = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup);
    const tile t(threadgroup_position_in_grid.x, dims[0]);
    product<K>((const device bfloat*)x + size_t(t.row) * K, (const device bfloat*)w + size_t(t.output) * K, ks, red);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int m = ks; m < ROWS && t.row + m < dims[0]; m += KS) {
        float sum = 0.0f;
        for (int q = 0; q < KS; ++q) sum += red[(q * ROWS + m) * OUTPUTS + lane];
        y[size_t(t.row + m) * dims[1] + t.output + lane] = sum;
    }
