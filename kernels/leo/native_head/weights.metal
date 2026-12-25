    // bad[g]: how many of the bf16 values of threadgroup g are not finite or not below 2^LIMIT. The exponent field alone
    // decides: 255 is an infinity or a NaN.
    const uint n = simd_sum(uint((as_type<ushort>(w[thread_position_in_grid.x]) >> 7 & 0xFF) >= 127 + LIMIT));
    threadgroup atomic_uint total;
    if (thread_index_in_threadgroup == 0) atomic_store_explicit(&total, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_is_first()) atomic_fetch_add_explicit(&total, n, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index_in_threadgroup == 0)
        bad[threadgroup_position_in_grid.x] = atomic_load_explicit(&total, memory_order_relaxed);
