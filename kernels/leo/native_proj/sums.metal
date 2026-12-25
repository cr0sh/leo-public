
    // wq_a and wkv, or wo_b alone (NB 0): N rows of the operand x [32, K] times wa [NA, K], then wb [NB, K]; every sum
    // rounded to bf16. Threadgroup (n, m): outputs 32 n .. of [wa | wb], rows M m ..
    threadgroup float red[KS * M * leo_native::NT];
    const int ks = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup);
    const int n = int(threadgroup_position_in_grid.x) * leo_native::NT;
    const int row0 = int(threadgroup_position_in_grid.y) * M;
    static_assert(NA % leo_native::NT == 0 && NB % leo_native::NT == 0, "whole tiles");
    const bool b = n >= NA;
    const int first = b ? n - NA : n;
    leo_native::product<K, K, M, KT, KS>(x + row0 * K, xs + row0 * (K / 32),
                                         (const device uchar*)(b ? wb : wa) + size_t(first) * K,
                                         (b ? sb : sa) + size_t(first) * (K / 32), ks, red);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int m = ks; m < M && row0 + m < rows[0]; m += KS) {
        const bfloat16_t v = bfloat16_t(leo_native::total<M, KS>(red, m, lane));
        if (b) yb[size_t(row0 + m) * NB + first + lane] = v;
        else ya[size_t(row0 + m) * NA + first + lane] = v;
    }
