    // Threadgroup (n, m): activation rows m * M .. + M - 1 times weight rows n * NT .. + NT - 1 of `wa` [NA, K] and then
    // `wb` [NB, K], in KS simdgroups that split K. x [rows, K] has whole tiles of rows; rows from R on are
    // computed and not stored.
    constexpr int KP = K / KS;
    static_assert(NA % NT == 0 && NB % NT == 0 && KP % KT == 0 && K % KS == 0, "whole tiles");
    // NEAR: the order of MLX's `steel_gemm_thin_nax`: the activation tiles of the same weights are neighbours, and the
    // simdgroups take K by turns, so that they share what they load.
    constexpr int TM = (R + M - 1) / M;
    const int2 tg = NEAR ? int2(threadgroup_position_in_grid.x / TM, threadgroup_position_in_grid.x % TM)
                         : int2(threadgroup_position_in_grid.xy);
    const int n = tg.x * NT, row0 = tg.y * M;
    const int ks = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup);
    const bool second = n >= NA;
    const int first = second ? n - NA : n;
    const device uchar* xr = (const device uchar*)x + size_t(row0) * K * (BITS == 8 ? 1 : 2);
    const device uchar* xsr = (const device uchar*)xs + (BITS == 8 ? size_t(row0) * K / 32 : 0);
    const device uchar* w = (const device uchar*)(second ? wb : wa) + size_t(first) * K * BITS / 8;
    const device uchar* s = (const device uchar*)(second ? sb : sa) + (BITS == 16 ? 0 : size_t(first) * K / 32);

    using O = leo_operands<BITS, KT, M, NT>;
    constexpr auto desc = matmul2d_descriptor(M, NT, KT, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto c = op.template get_destination_cooperative_tensor<typename O::A, typename O::B, float>();
#pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0.0f;
    for (int i = 0; i < KP / KT; ++i) {
        const int k = NEAR ? (i * KS + ks) * KT : ks * KP + i * KT;
        auto a = O::a(xr, xsr, k, K);
        auto b = O::b(w, s, k, K);
        if constexpr (NEAR) {
            if (i % 4 == 0) threadgroup_barrier(mem_flags::mem_none);
            auto held = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            held.load(a);
            op.run(held, b, c);
        } else {
            op.run(a, b, c);
        }
    }

    // The simdgroups' partial sums, element for element: every simdgroup has the same layout.
    threadgroup float red[KS > 1 ? KS * M * NT : 1];
    if (KS > 1) {
#pragma clang loop unroll(full)
        for (ushort i = 0; i < c.get_capacity(); ++i)
            if (c.is_valid_element(i)) {
                const auto id = c.get_multidimensional_index(i);
                red[(ks * M + id[1]) * NT + id[0]] = c[i];
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = ks * 32 + lane; e < M * NT; e += KS * 32) {
            float sum = 0.0f;
            for (int q = 0; q < KS; ++q) sum += red[q * M * NT + e];
            const int r = row0 + e / NT, o = first + e % NT;
            if (r < R) {
                if (second) yb[size_t(r) * NB + o] = T(sum);
                else ya[size_t(r) * NA + o] = T(sum);
            }
        }
    } else {
#pragma clang loop unroll(full)
        for (ushort i = 0; i < c.get_capacity(); ++i)
            if (c.is_valid_element(i)) {
                const auto id = c.get_multidimensional_index(i);
                const int r = row0 + int(id[1]), o = first + int(id[0]);
                if (r < R) {
                    if (second) yb[size_t(r) * NB + o] = T(c[i]);
                    else ya[size_t(r) * NA + o] = T(c[i]);
                }
            }
    }
