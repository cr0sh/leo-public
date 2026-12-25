
    // wo_a and act_quant: N rows of the operand x [32, G K] times w [G NG, K], output group g on columns g K ..; every
    // sum rounded to bf16, then act_quant of each 32 outputs, written as wo_b's operand: codes y [32, G NG] and scale
    // bytes ys [32, G NG / 32], the rows from N on as padding. Threadgroup (n, m): outputs 32 n .., rows M m ..
    threadgroup float red[KS * M * leo_native::NT];
    const int ks = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup);
    const int first = int(threadgroup_position_in_grid.x) * leo_native::NT;
    const int row0 = int(threadgroup_position_in_grid.y) * M, col = first / NG * K;
    static_assert(NG % leo_native::NT == 0, "whole tiles");
    leo_native::product<K, G * K, M, KT, KS>(x + row0 * (G * K) + col, xs + (row0 * (G * K) + col) / 32,
                                             (const device uchar*)w + size_t(first) * K,
                                             s + size_t(first) * (K / 32), ks, red);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // the call's last tiles pad the operand to its end
    const int end = row0 + M >= rows[0] ? leo_native::ROWS : row0 + M;
    for (int r = row0 + ks; r < end; r += KS) {
        uchar code = 0, scale = leo_native::PAD_SCALE;
        if (r < rows[0]) {
            const float v = float(bfloat16_t(leo_native::total<M, KS>(red, r - row0, lane)));
            const float q_scale = act_scale(max(simd_max(abs(v)), 1e-4f));
            const float q = round_e4m3(clamp(v / q_scale, -448.0f, 448.0f));
            // the largest finite bf16 values round up to 2^128; simd_max may drop a NaN
            const bool bad = simd_any(leo_native::non_finite(v) || leo_native::non_finite(q * q_scale));
            code = bad ? uchar(0) : e4m3_code(q);
            scale = bad ? leo_native::NAN_SCALE : leo_native::scale_byte(q_scale);
        }
        y[r * (G * NG) + first + lane] = code;
        if (lane == 0) ys[(r * (G * NG) + first) / 32] = scale;
    }
