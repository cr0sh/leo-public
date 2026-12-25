
    // The shared expert's up: N rows of the operand x [32, DIM] times w1 and w3 [INTER, DIM], then the SwiGLU, clamps and
    // bf16 roundings of shared_up_chunk (moe_grouped.h) and act_quant of each 32 inter rows, written as w2's operand: codes
    // y [32, INTER] and scale bytes ys [32, INTER / 32], the rows from N on as padding. Threadgroup (n, m): inter rows 32 n
    // .., rows M m ..; simdgroups 0 .. KS - 1 take w1's parts, the next KS w3's. `counts` is never read: it puts this
    // kernel behind plan's barrier, beside the routed up.
    threadgroup float red[2 * KS * M * leo_native::NT];
    const int sg = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup), ks = sg % KS;
    const int first = int(threadgroup_position_in_grid.x) * leo_native::NT;
    const int row0 = int(threadgroup_position_in_grid.y) * M;
    static_assert(INTER % leo_native::NT == 0, "whole act_quant groups");
    const size_t wo = size_t(first) * DIM, so = size_t(first) * (DIM / 32);
    constexpr int UP = KS * M * leo_native::NT;
    if (sg < KS)
        leo_native::product<DIM, DIM, M, KT, KS>(x + row0 * DIM, xs + row0 * (DIM / 32), (const device uchar*)sw1 + wo,
                                                 ss1 + so, ks, red);
    if (sg >= KS)
        leo_native::product<DIM, DIM, M, KT, KS>(x + row0 * DIM, xs + row0 * (DIM / 32), (const device uchar*)sw3 + wo,
                                                 ss3 + so, ks, red + UP);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float lim = limit[0];
    // the call's last tiles pad the operand to its end
    const int end = row0 + M >= rows[0] ? leo_native::ROWS : row0 + M;
    for (int r = row0 + sg; r < end; r += 2 * KS) {
        uchar code = 0, scale = leo_native::PAD_SCALE;
        if (r < rows[0]) {
            float gate = float(bfloat16_t(leo_native::total<M, KS>(red, r - row0, lane)));
            float up = float(bfloat16_t(leo_native::total<M, KS>(red + UP, r - row0, lane)));
            if (lim > 0.0f) { up = clamp(up, -lim, lim); gate = min(gate, lim); }
            const float v = float(bfloat16_t(gate / (1.0f + metal::precise::exp(-gate)) * up));
            const float q_scale = act_scale(max(simd_max(abs(v)), 1e-4f));
            const float q = round_e4m3(clamp(v / q_scale, -448.0f, 448.0f));
            // the largest finite bf16 values round up to 2^128; simd_max may drop a NaN
            const bool bad = simd_any(leo_native::non_finite(v) || leo_native::non_finite(q * q_scale));
            code = bad ? uchar(0) : e4m3_code(q);
            scale = bad ? leo_native::NAN_SCALE : leo_native::scale_byte(q_scale);
        }
        y[r * INTER + first + lane] = code;
        if (lane == 0) ys[(r * INTER + first) / 32] = scale;
    }
