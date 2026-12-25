
    // Engram's decoded rows x bf16 [N, X] as the operand of its product: act_quant of every 32 values, then the bytes
    // that pack.metal writes for act_quant's output, codes y [32, X] and scale bytes ys [32, X / 32]. One simdgroup per 32
    // values.
    const uint i = thread_position_in_grid.x;
    const bool real = int(i / uint(X)) < rows[0];
    const float raw = real ? float(x[i]) : 0.0f;

    // act_quant with the expressions of v41_fp8_activation, whose sign() keeps the sign of a zero
    const float scale = act_scale(max(simd_max(abs(raw)), 1e-4f));
    const float scaled = clamp(raw / scale, -448.0f, 448.0f);
    const float a = abs(scaled);
    const int step_exponent = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_exponent + 127) << 23);
    const float q = sign(scaled) * min(rint(a / step) * step, 448.0f);
    const float v = float(bfloat16_t(q * scale));

    // pack.metal's: the scale is found again from the quantised values, which may fit a smaller one
    const bool bad = simd_any(leo_native::non_finite(v));   // simd_max may drop a NaN
    const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
    const uchar negative = uchar((as_type<uint>(v) >> 31) << 7);
    y[i] = bad ? uchar(0) : uchar(negative | e4m3_code(round_e4m3(abs(v) / s)));
    if (thread_index_in_simdgroup == 0)
        ys[i / 32] = !real ? leo_native::PAD_SCALE : bad ? leo_native::NAN_SCALE : leo_native::scale_byte(s);
