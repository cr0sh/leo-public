
    // act_quant rows x f32 [N, X] as the operand of the products: codes y [32, X] and scale bytes ys [32, X / 32], one
    // simdgroup per 32 values. Each code stands for x's value bit for bit, the sign of a zero included: a value on the
    // grid of one scale is on the grid of half that scale, so the scale found from the quantised values holds them. A
    // group with a non-finite value gets scale byte 255.
    const uint i = thread_position_in_grid.x;
    const bool real = int(i / uint(X)) < rows[0];
    const float v = real ? x[i] : 0.0f;
    const bool bad = simd_any(leo_native::non_finite(v));   // simd_max may drop a NaN
    const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
    const uchar sign = uchar((as_type<uint>(v) >> 31) << 7);
    y[i] = bad ? uchar(0) : uchar(sign | e4m3_code(round_e4m3(abs(v) / s)));
    if (thread_index_in_simdgroup == 0)
        ys[i / 32] = !real ? leo_native::PAD_SCALE : bad ? leo_native::NAN_SCALE : leo_native::scale_byte(s);
