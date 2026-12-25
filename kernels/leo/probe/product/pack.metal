    // Rows x [R, X] as the operand of `native.metal`, with zero rows up to RP: act_quant's E4M3 codes and e8m0 scales
    // (BITS 8) or bf16 (16). One simdgroup per 32 values. Act-quantized values keep their value: on the grid
    // of a scale is on the grid of half that scale.
    const uint i = thread_position_in_grid.x;
    const float v = i < uint(R * X) ? float(x[i]) : 0.0f;
    if (BITS == 8) {
        const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
        ((device uchar*)y)[i] = e4m3_code(round_e4m3(clamp(v / s, -448.0f, 448.0f)));
        if (thread_index_in_simdgroup == 0) scales[i / 32] = uchar(as_type<uint>(s) >> 23);
    } else {
        ((device bfloat16_t*)y)[i] = bfloat16_t(v);
    }
