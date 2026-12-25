    // The shared expert's epilogue, as the fused kernels have it: the SwiGLU of gate and up, clamped at limit[0], then
    // act_quant per 32 values. bf16 in, f32 out.
    const uint i = thread_position_in_grid.x;
    const float lim = limit[0];
    const float u = clamp(float(up[i]), -lim, lim), g = min(float(gate[i]), lim);
    const float y = float(bfloat16_t(g / (1.0f + metal::precise::exp(-g)) * u));
    out[i] = act_quant_value(y, act_scale(max(simd_max(abs(y)), 1e-4f)));
