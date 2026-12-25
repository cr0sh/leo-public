
    const uint i = thread_position_in_grid.x;
    uint n = 1;
    for (int dim = 0; dim < pair_ndim; ++dim) n *= pair_shape[dim];
    n /= 2;
    float v = 0.0f;
    if (i < n) {
        const uint j = (i / D) * (2 * D) + i % D; float g = pair[j], u = pair[j + D];
        if (limit[0] != 0.0f) {
            g = min(g, limit[0]);
            u = clamp(u, -limit[0], limit[0]);
        }
        // Match MLX sigmoid arithmetic before the intermediate dtype cast.
        const float neg_sigmoid = 1.0f / (1.0f + metal::precise::exp(abs(g)));
        const float sigmoid = g < 0 ? neg_sigmoid : 1.0f - neg_sigmoid;
        float value = (g * sigmoid) * u;
        if (WEIGHTED) value *= weights[i / D];
        v = float(T(value));
    }

    // DeepSeek-V4.1-Flash inference/kernel.py act_quant: amax = max(amax, 1e-4); the ue8m0
    // scale is fast_round_scale = 2^ceil(log2(amax * fp32(1/448))) taken from the product's
    // IEEE bits (exponent, +1 if any mantissa bit is set) rather than a transcendental log2.
    const float amax = max(simd_max(abs(v)), 1e-4f);
    const uint scale_bits = as_type<uint>(amax * (1.0f / 448.0f));
    const int scale_exponent = int((scale_bits >> 23) & 0xFFu) - 127 + int((scale_bits & 0x7FFFFFu) != 0u);
    // Integer powers of two must be exact, including FP8 rounding ties.
    const float scale = as_type<float>(uint(scale_exponent + 127) << 23);
    const float scaled = clamp(v / scale, -448.0f, 448.0f);
    const float a = abs(scaled);
    // E4M3 grid step from the binade of a, read from its exponent bits (exact; a log2 can
    // misplace values just below a power of two). Subnormal grid below 2^-6 is 2^-9.
    const int step_exponent = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_exponent + 127) << 23);

    const float q = sign(scaled) * min(rint(a / step) * step, 448.0f);
    if (i < n) y[i] = T(q * scale);
