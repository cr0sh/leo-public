
    const uint lane = thread_index_in_simdgroup, sgi = simdgroup_index_in_threadgroup, part = sgi % KS;
    const uint row = threadgroup_position_in_grid.x * (TPG / 32 / KS) + sgi / KS;
    threadgroup float pdot[TPG / 32][NB];
    if (row < uint(NE)) {
        float dot[NB];
        for (int b = 0; b < NB; ++b) dot[b] = 0.0f;
        const device bfloat16_t* wr = w + row * DIM;
        for (uint k = part * (DIM / KS) + lane * 8; k < (part + 1) * (DIM / KS); k += 256) {
            const float4 w0 = float4(*(const device packed_bfloat4*)(wr + k));
            const float4 w1 = float4(*(const device packed_bfloat4*)(wr + k + 4));
            for (int b = 0; b < NB; ++b) {
                const auto xb = x + b * DIM;
                const float4 a0 = float4(*(const device packed_bfloat4*)(xb + k));
                const float4 a1 = float4(*(const device packed_bfloat4*)(xb + k + 4));
                dot[b] += a0.x * w0.x; dot[b] += a0.y * w0.y; dot[b] += a0.z * w0.z; dot[b] += a0.w * w0.w;
                dot[b] += a1.x * w1.x; dot[b] += a1.y * w1.y; dot[b] += a1.z * w1.z; dot[b] += a1.w * w1.w;
            }
        }
        for (int b = 0; b < NB; ++b) {
            const float dp = simd_sum(dot[b]);
            if (lane == 0) pdot[sgi][b] = dp;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row < uint(NE) && part == 0 && lane == 0) {
        for (int b = 0; b < NB; ++b) {
            float d = 0.0f;
            for (uint p = 0; p < KS; ++p) d += pdot[sgi + p][b];
            const float raw = d / temp[0];
            // torch F.softplus: x above threshold 20, else log1p(exp(x)) (accurate for tiny exp(x)).
            const float y = metal::precise::exp(raw);
            const float sp = raw > 20.0f ? raw
                : (y < 1e-4f ? y * (1.0f - y * (0.5f - y * (1.0f / 3.0f))) : metal::precise::log(1.0f + y));
            scores[b * NE + row] = metal::precise::sqrt(sp);
        }
    }
    // act_quant(x) for the expert GEMMs: groups of 32, spread over the gate grid.
    const uint group = threadgroup_position_in_grid.x * (TPG / 32) + sgi;
    for (uint gb = group; gb < uint(NB * (DIM / 32)); gb += NGROUPS_STRIDE) {
        const uint b = gb / (DIM / 32), g = gb % (DIM / 32);
        const float v = float(x[b * DIM + g * 32 + lane]);
        const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
        xq[b * DIM + g * 32 + lane] = act_quant_value(v, s);
    }
