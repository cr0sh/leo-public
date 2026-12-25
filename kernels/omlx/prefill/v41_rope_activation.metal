
    const uint i = thread_position_in_grid.x * 8;
    if (i >= uint(N)) return;
    uint src = i;
    if (HEADS_MAJOR) {
        const uint h = (i / D) % (ROW / D), l = (i / ROW) % L, b = i / (ROW * L);
        src = ((b * (ROW / D) + h) * L + l) * D + i % D;
    }
    float v[8];
    for (int j = 0; j < 8; ++j) v[j] = float(x[src + j]);
    const uint d = i % D;
    if (d >= uint(D - RD)) {
        const uint p = ((i / ROW) % L) * (RD / 2) + (d - (D - RD)) / 2;
        for (int j = 0; j < 8; j += 2) {
            const float cs = cosv[p + j / 2], sn = INVERSE ? -sinv[p + j / 2] : sinv[p + j / 2];
            const float a = v[j], b = v[j + 1];
            v[j] = float(T(a * cs - b * sn));
            v[j + 1] = float(T(a * sn + b * cs));
        }
    }
    if (!QUANT) {
        for (int j = 0; j < 8; ++j) y[i + j] = T(v[j]);
        return;
    }
    // act_quant (kernel.py): amax over the 32-group held by 4 adjacent lanes, ue8m0 scale,
    // E4M3 round to nearest even, as _SCALE / _ROUND above.
    float amax = 0.0f;
    for (int j = 0; j < 8; ++j) amax = max(amax, abs(v[j]));
    amax = max(amax, simd_shuffle_xor(amax, 1u));
    amax = max(max(amax, simd_shuffle_xor(amax, 2u)), 1e-4f);
    const uint scale_bits = as_type<uint>(amax * (1.0f / 448.0f));
    const int scale_exponent = int((scale_bits >> 23) & 0xFFu) - 127 + int((scale_bits & 0x7FFFFFu) != 0u);
    const float scale = as_type<float>(uint(scale_exponent + 127) << 23);
    for (int j = 0; j < 8; ++j) {
        const float scaled = clamp(v[j] / scale, -448.0f, 448.0f);
        const float a = abs(scaled);
        const int step_exponent = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
        const float step = as_type<float>(uint(step_exponent + 127) << 23);
        y[i + j] = T(sign(scaled) * min(rint(a / step) * step, 448.0f) * scale);
    }
