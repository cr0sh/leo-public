
    uint i = thread_position_in_grid.x;
    float v = float(x[i]);
    float amax = metal::max(metal::simd_max(metal::fabs(v)), 6.0f * 1.17549435e-38f);
    uint bits = as_type<uint>(amax * as_type<float>(0x3e2aaaabu));
    int e = int((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
    float scale = as_type<float>(uint(e + 127) << 23);
    float s = metal::clamp(v / scale, -6.0f, 6.0f);
    float a = metal::fabs(s);
    float q = 0.0f;
    q = a > 0.25f ? 0.5f : q;
    q = a >= 0.75f ? 1.0f : q;
    q = a > 1.25f ? 1.5f : q;
    q = a >= 1.75f ? 2.0f : q;
    q = a > 2.5f ? 3.0f : q;
    q = a >= 3.5f ? 4.0f : q;
    q = a > 5.0f ? 6.0f : q;
    float r = s < 0.0f ? -q : (s > 0.0f ? q : 0.0f);
    out[i] = static_cast<T>(r * scale);
