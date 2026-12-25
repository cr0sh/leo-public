// leo_swiglu_fp8: v41_swiglu_fp8_activation with eight consecutive values per thread (PROVENANCE.md).
//
// gate and up bf16 [.., D] (D a multiple of 32), weights f32 (one value per row of D, read only with WEIGHTED), limit
// f32 [1] -> y bf16, gate's shape: bf16(silu(min(gate, limit)) * clip(up, limit) * weight), then the fp8 round trip on
// each 32 values. Grid: elements / 8, so the four adjacent lanes that hold a 32-value group are always all there.
const uint i = thread_position_in_grid.x * 8;
const float lim = limit[0];
const float w = WEIGHTED ? weights[WEIGHTED ? i / D : 0] : 1.0f;
float v[8];
for (int j = 0; j < 8; ++j) {
    float g = gate[i + j], u = up[i + j];
    if (lim != 0.0f) {
        g = min(g, lim);
        u = clamp(u, -lim, lim);
    }
    const float neg_sigmoid = 1.0f / (1.0f + metal::precise::exp(abs(g)));
    const float sigmoid = g < 0 ? neg_sigmoid : 1.0f - neg_sigmoid;
    float value = (g * sigmoid) * u;
    if (WEIGHTED) value *= w;
    v[j] = float(T(value));
}
// The group's largest magnitude: this thread's eight, then its three neighbours'. The precise max skips a NaN, as
// simd_max does.
float amax = 0.0f;
for (int j = 0; j < 8; ++j) amax = metal::precise::max(amax, abs(v[j]));
amax = metal::precise::max(amax, simd_shuffle_xor(amax, 1u));
amax = metal::precise::max(metal::precise::max(amax, simd_shuffle_xor(amax, 2u)), 1e-4f);
const uint scale_bits = as_type<uint>(amax * (1.0f / 448.0f));
const int scale_exponent = int((scale_bits >> 23) & 0xFFu) - 127 + int((scale_bits & 0x7FFFFFu) != 0u);
const float scale = as_type<float>(uint(scale_exponent + 127) << 23);
for (int j = 0; j < 8; ++j) {
    const float scaled = clamp(v[j] / scale, -448.0f, 448.0f);
    const float a = abs(scaled);
    const int step_exponent = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_exponent + 127) << 23);
    const float q = sign(scaled) * min(rint(a / step) * step, 448.0f);
    y[i + j] = T(q * scale);
}
