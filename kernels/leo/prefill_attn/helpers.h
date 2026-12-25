
// Helpers of leo_prefill_attention and leo_prefill_round, four values at a time: v41_rope_activation's rotation and
// act_quant.

// The rotation of the pairs (v.x, v.y) and (v.z, v.w), each result rounded to bf16. Metal's safe math mode fuses the
// product and the sum of one expression: these are written as the original's, or their bits change.
inline float4 rotate_pairs(float4 v, float2 cs, float2 sn) {
    const float2 a = v.xz, b = v.yw;
    const float2 x = float2(vec<bfloat, 2>(a * cs - b * sn));
    const float2 y = float2(vec<bfloat, 2>(a * sn + b * cs));
    return float4(x.x, y.x, x.y, y.y);
}

// The largest magnitude of eight values (NaN counts as nothing, unless all are).
inline float largest(float4 a, float4 b) {
    const float4 m = max(abs(a), abs(b));
    return max(max(m.x, m.y), max(m.z, m.w));
}

// The ue8m0 scale of a group of 32 values with the largest magnitude amax (floored at 1e-4).
inline float fp8_scale(float amax) {
    const uint scale_bits = as_type<uint>(amax * (1.0f / 448.0f));
    const int scale_exponent = int((scale_bits >> 23) & 0xFFu) - 127 + int((scale_bits & 0x7FFFFFu) != 0u);
    return as_type<float>(uint(scale_exponent + 127) << 23);
}

// The E4M3 round trip of v at that scale, to nearest even. Both divisors are powers of two, so the products with their
// reciprocals are the quotients.
inline float4 fp8_round(float4 v, float scale, float per_scale) {
    const float4 scaled = clamp(v * per_scale, -448.0f, 448.0f);
    const float4 a = abs(scaled);
    const int4 step_exponent = max(int4((as_type<uint4>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float4 step = as_type<float4>(uint4(step_exponent + 127) << 23);
    const float4 per_step = as_type<float4>(uint4(127 - step_exponent) << 23);
    return sign(scaled) * min(rint(a * per_step) * step, 448.0f) * scale;
}
