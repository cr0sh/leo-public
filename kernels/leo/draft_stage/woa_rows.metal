// leo_draft_woa_rows: `leo_draft_woa` for NR token rows: act_quant(bf16(wo_a_g . x_g)), bf16 [1, NR, G R], of x bf16
// [1, NR, G K] act-quantized. MLX's gemv of 2 to 5 bf16 rows (`GemvWide`, 32 lanes): a lane adds 8 `float4` dots in f32,
// then that sum to its own; the lanes by shuffles down 16, 8, .. 1. The products are exact as in `woa.metal`, so again
// only the order decides, and no sum becomes a -0.
threadgroup float group[NR * 32];
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint first = threadgroup_position_in_grid.x * 32, row0 = first + sg * 4;
const device bfloat16_t* xg = x + size_t(row0 / R) * K;
float sum[4][NR];
for (uint r = 0; r < 4; ++r)
    for (uint v = 0; v < uint(NR); ++v) sum[r][v] = 0.0f;
for (uint block = 0; block < uint(K / 1024); ++block) {
    float acc[4][NR];
    for (uint r = 0; r < 4; ++r)
        for (uint v = 0; v < uint(NR); ++v) acc[r][v] = 0.0f;
    for (uint i = 0; i < 8; ++i) {
        const uint at = 256 * block + 32 * i + lane; // of four values
        float4 xv[NR];
        for (uint v = 0; v < uint(NR); ++v)
            xv[v] = float4(((const device vec<bfloat16_t, 4>*)(xg + size_t(v) * (G * K)))[at]);
        for (uint r = 0; r < 4; ++r) {
            float wv[4];
            fp8_decode4(w[size_t(row0 + r) * (K / 4) + at], wv);
            const float scale = 256.0f * e8m0(sc[size_t(row0 + r) * (K / 32) + at / 8]);
            const float4 w4 = float4(wv[0], wv[1], wv[2], wv[3]) * scale;
            for (uint v = 0; v < uint(NR); ++v) acc[r][v] += dot(w4, xv[v]);
        }
    }
    for (uint r = 0; r < 4; ++r)
        for (uint v = 0; v < uint(NR); ++v) sum[r][v] += acc[r][v];
}
for (ushort off = 16; off > 0; off >>= 1)
    for (uint r = 0; r < 4; ++r)
        for (uint v = 0; v < uint(NR); ++v) sum[r][v] += simd_shuffle_down(sum[r][v], off);
if (lane == 0)
    for (uint r = 0; r < 4; ++r)
        for (uint v = 0; v < uint(NR); ++v) group[v * 32 + sg * 4 + r] = float(bfloat16_t(sum[r][v]));
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg < uint(NR)) {
    const float v = group[sg * 32 + lane];
    const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
    y[size_t(sg) * (G * R) + first + lane] = bfloat16_t(act_quant_value(v, s));
}
