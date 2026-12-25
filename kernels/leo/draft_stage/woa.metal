// leo_draft_woa: act_quant(bf16(wo_a_g . x_g)) of one row's G output groups, bf16 [G R]: x bf16 [G K] act-quantized,
// wo_a MXFP8 [G R, K] (bytes in w, one scale per 32 in sc). MLX's gemv of one bf16 row (`GEMVKernel`, 32 lanes of 4
// values): a lane adds its products one by one in f32, the lanes by shuffles down 16, 8, .. 1. For scale bytes 41 to
// 246 (the draft's are 114 to 119) every product is exact, so only that order decides the bits, and a nonzero sum is at
// least 2^-126, so bf16 makes none of them a -0, whose sign `act_quant_value` would drop (PROVENANCE.md).
// 8 simdgroups of 4 rows: an act-quant group of 32 outputs.
threadgroup float group[32];
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint first = threadgroup_position_in_grid.x * 32, row0 = first + sg * 4;
const device bfloat16_t* xg = x + size_t(row0 / R) * K;
float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
for (uint k = lane * 4; k < uint(K); k += 128) {
    float xv[4];
    for (uint j = 0; j < 4; ++j) xv[j] = float(xg[k + j]);
    for (uint r = 0; r < 4; ++r) {
        float wv[4];
        fp8_decode4(w[size_t(row0 + r) * (K / 4) + k / 4], wv);
        const float scale = 256.0f * e8m0(sc[size_t(row0 + r) * (K / 32) + k / 32]);
        for (uint j = 0; j < 4; ++j) sum[r] += (wv[j] * scale) * xv[j];
    }
}
for (uint r = 0; r < 4; ++r)
    for (ushort off = 16; off > 0; off >>= 1) sum[r] += simd_shuffle_down(sum[r], off);
if (lane == 0)
    for (uint r = 0; r < 4; ++r) group[sg * 4 + r] = float(bfloat16_t(sum[r]));
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    const float v = group[lane];
    const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
    y[first + lane] = bfloat16_t(act_quant_value(v, s));
}
