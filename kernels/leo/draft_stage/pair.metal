// leo_draft_pair: wq_a . x and wkv . x of a stage's M act-quantized rows x f32 [1, M, K]: qa bf16 [1, M, NA] and kv bf16
// [1, M, NB]. The weights are MXFP8 (four bytes to a word in wa / wb, a scale per 32 in sa / sb). One simdgroup per output
// row, wq_a's before wkv's. sum[v] on lane 0 is the f32 that MLX's `fp_qmv_wide` (2 and 3 rows) and `v41_mxfp8_gemv_rows`
// (4 and 5) round to bf16. There 16 lanes share a row: lane l adds the terms of the scale groups l, l + 16, ... in that
// order, each 8 `float4` dots times the scale, then come shuffles down 8, 4, 2, 1. Here lane l + 16 takes every second
// group of lane l and hands over its term, which lane l adds in its turn.
static_assert(K % 1024 == 0, "a round takes 32 groups");
const uint out = thread_position_in_grid.x / 32, lane = thread_index_in_simdgroup;
const bool key = out >= uint(NA);
const uint row = key ? out - uint(NA) : out;
const device uint* w = (key ? wb : wa) + size_t(row) * (K / 4);
const device uint8_t* sc = (key ? sb : sa) + size_t(row) * (K / 32);
float sum[M];
for (int v = 0; v < M; ++v) sum[v] = 0.0f;
for (uint h = 0; h < uint(K / 1024); ++h) {
    const uint g = lane % 16 + 16 * (2 * h + lane / 16);
    float acc[M];
    for (int v = 0; v < M; ++v) acc[v] = 0.0f;
    for (uint j = 0; j < 8; ++j) {
        float wv[4];
        fp8_decode4(w[8 * g + j], wv); // the values times 2^-8
        const float4 w4 = float4(wv[0], wv[1], wv[2], wv[3]);
        for (int v = 0; v < M; ++v) acc[v] += dot(w4, ((const device float4*)(x + size_t(v) * K))[8 * g + j]);
    }
    const float s = 256.0f * e8m0(sc[g]);
    const float s1 = simd_shuffle_down(s, 16);
    for (int v = 0; v < M; ++v) {
        const float a1 = simd_shuffle_down(acc[v], 16);
        sum[v] += s * acc[v];
        sum[v] += s1 * a1;
    }
}
for (ushort off = 8; off > 0; off >>= 1)
    for (int v = 0; v < M; ++v) sum[v] += simd_shuffle_down(sum[v], off);
if (lane == 0)
    for (int v = 0; v < M; ++v) {
        if (key) kv[v * NB + row] = bfloat16_t(sum[v]);
        else qa[v * NA + row] = bfloat16_t(sum[v]);
    }
