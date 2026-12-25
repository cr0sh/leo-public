// leo_list_head: v41_bf16_head_fp32_output with output i on row ids[i] of the weight w bf16 [V, K]: the NQ rows x f32
// [NQ, K] on N rows, y f32 [NQ, N]. 16 lanes per output.
const uint row = thread_position_in_grid.x / 16;
if (row >= uint(N)) return;
const uint lane = thread_index_in_simdgroup % 16;
const device bfloat16_t* wr = w + size_t(ids[row]) * K;
float sum[NQ];
for (int q = 0; q < NQ; ++q) sum[q] = 0;
for (uint k = lane * 4; k < uint(K); k += 64) {
    const float4 a = float4(wr[k], wr[k + 1], wr[k + 2], wr[k + 3]);
    for (int q = 0; q < NQ; ++q) {
        const float4 b = float4(x[q * K + k], x[q * K + k + 1], x[q * K + k + 2], x[q * K + k + 3]);
        sum[q] += dot(a, b);
    }
}
for (uint offset = 8; offset > 0; offset /= 2) {
    for (int q = 0; q < NQ; ++q) sum[q] += simd_shuffle_down(sum[q], offset);
}
if (lane == 0) for (int q = 0; q < NQ; ++q) y[q * N + row] = sum[q];
