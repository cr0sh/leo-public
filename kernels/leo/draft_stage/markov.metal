// leo_draft_markov: a draft row's logits x f32 [N] plus the Markov head's bias of the previous token, w bf16 [N, W] on
// row `previous` of the embedding e bf16 [.., W]. v41_bf16_head_fp32_output for one query: 16 lanes per output.
const uint row = thread_position_in_grid.x / 16;
if (row >= uint(N)) return;
const uint lane = thread_index_in_simdgroup % 16;
const device bfloat16_t* q = e + size_t(previous[0]) * W;
const device bfloat16_t* wr = w + size_t(row) * W;
float sum = 0;
for (uint k = lane * 4; k < uint(W); k += 64) {
    const float4 a = float4(wr[k], wr[k + 1], wr[k + 2], wr[k + 3]);
    const float4 b = float4(q[k], q[k + 1], q[k + 2], q[k + 3]);
    sum += dot(a, b);
}
for (uint offset = 8; offset > 0; offset /= 2) sum += simd_shuffle_down(sum, offset);
if (lane == 0) y[row] = x[row] + sum;
