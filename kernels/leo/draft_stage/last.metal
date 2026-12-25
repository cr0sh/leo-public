// leo_draft_last: the head's input f32 [K, W] of the last stage's streams h bf16 [K, HC, W]: mixed by pre f32 [K, HC],
// rounded to bf16, normed, rounded to bf16. One threadgroup of TG threads per row.
#pragma clang fp contract(off)
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup, row = threadgroup_position_in_grid.y;
threadgroup bfloat16_t mixed[W];
threadgroup float part[32];
threadgroup float inverse[1];
const device bfloat16_t* hr = h + size_t(row) * HC * W;
for (uint d = tid; d < uint(W); d += TG) {
    // MLX's sum over the streams: in order, from 0
    float v = 0.0f;
    for (uint j = 0; j < uint(HC); ++j) {
        const float term = float(hr[j * W + d]) * pre[row * HC + j];
        v = term + v;
    }
    mixed[d] = bfloat16_t(v);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const threadgroup bfloat16_t* mr = mixed;
const float sum = mlx_sum_of_squares<W, TG>(mr, tid, sg, lane, part);
if (tid == 0) inverse[0] = mlx_inverse_rms(sum, 1.0f / float(W), eps[0]);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint d = tid; d < uint(W); d += TG) y[size_t(row) * W + d] = norm_value(float(mixed[d]), inverse[0], float(w[d]));
