// leo_draft_probs: softmax of each row of the scores x f32 [H * L, N] behind its head's sink: p f32 [H * L, SKIP + N], the
// sink's share first with SKIP = 1, left out with 0; NaN becomes 0. MLX's `softmax_single_row` (kernels/softmax.h) on the
// row [sink | scores], one threadgroup per row, 4 values per thread.
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup, row = threadgroup_position_in_grid.y;
const int L = x_shape[3], N = x_shape[4], M = N + 1;
threadgroup float local_max[32];
threadgroup float local_sum[32];
const device float* xr = x + size_t(row) * N;
float ld[4];
for (int j = 0; j < 4; ++j) {
    const int i = int(tid) * 4 + j;
    ld[j] = i == 0 ? sink[row / L] : (i < M ? xr[i - 1] : -INFINITY);
}
if (sg == 0) {
    local_max[lane] = -INFINITY;
    local_sum[lane] = 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float maxval = -metal::numeric_limits<float>::max();
for (int j = 0; j < 4; ++j) maxval = (maxval < ld[j]) ? ld[j] : maxval;
maxval = simd_max(maxval);
if (lane == 0) local_max[sg] = maxval;
threadgroup_barrier(mem_flags::mem_threadgroup);
maxval = simd_max(local_max[lane]);
float sum = 0.0f;
for (int j = 0; j < 4; ++j) {
    const float e = metal::fast::exp(ld[j] - maxval);
    ld[j] = e;
    sum += e;
}
sum = simd_sum(sum);
if (lane == 0) local_sum[sg] = sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float normalizer = 1.0f / simd_sum(local_sum[lane]);
for (int j = 0; j < 4; ++j) {
    const int i = int(tid) * 4 + j;
    const float v = ld[j] * normalizer;
    if (i >= 1 - SKIP && i < M) p[size_t(row) * (SKIP + N) + i - (1 - SKIP)] = metal::isnan(v) ? 0.0f : v;
}
