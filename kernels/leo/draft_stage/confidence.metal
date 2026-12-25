// leo_draft_confidence: the checkpoint's confidence head on K draft rows, y[k] = w . [m ; e[t]] in f32: m bf16 [W] the
// last stage's streams h bf16 [K, HC, W] mixed by pre f32 [K, HC] as in leo_draft_last, e bf16 [.., R] the Markov
// embedding of the token t before the row: previous[k], or with SHIFT anchor[0] for the first row and previous[k - 1]
// for the others. One threadgroup of 256 threads per row.
#pragma clang fp contract(off)
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup, row = threadgroup_position_in_grid.y;
threadgroup float part[32];
const device bfloat16_t* hr = h + size_t(row) * HC * W;
const uint token = !SHIFT ? previous[row] : (row == 0 ? anchor[0] : previous[row - 1]);
const device bfloat16_t* er = e + size_t(token) * R;
float sum = 0.0f;
for (uint d = tid; d < uint(W); d += 256) {
    float v = 0.0f;
    for (uint j = 0; j < uint(HC); ++j) {
        const float term = float(hr[j * W + d]) * pre[row * HC + j];
        v = term + v;
    }
    sum += float(bfloat16_t(v)) * float(w[d]);
}
for (uint d = tid; d < uint(R); d += 256) sum += float(er[d]) * float(w[W + d]);
sum = simd_sum(sum);
if (lane == 0) part[sg] = sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    const float total = simd_sum(lane < 8 ? part[lane] : 0.0f);
    if (lane == 0) y[row] = total;
}
