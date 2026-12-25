// leo_draft_norm: norm, then act-quant, of the rows x bf16 [K, W]: one threadgroup of TG threads per row.
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup, row = threadgroup_position_in_grid.y;
threadgroup float part[32];
threadgroup float inverse[1];
const device bfloat16_t* xr = x + size_t(row) * W;
const float sum = mlx_sum_of_squares<W, TG>(xr, tid, sg, lane, part);
if (tid == 0) inverse[0] = mlx_inverse_rms(sum, 1.0f / float(W), eps[0]);
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv = inverse[0];
for (uint i = tid * 4; i < uint(W); i += TG * 4) {
    float v[4];
    for (uint j = 0; j < 4; ++j) v[j] = norm_value(float(xr[i + j]), inv, float(w[i + j]));
    const float scale = fp8_scale(group_amax<4>(v));
    for (uint j = 0; j < 4; ++j) y[size_t(row) * W + i + j] = fp8_value(v[j], scale);
}
