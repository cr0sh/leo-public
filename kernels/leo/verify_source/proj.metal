// leo_source_proj: the compressor's projections of the rows x bf16 [R, K] from one pass over the bf16 weights: kv [R, N] =
// x @ wkv.T and, when GATED, gate [R, N] = x @ wgate.T, in T. One simdgroup per weight row, which it reads once for every
// CB token rows; past the last token row it sums that one again and drops the result. R is read at run time, so that a
// pipeline serves every row count.
const uint rows = x_shape[0];
const uint lane = thread_index_in_simdgroup;
const uint r = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
const bool gated = GATED && r >= uint(N);
const uint o = gated ? r - N : r;
const device bfloat16_t* row = (gated ? wgate : wkv) + size_t(o) * K;
for (uint first = 0; first < rows; first += CB) {
    float acc[CB];
    mlx_gemv_row<K, CB>(row, x + size_t(first) * K, rows - 1 - first, lane, acc);
    if (lane == 0)
        for (uint b = first; b < min(first + CB, rows); ++b) {
            if (gated) gate[b * N + o] = T(acc[b - first]);
            else kv[b * N + o] = T(acc[b - first]);
        }
}
