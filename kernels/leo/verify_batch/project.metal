// leo_batch_project: the compressor's projections of the rows x bf16 [N, K] of up to eight streams from one pass over
// the bf16 weights, as leo_source_proj's (CB token rows a read), stored as the streams' rollback state holds them: kv
// [S, D] and, when GATED, gate [S, D], per stream its pending row if it has one, then its rows. meta: [0] N, then the
// row S of each stream's pending row (-1: none), then that of each token row.
const uint rows = uint(meta[0]);
const uint lane = thread_index_in_simdgroup;
const uint r = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
const bool gated = GATED && r >= uint(D);
const uint o = gated ? r - D : r;
const device bfloat16_t* row = (gated ? wgate : wkv) + size_t(o) * K;
const device int* to = meta + 1 + LEO_VB_STREAMS;
for (uint first = 0; first < rows; first += CB) {
    float acc[CB];
    mlx_gemv_row<K, CB>(row, x + size_t(first) * K, rows - 1 - first, lane, acc);
    if (lane == 0)
        for (uint b = first; b < min(first + CB, rows); ++b) {
            const size_t at = size_t(to[b]) * D + o;
            if (gated) gate[at] = T(acc[b - first]);
            else kv[at] = T(acc[b - first]);
        }
}
if (GATED && lane == 0) {
    const device float* const old_kv[] = {kv0, kv1, kv2, kv3, kv4, kv5, kv6, kv7};
    const device float* const old_gate[] = {gate0, gate1, gate2, gate3, gate4, gate5, gate6, gate7};
    for (uint s = 0; s < LEO_VB_STREAMS; ++s) {
        const int at = meta[1 + s];
        if (at < 0) continue;
        if (gated) gate[size_t(at) * D + o] = T(old_gate[s][o]);
        else kv[size_t(at) * D + o] = T(old_kv[s][o]);
    }
}
