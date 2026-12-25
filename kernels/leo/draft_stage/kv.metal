// leo_draft_kv: the keys the block attends over, f32 [S + K, D]: the S ring rows (bf16) converted, then the block's K
// rows x bf16 [K, D] through norm, RoPE and act-quant. One simdgroup per row.
const uint lane = thread_index_in_simdgroup, row = threadgroup_position_in_grid.y;
device float* out = y + size_t(row) * D;
const int S = ring_shape[2];
if (row < uint(S)) {
    for (uint i = lane * (D / 32); i < (lane + 1) * (D / 32); ++i) out[i] = float(ring[size_t(row) * D + i]);
    return;
}
const uint k = row - S;
key_row<D, RD>(x + size_t(k) * D, w, cosv + k * (RD / 2), sinv + k * (RD / 2), eps[0], lane, out);
