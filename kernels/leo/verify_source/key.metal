// leo_source_key: the packed index key u8 [E, N / 2 + N / 32] of each latent row bf16 [E, K]: wk bf16 [N, K] on it (as MLX's
// one-row GEMV, rounded to bf16), the key's norm, RoPE and the pack. One threadgroup of 32 simdgroups per row, each
// taking N / 32 weight rows; the first one finishes the key.
static_assert(N == 128, "whole weight rows for 32 simdgroups");
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, e = threadgroup_position_in_grid.y;
threadgroup bfloat16_t key[N];
for (uint o = sg * (N / 32); o < (sg + 1) * (N / 32); ++o) {
    float acc[1];
    mlx_gemv_row<K, 1>(wk + size_t(o) * K, latent + size_t(e) * K, 0, lane, acc);
    if (lane == 0) key[o] = bfloat16_t(acc[0]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0)
    norm_rope_pack<N, RD, 32, false>((const threadgroup bfloat16_t*)key, w, cosv + e * (RD / 2), sinv + e * (RD / 2),
                                    eps[0], lane, (device bfloat16_t*)nullptr, packed + size_t(e) * (N / 2 + N / 32));
