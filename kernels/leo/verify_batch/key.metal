// leo_batch_key: leo_source_key for the latents bf16 [E, K] of up to eight streams. The packed keys go to the update
// rows u8 [U, N / 2 + N / 32], where each stream's follow the rows that its next buffer of slot 3 misses, copied from
// its current one (slot0 .. slot7). One threadgroup of 32 simdgroups per key, then one per 32 missing rows. meta:
// verify_batch.h.
static_assert(N == 128, "whole weight rows for 32 simdgroups");
constexpr uint W = N / 2 + N / 32;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint e = threadgroup_position_in_grid.y, groups = uint(meta[0]);
if (e >= groups) {
    const device uchar* const slots[] = {slot0, slot1, slot2, slot3, slot4, slot5, slot6, slot7};
    copy_missing<W>((e - groups) * 32 + sg, lane, meta, slots, update);
    return;
}
threadgroup bfloat16_t key[N];
for (uint o = sg * (N / 32); o < (sg + 1) * (N / 32); ++o) {
    float acc[1];
    mlx_gemv_row<K, 1>(wk + size_t(o) * K, latent + size_t(e) * K, 0, lane, acc);
    if (lane == 0) key[o] = bfloat16_t(acc[0]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0)
    norm_rope_pack<N, RD, 32, false>((const threadgroup bfloat16_t*)key, w, cosv + e * (RD / 2), sinv + e * (RD / 2),
                                    eps[0], lane, (device bfloat16_t*)nullptr,
                                    update + size_t(meta[LEO_VB_TO + e]) * W);
