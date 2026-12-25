// leo_batch_row: leo_source_row for the complete groups of up to eight streams, on leo_batch_project's rows kv / gate:
// the latent bf16 [E, D] and the packed compressed KV row of each group. The packed rows go to the update rows u8 [U, D
// / 2 + D / 16], where each stream's follow the rows that its next buffer of slot 2 misses, copied from its current one
// (slot0 .. slot7). One simdgroup per group, then one per missing row. meta: verify_batch.h, then the first row of each
// group.
static_assert(RATIO == 1 || RATIO == 2, "groups of one or two rows");
constexpr uint W = D / 2 + D / 16;
const uint lane = thread_index_in_simdgroup, e = threadgroup_position_in_grid.y, groups = uint(meta[0]);
if (e >= groups) {
    const device uchar* const slots[] = {slot0, slot1, slot2, slot3, slot4, slot5, slot6, slot7};
    copy_missing<W>(e - groups, lane, meta, slots, update);
    return;
}
device bfloat16_t* lat = latent + size_t(e) * D;
device uchar* out = update + size_t(meta[LEO_VB_TO + e]) * W;
const size_t first = size_t(meta[LEO_VB_TO + groups + e]) * D;
const auto cs = cosv + e * (RD / 2);
const auto sn = sinv + e * (RD / 2);
if (RATIO == 1) {
    norm_rope_pack<D, RD, 16, true>(kv + first, w, cs, sn, eps[0], lane, lat, out);
    return;
}
threadgroup bfloat16_t pooled[D];
const device T* v = kv + first;
const device T* g = gate + first;
for (uint i = lane * 4; i < uint(D); i += 128)
    for (uint d = i; d < i + 4; ++d)
        pooled[d] = bfloat16_t(pool_pair(float(v[d]), float(v[D + d]), float(g[d]), float(g[D + d])));
threadgroup_barrier(mem_flags::mem_threadgroup);
norm_rope_pack<D, RD, 16, true>((const threadgroup bfloat16_t*)pooled, w, cs, sn, eps[0], lane, lat, out);
