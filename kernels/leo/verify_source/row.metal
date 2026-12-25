// leo_source_row: the latent bf16 [E, D] and the packed compressed KV row u8 [E, D / 2 + D / 16] of each complete group
// of RATIO compressor rows: the pool (RATIO 2), the norm, RoPE and the pack. The groups run over the REM pending rows,
// then the block's rows kv / gate. One simdgroup per group.
static_assert(RATIO == 1 || RATIO == 2, "groups of one or two rows");
static_assert(REM < RATIO, "fewer pending rows than a group");
const uint lane = thread_index_in_simdgroup, e = threadgroup_position_in_grid.y;
device bfloat16_t* lat = latent + size_t(e) * D;
device uchar* out = packed + size_t(e) * (D / 2 + D / 16);
const auto cs = cosv + e * (RD / 2);
const auto sn = sinv + e * (RD / 2);
if (RATIO == 1) {
    norm_rope_pack<D, RD, 16, true>(kv + size_t(e) * D, w, cs, sn, eps[0], lane, lat, out);
    return;
}
threadgroup bfloat16_t pooled[D];
const bool pending = e == 0 && REM == 1;
const size_t second = size_t(2 * e + 1 - REM) * D;
const device T* v0 = pending ? pend_kv : kv + second - D;
const device T* g0 = pending ? pend_gate : gate + second - D;
const device T* v1 = kv + second;
const device T* g1 = gate + second;
for (uint i = lane * 4; i < uint(D); i += 128)
    for (uint d = i; d < i + 4; ++d)
        pooled[d] = bfloat16_t(pool_pair(float(v0[d]), float(v1[d]), float(g0[d]), float(g1[d])));
threadgroup_barrier(mem_flags::mem_threadgroup);
norm_rope_pack<D, RD, 16, true>((const threadgroup bfloat16_t*)pooled, w, cs, sn, eps[0], lane, lat, out);
