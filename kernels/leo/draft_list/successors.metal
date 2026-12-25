// leo_list_successors (at load): the entries of each row of scores s f32 [R, V] from the 64th largest score on, in no
// order: more than 64 where scores equal the 64th. count u32 [R]; the first CAP of them in keys / ids u32 [R, CAP].
//
// One threadgroup of 1,024 threads per row. It finds the 64th key four bits at a time, from the counts of the keys that
// agree with it so far, and stops as soon as exactly 64 keys lie at or above the cut.
const uint lid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup, j = threadgroup_position_in_grid.y;
threadgroup uint part[32][16];
threadgroup atomic_uint next[1];
const device float* r = s + size_t(j) * V;
uint cut = 0, above = 0; // the bits found; the keys above every key that has them
for (int shift = 28; shift >= 0; shift -= 4) {
    uint n[16] = {0};
    for (uint v = lid; v < uint(V); v += 1024) {
        const uint k = key_of(r[v]);
        if (shift == 28 || (k ^ cut) >> (shift + 4) == 0) n[(k >> shift) & 15] += 1;
    }
    for (uint d = 0; d < 16; ++d) {
        const uint of = simd_sum(n[d]);
        if (lane == 0) part[sg][d] = of;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint d = 15, here = 0;
    for (;; --d) {
        here = 0;
        for (uint i = 0; i < 32; ++i) here += part[i][d];
        if (above + here >= 64 || d == 0) break;
        above += here;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    cut |= d << shift;
    if (above + here == 64) break;
}
if (lid == 0) atomic_store_explicit(next, 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint v = lid; v < uint(V); v += 1024) {
    const uint k = key_of(r[v]);
    if (k >= cut) {
        const uint at = atomic_fetch_add_explicit(next, 1u, memory_order_relaxed);
        if (at < uint(CAP)) {
            keys[j * CAP + at] = k;
            ids[j * CAP + at] = v;
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lid == 0) count[j] = atomic_load_explicit(next, memory_order_relaxed);
