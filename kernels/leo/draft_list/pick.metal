// leo_list_pick: the 256 best of a row's 64 * 16 kept entries, in order: their positions u32, ids u32 and logits z f32
// (without the mean bias), [R, 256] each. ids u32 [N] is the id of each position; with ALL positions are ids.
//
// One threadgroup of 1,024 threads per row, a thread per entry: it counts what goes before its entry in the 64 sorted
// runs, by binary search.
const uint lid = thread_position_in_threadgroup.x, j = threadgroup_position_in_grid.y;
threadgroup uint tk[1024];
threadgroup uint tp[1024];
const uint key = keys[j * 1024 + lid], p = places[j * 1024 + lid];
tk[lid] = key;
tp[lid] = p;
threadgroup_barrier(mem_flags::mem_threadgroup);
uint rank = 0;
for (uint r = 0; r < 1024; r += 16) {
    uint n = 0;
    for (uint h = 8; h > 0; h >>= 1) n += before(tk[r + n + h - 1], tp[r + n + h - 1], key, p) ? h : 0;
    rank += n + (before(tk[r + n], tp[r + n], key, p) ? 1 : 0);
    if (rank >= 256) break;
}
if (rank < 256) {
    const uint at = j * 256 + rank;
    pick_place[at] = p;
    pick_id[at] = ALL ? p : ids[p];
    pick_z[at] = z[size_t(j) * N + p];
}
