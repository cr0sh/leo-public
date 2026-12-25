// leo_route_select: each row's K best experts and their route weights from the router's logits, in place of a full
// sort of the row (Leo's own kernel).
//
// raw f32 [1, L, E], bias and bias_vl f32 [E], mask bool [1, L, 1] (read only with IMAGE: the rows that select by
// bias_vl), scale f32 [1] -> idx u32 [1, L, K], weights f32 [1, L, K]. The experts are the first K of a stable
// argsort of -(score + bias); the weights are their unbiased scores over their serial sum + 1e-20, times scale.
//
// One threadgroup of four simdgroups per row, grid 128 L. Each simdgroup picks the K best of its share, then each of
// the 4 K candidates counts the better ones: its rank.
const uint row = threadgroup_position_in_grid.x;
const uint lid = thread_position_in_threadgroup.x;
constexpr uint PER = (uint(E) + 127) / 128;
constexpr uint CANDS = 4 * uint(K);
threadgroup route_cand cand[CANDS];
threadgroup float top[K];

const bool vl = IMAGE && mask[IMAGE ? row : 0];
float score[PER];
uint key[PER];
for (uint j = 0; j < PER; ++j) {
    const uint e = lid * PER + j;
    score[j] = 0.0f;
    key[j] = 0u;
    if (e < uint(E)) {
        score[j] = route_score(raw[size_t(row) * E + e]);
        key[j] = route_key(score[j] + (vl ? bias_vl[e] : bias[e]));
    }
}
for (uint k = 0; k < uint(K); ++k) {
    uint b = 0;
    for (uint j = 1; j < PER; ++j) {
        b = key[j] > key[b] ? j : b;
    }
    const uint best = simd_max(key[b]);
    const uint mine = key[b] == best ? lid * PER + b : ~0u;
    if (mine == simd_min(mine)) {
        cand[simdgroup_index_in_threadgroup * K + k] = route_cand{best, mine, score[b]};
        key[b] = 0u;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lid < CANDS) {
    const route_cand c = cand[lid];
    uint rank = 0;
    for (uint j = 0; j < CANDS; ++j) {
        const uint ok = cand[j].key, oi = cand[j].id;
        rank += uint(ok > c.key || (ok == c.key && oi < c.id));
    }
    if (rank < uint(K)) {
        idx[size_t(row) * K + rank] = c.id;
        top[rank] = c.score;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lid < uint(K)) {
    float total = 0.0f;
    for (uint k = 0; k < uint(K); ++k) {
        total = top[k] + total;
    }
    total = total + 1e-20f;
    const float w = top[lid] / total;
    weights[size_t(row) * K + lid] = w * scale[0];
}
