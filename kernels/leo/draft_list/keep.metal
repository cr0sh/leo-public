// leo_list_keep: the 16 best positions of each of 64 chunks of the draft rows' logits z f32 [R, N], scored with the mean
// Markov bias of each position, bias f32 [N]. Chunk c holds the positions p with (p / 32) % 64 == c. keys / places u32
// [R, 64 * 16]: a chunk's entries in order; bad u32 [R, 64]: whether a score of the chunk is not finite.
//
// One simdgroup per chunk, a tile of 32 positions per step. Lane l < 16 holds the l-th entry kept so far. Tiles are read
// eight at a time: a step that waited for its own load would cost the load's latency at each of its up to 64 tiles.
const uint lane = thread_index_in_simdgroup;
const uint c = threadgroup_position_in_grid.y, j = threadgroup_position_in_grid.z;
const device float* zr = z + size_t(j) * N;
constexpr uint B = 8;
uint k = 0, kp = NONE, last = 0;
bool off = false;
for (uint t0 = c; t0 * 32 < uint(N); t0 += 64 * B) {
    uint s[B];
    bool some = false;
    for (uint b = 0; b < B; ++b) {
        const uint p = (t0 + 64 * b) * 32 + lane;
        s[b] = 0;
        if (p < uint(N)) {
            const float v = zr[p] + bias[p];
            off = off || nonfinite(v);
            s[b] = key_of(v);
        }
        some = some || s[b] > last;
    }
    if (!simd_any(some)) continue;
    for (uint b = 0; b < B; ++b) {
        const uint base = (t0 + 64 * b) * 32;
        bool in = s[b] > last;
        while (simd_any(in)) {
            // positions only grow, so an equal key never goes before one that is kept
            const uint who = simd_min(in ? lane : 32u);
            const uint nk = simd_shuffle(s[b], ushort(who)), np = base + who;
            const bool behind = before(nk, np, k, kp);
            const uint uk = simd_shuffle_up(k, ushort(1)), up = simd_shuffle_up(kp, ushort(1));
            const uint ub = simd_shuffle_up(behind ? 1u : 0u, ushort(1));
            if (behind) {
                const bool mine = lane == 0 || ub == 0;
                k = mine ? nk : uk;
                kp = mine ? np : up;
            }
            last = simd_shuffle(k, ushort(15));
            in = in && lane != who && s[b] > last;
        }
    }
}
if (lane < 16) {
    const size_t at = (size_t(j) * 64 + c) * 16 + lane;
    keys[at] = k;
    places[at] = kp;
}
const bool any = simd_any(off);
if (lane == 0) bad[j * 64 + c] = any ? 1 : 0;
