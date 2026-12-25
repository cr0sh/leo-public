// leo_list_draw: the drafts of R rows, one after the other. Row j's entries are its 256 picks and the 64 likeliest
// successors of the token before it (the anchor, then draft j - 1) that the head scored and the picks lack. Their logits
// get the exact Markov bias; from them the row's top log-probability lp f32 [R], its sampling distribution (temperature,
// top_p) q f32 [R, V], which the call fills with zeros, and the draft x u32 [R] at the uniform u[j].
//
// place u32 [V]: an id's position in z, NONE for an id outside the list; with ALL positions are ids. A row with a value
// that is not finite gives x 0, lp NaN and q NaN everywhere, so that the accept rule refuses it.
//
// One threadgroup of 1,024 threads: threads i, i + 320 and i + 640 work for entry i, two neighbours on its Markov product,
// 16 on each successor's search. Sums run over the simdgroups in their order.
const uint lid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
constexpr uint NE = 320, SGS = 32, ESG = NE / 32, SHARE = 16, TEAM = 3;
threadgroup uint tp[NE];         // position
threadgroup uint ti[NE];         // id
threadgroup float tl[NE];        // logit
threadgroup float te[NE];        // weight
threadgroup float ta[TEAM * NE]; // parts of the weight before an entry
threadgroup float fa[SGS];
threadgroup float fb[SGS];
threadgroup uint ua[SGS];
threadgroup uint ub[SGS];
const bool entry = lid < NE;
uint t = anchor[0];
for (uint j = 0; j < uint(R); ++j) {
    // 1. the entries
    if (lid < 256) {
        tp[lid] = pick_place[j * 256 + lid];
        ti[lid] = pick_id[j * 256 + lid];
        tl[lid] = pick_z[j * 256 + lid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint s = lid / SHARE, part = lid % SHARE;
        const uint id = succ[size_t(t) * 64 + s];
        const uint p = ALL ? id : place[id];
        uint dup = 0;
        for (uint k = part; k < 256; k += SHARE) dup |= tp[k] == p ? 1u : 0u;
        for (uint h = SHARE / 2; h > 0; h /= 2) dup |= simd_shuffle_xor(dup, ushort(h));
        if (part == 0) {
            const bool ok = p != NONE && dup == 0;
            tp[256 + s] = ok ? p : NONE;
            ti[256 + s] = ok ? id : 0;
            tl[256 + s] = ok ? z[size_t(j) * N + p] : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 2. their logits: leo_draft_markov's lanes 0 to 3 and 8 to 11 on one thread, 4 to 7 and 12 to 15 beside it
    {
        const uint i = lid / 2, side = lid % 2;
        if (i < NE) {
            const device bfloat16_t* er = e + size_t(t) * W;
            const device bfloat16_t* wr = w + size_t(ti[i]) * W;
            float4 s[2] = {float4(0), float4(0)};
            for (uint k = 0; k < uint(W); k += 64) {
                for (uint l = 0; l < 8; ++l) {
                    const uint at = k + (l + (l & 4u) + side * 4) * 4;
                    const float4 a = float4(wr[at], wr[at + 1], wr[at + 2], wr[at + 3]);
                    const float4 b = float4(er[at], er[at + 1], er[at + 2], er[at + 3]);
                    s[l / 4][l % 4] += dot(a, b);
                }
            }
            const float4 mine = s[0] + s[1];
            const float4 other = simd_shuffle_xor(mine, ushort(1));
            if (side == 0) {
                const float4 c = mine + other;
                const float2 d = c.xy + c.zw;
                tl[i] = tl[i] + (d.x + d.y);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 3. the top log-probability
    const uint p = entry ? tp[lid] : NONE;
    const bool valid = p != NONE;
    const float lv = valid ? tl[lid] : -3.0e38f;
    const uint wrong = (lid < 64 && bad[j * 64 + lid] != 0) || (valid && nonfinite(lv)) ? 1 : 0;
    const float gm = simd_max(lv);
    const uint gw = simd_or(wrong);
    if (lane == 0) {
        fa[sg] = gm;
        ua[sg] = gw;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = fa[0];
    uint off = ua[0];
    for (uint i = 1; i < ESG; ++i) {
        m = max(m, fa[i]);
        off |= ua[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (off != 0) {
        for (uint v = lid; v < uint(V); v += 1024) q[size_t(j) * V + v] = NAN;
        if (lid == 0) {
            x[j] = 0;
            lp[j] = NAN;
        }
        t = 0;
        continue;
    }
    const float wv = valid ? metal::precise::exp(lv - m) : 0.0f;
    const float ev = params[0] == 1.0f || !valid ? wv : metal::precise::exp(metal::precise::divide(lv - m, params[0]));
    if (entry) te[lid] = ev;
    const float sw = simd_sum(wv), se = simd_sum(ev);
    if (lane == 0) {
        fa[sg] = sw;
        fb[sg] = se;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0, mass = 0;
    for (uint i = 0; i < ESG; ++i) {
        total += fa[i];
        mass += fb[i];
    }
    if (lid == 0) lp[j] = -metal::precise::log(total);
    // 4. the nucleus: an entry stays while the weight before it, by (weight descending, position), is below top_p of all
    const uint own = lid % NE, team = lid / NE;
    if (team < TEAM) {
        const float eo = te[own];
        const uint po = tp[own];
        float some = 0;
        for (uint i = team; i < NE; i += TEAM) {
            const float o = te[i];
            some += o > eo || (o == eo && tp[i] < po) ? o : 0.0f;
        }
        ta[lid] = some;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool kept = false;
    if (valid) {
        float ahead = 0;
        for (uint i = 0; i < TEAM; ++i) ahead += ta[i * NE + lid];
        kept = ev > 0.0f && (params[1] >= 1.0f || ahead < params[1] * mass);
    }
    const float gk = simd_sum(kept ? ev : 0.0f);
    if (lane == 0) fa[sg] = gk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float keep = 0;
    for (uint i = 0; i < ESG; ++i) keep += fa[i];
    // 5. the draw, in entry order: the first entry whose running sum passes u, else the last one with a chance
    const float qv = kept ? metal::precise::divide(ev, keep) : 0.0f;
    const float run = simd_prefix_inclusive_sum(qv);
    const float gq = simd_shuffle(run, ushort(31));
    if (lane == 0) fb[sg] = gq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float base = 0, all = 0;
    for (uint i = 0; i < ESG; ++i) {
        base += i < sg ? fb[i] : 0.0f;
        all += fb[i];
    }
    const bool on = qv > 0.0f;
    const uint hit = simd_min(on && base + run > u[j] * all ? lid : NONE);
    const uint end = simd_max(on ? lid + 1 : 0u);
    if (lane == 0) {
        ua[sg] = hit;
        ub[sg] = end;
    }
    if (kept) q[size_t(j) * V + ti[lid]] = qv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at = ua[0], tail = ub[0];
    for (uint i = 1; i < ESG; ++i) {
        at = min(at, ua[i]);
        tail = max(tail, ub[i]);
    }
    t = ti[at == NONE ? tail - 1 : at];
    if (lid == 0) x[j] = t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
