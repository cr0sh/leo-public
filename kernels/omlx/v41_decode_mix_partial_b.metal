    const uint BROW = threadgroup_position_in_grid.y;
    auto res = res_all + size_t(BROW) * size_t(HC * DIM);
    auto sub = sub_all + size_t(BROW) * size_t((POST ? DIM : 0));
    auto post = post_all + size_t(BROW) * size_t((POST ? HC : 0));
    auto comb = comb_all + size_t(BROW) * size_t((POST ? HC * HC : 0));
    auto pre_in = pre_in_all + size_t(BROW) * size_t(HC);
    auto partial = partial_all + size_t(BROW) * size_t(NPART * (MIX + 2));
    auto hout = hout_all + size_t(BROW) * size_t((POST ? HC * DIM : 0));
    auto xpre = xpre_all + size_t(BROW) * size_t(DIM);

    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup, tg = threadgroup_position_in_grid.x;
    static_assert(HC == 4, "64 threads = 4 streams x 16 threads");
    const uint i = tid / 16, dl = (tid % 16) * 4, d = tg * 64 + dl, col = i * DIM + d;
    threadgroup float hv[HC][64];
    threadgroup float red[2][MIX + 2];
    float4 v;
    if (POST) {
        // hc_post_value for 4 dims: the product is rounded before the add (no FMA)
        #pragma clang fp contract(off)
        float4 s = 0.0f;
        for (uint j = 0; j < uint(HC); ++j) s += comb[j * HC + i] * float4(*(const device packed_bfloat4*)(res + j * DIM + d));
        const float4 px = post[i] * float4(*(const device packed_bfloat4*)(sub + d));
        const packed_bfloat4 hb = packed_bfloat4(px + s);
        *(device packed_bfloat4*)(hout + col) = hb;
        v = float4(hb);
    } else {
        v = float4(*(const device packed_bfloat4*)(res + col));
    }
    for (uint k = 0; k < 4; ++k) hv[i][dl + k] = v[k];
    float part[MIX];
    for (uint r = 0; r < uint(MIX); ++r) {
        const float4 w = *(const device float4*)(fn + r * HC * DIM + col);
        part[r] = v.x * w.x + v.y * w.y + v.z * w.z + v.w * w.w;
    }
    float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    for (uint r = 0; r < uint(MIX); ++r) part[r] = simd_sum(part[r]);
    sq = simd_sum(sq);
    if (lane == 0) { for (uint r = 0; r < uint(MIX); ++r) red[sg][r] = part[r]; red[sg][MIX] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // hc_pre(h, pre_in) -> bf16 for dim 64 tg + tid
    float y = 0.0f;
    for (uint j = 0; j < uint(HC); ++j) y += pre_in[j] * hv[j][tid];
    const float yb = float(bfloat16_t(y));
    xpre[tg * 64 + tid] = bfloat16_t(yb);
    const float s2 = simd_sum(yb * yb);
    if (lane == 0) red[sg][MIX + 1] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(MIX + 2)) partial[tid * NPART + tg] = red[0][tid] + red[1][tid];
