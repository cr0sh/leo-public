
    threadgroup float red[RH * KS * RT * 64], out[RH * RT * 64];
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_index_in_threadgroup;
    const uint hb = sg / KS, ks = sg % KS;
    const uint tg0 = threadgroup_position_in_grid.x * (RH * 8 * RT);   // first row of the threadgroup
    const uint r0 = tg0 + hb * (8 * RT);                                // first row of this simdgroup's block
    threadgroup float* myred = red + hb * (KS * RT * 64);
    threadgroup float* myout = out + hb * (RT * 64);
// out of the threadgroup's row tg0 + q_ (q_ < RH * 8 RT), vector v_
#define OUT_AT(q_, v_) out[((q_) / (8 * RT)) * (RT * 64) + ((q_) % (8 * RT)) / 8 * 64 + ((q_) % 8) * 8 + (v_)]

    const uint g = r0 / R;
    wide_mma<K, KS, RT, J, NB>(reinterpret_cast<const device uchar*>(w), sc, r0, x + g * K, uint(G * K), lane, ks,
                               myred, myout);
    constexpr int NG = RH * 8 * RT / 32;
    for (uint u = sg; u < uint(NG * NB); u += RH * KS) {
        const uint v = u / NG, q = (u % NG) * 32 + lane;
        const float yv = float(bfloat16_t(OUT_AT(q, v)));
        const float s = act_scale(max(simd_max(abs(yv)), 1e-4f));
        yq[v * (G * R) + tg0 + q] = act_quant_value(yv, s);
    }
