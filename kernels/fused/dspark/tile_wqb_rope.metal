
    threadgroup float red[RH * KS * RT * 64], out[RH * RT * 64];
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_index_in_threadgroup;
    const uint hb = sg / KS, ks = sg % KS;
    const uint tg0 = threadgroup_position_in_grid.x * (RH * 8 * RT);   // first row of the threadgroup
    const uint r0 = tg0 + hb * (8 * RT);                                // first row of this simdgroup's block
    threadgroup float* myred = red + hb * (KS * RT * 64);
    threadgroup float* myout = out + hb * (RT * 64);
// out of the threadgroup's row tg0 + q_ (q_ < RH * 8 RT), vector v_
#define OUT_AT(q_, v_) out[((q_) / (8 * RT)) * (RT * 64) + ((q_) % (8 * RT)) / 8 * 64 + ((q_) % 8) * 8 + (v_)]

    wide_mma<K, KS, RT, J, NB>(reinterpret_cast<const device uchar*>(w), sc, r0, x, uint(K), lane, ks, myred, myout);
    for (uint i = tid; i < uint(RH * 4 * RT * NB); i += RH * KS * 32) {
        const uint pr = i % (RH * 4 * RT), b = i / (RH * 4 * RT), q = 2 * pr, v = b;   // RoPE pair (q, q + 1)
        float a = float(bfloat16_t(OUT_AT(q, v))), c = float(bfloat16_t(OUT_AT(q + 1, v)));
        const uint d = (tg0 + q) % HD;
        if (d >= uint(HD - RD)) {
            const uint p = (d - (HD - RD)) / 2;
            const float cs = cosv[b * (RD / 2) + p], sn = sinv[b * (RD / 2) + p];
            const float ra = a * cs - c * sn, rc = a * sn + c * cs;
            a = ra; c = rc;
        }
        y[b * N + tg0 + q] = bfloat16_t(a);
        y[b * N + tg0 + q + 1] = bfloat16_t(c);
    }
