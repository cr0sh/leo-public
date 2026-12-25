
    threadgroup float red[RH * KS * RT * 64], out[RH * RT * 64];
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_index_in_threadgroup;
    const uint hb = sg / KS, ks = sg % KS;
    const uint tg0 = threadgroup_position_in_grid.x * (RH * 8 * RT);   // first row of the threadgroup
    const uint r0 = tg0 + hb * (8 * RT);                                // first row of this simdgroup's block
    threadgroup float* myred = red + hb * (KS * RT * 64);
    threadgroup float* myout = out + hb * (RT * 64);
// out of the threadgroup's row tg0 + q_ (q_ < RH * 8 RT), vector v_
#define OUT_AT(q_, v_) out[((q_) / (8 * RT)) * (RT * 64) + ((q_) % (8 * RT)) / 8 * 64 + ((q_) % 8) * 8 + (v_)]

    const bool in_b = r0 >= uint(NA);                    // uniform per simdgroup (NA % (8 RT) == 0)
    const device uchar* w = reinterpret_cast<const device uchar*>(in_b ? wb : wa);
    wide_mma<K, KS, RT, J, NB>(w, in_b ? sb : sa, in_b ? r0 - NA : r0, x, uint(K), lane, ks, myred, myout);
    for (uint i = tid; i < uint(RH * 8 * RT * NB); i += RH * KS * 32) {
        const uint q = i % (RH * 8 * RT), v = i / (RH * 8 * RT), row = tg0 + q;
        const float val = OUT_AT(q, v);
        if (row >= uint(NA)) yb[v * NB_ROWS + row - NA] = bfloat16_t(val);
        else ya[v * NA + row] = bfloat16_t(val);
    }
