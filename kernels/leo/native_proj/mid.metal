
    // v41_decode_attn_mid_b for rows[0] rows (grid.y), its act_quant output written as the operand y [32, QR],
    // ys [32, QR / 32] of wq_b.
    const uint BROW = threadgroup_position_in_grid.y;
    auto qa = qa_all + size_t(BROW) * size_t(QR);
    auto kv = kv_all + size_t(BROW) * size_t(HD);
    auto cosv = cosv_all + size_t(BROW) * size_t(RD / 2);
    auto sinv = sinv_all + size_t(BROW) * size_t(RD / 2);
    auto qr = qr_all + size_t(BROW) * size_t(QR);
    auto packed = packed_all + size_t(BROW) * size_t(HD + HD / 32);

    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float red[32];
    threadgroup float kvn[HD];
    // ---- q_norm ----
    float sq = 0.0f;
    for (uint d = tid; d < uint(QR); d += 1024) { const float v = float(qa[d]); sq += v * v; }
    sq = simd_sum(sq);
    if (lane == 0) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float t = 0.0f; for (uint s = 0; s < 32; ++s) t += red[s]; red[0] = t; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rq = rsqrt_mean_eps(red[0], float(QR), eps[0]);
    for (uint d = tid; d < uint(QR); d += 1024) {
        const float qb = float(bfloat16_t(float(qnw[d]) * (float(qa[d]) * rq)));
        qr[d] = bfloat16_t(qb);
        const float s = act_scale(max(simd_max(abs(qb)), 1e-4f));
        leo_native::store_operand(y, ys, QR, int(BROW), rows[0], int(d), lane, act_quant_value(qb, s));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // ---- kv_norm ----
    float sk = 0.0f;
    for (uint d = tid; d < uint(HD); d += 1024) { const float v = float(kv[d]); sk += v * v; }
    sk = simd_sum(sk);
    if (lane == 0) red[sg] = sk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float t = 0.0f; for (uint s = 0; s < 32; ++s) t += red[s]; red[0] = t; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rk = rsqrt_mean_eps(red[0], float(HD), eps[0]);
    for (uint d = tid; d < uint(HD); d += 1024) kvn[d] = float(bfloat16_t(float(kvnw[d]) * (float(kv[d]) * rk)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // ---- RoPE on the last RD dims (adjacent pairs as complex numbers), bf16 ----
    if (tid < uint(HD)) {
        float v = kvn[tid];
        if (tid >= uint(HD - RD)) {
            const uint p = (tid - (HD - RD)) / 2;
            const float a = kvn[tid & ~1u], b = kvn[tid | 1u];
            const float cs = cosv[p], sn = sinv[p];
            v = float(bfloat16_t((tid & 1u) ? a * sn + b * cs : a * cs - b * sn));
        }
        // ---- act_quant (32-groups) + packed window row ----
        const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
        const float q = round_e4m3(clamp(v / s, -448.0f, 448.0f));
        packed[tid] = e4m3_code(q);
        if (lane == 0) packed[HD + tid / 32] = uchar(int((as_type<uint>(s) >> 23) & 255u));
    }
