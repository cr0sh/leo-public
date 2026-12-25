
    // v41_decode_o_merge_bq for rows[0] queries (grid.y), its act_quant output written as the operand y [32, NH HD],
    // ys [32, NH HD / 32] of wo_a.
    const uint REQ = threadgroup_position_in_grid.y;
    const device int* meta = meta_all + REQ * 8;
    const size_t nbmax = size_t(meta[7]);
    auto PV = PV_all + size_t(REQ) * size_t(NH) * nbmax * size_t(HD);
    auto DEN = DEN_all + size_t(REQ) * size_t(NH) * nbmax;
    auto BMAX = BMAX_all + size_t(REQ) * size_t(NH) * nbmax;
    auto cosv = cosv_all + REQ * (RD / 2);
    auto sinv = sinv_all + REQ * (RD / 2);

    const uint lane = thread_index_in_simdgroup;
    const uint grp = threadgroup_position_in_grid.x * (TPG / 32) + simdgroup_index_in_threadgroup;
    if (grp * 32 >= uint(NH * HD)) return;
    const int NB = meta[4];
    const uint idx = grp * 32 + lane, head = idx / HD, d = idx % HD;
    float m = -1e30f, den = 0.0f, acc = 0.0f;
    for (int b = 0; b < NB; ++b) {
        const float mb = max(m, BMAX[head * NB + b]);
        const float corr = exp(m - mb);
        den = den * corr + DEN[head * NB + b];
        acc = acc * corr + PV[(size_t(head) * NB + b) * HD + d];
        m = mb;
    }
    den += exp(float(sink[head]) - m);
    float v = float(bfloat16_t(acc / den));                // attention output o (bf16)
    const float partner = simd_shuffle_xor(v, 1u);
    if (d >= uint(HD - RD)) {
        const uint p = (d - (HD - RD)) / 2;
        const float cs = cosv[p], sn = -sinv[p];          // conj(freqs_cis)
        const float a = (lane & 1u) ? partner : v, b = (lane & 1u) ? v : partner;
        v = float(bfloat16_t((lane & 1u) ? a * sn + b * cs : a * cs - b * sn));
    }
    const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
    leo_native::store_operand(y, ys, NH * HD, int(REQ), rows[0], int(idx), lane, act_quant_value(v, s));
