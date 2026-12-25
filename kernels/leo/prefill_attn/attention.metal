
    // leo_prefill_attention: oMLX's omlx_dsv4_sparse_attention_nax with the passes on both sides of it (PROVENANCE.md).
    // q [L, H, D] is not rotated yet: its last RD dims are rotated as they are loaded. The output is rotated back,
    // round-tripped through fp8 per 32 values and written token-major, out [L, H, D].
    // q's other dims are read as they are, subnormals too, which the RoPE pass flushed (PROVENANCE.md, Exactness).
    constexpr int D = 512;
    constexpr int RD = 64;
    typedef vec<T, 4> T4;
    constexpr int BK = 128;
    const int offset = params[0];
    const int W = params[1];
    const int ratio = params[2];
    const int NP = params[3];
    const int NS = params[4];
    const int L = params[5];
    const int K = params[6];
    const int H = params[7];
    const int SLOTS = W + K;
    const float scale = scalep[0];
    const int qi = int(threadgroup_position_in_grid.x);
    const int hh = int(threadgroup_position_in_grid.y);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = sg * 32 + lane;
    const int hg = int(sg) / 4;
    const int j4 = int(sg) % 4;   // QK + softmax: slot quarter; PV: dim quarter
    const int head0 = hh * 32 + hg * 16;

    // Visible rows of this query: local rows j0 .. j0 + n_local - 1 of the
    // KV buffer (row 0 is absolute position base), pooled rows < pvis.
    const int p_abs = offset + qi;
    const int base = offset + L - NS;
    const int j0 = max(base, p_abs - W + 1) - base;
    const int n_local = p_abs - base - j0 + 1;
    const int pvis = min((p_abs + 1) / ratio, NP);

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    // Lanes with fn == 0: one per row (fm) of a fragment after the
    // xor-1 / xor-8 row reductions.
    const bool row_writer = (lane & 9u) == 0u;

    threadgroup int sel[2][BK];
    threadgroup int live[2][BK / 32];
    threadgroup float red_max[2][4][16];
    threadgroup float red_sum[2][4][16];
    // P pieces per (head group, 16-slot step, lane): the 8 values of the
    // lane's fragment slots (rows fm, fm + 8 x slots fn .. fn + 3).
    threadgroup half p_hi[2][BK / 16][32 * 8];

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.template get_left_input_cooperative_tensor<half, T, float>();
    auto pb = pv_op.template get_right_input_cooperative_tensor<half, T, float>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    for (short e = 0; e < 16; ++e) {
        o0[e] = 0.0f;
        o1[e] = 0.0f;
        o2[e] = 0.0f;
        o3[e] = 0.0f;
    }
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    const device T* qr0 = q + (ulong(qi) * H + head0 + fm) * D + fn;
    const device T* qr1 = qr0 + 8 * D;
    // The angles of dims D - RD + fn .. of this query, four values for the pairs of dims at 32 k + fn and + 16.
    const device float* cs = cosv + ulong(qi) * (RD / 2) + fn / 2;
    const device float* sn = sinv + ulong(qi) * (RD / 2) + fn / 2;
    // q's last RD dims, 16 a step, rotated once for all tiles. In variables: an array would live in memory.
    auto rotated = [&](const device T* row, short k) {
        const T4 v = *reinterpret_cast<const device T4*>(row + D - RD + k * 16);
        const float2 c = float2(cs[k * 8], cs[k * 8 + 1]), s = float2(sn[k * 8], sn[k * 8 + 1]);
        return T4(rotate_pairs(float4(v), c, s));
    };
    const T4 qa0 = rotated(qr0, 0), qa1 = rotated(qr0, 1), qa2 = rotated(qr0, 2), qa3 = rotated(qr0, 3);
    const T4 qb0 = rotated(qr1, 0), qb1 = rotated(qr1, 1), qb2 = rotated(qr1, 2), qb3 = rotated(qr1, 3);

    // Slot s of the query: window row s for s < W, then top-k entry s - W.
    auto stage = [&](int t, int b) {
        if (tid < uint(BK)) {
            const int slot = t * BK + int(tid);
            int row = -1;
            if (slot < W) {
                row = slot < n_local ? j0 + slot : -1;
            } else if (slot < SLOTS) {
                const uint idx = topk[ulong(qi) * K + slot - W];
                row = idx < uint(pvis) ? int(idx) : -1;
            }
            sel[b][tid] = row;
            const bool any_live = simd_any(row >= 0);
            if (lane == 0) {
                live[b][sg] = any_live ? 1 : 0;
            }
        }
    };

    const int n_tiles = (SLOTS + BK - 1) / BK;
    stage(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = 0; t < n_tiles; ++t) {
        const int buf = t & 1;
        const int tile_slots = min(BK, SLOTS - t * BK);
        // A tile without a visible slot leaves the running state unchanged
        // (uniform across the threadgroup).
        if ((live[buf][0] | live[buf][1] | live[buf][2] | live[buf][3]) == 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t + 1 < n_tiles) {
                stage(t + 1, buf ^ 1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // ---- S = Q K^T for slot quarter j4 (16 heads x 32 slots).
        auto qa = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
        auto kb = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
        auto sc = qk_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        for (short e = 0; e < 16; ++e) {
            sc[e] = 0.0f;
        }
        if (j4 * 32 < tile_slots) {
            const device T* kr[2][2];
            for (short tn = 0; tn < 2; ++tn) {
                for (short i = 0; i < 2; ++i) {
                    const int k = j4 * 32 + tn * 16 + fm + i * 8;
                    const int row = sel[buf][k];
                    const device T* src = t * BK + k < W ? kv : pooled;
                    kr[tn][i] = src + ulong(max(row, 0)) * D + fn;
                }
            }
            auto keys = [&](short kk) {
                for (short tn = 0; tn < 2; ++tn) {
                    for (short i = 0; i < 2; ++i) {
                        for (short j = 0; j < 4; ++j) {
                            kb[tn * 8 + i * 4 + j] = kr[tn][i][kk + j];
                        }
                    }
                }
            };
            _Pragma("clang loop unroll_count(4)")
            for (short kk = 0; kk < D - RD; kk += 16) {
                for (short j = 0; j < 4; ++j) {
                    qa[j] = qr0[kk + j];
                    qa[4 + j] = qr1[kk + j];
                }
                keys(kk);
                qk_op.run(qa, kb, sc);
            }
            auto last = [&](T4 a, T4 b, short k) {
                for (short j = 0; j < 4; ++j) {
                    qa[j] = a[j];
                    qa[4 + j] = b[j];
                }
                keys(D - RD + k * 16);
                qk_op.run(qa, kb, sc);
            };
            last(qa0, qb0, 0);
            last(qa1, qb1, 1);
            last(qa2, qb2, 2);
            last(qa3, qb3, 3);
        }
        bool ok[2][4];
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                ok[tn][j] = sel[buf][j4 * 32 + tn * 16 + fn + j] >= 0;
            }
        }
        // Partial row max of the raw scores over the quarter (scale > 0 and
        // rounding is monotonic: max(s) * c == max(s * c) bitwise).
        float pmx[2];
        for (short i = 0; i < 2; ++i) {
            float m = -INFINITY;
            for (short tn = 0; tn < 2; ++tn) {
                for (short j = 0; j < 4; ++j) {
                    m = ok[tn][j] ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
                }
            }
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if (row_writer) {
            red_max[hg][j4][fm] = pmx[0];
            red_max[hg][j4][fm + 8] = pmx[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < n_tiles) {
            stage(t + 1, buf ^ 1);
        }

        // ---- Tile row max (the same value in the 4 simdgroups of the group).
        // The tile has a visible slot, so it is finite.
        float factor[2];
        float mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]),
                                max(red_max[hg][2][r], red_max[hg][3][r]));
            mnew[i] = max(m_run[i], m * scale);
            factor[i] = m_run[i] == -INFINITY ? 0.0f : exp(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }
        // ---- P of this quarter, once: exp, fp16, row sums of the unrounded values.
        float rs[2] = {0.0f, 0.0f};
        for (short tn = 0; tn < 2; ++tn) {
            vec<half, 8> h;
            for (short i = 0; i < 2; ++i) {
                for (short j = 0; j < 4; ++j) {
                    const float e = ok[tn][j]
                        ? exp(float(sc[tn * 8 + i * 4 + j]) * scale - mnew[i])
                        : 0.0f;
                    h[i * 4 + j] = half(e);
                    rs[i] += e;
                }
            }
            const int ks = j4 * 2 + tn;
            *(threadgroup vec<half, 8>*)(&p_hi[hg][ks][lane * 8]) = h;
        }
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) {
            red_sum[hg][j4][fm] = rs[0];
            red_sum[hg][j4][fm + 8] = rs[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- O = O * factor + P V for dim quarter j4 over the whole tile.
        // (factor == 1 exactly for every row of the simdgroup: O * 1 == O.)
        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f;
                o1[e] *= f;
                o2[e] *= f;
                o3[e] *= f;
            }
        }
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float tsum = ((red_sum[hg][0][r] + red_sum[hg][1][r]) + red_sum[hg][2][r]) + red_sum[hg][3][r];
            l_run[i] = l_run[i] * factor[i] + tsum;
        }
        const int n_ks = (tile_slots + 15) / 16;
        for (short ks = 0; ks < n_ks; ++ks) {
            const vec<half, 8> h = *(const threadgroup vec<half, 8>*)(&p_hi[hg][ks][lane * 8]);
            for (short e = 0; e < 8; ++e) {
                pa[e] = h[e];
            }
            const int k0 = ks * 16 + fm;
            const int k1 = ks * 16 + fm + 8;
            const device T* v0 = (t * BK + k0 < W ? kv : pooled)
                + ulong(max(sel[buf][k0], 0)) * D + j4 * 128 + fn;
            const device T* v1 = (t * BK + k1 < W ? kv : pooled)
                + ulong(max(sel[buf][k1], 0)) * D + j4 * 128 + fn;
            for (short np = 0; np < 4; ++np) {
                for (short tn = 0; tn < 2; ++tn) {
                    for (short j = 0; j < 4; ++j) {
                        pb[tn * 8 + j] = v0[np * 32 + tn * 16 + j];
                        pb[tn * 8 + 4 + j] = v1[np * 32 + tn * 16 + j];
                    }
                }
                if (np == 0) {
                    pv_op.run(pa, pb, o0);
                } else if (np == 1) {
                    pv_op.run(pa, pb, o1);
                } else if (np == 2) {
                    pv_op.run(pa, pb, o2);
                } else {
                    pv_op.run(pa, pb, o3);
                }
            }
        }
    }

    for (short i = 0; i < 2; ++i) {
        const int head = head0 + fm + i * 8;
        // With no visible slot m_run is -inf: the sink term is +inf and the
        // row is zero, as in the native kernel.
        const float denom = l_run[i] + exp(float(sinks[head]) - m_run[i]);
        const float inv = denom == 0.0f ? 0.0f : 1.0f / denom;
        device T* orow = out + (ulong(qi) * H + head) * D + j4 * 128 + fn;
        // 32 columns, one fp8 group: 8 of its values here, the others on lanes xor 1, 8 and 9.
        auto store = [&](thread const auto& o, short np) {
            const short e = i * 4;
            float4 a = float4(T4(float4(o[e], o[e + 1], o[e + 2], o[e + 3]) * inv));
            float4 b = float4(T4(float4(o[e + 8], o[e + 9], o[e + 10], o[e + 11]) * inv));
            const short p = j4 * 64 + np * 16 - (D - RD) / 2;
            if (p >= 0) {
                a = rotate_pairs(a, float2(cs[p], cs[p + 1]), -float2(sn[p], sn[p + 1]));
                b = rotate_pairs(b, float2(cs[p + 8], cs[p + 9]), -float2(sn[p + 8], sn[p + 9]));
            }
            float amax = largest(a, b);
            amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
            amax = max(max(amax, simd_shuffle_xor(amax, ushort(8))), 1e-4f);
            const float fp8 = fp8_scale(amax), per_fp8 = 1.0f / fp8;
            device T4* y = reinterpret_cast<device T4*>(orow + np * 32);
            y[0] = T4(fp8_round(a, fp8, per_fp8));
            y[4] = T4(fp8_round(b, fp8, per_fp8));
        };
        store(o0, 0);
        store(o1, 1);
        store(o2, 2);
        store(o3, 3);
    }
