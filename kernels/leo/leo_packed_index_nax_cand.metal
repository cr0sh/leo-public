
    // Index scores of one query row against its gathered candidate keys on the NAX matmul (16 heads x 32 keys x
    // 16 dims per step): threadgroup row = query row, each simdgroup TILES tiles of 32 candidates, Q[query] staged
    // once per threadgroup and reused for every tile. deepseek_v41_packed_index_mma's result: the same dot
    // product (of fp4 values, exact in fp32 and so order-free unless its four scale groups' partial sums span more
    // than fp32's 24 bits; the K order is permuted below), its rounding points, its 8-head pairwise trees and its
    // cross-tree order.
    constexpr int D = 128;
    constexpr int ROW = D / 2 + D / 32;
    constexpr int HT = (HEADS + 15) / 16;   // 16-head tiles (HEADS <= 32)
    constexpr int QSTRIDE = D + 4;          // padded Q rows: a simdgroup's left-input reads span 2 wavefronts
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint query = threadgroup_position_in_grid.y;
    const int N = meta[0], M = meta[1], key_start = meta[3];
    const int visible = (meta[2] + int(query) + 1) / RATIO;
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);

    threadgroup bfloat16_t qs[HT * 16 * QSTRIDE];
    threadgroup uint2 pairs[256];
    const device bfloat16_t* qrow = q + ulong(query) * HEADS * D;
    for (uint x = thread_index_in_threadgroup; x < uint(HT * 16 * D); x += NSG * 32) {
        const uint h = x / D, d = x % D;
        qs[h * QSTRIDE + d] = h < uint(HEADS) ? qrow[x] : bfloat16_t(0.0f);
    }
    for (uint x = thread_index_in_threadgroup; x < 256; x += NSG * 32) {
        pairs[x] = leo_fp4_pair(x);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w[HT][2];
    for (short ht = 0; ht < HT; ++ht) {
        for (short i = 0; i < 2; ++i) {
            const int h = ht * 16 + fm + i * 8;
            w[ht][i] = h < HEADS ? weights[query * HEADS + h] : 0.0f;
        }
    }

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    const device int* cand = candidates + ulong(query) * M;
    const int first = (int(threadgroup_position_in_grid.x) * NSG + int(sg)) * (TILES * 32);
    for (int t = 0; t < TILES; ++t) {
        const int base = first + t * 32;
        if (base >= M) {
            break;
        }
        // This lane's B rows r = tn * 2 + i: keys tn * 16 + fm + i * 8 of the tile, each in its scale group
        // g = fn / 4 (16 code bytes, one scale): K is permuted so that step s holds dims g * 32 + 4 s + j (the Q
        // reads follow).
        uint4 code[4];
        uint scales[4];
        uint mine = 0;
        for (short tn = 0; tn < 2; ++tn) {
            for (short i = 0; i < 2; ++i) {
                const int col = base + tn * 16 + fm + i * 8;
                const int row = col < M ? cand[col] : -1;
                const bool ok = row >= 0 && row < N && row + key_start < visible;
                if (ok && fn == 0) {
                    mine |= 1u << (tn * 16 + fm + i * 8);
                }
                const device uchar* p = keys + ulong(ok ? row : 0) * ROW;
                code[tn * 2 + i] = ok ? uint4(*(const device packed_uint4*)(p + fn * 4)) : uint4(0u);
                // e8m0 127 (scale 1) for an invisible key: its codes are 0
                scales[tn * 2 + i] = ok ? uint(p[D / 2 + fn / 4]) : 127u;
            }
        }
        const uint valid = simd_or(mine);

        auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        auto c0 = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
        auto c1 = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
        for (short e = 0; e < 16; ++e) {
            c0[e] = 0.0f;
            c1[e] = 0.0f;
        }
        // one uniform branch per tile: the bit-built keys unless a scale is outside their range
        bool edge = false;
        for (short r = 0; r < 4; ++r) {
            edge = edge || scales[r] - 2 >= 251u;
        }
        if (simd_any(edge)) {
            leo_nax_cand_dots<false, HT, QSTRIDE>(op, ct_a, ct_b, c0, c1, qs, pairs, code, scales, fm, fn);
        } else {
            leo_nax_cand_dots<true, HT, QSTRIDE>(op, ct_a, ct_b, c0, c1, qs, pairs, code, scales, fm, fn);
        }

        // Per head the rounded term bf16(relu(bf16(dot)) * w); x[slot][k]: slot = tn * 4 + j (column
        // tn * 16 + fn + j), k = ht * 2 + i (head tree 16 ht + 8 i, its head fm).
        float x[8][2 * HT];
        for (short ht = 0; ht < HT; ++ht) {
            for (short i = 0; i < 2; ++i) {
                for (short tn = 0; tn < 2; ++tn) {
                    for (short j = 0; j < 4; ++j) {
                        const short e = tn * 8 + i * 4 + j;
                        const float dot = ht == 0 ? c0[e] : c1[e];
                        x[tn * 4 + j][ht * 2 + i] =
                            float(bfloat16_t(max(float(bfloat16_t(dot)), 0.0f) * w[ht][i]));
                    }
                }
            }
        }
        // The 8-head trees over fm (lane bits 1, 2, 4: xor 2, 4, 16, the native kernel's pairing), reduced and
        // scattered at once: each step keeps the half of the slots whose bit matches this lane's fm bit, so the
        // lane ends with slot fm, all of its trees.
        for (short b = 0; b < 3; ++b) {
            const ushort mask = b == 0 ? 2 : (b == 1 ? 4 : 16);
            const bool hi = (fm >> b) & 1;
            const short n = 4 >> b;   // slot pairs this step
            for (short p = 0; p < n; ++p) {
                for (short k = 0; k < 2 * HT; ++k) {
                    const float lo_v = x[2 * p][k], hi_v = x[2 * p + 1][k];
                    const float keep = hi ? hi_v : lo_v;
                    const float send = hi ? lo_v : hi_v;
                    x[p][k] = keep + simd_shuffle_xor(send, mask);
                }
            }
        }
        // Trees summed as the native kernel does: with the head split (>= 32 heads) the trees 0, 16, .. and
        // 8, 24, .. apart, then the two; else every tree in order.
        float total;
        if (HEADS >= 32) {
            float half0 = 0.0f, half8 = 0.0f;
            for (short ht = 0; ht < HT; ++ht) {
                half0 += x[0][ht * 2];
                half8 += x[0][ht * 2 + 1];
            }
            total = half0 + half8;
        } else {
            total = 0.0f;
            for (short k = 0; k < 2 * HT; ++k) {
                if (k * 8 < HEADS) {
                    total += x[0][k];
                }
            }
        }
        const int at = (fm >> 2) * 16 + fn + (fm & 3);
        if (base + at < M) {
            scores[ulong(query) * M + base + at] =
                (valid >> at) & 1 ? float(bfloat16_t(total)) : -INFINITY;
        }
    }
