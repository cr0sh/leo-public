
    // Index scores of the rows of several streams against their own candidate keys, one dispatch: threadgroup row =
    // query row, which reads its stream's keys (input k<stream>) and position from meta; otherwise
    // leo_packed_index_nax_cand: each simdgroup TILES tiles of 32 candidates on the NAX matmul, Q staged once per
    // threadgroup, the native kernel's rounding points, 8-head trees and cross-tree order (leo_ir_total).
    constexpr int D = 128;
    constexpr int ROW = D / 2 + D / 32;
    constexpr int HT = (HEADS + 15) / 16;
    constexpr int QSTRIDE = D + 4;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint query = threadgroup_position_in_grid.y;
    const int M = meta[2];
    const int stream = meta[LEO_IR_ROW + 2 * query], pos = meta[LEO_IR_ROW + 2 * query + 1];
    const int N = meta[LEO_IR_STREAM + 4 * stream + 2], key_start = meta[LEO_IR_STREAM + 4 * stream + 3];
    const device uchar* keys = leo_ir_keys(stream, k0, k1, k2, k3, k4, k5, k6, k7);
    const int visible = (pos + 1) / RATIO;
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

    float w[2 * HT];
    for (short ht = 0; ht < HT; ++ht) {
        for (short i = 0; i < 2; ++i) {
            const int h = ht * 16 + fm + i * 8;
            w[ht * 2 + i] = h < HEADS ? weights[query * HEADS + h] : 0.0f;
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
        bool edge = false;
        for (short r = 0; r < 4; ++r) {
            edge = edge || scales[r] - 2 >= 251u;
        }
        if (simd_any(edge)) {
            leo_nax_cand_dots<false, HT, QSTRIDE>(op, ct_a, ct_b, c0, c1, qs, pairs, code, scales, fm, fn);
        } else {
            leo_nax_cand_dots<true, HT, QSTRIDE>(op, ct_a, ct_b, c0, c1, qs, pairs, code, scales, fm, fn);
        }
        const float total = leo_ir_total<HEADS, HT>(c0, c1, w, fm);
        const int at = (fm >> 2) * 16 + fn + (fm & 3);
        if (base + at < M) {
            scores[ulong(query) * M + base + at] =
                (valid >> at) & 1 ? float(bfloat16_t(total)) : -INFINITY;
        }
    }
