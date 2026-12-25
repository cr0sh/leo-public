
    // Index scores of the rows of several streams against all of their own keys, one dispatch: threadgroup =
    // (stream, chunk of ITERS groups of TT * 32 keys), NSG simdgroups. Each key group is decoded once into threadgroup
    // memory as bf16 (exact: fp4 values at e8m0 scale) and serves every row of the stream; simdgroup g scores rows g,
    // g + NSG, .. of the stream with the row's Q in registers, on the NAX matmul in leo_packed_index_nax_cand's layout
    // (16 heads x 32 keys x 16 dims per step), then the native kernel's rounding points, 8-head trees and cross-tree order
    // (leo_ir_total). Keys past the stream's own N or invisible to the row (key_start + key >= (pos + 1) / RATIO)
    // score -inf, as do the columns between N and the output width MS.
    constexpr int D = 128;
    constexpr int ROW = D / 2 + D / 32;
    constexpr int HT = (HEADS + 15) / 16;
    constexpr int KSTRIDE = D + 4;   // padded key rows, as nax_cand's Q rows
    constexpr int TK = TT * 32;      // keys per group
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const int stream = int(threadgroup_position_in_grid.y);
    const int NSG = int(simdgroups_per_threadgroup);
    const int MS = meta[2], ITERS = meta[3], CHUNK = TK * ITERS;
    const int first_row = meta[LEO_IR_STREAM + 4 * stream], R = meta[LEO_IR_STREAM + 4 * stream + 1];
    const int N = meta[LEO_IR_STREAM + 4 * stream + 2], key_start = meta[LEO_IR_STREAM + 4 * stream + 3];
    const int chunk0 = int(threadgroup_position_in_grid.x) * CHUNK;
    if (chunk0 >= N) {
        // past the stream's keys: -inf up to the output width
        const int cols = min(MS, chunk0 + CHUNK) - chunk0;
        for (int x = int(tid); x < R * cols; x += NSG * 32) {
            scores[ulong(first_row + x / cols) * MS + chunk0 + x % cols] = -INFINITY;
        }
        return;
    }
    const device uchar* keys = leo_ir_keys(stream, k0, k1, k2, k3, k4, k5, k6, k7);
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);

    threadgroup bfloat16_t ks[TK * KSTRIDE];
    threadgroup uint2 pairs[256];
    for (uint x = tid; x < 256; x += NSG * 32) {
        pairs[x] = leo_fp4_pair(x);
    }

    // This lane's left-input elements of its row for every step (leo_ir_load_row), its head weights and visible keys.
    uint4 qa[HT * 8];
    float w[2 * HT];
    int visible = 0;
    if (R <= NSG && int(sg) < R) {
        visible = leo_ir_load_row<HEADS, HT, RATIO>(qa, w, q, weights, meta, first_row + int(sg), fm, fn);
    }

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    const int at = (fm >> 2) * 16 + fn + (fm & 3);

    for (int it = 0; it < ITERS; ++it) {
        const int group = chunk0 + it * TK;
        if (group >= MS) {
            break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Decode the group's keys: item x = key x / 16, code word x % 16 (8 dims, scale group word / 4).
        for (int x = int(tid); x < TK * 16; x += NSG * 32) {
            const int k = x / 16, word = x % 16;
            uint4 v = uint4(0u);
            if (group + k < N) {
                const device uchar* p = keys + ulong(group + k) * ROW;
                const uint code = *(const device uint*)(p + word * 4);
                const uint sb = p[D / 2 + word / 4];
                if (sb - 2 < 251u) {
                    const uint add = (sb - 1) << 7;
                    for (short b = 0; b < 4; ++b) {
                        const uint2 pr = pairs[(code >> (8 * b)) & 255];
                        v[b] = pr.x + (pr.y & (add | (add << 16)));
                    }
                } else {
                    for (short b = 0; b < 4; ++b) {
                        const uint lo = as_type<ushort>(leo_fp4_ldexp((code >> (8 * b)) & 15, sb));
                        const uint hi = as_type<ushort>(leo_fp4_ldexp((code >> (8 * b + 4)) & 15, sb));
                        v[b] = lo | (hi << 16);
                    }
                }
            }
            threadgroup uint2* dst = (threadgroup uint2*)(ks + k * KSTRIDE + word * 8);
            dst[0] = v.xy;
            dst[1] = v.zw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = int(sg); r < R; r += NSG) {
            if (R > NSG) {
                visible = leo_ir_load_row<HEADS, HT, RATIO>(qa, w, q, weights, meta, first_row + r, fm, fn);
            }
            const ulong out = ulong(first_row + r) * MS;
            for (short t = 0; t < TT; ++t) {
                const int base = group + t * 32;
                if (base >= MS) {
                    break;
                }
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
                // B rows r4 = tn * 2 + i: keys tn * 16 + fm + i * 8 of the tile, the same dims as the left input.
                const threadgroup bfloat16_t* kt = ks + (t * 32 + fm) * KSTRIDE + fn * 8;
                for (short s = 0; s < 8; ++s) {
                    for (short r4 = 0; r4 < 4; ++r4) {
                        const short key = (r4 / 2) * 16 + (r4 % 2) * 8;
                        leo_ir_put4(ct_b, (r4 / 2) * 8 + (r4 % 2) * 4,
                                    *(const threadgroup uint2*)(kt + key * KSTRIDE + s * 4));
                    }
                    for (short ht = 0; ht < HT; ++ht) {
                        const uint4 a = qa[ht * 8 + s];
                        leo_ir_put4(ct_a, 0, a.xy);
                        leo_ir_put4(ct_a, 4, a.zw);
                        if (ht == 0) {
                            op.run(ct_a, ct_b, c0);
                        } else {
                            op.run(ct_a, ct_b, c1);
                        }
                    }
                }
                const float total = leo_ir_total<HEADS, HT>(c0, c1, w, fm);
                const int col = base + at;
                if (col < MS) {
                    const bool ok = col < N && col + key_start < visible;
                    scores[out + col] = ok ? float(bfloat16_t(total)) : -INFINITY;
                }
            }
        }
    }
