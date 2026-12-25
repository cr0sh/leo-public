
    // The index scores of S rows (H heads of 128 values, weights w) against P keys, as omlx_glm_dsa_indexer_scores_nax
    // computes them, stored as bf16. q8 and k8 are q and k in int8 with the scales qs and ks, 0 for a vector that does
    // not fit (PROVENANCE.md). A simdgroup scores 32 rows x 32 keys, four simdgroups are a threadgroup.
    constexpr int D = 128;
    const int S = params[0], P = params[1], before = params[2], ratio = params[3], H = params[4];
    const int sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const int sm = int(threadgroup_position_in_grid.y) * 64 + sg / 2 * 32;
    const int sn = int(threadgroup_position_in_grid.x) * 64 + sg % 2 * 32;

    // This lane's fragments: element e = tn * 8 + i * 4 + j of half t is row sm + t * 16 + fm + i * 8, key col[tn] + j.
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const int col[2] = {sn + fn, sn + 16 + fn};

    // Every score of the block is masked when its first key is not yet complete for the block's last query row.
    const int s_last = min(sm + 31, S - 1);
    const bool live = sm < S && sn < P && (sn + 1) * ratio - 1 <= before + s_last;

    float acc[2][16];
    for (short e = 0; e < 16; ++e) {
        acc[0][e] = 0.0f;
        acc[1][e] = 0.0f;
    }

    if (live) {
        int row[2][2];
        uint q_at[2][2], k_at[2][2];
        for (short t = 0; t < 2; ++t) {
            for (short i = 0; i < 2; ++i) {
                row[t][i] = min(sm + t * 16 + fm + i * 8, S - 1) * H;
                q_at[t][i] = uint(row[t][i]) * D + fn;
                k_at[t][i] = uint(min(sn + t * 16 + fm + i * 8, P - 1)) * D + fn;
            }
        }
        float k_scale[2][4];
        bool fits = true;
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                k_scale[tn][j] = ks[min(col[tn] + j, P - 1)];
                fits &= k_scale[tn][j] != 0.0f;
            }
        }
        const bool keys_in = simd_all(fits);

        for (int h = 0; h < H; ++h) {
            float q_scale[2][2];
            bool fits = true;
            for (short t = 0; t < 2; ++t) {
                for (short i = 0; i < 2; ++i) {
                    q_scale[t][i] = qs[row[t][i] + h];
                    fits &= q_scale[t][i] != 0.0f;
                }
            }
            float dot[2][16];
            // The same for the whole simdgroup, as the tensor unit needs it.
            if (keys_in && simd_all(fits)) {
                int sum[2][16];
                index_dots((const device int8_t*)q8, q_at, (const device int8_t*)k8, k_at, h * D, sum);
                for (short tn = 0; tn < 2; ++tn) {
                    for (short j = 0; j < 4; ++j) {
                        for (short t = 0; t < 2; ++t) {
                            for (short i = 0; i < 2; ++i) {
                                const short e = tn * 8 + i * 4 + j;
                                dot[t][e] = float(sum[t][e]) * (k_scale[tn][j] * q_scale[t][i]);
                            }
                        }
                    }
                }
            } else {
                index_dots(q, q_at, k, k_at, h * D, dot);
            }
            // relu * head weight in fp32, heads accumulated in order.
            for (short t = 0; t < 2; ++t) {
                for (short i = 0; i < 2; ++i) {
                    const float weight = w[row[t][i] + h];
                    for (short tn = 0; tn < 2; ++tn) {
                        for (short j = 0; j < 4; ++j) {
                            const short e = tn * 8 + i * 4 + j;
                            acc[t][e] += float(bfloat(max(float(bfloat(dot[t][e])), 0.0f) * weight));
                        }
                    }
                }
            }
        }
    }

    for (short t = 0; t < 2; ++t) {
        for (short e = 0; e < 16; ++e) {
            const int s = sm + t * 16 + fm + ((e >> 2) & 1) * 8, p = col[e >> 3] + (e & 3);
            if (s < S && p < P) {
                out[ulong(s) * P + p] = (p + 1) * ratio - 1 <= before + s ? bfloat(acc[t][e]) : bfloat(-INFINITY);
            }
        }
    }
