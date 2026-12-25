
    // leo_prefill_turn_project: the end of a half-layer and the start of the next on the four residual streams: the
    // residual update, the next half's input before its norm, and that half's mixing projection of the new streams.
    // In: the ended half's output sum bf16 [1, L, D], the streams h bf16 [1, L, 4, D], that half's mixes post f32
    // [1, L, 4] and comb f32 [1, L, 4, 4]; the next half's input mix pre f32 [1, L, 4] and projection weight fn f32
    // [24, 4 D].
    // Out: the new streams `next`, the mixed input mix bf16 [1, L, D] and the projection mixes f32 [1, L, 24].
    // One threadgroup of four SIMD groups per 8 rows. SIMD group q walks quarter q of the streams' D values, 64 at a
    // time: it updates the streams in whole cache lines, then multiplies them from threadgroup memory.
    // The projection is deepseek_v41_hc_projection_tiled's, whose 16 SIMD groups split a row's 4 D values into 16
    // stripes. Stripe 4 stream + q is this loop on that stream; each keeps its own accumulators and its place in the
    // last sum.
    constexpr int K = 4 * D;
    constexpr int BLOCK = 64;
    static_assert(D % (4 * BLOCK) == 0, "a quarter of D is a whole number of blocks");
    typedef vec<bfloat16_t, 4> four;
    const int lane = int(thread_index_in_simdgroup);
    const int q = int(simdgroup_index_in_threadgroup);
    const int row0 = int(threadgroup_position_in_grid.x) * 8;
    const int rows = sum_shape[1];
    // First every SIMD group's block of new values, [4][stream][8][BLOCK] in bf16; after the walk the stripes' sums,
    // [16][8][24 products, 1 square].
    threadgroup float room[4 * 4 * 8 * BLOCK / 2];
    threadgroup bfloat16_t* fresh = reinterpret_cast<threadgroup bfloat16_t*>(room) + q * 4 * 8 * BLOCK;

    // The update: this lane's 16 values of a block, in one of the 8 rows.
    const int row = row0 + lane / 4, at = lane % 4 * 16;
    const bool valid = row < rows;
    // The product: this lane's two elements of an 8x8 matrix, (fm, fc) and (fm, fc + 1).
    const int qid = lane / 4;
    const int fm = (qid & 4) + (lane / 2) % 4;
    const int fc = (qid & 2) * 2 + (lane % 2) * 2;
    float to[4], from[4], coef[4][4];
    simdgroup_matrix<float, 8, 8> c[4][3];
    float square[4];
    UNROLL for (int j = 0; j < 4; ++j) {
        const int r = min(row, rows - 1);
        to[j] = post[r * 4 + j];
        from[j] = pre[r * 4 + j];
        UNROLL for (int i = 0; i < 4; ++i) coef[i][j] = comb[r * 16 + i * 4 + j];
        square[j] = 0.0f;
        UNROLL for (int g = 0; g < 3; ++g) c[j][g] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (int block = q * (D / 4); block < (q + 1) * (D / 4); block += BLOCK) {
        UNROLL for (int v = 0; v < 16; v += 4) {
            threadgroup four* keep = reinterpret_cast<threadgroup four*>(fresh + lane / 4 * BLOCK + at + v);
            if (!valid) {
                UNROLL for (int j = 0; j < 4; ++j) keep[j * 8 * (BLOCK / 4)] = four(float4(0.0f));
                continue;
            }
            const int d = block + at + v;
            float4 streams[4];
            UNROLL for (int i = 0; i < 4; ++i)
                streams[i] = float4(*(const device four*)(h + (row * 4 + i) * D + d));
            const float4 value = float4(*(const device four*)(sum + row * D + d));
            float4 mixed = float4(0.0f);
            UNROLL for (int j = 0; j < 4; ++j) {
                float4 acc = float4(0.0f);
                UNROLL for (int i = 0; i < 4; ++i) acc = fma(float4(coef[i][j]), streams[i], acc);
                const four out = four(to[j] * value + acc);
                *(device four*)(next + (row * 4 + j) * D + d) = out;
                keep[j * 8 * (BLOCK / 4)] = out;
                mixed = float4(out) * from[j] + mixed;
            }
            *(device four*)(mix + row * D + d) = four(mixed);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int step = 0; step < BLOCK; step += 8) {
            UNROLL for (int j = 0; j < 4; ++j) {
                // B[k][n] = fn[n][k].
                const device float* fb = fn + j * D + block + step + fc * K + fm;
                simdgroup_matrix<float, 8, 8> a, b[3];
                UNROLL for (int g = 0; g < 3; ++g)
                    reinterpret_cast<thread float2&>(b[g].thread_elements()) =
                        float2(fb[g * 8 * K], fb[(g * 8 + 1) * K]);
                const float2 value = float2(*reinterpret_cast<threadgroup vec<bfloat16_t, 2>*>(
                    fresh + (j * 8 + fm) * BLOCK + step + fc));
                square[j] = fma(value.x, value.x, square[j]);
                square[j] = fma(value.y, value.y, square[j]);
                reinterpret_cast<thread float2&>(a.thread_elements()) = value;
                UNROLL for (int g = 0; g < 3; ++g) simdgroup_multiply_accumulate(c[j][g], a, b[g], c[j][g]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL for (int j = 0; j < 4; ++j) {
        const int stripe = 4 * j + q;
        // Lane bits 0 and 3 select the column, so these lanes share row fm.
        float total = square[j];
        total += simd_shuffle_xor(total, 1);
        total += simd_shuffle_xor(total, 8);
        threadgroup float* part = room + stripe * 8 * 25;
        if ((lane & 9) == 0) part[fm * 25 + 24] = total;
        UNROLL for (int g = 0; g < 3; ++g) simdgroup_store(c[j][g], part + g * 8, 25);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int o = int(thread_position_in_threadgroup.x); o < 8 * 24; o += 128) {
        const int m = o / 24, n = o % 24;
        if (row0 + m >= rows) continue;
        float value = 0.0f, total = 0.0f;
        for (int s = 0; s < 16; ++s) {
            const threadgroup float* part = room + (s * 8 + m) * 25;
            value += part[n];
            total += part[24];
        }
        mixes[(row0 + m) * 24 + n] = value * rsqrt(total / float(K) + eps[0]);
    }
