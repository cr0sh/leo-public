
    // One threadgroup per (8-head group, 32-dim slice, query): the query's 64-key blocks in chunks of CB, each chunk's
    // P.V kept in threadgroup memory and merged in block order, then the attention output's epilogue.
    const uint REQ = threadgroup_position_in_grid.z;
    const device int* meta = meta_all + REQ * 8;
    const size_t cmax = size_t(meta[6]), nbmax = size_t(meta[7]);
    auto window = window_all + size_t(REQ) * size_t(WSTRIDE);
    auto pooled = pooled_all + size_t(meta[5]) * size_t(D / 2 + D / 16);
    auto wi = wi_all + size_t(REQ) * size_t(WIS);
    auto ci = ci_all + size_t(REQ) * cmax;
    auto S = S_all + size_t(REQ) * size_t(H) * nbmax * 64;
    auto BMAX = BMAX_all + size_t(REQ) * size_t(H) * nbmax;
    auto cosv = cosv_all + REQ * (RD / 2);
    auto sinv = sinv_all + REQ * (RD / 2);
    auto oq = oq_all + size_t(REQ) * size_t(H * D);

    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint hg = threadgroup_position_in_grid.x, ds = threadgroup_position_in_grid.y;
    const int W = meta[0], C = meta[1], NW = meta[2], NC = meta[3], NB = meta[4];
    const int count = W + C;
    const uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint fn = (((lane >> 2) & 2) << 1) + ((lane & 1) << 1);
    static_assert(CB >= 4, "the merge runs on 256 threads");
    static_assert(CB * (64 * (4 + 1) + 8 * (4 + 4 + 64 * 2 + 32 * 4)) <= 32768, "threadgroup memory");
    threadgroup int rowidx[CB * 64];
    threadgroup uchar iscomp[CB * 64];
    threadgroup float mbs[CB * 8];             // M_b of (block, head)
    threadgroup float dens[CB * 8];            // sum(p) of (block, head)
    threadgroup bfloat16_t prob[CB * 8 * 64];  // bf16(p) of (block, head, key)
    threadgroup float pvs[CB * 8 * 32];        // bf16(p) @ V of (block, head, dim of this slice)
    const uint hh = tid / 32, dl = tid % 32;   // merge: thread tid < 256 owns (head hg*8+hh, dim ds*32+dl)
    float pm = -1e30f;                         // prefix max carried across chunks (sg 0, lane < 8)
    float m = -1e30f, den = 0.0f, acc = 0.0f;
    for (int b0 = 0; b0 < NB; b0 += CB) {
        {   // thread tid decodes the index of key tid % 64 of chunk block tid / 64
            const int j = b0 * 64 + int(tid);
            const bool compressed = j >= W;
            const int row = j >= count ? -1 : compressed ? ci[j - W] : wi[j];
            const bool ok = row >= 0 && row < (compressed ? NC : NW);
            rowidx[tid] = ok ? row : -1;
            iscomp[tid] = compressed ? 1 : 0;
        }
        if (sg == 0 && lane < 8) {   // M_b: prefix max of block maxima from -1e30 (exact)
            for (int cb = 0; cb < CB && b0 + cb < NB; ++cb) {
                pm = max(pm, BMAX[(hg * 8 + lane) * NB + b0 + cb]);
                mbs[cb * 8 + lane] = pm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pr = sg; pr < CB * 8; pr += CB * 2) {   // (block, head): p, sum(p) unrounded, bf16(p)
            const uint cb = pr / 8, h8 = pr % 8;
            const int b = b0 + int(cb);
            if (b >= NB) continue;
            const uint head = hg * 8 + h8;
            float psum = 0.0f;
            for (uint t = lane; t < 64; t += 32) {
                const float p = rowidx[cb * 64 + t] >= 0 ? exp(S[size_t(head) * (NB * 64) + b * 64 + t] - mbs[pr]) : 0.0f;
                psum += p;
                prob[pr * 64 + t] = bfloat16_t(p);
            }
            psum = simd_sum(psum);
            if (lane == 0) dens[pr] = psum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {   // P.V of attn_pv_bq's simdgroup ds * 2 + hs (dims [16 (ds * 2 + hs), +16)) for chunk block sg / 2
            const uint cb = sg / 2, hs = sg % 2;
            if (b0 + int(cb) < NB) {
                constexpr int TILES = D / 256;
                simdgroup_matrix<float, 8, 8> pv[TILES], a, bm;
                for (int v = 0; v < TILES; ++v) { pv[v].thread_elements()[0] = 0.0f; pv[v].thread_elements()[1] = 0.0f; }
                const int dd = int(hs) * (D / 32) + int(fn / 2) * 2 * TILES;   // within this slice
                const int d0 = int(ds) * 2 * (D / 32) + dd;
                for (uint tile = 0; tile < 8; ++tile) {
                    a.thread_elements()[0] = float(prob[(cb * 8 + fm) * 64 + tile * 8 + fn]);
                    a.thread_elements()[1] = float(prob[(cb * 8 + fm) * 64 + tile * 8 + fn + 1]);
                    const int r = rowidx[cb * 64 + tile * 8 + fm];
                    float vv[2 * TILES];
                    if (r >= 0) read_kv_run<2 * TILES>(window, pooled, r, d0, D, iscomp[cb * 64 + tile * 8 + fm], vv);
                    else for (int j = 0; j < 2 * TILES; ++j) vv[j] = 0.0f;
                    for (int v = 0; v < TILES; ++v) {
                        bm.thread_elements()[0] = vv[2 * v];
                        bm.thread_elements()[1] = vv[2 * v + 1];
                        simdgroup_multiply_accumulate(pv[v], a, bm, pv[v]);
                    }
                }
                for (int v = 0; v < TILES; ++v) {
                    pvs[(cb * 8 + fm) * 32 + dd + 2 * v] = pv[v].thread_elements()[0];
                    pvs[(cb * 8 + fm) * 32 + dd + 2 * v + 1] = pv[v].thread_elements()[1];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256) {   // o_merge_bq's sequential merge over this chunk's blocks
            for (int cb = 0; cb < CB && b0 + cb < NB; ++cb) {
                const float mb = mbs[cb * 8 + hh];   // = max(m, BMAX[head * NB + b])
                const float corr = exp(m - mb);
                den = den * corr + dens[cb * 8 + hh];
                acc = acc * corr + pvs[(cb * 8 + hh) * 32 + dl];
                m = mb;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid >= 256) return;
    const uint head = hg * 8 + hh, d = ds * 32 + dl, idx = head * D + d;
    den += exp(float(sink[head]) - m);
    float v = float(bfloat16_t(acc / den));                // attention output o (bf16)
    const float partner = simd_shuffle_xor(v, 1u);
    if (d >= uint(D - RD)) {
        const uint p = (d - (D - RD)) / 2;
        const float cs = cosv[p], sn = -sinv[p];          // conj(freqs_cis)
        const float a = (lane & 1u) ? partner : v, b = (lane & 1u) ? v : partner;
        v = float(bfloat16_t((lane & 1u) ? a * sn + b * cs : a * cs - b * sn));
    }
    const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
    oq[idx] = act_quant_value(v, s);
