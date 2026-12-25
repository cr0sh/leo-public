
    // wq_b and RoPE: N rows of the operand x [32, K] times w [NO, K]; every sum rounded to bf16, then the last RD of
    // each head's HD outputs rotated in adjacent pairs in fp32 and rounded to bf16 again (tile_wqb_rope.metal's
    // epilogue). Threadgroup (n, m): outputs 32 n .., rows M m ..
    threadgroup float red[KS * M * leo_native::NT];
    const int ks = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup);
    const int first = int(threadgroup_position_in_grid.x) * leo_native::NT;
    const int row0 = int(threadgroup_position_in_grid.y) * M;
    static_assert(NO % leo_native::NT == 0 && HD % leo_native::NT == 0 && (HD - RD) % 2 == 0, "whole tiles and pairs");
    leo_native::product<K, K, M, KT, KS>(x + row0 * K, xs + row0 * (K / 32), (const device uchar*)w + size_t(first) * K,
                                         s + size_t(first) * (K / 32), ks, red);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int d = (first + lane) % HD;
    const bool odd = (lane & 1) != 0;
    for (int m = ks; m < M && row0 + m < rows[0]; m += KS) {
        const int r = row0 + m;
        float v = float(bfloat16_t(leo_native::total<M, KS>(red, m, lane)));
        const float partner = simd_shuffle_xor(v, 1u);
        if (d >= HD - RD) {
            const int p = (d - (HD - RD)) / 2;
            const float a = odd ? partner : v, c = odd ? v : partner;
            const float cs = cosv[r * (RD / 2) + p], sn = sinv[r * (RD / 2) + p];
            const float ra = a * cs - c * sn, rc = a * sn + c * cs;
            v = odd ? rc : ra;
        }
        y[size_t(r) * NO + first + lane] = bfloat16_t(v);
    }
