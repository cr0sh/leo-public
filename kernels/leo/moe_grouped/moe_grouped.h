// Expert-grouped routed MoE helpers (appended to the census header of moe_up_nb, which supplies
// fp4_decode8, e8m0, act_scale, act_quant_value, topk_select, fp8_mma8 / fp8_mma16 and the S1/S3
// format macros).
//
// fp4_decode8 with fewer integer operations: the same fp16 bit patterns (so the same values), each half's
// magnitude and sign bits shifted straight from p into place instead of shifting p down first.
inline void fp4_decode8_grouped(uint p, thread float* v) {
    for (int j = 0; j < 4; ++j) {
        const uint m = j < 3 ? p << (9 - 4 * j) : p >> 3, sg = p << (12 - 4 * j);
        const float2 f = float2(as_type<half2>((m & 0x0E000E00u) | (sg & 0x80008000u)));
        v[j] = f.x; v[j + 4] = f.y;
    }
}
//
// fp4_rows for M matrices (w[m], s[m]) and NV activation vectors (x + xo[v]) sharing each weight decode
// and each step's x loads: per (matrix, row, vector) the arithmetic is fp4_rows' (same lane split, same
// in-step order q then j, same group scaling, the steps in order), so each result is bitwise the
// single-vector fp4_rows result. acc[(m * ROWS + r) * NV + v]. The steps are counted at compile time
// (the last one partial when 256 * NW does not divide K: lanes past K skip it, as fp4_rows' loop does).
template <int K, int ROWS, int NV, int M, typename W, typename S>
inline void fp4_rows_mnv(thread const W* w, thread const S* s, uint row0, const device float* x,
                         thread const uint* xo, uint lane, thread float* acc) {
    constexpr int NW = (K % 512 == 0) ? 2 : 1, STEP = 256 * NW, NS = (K + STEP - 1) / STEP;
    static_assert(K % 32 == 0, "K must be a multiple of the 32-wide scale groups");
    for (int i = 0; i < M * ROWS * NV; ++i) acc[i] = 0.0f;
    for (int st = 0; st < NS; ++st) {
        const uint k = lane * 8 * NW + uint(st) * STEP;
        if (K % STEP != 0 && k >= uint(K)) break;
        float xv[NV][8 * NW];
        for (int v = 0; v < NV; ++v)
            for (int i = 0; i < 8 * NW; ++i) xv[v][i] = x[xo[v] + k + i];
        for (int m = 0; m < M; ++m)
            for (int r = 0; r < ROWS; ++r) {
                const auto wr = w[m] + size_t(row0 + r) * (K / 8) + k / 8;
                float a[NV];
                for (int v = 0; v < NV; ++v) a[v] = 0.0f;
                for (int q = 0; q < NW; ++q) {
                    float wv[8];
                    fp4_decode8_grouped(wr[q], wv);
                    for (int v = 0; v < NV; ++v)
                        for (int j = 0; j < 8; ++j) a[v] += wv[j] * xv[v][8 * q + j];
                }
                const float sc = e8m0(s[m][size_t(row0 + r) * (K / 32) + k / 32]);
                for (int v = 0; v < NV; ++v) acc[(m * ROWS + r) * NV + v] += (a[v] * 16384.0f) * sc;
            }
    }
    for (int i = 0; i < M * ROWS * NV; ++i) acc[i] = simd_sum(acc[i]);
}
// One work item of the grouped up kernel, NV routes rr[0..NV) of one expert on inter rows rb * 32 .. + 31
// (simdgroup sg of 32 / R: rows row0 = rb * 32 + sg * R ..): w1 and w3 against each route's xq row in one
// pass, moe_up_nb's SwiGLU, routing weight and bf16 rounding (through hblock[v][sg * R + lane]), then
// act_quant over the 32 rows, written to hq. Every thread of the threadgroup must call it (a barrier).
template <int DIM, int INTER, int TOPK, int NV, int R, typename W, typename S, typename RW>
inline void grouped_up_item(W w1, S s1, W w3, S s3, uint rb, const device float* xq, thread const int* rr,
                            RW rw, float lim, uint lane, uint sg, threadgroup float (*hblock)[32],
                            device float* hq) {
    constexpr int NSG = 32 / R;
    const uint row0 = rb * 32 + sg * R;
    uint xo[NV];
    for (int v = 0; v < NV; ++v) xo[v] = uint(rr[v] / TOPK) * uint(DIM);
    float gu[2 * R * NV];
    const W w[2] = {w1, w3};
    const S s[2] = {s1, s3};
    fp4_rows_mnv<DIM, R, NV, 2>(w, s, row0, xq, xo, lane, gu);
    thread const float* g4 = gu;
    thread const float* u4 = gu + R * NV;
    if (lane < uint(R))
        for (int v = 0; v < NV; ++v) {
            const float rwv = rw[rr[v]];
            float gate = float(bfloat16_t(g4[lane * NV + v])), up = float(bfloat16_t(u4[lane * NV + v]));
            if (lim > 0.0f) { up = clamp(up, -lim, lim); gate = min(gate, lim); }
            float h = gate / (1.0f + metal::precise::exp(-gate)) * up;
            h = rwv * h;
            hblock[v][sg * R + lane] = float(bfloat16_t(h));
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int v = int(sg); v < NV; v += NSG) {
        const float y = hblock[v][lane];
        hq[size_t(rr[v]) * INTER + rb * 32 + lane] =
            act_quant_value(y, act_scale(max(simd_max(abs(y)), 1e-4f)));
    }
}
// One work item of the grouped down kernel, NV routes rr[0..NV) of one expert: ROWS rows row0.. of w2
// against each route's hq row, rounded to bf16 as moe_down_routed_nb does before its slot sum.
template <int DIM, int INTER, int ROWS, int NV, typename W, typename S>
inline void grouped_down_item(W w2, S s2, uint row0, const device float* hq, thread const int* rr, uint lane,
                              device float* y) {
    uint xo[NV];
    for (int v = 0; v < NV; ++v) xo[v] = uint(rr[v]) * uint(INTER);
    float acc[ROWS * NV];
    fp4_rows_mnv<INTER, ROWS, NV, 1>(&w2, &s2, row0, hq, xo, lane, acc);
    if (lane < uint(ROWS))
        for (int v = 0; v < NV; ++v) y[size_t(rr[v]) * DIM + row0 + lane] = float(bfloat16_t(acc[lane * NV + v]));
}
// The shared expert's down for NBC <= 16 rows (hqs rows c0 .. c0 + NBC - 1) on dim rows r0 .. r0 + 7, as
// moe_down_shared_nb_mma on a call of NBC rows (its tiles give a row the same value at any NBC), written
// unrounded to sd. Both simdgroups of the threadgroup must call it.
template <int DIM, int INTER, int NBC, typename W, typename S, typename B>
inline void shared_down_chunk(W sw2, S ss2, B sb2, const device float* hqs, uint c0, uint r0, uint lane, uint sg,
                              uint tid, threadgroup float* red, threadgroup float (*tile)[64], device float* sd) {
    constexpr int CT = (NBC + 7) / 8, NB0 = NBC < 8 ? NBC : 8, NB16 = NBC > 8 ? NBC : 9;
    static_assert(NBC >= 1 && NBC <= 16, "the shared tiles take 1 to 16 rows");
    const device float* x = hqs + size_t(c0) * INTER;
    if (CT > 1) S2_MMA16(INTER, 2, NB16, sw2, ss2, sb2, r0, x, uint(INTER), lane, sg, red, tile[0], tile[CT - 1]);
    else S2_MMA8(INTER, 2, NB0, sw2, ss2, sb2, r0, x, uint(INTER), lane, sg, red, tile[0]);
    for (uint i = tid; i < uint(8 * NBC); i += 64) {
        const uint r = i % 8, b = i / 8;
        sd[(c0 + b) * DIM + r0 + r] = tile[b / 8][r * 8 + b % 8];
    }
}
// The shared expert's up for NBC <= 16 rows (xq rows c0 .. c0 + NBC - 1) on inter rows rb * 32 .. + 31:
// moe_up_nb_mma's shared column (4 row tiles x 2 K-halves on the 8 simdgroups, one column tile per
// 8 rows, the same SwiGLU, bf16 roundings and act_quant), written to hqs rows c0 ... fp8_mma8 /
// fp8_mma16 give a row the same value at any NBC, so each row gets moe_up_nb_mma's bits whatever
// chunk it falls in. Every thread of the threadgroup must call it (barriers).
template <int DIM, int INTER, int NBC, typename W, typename S, typename B>
inline void shared_up_chunk(W sw1, S ss1, B sb1, W sw3, S ss3, B sb3, const device float* xq, uint c0, float lim,
                            uint rb, uint lane, uint sg, uint tid, threadgroup float (*red)[2 * 2 * 64],
                            threadgroup float (*tg_g)[4][64], threadgroup float (*tg_u)[4][64],
                            threadgroup float (*hblock)[32], device float* hqs) {
    constexpr int CT = (NBC + 7) / 8, NB0 = NBC < 8 ? NBC : 8, NB16 = NBC > 8 ? NBC : 9;
    static_assert(NBC >= 1 && NBC <= 16, "the shared tiles take 1 to 16 rows");
    const uint t = sg / 2, ks = sg % 2, r0 = rb * 32 + t * 8;
    const device float* x = xq + size_t(c0) * DIM;
    if (CT > 1) {
        S1_MMA16(DIM, 2, NB16, sw1, ss1, sb1, r0, x, uint(DIM), lane, ks, red[t], tg_g[0][t], tg_g[CT - 1][t]);
        S3_MMA16(DIM, 2, NB16, sw3, ss3, sb3, r0, x, uint(DIM), lane, ks, red[t], tg_u[0][t], tg_u[CT - 1][t]);
    } else {
        S1_MMA8(DIM, 2, NB0, sw1, ss1, sb1, r0, x, uint(DIM), lane, ks, red[t], tg_g[0][t]);
        S3_MMA8(DIM, 2, NB0, sw3, ss3, sb3, r0, x, uint(DIM), lane, ks, red[t], tg_u[0][t]);
    }
    for (uint i = tid; i < uint(32 * NBC); i += 256) {
        const uint r = i % 32, b = i / 32;
        const uint e = (r % 8) * 8 + b % 8;
        float gate = float(bfloat16_t(tg_g[b / 8][r / 8][e])), up = float(bfloat16_t(tg_u[b / 8][r / 8][e]));
        if (lim > 0.0f) { up = clamp(up, -lim, lim); gate = min(gate, lim); }
        hblock[b][r] = float(bfloat16_t(gate / (1.0f + metal::precise::exp(-gate)) * up));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint v = sg; v < uint(NBC); v += 8) {
        const float y = hblock[v][lane];
        const float s = act_scale(max(simd_max(abs(y)), 1e-4f));
        hqs[(c0 + v) * INTER + rb * 32 + lane] = act_quant_value(y, s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
// The shared expert's up for NBC rows (xq rows c0 .. c0 + NBC - 1) on inter rows rb * 32 .. + 31, as
// moe_up_nb's shared column (8 simdgroups of 4 rows, fp8_rows_nb, the same SwiGLU, bf16 roundings and
// act_quant), written to hqs rows c0 ... fp8_rows_nb gives a vector the single-vector result at any NBC, so
// each row gets moe_up_nb's bits whatever chunk it falls in. Every thread of the threadgroup must call it.
template <int DIM, int INTER, int NBC, typename W, typename S, typename B>
inline void shared_up_rows_chunk(W sw1, S ss1, B sb1, W sw3, S ss3, B sb3, const device float* xq, uint c0,
                                 float lim, uint rb, uint lane, uint sg, threadgroup float (*hblock)[32],
                                 device float* hqs) {
    const uint row0 = rb * 32 + sg * 4;
    const device float* x = xq + size_t(c0) * DIM;
    float g4[4 * NBC], u4[4 * NBC];
    S1_ROWS_NB(DIM, 4, NBC, sw1, ss1, sb1, row0, x, uint(DIM), lane, g4);
    S3_ROWS_NB(DIM, 4, NBC, sw3, ss3, sb3, row0, x, uint(DIM), lane, u4);
    if (lane < 4)
        for (int b = 0; b < NBC; ++b) {
            float gate = float(bfloat16_t(g4[lane * NBC + b])), up = float(bfloat16_t(u4[lane * NBC + b]));
            if (lim > 0.0f) { up = clamp(up, -lim, lim); gate = min(gate, lim); }
            hblock[b][sg * 4 + lane] = float(bfloat16_t(gate / (1.0f + metal::precise::exp(-gate)) * up));
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint v = sg; v < uint(NBC); v += 8) {
        const float y = hblock[v][lane];
        const float s = act_scale(max(simd_max(abs(y)), 1e-4f));
        hqs[(c0 + v) * INTER + rb * 32 + lane] = act_quant_value(y, s);
    }
}
// The shared expert's down for NBC rows (hqs rows c0 .. c0 + NBC - 1) on dim rows row0 .. row0 + 3, as
// moe_down_shared_nb (fp8_rows_nb, one simdgroup of 4 rows), written unrounded to sd.
template <int DIM, int INTER, int NBC, typename W, typename S, typename B>
inline void shared_down_rows_chunk(W sw2, S ss2, B sb2, const device float* hqs, uint c0, uint row0, uint lane,
                                   device float* sd) {
    float acc[4 * NBC];
    S2_ROWS_NB(INTER, 4, NBC, sw2, ss2, sb2, row0, hqs + size_t(c0) * INTER, uint(INTER), lane, acc);
    if (lane < 4)
        for (int b = 0; b < NBC; ++b) sd[(c0 + b) * DIM + row0 + lane] = acc[lane * NBC + b];
}
