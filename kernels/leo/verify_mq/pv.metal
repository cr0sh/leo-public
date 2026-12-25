// leo_vmq_pv: P·V of a ragged verify batch (oMLX's v41_decode_attn_pv_bq on the ragged inputs, HPT 8-head groups per
// threadgroup; PROVENANCE.md).
//
// Grid (H / 8 / HPT · nbmax · 1024, N): threadgroup (k + b · H / 8 / HPT, REQ) takes key block b of query REQ for head
// groups k · HPT .. k · HPT + HPT - 1. Inputs and meta as leo_vmq_scores; S and BMAX are its outputs. As attn_pv_bq:
// M_b, the max of the block maxima 0 ..= b from -1e30; per head p = exp(s - M_b) for the valid keys at lane and
// lane + 32, DEN_b = simd_sum of the unrounded p, bf16(p) for P·V; P·V on attn_pv_bq's fragment layout, simdgroup sg
// taking attn_pv_bq's simdgroup sg's D / 32 dims for each of its head groups in turn, so the V fragment is decoded
// once for them. PV and DEN in attn_pv_bq's per-query layout (o_merge_bq's input).
const uint REQ = threadgroup_position_in_grid.y;
const device int* meta = meta_all + REQ * 10;
constexpr int HG = H / 8, TPB = HG / HPT;
const uint b = threadgroup_position_in_grid.x / TPB;
const uint h0 = (threadgroup_position_in_grid.x % TPB) * HPT * 8;
if (int(b) >= meta[4]) return;
const size_t cmax = size_t(meta[6]), nbmax = size_t(meta[7]);
const int stream = meta[8];
const device uint8_t* wsel = stream == 0 ? w0 : stream == 1 ? w1 : stream == 2 ? w2 : stream == 3 ? w3
    : stream == 4 ? w4 : stream == 5 ? w5 : stream == 6 ? w6 : w7;
const device uint8_t* window = wsel + size_t(meta[9]) * size_t(D + D / 32);
auto pooled = pooled_all + size_t(meta[5]) * size_t(D / 2 + D / 16);
auto ci = ci_all + size_t(REQ) * cmax;
auto S = S_all + size_t(REQ) * size_t(H) * nbmax * 64;
auto BMAX = BMAX_all + size_t(REQ) * size_t(H) * nbmax;
auto PV = PV_all + size_t(REQ) * size_t(H) * nbmax * size_t(D);
auto DEN = DEN_all + size_t(REQ) * size_t(H) * nbmax;

const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int W = meta[0], C = meta[1], NW = meta[2], NC = meta[3], NB = meta[4];
const int count = W + C;
const uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
const uint fn = (((lane >> 2) & 2) << 1) + ((lane & 1) << 1);
threadgroup int rowidx[64];
threadgroup uchar iscomp[64];
if (sg == 0 || sg == 1) {
    const uint t = sg * 32 + lane;
    const int j = int(b) * 64 + int(t);
    const bool compressed = j >= W;
    const int row = j >= count ? -1 : compressed ? ci[j - W] : j;
    const bool ok = row >= 0 && row < (compressed ? NC : NW);
    rowidx[t] = ok ? row : -1;
    iscomp[t] = compressed ? 1 : 0;
}
threadgroup float mb[H];
threadgroup float prob[H * 64];
if (sg == 0 && lane < uint(HPT * 8)) {   // M_b: prefix max of block maxima from -1e30 (exact)
    float m = -1e30f;
    for (uint j = 0; j <= b; ++j) m = max(m, BMAX[(h0 + lane) * NB + j]);
    mb[lane] = m;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint head = h0 + sg; head < h0 + HPT * 8; head += 32) {   // p = exp(s - M_b); den_b = sum(p) unrounded; bf16(p)
    float psum = 0.0f;
    for (uint t = lane; t < 64; t += 32) {
        const float p = rowidx[t] >= 0 ? exp(S[size_t(head) * (NB * 64) + b * 64 + t] - mb[head - h0]) : 0.0f;
        psum += p;
        prob[(head - h0) * 64 + t] = float(bfloat16_t(p));
    }
    psum = simd_sum(psum);
    if (lane == 0) DEN[head * NB + b] = psum;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
constexpr int TILES = D / 256;
simdgroup_matrix<float, 8, 8> pv[HPT][TILES], a, bm;
for (int g = 0; g < HPT; ++g) for (int v = 0; v < TILES; ++v) {
    pv[g][v].thread_elements()[0] = 0.0f; pv[g][v].thread_elements()[1] = 0.0f;
}
const int d0 = int(sg) * (D / 32) + int(fn / 2) * 2 * TILES;
for (uint tile = 0; tile < 8; ++tile) {
    const int r = rowidx[tile * 8 + fm];
    float vv[2 * TILES];
    if (r >= 0) read_kv_run<2 * TILES>(window, pooled, r, d0, D, iscomp[tile * 8 + fm], vv);
    else for (int j = 0; j < 2 * TILES; ++j) vv[j] = 0.0f;
    for (int g = 0; g < HPT; ++g) {
        a.thread_elements()[0] = prob[(g * 8 + fm) * 64 + tile * 8 + fn];
        a.thread_elements()[1] = prob[(g * 8 + fm) * 64 + tile * 8 + fn + 1];
        for (int v = 0; v < TILES; ++v) {
            bm.thread_elements()[0] = vv[2 * v];
            bm.thread_elements()[1] = vv[2 * v + 1];
            simdgroup_multiply_accumulate(pv[g][v], a, bm, pv[g][v]);
        }
    }
}
for (int g = 0; g < HPT; ++g) for (int v = 0; v < TILES; ++v) {
    const size_t o = (size_t(h0 + g * 8 + fm) * NB + b) * D + d0 + 2 * v;
    PV[o] = pv[g][v].thread_elements()[0];
    PV[o + 1] = pv[g][v].thread_elements()[1];
}
