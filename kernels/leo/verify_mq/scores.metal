// leo_vmq_scores: the scores of a ragged verify batch, every head of a query in one threadgroup (oMLX's
// v41_decode_attn_scores_bq with the heads packed; PROVENANCE.md).
//
// Grid (nbmax · 256, N): threadgroup (b, REQ) scores key block b of query REQ for all H heads. Query REQ's stream
// (meta[8]) picks its window block w<s> (query REQ's window starts at row meta[9] of it; inputs past the batch's
// streams are placeholders and never read); window slot j reads window row j (the block's wi is 0 .. window - 1).
// The compressed rows are the batch's joined part (pooled_all from row meta[5], indices ci_all, as attn_scores_bq).
// meta i32 [N, 10]: W, C, NW, NC, NB, offs, cmax, nbmax, stream, wbase.
//
// 8 simdgroups, one per 8-key tile. Each decodes its keys once per D-quarter and runs attn_scores_bq's 16 MMA steps
// (same fragment layout: thread (fm, fn) holds key fm and the D / 16 dims of chunk fn / 2) for each 8-head group in
// turn, so element (key, head) is computed as in attn_scores_bq's threadgroup of that head group; the quarter partials
// are summed in its order, ((q0 + q1) + q2) + q3. S and BMAX are written in attn_scores_bq's per-query layout.
const uint REQ = threadgroup_position_in_grid.y;
const device int* meta = meta_all + REQ * 10;
const uint b = threadgroup_position_in_grid.x;
if (int(b) >= meta[4]) return;
const size_t cmax = size_t(meta[6]), nbmax = size_t(meta[7]);
const int stream = meta[8];
const device uint8_t* wsel = stream == 0 ? w0 : stream == 1 ? w1 : stream == 2 ? w2 : stream == 3 ? w3
    : stream == 4 ? w4 : stream == 5 ? w5 : stream == 6 ? w6 : w7;
const device uint8_t* window = wsel + size_t(meta[9]) * size_t(D + D / 32);
auto pooled = pooled_all + size_t(meta[5]) * size_t(D / 2 + D / 16);
auto ci = ci_all + size_t(REQ) * cmax;
auto q = q_all + size_t(REQ) * size_t(H * D);
auto S = S_all + size_t(REQ) * size_t(H) * nbmax * 64;
auto BMAX = BMAX_all + size_t(REQ) * size_t(H) * nbmax;

const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup;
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

constexpr int CH = D / 16;      // dims per thread per quarter
constexpr int QD = D / 4;       // dims per quarter
constexpr int HG = H / 8;       // 8-head groups
threadgroup bfloat16_t qs[2][H * QD];
threadgroup float sblock[H * 64];
for (uint i = tid * 4; i < uint(H * QD); i += 256 * 4) {
    const uint h = i / QD, dd = i % QD;
    *(threadgroup packed_bfloat4*)(qs[0] + i) = *(const device packed_bfloat4*)(q + h * D + dd);
}
const uint tile = sg;
simdgroup_matrix<float, 8, 8> tot[HG], part, a, bm;
float kv[CH];
const uint qd = (fm / 2) * CH + (fm & 1);
for (int quarter = 0; quarter < 4; ++quarter) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (quarter < 3) {   // stage the next quarter into the other buffer (last read two barriers ago)
        for (uint i = tid * 4; i < uint(H * QD); i += 256 * 4) {
            const uint h = i / QD, dd = i % QD;
            *(threadgroup packed_bfloat4*)(qs[(quarter + 1) & 1] + i) =
                *(const device packed_bfloat4*)(q + h * D + (quarter + 1) * QD + dd);
        }
    }
    const int r = rowidx[tile * 8 + fm];
    if (r >= 0) read_kv_run<CH>(window, pooled, r, quarter * QD + int(fn / 2) * CH, D, iscomp[tile * 8 + fm], kv);
    else for (int j = 0; j < CH; ++j) kv[j] = 0.0f;
    const threadgroup bfloat16_t* qq = qs[quarter & 1];
#pragma unroll
    for (int hg = 0; hg < HG; ++hg) {
        part.thread_elements()[0] = 0.0f; part.thread_elements()[1] = 0.0f;
        const threadgroup bfloat16_t* q0 = qq + (hg * 8 + fn) * QD + qd;
        const threadgroup bfloat16_t* q1 = q0 + QD;
#pragma unroll
        for (int s = 0; s < CH / 2; ++s) {
            a.thread_elements()[0] = kv[2 * s];
            a.thread_elements()[1] = kv[2 * s + 1];
            bm.thread_elements()[0] = float(q0[2 * s]);
            bm.thread_elements()[1] = float(q1[2 * s]);
            simdgroup_multiply_accumulate(part, a, bm, part);
        }
        if (quarter == 0) {
            tot[hg].thread_elements()[0] = part.thread_elements()[0];
            tot[hg].thread_elements()[1] = part.thread_elements()[1];
        } else {
            tot[hg].thread_elements()[0] = tot[hg].thread_elements()[0] + part.thread_elements()[0];
            tot[hg].thread_elements()[1] = tot[hg].thread_elements()[1] + part.thread_elements()[1];
        }
    }
}
{   // (head, key): q.k * scale; -inf if invalid
    const uint key = tile * 8 + fm;
    const bool ok = rowidx[key] >= 0;
#pragma unroll
    for (int hg = 0; hg < HG; ++hg) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint head = hg * 8 + fn + e;
            const float sv = ok ? tot[hg].thread_elements()[e] * scalep[0] : -INFINITY;
            S[size_t(head) * (NB * 64) + b * 64 + key] = sv;
            sblock[head * 64 + key] = sv;
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint head = sg; head < uint(H); head += 8) {   // rowmax over the block's 64 keys
    const float m = simd_max(max(sblock[head * 64 + lane], sblock[head * 64 + 32 + lane]));
    if (lane == 0) BMAX[head * NB + b] = m;
}
