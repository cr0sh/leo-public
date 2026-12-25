// leo_router: the prefill router's product on its bf16 operands, without fp32 copies of them (PROVENANCE.md).
//
// x bf16 [1, M, K], w bf16 [N, K], temp f32 [1], params i32 [3] = (M, N, K), K a multiple of 512 -> y f32 [1, M, N] =
// (x w^T) / temp, summed in fp32. One threadgroup per 64 x 128 tile of y, 2 x 4 simdgroups of 32 x 32: grid
// (32 ceil(N / 128), 4 ceil(M / 64), 2), threadgroup (32, 4, 2).
constexpr short SM = 32, SN = 32;
const int m = params[0], n = params[1], ld = params[2];
const int row = int(threadgroup_position_in_grid.y) * 64 + SM * int(simdgroup_index_in_threadgroup / 4);
const int col = int(threadgroup_position_in_grid.x) * 128 + SN * int(simdgroup_index_in_threadgroup % 4);
const short sm = ALIGN_M ? SM : short(clamp(m - row, 0, int(SM)));
const short sn = ALIGN_N ? SN : short(clamp(n - col, 0, int(SN)));

const device bfloat* A = x + size_t(row) * ld;
const device bfloat* B = w + size_t(col) * ld;
NAXTile<float, 2, 2> D;
// a full block of a ragged matrix loads without bounds checks, as in MLX's kernel
const bool full_m = sm == SM, full_n = sn == SN;
if (full_m && full_n) {
    router_block<true, true, 512>(D, A, B, ld, ld / 512, sm, sn);
} else if (full_m) {
    router_block<true, false, 512>(D, A, B, ld, ld / 512, sm, sn);
} else if (full_n) {
    router_block<false, true, 512>(D, A, B, ld, ld / 512, sm, sn);
} else {
    router_block<false, false, 512>(D, A, B, ld, ld / 512, sm, sn);
}
if (sm > 0 && sn > 0) {
    const float t = temp[0];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < NAXTile<float, 2, 2>::kElemsPerTile; i++) {
        D.elems()[i] = D.elems()[i] / t;
    }
    device float* out = y + size_t(row) * n + col;
    if (full_m && full_n) {
        D.store(out, n);
    } else {
        D.store_safe(out, n, short2(sn, sm));
    }
}
