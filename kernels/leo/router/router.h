using namespace metal;
using namespace mlx::steel;

// One simdgroup's 32 x 32 output block: MLX's gemm_loop with A as it is, B transposed, K a multiple of BK and fp32 sums,
// on bf16 operands in memory, in registers and in the tensor operation. sm and sn are the block's rows and columns inside
// the matrix; with ALIGN_M and ALIGN_N every block has all 32.
template <bool ALIGN_M, bool ALIGN_N, int BK>
METAL_FUNC void router_block(
    thread NAXTile<float, 2, 2>& D,
    const device bfloat* A,
    const device bfloat* B,
    const int ld,
    const int k_iterations,
    const short sm,
    const short sn) {
    constexpr short SK = 32;
    D.clear();
    const bool has_output = sm > 0 && sn > 0;
    STEEL_PRAGMA_NO_UNROLL
    for (int kk0 = 0; kk0 < k_iterations; kk0++) {
        threadgroup_barrier(mem_flags::mem_none);
        if (!has_output) {
            continue;
        }
        STEEL_PRAGMA_NO_UNROLL
        for (int k = 0; k < BK; k += SK) {
            NAXTile<bfloat, 2, 2> a;
            NAXTile<bfloat, 2, 2> b;
            volatile int compiler_barrier;
            if constexpr (ALIGN_M) {
                a.load(A + k, ld);
            } else {
                a.load_safe(A + k, ld, short2(SK, sm));
            }
            if constexpr (ALIGN_N) {
                b.load(B + k, ld);
            } else {
                b.load_safe(B + k, ld, short2(SK, sn));
            }
            tile_matmad_nax(D, a, metal::bool_constant<false>{}, b, metal::bool_constant<true>{});
            (void)compiler_barrier;
        }
        A += BK;
        B += BK;
    }
}
