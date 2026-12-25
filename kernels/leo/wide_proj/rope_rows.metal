// leo_rope_rows: RoPE of the q rows of a wide verify block after wq_b ran on MLX's quantized matmul (Leo's own
// kernel). y bf16 [NB, N] (N = heads * HD), cosv / sinv f32 [NB, RD / 2] -> out bf16 [NB, N]. In each head the last RD
// dims are rotated in adjacent pairs (d, d + 1) with angle (d - (HD - RD)) / 2 of the row, the rest copied: the same
// expression on the same bf16 values as the wide tile's epilogue (kernels/fused/dspark/tile_wqb_rope.metal).
// One thread per pair: the grid is NB * N / 2, so NB is not needed here.
const uint i = thread_position_in_grid.x;
const uint b = i / (N / 2), q = (i % (N / 2)) * 2;
float a = float(y[b * N + q]), c = float(y[b * N + q + 1]);
const uint d = q % HD;
if (d >= uint(HD - RD)) {
    const uint p = (d - (HD - RD)) / 2;
    const float cs = cosv[b * (RD / 2) + p], sn = sinv[b * (RD / 2) + p];
    const float ra = a * cs - c * sn, rc = a * sn + c * cs;
    a = ra; c = rc;
}
out[b * N + q] = bfloat16_t(a);
out[b * N + q + 1] = bfloat16_t(c);
