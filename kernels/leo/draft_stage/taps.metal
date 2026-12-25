// leo_draft_taps: the draft's taps bf16 [R, 3 W]: the means over the HC streams of the residuals a, b, c bf16 [R, HC, W],
// side by side. MLX's bf16 mean: the sum in order from 0, every step rounded to bf16, times the bf16 of 1 / HC.
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x, d = i % W, tap = (i / W) % 3, row = i / (3 * W);
const device bfloat16_t* h = (tap == 0 ? a : tap == 1 ? b : c) + size_t(row) * HC * W + d;
bfloat16_t v = bfloat16_t(0.0f);
for (uint j = 0; j < uint(HC); ++j) v = bfloat16_t(h[j * W] + v);
y[i] = bfloat16_t(v * bfloat16_t(1.0f / float(HC)));
