// leo_draft_rope_q: the queries for the attention's scores: RoPE of x bf16 [L, H, D] at row L's position, rounded to
// bf16, then times `scale` in f32. A thread takes 8 values.
const uint i = thread_position_in_grid.x * 8;
if (i >= uint(L * H * D)) return;
float v[8];
for (uint j = 0; j < 8; ++j) v[j] = float(x[i + j]);
const uint d = i % D;
if (d >= uint(D - RD)) {
    for (uint j = 0; j < 8; j += 2) {
        const uint p = (i / (H * D)) * (RD / 2) + (d + j - (D - RD)) / 2;
        rope_pair(v + j, cosv[p], sinv[p]);
    }
}
for (uint j = 0; j < 8; ++j) y[i + j] = scale[0] * v[j];
