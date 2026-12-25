// leo_draft_rope_o: the attention output x f32 [H, L, D] as wo_a's input bf16 [L, H, D]: rounded to bf16, inverse RoPE,
// act-quant. A thread takes 8 values of the output.
const uint i = thread_position_in_grid.x * 8;
if (i >= uint(L * H * D)) return;
const uint d = i % D, h = (i / D) % H, l = i / (H * D);
const uint src = (h * L + l) * D + d;
float v[8];
for (uint j = 0; j < 8; ++j) v[j] = float(bfloat16_t(x[src + j]));
if (d >= uint(D - RD)) {
    for (uint j = 0; j < 8; j += 2) {
        const uint p = l * (RD / 2) + (d + j - (D - RD)) / 2;
        rope_pair(v + j, cosv[p], -sinv[p]);
    }
}
const float scale = fp8_scale(group_amax<8>(v));
for (uint j = 0; j < 8; ++j) y[i + j] = fp8_value(v[j], scale);
