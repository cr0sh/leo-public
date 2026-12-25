// leo_verify_engram_residual: y bf16 [R, HC * DIM] = h + gate * value, the product and the sum each rounded in f32, then
// once to bf16. h bf16 [R, HC * DIM]; value bf16 [R, DIM], shared by a row's streams; summed bf16 [R, DIM], the payloads
// of every rank (gate.metal): stream s's f32 gate is the bytes in slots 4 s .. 4 s + 3. The inputs are read by their row
// strides. The header turns contraction off.
const uint i = thread_position_in_grid.x * 4;
const uint d = i % DIM, stream = (i / DIM) % HC, row = i / (HC * DIM);
const device bfloat16_t* b = summed + size_t(row) * summed_strides[0] + 4 * stream;
const uint bits = uint(uchar(b[0])) | uint(uchar(b[1])) << 8 | uint(uchar(b[2])) << 16 | uint(uchar(b[3])) << 24;
const float gate = as_type<float>(bits);
const device bfloat16_t* hr = h + size_t(row) * h_strides[0] + stream * DIM + d;
const device bfloat16_t* vr = value + size_t(row) * value_strides[0] + d;
for (uint j = 0; j < 4; ++j) {
    const float product = gate * float(vr[j]);
    y[i + j] = bfloat16_t(float(hr[j]) + product);
}
