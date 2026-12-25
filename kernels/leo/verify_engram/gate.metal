// leo_verify_engram_gate: this rank's Engram gates of R rows as the rank sum's payload bf16 [R, DIM]: each f32 gate's
// four little-endian bytes as integers in slots 4 (RANK PER + stream) .., -0 in every other slot.
//
// Inputs: h bf16 [R, HC * DIM], the residual; key bf16 [R, PER * DIM], the keys of this rank's PER streams; weight f32
// [PER, DIM]; consts f32 [4], 1 / DIM, the norm's eps, DIM^-0.5 and the gate where the dot product is 0. h and key are
// read by their row strides, as slices of wider rows. One threadgroup of 1024 threads per (row, stream): grid (1024,
// PER, R).
//
// The three sums over DIM, their order and the gate are written a second time here, as in
// kernels/leo/engram_gate/engram_gate.metal (the prefill's): change both together. The header turns contraction and
// reassociation off.
static_assert(DIM >= 4096 && DIM <= 8192 && DIM % 4 == 0, "another DIM is summed in another order");
const uint lane = thread_index_in_simdgroup, tid = thread_position_in_threadgroup.x;
const uint stream = threadgroup_position_in_grid.y, row = threadgroup_position_in_grid.z;
const device bfloat16_t* xr = h + size_t(row) * h_strides[0] + (RANK * PER + stream) * DIM;
const device bfloat16_t* kr = key + size_t(row) * key_strides[0] + stream * DIM;
const device float* wr = weight + stream * DIM;

threadgroup float3 partial[32];
float3 total = float3(0.0f);    // x * x, key * key, x * weight * key
for (uint d = tid * 4; d < uint(DIM); d += 4096) {
    const float4 x = float4(xr[d], xr[d + 1], xr[d + 2], xr[d + 3]);
    const float4 k = float4(kr[d], kr[d + 1], kr[d + 2], kr[d + 3]);
    const float4 w = float4(wr[d], wr[d + 1], wr[d + 2], wr[d + 3]);
    const float4 xx = x * x, kk = k * k, xk = (x * w) * k;
    for (int i = 0; i < 4; ++i) total = float3(xx[i], kk[i], xk[i]) + total;
}
total = simd_sum(total);
if (lane == 0) partial[simdgroup_index_in_threadgroup] = total;
threadgroup_barrier(mem_flags::mem_threadgroup);

device bfloat16_t* out = payload + size_t(row) * DIM;
constexpr uint FIRST = 4 * PER * RANK, END = 4 * PER * (RANK + 1);
if (stream == 0)
    for (uint d = tid; d < uint(DIM); d += 1024)
        if (d < FIRST || d >= END) out[d] = as_type<bfloat16_t>(ushort(0x8000));
if (simdgroup_index_in_threadgroup == 0) {
    total = simd_sum(partial[lane]);
    if (lane == 0) {
        const float inv = precise::rsqrt(total.x * consts[0] + consts[1]) * precise::rsqrt(total.y * consts[0] + consts[1]);
        const float dot = (total.z * inv) * consts[2];
        // MLX's maximum(|dot|, 1e-6), sign and sigmoid
        const float size = abs(dot);
        const float mag = precise::sqrt(isnan(size) ? size : (size > 1e-6f ? size : 1e-6f));
        const float v = float((dot > 0.0f) - (dot < 0.0f)) * mag;
        const float s = 1.0f / (1.0f + precise::exp(abs(v)));
        const uint gate = as_type<uint>(dot == 0.0f ? consts[3] : (v < 0.0f ? s : 1.0f - s));
        for (uint b = 0; b < 4; ++b) out[FIRST + 4 * stream + b] = bfloat16_t(float((gate >> (8 * b)) & 255u));
    }
}
