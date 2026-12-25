// leo_engram_gate: the prefill Engram's gate and residual add in one dispatch (Leo's own kernel).
//
// Inputs: x bf16 [1, L, HC, DIM], the residual; kv bf16 [.., (HC + 1) * DIM], the projected rows (one key per stream,
// then the value the streams share); index i32 [L], each row's kv row; image bool [1, L, 1], the rows whose gate is
// 0; weight f32 [HC, DIM]; consts f32 [4], 1 / DIM, the norm's eps, DIM^-0.5 and the gate where the dot product is 0.
// Output: y bf16 [1, L, HC, DIM]. One threadgroup of 1024 threads per (row, stream): grid (1024, HC, L).
//
// The bits are those of the MLX ops it replaces. Each of the three sums over DIM adds in the order of MLX's row
// reduction: a thread adds 4 consecutive values of every 4096 to 0, then a SIMD-group sum, then a SIMD-group sum of
// the 32 results. MLX takes the last sum in one SIMD group; here every SIMD group takes the same one, so each thread
// has the gate without a second barrier. The header turns contraction and reassociation off.
// The verify's gate, kernels/leo/verify_engram/gate.metal, has the same sums and gate: change both together.
static_assert(DIM >= 4096 && DIM <= 8192 && DIM % 4 == 0, "another DIM is summed in another order");
constexpr uint PASSES = (uint(DIM) + 4095) / 4096;
const uint lane = thread_index_in_simdgroup;
const uint first = thread_position_in_threadgroup.x * 4;
const uint stream = threadgroup_position_in_grid.y;
const uint row = threadgroup_position_in_grid.z;
const size_t at = (size_t(row) * HC + stream) * DIM;
const device bfloat16_t* rows = kv + size_t(index[row]) * ((HC + 1) * DIM);
const device bfloat16_t* key = rows + stream * DIM;
const device bfloat16_t* value = rows + HC * DIM;

threadgroup float3 partial[32];
float4 xs[PASSES];
float3 total = float3(0.0f);    // x * x, key * key, x * weight * key
for (uint p = 0; p < PASSES; ++p) {
    const uint d = first + p * 4096;
    if (d >= uint(DIM)) {
        break;
    }
    const float4 xv = float4(x[at + d], x[at + d + 1], x[at + d + 2], x[at + d + 3]);
    const float4 kv4 = float4(key[d], key[d + 1], key[d + 2], key[d + 3]);
    const size_t wd = stream * DIM + d;
    const float4 wv = float4(weight[wd], weight[wd + 1], weight[wd + 2], weight[wd + 3]);
    xs[p] = xv;
    const float4 xx = xv * xv, kk = kv4 * kv4, xk = (xv * wv) * kv4;
    for (int i = 0; i < 4; ++i) {
        total = float3(xx[i], kk[i], xk[i]) + total;
    }
}
total = simd_sum(total);
if (lane == 0) {
    partial[simdgroup_index_in_threadgroup] = total;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
total = simd_sum(partial[lane]);

const float inv = precise::rsqrt(total.x * consts[0] + consts[1]) * precise::rsqrt(total.y * consts[0] + consts[1]);
const float dot = (total.z * inv) * consts[2];
// MLX's maximum(|dot|, 1e-6), sign and sigmoid
const float size = abs(dot);
const float mag = precise::sqrt(isnan(size) ? size : (size > 1e-6f ? size : 1e-6f));
const float v = float((dot > 0.0f) - (dot < 0.0f)) * mag;
const float s = 1.0f / (1.0f + precise::exp(abs(v)));
float gate = dot == 0.0f ? consts[3] : (v < 0.0f ? s : 1.0f - s);
gate = image[row] ? 0.0f : gate;

for (uint p = 0; p < PASSES; ++p) {
    const uint d = first + p * 4096;
    if (d >= uint(DIM)) {
        break;
    }
    const float4 out = xs[p] + gate * float4(value[d], value[d + 1], value[d + 2], value[d + 3]);
    for (int i = 0; i < 4; ++i) {
        y[at + d + i] = bfloat16_t(out[i]);
    }
}
