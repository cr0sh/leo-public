
// Helpers of the rows MoE kernels (kernels/leo/moe_rows), appended to the census moe_up_nb header.
//
// fp4_decode8_x: fp4_decode8's values (the fp16 bit patterns of the E2M1 codes, times 2^-14), each half-word's sign
// and magnitude bits moved from the packed word straight into place: for code j, the fp16 pair is
// ((p << (12 - 4 j)) & 0x80008000) | ((p << (9 - 4 j)) & 0x0E000E00), and for j = 3 the magnitude comes from p >> 3.
// Same bits as the census decode for every 32-bit word (checked exhaustively, moe_rows.rs).
inline void fp4_decode8_x(uint p, thread float* v) {
    for (int j = 0; j < 4; ++j) {
        const uint m = j < 3 ? p << (9 - 4 * j) : p >> 3, sg = p << (12 - 4 * j);
        const float2 f = float2(as_type<half2>((sg & 0x80008000u) | (m & 0x0E000E00u)));
        v[j] = f.x; v[j + 4] = f.y;
    }
}
// fp4_rows with fp4_decode8_x: the same lane split, in-step order and step order, so the same bits.
template <int K, int ROWS, typename W, typename S, typename X>
inline void fp4_rows_x(W w, S s, uint row0, X x, uint lane, thread float* acc) {
    constexpr int NW = (K % 512 == 0) ? 2 : 1;      // uint32 words per lane per step
    static_assert(K % 32 == 0, "K must be a multiple of the 32-wide scale groups");
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint k = lane * 8 * NW; k < uint(K); k += 256 * NW) {
        float xv[8 * NW];
        for (int i = 0; i < 8 * NW; ++i) xv[i] = x[k + i];
        for (int r = 0; r < ROWS; ++r) {
            const auto wr = w + size_t(row0 + r) * (K / 8) + k / 8;
            float a = 0.0f;
            for (int q = 0; q < NW; ++q) {
                float wv[8];
                fp4_decode8_x(wr[q], wv);
                for (int j = 0; j < 8; ++j) a += wv[j] * xv[8 * q + j];
            }
            acc[r] += (a * 16384.0f) * e8m0(s[size_t(row0 + r) * (K / 32) + k / 32]);
        }
    }
    for (int r = 0; r < ROWS; ++r) acc[r] = simd_sum(acc[r]);
}
