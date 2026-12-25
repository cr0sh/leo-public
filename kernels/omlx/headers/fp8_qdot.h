
inline float v41_fp8_e4m3(uchar bits) {
    ushort v = bits & 127;
    ushort sign_bit = ((ushort)((bits >> 7) & 1)) << 15;
    ushort u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
    half converted = as_type<half>(u);
    half scaled = converted * 256.0;
    return static_cast<float>(scaled);
}
inline float v41_e8m0(uchar bits) {
    uint32_t out = (bits == 0 ? 0x400000 : (static_cast<uint16_t>(bits) << 23));
    return as_type<float>(out);
}
// MLX qdot for 8-bit values, kept as a separate function like the original.
inline float v41_qdot8(
    const device uint8_t* w, const thread float* x_thread, float scale) {
    float accum = 0;
    for (int i = 0; i < 8; i++) {
        accum += x_thread[i] * v41_fp8_e4m3(w[i]);
    }
    return scale * accum;
}
