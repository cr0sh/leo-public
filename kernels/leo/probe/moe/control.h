// Bound each packed weight and scale address separately, including offsets inside a row.
template <typename T> struct Window {
    const device T* ptr;
    size_t offset;
    Window operator+(size_t n) const thread { return {ptr, offset + n}; }
    T operator[](size_t n) const thread { return ptr[(offset + n) & (65536 / sizeof(T) - 1)]; }
};
template <typename T> inline Window<T> window(const device T* p) { return {p, 0}; }

// Keep the rows helpers' load order. XOR packed words; add scales and activations
// separately so a repeated read (e.g. a scale shared by lanes) doesn't cancel.
template <int K>
inline uint3 fold4(const device uint* w, const device uchar* s, uint row0,
                   const device float* x, uint lane) {
    constexpr int NW = (K % 512 == 0) ? 2 : 1;
    uint3 v = 0;
    for (uint k = lane * 8 * NW; k < uint(K); k += 256 * NW) {
        for (int i = 0; i < 8 * NW; ++i) v.z += as_type<uint>(x[k + i]);
        for (int r = 0; r < 4; ++r) {
            const auto wr = w + size_t(row0 + r) * (K / 8) + k / 8;
            for (int q = 0; q < NW; ++q) v.x ^= wr[q];
            v.y += s[size_t(row0 + r) * (K / 32) + k / 32];
        }
    }
    return v;
}

template <int K, int ROWS, int NB>
inline uint3 fold8(const device uint* w, const device uchar* s, uint row0,
                   const device float* x, uint lane) {
    uint3 v = 0;
    for (uint k = lane * 8; k < uint(K); k += 256) {
        for (int r = 0; r < ROWS; ++r) {
            const auto wr = w + size_t(row0 + r) * (K / 4) + k / 4;
            v.x ^= wr[0] ^ wr[1];
            v.y += s[size_t(row0 + r) * (K / 32) + k / 32];
        }
        for (int b = 0; b < NB; ++b)
            for (int j = 0; j < 8; ++j) v.z += as_type<uint>(x[size_t(b) * K + k + j]);
    }
    return v;
}

inline void emit_fold(device uint* out, uint group, uint lane, uint3 v, uint route) {
    uint4 result = uint4(simd_xor(v.x), simd_sum(v.y), simd_sum(v.z), route);
    if (lane == 0) ((device uint4*)out)[group] = result;
}
