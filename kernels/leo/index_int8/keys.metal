
    // Packed fp4 index keys (128 codes, then one e8m0 scale for each 32 of them) as m * 2^e: m in int8, 2^e in scales,
    // under the guard of PROVENANCE.md. One simdgroup per key; lane d takes dimension d of each group of 32.
    const uint n = rows[0], lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup;
    if (row >= n) return;
    const device uchar* key = keys + size_t(row) * 68;
    const uint magnitude[8] = {0, 1, 2, 3, 4, 6, 8, 12};  // of a code, in halves
    uint4 value;
    bool4 negative;
    for (uint g = 0; g < 4; ++g) {
        const uint code = (key[g * 16 + lane / 2] >> (lane % 2 * 4)) & 15;
        value[g] = magnitude[code & 7];
        negative[g] = code & 8;
    }
    const int4 unit = int4(uint4(key[64], key[65], key[66], key[67])) - 128;  // the exponent of a group's halves
    const uint4 bits = simd_or(value), largest = simd_max(value);
    int e = 50;
    for (uint g = 0; g < 4; ++g) {
        if (bits[g]) e = min(e, unit[g] + int(ctz(bits[g])));
    }
    // A group's shift is at least -3, because 2^e divides its values. 7 is too far for any value but 0.
    const int4 shift = clamp(unit - e, -3, 7);
    const uint4 up = uint4(max(shift, 0)), down = uint4(max(-shift, 0));
    const bool in = e >= -60 && all((largest << up) <= 127);
    const int4 m = int4((value << up) >> down);
    for (uint g = 0; g < 4; ++g) {
        out[row * 128 + g * 32 + lane] = uchar(in ? (negative[g] ? -m[g] : m[g]) : 0);
    }
    if (lane == 0) scales[row] = in ? as_type<float>(uint(e + 127) << 23) : 0.0f;
