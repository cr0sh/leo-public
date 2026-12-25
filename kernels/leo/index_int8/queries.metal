
    // The bf16 index query vectors (128 values) as m * 2^e: m in int8, 2^e in scales, under the guard of PROVENANCE.md.
    // One simdgroup per vector; a lane takes four values. Integer arithmetic on the bits: no NaN test to optimise away.
    const uint n = vectors[0], lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup;
    if (row >= n) return;
    const uint4 bits = uint4(((const device ushort4*)q)[row * 32 + lane]);
    const uint4 size = bits & 0x7fff, power = size >> 7, digits = (size & 127) | 128;
    // A value other than 0 is digits * 2^(power - 134). A subnormal one counts as less than 2^-60, which it is.
    const int4 lowest = select(int4(power + ctz(digits)) - 134, int4(50), size == 0);
    const int e = min(50, simd_min(min(min(lowest.x, lowest.y), min(lowest.z, lowest.w))));
    const uint largest = simd_max(max(max(size.x, size.y), max(size.z, size.w)));
    // The largest value is at most 127 * 2^e: below 2^(e + 7), and a multiple of 2^e. Infinity and NaN have power 255.
    const bool in = e >= -60 && int(largest >> 7) - 133 <= e;
    const int4 m = select(int4(digits >> uint4(clamp(134 + e - int4(power), 0, 31))), int4(0), size == 0);
    ((device uchar4*)out)[row * 32 + lane] = uchar4(in ? select(m, -m, bits != size) : int4(0));
    if (lane == 0) scales[row] = in ? as_type<float>(uint(e + 127) << 23) : 0.0f;
