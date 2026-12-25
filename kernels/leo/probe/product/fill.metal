    // Weights in the checkpoint's formats, a hash of the position: MXFP8 codes of 1/8 to 1.875 with random signs,
    // e8m0 scales of 2^-7 to 2^-3, or bf16 values of 2^-7 to 1.99.
    uint h = thread_position_in_grid.x * 0x9e3779b9u + 0x7f4a7c15u;
    h ^= h >> 16; h *= 0x85ebca6bu;
    h ^= h >> 13; h *= 0xc2b2ae35u;
    h ^= h >> 16;
    if (KIND == 0) y[thread_position_in_grid.x] = (h & 0x9f9f9f9fu) | 0x20202020u;
    else if (KIND == 1) y[thread_position_in_grid.x] = 0x78787878u + (h & 0x03030303u) + ((h >> 4) & 0x01010101u);
    else y[thread_position_in_grid.x] = (h & 0x83ff83ffu) | 0x3c003c00u;
