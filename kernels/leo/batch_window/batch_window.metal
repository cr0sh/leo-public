// leo_batch_window: the window blocks of several sequences in one dispatch (Leo's own copy kernel).
//
// Sequence b's block is n rows of ROW bytes from row `at` of the output: the first `held` rows of its cached window
// (slot s<b>, u8 [held_b', ROW] with held_b' >= held), then its `count` new packed rows (rows[first ..], u8 [N, ROW]),
// then zeros. meta i32 [B, 8]: at, n, held, first, count, 0, 0, 0 (8 columns, so that MLX binds it alike at every B).
// Inputs s<b> past B are placeholders and never read. One thread per byte: grid (ROW, the most n, B).
const uint i = thread_position_in_grid.x;
const int r = int(thread_position_in_grid.y);
const uint b = thread_position_in_grid.z;
const device int* m = meta + b * 8;
if (i >= uint(ROW) || r >= m[1]) {
    return;
}
const int h = m[2];
uchar v = 0;
if (r < h) {
    const size_t o = size_t(r) * ROW + i;
    switch (b) {
        case 0: v = s0[o]; break;
        case 1: v = s1[o]; break;
        case 2: v = s2[o]; break;
        case 3: v = s3[o]; break;
        case 4: v = s4[o]; break;
        case 5: v = s5[o]; break;
        case 6: v = s6[o]; break;
        default: v = s7[o]; break;
    }
} else if (r - h < m[4]) {
    v = rows[size_t(m[3] + r - h) * ROW + i];
}
block[size_t(m[0] + r) * ROW + i] = v;
