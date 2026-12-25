// leo_batch_expand: the BLOCK key ids of each block id, -1 for -1.
const uint i = thread_position_in_grid.x;
const size_t row = thread_position_in_grid.y;
const int block = blocks[row * (threads_per_grid.x / BLOCK) + i / BLOCK];
ids[row * threads_per_grid.x + i] = block < 0 ? -1 : block * BLOCK + int(i % BLOCK);
