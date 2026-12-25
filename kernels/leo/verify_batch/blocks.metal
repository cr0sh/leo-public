// leo_batch_blocks: the largest of each BLOCK of a row's scores f32 [N, width], the block of the row's newest visible
// key as +inf: deepseek_v41_tile_topk's values before its sort (FORCE), each row at a position of its own. meta: [0]
// the width, [1] the ratio, from [8] each row's position.
const uint block = thread_position_in_grid.x, r = thread_position_in_grid.y, width = uint(meta[0]);
const device float* s = scores + size_t(r) * width;
float value = -INFINITY;
for (uint i = block * BLOCK; i < min((block + 1) * BLOCK, width); ++i) value = max(value, s[i]);
const int visible = (meta[8 + r] + 1) / meta[1];
if (visible > 0 && int(block) == (visible - 1) / BLOCK) value = INFINITY;
maxima[size_t(r) * threads_per_grid.x + block] = value;
