// leo_batch_gather: the compressed rows that the rows of up to eight streams select, W bytes each: entry c of row r
// reads row ids[r, c] of its stream's slot 2 (slot0 .. slot7), row 0 for an id outside the slot, and ci says which
// entries are valid: c, else -1. meta: the rows of each stream's slot, then each row's stream.
static_assert(W % 16 == 0, "whole words");
const uint c = thread_position_in_grid.x, r = thread_position_in_grid.y;
const device uchar* const slots[] = {slot0, slot1, slot2, slot3, slot4, slot5, slot6, slot7};
const int s = meta[LEO_VB_STREAMS + r];
const size_t at = size_t(r) * threads_per_grid.x + c;
const int id = ids[at];
const bool valid = id >= 0 && id < meta[s];
const device packed_uint4* from = (const device packed_uint4*)(slots[s] + size_t(valid ? id : 0) * W);
device packed_uint4* to = (device packed_uint4*)(pooled + at * W);
for (uint i = 0; i < uint(W) / 16; ++i) to[i] = from[i];
ci[at] = valid ? int(c) : -1;
