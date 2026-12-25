// Shared parts of the kernels of several streams' source layers (kernels/leo/verify_batch/PROVENANCE.md), after
// kernels/leo/draft_stage/draft_stage.h and kernels/leo/verify_source/verify_source.h.

// The streams a call takes, each with an input of its own per cache slot. A slot without a stream has a placeholder.
constant uint LEO_VB_STREAMS = 8;
// The meta of row.metal and key.metal: [0] the groups E; then per stream its missing rows (the first one in the slot's
// view, their count, the update row they go to); then the update row of each group.
constant uint LEO_VB_MISSING = 1;
constant uint LEO_VB_TO = LEO_VB_MISSING + 3 * LEO_VB_STREAMS;

// Copies row `c` of the streams' missing rows, counted over the streams in order, from its stream's slot to the update
// rows, W bytes each; nothing past the last one. Run by one simdgroup.
template <uint W>
inline void copy_missing(
    uint c, uint lane, const device int* meta, const device uchar* const thread* slots, device uchar* update) {
    for (uint s = 0; s < LEO_VB_STREAMS; ++s) {
        const device int* m = meta + LEO_VB_MISSING + 3 * s;
        const uint count = uint(m[1]);
        if (c < count) {
            const device uchar* from = slots[s] + size_t(uint(m[0]) + c) * W;
            device uchar* to = update + size_t(uint(m[2]) + c) * W;
            for (uint i = lane; i < W; i += 32) to[i] = from[i];
            return;
        }
        c -= count;
    }
}
