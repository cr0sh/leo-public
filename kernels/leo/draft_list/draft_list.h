// Shared parts of the draft's list kernels (kernels/leo/draft_list/PROVENANCE.md).
//
// A row's entries are ordered by (score descending, position ascending). A score's key is an unsigned number with the
// order of the scores; key 0 is no entry.

constant constexpr uint NONE = 0xffffffffu;

inline uint key_of(float s) {
    const uint b = as_type<uint>(s);
    return b & 0x80000000u ? ~b : b | 0x80000000u;
}

inline bool nonfinite(float v) { return (as_type<uint>(v) & 0x7f800000u) == 0x7f800000u; }

inline bool before(uint ka, uint pa, uint kb, uint pb) { return ka > kb || (ka == kb && pa < pb); }
