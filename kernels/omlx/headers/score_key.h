
// Order-preserving key: larger scores give larger keys, and -0 equals +0.
inline uint v41_score_key(float x) {
    const uint u = as_type<uint>(x == 0.0f ? 0.0f : x);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
