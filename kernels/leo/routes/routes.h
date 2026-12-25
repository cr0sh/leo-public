// The router score of one logit, as MLX's kernels compute sqrt(logaddexp(raw, 0)). MLX compiles them without fast
// math, where log, exp, min and max are the precise functions. A kernel compiled from source gets the fast ones for
// the plain names, so this names the precise ones.

inline float route_log1p(float x) {
    const float xp1 = 1.0f + x;
    if (xp1 == INFINITY) {
        return INFINITY;
    }
    if (xp1 == 1.0f) {
        return x;
    }
    return x * (metal::precise::log(xp1) / (xp1 - 1.0f));
}

inline float route_score(float raw) {
    if (isnan(raw)) {
        return metal::precise::sqrt(NAN);
    }
    const float hi = metal::precise::max(raw, 0.0f);
    const float lo = metal::precise::min(raw, 0.0f);
    const float v = (lo == -INFINITY || hi == INFINITY) ? hi : (hi + route_log1p(metal::precise::exp(lo - hi)));
    return metal::precise::sqrt(v);
}

// A selection score as an integer whose descending order is that of a stable argsort of the negated scores: equal
// scores, the two zeros included, get one key, and NaN sorts last with the key 1. The key 0 is free for "no expert".
inline uint route_key(float s) {
    if (isnan(s)) {
        return 1u;
    }
    const uint b = as_type<uint>(s == 0.0f ? 0.0f : s);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

struct route_cand {
    uint key;
    uint id;
    float score;
};
