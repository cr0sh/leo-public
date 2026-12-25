// leo_draft_width: how many of K drafts to verify, from lp f32 [K], the top log-probability of each draft's row, and
// head f32 [K], its confidence-head logit. Row j (from 1 here) is accepted with probability pi_j = sigmoid(c0 + c1 f +
// c2 max(f, 0) + c3 [j = 2] + c4 [j >= 3] + c5 h), f = lp - ln(1 - e^lp) clipped to -4 .. 12 and h the logit clipped to
// -8 .. 12. survival[j] = pi_1 .. pi_j; width counts row 1 and the rows after it up to the first whose survival is
// below its tau. A row that is not finite ends the run. One thread; K is read from lp's shape.
#pragma clang fp contract(off)
// Without a thread attribute MLX ends the signature early: it does not count the buffer of lp_shape
(void)thread_position_in_threadgroup;
float s = 1.0f;
bool run = true;
int n = 0;
for (int j = 0; j < lp_shape[0]; ++j) {
    const float l = min(lp[j], -1e-6f);
    // 1 - e^l, by its series near 0, where the subtraction would leave few bits
    const float gap = l > -0.0625f ? -l * (1.0f + l * (1.0f / 2 + l * (1.0f / 6 + l / 24))) : 1.0f - precise::exp(l);
    const float f = clamp(l - precise::log(gap), -4.0f, 12.0f);
    const float row = j == 0 ? 0.0f : (j == 1 ? c[3] : c[4]);
    const float z = c[0] + c[1] * f + c[2] * max(f, 0.0f) + row + c[5] * clamp(head[j], -8.0f, 12.0f);
    s = s * (1.0f / (1.0f + precise::exp(-z)));
    survival[j] = s;
    run = run && isfinite(lp[j]) && isfinite(head[j]) && (j == 0 || s >= tau[j - 1]);
    n += run ? 1 : 0;
}
width[0] = max(n, 1);
