
// An activation operand written by the kernel that computes its act_quant values (mix.metal, mid.metal, merge.metal),
// appended to native_proj.h: the bytes pack.metal gives for the same values.

namespace leo_native {

// Lane `lane`'s value v = act_quant_value(..) of the call's row `row` of `rows`, column d, as code y [32, X] and scale
// byte ys [32, X / 32]; the call's last row also writes the padding past it. One simdgroup per 32 columns, all lanes.
// The scale comes from v, as in pack.metal: a group whose largest value act_quant rounds down to 224 at its own scale s
// has scale s / 2 here and doubled codes. The same values, other bytes.
inline void store_operand(device uchar* y, device uchar* ys, int X, int row, int rows, int d, uint lane, float v) {
    const bool bad = simd_any(non_finite(v));   // simd_max may drop a NaN
    const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
    const uchar sign = uchar((as_type<uint>(v) >> 31) << 7);
    y[row * X + d] = bad ? uchar(0) : uchar(sign | e4m3_code(round_e4m3(abs(v) / s)));
    if (lane == 0) ys[(row * X + d) / 32] = bad ? NAN_SCALE : scale_byte(s);
    if (row != rows - 1) return;
    for (int r = rows; r < ROWS; ++r) {
        y[r * X + d] = 0;
        if (lane == 0) ys[(r * X + d) / 32] = PAD_SCALE;
    }
}

}  // namespace leo_native
