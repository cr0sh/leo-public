    // Rows x [N, K], bf16 values as bf16 or f32, as the operand of the product: y bf16 [whole tiles of 32 rows, K], zero from
    // row N = dims[0] on.
    const uint i = thread_position_in_grid.x;
    y[i] = i < uint(dims[0]) * uint(K) ? bfloat16_t(x[i]) : bfloat16_t(0.0f);
