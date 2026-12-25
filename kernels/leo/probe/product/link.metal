    // y = x (words), readable only after `prev` and `also` were written: one dispatch that makes a chain of a kernel's
    // calls. `zero` is 0. A thread copies four words. No casts of the inputs: MLX binds fewer than eight values as
    // constant, more as device memory.
    const uint i = thread_position_in_grid.x * 4, n = uint(x_shape[0]);
    const uint none = (uint(prev[0] != 0) | uint(also[0] != 0)) & zero[0];
    if (i + 4 <= n) *(device uint4*)(y + i) = uint4(x[i], x[i + 1], x[i + 2], x[i + 3]) ^ uint4(none);
    else for (uint j = i; j < n; ++j) y[j] = x[j] ^ none;
