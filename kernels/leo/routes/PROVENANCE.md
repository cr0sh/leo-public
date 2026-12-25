# Provenance of kernels/leo/routes

Leo's own kernels for the prefill router's selection and route sort (`crates/leo-model/src/kernels/prefill_routes.rs`),
outside the recorded census. `select.metal` and `scatter.metal` are hand-written. `routes.h` repeats two scalar
functions of MLX so that a score has MLX's bits:

| | |
|---|---|
| upstream | MLX v0.33.0, https://github.com/ml-explore/mlx, commit `e3bfb83227c593f289824ee011d1e13e1f44ceb7`, MIT, Copyright © 2023-2024 Apple Inc. |
| `route_log1p` | `log1p(float)`, `mlx/backend/metal/kernels/utils.h` |
| `route_score` | `LogAddExp` with the second operand 0, `mlx/backend/metal/kernels/binary_ops.h`, then `Sqrt` (`unary_ops.h`) |

## Changes (modified by Leo)

- `log`, `exp`, `min` and `max` are called as `metal::precise::…`. MLX builds its library with `-fno-fast-math`, where
  the plain names are the precise functions; a kernel compiled from source in safe math mode gets the fast ones.
- The selection order (`route_key`) replaces `LessThan` of `mlx/backend/metal/kernels/sort.h` on the negated scores:
  the same order, NaN last and equal scores (the two zeros included) by ascending expert, as an integer.

Neither compile mode fuses a multiply and an add across these statements, and no expression here has both.
