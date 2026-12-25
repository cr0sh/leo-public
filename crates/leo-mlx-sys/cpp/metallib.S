// MLX's default library (mlx.metallib of the static MLX build, build.rs), embedded in the executable. MLX loads it
// from memory (mlx-patches/0001-embedded-metallib.patch); leo-mlx-sys's lib.rs reads it for its sha256 check.
// LEO_MLX_METALLIB is the metallib's path, a quoted string (build.rs).
  .section __TEXT,__const
  .globl _leo_mlx_metallib
  .globl _leo_mlx_metallib_end
  .p2align 4
_leo_mlx_metallib:
  .incbin LEO_MLX_METALLIB
_leo_mlx_metallib_end:
