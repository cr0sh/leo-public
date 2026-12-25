# Patches to MLX 0.33.0

build.rs applies these with `patch -p1 -F0` to the pinned source (the GitHub archive of tag v0.33.0) before it
configures the static build. They are part of the build cache key. Nothing else in MLX is changed.

## 0001-embedded-metallib.patch

Leo binaries are installed with `cargo install`, so no `mlx.metallib` file sits next to them. MLX builds its default
library in the `metal::Device` constructor (`load_default_library` in `mlx/backend/metal/device.cpp`). Unpatched,
it searches only for a file: next to the binary, in SwiftPM bundles, and at the build tree's compile-time
`METAL_PATH`.

The patch adds one step after the existing `set_metallib_path` override. It wraps the bytes between the symbols
`leo_mlx_metallib` and `leo_mlx_metallib_end` in a `dispatch_data_t`, with a no-op destructor so nothing is copied,
and loads them with `MTL::Device::newLibrary(dispatch_data_t, NS::Error**)`. leo-mlx-sys defines those symbols:
`cpp/metallib.S` `.incbin`s the build's `mlx.metallib` into `__TEXT,__const`. If loading fails, MLX throws. It
does not fall back to a file. The file-search code after this step is left in place and is not reached.

The metallib bytes are the ones the same static build produced, so the kernels are those of a file-based load.
`tests/static_mlx.rs` checks that the embedded bytes have the sha256 build.rs recorded and that an MLX GPU op runs.

## 0002-trace-hooks.patch

Hooks for leo-mlx-sys's native timeline (`cpp/tp/timeline.h`), null unless the program sets them; while null each
site checks an atomic pointer and no trace data is collected. The sites:

- `mlx/backend/metal/device.cpp`: `CommandEncoder::commit` calls `leo_mlx_commit_hook(command_buffer, stage, ops,
  bytes)` with stage 0 right before `MTLCommandBuffer::commit` (completed handlers can still be added) and stage 1
  right after it returned. This excludes a last-resort commit on teardown if synchronization throws.
- `mlx/backend/metal/device.cpp`: `CommandEncoder::get_command_encoder`, where MLX creates every compute encoder,
  calls `leo_mlx_pass_hook(command_buffer, compute_pass_descriptor)` with a new `MTLComputePassDescriptor` of
  MLX's own dispatch type (concurrent) when the hook is set. Only when it returns true is the encoder made with
  `computeCommandEncoder(descriptor)` (Leo's compute-pass timestamps attach a counter sample buffer to it);
  otherwise, and always while the hook is null, MLX's original `computeCommandEncoder(MTL::DispatchTypeConcurrent)`
  makes it. The descriptor is released right after. No encoder or command buffer is added, split or ended.
- The encode and wait hook `leo_mlx_encode_hook(kind, command_buffer, name, t0, a, b)`, declared with its kinds in
  `mlx/backend/metal/device.h` (plus `CommandEncoder::leo_buffer_ops()`, a read of the buffer's dispatch count) and
  defined in `device.cpp`. MLX encodes on the thread that evaluates (`eval_impl` calls `gpu::eval`; command encoders
  are per thread and stream for normal streams), so every GPU-side call names the `MTLCommandBuffer` it encodes into:
  - `mlx/backend/metal/device.{h,cpp}`: each pipeline selection, explicit barrier and dispatch (also copies and
    initializers), the dispatch with whether `maybeInsertBarrier` is about to serialize it, and which limit made
    `needs_commit` end a buffer. `Device::leo_kernel_name` looks a pipeline's cache key up, also of one compiled
    before recording started;
  - `mlx/backend/metal/eval.cpp` `gpu::eval`: each primitive, with `primitive().name()`, a stamp before
    `eval_gpu` and the dispatches it added;
  - `mlx/backend/metal/fence.cpp`: the fast-fence wait and update kernels (`MLX_METAL_FAST_SYNCH=1`) with the fence
    and value; on the CPU stream, when a fence value was stored and when a fence spin returned (with its start);
  - `mlx/backend/metal/event.cpp`: on the CPU stream, when a shared-event wait returned (with its start) and when
    an event was signalled;
  - `mlx/backend/metal/device.cpp`: `CommandEncoder::end_encoding`, each `waitForFence` (an input from an earlier
    encoder, or the spin wait's wait-for-everything-in-flight rule) and the encoder's own `updateFence`. MLX
    deduplicates these waits before encoding. With tracing enabled, the patch records which fences were added
    only by the spin wait, so the hook can still distinguish them at the actual `waitForFence` call;
    `wait_event`/`signal_event`, each `encodeWait`/`encodeSignalEvent` with the event and value.
- `mlx/distributed/jaccl/jaccl.cpp`: the `all_sum` and `all_gather` tasks on the CPU communication stream call
  `leo_jaccl_trace` with the call's start and end (`mach_absolute_time`), input bytes and group size. A separate
  optional begin/end hook brackets these tasks for Instruments; it is not consulted at the RDMA packet sites.
- `mlx/distributed/jaccl/lib/jaccl/rdma.h` (`Connection`): `post_send`/`post_recv` report the interval around
  `ibv_post_send`/`ibv_post_recv` with wr_id and length; `poll` reports each completion of a poll that returned
  any (one `mach_absolute_time` per such poll, none on empty polls) with wr_id, byte_len and status. The hook
  pointer is defined in `rdma.cpp`; the new `jaccl/leo_trace.h` declares it and the event kinds.

`leo_mlx_set_buffer_limits(ops, mb)` overrides the two limits of `CommandEncoder::needs_commit` for the whole process,
so that a probe can compare settings within one launch: MLX reads its environment only once. Zero, the default, keeps
MLX's own limit. The size limit counts elements (`data_size()`), not bytes.

While no override is set, no MLX behaviour, ordering or numerics change: the hooks only read and stamp, and the pass hook
only adds stage-boundary timestamp samples to an encoder that is otherwise the one MLX makes.

## 0003-fp32-matmul.patch

MLX 0.33.0 extends Metal's `gemv_wide` to FP32 for eligible transposed products with 2–12 rows. The different
reduction order changes prefill router weights: on 2026-12-22 the reduced-model FFN reference comparison found
byte differences at 3, 5 and 11 rows. Keep the 0.32.5 dtype check in `mlx/backend/metal/matmul.cpp`'s
`gemv_wide_config`: only FP16 and BF16 may take this path. The shared check covers matmul, addmm and gathered
matmul; the kernels and the 0.33.0 half-precision dispatch stay unchanged. Recheck against
`leo-model`'s `prefill::ffn::tests::matches_omlx_bundle` before removing this patch.

## 0004-jaccl-progress-timeout.patch

JACCL mesh operations have a fixed 60 s no-progress limit. Upstream only checks whether the queue pair has
entered an error state; a silent peer can leave it healthy indefinitely. This bounds waits in completion
polling, not TCP initialization, a blocked driver call or a stopped local process. It does not cover RingGroup.

- `mesh.cpp` / `mesh.h`: record the operation, bytes and initial progress in the group's shared failure state.
  Like the mesh buffers, this assumes serialized calls on Leo's CPU communication stream. Each operation starts
  before dispatch and joins all wire workers before the next operation starts. Advancing the epoch counts as
  progress even for a connection that ended its last call on empty polls.
- `rdma.h` / `rdma.cpp`: each wire has a single polling thread and a separate cache line. A successful poll adds
  the number of completions with a relaxed load and store (no shared read-modify-write). Only the total matters,
  not publication of any buffer contents. Sample it on the existing stall path, first at 1,024 empty polls and
  then at the 100 ms queue-pair checks. A change on **any** wire restarts the interval; a local completion ends
  the empty-poll streak. Sampling can delay expiry by a query interval plus polling/scheduling time. No new
  clock read, change of posting order, data movement or arithmetic on the transferred values.
- The first timeout, post, poll, completion or queue-pair error in a mesh operation writes one diagnostic
  directly to stderr (a regular log file under the launcher) and calls `_exit(6)`. Throwing from MLX's CPU
  stream is insufficient: the scheduler records the exception and can run a later fence update, exposing
  partial output to GPU consumers. Do not wait for GPU work or run teardown on this path.

`tests/jaccl_stall.rs` runs the polling code with a fake clock and verbs in bounded children. The fake is a
separate archive member referenced only by the test. This exercises the fatal exit but not RDMA hardware,
wire dispatch, GPU fences or launcher cleanup.

## 0005-stage-hook.patch

The stage hook of the prefill operator probe (`cpp/stage.h`), null unless a probe arms it. While null, `gpu::eval` and
`Fence::update` check an atomic pointer and the encoder tests members that keep their defaults: no split, no repeat.

- `mlx/backend/metal/eval.cpp` `gpu::eval`: asks the hook before each primitive how to encode it, and tells it afterwards
  how many dispatches it took.
- `mlx/backend/metal/fence.cpp` `Fence::update`: the same around `input_coherent` and `fence_update` for the CPU stream.
- `mlx/backend/metal/device.{h,cpp}` `CommandEncoder`: ends the encoder before the first binding of a dispatch when the
  answer asks for one per stage and the stage changed; and issues a dispatch again, behind a buffer barrier and with the
  bindings it left. An output that is also an input of the dispatch goes to a scratch buffer then, so that every repeat
  does the same work and none changes a value. A dispatch that binds a raw buffer (fences, the transport) is never
  repeated. Repeats do not count toward the commit limit.

## 0006-jaccl-two-wire-logits.patch

The size from which a mesh operation is split over all wires (`MESH_MULTI_WIRE_MIN_BYTES` in `mesh_impl.h`, used only
by `MeshGroup::split_wires`): 258,560 bytes per rank instead of 524,288. That is one row of a rank's half of the logits
(64,640 fp32 values), the smallest message meant to take both links. Unpatched, the gather of a two-row verify (517,120
bytes) runs on one. The split is by element, so an `all_sum` still adds the ranks' values in the same order and no bits
change. Each wire keeps its own polling thread and the 60 s progress limit of 0004.

The messages from 258,560 to 524,287 bytes per rank with two ranks and Flash-1214, which now take both wires:

| message | bytes per rank | when |
|---|---|---|
| logits `all_gather` (`head::project`, the verify's `head::gather`, the draft's `head_rows`) | 258,560 per row | one or two rows in a call: a plain step, a verify, a draft pass |
| `all_sum` of a prefill half-layer | 10,240 per row | slices, tails and batched parts of 26 to 51 rows; the joint MoE sum of a batched pass of so many rows |
| `all_gather` of a split index selection | 4 per id, at most 512 ids per padded row | parts of 128 to 255 rows: chunks of 256 to 510 rows on the candidate layers, a prompt's first chunk from 359 rows (below 505 keys a row selects fewer ids); on the full-scan layers chunks of 256 to 448 rows (parts of 128 to 224) once they hold more than one of the reference's query groups: from 65,537 visible keys at 256 rows, from 37,450 at 448 |
| `all_gather` of an Engram table's weights, split prefill | 256 per row of the larger share | 1,010 to 2,047 rows: chunks from about 85 tokens (at most 24 ids per token, half per rank) |
| `all_gather` of their scales | 32 per row of the larger share | 8,080 to 16,383 rows: chunks from about 674 tokens |

No other message has such a size. The sums of decode, verify and draft never reach JACCL (`Tp::sum_partial` cuts them into
TpAllSum dispatches of at most 32 rows), each rank reads their Engram rows from its own file, batched or not, and the votes
and digests are small (a prefix vote has 36 bytes per block of 4,096 tokens, 9,252 at 1,048,576 tokens).
`leo-rank jaccl-bench` times these sizes. With one device every size runs as it does below the limit with two, so
`--rdma-dev rdma_en4` gives the unpatched path of the sizes above. Measurements: docs/design.md section 6, "One-stream
verify head".
