# Loads of the grouped MoE kernels

Leo sources: measurement controls that repeat the loads of a production kernel, lane by lane and in its order, and add them up
instead of multiplying. Not used in serving. They follow these files:

| source | sha256 | used for |
|---|---|---|
| `kernels/leo/moe_grouped/up.metal` | `c1f77a64920a520172ac803bb49c4b9ca239f014a720c79a085c59d513931fb8` | `loads_grouped.metal`, `UPS` 1: the launch, work items and rows |
| `kernels/leo/moe_grouped/down.metal` | `8b9faeaf190e3eca00ce86783b4e8607fce558f95fac6cc466aac69e0e7d5ec4` | `loads_grouped.metal`, `UPS` 0: the same |
| `kernels/leo/moe_grouped/moe_grouped.h` | `61f581afe3cb11f32a9248345fcce0db63ad01aa91a17ebfbbfb0aa8f7202475` | `loads.h`: the lane layout of `fp4_rows_mnv` |

Licence: those kernels derive from oMLX; `kernels/leo/moe_grouped/PROVENANCE.md` has the upstream file, its version and its
licence.

Changed: no products, no reduction over SIMD groups, no epilogue, and no result written but the sums. One text serves both
kernels. The tests compare the sums with the inputs, so they fail when a kernel's launch or template changes, not when only the
order of its loads does: compare the hashes above then.

The `incache` controls have no file here: `controls_batch.rs` takes the production text and wraps its weight addresses with
`kernels/leo/probe/moe/control.h`.
