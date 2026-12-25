# The hyper-connection mix without its coefficients

`mix_partial.metal`: Leo source, based on `kernels/omlx/v41_decode_mix_partial_b.metal`
10e30f5961043bc45e40831e5f83be72f36e8d70b0ac98cf587322ad91ae5655 (SHA-256; oMLX v0.8.4, Apache-2.0; see
../../moe_rows/PROVENANCE.md and ../../../omlx/LICENSE). It leaves out the mixing columns and the norm of the residual,
and writes only the last column of the partial sums, the norm of the mixed row. The residual after POST, the mixed row
and that norm keep their bytes.

`pair.metal`: Leo source, based on `kernels/leo/verify_fold/pair.metal` (its provenance: ../../verify_fold/PROVENANCE.md)
and, for the mixed row, on the same mix. Every threadgroup makes the mixed rows and their norms from the residual, adding
the squares in the order of the two dispatches it replaces, so its outputs keep their bytes. It has no Sinkhorn
threadgroups.
