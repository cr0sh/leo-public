# image-webp 0.2.5

Source: [crates.io image-webp 0.2.5](https://crates.io/crates/image-webp/0.2.5),
[image-rs/image-webp](https://github.com/image-rs/image-webp) commit
`a82237884975794e69cdeee16226ab0c7be20c6c` (from the archive's `.cargo_vcs_info.json`).
The `.crate` archive's SHA-256 is `7c8d2831f3eb9706eeac62164959a288f12c047a3c53b353c6c00d5d60eb5c7f`.
Dual-licensed MIT or Apache-2.0; see `LICENSE-MIT` and `LICENSE-APACHE`.

This directory keeps the published `Cargo.toml`, `README.md`, both licenses and `src/`.
The upstream package's lockfile and registry bookkeeping are not needed for a dependency.
The source here is already patched; Cargo uses it directly via the workspace's `[patch.crates-io]`.
To reconstruct the patched source, verify the archive checksum, extract these files, then run
`patch -d <extracted-crate> -p1 < third_party/image-webp/0001-bound-lossless-huffman-allocations.patch`
from the repository root. Retain the licenses when updating the dependency and re-audit the allocation sites.

## Local patch

The upstream `set_memory_limit` does not bound the VP8L Huffman structures. The meta entropy image can
select group indices up to 65535, and the decoder retains the groups and their lookup tables until it
is done with the stream. The patch adds `WebPDecoder::set_lossless_huffman_limit`, used for both VP8L
and lossless-compressed ALPH. It checks the heap bytes **before** allocating group storage, primary
tables (including the two-symbol form), or secondary tables. A temporary code-length lookup table
uses the same remaining budget, then returns that space when dropped; a nested entropy/transform
stream drops its tables before its caller allocates another set. Secondary tables are assembled in
8 KiB of fixed stack scratch and copied once at their actual size. An out-of-range table size returns
a decode error instead of asserting. No pixel or upsampling arithmetic changes.

The cap is for Huffman groups and lookup tables, not all allocations. Leo charges a 64 MiB Huffman
allowance up front for a lossless stream and separately bounds output, padded VP8 colour planes,
partition buffers, transform images, entropy maps and other scratch. See `crates/leo-vision/src/webp.rs`
for the per-image working-set calculation. The default vendored decoder behavior without a caller's
Huffman limit stays uncapped, as upstream.
