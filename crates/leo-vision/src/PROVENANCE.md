# Provenance of the Pillow port in `resize.rs`

`resize.rs` is a Rust port, not a copy, of these parts of Pillow 13.0.0 (sdist `pillow-13.0.0.tar.gz` from PyPI):

| Upstream file | sha256 | Ported |
|---|---|---|
| `src/libImaging/Resample.c` | `880ea65963006a99e758f994673c7d51b51c26e3164be770f8299856563e9f20` | `bicubic_filter`, `precompute_coeffs`, `normalize_coeffs_8bpc`, `_ImagingResampleHorizontal_8bpc` and `_ImagingResampleVertical_8bpc` (3-band case), `ImagingResampleInner` (pass order and the row range of the first horizontal pass), `PRECISION_BITS` and the `clip8` table (as a clamp) |
| `src/PIL/ImageOps.py` | `ab8f2f995bb77b95e71e69f985ba8d1087e138e8f362a1183fc7a252c457604d` | `contain` (size choice) and `pad` (centred paste onto a filled canvas) |
| `src/PIL/Image.py` | | `Image.resize`: BICUBIC, box = the whole image, no `reducing_gap`, an unchanged size returns a copy |

Changes: only the 8-bit RGB path and the bicubic filter are kept (the recipe uses nothing else); pixels are packed
3 bytes instead of libImaging's 4; the coefficient buffers are typed (`f64`, then `i32`) rather than reused in place.
The arithmetic, its order, the f32 box and the f64 coefficients are the same.

The decoding notes in `decode.rs` (gray, palette and 16-bit PNG handling) were read from the same release's
`src/PIL/PngImagePlugin.py` (`_MODES`), `src/libImaging/Unpack.c` and `src/libImaging/Convert.c`; no code was taken.

The WebP decoding comparison uses Pillow 13.0.0's `WebPImagePlugin.py` and `_webp.c` with libwebp 1.6.0;
no code was copied from either. See `third_party/image-webp/PROVENANCE.md` for the Rust decoder and its patch.

Pillow is licensed under the MIT-CMU licence (HPND):

```
The Python Imaging Library (PIL) is

    Copyright © 1997-2011 by Secret Labs AB
    Copyright © 1995-2011 by Fredrik Lundh and contributors

Pillow is the friendly PIL fork. It is

    Copyright © 2010 by Jeffrey 'Alex' Clark and contributors

Like PIL, Pillow is licensed under the open source MIT-CMU License:

By obtaining, using, and/or copying this software and/or its associated
documentation, you agree that you have read, understood, and will comply
with the following terms and conditions:

Permission to use, copy, modify and distribute this software and its
documentation for any purpose and without fee is hereby granted,
provided that the above copyright notice appears in all copies, and that
both that copyright notice and this permission notice appear in supporting
documentation, and that the name of Secret Labs AB or the author not be
used in advertising or publicity pertaining to distribution of the software
without specific, written prior permission.

SECRET LABS AB AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS
SOFTWARE, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS.
IN NO EVENT SHALL SECRET LABS AB OR THE AUTHOR BE LIABLE FOR ANY SPECIAL,
INDIRECT OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM
LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE
OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
PERFORMANCE OF THIS SOFTWARE.
```
