//! A converted tensor's recipe and its byte stream: aligned F_NOCACHE preads of the HF files through a per-thread
//! bounce buffer, transformed (row/column slices, scale row repeat, the FP8 dequant) and pushed to a [`Sink`] in
//! output order with bounded memory (never a whole stacked expert tensor).

use std::cell::RefCell;
use std::fs::File;
use std::ops::Range;
use std::os::unix::fs::FileExt;

use anyhow::{Context, Result, anyhow, bail, ensure};
use sha2::{Digest, Sha256};

use super::{Axis, Checkpoint, OutPart, Output, SrcRef, dtype_size};
use crate::format::{PAGE, rup};

/// Where a recipe's bytes go, in output order. Puts are at most [`OUT_CHUNK`] bytes, except whole chunks of a
/// plain copy (up to the bounce size).
pub trait Sink {
    fn put(&mut self, bytes: &[u8]) -> Result<()>;
}

/// Writes into a byte slice (a tensor's extent in the segment); refuses to overflow it.
pub struct SliceSink<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> SliceSink<'a> {
    pub fn new(buf: &'a mut [u8]) -> Self {
        SliceSink { buf, pos: 0 }
    }

    /// Bytes written so far.
    pub fn written(&self) -> usize {
        self.pos
    }
}

impl Sink for SliceSink<'_> {
    fn put(&mut self, b: &[u8]) -> Result<()> {
        let end = self.pos + b.len();
        ensure!(
            end <= self.buf.len(),
            "sink overflow: {end} > {}",
            self.buf.len()
        );
        self.buf[self.pos..end].copy_from_slice(b);
        self.pos = end;
        Ok(())
    }
}

/// SHA-256 of the bytes put.
#[derive(Default)]
pub struct HashSink {
    h: Sha256,
    n: u64,
}

impl HashSink {
    pub fn new() -> Self {
        Self::default()
    }

    /// Bytes hashed so far.
    pub fn len(&self) -> u64 {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn update(&mut self, b: &[u8]) {
        self.h.update(b);
        self.n += b.len() as u64;
    }
    pub fn finish(self) -> [u8; 32] {
        self.h.finalize().into()
    }
}

impl Sink for HashSink {
    fn put(&mut self, b: &[u8]) -> Result<()> {
        self.update(b);
        Ok(())
    }
}

/// Gathered output is handed to the sink in pieces of this size.
pub const OUT_CHUNK: usize = 4 << 20;
/// The pread bounce buffer per thread.
const BOUNCE: usize = 8 << 20;
/// Sources read whole (scales repeated by row) are at most this large.
const SMALL: u64 = 64 << 20;

/// One piece of a recipe's output: rows `rows` of a part's output view (`cols` of each row: bytes for `Bytes`,
/// elements for `Dequant`).
#[derive(Clone, Debug)]
struct Piece {
    part: OutPart,
    rows: Range<u64>,
    cols: Range<u64>,
}

/// How to produce one segment tensor of one rank from the HF files.
#[derive(Clone, Debug)]
pub struct Recipe {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub nbytes: u64,
    /// The HF files it reads, in first-use order.
    pub sources: Vec<String>,
    pieces: Vec<Piece>,
}

/// The kinds of recipe, for summaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    /// One source, whole.
    Copy,
    /// One source, a row range or a column range of each row.
    Slice,
    /// FP8 block scales, rows repeated 32 times.
    RepeatScaleRows,
    /// Experts stacked on a new first axis.
    StackExperts,
    /// FP8 to BF16.
    DequantFp8Bf16,
}

impl Recipe {
    pub(crate) fn new(o: &Output, rank: u64, size: u64) -> Result<Recipe> {
        let es = dtype_size(&o.dtype).ok_or_else(|| anyhow!("{}: dtype {}", o.name, o.dtype))?;
        let stacked = o.stacked;
        let per = if stacked { &o.shape[1..] } else { &o.shape[..] };
        ensure!(
            !stacked || o.shape[0] == o.parts.len() as u64,
            "{}: {} parts for {} experts",
            o.name,
            o.parts.len(),
            o.shape[0]
        );
        // the output view of one part, as SrcRef views a source: rows of the last axis (a 1-D tensor: rows of one
        // element; a scalar: one row)
        let (rows, row_elems) = match per.len() {
            0 => (1, 1),
            1 => (per[0], 1),
            n => (per[..n - 1].iter().product(), per[n - 1]),
        };
        let mut shape = o.shape.clone();
        let (out_rows, out_cols) = match o.slice {
            None => (0..rows, 0..row_elems),
            Some(ax) => {
                let (axis, len) = match ax {
                    Axis::First if per.len() == 1 => (o.shape.len() - 1, rows),
                    Axis::Rows if per.len() == 2 => (o.shape.len() - 2, rows),
                    Axis::Cols if per.len() >= 2 => (o.shape.len() - 1, row_elems),
                    _ => bail!("{}: cannot slice {:?} of shape {:?}", o.name, ax, o.shape),
                };
                ensure!(
                    len % size == 0,
                    "{}: axis {axis} of {:?} does not split in {size}",
                    o.name,
                    o.shape
                );
                let part = len / size;
                shape[axis] = part;
                let r = rank * part..(rank + 1) * part;
                if ax == Axis::Cols {
                    (0..rows, r)
                } else {
                    (r, 0..row_elems)
                }
            }
        };
        let mut pieces = Vec::new();
        let mut sources: Vec<String> = Vec::new();
        let mut add_src = |s: &SrcRef| {
            if !sources.contains(&s.file) {
                sources.push(s.file.clone());
            }
        };
        for p in &o.parts {
            match p {
                OutPart::Bytes { src, row_div, .. } => {
                    ensure!(
                        src.row_bytes == row_elems * es,
                        "{}: source {} rows of {} bytes, output rows of {} bytes",
                        o.name,
                        src.key,
                        src.row_bytes,
                        row_elems * es
                    );
                    ensure!(
                        rows == if *row_div == 1 {
                            src.rows
                        } else {
                            (src.rows * row_div).min(rows)
                        } && rows.div_ceil(*row_div) <= src.rows,
                        "{}: {} rows from {} source rows of {}",
                        o.name,
                        rows,
                        src.rows,
                        src.key
                    );
                    add_src(src);
                    pieces.push(Piece {
                        part: p.clone(),
                        rows: out_rows.clone(),
                        cols: out_cols.start * es..out_cols.end * es,
                    });
                }
                OutPart::Dequant { w, s } => {
                    ensure!(es == 2, "{}: dequant to {}", o.name, o.dtype);
                    ensure!(
                        w.rows == rows
                            && w.row_bytes == row_elems
                            && s.rows == rows.div_ceil(32)
                            && s.row_bytes * 32 == row_elems,
                        "{}: dequant of {} rows x {} from {}/{}",
                        o.name,
                        rows,
                        row_elems,
                        w.key,
                        s.key
                    );
                    ensure!(s.rows * s.row_bytes <= SMALL, "{}: scale too large", s.key);
                    add_src(w);
                    add_src(s);
                    pieces.push(Piece {
                        part: p.clone(),
                        rows: out_rows.clone(),
                        cols: out_cols.clone(),
                    });
                }
            }
        }
        let nbytes = shape.iter().product::<u64>() * es;
        let sum: u64 = pieces.iter().map(Piece::nbytes).sum();
        ensure!(
            sum == nbytes,
            "{}: pieces make {sum} bytes, the shape {nbytes}",
            o.name
        );
        Ok(Recipe {
            name: o.name.clone(),
            dtype: o.dtype.clone(),
            shape,
            nbytes,
            sources,
            pieces,
        })
    }

    /// What kind of conversion it is.
    pub fn kind(&self) -> Kind {
        if self.pieces.len() > 1 {
            return Kind::StackExperts;
        }
        let p = &self.pieces[0];
        match &p.part {
            OutPart::Dequant { .. } => Kind::DequantFp8Bf16,
            OutPart::Bytes { row_div, .. } if *row_div > 1 => Kind::RepeatScaleRows,
            OutPart::Bytes { src, .. } => {
                if p.rows == (0..src.rows) && p.cols == (0..src.row_bytes) {
                    Kind::Copy
                } else {
                    Kind::Slice
                }
            }
        }
    }

    /// Streams the tensor's bytes, in order, into `sink`: exactly `nbytes` of them.
    pub fn write(&self, ck: &Checkpoint, sink: &mut dyn Sink) -> Result<()> {
        let mut out = Out {
            sink,
            buf: Vec::new(),
            n: 0,
        };
        for p in &self.pieces {
            p.write(ck, &mut out).with_context(|| self.name.clone())?;
        }
        out.flush()?;
        ensure!(
            out.n == self.nbytes,
            "{}: wrote {} bytes, not {}",
            self.name,
            out.n,
            self.nbytes
        );
        Ok(())
    }
}

impl Piece {
    fn nbytes(&self) -> u64 {
        let n = (self.rows.end - self.rows.start) * (self.cols.end - self.cols.start);
        match self.part {
            OutPart::Dequant { .. } => 2 * n,
            OutPart::Bytes { .. } => n,
        }
    }

    fn write(&self, ck: &Checkpoint, out: &mut Out) -> Result<()> {
        match &self.part {
            OutPart::Bytes {
                src,
                row_div,
                scale,
            } => {
                let check = |b: &[u8]| -> Result<()> {
                    if *scale && b.contains(&255) {
                        bail!("NaN E8M0 scale in {}", src.key);
                    }
                    Ok(())
                };
                let rb = src.row_bytes;
                if *row_div > 1 {
                    let all = read_small(ck, src)?;
                    for i in self.rows.clone() {
                        let r = (i / row_div * rb) as usize;
                        let b = &all[r + self.cols.start as usize..r + self.cols.end as usize];
                        check(b)?;
                        out.put(b)?;
                    }
                    return Ok(());
                }
                let full = self.cols == (0..rb);
                let (c0, c1) = (self.cols.start, self.cols.end);
                stream(
                    ck,
                    &src.file,
                    src.start + self.rows.start * rb,
                    (self.rows.end - self.rows.start) * rb,
                    &mut |p, b| {
                        if full {
                            check(b)?;
                            return out.put(b);
                        }
                        // the kept bytes of every row this chunk touches
                        let end = p + b.len() as u64;
                        let mut q = p;
                        while q < end {
                            let rs = q / rb * rb;
                            let (a, e) = (q.max(rs + c0), end.min(rs + c1));
                            if a < e {
                                let s = &b[(a - p) as usize..(e - p) as usize];
                                check(s)?;
                                out.put(s)?;
                            }
                            q = rs + rb;
                        }
                        Ok(())
                    },
                )
            }
            OutPart::Dequant { w, s } => {
                let scales = read_small(ck, s)?;
                if scales.contains(&255) {
                    bail!("NaN E8M0 scale in {}", s.key);
                }
                let cols = w.row_bytes;
                let (c0, c1) = (self.cols.start, self.cols.end);
                let r0 = self.rows.start;
                let mut tmp: Vec<u8> = Vec::with_capacity(OUT_CHUNK);
                stream(
                    ck,
                    &w.file,
                    w.start + r0 * cols,
                    (self.rows.end - r0) * cols,
                    &mut |p, b| {
                        tmp.clear();
                        for (j, &x) in b.iter().enumerate() {
                            let q = p + j as u64;
                            let (r, c) = (r0 + q / cols, q % cols);
                            if c < c0 || c >= c1 {
                                continue;
                            }
                            let sc = scales[((r / 32) * s.row_bytes + c / 32) as usize];
                            tmp.extend_from_slice(&dequant_e4m3(x, sc).to_le_bytes());
                        }
                        out.put(&tmp)
                    },
                )
            }
        }
    }
}

/// One FP8 E4M3 value `w` times its E8M0 block scale `s`, as BF16 bits, exactly as MLX 0.33.0's
/// `mx.dequantize(mode="mxfp8", group_size=32)` with a BF16 output (`fp_dequantize`: `bfloat(float(e8m0) *
/// float(e4m3))`) followed by `astype(bfloat16)`:
/// - E4M3 (bias 7, no infinities): `(-1)^s * 2^(e-7) * (1 + m/8)`, subnormal `(-1)^s * 2^-6 * m/8`; `0x7f`/`0xff`
///   are NaN and give the quiet BF16 NaN of their sign (`0x7fc0`/`0xffc0`).
/// - E8M0: `2^(s-127)`; `s == 0` is `2^-127`, `s == 255` NaN (refused before this is called; `0x7fc0` here).
/// - The product is formed in f32 (exact: at most 4 significant bits, smallest `2^-136`; it overflows to infinity
///   above f32's range) and rounded to BF16 to nearest even.
///
/// For normal BF16 results the product is exact, so any rounding mode agrees. DeepSeek-V4.1-Flash-1017's 43 `wo_a`
/// tensors (40 target layers dequantized on the GPU, 3 draft stages on the CPU by the earlier export) have scale bytes
/// 114..=119 and no NaN codes, so all their results are normal or zero; converted here, they equal the legacy
/// segment's bit for bit (both ranks' content_sha256). Subnormal BF16 results (below `2^-126`, only with scale bytes
/// below 10) keep IEEE rounding here; a GPU that flushed denormals would give zero there.
pub fn dequant_e4m3(w: u8, s: u8) -> u16 {
    if s == 255 {
        return 0x7fc0;
    }
    if w & 0x7f == 0x7f {
        return 0x7fc0 | (u16::from(w & 0x80) << 8);
    }
    let sign = if w & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let (e, m) = ((w >> 3) & 0xf, w & 7);
    let v = if e == 0 {
        sign * (m as f32 / 8.0) * 2f32.powi(-6)
    } else {
        sign * (1.0 + m as f32 / 8.0) * 2f32.powi(e as i32 - 7)
    };
    let scale = f32::from_bits(if s == 0 {
        0x0040_0000
    } else {
        (s as u32) << 23
    });
    f32_to_bf16(v * scale)
}

/// f32 to BF16 bits, round to nearest even (MLX's `float_to_bfloat_bits`); a NaN stays a quiet NaN with its sign.
pub fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// Gathers small puts into [`OUT_CHUNK`] pieces.
struct Out<'a> {
    sink: &'a mut dyn Sink,
    buf: Vec<u8>,
    n: u64,
}

impl Out<'_> {
    fn put(&mut self, b: &[u8]) -> Result<()> {
        self.n += b.len() as u64;
        if self.buf.is_empty() && b.len() >= OUT_CHUNK {
            return self.sink.put(b);
        }
        if self.buf.len() + b.len() > OUT_CHUNK {
            self.flush()?;
        }
        if b.len() >= OUT_CHUNK {
            return self.sink.put(b);
        }
        if self.buf.capacity() == 0 {
            self.buf.reserve(OUT_CHUNK);
        }
        self.buf.extend_from_slice(b);
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        if !self.buf.is_empty() {
            self.sink.put(&self.buf)?;
            self.buf.clear();
        }
        Ok(())
    }
}

/// A PAGE-aligned buffer.
struct Aligned {
    p: *mut u8,
    layout: std::alloc::Layout,
}

impl Aligned {
    fn new(len: usize) -> Self {
        let layout =
            std::alloc::Layout::from_size_align(len, PAGE as usize).expect("bounce layout");
        // SAFETY: layout has a nonzero size.
        let p = unsafe { std::alloc::alloc_zeroed(layout) };
        if p.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Aligned { p, layout }
    }

    fn slice(&mut self, len: usize) -> &mut [u8] {
        assert!(len <= self.layout.size());
        // SAFETY: p is valid and initialized (zeroed) for layout.size() bytes, and borrowed mutably with self.
        unsafe { std::slice::from_raw_parts_mut(self.p, len) }
    }
}

impl Drop for Aligned {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout in new.
        unsafe { std::alloc::dealloc(self.p, self.layout) }
    }
}

thread_local! {
    static BOUNCE_BUF: RefCell<Option<Aligned>> = const { RefCell::new(None) };
}

/// Reads `[start, start + len)` of `file` in order with 16 KiB aligned preads (offset, length and buffer) into this
/// thread's bounce buffer, calling `f(offset into the range, bytes)` for each piece.
fn stream(
    ck: &Checkpoint,
    file: &str,
    start: u64,
    len: u64,
    f: &mut dyn FnMut(u64, &[u8]) -> Result<()>,
) -> Result<()> {
    let fd = ck.fd(file)?;
    BOUNCE_BUF.with(|cell| {
        let mut slot = cell.borrow_mut();
        let buf = slot.get_or_insert_with(|| Aligned::new(BOUNCE));
        let (s, e) = (start, start + len);
        let mut pos = s & !(PAGE - 1);
        while pos < e {
            let k = rup(e - pos, PAGE).min(BOUNCE as u64);
            let b = buf.slice(k as usize);
            let r = read_full(fd, b, pos).with_context(|| format!("pread {file} at {pos}"))? as u64;
            let (a, z) = (pos.max(s), (pos + r).min(e));
            if r < k && z < e {
                bail!("{file}: short read {r} at {pos} (the file is shorter than its header says)");
            }
            if z > a {
                f(a - s, &b[(a - pos) as usize..(z - pos) as usize])?;
            }
            pos += k;
        }
        Ok(())
    })
}

/// pread until `b` is full or EOF.
fn read_full(fd: &File, b: &mut [u8], pos: u64) -> std::io::Result<usize> {
    let mut n = 0;
    while n < b.len() {
        match fd.read_at(&mut b[n..], pos + n as u64) {
            Ok(0) => break,
            Ok(r) => n += r,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(n)
}

/// A small source tensor, whole.
fn read_small(ck: &Checkpoint, s: &SrcRef) -> Result<Vec<u8>> {
    let n = s.rows * s.row_bytes;
    ensure!(
        n <= SMALL,
        "{}: {n} bytes is too large to read whole",
        s.key
    );
    let mut v = Vec::with_capacity(n as usize);
    stream(ck, &s.file, s.start, n, &mut |_, b| {
        v.extend_from_slice(b);
        Ok(())
    })?;
    Ok(v)
}
