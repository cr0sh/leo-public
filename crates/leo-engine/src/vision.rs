//! Image spans of a request: projected embedding rows that replace the token embeddings at fixed absolute positions
//! of the prefilled context.
//!
//! Two kinds of value, kept apart so a computed projection can be reused wherever the same image appears:
//! - [`ImageSpan`]: where — a half-open absolute position range `start..start + rows` and an opaque 32-byte
//!   identity the caller derives (image content and the encoding recipe); [`ImageLayout`] is a checked, ordered set
//!   of them for a context of a given length;
//! - [`ProjectedRows`]: what — `rows` rows of [`ROW_WIDTH`] little-endian BF16 values, immutable and independent of
//!   position, shared behind an `Arc` (a clone copies no bytes).
//!
//! [`ImageSpans`] binds a layout to one buffer per span. Every row of a span is a projected row, including any
//! learned start, newline or end rows of the image: this module knows nothing of placeholder tokens or image grids.
//! The caller gives the exclusive position bound the spans must end within (today the prefilled length,
//! `prompt.len() - 1`).
//!
//! The control channel carries a bound set as one binary frame ([`crate::control::Conn::send_admitted_image`]). The
//! bounds here make that frame fit [`MAX_FRAME`], so a layout is refused before any row is allocated.

use std::fmt;
use std::sync::Arc;

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::Event;
use crate::control::{IMAGE_FRAME_HEADER, IMAGE_SPAN_BYTES, MAX_FRAME};

/// Values per projected row (the model's hidden size).
pub const ROW_WIDTH: usize = 5120;
/// Bytes per projected row: [`ROW_WIDTH`] BF16 values.
pub const ROW_BYTES: usize = ROW_WIDTH * 2;
/// The most rows one image span may have (the largest image the reference encodes, start, newline and end rows
/// included).
pub const MAX_IMAGE_ROWS: u32 = 1024;
/// Per-rank budget for projected row buffers held by the engine, distinct from the transport frame limit.
pub const MAX_LIVE_IMAGE_BYTES: u64 = 64 << 20;

/// Where an image's projected rows go: positions `start..start + rows` of the context.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ImageSpan {
    pub start: u32,
    pub rows: u32,
    /// Opaque to Leo: the caller's digest of the image content and the recipe that projected it.
    pub identity: [u8; 32],
}

impl ImageSpan {
    /// The exclusive end position, None on overflow.
    pub fn end(&self) -> Option<u32> {
        self.start.checked_add(self.rows)
    }
}

/// Immutable projected rows of one image: `rows` × [`ROW_BYTES`] bytes, row-major, little-endian BF16. Cheap to
/// clone (shared); position-independent, so one buffer can be bound at any start.
#[derive(Clone)]
pub struct ProjectedRows {
    rows: u32,
    bytes: Arc<Vec<u8>>,
}

impl ProjectedRows {
    /// Takes `bytes` without copying; it must hold exactly `rows` × [`ROW_BYTES`] bytes, `rows` in
    /// 1..=[`MAX_IMAGE_ROWS`].
    pub fn new(rows: u32, bytes: Vec<u8>) -> Result<Self> {
        ensure!(rows > 0, "projected rows: zero rows");
        ensure!(
            rows <= MAX_IMAGE_ROWS,
            "projected rows: {rows} rows, more than {MAX_IMAGE_ROWS}"
        );
        let want = u64::from(rows) * ROW_BYTES as u64;
        ensure!(
            bytes.len() as u64 == want,
            "projected rows: {} bytes for {rows} rows, expected {want}",
            bytes.len()
        );
        Ok(ProjectedRows {
            rows,
            bytes: Arc::new(bytes),
        })
    }

    pub fn rows(&self) -> u32 {
        self.rows
    }

    /// The raw row bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Payload length in bytes.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Always false (a buffer holds at least one row); for clippy's `len` convention.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// The heap bytes this buffer keeps alive (its capacity), for cache accounting; shared by every clone.
    pub fn heap_bytes(&self) -> usize {
        self.bytes.capacity()
    }

    /// Whether `other` is a clone of this buffer (same allocation).
    pub fn ptr_eq(&self, other: &ProjectedRows) -> bool {
        Arc::ptr_eq(&self.bytes, &other.bytes)
    }
}

impl fmt::Debug for ProjectedRows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProjectedRows")
            .field("rows", &self.rows)
            .field("bytes", &self.bytes.len())
            .finish()
    }
}

/// The length of the image frame body that carries `spans` spans holding `rows` rows in total.
pub(crate) fn frame_body_len(spans: u64, rows: u64) -> u64 {
    IMAGE_FRAME_HEADER as u64 + spans * IMAGE_SPAN_BYTES as u64 + rows * ROW_BYTES as u64
}

/// A checked set of image spans for a context whose positions are `0..ctx_len`: nonempty, each span of 1 to
/// [`MAX_IMAGE_ROWS`] rows, ordered by start and not overlapping (adjacent spans and repeated identities are fine),
/// every span ending at or before `ctx_len`, and the whole set, with its rows, small enough for one control frame
/// ([`MAX_FRAME`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageLayout {
    ctx_len: u32,
    spans: Vec<ImageSpan>,
}

impl ImageLayout {
    /// `ctx_len` is the exclusive position bound the caller allows (today the prefilled length, `prompt.len() - 1`).
    pub fn new(ctx_len: u32, spans: Vec<ImageSpan>) -> Result<Self> {
        ensure!(!spans.is_empty(), "image layout: no spans");
        let mut prev_end = 0u32;
        let mut rows = 0u64;
        for (i, s) in spans.iter().enumerate() {
            ensure!(s.rows > 0, "image span {i}: zero rows");
            ensure!(
                s.rows <= MAX_IMAGE_ROWS,
                "image span {i}: {} rows, more than {MAX_IMAGE_ROWS}",
                s.rows
            );
            let Some(end) = s.end() else {
                bail!(
                    "image span {i}: start {} + rows {} overflows",
                    s.start,
                    s.rows
                );
            };
            ensure!(
                end <= ctx_len,
                "image span {i}: ends at {end}, past the context of {ctx_len}"
            );
            ensure!(
                i == 0 || s.start >= prev_end,
                "image span {i}: starts at {}, before the previous span's end {prev_end}",
                s.start
            );
            prev_end = end;
            rows += u64::from(s.rows);
        }
        let len = frame_body_len(spans.len() as u64, rows);
        ensure!(
            len <= MAX_FRAME as u64,
            "image layout: {} spans of {rows} rows need {len} bytes, more than {MAX_FRAME}",
            spans.len()
        );
        Ok(ImageLayout { ctx_len, spans })
    }

    pub fn ctx_len(&self) -> u32 {
        self.ctx_len
    }

    pub fn spans(&self) -> &[ImageSpan] {
        &self.spans
    }

    /// Rows over all spans.
    pub fn total_rows(&self) -> u64 {
        self.spans.iter().map(|s| u64::from(s.rows)).sum()
    }

    /// Row bytes over all spans.
    pub fn payload_bytes(&self) -> u64 {
        self.total_rows() * ROW_BYTES as u64
    }

    /// The length of the control frame body that carries this layout with its rows.
    pub(crate) fn frame_body_len(&self) -> u64 {
        frame_body_len(self.spans.len() as u64, self.total_rows())
    }
}

/// An [`ImageLayout`] with one [`ProjectedRows`] per span, of the span's row count.
#[derive(Clone, Debug)]
pub struct ImageSpans {
    layout: ImageLayout,
    rows: Vec<ProjectedRows>,
}

impl ImageSpans {
    pub fn new(layout: ImageLayout, rows: Vec<ProjectedRows>) -> Result<Self> {
        ensure!(
            rows.len() == layout.spans.len(),
            "image spans: {} buffers for {} spans",
            rows.len(),
            layout.spans.len()
        );
        for (i, (s, r)) in layout.spans.iter().zip(&rows).enumerate() {
            ensure!(
                s.rows == r.rows(),
                "image span {i}: {} rows, its buffer holds {}",
                s.rows,
                r.rows()
            );
        }
        Ok(ImageSpans { layout, rows })
    }

    pub fn layout(&self) -> &ImageLayout {
        &self.layout
    }

    pub fn spans(&self) -> &[ImageSpan] {
        &self.layout.spans
    }

    /// The buffers, in span order.
    pub fn rows(&self) -> &[ProjectedRows] {
        &self.rows
    }

    /// Each span with its rows, in order.
    pub fn iter(&self) -> impl Iterator<Item = (&ImageSpan, &ProjectedRows)> {
        self.layout.spans.iter().zip(&self.rows)
    }

    /// The heap bytes the buffers keep alive (a buffer bound twice counts twice), for admission accounting.
    pub fn heap_bytes(&self) -> u64 {
        self.rows.iter().map(|r| r.heap_bytes() as u64).sum()
    }
}

/// The error message of an image request whose prefix hit does not cover the image spans it sent without rows
/// ([`ImageRequest::row_floor`]): nothing ran and nothing was reported before it; the caller resubmits the same
/// request once with every span's rows ([`ImageRequest::full`]). Test for it with [`is_rows_needed`].
pub const ROWS_NEEDED: &str =
    "image rows needed: the prefix cache does not cover the spans sent without rows";

/// Whether `event` is the [`ROWS_NEEDED`] error.
pub fn is_rows_needed(event: &Event) -> bool {
    matches!(event, Event::Error { msg, .. } if msg == ROWS_NEEDED)
}

/// An image request's images: the full layout (every span's position and identity, which the prefix cache keys on
/// and the model masks by), and the projected rows of a subset of its spans (any, all, or none).
///
/// A span needs its rows only when the request computes or replays one of its positions. With a prefix hit of `P`
/// tokens and the model's lookback `L` ([`crate::StepModel::image_row_lookback`]), that is every span ending after
/// `P - L` (every span on a cold start). [`ImageRequest::row_floor`] is the smallest hit the rows sent allow.
#[derive(Clone, Debug)]
pub struct ImageRequest {
    layout: ImageLayout,
    rows: Option<ImageSpans>,
}

impl ImageRequest {
    /// `rows`, when given, must bind spans of `layout` (the same start, rows and identity, in order) for the same
    /// context bound.
    pub fn new(layout: ImageLayout, rows: Option<ImageSpans>) -> Result<Self> {
        if let Some(rows) = &rows {
            check_subset(&layout, rows.layout())?;
        }
        Ok(ImageRequest { layout, rows })
    }

    /// Every span with its rows.
    pub fn full(spans: ImageSpans) -> Self {
        ImageRequest {
            layout: spans.layout().clone(),
            rows: Some(spans),
        }
    }

    pub fn layout(&self) -> &ImageLayout {
        &self.layout
    }

    /// The spans sent with rows, if any.
    pub fn rows(&self) -> Option<&ImageSpans> {
        self.rows.as_ref()
    }

    /// The heap bytes of the rows present.
    pub fn heap_bytes(&self) -> u64 {
        self.rows.as_ref().map_or(0, ImageSpans::heap_bytes)
    }

    /// The smallest prefix hit the rows sent allow: the largest `end + lookback` over the spans sent without rows, 0
    /// when every span has its rows.
    pub fn row_floor(&self, lookback: usize) -> usize {
        row_floor(
            self.layout.spans(),
            self.rows.as_ref().map(ImageSpans::layout),
            lookback,
        )
    }
}

/// [`ImageRequest::row_floor`] of a layout's `spans` and the layout of the rows present.
pub(crate) fn row_floor(
    spans: &[ImageSpan],
    present: Option<&ImageLayout>,
    lookback: usize,
) -> usize {
    let present = present.map_or(&[][..], ImageLayout::spans);
    spans
        .iter()
        .filter(|s| !present.contains(s))
        .map(|s| s.start as usize + s.rows as usize + lookback)
        .max()
        .unwrap_or(0)
}

/// Checks that `sub`'s spans are spans of `layout`, in order, for the same context bound.
pub(crate) fn check_subset(layout: &ImageLayout, sub: &ImageLayout) -> Result<()> {
    ensure!(
        sub.ctx_len() == layout.ctx_len(),
        "image rows for a context of {}, the layout's is {}",
        sub.ctx_len(),
        layout.ctx_len()
    );
    let mut all = layout.spans().iter();
    for (i, s) in sub.spans().iter().enumerate() {
        ensure!(
            all.any(|l| l == s),
            "image rows span {i} (start {}, {} rows) is not a span of the layout",
            s.start,
            s.rows
        );
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    fn span(start: u32, rows: u32, id: u8) -> ImageSpan {
        ImageSpan {
            start,
            rows,
            identity: [id; 32],
        }
    }

    /// Rows whose bytes count up from `seed`, so two buffers differ.
    fn rows(n: u32, seed: u8) -> ProjectedRows {
        let bytes = (0..n as usize * ROW_BYTES)
            .map(|i| (i as u8).wrapping_add(seed))
            .collect();
        ProjectedRows::new(n, bytes).unwrap()
    }

    fn err(r: Result<ImageLayout>) -> String {
        format!("{:#}", r.unwrap_err())
    }

    #[test]
    fn layouts_accept_ordered_adjacent_and_repeated_spans() {
        let l = ImageLayout::new(100, vec![span(0, 3, 1), span(3, 2, 1), span(10, 90, 2)]).unwrap();
        assert_eq!(l.ctx_len(), 100);
        assert_eq!(l.total_rows(), 95);
        assert_eq!(l.payload_bytes(), 95 * ROW_BYTES as u64);
        // A span may end exactly at the bound.
        ImageLayout::new(5, vec![span(4, 1, 0)]).unwrap();
    }

    #[test]
    fn layouts_refuse_bad_boundaries() {
        assert!(err(ImageLayout::new(10, vec![])).contains("no spans"));
        assert!(err(ImageLayout::new(10, vec![span(2, 0, 1)])).contains("zero rows"));
        assert!(err(ImageLayout::new(10, vec![span(8, 3, 1)])).contains("past the context"));
        assert!(err(ImageLayout::new(10, vec![span(10, 1, 1)])).contains("past the context"));
        assert!(err(ImageLayout::new(0, vec![span(0, 1, 1)])).contains("past the context"));
        assert!(err(ImageLayout::new(u32::MAX, vec![span(u32::MAX, 1, 1)])).contains("overflows"));
        // Overlap, out of order, and a repeat of the same range.
        assert!(err(ImageLayout::new(10, vec![span(0, 3, 1), span(2, 2, 2)])).contains("before"));
        assert!(err(ImageLayout::new(10, vec![span(5, 1, 1), span(0, 2, 2)])).contains("before"));
        assert!(err(ImageLayout::new(10, vec![span(1, 2, 1), span(1, 2, 1)])).contains("before"));
    }

    /// One image has at most [`MAX_IMAGE_ROWS`] rows, start, newline and end rows included.
    #[test]
    fn layouts_cap_rows_per_image() {
        ImageLayout::new(5000, vec![span(7, MAX_IMAGE_ROWS, 1)]).unwrap();
        let one = ImageLayout::new(5000, vec![span(7, MAX_IMAGE_ROWS + 1, 1)]);
        assert!(err(one).contains("rows, more than 1024"));
        let late = ImageLayout::new(5000, vec![span(0, 1, 1), span(1, MAX_IMAGE_ROWS + 1, 2)]);
        assert!(err(late).contains("image span 1"));
        // Two adjacent largest images are two spans, fine.
        let two = vec![
            span(0, MAX_IMAGE_ROWS, 1),
            span(MAX_IMAGE_ROWS, MAX_IMAGE_ROWS, 1),
        ];
        ImageLayout::new(2 * MAX_IMAGE_ROWS, two).unwrap();
    }

    /// The aggregate cap is decided from the descriptors alone, before any row exists, even when every span is
    /// valid on its own.
    #[test]
    fn layouts_cap_the_aggregate_frame_size() {
        let per = IMAGE_SPAN_BYTES + MAX_IMAGE_ROWS as usize * ROW_BYTES;
        let fit = (MAX_FRAME - IMAGE_FRAME_HEADER) / per;
        let largest = |n: usize| {
            (0..n as u32)
                .map(|i| span(i * MAX_IMAGE_ROWS, MAX_IMAGE_ROWS, 1))
                .collect::<Vec<_>>()
        };
        let l = ImageLayout::new(u32::MAX, largest(fit)).unwrap();
        assert!(l.frame_body_len() <= MAX_FRAME as u64);
        assert!(err(ImageLayout::new(u32::MAX, largest(fit + 1))).contains("bytes, more than"));
        // Descriptors count too: many one-row spans whose rows alone would fit.
        let n = (MAX_FRAME - IMAGE_FRAME_HEADER) / (ROW_BYTES + IMAGE_SPAN_BYTES);
        let many = |n: usize| (0..n as u32).map(|i| span(i, 1, 0)).collect::<Vec<_>>();
        ImageLayout::new(u32::MAX, many(n)).unwrap();
        assert!(err(ImageLayout::new(u32::MAX, many(n + 1))).contains("bytes, more than"));
        assert!(IMAGE_FRAME_HEADER + (n + 1) * ROW_BYTES <= MAX_FRAME);
    }

    #[test]
    fn projected_rows_check_their_size_and_share_bytes() {
        assert!(ProjectedRows::new(0, vec![]).is_err());
        assert!(ProjectedRows::new(1, vec![0; ROW_BYTES - 1]).is_err());
        assert!(ProjectedRows::new(1, vec![0; ROW_BYTES + 1]).is_err());
        assert!(ProjectedRows::new(2, vec![0; ROW_BYTES]).is_err());
        let big = MAX_IMAGE_ROWS as usize * ROW_BYTES;
        ProjectedRows::new(MAX_IMAGE_ROWS, vec![0; big]).unwrap();
        let over = ProjectedRows::new(MAX_IMAGE_ROWS + 1, vec![0; big + ROW_BYTES]);
        assert!(format!("{:#}", over.unwrap_err()).contains("more than 1024"));
        let mut v = Vec::with_capacity(3 * ROW_BYTES);
        v.resize(2 * ROW_BYTES, 7);
        let ptr = v.as_ptr();
        let r = ProjectedRows::new(2, v).unwrap();
        // Taken without a copy; capacity is what accounting sees.
        assert_eq!(r.bytes().as_ptr(), ptr);
        assert_eq!(r.len(), 2 * ROW_BYTES);
        assert_eq!(r.heap_bytes(), 3 * ROW_BYTES);
        let c = r.clone();
        assert!(c.ptr_eq(&r));
        assert_eq!(c.bytes().as_ptr(), ptr);
        assert!(!r.ptr_eq(&rows(2, 7)));
        // Debug shows no payload.
        assert_eq!(
            format!("{r:?}"),
            format!("ProjectedRows {{ rows: 2, bytes: {} }}", 2 * ROW_BYTES)
        );
    }

    /// Rows are position-independent: the same buffer binds at any start, and every bit survives (NaN and
    /// signed-zero BF16 patterns included).
    #[test]
    fn rows_rebind_at_another_start_with_raw_bits() {
        let mut bytes = vec![0u8; 2 * ROW_BYTES];
        for (i, v) in [0x7fc1u16, 0xffff, 0x8000, 0x0001, 0x7f80]
            .iter()
            .enumerate()
        {
            bytes[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
        }
        let image = ProjectedRows::new(2, bytes.clone()).unwrap();
        let a = ImageSpans::new(
            ImageLayout::new(50, vec![span(4, 2, 9)]).unwrap(),
            vec![image.clone()],
        )
        .unwrap();
        let b = ImageSpans::new(
            ImageLayout::new(50, vec![span(1, 2, 9), span(30, 2, 9)]).unwrap(),
            vec![image.clone(), image.clone()],
        )
        .unwrap();
        assert!(a.rows()[0].ptr_eq(&b.rows()[1]));
        for (s, r) in b.iter() {
            assert_eq!(s.identity, [9; 32]);
            assert_eq!(r.bytes(), &bytes[..]);
        }
        assert_eq!(b.heap_bytes(), 2 * image.heap_bytes() as u64);
    }

    #[test]
    fn binding_checks_buffer_count_and_rows() {
        let l = ImageLayout::new(50, vec![span(0, 2, 1), span(2, 1, 2)]).unwrap();
        let e = |r: Result<ImageSpans>| format!("{:#}", r.unwrap_err());
        assert!(e(ImageSpans::new(l.clone(), vec![rows(2, 0)])).contains("2 spans"));
        assert!(e(ImageSpans::new(l.clone(), vec![rows(2, 0), rows(2, 0)])).contains("holds 2"));
        assert!(e(ImageSpans::new(l.clone(), vec![rows(1, 0), rows(2, 0)])).contains("holds 1"));
        ImageSpans::new(l, vec![rows(2, 0), rows(1, 0)]).unwrap();
    }

    #[test]
    fn image_requests_take_a_subset_of_rows_and_price_the_floor() {
        let layout =
            ImageLayout::new(100, vec![span(2, 3, 1), span(10, 4, 2), span(40, 2, 3)]).unwrap();
        let bind = |spans: Vec<ImageSpan>, ctx: u32| {
            let buffers = spans.iter().map(|s| rows(s.rows, 0)).collect();
            ImageSpans::new(ImageLayout::new(ctx, spans).unwrap(), buffers).unwrap()
        };
        let e = |r: Result<ImageRequest>| format!("{:#}", r.unwrap_err());
        // None, some and all of the spans.
        let none = ImageRequest::new(layout.clone(), None).unwrap();
        assert_eq!((none.heap_bytes(), none.row_floor(5)), (0, 47));
        let middle =
            ImageRequest::new(layout.clone(), Some(bind(vec![span(10, 4, 2)], 100))).unwrap();
        assert_eq!(middle.row_floor(5), 47);
        assert_eq!(middle.heap_bytes(), 4 * ROW_BYTES as u64);
        let last = ImageRequest::new(
            layout.clone(),
            Some(bind(vec![span(10, 4, 2), span(40, 2, 3)], 100)),
        )
        .unwrap();
        assert_eq!(last.row_floor(5), 2 + 3 + 5);
        // Skipping a span in the middle is a subset too.
        ImageRequest::new(
            layout.clone(),
            Some(bind(vec![span(2, 3, 1), span(40, 2, 3)], 100)),
        )
        .unwrap();
        let full = ImageRequest::full(bind(layout.spans().to_vec(), 100));
        assert_eq!(full.row_floor(5), 0);
        assert_eq!(full.layout(), &layout);
        // Not a subset: another identity, another size, another context, a span the layout lacks.
        assert!(
            e(ImageRequest::new(
                layout.clone(),
                Some(bind(vec![span(10, 4, 9)], 100))
            ))
            .contains("not a span")
        );
        assert!(
            e(ImageRequest::new(
                layout.clone(),
                Some(bind(vec![span(10, 3, 2)], 100))
            ))
            .contains("not a span")
        );
        assert!(
            e(ImageRequest::new(
                layout.clone(),
                Some(bind(vec![span(10, 4, 2)], 99))
            ))
            .contains("context of 99")
        );
        let fewer = ImageLayout::new(100, vec![span(2, 3, 1), span(10, 4, 2)]).unwrap();
        assert!(
            e(ImageRequest::new(
                fewer,
                Some(bind(vec![span(40, 2, 3)], 100))
            ))
            .contains("not a span")
        );
    }

    #[test]
    fn rows_needed_is_one_marker() {
        let event = |msg: &str| Event::Error {
            id: 1,
            msg: msg.to_string(),
        };
        assert!(is_rows_needed(&event(ROWS_NEEDED)));
        assert!(!is_rows_needed(&event("image rows")));
        assert!(!is_rows_needed(&Event::Done {
            id: 1,
            reason: crate::FinishReason::Stop,
            prompt_tokens: 1,
            completion_tokens: 0,
            cached_tokens: 0,
        }));
    }

    #[test]
    fn spans_round_trip_as_json() {
        let s = span(4, 2, 9);
        let value = serde_json::to_value(s).unwrap();
        assert_eq!(value["start"], 4);
        assert_eq!(serde_json::from_value::<ImageSpan>(value).unwrap(), s);
    }
}
