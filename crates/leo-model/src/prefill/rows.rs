//! Rows that replace token embedding rows in a prefill (projected image rows): the public [`RowSpan`], its
//! validation ([`check`]), the clip of a span list to a range of positions ([`RowSpan::clip`], also the mapping of
//! a prefill's spans to each chunk), and the replacement of a chunk's embedding rows ([`replace`]) and its mask
//! ([`mask`]).
//!
//! Every row of a span replaces its position's embedding row as it is, before the hc broadcast. As the reference
//! runtime's image positions (`omlx:patches/deepseek_v41/engram.py`, `NgramHash.__call__` and `Engram.__call__`
//! with `image_mask`), the Engram treats every replaced position as masked: its compressed id is -1 in the hash
//! (the lookback stops there, and the history keeps the -1) and its Engram gate is 0.

use anyhow::{Result, bail, ensure};
use leo_mlx::{Array, Dtype, ops};

/// Projected rows that replace token embedding rows in a prefill (`Model::prefill_spans`,
/// `Model::prefill_replay_spans`).
#[derive(Clone, Debug)]
pub struct RowSpan {
    /// Absolute position of the first row: 0 is the sequence's first token, as the cache's offsets count.
    pub start: usize,
    /// bf16 [n, dim], n >= 1 (dim = `Config::dim()`): row i is the decoder input row of position `start + i`, used
    /// as it is (no scaling, no cast). May be lazy, but must be evaluable on the prefill's thread (MLX streams are
    /// per thread: hand over evaluated arrays or ones built on that thread). Every rank must pass the same bytes.
    pub rows: Array,
}

impl RowSpan {
    /// The span's row count (0 for rows that are not at least 1-d; [`check`] refuses those).
    fn n(&self) -> usize {
        self.rows
            .shape()
            .first()
            .map_or(0, |&n| usize::try_from(n).unwrap_or(0))
    }

    /// The position after the span's last row: `start + n`.
    pub fn end(&self) -> usize {
        self.start + self.n()
    }

    /// The parts of `spans` inside the positions `[lo, hi)`, their rows sliced lazily: what a prefill of exactly
    /// those positions takes (a caller that prefills a prompt in slices clips the request's spans per slice with
    /// this). A span wholly inside is kept as it is.
    pub fn clip(spans: &[RowSpan], lo: usize, hi: usize) -> Result<Vec<RowSpan>> {
        let mut out = Vec::new();
        for s in spans {
            let (a, b) = (s.start.max(lo), s.end().min(hi));
            if a >= b {
                continue;
            }
            if a == s.start && b == s.end() {
                out.push(s.clone());
                continue;
            }
            let shape = s.rows.shape();
            ensure!(
                shape.len() == 2,
                "span at {}: rows {shape:?}, expected [n, dim]",
                s.start
            );
            let rows = ops::slice(
                &s.rows,
                &[i32::try_from(a - s.start)?, 0],
                &[i32::try_from(b - s.start)?, shape[1]],
                &[1, 1],
            )?;
            out.push(RowSpan { start: a, rows });
        }
        Ok(out)
    }
}

/// Validates `spans` for a prefill of the positions `[lo, hi)` (row width `dim`), on the host only: bf16 rows
/// [n, dim] with n >= 1, positions in the cache's `i32` range, sorted and disjoint (adjacent is fine), and wholly
/// inside `[lo, hi)`.
pub(crate) fn check(spans: &[RowSpan], dim: usize, lo: usize, hi: usize) -> Result<()> {
    let mut prev: Option<usize> = None;
    for (i, s) in spans.iter().enumerate() {
        let start = s.start;
        let dtype = s.rows.dtype();
        ensure!(
            dtype == Dtype::BF16,
            "span {i} at {start}: rows are {dtype:?}, expected bf16"
        );
        let shape = s.rows.shape();
        ensure!(
            shape.len() == 2 && usize::try_from(shape[1]).is_ok_and(|d| d == dim),
            "span {i} at {start}: rows {shape:?}, expected [n, {dim}]"
        );
        let n = s.n();
        ensure!(n >= 1, "span {i} at {start}: no rows");
        let Some(end) = start.checked_add(n).filter(|&e| i32::try_from(e).is_ok()) else {
            bail!("span {i} at {start}: {n} rows pass the position range")
        };
        if let Some(p) = prev {
            ensure!(
                start >= p,
                "span {i} at {start} starts before span {} ends at {p}",
                i - 1
            );
        }
        ensure!(
            lo <= start && end <= hi,
            "span {i} [{start}, {end}) outside this prefill's positions [{lo}, {hi})"
        );
        prev = Some(end);
    }
    Ok(())
}

/// Which of the positions `[lo, hi)` a span of `spans` (sorted, disjoint) replaces; None when none.
pub(crate) fn mask(spans: &[RowSpan], lo: usize, hi: usize) -> Option<Vec<bool>> {
    let mut out: Option<Vec<bool>> = None;
    for s in spans {
        let (a, b) = (s.start.max(lo), s.end().min(hi));
        if a < b {
            out.get_or_insert_with(|| vec![false; hi - lo])[a - lo..b - lo].fill(true);
        }
    }
    out
}

/// The embedding rows `tok_rows` [n, dim] of the positions from `start`, with the rows of `local` (spans inside
/// those positions, sorted and disjoint, as [`RowSpan::clip`] leaves them) in place of theirs: the gaps' rows and
/// the spans' rows concatenated in position order (pure copies).
pub(crate) fn replace(tok_rows: &Array, start: usize, local: &[RowSpan]) -> Result<Array> {
    let n = usize::try_from(tok_rows.shape()[0])?;
    let dim = tok_rows.shape()[1];
    let gap = |a: usize, b: usize| -> Result<Array> {
        ops::slice(
            tok_rows,
            &[i32::try_from(a - start)?, 0],
            &[i32::try_from(b - start)?, dim],
            &[1, 1],
        )
    };
    let mut parts = Vec::with_capacity(2 * local.len() + 1);
    let mut at = start;
    for s in local {
        ensure!(
            s.start >= at && s.end() <= start + n,
            "span [{}, {}) is not inside the chunk's free positions [{at}, {})",
            s.start,
            s.end(),
            start + n
        );
        if s.start > at {
            parts.push(gap(at, s.start)?);
        }
        parts.push(s.rows.clone());
        at = s.end();
    }
    if at < start + n {
        parts.push(gap(at, start + n)?);
    }
    ops::concatenate(&parts.iter().collect::<Vec<_>>(), 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::dspark::verify::tests::raw;

    /// bf16 rows [n, dim] whose row i holds `base + i` in every column.
    fn rows(n: usize, dim: usize, base: f32) -> Array {
        let v: Vec<f32> = (0..n)
            .flat_map(|i| std::iter::repeat_n(base + i as f32, dim))
            .collect();
        ops::astype(&Array::from_slice(&v, &[n as i32, dim as i32]), Dtype::BF16).unwrap()
    }

    fn span(start: usize, n: usize, dim: usize) -> RowSpan {
        RowSpan {
            start,
            rows: rows(n, dim, start as f32),
        }
    }

    #[track_caller]
    fn refused(spans: &[RowSpan], dim: usize, lo: usize, hi: usize, fragment: &str) {
        let e = check(spans, dim, lo, hi).expect_err(fragment);
        let msg = format!("{e:#}");
        assert!(msg.contains(fragment), "{msg:?} lacks {fragment:?}");
    }

    #[test]
    fn malformed_spans_are_refused() {
        let _gpu = leo_mlx::test::gpu_lock();
        let dim = 8;
        let ok = |spans: &[RowSpan], lo, hi| check(spans, dim, lo, hi).unwrap();
        ok(&[], 0, 0);
        ok(&[], 5, 10);
        ok(&[span(5, 5, dim)], 5, 10);
        ok(&[span(5, 2, dim), span(7, 3, dim)], 5, 10);
        let f32_rows = RowSpan {
            start: 1,
            rows: Array::from_slice(&[0f32; 16], &[2, 8]),
        };
        refused(
            &[f32_rows],
            dim,
            0,
            10,
            "span 0 at 1: rows are F32, expected bf16",
        );
        refused(
            &[span(1, 2, dim + 1)],
            dim,
            0,
            10,
            "span 0 at 1: rows [2, 9], expected [n, 8]",
        );
        let flat = |shape: &[i32]| RowSpan {
            start: 2,
            rows: ops::zeros(shape, Dtype::BF16).unwrap(),
        };
        refused(
            &[flat(&[8])],
            dim,
            0,
            10,
            "span 0 at 2: rows [8], expected [n, 8]",
        );
        refused(
            &[flat(&[1, 2, 8])],
            dim,
            0,
            10,
            "span 0 at 2: rows [1, 2, 8], expected [n, 8]",
        );
        refused(&[flat(&[0, 8])], dim, 0, 10, "span 0 at 2: no rows");
        refused(
            &[span(4, 2, dim), span(1, 2, dim)],
            dim,
            0,
            10,
            "span 1 at 1 starts before span 0 ends at 6",
        );
        refused(
            &[span(1, 3, dim), span(3, 2, dim)],
            dim,
            0,
            10,
            "span 1 at 3 starts before span 0 ends at 4",
        );
        let outside = "outside this prefill's positions [4, 10)";
        refused(
            &[span(2, 1, dim)],
            dim,
            4,
            10,
            "span 0 [2, 3) outside this prefill's positions [4, 10)",
        );
        refused(&[span(10, 1, dim)], dim, 4, 10, outside);
        refused(&[span(3, 2, dim)], dim, 4, 10, outside);
        refused(&[span(9, 2, dim)], dim, 4, 10, outside);
        refused(
            &[span(5, 2, dim), span(20, 2, dim)],
            dim,
            4,
            10,
            "span 1 [20, 22)",
        );
        refused(&[span(3, 8, dim)], dim, 4, 10, outside);
        refused(
            &[span(4, 1, dim)],
            dim,
            4,
            4,
            "outside this prefill's positions [4, 4)",
        );
        let far = i32::MAX as usize - 1;
        ok(&[span(far, 1, dim)], far, far + 1);
        refused(
            &[span(far, 2, dim)],
            dim,
            far,
            far + 2,
            &format!("span 0 at {far}: 2 rows pass the position range"),
        );
        refused(
            &[span(usize::MAX, 1, dim)],
            dim,
            0,
            usize::MAX,
            "1 rows pass the position range",
        );
    }

    #[test]
    fn span_clip_maps_to_ranges() {
        let _gpu = leo_mlx::test::gpu_lock();
        let dim = 4;
        // [3, 10), [10, 12) adjacent, [250, 262) across 256, [500, 600) to the end
        let spans = vec![
            span(3, 7, dim),
            span(10, 2, dim),
            span(250, 12, dim),
            span(500, 100, dim),
        ];
        let total = 600;
        assert!(RowSpan::clip(&[], 0, total).unwrap().is_empty());
        let got = |lo, hi| {
            RowSpan::clip(&spans, lo, hi)
                .unwrap()
                .iter()
                .map(|s| (s.start, s.end(), raw(&s.rows)))
                .collect::<Vec<_>>()
        };
        let want = |list: &[(usize, usize)]| {
            list.iter()
                .map(|&(a, b)| (a, b, raw(&rows(b - a, dim, a as f32))))
                .collect::<Vec<_>>()
        };
        assert_eq!(got(0, 256), want(&[(3, 10), (10, 12), (250, 256)]));
        assert_eq!(got(256, 512), want(&[(256, 262), (500, 512)]));
        assert_eq!(got(512, 600), want(&[(512, 600)]));
        assert_eq!(got(5, 11), want(&[(5, 10), (10, 11)]));
        assert_eq!(got(12, 250), want(&[]));
        assert_eq!(got(251, 252), want(&[(251, 252)]));
        // a span wholly inside is the span itself
        let inside = RowSpan::clip(&spans, 0, total).unwrap();
        assert_eq!(inside.len(), spans.len());
        for (a, b) in inside.iter().zip(&spans) {
            assert_eq!((a.start, raw(&a.rows)), (b.start, raw(&b.rows)));
        }
        // partitions of [0, total): the parts concatenate back to each span
        for piece in [1, 7, 256] {
            let mut parts: Vec<RowSpan> = Vec::new();
            for lo in (0..total).step_by(piece) {
                let c = RowSpan::clip(&spans, lo, (lo + piece).min(total)).unwrap();
                for s in &c {
                    assert!(s.start >= lo && s.end() <= (lo + piece).min(total));
                }
                parts.extend(c);
            }
            for s in &spans {
                let of: Vec<&RowSpan> = parts
                    .iter()
                    .filter(|p| p.start >= s.start && p.end() <= s.end())
                    .collect();
                assert_eq!(of.first().unwrap().start, s.start, "piece {piece}");
                assert_eq!(of.last().unwrap().end(), s.end(), "piece {piece}");
                for w in of.windows(2) {
                    assert_eq!(w[0].end(), w[1].start, "piece {piece}");
                }
                let joined =
                    ops::concatenate(&of.iter().map(|p| &p.rows).collect::<Vec<_>>(), 0).unwrap();
                assert_eq!(raw(&joined), raw(&s.rows), "piece {piece}");
            }
        }
        // the mask of the same spans
        let m = mask(&spans, 0, 16).unwrap();
        assert_eq!(
            m.iter()
                .enumerate()
                .filter(|&(_, &b)| b)
                .map(|(i, _)| i)
                .collect::<Vec<_>>(),
            (3..12).collect::<Vec<_>>()
        );
        assert!(mask(&spans, 12, 250).is_none());
        assert!(mask(&[], 0, 16).is_none());
    }
}
