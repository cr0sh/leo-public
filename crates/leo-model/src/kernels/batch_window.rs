//! `leo_batch_window` (`kernels/leo/batch_window/batch_window.metal`, Leo's own copy kernel, outside the census): the
//! window blocks of up to eight sequences in one dispatch, a byte copy: the rows' bits are the cache's and the
//! projections' own.
//!
//! - [`block`]: a batched decode step's u8 [B, window + 1, row]. Row b holds sequence b's window append, as
//!   `decode::attn::window_append` builds it: the first `held_b` rows of its cached window, its new packed row, zeros.
//! - [`ragged_blocks`]: the streams with a full window of a ragged verify on the tensor unit, one after the other: the
//!   cached window's rows and the stream's R_i new ones.

use std::sync::{Mutex, OnceLock};

use anyhow::{Result, anyhow, ensure};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, TArg};

use super::def::{KernelDef, kernel_file};
/// The most sequences one call takes (one slot input each).
pub(crate) const MAX_SEQS: usize = 8;

const INPUTS: [&str; MAX_SEQS + 2] = [
    "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "rows", "meta",
];
/// Threads per threadgroup along a row's bytes.
const TPG: u32 = 256;

fn kernel<T>(f: impl FnOnce(&MetalKernel, &Array) -> Result<T>) -> Result<T> {
    static K: OnceLock<Mutex<(MetalKernel, Array)>> = OnceLock::new();
    if K.get().is_none() {
        let k = KernelDef {
            name: "leo_batch_window",
            inputs: &INPUTS,
            outputs: &["block"],
            source: kernel_file!("leo/batch_window/batch_window.metal"),
            header: None,
        }
        .build()?;
        // as `meta`: an input under 8 elements is bound in the constant address space, by another pipeline
        let dummy = Array::from_slice(&[0u8; MAX_SEQS], &[i32::try_from(MAX_SEQS)?]);
        leo_mlx::eval(&[&dummy])?;
        let _ = K.set(Mutex::new((k, dummy)));
    }
    let g = K
        .get()
        .ok_or_else(|| anyhow!("batch window kernel"))?
        .lock()
        .map_err(|_| anyhow!("batch window kernel poisoned"))?;
    f(&g.0, &g.1)
}

/// One sequence's block in the output of a [`call`]: `n` rows, the first `held` of its cached window `old` (u8
/// [1, at least `held`, row]), then `count` of the call's new rows from row `first`, then zeros.
struct Block<'a> {
    old: &'a Array,
    held: usize,
    first: usize,
    count: usize,
    n: usize,
}

/// The blocks one after the other, in one dispatch: u8 `shape`, as many rows as they have together.
fn call(blocks: &[Block], rows: &Array, shape: &[i32]) -> Result<Array> {
    let b = blocks.len();
    ensure!(
        (1..=MAX_SEQS).contains(&b),
        "batch window: {b} sequences (1 ..= {MAX_SEQS})"
    );
    let rs = rows.shape();
    ensure!(
        rows.dtype() == Dtype::U8 && rs.len() == 2 && rs[1] > 0,
        "batch window: new rows {:?} {rs:?}, expected u8 [N, row]",
        rows.dtype()
    );
    let row = rs[1];
    let (mut meta, mut at) = (Vec::with_capacity(b * 8), 0);
    for (j, x) in blocks.iter().enumerate() {
        let s = x.old.shape();
        ensure!(
            x.old.dtype() == Dtype::U8
                && s.len() == 3
                && s[0] == 1
                && s[2] == row
                && usize::try_from(s[1])? >= x.held
                && x.held + x.count <= x.n
                && x.first + x.count <= usize::try_from(rs[0])?,
            "batch window: sequence {j}'s window {:?} {s:?} for {} rows and new rows {} + {} of {rs:?} in {} rows",
            x.old.dtype(),
            x.held,
            x.first,
            x.count,
            x.n
        );
        for v in [at, x.n, x.held, x.first, x.count, 0, 0, 0] {
            meta.push(i32::try_from(v)?);
        }
        at += x.n;
    }
    let meta = Array::from_slice(&meta, &[i32::try_from(b)?, 8]);
    let most = blocks.iter().map(|x| x.n).max().unwrap_or(0);
    kernel(|k, dummy| {
        let mut inputs: Vec<&Array> = (0..MAX_SEQS)
            .map(|j| match blocks.get(j) {
                // an empty slot (a fresh cache) has no buffer to bind
                Some(x) if x.held > 0 => x.old,
                _ => dummy,
            })
            .collect();
        inputs.extend([rows, &meta]);
        let mut out = k.call(&KernelCall {
            inputs: &inputs,
            template: &[("ROW", TArg::Int(row))],
            grid: [u32::try_from(row)?, u32::try_from(most)?, u32::try_from(b)?],
            threadgroup: [TPG, 1, 1],
            out_shapes: &[shape],
            out_dtypes: &[Dtype::U8],
            init_value: None,
        })?;
        out.pop().ok_or_else(|| anyhow!("batch window: no output"))
    })
}

/// The window block u8 [B, window + 1, row] of B = `olds.len()` sequences: row b is the first `olds[b].1` rows of
/// sequence b's cached window `olds[b].0` (u8 [1, n, row], n at least that many), then `rows[b]` (u8 [B, row]), then
/// zeros. `olds[b].1` is at most `window`.
pub(crate) fn block(olds: &[(&Array, usize)], rows: &Array, window: usize) -> Result<Array> {
    let b = i32::try_from(olds.len())?;
    let rs = rows.shape();
    ensure!(
        rs.len() == 2 && rs[0] == b,
        "batch window: new rows {rs:?}, expected [{b}, row]"
    );
    let blocks: Vec<Block> = (olds.iter().enumerate())
        .map(|(first, &(old, held))| Block {
            old,
            held,
            first,
            count: 1,
            n: window + 1,
        })
        .collect();
    call(&blocks, rows, &[b, i32::try_from(window + 1)?, rs[1]])
}

/// The window blocks of a ragged verify's streams with a full window, joined: u8 [1, Σ (window + R_i), row]. Stream i's
/// `window + R_i` rows, after the earlier streams', are its cached window's (`olds[i].0`, u8 [1, at least `window`, row])
/// and then its R_i = `olds[i].2` new rows, `rows` (u8 [N, row]) from row `olds[i].1`.
pub(crate) fn ragged_blocks(
    olds: &[(&Array, usize, usize)],
    rows: &Array,
    window: usize,
) -> Result<Array> {
    #[cfg(test)]
    RAGGED_CALLS.set(RAGGED_CALLS.get() + 1);
    let blocks: Vec<Block> = (olds.iter())
        .map(|&(old, first, count)| Block {
            old,
            held: window,
            first,
            count,
            n: window + count,
        })
        .collect();
    let total: usize = blocks.iter().map(|x| x.n).sum();
    let row = rows.shape().last().copied().unwrap_or(0);
    call(&blocks, rows, &[1, i32::try_from(total)?, row])
}

#[cfg(test)]
thread_local! {
    /// This thread's calls of [`ragged_blocks`].
    pub(crate) static RAGGED_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::attn::window_append;
    use crate::kernels::attn::tests::{REDUCED_TP2, Rng, window_rows};
    use leo_mlx::{ops, test::gpu_lock};

    const WINDOW: usize = 128;

    fn bytes(a: &Array) -> Vec<u8> {
        a.to_vec::<u8>().unwrap()
    }

    /// The block as the batched step built it before this kernel: each sequence's `window_append` kv, zero-padded
    /// to window + 1 rows, concatenated.
    fn pad_concat(kvs: &[Array], row: i32) -> Array {
        let mut parts = Vec::new();
        for kv in kvs {
            let n = kv.shape()[1] as usize;
            parts.push(kv.clone());
            if n <= WINDOW {
                parts.push(ops::full(&[1, (WINDOW + 1 - n) as i32, row], 0.0, Dtype::U8).unwrap());
            }
        }
        let cat = ops::concatenate(&parts.iter().collect::<Vec<_>>(), 1).unwrap();
        ops::reshape(&cat, &[kvs.len() as i32, (WINDOW + 1) as i32, row]).unwrap()
    }

    /// The kernel's block equals the per-sequence `window_append` + pad + concatenate build bit for bit, at
    /// B = 1 ..= 8, over every kind of cached window: none (a fresh cache), filling, full, a slot holding more rows
    /// than the position keeps (a rolled-back verify block), and views into a larger array (a previous block's
    /// slot). The slots the step cuts from the block are checked by `batch::tests::batched_attn_matches_loop`.
    #[test]
    fn block_matches_window_append() {
        let _g = gpu_lock();
        let d = REDUCED_TP2;
        let row = d.window_row() as i32;
        let mut rng = Rng(0x5eed_0d01);
        // (rows held by the slot, position)
        let cases = [
            (0, 0),
            (1, 1),
            (15, 15),
            (127, 127),
            (128, 128),
            (128, 5000),
            (40, 30),
            (128, 100),
        ];
        let big = {
            let (b, _) = window_rows(&mut rng, &d, 2 * WINDOW + 3);
            Array::from_slice(&b, &[1, (2 * WINDOW + 3) as i32, row])
        };
        for bsz in 1..=MAX_SEQS {
            let mut olds = Vec::new();
            for j in 0..bsz {
                let (held, pos) = cases[(j + bsz) % cases.len()];
                let slot = if j % 3 == 2 && held > 0 {
                    // a view: rows 7 .. 7 + held of a larger array
                    ops::slice(&big, &[0, 7, 0], &[1, 7 + held as i32, row], &[1, 1, 1]).unwrap()
                } else {
                    let (b, _) = window_rows(&mut rng, &d, held);
                    Array::from_slice(&b, &[1, held as i32, row])
                };
                olds.push((slot, pos));
            }
            let (nb, _) = window_rows(&mut rng, &d, bsz);
            let rows = Array::from_slice(&nb, &[bsz as i32, row]);
            let mut kvs = Vec::new();
            let mut args = Vec::new();
            for (j, (slot, pos)) in olds.iter().enumerate() {
                let new = ops::slice(&rows, &[j as i32, 0], &[j as i32 + 1, row], &[1, 1]).unwrap();
                let wa = window_append(Some(slot), &new, *pos, WINDOW).unwrap();
                let n = wa.kv.shape()[1] as usize;
                kvs.push(wa.kv);
                args.push((slot, n - 1));
            }
            let want = pad_concat(&kvs, row);
            let refs: Vec<(&Array, usize)> = args.iter().map(|&(s, h)| (s, h)).collect();
            let got = block(&refs, &rows, WINDOW).unwrap();
            assert_eq!(got.shape(), want.shape(), "B {bsz}");
            assert!(bytes(&got) == bytes(&want), "B {bsz}: block bytes differ");
        }
    }

    /// The joined blocks of a ragged verify equal each stream's concatenation of its window and its new rows bit for
    /// bit, 1 to 8 streams of 1 to 16 rows, over whole windows and views of an earlier joined block, whose streams keep
    /// their windows when the block's other views are gone.
    #[test]
    fn ragged_blocks_match_concatenate() {
        let _g = gpu_lock();
        let d = REDUCED_TP2;
        let row = d.window_row() as i32;
        let w = WINDOW as i32;
        let mut rng = Rng(0x5eed_0d02);
        let rows_of = |rng: &mut Rng, n: usize| {
            let (b, _) = window_rows(rng, &d, n);
            Array::from_slice(&b, &[1, n as i32, row])
        };
        let cut = |a: &Array, lo: i32, n: i32| {
            ops::slice(a, &[0, lo, 0], &[1, lo + n, row], &[1, 1, 1]).unwrap()
        };
        let mut windows: Vec<Array> = (0..MAX_SEQS).map(|_| rows_of(&mut rng, WINDOW)).collect();
        for counts in [
            &[2usize; 8][..],
            &[3; 8],
            &[1, 2, 3, 5, 6, 1, 2, 4],
            &[4; 8],
            &[3; 7],
            &[16, 16],
            &[5, 1, 7],
            &[9],
        ] {
            let n: usize = counts.iter().sum();
            let lead = 3; // rows of a filling stream before the first
            let new = rows_of(&mut rng, lead + n);
            let flat = ops::reshape(&new, &[(lead + n) as i32, row]).unwrap();
            let mut first = lead;
            let mut olds = Vec::new();
            for (old, &r) in windows.iter().zip(counts) {
                olds.push((old, first, r));
                first += r;
            }
            let got = ragged_blocks(&olds, &flat, WINDOW).unwrap();
            assert_eq!(got.shape(), [1, (counts.len() * WINDOW + n) as i32, row]);
            let mut at = 0;
            let mut next = Vec::new();
            for (i, &(old, first, r)) in olds.iter().enumerate() {
                let new = cut(&new, first as i32, r as i32);
                let want = ops::concatenate(&[old, &new], 1).unwrap();
                let own = cut(&got, at, w + r as i32);
                assert!(bytes(&own) == bytes(&want), "{counts:?} stream {i}");
                // every rollback's window: m + 1 of the new rows kept
                for kept in 1..=r as i32 {
                    let (g, e) = (cut(&own, kept, w), cut(&want, kept, w));
                    assert!(bytes(&g) == bytes(&e), "{counts:?} stream {i} kept {kept}");
                    if kept == 1 + (i as i32) % r as i32 {
                        next.push(g);
                    }
                }
                at += w + r as i32;
            }
            drop(olds);
            windows.splice(..next.len(), next);
        }
    }

    #[test]
    fn block_rejects_bad_inputs() {
        let _g = gpu_lock();
        let row = 528;
        let slot = Array::from_slice(&vec![0u8; 3 * row], &[1, 3, row as i32]);
        let rows = Array::from_slice(&vec![0u8; row], &[1, row as i32]);
        assert!(
            block(&[(&slot, 4)], &rows, WINDOW).is_err(),
            "more rows than held"
        );
        assert!(
            block(&[(&slot, 2)], &rows, 1).is_err(),
            "more rows than the window"
        );
        assert!(block(&[], &rows, WINDOW).is_err(), "no sequences");
        let two = Array::from_slice(&vec![0u8; 2 * row], &[2, row as i32]);
        assert!(
            block(&[(&slot, 2)], &two, WINDOW).is_err(),
            "rows of another B"
        );
        assert!(block(&[(&slot, 2)], &rows, WINDOW).is_ok());
    }
}
