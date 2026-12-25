//! The batched Engram rows against each stream's own `dspark::verify::engram::prepare`, on the reduced model's hash and
//! tables. A stream here is a cache of layer 0 alone, the layer that keeps the history.

use leo_mlx::Dtype;
use leo_mlx::test::gpu_lock;

use super::*;
use crate::dspark::verify::VerifyStash;
use crate::dspark::verify::engram::prepare as prepare_alone;
use crate::dspark::verify::rollback::LayerStash;
use crate::dspark::verify::tests::{assert_bits, model};
use crate::fixtures::token_ids;

/// One stream: its cache, which the batched calls advance, and the history its own calls leave (None: fresh).
struct Stream {
    cache: Cache,
    alone: Option<Array>,
}

impl Stream {
    fn fresh(m: &Model) -> Self {
        let mut cache = m.new_cache();
        cache.layers.truncate(1);
        Self { cache, alone: None }
    }
}

fn u32s(v: &[u32]) -> Array {
    Array::from_slice(v, &[v.len() as i32])
}

/// A block's ids as a verify gives them: the next token joined with the drafts, still to be computed on the GPU.
fn lazy(block: &[u32]) -> Array {
    ops::concatenate(&[&u32s(&block[..1]), &u32s(&block[1..])], 0).unwrap()
}

/// One batched call on `streams` (stream i: `blocks[i]`): every stream's history and rows are those of its own call on
/// its own history. Leaves both histories in the stream.
fn step(m: &Model, what: &str, streams: &mut [&mut Stream], blocks: &[Vec<u32>]) {
    let ids: Vec<Array> = blocks.iter().map(|b| lazy(b)).collect();
    let caches: Vec<&mut Cache> = streams.iter_mut().map(|s| &mut s.cache).collect();
    let (histories, got) = prepare(m, &ids, &caches).unwrap();
    assert_eq!(histories.len(), streams.len(), "{what}");
    let mut at = 0;
    for (i, (s, history)) in streams.iter_mut().zip(histories).enumerate() {
        let r = blocks[i].len() as i32;
        let (want_history, want) = prepare_alone(m, &u32s(&blocks[i]), s.alone.as_ref()).unwrap();
        let what = format!("{what} stream {i}");
        assert_bits(&format!("{what} history"), &history, &want_history);
        assert_eq!(got.rows.len(), want.rows.len(), "{what}");
        for (l, (g, w)) in got.rows.iter().zip(&want.rows).enumerate() {
            let k = g.shape()[1];
            let mine = ops::slice(g, &[at, 0], &[at + r, k], &[1, 1]).unwrap();
            assert_bits(&format!("{what} table {l}"), &mine, w);
        }
        at += r;
        s.cache.layers[0].history = history;
        s.alone = Some(want_history);
    }
    for g in &got.rows {
        assert_eq!(g.shape()[0], at, "{what}");
    }
}

/// Blocks of 1 to 6 rows, up to 32 in a call, over steps in which streams join fresh, go on and end. Streams 0 and 1
/// see the same tokens for their first two steps, so ids repeat across streams; stream 2 repeats one token.
#[test]
fn rows_and_histories_are_each_streams_own() {
    let _g = gpu_lock();
    let m = model();
    let mut all: Vec<Stream> = (0..8).map(|_| Stream::fresh(&m)).collect();
    let steps: [&[(usize, usize)]; 6] = [
        &[(0, 6)],
        &[(1, 6), (2, 3)],
        &[(0, 2), (1, 2), (2, 1)],
        &[
            (0, 6),
            (1, 6),
            (2, 5),
            (3, 4),
            (4, 4),
            (5, 3),
            (6, 2),
            (7, 2),
        ],
        &[(7, 1), (3, 5), (5, 1)],
        &[(3, 1), (4, 1), (5, 1), (6, 1), (7, 1)],
    ];
    let mut seen = [0usize; 8];
    for (n, members) in steps.iter().enumerate() {
        let blocks: Vec<Vec<u32>> = members
            .iter()
            .map(|&(i, r)| {
                let seed = if seen[i] < 2 { i.max(1) } else { 10 + i };
                let mut block = token_ids(seen[i] * 6 + r, seed as u64, m.cfg.vocab());
                block.drain(..seen[i] * 6);
                seen[i] += 1;
                if i == 2 { vec![block[0]; r] } else { block }
            })
            .collect();
        let mut picked: Vec<Option<&mut Stream>> = all.iter_mut().map(Some).collect();
        let mut streams: Vec<&mut Stream> = members
            .iter()
            .map(|&(i, _)| picked[i].take().unwrap())
            .collect();
        step(&m, &format!("step {n}"), &mut streams, &blocks);
    }
}

/// After a rollback to every accepted count, each stream's history is that of the kept tokens alone, and the next
/// batched call goes on from it.
#[test]
fn a_rollback_leaves_the_kept_tokens_history() {
    let _g = gpu_lock();
    let m = model();
    let widths = [6usize, 3, 1];
    for accepted in 0..widths[0] {
        // two streams with a history of three tokens, one fresh
        let mut streams: Vec<Stream> = widths.iter().map(|_| Stream::fresh(&m)).collect();
        let mut before = [3, 3, 0];
        {
            let mut old: Vec<&mut Stream> = streams[..2].iter_mut().collect();
            let blocks = [vec![41, 52, 63], vec![74, 85, 96]];
            step(&m, "prompt", &mut old, &blocks);
        }
        let blocks: Vec<Vec<u32>> = widths
            .iter()
            .enumerate()
            .map(|(i, &r)| token_ids(r, 20 + i as u64, m.cfg.vocab()))
            .collect();
        let start: Vec<(Array, Option<Array>)> = streams
            .iter()
            .map(|s| (s.cache.layers[0].history.clone(), s.alone.clone()))
            .collect();
        let mut refs: Vec<&mut Stream> = streams.iter_mut().collect();
        step(&m, &format!("block, m {accepted}"), &mut refs, &blocks);

        for (i, (s, (history, alone))) in refs.iter_mut().zip(start).enumerate() {
            let r = widths[i] as i32;
            let kept = accepted.min(widths[i] - 1);
            s.cache.layers[0].offset = before[i] + r;
            let ids = ops::reshape(&u32s(&blocks[i]), &[1, r]).unwrap();
            let mut stash = VerifyStash::new(ids, before[i], history);
            stash.layers.push(LayerStash {
                window: ops::zeros(&[1, before[i] + r, 8], Dtype::U8).unwrap(),
                compressor: None,
            });
            m.rollback(&mut s.cache, stash, kept).unwrap();
            let (want, _) = prepare_alone(&m, &u32s(&blocks[i][..=kept]), alone.as_ref()).unwrap();
            assert_bits(
                &format!("m {accepted} stream {i}: rolled back"),
                &s.cache.layers[0].history,
                &want,
            );
            s.alone = Some(want);
            before[i] += kept as i32 + 1;
        }
        let blocks = [vec![7, 8], vec![9], vec![10, 11, 12]];
        step(&m, &format!("after m {accepted}"), &mut refs, &blocks);
    }
}

#[test]
fn bad_calls_are_refused() {
    let _g = gpu_lock();
    let m = model();
    let mut c = m.new_cache();
    let one = u32s(&[1]);
    assert!(prepare(&m, &[], &[]).is_err());
    assert!(prepare(&m, &[one.clone(), one.clone()], &[&mut c]).is_err());
    let flat = ops::reshape(&one, &[1, 1]).unwrap();
    assert!(prepare(&m, &[flat], &[&mut c]).is_err());
    assert!(prepare(&m, &[u32s(&[])], &[&mut c]).is_err());
}
