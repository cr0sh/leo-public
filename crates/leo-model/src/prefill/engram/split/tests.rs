//! Two local processes. This synchronous transport checks ordering, bytes and
//! error propagation, not MLX scheduling or JACCL's behavior on peer failure.
use super::*;
use crate::dspark::tests::two_rank::Ranks;
use half::bf16;
use leo_tp::engram::{stage_test_fault, stage_test_wait};
use leo_tp::{Identity, WindowCtx};
use std::cell::{Cell, RefCell};
use std::io::{Read, Write};
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::process::{Command, Stdio};
use std::time::Duration;

const STRIPE: Stripe = Stripe {
    rows: 12288,
    depth: 3,
};
const BOUND: Duration = Duration::from_secs(10);

#[test]
fn stripe_and_gate() {
    for (rank, size) in [(0, 1), (0, 2), (1, 2)] {
        assert!(!enabled(Some(&Identity::new(rank, size))));
    }
    assert!(!enabled(None), "batch parts stay replicated");
    let ids = [2048, 2047, 4096, 4096, 6144, 8192, 10240, 12287];
    let a = STRIPE.plan(&ids, 0, 2).unwrap();
    let b = STRIPE.plan(&ids, 1, 2).unwrap();
    assert_eq!(a.local, [2047, 4096, 8192]);
    assert_eq!(b.local, [2048, 6144, 10240, 12287]);
    assert_eq!((a.m, b.m), (4, 4));
    assert_eq!(a.inverse, [4, 0, 1, 1, 5, 2, 6, 7]);
    assert_eq!(b.inverse, a.inverse);
    for id in [-1, STRIPE.rows] {
        assert!(STRIPE.plan(&[id], 0, 2).is_err());
    }
}

struct Pair {
    rank: usize,
    socket: RefCell<UnixStream>,
    calls: Cell<usize>,
    /// Kind and shape of every call.
    log: RefCell<Vec<(&'static str, Vec<i32>)>>,
}

impl Pair {
    /// A child process's end, on its stdin ([`two_ranks`]).
    fn from_env() -> Result<Self> {
        let socket = UnixStream::from(std::io::stdin().as_fd().try_clone_to_owned()?);
        socket.set_read_timeout(Some(BOUND))?;
        socket.set_write_timeout(Some(BOUND))?;
        Ok(Self {
            rank: std::env::var("LEO_ROW_RANK")?.parse()?,
            socket: RefCell::new(socket),
            calls: Cell::new(0),
            log: RefCell::default(),
        })
    }

    fn swap(&self, kind: &'static str, x: &Array, data: &[u8]) -> Result<Vec<u8>> {
        self.log.borrow_mut().push((kind, x.shape()));
        let n = self.calls.get();
        let tag = format!(
            "{n}:{kind}:{:?}:{:?}:{}\n",
            x.dtype(),
            x.shape(),
            data.len()
        );
        let mut peer = vec![0; data.len()];
        let mut s = self.socket.borrow_mut();
        let send = |s: &mut UnixStream| -> Result<()> {
            s.write_all(tag.as_bytes())?;
            s.write_all(data)?;
            Ok(())
        };
        let mut recv = |s: &mut UnixStream| -> Result<()> {
            let mut header = vec![0; tag.len()];
            s.read_exact(&mut header)?;
            ensure!(header == tag.as_bytes(), "mismatched collective {tag}");
            s.read_exact(&mut peer)?;
            Ok(())
        };
        if self.rank == 0 {
            send(&mut s)?;
            recv(&mut s)?;
        } else {
            recv(&mut s)?;
            send(&mut s)?;
        }
        self.calls.set(n + 1);
        Ok(peer)
    }
}

impl Collective for Pair {
    fn rank(&self) -> usize {
        self.rank
    }
    fn size(&self) -> usize {
        2
    }
    fn window(&self) -> WindowCtx {
        unreachable!()
    }
    fn sum_partial(&self, _: &Array) -> Result<Array> {
        unreachable!()
    }
    fn check(&self) -> Result<()> {
        Ok(())
    }
    fn all_sum(&self, x: &Array) -> Result<Array> {
        if x.dtype() == Dtype::BF16 {
            // the transport's arithmetic: summed in f32, rounded to bf16
            let own = x.to_vec::<bf16>()?;
            let bytes: Vec<u8> = own.iter().flat_map(|v| v.to_ne_bytes()).collect();
            let peer = self.swap("sum", x, &bytes)?;
            let peer = peer
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_ne_bytes(b));
            let sum: Vec<bf16> = own
                .iter()
                .zip(peer)
                .map(|(a, b)| bf16::from_f32(a.to_f32() + b.to_f32()))
                .collect();
            return Ok(Array::from_slice(&sum, &x.shape()));
        }
        let a = x.to_vec::<i32>()?[0];
        let b = self.swap("sum", x, &a.to_ne_bytes())?;
        Ok(Array::from_slice(
            &[a + i32::from_ne_bytes(b.try_into().unwrap())],
            &[1],
        ))
    }
    fn all_gather(&self, x: &Array) -> Result<Array> {
        let local = match x.dtype() {
            Dtype::U8 => x.to_vec::<u8>()?,
            Dtype::F32 => x
                .to_vec::<f32>()?
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect(),
            Dtype::I32 => x
                .to_vec::<i32>()?
                .into_iter()
                .flat_map(i32::to_ne_bytes)
                .collect(),
            _ => unreachable!(),
        };
        let peer = self.swap("gather", x, &local)?;
        let both = if self.rank == 0 {
            [local, peer]
        } else {
            [peer, local]
        }
        .concat();
        let mut shape = x.shape();
        shape[0] *= 2;
        let words = both.as_chunks::<4>().0.iter().copied();
        Ok(match x.dtype() {
            Dtype::U8 => Array::from_slice(&both, &shape),
            Dtype::F32 => {
                Array::from_slice(&words.map(f32::from_ne_bytes).collect::<Vec<_>>(), &shape)
            }
            Dtype::I32 => {
                Array::from_slice(&words.map(i32::from_ne_bytes).collect::<Vec<_>>(), &shape)
            }
            _ => unreachable!(),
        })
    }
}

fn bytes((w, s): (Array, Array)) -> Result<(Vec<u8>, Vec<u32>)> {
    eval(&[&w, &s])?;
    Ok((
        w.to_vec()?,
        s.to_vec::<f32>()?.into_iter().map(f32::to_bits).collect(),
    ))
}

#[test]
fn retained_ring_is_bounded_and_exact_under_eviction() -> Result<()> {
    let _g = leo_mlx::test::gpu_lock();
    // This cap fits one row and the index. Sequential inserts force eviction
    // and cover all 256 scale codes on actual hits, even denormals and NaNs.
    const N: i64 = 64;
    let mut file = tempfile::NamedTempFile::new()?;
    let w: Vec<u8> = (0..N * 256).map(|i| (i + i / 256) as u8).collect();
    let s: Vec<u8> = (0..N * 8).map(|i| i as u8).collect();
    file.write_all(&w)?;
    file.write_all(&s)?;
    let t = EngramRows::open_retained(file.path(), (0, N, 256), (N * 256, N, 8), 512)?;
    assert!((288..=512).contains(&t.retained_bytes()));
    let st = EngramStager::new(&[&t], 1)?;
    let check = |id: i64, owned: bool| -> Result<()> {
        let ids = Array::from_slice(&[id], &[1]);
        let (a, b) = bytes(t.call_prefill(&ids, &st, 0, owned)?)?;
        assert_eq!(a, &w[id as usize * 256..][..256]);
        for (&got, &e) in b.iter().zip(&s[id as usize * 8..]) {
            assert_eq!(
                got,
                match e {
                    0 => 0x0040_0000,
                    255 => 0x7fc0_0000,
                    e => u32::from(e) << 23,
                }
            );
        }
        Ok(())
    };
    let insert = |id: i64| -> Result<()> {
        let (a, b) = t.call(&Array::from_slice(&[id], &[1]))?;
        t.retain(&[id], 0, &a, &b)
    };
    for id in 0..N {
        insert(id)?;
        check(id, false)?;
        assert_eq!(t.retained_hits(), id as usize + 1);
        check(id, true)?;
        check((id + N - 1) % N, false)?;
        assert_eq!(
            t.retained_hits(),
            id as usize + 1,
            "owned bypass and eviction"
        );
    }
    // Independent MLX streams on different threads, sharing the same table.
    std::thread::scope(|scope| -> Result<()> {
        let writer = scope.spawn(|| -> Result<()> {
            for i in 0..128 {
                insert(i % N)?;
            }
            leo_mlx::synchronize()
        });
        for i in 0..128 {
            check(i % N, false)?;
        }
        writer.join().unwrap()
    })
}
fn exercise(pair: &Pair) -> Result<EngramRows> {
    assert!(enabled(Some(pair)), "all standalone lengths");
    let n = STRIPE.rows;
    let off = 664 + n * 256;
    let data: Vec<u8> = (0..off + n * 8).map(|i| (i + i / 256) as u8).collect();
    let mut f = tempfile::NamedTempFile::new()?;
    f.write_all(&data)?;
    let table = EngramRows::open_retained(f.path(), (664, n, 256), (off, n, 8), 4_000_000)?;
    let mixed = (0..160)
        .flat_map(|i| [i * 3, 2048 + i * 3])
        .chain([61, 63, 64, 2047, 2048, 4095, 4096, 12287, 61])
        .collect::<Vec<_>>();
    let marker = Array::from_slice(&[pair.rank as i32], &[1]);
    let repeated: Vec<_> = [2048, 61, 61].into_iter().cycle().take(4096).collect();
    for affected in 0..2 {
        // 1-3: the affected rank's job failed partway, failed at once, or had its advice refused.
        // 13-16: only its job is not laid out when its op starts: a reader that holds it past the op's (shortened)
        // deadline or a while, one that fails, and a run's end while the op waits.
        for mode in 0..=16 {
            let ids: &[i64] = match mode {
                0 => &[2048],
                11 => &repeated[..4095],
                12 => &repeated,
                8 => &[0, 1, 1, 61, 63, 64],
                9 => &[2048, 2050, 2051, 2050],
                _ => &mixed,
            };
            let target = pair.rank == affected;
            let staged = STRIPE.stage_ids(ids, Some((pair.rank, 2)));
            let owns = |id: i64| (id / 2048) as usize % 2 == pair.rank;
            assert!(
                staged
                    .iter()
                    .copied()
                    .eq(ids.iter().copied().filter(|&id| owns(id)))
            );
            if target {
                match mode {
                    1 => stage_test_fault(1),
                    2 | 15 => stage_test_fault(4),
                    3 => stage_test_fault(5),
                    13 | 14 | 16 => stage_test_fault(3),
                    _ => (),
                }
                stage_test_wait(if mode == 13 { 30 } else { 5_000 });
            }
            let st = EngramStager::new(&[&table], 1)?;
            let mut held = None;
            if target && mode == 5 {
                st.stage(0, 0, &staged);
                held = Some(table.call_staged(&Array::from_slice(&staged[..1], &[1]), &st, 0)?);
                st.stage(0, 1, &staged);
                st.stage(0, 2, &staged);
                assert_eq!(st.counters().declined, 1);
            } else if matches!(mode, 6 | 7 | 10) {
                assert!(st.carry(0, 2, &staged));
                st.clear_keeping_carried();
                if target && mode == 6 {
                    assert!(st.discard(0, 2));
                }
                if target && mode == 7 {
                    st.clear();
                }
            } else {
                st.stage(0, 2, &staged);
            }
            if mode <= 12 {
                assert!(st.wait_idle(BOUND));
                stage_test_fault(0);
            }
            assert_eq!(pair.all_sum(&marker)?.to_vec::<i32>()?, [1]);
            let before = pair.calls.get();
            if target {
                std::thread::sleep(Duration::from_millis(1));
            }
            let rows = std::thread::scope(|scope| {
                if target && matches!(mode, 14 | 16) {
                    scope.spawn(|| {
                        std::thread::sleep(Duration::from_millis(40));
                        if mode == 14 {
                            stage_test_fault(0);
                        } else {
                            st.clear();
                        }
                    });
                }
                STRIPE.read(ids, pair, 256, &table, |local| {
                    assert!(local.iter().copied().all(owns));
                    assert!(local.is_sorted());
                    table.call_prefill(
                        &Array::from_slice(local, &[local.len() as i32]),
                        &st,
                        2,
                        true,
                    )
                })
            })?;
            stage_test_fault(0);
            assert_eq!(pair.calls.get(), before + 2);
            assert_eq!(pair.all_gather(&marker)?.to_vec::<i32>()?, [0, 1]);
            let mut local = staged.to_vec();
            local.sort_unstable();
            local.dedup();
            let mut peer: Vec<_> = ids.iter().copied().filter(|&id| !owns(id)).collect();
            peer.sort_unstable();
            peer.dedup();
            let m = local.len().max(peer.len());
            assert_eq!(rows.w.shape(), [2 * m as i32, 256]);
            assert_eq!(rows.s.shape(), [2 * m as i32, 8]);
            if local.is_empty() {
                let start = pair.rank * m;
                assert!(
                    rows.w.to_vec::<u8>()?[start * 256..][..m * 256]
                        .iter()
                        .all(|&x| x == 0)
                );
                assert!(
                    rows.s.to_vec::<f32>()?[start * 8..][..m * 8]
                        .iter()
                        .all(|&x| x.to_bits() == 0)
                );
            }
            let got = bytes(rows.ordered()?)?;
            let hits = table.retained_hits();
            let unsplit = table.call(&Array::from_slice(ids, &[ids.len() as i32]))?;
            assert_eq!(got, bytes(unsplit)?);
            if !peer.is_empty() {
                assert!(
                    table.retained_hits() > hits,
                    "decode-style read reused peer bytes"
                );
            }
            let mut encodings = [false; 256];
            for (i, &id) in ids.iter().enumerate() {
                let w = (664 + id * 256) as usize;
                assert_eq!(&got.0[i * 256..][..256], &data[w..w + 256]);
                let s = (off + id * 8) as usize;
                for (j, &e) in data[s..s + 8].iter().enumerate() {
                    encodings[e as usize] = true;
                    let bits = match e {
                        0 => 0x0040_0000,
                        255 => 0x7fc0_0000,
                        e => u32::from(e) << 23,
                    };
                    assert_eq!(got.1[i * 8 + j], bits);
                }
            }
            if ids == mixed {
                assert!(encodings.iter().all(|&b| b));
            }
            let c = st.counters();
            if target {
                match mode {
                    1 => assert!(c.copied_rows > 0 && c.fallback_rows > 0),
                    14 => assert!(c.wait_ns > 0),
                    2 | 15 => assert_eq!((c.failed, c.copied_rows), (1, 0)),
                    16 => assert_eq!(c.incomplete, 1),
                    _ => (),
                }
                assert_eq!(c.timeouts, u64::from(mode == 13));
            }
            if !target || !matches!(mode, 1 | 2 | 13 | 15 | 16) {
                // A job that ended before the op leaves nothing to advise, another at most the chunk in hand.
                let rest = (c.timeouts, c.advised_rows);
                assert_eq!(rest, (0, c.fallback_rows), "mode {mode}");
                let most = if mode <= 12 { 0 } else { 128 };
                assert!(c.fallback_rows <= most, "mode {mode}: {c:?}");
            }
            drop(held);
        }
    }
    Ok(table)
}

#[test]
#[ignore = "child of two_rank_rows, under the parent's GPU lock"]
fn rank_child() -> Result<()> {
    let pair = Pair::from_env()?;
    let rank = pair.rank;
    // A private process owns this timeline. Retention follows the gathers;
    // only genuine peer rows, never padding, count toward the payload.
    let trace = tempfile::NamedTempFile::new()?;
    leo_mlx_sys::tp::timeline_start(trace.path().to_str().unwrap(), 0)?;
    let table = exercise(&pair)?;
    leo_mlx_sys::tp::timeline_flush();
    let events = std::fs::read_to_string(trace.path())?;
    let events: Vec<serde_json::Value> = events
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let named = |name: &str| -> Vec<_> { events.iter().filter(|e| e["name"] == name).collect() };
    let at = |e: &serde_json::Value, k: &str| e[k].as_u64().unwrap();
    let retained = named("engram_retain");
    assert!(!retained.is_empty());
    assert_eq!(retained.len(), named("engram_retain_queue").len());
    for e in retained {
        assert_eq!(e["bytes"].as_u64(), e["id"].as_u64().map(|n| n * 288));
        assert!(e["end_ns"].as_u64() >= e["start_ns"].as_u64());
    }
    // The waits are asleep and apart from the copies. Each rank had every way one ends (done, dropped, deadline).
    let waits = named("engram_rows_wait");
    for ended in 0..3 {
        assert!(waits.iter().any(|e| at(e, "bytes") == ended), "{ended}");
    }
    let mut long = 0;
    for w in &waits {
        let (from, to) = (at(w, "start_ns"), at(w, "end_ns"));
        if to - from > 20_000_000 {
            assert!(at(w, "aux") < (to - from) / 10, "thread CPU time: {w}");
            long += 1;
        }
        for name in ["engram_rows_copy", "engram_rows_fallback"] {
            let apart = |e: &&serde_json::Value| at(e, "end_ns") <= from || at(e, "start_ns") >= to;
            assert!(named(name).iter().all(apart), "{name} overlaps {w}");
        }
    }
    assert!(long >= 1, "the waits to a deadline are long");
    // modes 1, 2, 13, 15 and 16, and any op that found a chunk in the reader's hand
    assert!(named("engram_rows_fallback").len() >= 5);
    assert!(!named("engram_read").is_empty());
    std::fs::write(std::env::var("LEO_ROW_DONE")?, b"ok")?;
    if rank == 1 {
        // The empty owner's first packet is an ASCII header and zeros. Stay
        // connected without replying until rank 0 signals its timeout.
        let mut reader = std::io::BufReader::new(pair.socket.into_inner());
        let mut packet = Vec::new();
        std::io::BufRead::read_until(&mut reader, 255, &mut packet)?;
        assert_eq!(packet.last(), Some(&255));
    } else {
        let fail = || {
            STRIPE
                .read(&[2048], &pair, 256, &table, |_| unreachable!())
                .err()
                .unwrap()
        };
        pair.socket
            .borrow()
            .set_read_timeout(Some(Duration::from_millis(100)))?;
        let err = fail();
        assert!(matches!(
            err.downcast_ref::<std::io::Error>().unwrap().kind(),
            std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
        ));
        pair.socket.borrow_mut().write_all(&[255])?;
        pair.socket.borrow().set_read_timeout(Some(BOUND))?;
        assert_eq!(pair.socket.borrow_mut().read(&mut [0])?, 0);
        assert!(fail().is::<std::io::Error>());
    }
    Ok(())
}

/// Runs the ignored test `child` of this module as two processes, the ranks of a [`Pair`], and returns what each
/// wrote to `LEO_ROW_DONE`.
fn two_ranks(child: &str) -> Result<[String; 2]> {
    let mut ranks = Ranks::new(tempfile::tempdir()?);
    let (a, b) = UnixStream::pair()?;
    for (rank, socket) in [a, b].into_iter().enumerate() {
        let done = ranks.dir.path().join(rank.to_string());
        ranks.spawn(
            Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    &format!("prefill::engram::split::tests::{child}"),
                    "--ignored",
                    "--nocapture",
                ])
                .env("LEO_ROW_RANK", rank.to_string())
                .env("LEO_ROW_DONE", done)
                .stdin(Stdio::from(OwnedFd::from(socket))),
        );
    }
    let ranks = ranks.wait();
    let done = |rank: &str| std::fs::read_to_string(ranks.dir.path().join(rank));
    Ok([done("0")?, done("1")?])
}

#[test]
fn two_rank_rows() -> Result<()> {
    let _lock = leo_mlx::test::gpu_lock();
    assert_eq!(two_ranks("rank_child")?, ["ok", "ok"]);
    Ok(())
}

#[test]
#[ignore = "child of two_rank_prefill, under the parent's GPU lock"]
fn prefill_child() -> Result<()> {
    use crate::prefill::pipeline;
    let pair = Pair::from_env()?;
    // The parent reserves both ranks' memory; each child opens its own Metal caches.
    leo_lock::test_gpu::init_context(leo_mlx_sys::shim::open_test_context);
    leo_mlx::memory::set_cache_limit(1_000_000_000);
    let mut m = crate::test_models::plain_rank(pair.rank);
    // Up to the last Engram layer and one more: the layers above it only repeat the same sums.
    m.cfg.text_config.num_hidden_layers = 16;
    let (layers, engram) = (m.cfg.n_layers(), m.cfg.engram_layers());
    assert_eq!(engram, [1, 14]);
    let stager = m.prefill.engram.stager();

    // Two runs, the first told the second's chunk. Two chunks are the fewest with more reads than the stager holds
    // jobs, so that the first run refills it while a read still needs the oldest job. Every chunk has its own row
    // count, which names it in the log.
    let sizes = [64, 37, 32];
    let tokens = crate::fixtures::token_ids(sizes.iter().sum(), 31, m.cfg.vocab());
    let mut rest = tokens.as_slice();
    let chunks: Vec<&[u32]> = sizes
        .iter()
        .map(|&n| rest.split_off(..n).unwrap())
        .collect();
    let (first, second) = chunks.split_at(2);
    assert!(first.len() * engram.len() > pipeline::READS_AHEAD);
    let mut cache = m.new_cache();
    // The request was in line before: its rows' pages are read ahead, which takes no job's place and changes no bit.
    m.read_ahead(&[(9, &tokens)], &pair);
    let t0 = std::time::Instant::now();
    while stager.counters().ahead_pages == 0 {
        assert!(t0.elapsed() < BOUND, "nothing read ahead");
        std::thread::sleep(Duration::from_millis(1));
    }
    let mut digests = Vec::new();
    for (run, next) in [(first, Some(second)), (second, None)] {
        pair.log.borrow_mut().clear();
        pipeline::run(&m, run, &[], &mut cache, &pair, false, None, next)?;
        // The collectives in the schedule's order: a chunk's rows of layer 1 are gathered on that layer's own
        // attention half, after the chunk's two layer 0 sums, those of layer 14 four layers ahead.
        let mut log = pair.log.take().into_iter();
        for s in pipeline::schedule(run.len(), layers, pipeline::LAG) {
            if [2, 20].contains(&s.half) {
                for width in [256, 8] {
                    let (kind, shape) = log.next().unwrap();
                    assert_eq!((kind, shape[1]), ("gather", width), "{s:?}");
                }
            }
            let rows = run[s.chunk].len() as i32;
            let want = ("sum", vec![1, rows, m.cfg.dim() as i32]);
            assert_eq!(log.next(), Some(want), "{s:?}");
        }
        assert_eq!(log.next(), None);
        digests.push(cache.digest());
    }
    // Every read of both runs found the job staged (or carried) for it: none was dropped to make room.
    let c = stager.counters();
    assert_eq!((c.jobs, c.declined, c.dropped), (6, 0, 0), "{c:?}");
    assert_eq!(stager.untaken(), 0);
    assert!(stager.wait_idle(BOUND));
    assert_eq!(stager.counters().live, 0);

    // Both runs' bits are those of whole reads on each rank, which a batched prefill's parts make on their first half.
    let mut whole = m.new_cache();
    for (run, digest) in [first, second].into_iter().zip(&digests) {
        for tokens in run {
            let mut part = crate::prefill::batch::PrefillPart {
                tokens,
                cache: &mut whole,
                taps: false,
            };
            m.prefill_batch(std::slice::from_mut(&mut part), &pair)?;
        }
        assert_eq!(*digest, whole.digest());
    }
    std::fs::write(std::env::var("LEO_ROW_DONE")?, format!("{digests:?}"))?;
    Ok(())
}

/// The prefill pipeline on two ranks of the reduced model (one shard on both, so its sums are twice a partial): the
/// order of its collectives, the jobs its Engram reads take, and its cache ([`prefill_child`]).
#[test]
fn two_rank_prefill() -> Result<()> {
    // Both ranks and the weights they map (measured: docs/check-performance.md, "Admission").
    let _lock = leo_mlx::test::gpu_lock_for(10_000_000_000);
    let [a, b] = two_ranks("prefill_child")?;
    assert_eq!(a, b);
    Ok(())
}
