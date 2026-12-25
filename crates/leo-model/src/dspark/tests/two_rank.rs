//! The batched cycle ([`Cycle::step_batch`], what `leo-rank` runs for several streams) on two ranks, two processes
//! over a socket: the same collectives in the same order with the same bytes, and the same outcomes
//! ([`two_rank_step_batch`]). The same for the prefill of a hit whose replay and first chunk are one forward
//! ([`two_rank_crossing`]).

use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command};
use std::time::Duration;

use half::bf16;
use leo_lock::test_gpu;
use leo_weights::WeightSource;

use super::groups::ONE_TOKEN;
use super::*;
use crate::cache::{from_host_bytes, host_bytes};
use crate::dspark::verify::index::block_index_ok;
use crate::fixtures::Weights;
use crate::kernels::dspark_verify::native::qualify::qualified_machine;
use crate::kernels::dspark_verify::native::tests::{CALLS, PACKS};
use crate::kernels::dspark_verify::native_head::{DRAFT_ROWS, tests::CALLS as HEAD_CALLS};

/// The bound on everything here that waits: the parent for its ranks, a rank for its peer.
const BOUND: Duration = Duration::from_secs(120);

/// What a collective is: kind, shape and dtype.
type Tag = (char, Vec<i32>, String);

/// One collective as a rank issued it: kind, shape, dtype and a hash of the bytes it returned.
type Issued = (char, Vec<i32>, String, u64);

fn fnv(bits: impl Iterator<Item = u32>) -> u64 {
    bits.fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Polls `f` until it gives a value, for at most [`BOUND`].
fn poll<T>(what: &str, mut f: impl FnMut() -> Option<T>) -> T {
    let t0 = Instant::now();
    loop {
        if let Some(v) = f() {
            return v;
        }
        assert!(t0.elapsed() < BOUND, "timed out: {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// A rank's end of the pair of processes ([`two_rank_step_batch`]): the sums and gathers really exchange the ranks'
/// bytes over a socket (summed in f32 and rounded to the operand's dtype, gathered as they are in rank order: the
/// transport's arithmetic). A rank that finds its peer in another collective (another kind, shape or dtype) or silent
/// fails instead of waiting, and every collective is recorded with a hash of the bytes it returned. The target's fused
/// producer and consumer sums run through `window()` on the loopback window, which has no peer to wait for: the two
/// ranks hold the same shard, so those sums are each rank's own partial on both.
struct Pair {
    rank: usize,
    stream: Mutex<TcpStream>,
    inner: Identity,
    log: Mutex<Vec<Issued>>,
}

impl Pair {
    /// Rank 0 listens on a free port and publishes it in `dir`; rank 1 connects to it.
    fn connect(rank: usize, dir: &Path) -> Self {
        let file = dir.join("port");
        let stream = if rank == 0 {
            let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
            let port = listener.local_addr().unwrap().port();
            let new = dir.join("port.new");
            std::fs::write(&new, port.to_string()).unwrap();
            std::fs::rename(&new, &file).unwrap();
            listener.set_nonblocking(true).unwrap();
            let s = poll("rank 1 never connected", || match listener.accept() {
                Ok((s, _)) => Some(s),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => None,
                Err(e) => panic!("accept: {e}"),
            });
            s.set_nonblocking(false).unwrap();
            s
        } else {
            let port: u16 = poll("rank 0 never listened", || {
                std::fs::read_to_string(&file).ok()
            })
            .parse()
            .unwrap();
            TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), BOUND).unwrap()
        };
        stream.set_read_timeout(Some(BOUND)).unwrap();
        stream.set_write_timeout(Some(BOUND)).unwrap();
        stream.set_nodelay(true).unwrap();
        Self {
            rank,
            stream: Mutex::new(stream),
            inner: Identity::new(rank, 2),
            log: Mutex::new(vec![]),
        }
    }

    /// Sends `tag` and `data`, receives the peer's (rank 0 sends first, rank 1 receives first: no buffer to fill).
    fn swap(&self, tag: &str, data: &[u8]) -> (String, Vec<u8>) {
        let mut s = self.stream.lock().unwrap();
        let send = |s: &mut TcpStream| {
            let mut buf = Vec::with_capacity(8 + tag.len() + data.len());
            buf.extend((tag.len() as u32).to_le_bytes());
            buf.extend(tag.as_bytes());
            buf.extend((data.len() as u32).to_le_bytes());
            buf.extend(data);
            s.write_all(&buf).expect("the peer is gone");
        };
        let recv = |s: &mut TcpStream| {
            let mut n = [0u8; 4];
            s.read_exact(&mut n)
                .expect("the peer issued no collective: the ranks' sequences diverged");
            let mut t = vec![0u8; u32::from_le_bytes(n) as usize];
            s.read_exact(&mut t).unwrap();
            s.read_exact(&mut n).unwrap();
            let mut d = vec![0u8; u32::from_le_bytes(n) as usize];
            s.read_exact(&mut d).unwrap();
            (String::from_utf8(t).unwrap(), d)
        };
        if self.rank == 0 {
            send(&mut s);
            recv(&mut s)
        } else {
            let got = recv(&mut s);
            send(&mut s);
            got
        }
    }

    /// Exchanges `x` with the peer: (this rank's bytes, the peer's, the collective's description).
    fn exchange(&self, kind: char, x: &Array) -> (Vec<u8>, Vec<u8>, Tag) {
        eval(&[x]).unwrap();
        let own = host_bytes(x).unwrap();
        let tag = (kind, x.shape(), format!("{:?}", x.dtype()));
        let text = format!("{tag:?}");
        let (peer_tag, peer) = self.swap(&text, &own);
        assert_eq!(
            peer_tag,
            text,
            "rank {} issued {text} while its peer issued {peer_tag}: the ranks' collectives diverged (after {} collectives)",
            self.rank,
            self.log.lock().unwrap().len()
        );
        (own, peer, tag)
    }

    /// `bytes` as an array of `x`'s dtype, recorded as what the collective `tag` returned.
    fn returned(&self, tag: Tag, x: &Array, bytes: &[u8], shape: &[i32]) -> Array {
        let hash = fnv(bytes.iter().map(|&b| u32::from(b)));
        self.log.lock().unwrap().push((tag.0, tag.1, tag.2, hash));
        from_host_bytes(bytes, shape, x.dtype()).unwrap()
    }

    fn sum(&self, kind: char, x: &Array) -> Array {
        let (own, peer, tag) = self.exchange(kind, x);
        let sum: Vec<u8> = match x.dtype() {
            Dtype::BF16 => (own.as_chunks().0.iter().zip(peer.as_chunks().0))
                .map(|(a, b)| bf16::from_le_bytes(*a).to_f32() + bf16::from_le_bytes(*b).to_f32())
                .flat_map(|s| bf16::from_f32(s).to_le_bytes())
                .collect(),
            Dtype::F32 => (own.as_chunks().0.iter().zip(peer.as_chunks().0))
                .map(|(a, b)| f32::from_le_bytes(*a) + f32::from_le_bytes(*b))
                .flat_map(f32::to_le_bytes)
                .collect(),
            d => panic!("a sum of {d:?}"),
        };
        self.returned(tag, x, &sum, &x.shape())
    }
}

impl Collective for Pair {
    fn rank(&self) -> usize {
        self.rank
    }
    fn size(&self) -> usize {
        2
    }
    fn sum_partial(&self, x: &Array) -> Result<Array> {
        Ok(self.sum('s', x))
    }
    fn all_sum(&self, x: &Array) -> Result<Array> {
        Ok(self.sum('a', x))
    }
    fn all_gather(&self, x: &Array) -> Result<Array> {
        let (own, peer, tag) = self.exchange('g', x);
        let both = if self.rank == 0 {
            [own, peer].concat()
        } else {
            [peer, own].concat()
        };
        let mut shape = x.shape();
        shape[0] *= 2;
        Ok(self.returned(tag, x, &both, &shape))
    }
    fn window(&self) -> leo_tp::WindowCtx {
        self.inner.window()
    }
    fn check(&self) -> Result<()> {
        Ok(())
    }
}

/// One request of the test.
struct Req {
    /// The prompt's length.
    n: usize,
    seed: u64,
    /// (temperature, top_p); None: greedy.
    sampling: Option<(f32, f32)>,
    /// Logit biases, of the target's and the draft's picks alike.
    biases: &'static [(u32, f32)],
    /// The drafts each cycle verifies.
    width: usize,
    /// Per step, the draft to corrupt of the target's own tokens (`width` or more: none); None: the draft's own
    /// drafts.
    corrupt: Option<[usize; 3]>,
    /// Per step, the tokens it may emit.
    emit: [usize; 3],
}

impl Req {
    /// The request at depth 5 after its prefill, with the prefill's taps, and its cache.
    fn start(&self, m: &Model, d: &Draft, comm: &dyn Collective) -> (Cycle, Cache) {
        self.start_with(m, d, adaptive(5), comm)
    }

    fn start_with(
        &self,
        m: &Model,
        d: &Draft,
        policy: Policy,
        comm: &dyn Collective,
    ) -> (Cycle, Cache) {
        let mut rng = ChaCha20Rng::seed_from_u64(self.seed);
        let prompt: Vec<u32> = (0..self.n)
            .map(|_| (sample::uniform(&mut rng) * m.cfg.vocab() as f32) as u32)
            .collect();
        let mut cache = m.new_cache();
        let taps = match self.n {
            1 => vec![],
            n => m
                .prefill_taps(&prompt[..n - 1], &mut cache, &Identity::new(1, 2))
                .unwrap(),
        };
        let sampling = match self.sampling {
            None => Sampling::Greedy,
            Some((t, p)) => sampled(self.seed + 1000, t, p),
        };
        let c = Cycle::start(
            m,
            d,
            &mut cache,
            &prompt,
            &taps,
            policy,
            self.biases,
            sampling,
            comm,
        )
        .unwrap();
        (c, cache)
    }
}

/// The tokens a [`ONE_TOKEN`] request may emit per step: too few left after its cycle for a context copy (its
/// history repeats), more than the cycle emits.
const NO_COPY: usize = 8;

/// The argument of [`two_rank_child`] for the runs of [`groups::transitions`], in place of its steps: two requests, the
/// same with the shortlist, and eight.
const ALONE: usize = 0;
const LISTED: usize = 100;
const GROUPS: usize = 8;

/// The routine step's three requests: greedy and sampled, one-token prompts, the draft's own drafts, ragged widths.
/// The random target rejects the first two's; the third's are all accepted ([`ONE_TOKEN`]).
fn short_reqs() -> Vec<Req> {
    let req = |seed, sampling, biases, width, emit| Req {
        n: 1,
        seed,
        sampling,
        biases,
        width,
        corrupt: None,
        emit: [emit; 3],
    };
    let s = Some((0.8, 0.95));
    vec![
        req(21, None, &BIASES, 2, 100),
        req(22, s, &[], 1, 100),
        req(23, s, &ONE_TOKEN, 3, NO_COPY),
    ]
}

/// The long test's requests: prompt lengths in all three regimes (under 128, 128 ..= 512, over 512), greedy and
/// sampled (natural and forced), biased, with forced drafts that give them different accepted counts in the same
/// call. The second request's first step is its activation alone, which ends it; the fourth ends on its limit in the
/// second step and is refused in the third; the last two are sampled with the draft's own drafts in every step, the
/// sixth's rejected by the random target and the seventh's all accepted ([`ONE_TOKEN`]). So the call's streams, rows
/// and drafting streams change from step to step. The fourth is sampled at a low temperature: its nucleus is the
/// target's top token, so its forced drafts are accepted up to the corrupted one, as a greedy request's are (at 0.8
/// this random target accepts none).
fn long_reqs() -> Vec<Req> {
    let req = |n, seed, sampling, biases, width, corrupt, emit| Req {
        n,
        seed,
        sampling,
        biases,
        width,
        corrupt,
        emit,
    };
    let s = Some((0.8, 0.95));
    let free = [100; 3];
    vec![
        req(300, 21, None, &BIASES, 5, Some([5, 2, 5]), free),
        req(40, 22, s, &[], 4, None, [1, 100, 100]),
        req(640, 23, None, &[], 2, Some([1, 5, 5]), free),
        req(
            130,
            24,
            Some((0.001, 0.95)),
            &[],
            5,
            Some([3, 5, 5]),
            [100, 1, 100],
        ),
        req(100, 25, None, &BIASES, 3, Some([2, 5, 5]), free),
        req(520, 26, s, &[], 4, None, free),
        req(60, 27, s, &ONE_TOKEN, 3, None, [NO_COPY; 3]),
    ]
}

/// The steps of [`two_rank_step_batch_full_windows`], which name [`full_reqs`].
const FULL_STEPS: usize = 2;

/// Eight requests whose windows are full from the first verify on (128 tokens or more), selecting token by token and
/// (the seventh, of 1,023 tokens or more) on the whole block: 32 rows. The first ends on its limit in the first step, so
/// the second has 26 rows of seven streams. The first four are requests of [`long_reqs`], with other limits, and the last
/// is as its last.
fn full_reqs() -> Vec<Req> {
    let req = |n, seed, sampling, biases, width, corrupt, emit| Req {
        n,
        seed,
        sampling,
        biases,
        width,
        corrupt,
        emit: [emit; 3],
    };
    let s = Some((0.8, 0.95));
    let low = Some((0.001, 0.95));
    vec![
        req(300, 21, None, &BIASES, 5, Some([5; 3]), 2),
        req(640, 23, None, &[], 2, Some([1, 5, 5]), 100),
        req(130, 24, low, &[], 5, Some([3, 5, 5]), 100),
        req(520, 26, s, &[], 4, None, 100),
        req(200, 28, s, &[], 1, None, 100),
        req(450, 29, None, &[], 2, None, 100),
        req(1100, 30, s, &[], 2, None, 100),
        req(150, 27, s, &ONE_TOKEN, 3, None, NO_COPY),
    ]
}

/// The requests of [`two_rank_step_batch_groups`]: windows that fill and full ones, so blocks drafted after the read and
/// prepared ones; the second's and the seventh's drafts are all accepted; the third is greedy.
fn group_reqs() -> Vec<Req> {
    let s = Some((1.0, 0.95));
    [
        (140, s, &BIASES),
        (150, s, &ONE_TOKEN),
        (133, None, &BIASES),
        (40, s, &BIASES),
        (131, s, &BIASES),
        (60, s, &BIASES),
        (30, s, &ONE_TOKEN),
        (300, s, &BIASES),
    ]
    .into_iter()
    .zip(61..)
    .map(|((n, sampling, biases), seed)| Req {
        n,
        seed,
        sampling,
        biases,
        width: 0,
        corrupt: None,
        emit: [100; 3],
    })
    .collect()
}

/// Sets what the streams `live` verify in step `step`: the draft's own first `width` drafts, or the target's own
/// tokens on the call's kernel band (the call's blocks verified on copies of the caches, the targets fed back as
/// drafts to their fixed point) with one draft corrupted. Returns each one's drafts.
fn arrange(
    m: &Model,
    step: usize,
    reqs: &[Req],
    cs: &mut [(Cycle, Cache)],
    live: &[usize],
    comm: &dyn Collective,
) -> Vec<Vec<u32>> {
    let mut y: Vec<Vec<u32>> = live
        .iter()
        .map(|&i| {
            let Proposal::Block(b) = &cs[i].0.next else {
                panic!("stream {i} has no draft block");
            };
            b.drafts.to_vec::<u32>().unwrap()[..reqs[i].width].to_vec()
        })
        .collect();
    let mut stable = live.iter().all(|&i| reqs[i].corrupt.is_none());
    // each pass settles one more draft of at most five, the last one confirms
    for _ in 0..6 {
        if stable {
            break;
        }
        let mut caches: Vec<Cache> = live.iter().map(|&i| cs[i].1.clone()).collect();
        let drafts: Vec<Array> = y
            .iter()
            .map(|y| Array::from_slice(y, &[y.len() as i32]))
            .collect();
        let mut vs: Vec<VerifyStream> = live
            .iter()
            .zip(&mut caches)
            .zip(&drafts)
            .map(|((&i, cache), drafts)| VerifyStream {
                next_main: &cs[i].0.next_main,
                drafts,
                biases: reqs[i].biases,
                sampled: None,
                cache,
            })
            .collect();
        let outs = m.verify_batch(&mut vs, comm).unwrap();
        stable = true;
        for ((out, _), (y, &i)) in outs.iter().zip(y.iter_mut().zip(live)) {
            if reqs[i].corrupt.is_some() {
                let t = out.packet.to_vec::<i32>().unwrap();
                let t: Vec<u32> = t[1..=y.len()].iter().map(|&t| t as u32).collect();
                stable &= t == *y;
                *y = t;
            }
        }
    }
    assert!(
        stable,
        "step {step}: the target's own tokens did not settle"
    );
    for (y, &i) in y.iter_mut().zip(live) {
        let hooks = &mut cs[i].0.test;
        match reqs[i].corrupt {
            Some(at) => {
                if let Some(t) = y.get_mut(at[step]) {
                    *t = (*t + 1) % m.cfg.vocab() as u32;
                }
                hooks.drafts.push_back(y.clone());
            }
            None => hooks.widths.push_back(reqs[i].width),
        }
    }
    y
}

/// One batched step of the streams `at`, with their limits.
fn step(
    cs: &mut [(Cycle, Cache)],
    at: &[usize],
    emit: &[usize],
    (m, d): (&Model, &Draft),
    comm: &Pair,
) -> Vec<Result<Emitted>> {
    let lims: Vec<Limits> = emit
        .iter()
        .map(|&max_emit| Limits {
            max_emit,
            stop: &|_| false,
        })
        .collect();
    let mut streams: Vec<CycleStream> = cs
        .iter_mut()
        .enumerate()
        .filter(|(i, _)| at.contains(i))
        .zip(&lims)
        .map(|((_, (cycle, cache)), lim)| CycleStream { cycle, cache, lim })
        .collect();
    Cycle::step_batch(&mut streams, m, d, comm).unwrap()
}

/// A step's outcome of one stream, as text with every float's bits.
fn outcome(r: &Result<Emitted>) -> String {
    match r {
        Ok(e) => {
            let bits: Vec<u32> = e.logprobs.iter().map(|l| l.to_bits()).collect();
            format!("{:?} {bits:?} ended {}", e.tokens, e.ended)
        }
        Err(e) => format!("error {e:#}"),
    }
}

/// One rank of [`two_rank_step_batch`], run as a child process (`LEO_TWO_RANK=<rank>:<steps>:<dir>`; without it this
/// test does nothing): the reduced target's shard as its rank (rank `r`'s half of the head) and rank `r`'s split of
/// the test draft, the requests through that many batched verify steps over a [`Pair`]: [`short_reqs`] for one step,
/// [`full_reqs`] for [`FULL_STEPS`], [`long_reqs`] for three. Checks the history and
/// writes the outcomes of the requests and the collectives it issued (kind, shape, dtype, hash of the bytes returned)
/// to `<dir>/rank<r>.txt`, one line each.
#[test]
#[ignore = "fixture: launched only by the two-rank batched cycle tests"]
fn two_rank_child() {
    let Some((rank, steps, dir)) = child_spec() else {
        return;
    };
    let m = crate::test_models::plain_rank(rank);
    let mut d = Draft::load_parts(
        &Weights::draft_repeated().unwrap(),
        &Config::from_dir(&leo_paths::test_draft()).unwrap(),
        m.embed.clone(),
        m.head_half.clone(),
        rank,
        2,
    )
    .unwrap();
    if steps == LISTED {
        let w = Weights::reduced_repeated().unwrap();
        let head = w.get("language_model.head.weight").unwrap();
        crate::fixtures::attach_shortlist(&mut d, &head, (rank, 2)).unwrap();
    }
    let comm = Pair::connect(rank, &dir);
    // integers arrive whole: these words differ between the ranks in bits that f32 drops
    let words = [
        [i32::MAX - 1, (1 << 24) + 1, -1],
        [i32::MAX, (1 << 24) + 2, 1],
    ];
    let got = comm.all_gather(&Array::from_slice(&words[rank], &[1, 3]));
    assert_eq!(got.unwrap().to_vec::<i32>().unwrap(), words.concat());
    if [ALONE, LISTED, GROUPS].contains(&steps) {
        // [`groups::transitions`] of two of the long test's sampled requests, or of eight; the last of those does its
        // activation in the first call it shares, the others before
        let (reqs, calls): (_, &[usize]) = match steps {
            GROUPS => (group_reqs(), &[1, 2, 7, 8, 8, 7, 2, 1]),
            _ => (long_reqs().split_off(5), &[1, 1, 2, 2, 1, 1]),
        };
        let start = || -> Vec<(Cycle, Cache)> {
            let start = |(i, r): (usize, &Req)| {
                let (mut c, mut cache) = r.start_with(&m, &d, 5.into(), &comm);
                let lim = Limits {
                    max_emit: 100,
                    stop: &|_| false,
                };
                if i < 7 {
                    c.step(&m, &d, &mut cache, &lim, &comm).unwrap();
                }
                (c, cache)
            };
            reqs.iter().enumerate().map(start).collect()
        };
        let on = (&m, &d, &comm as &dyn Collective);
        let mut lines = vec![];
        if steps == LISTED {
            lines.push(format!("shortlist {:?}", d.shortlist_digest()));
            for (rows, text) in listed::texts() {
                let mut cs = start();
                cs[0].0.history = text;
                // on these weights no listed block's width tells two rules apart
                let (own, _) = groups::transitions(on, cs, calls);
                lines.extend(own.iter().map(|l| format!("{rows:?}: {l}")));
            }
        } else {
            let told;
            (lines, told) = groups::transitions(on, start(), calls);
            assert!(told > 0);
        }
        write_log(&comm, &dir, lines);
        return;
    }
    let reqs = match steps {
        1 => short_reqs(),
        FULL_STEPS => full_reqs(),
        _ => long_reqs(),
    };
    let mut cs: Vec<(Cycle, Cache)> = reqs.iter().map(|r| r.start(&m, &d, &comm)).collect();
    let mut lines: Vec<String> = vec![];
    // as a launch does: on a qualified machine the verify calls run their projections and their head on the tensor unit,
    // and the draft passes theirs
    let native = steps > 1 && m.qualify_tensor_unit(Some(&mut d), &comm).unwrap();
    assert_eq!(native, steps > 1 && qualified_machine().is_ok());
    lines.push(format!("on the tensor unit: {native}"));

    // The activation's two tokens, which need no verify, but for a request that emits one token in the first step.
    let first: Vec<usize> = (0..reqs.len()).filter(|&i| reqs[i].emit[0] > 1).collect();
    let got = step(&mut cs, &first, &vec![100; first.len()], (&m, &d), &comm);
    for (&i, g) in first.iter().zip(&got) {
        assert_eq!(g.as_ref().unwrap().tokens.len(), 2, "stream {i}");
        lines.push(format!("activation stream {i}: {}", outcome(g)));
    }

    let all: Vec<usize> = (0..reqs.len()).collect();
    for s in 0..steps {
        let ended: Vec<bool> = cs.iter().map(|(c, _)| c.ended).collect();
        let live: Vec<usize> = (0..reqs.len())
            .filter(|&i| !ended[i] && cs[i].0.first.is_none())
            .collect();
        let drafts = arrange(&m, s, &reqs, &mut cs, &live, &comm);
        let position = |c: &Cache| crate::decode::position(c).unwrap() as usize;
        let before: Vec<usize> = cs.iter().map(|(_, c)| position(c)).collect();
        let emit: Vec<usize> = reqs.iter().map(|r| r.emit[s]).collect();
        CALLS.set(0);
        HEAD_CALLS.set(0);
        PACKS.set(0);
        let got = step(&mut cs, &all, &emit, (&m, &d), &comm);
        let (calls, packs, head_calls) = (CALLS.get(), PACKS.get(), HEAD_CALLS.get());
        for (i, g) in got.iter().enumerate() {
            let what = format!("step {s} stream {i}");
            lines.push(format!("{what}: {}", outcome(g)));
            match g {
                Ok(e) => {
                    assert!(!ended[i], "{what}: ran after its end");
                    assert_eq!(e.ended, e.tokens.len() == emit[i], "{what}: {e:?}");
                    assert_eq!(e.tokens.len(), e.logprobs.len(), "{what}");
                }
                Err(e) => {
                    assert!(ended[i], "{what}: {e:#}");
                    assert_eq!(format!("{e:#}"), "the request has ended", "{what}");
                }
            }
        }
        // every live stream's verify: in one shared ragged block, of the arranged drafts, rolled back to the
        // emitted tokens
        let rows: usize = live.iter().map(|&i| reqs[i].width + 1).sum();
        assert!(
            live.len() >= 2 && NATIVE_ROWS.contains(&rows),
            "{rows} rows"
        );
        eprintln!(
            "step {s}: {rows} rows, {calls} calls of the tensor unit's kernels, {packs} packs"
        );
        // `kernels::dspark_verify::native`: per layer seven dispatches for the attention, one of them a pack beside a
        // stream that is still filling its window, and three for the shared expert, one of them a pack; two per Engram
        // projection, whose operand takes no pack, and one per index source when a stream selects on its block
        let filling = live.iter().any(|&i| before[i] < m.cfg.window());
        assert!(
            steps != FULL_STEPS || !filling,
            "step {s}: a window still fills"
        );
        let select = live.iter().any(|&i| block_index_ok(&m.cfg, before[i]));
        assert_eq!(
            select,
            steps == FULL_STEPS,
            "step {s}: a stream selects on its block"
        );
        let (layers, engram, queries) = if native {
            let queries = m.cfg.index_source_layers().len() * usize::from(select);
            (m.cfg.n_layers(), m.engram.layer_ids.len(), queries)
        } else {
            (0, 0, 0)
        };
        assert_eq!(
            (calls, packs),
            (
                (7 + 3) * layers + 2 * engram + queries,
                layers * (1 + usize::from(filling))
            ),
            "step {s}: calls of the tensor unit's kernels and packs"
        );
        // Two dispatches per head: the verify's, and that of each batched draft pass with rows for the tensor unit. A step
        // can have two such passes: before the host read for the live streams whose rings are full, and after it for those
        // that go on without a block they could adopt (none was prepared, or fewer tokens were emitted than accepted).
        let passes = [
            |c: &Cycle| c.records().last().is_some_and(|r| r.prepared),
            |c: &Cycle| c.records().last().is_some_and(|r| !r.adopted) && !c.ended,
        ];
        let on_tensor_unit = |drafts: &fn(&Cycle) -> bool| {
            let depths = (live.iter().map(|&i| &cs[i].0))
                .filter(|c| drafts(c))
                .map(|c| c.depth);
            let depths: Vec<usize> = depths.collect();
            depths.len() >= 2 && DRAFT_ROWS.contains(&depths.iter().sum::<usize>())
        };
        let passes = passes.iter().filter(|p| on_tensor_unit(p)).count();
        let want = if native { 2 + 2 * passes } else { 0 };
        eprintln!("step {s}: {head_calls} calls of its heads");
        assert_eq!(head_calls, want, "step {s}: calls of its heads");
        for (&i, drafts) in live.iter().zip(&drafts) {
            let what = format!("step {s} stream {i}");
            let (c, cache) = &cs[i];
            let r = c.records().last().unwrap();
            assert_eq!(c.records().len(), s + 1, "{what}");
            assert_eq!((r.rows, r.depth), (reqs[i].width + 1, 5), "{what}");
            assert_eq!(c.test.block_rows.last(), Some(&rows), "{what}");
            assert_eq!((r.call_rows, r.call_streams), (rows, live.len()), "{what}");
            let last = c.test.last.as_ref().unwrap();
            assert_eq!(&last.drafts, drafts, "{what}");
            let taps = ops::astype(&last.taps, Dtype::F32).unwrap();
            let taps = taps.to_vec::<f32>().unwrap();
            lines.push(format!(
                "verified {what}: drafts {:?}, targets {:?}, taps {}",
                last.drafts,
                last.targets,
                fnv(taps.iter().map(|x| x.to_bits()))
            ));
            assert!(!r.copy, "{what}: a context copy");
            assert_eq!(
                r.accepted,
                r.accepted_in_graph.min(emit[i] - 1),
                "{what}: {r:?}"
            );
            assert_eq!(position(cache), before[i] + r.accepted + 1, "{what}");
            if let Some(at) = reqs[i].corrupt {
                assert_eq!(r.accepted_in_graph, at[s].min(reqs[i].width), "{what}");
            }
        }
        for (i, (c, cache)) in cs.iter().enumerate() {
            let records: Vec<CycleRecord> = c
                .records()
                .iter()
                .map(|r| CycleRecord {
                    ms: 0.0,
                    ..r.clone()
                })
                .collect();
            let next = match &c.next {
                Proposal::Block(b) => b.drafts.to_vec::<u32>().unwrap(),
                _ => panic!("stream {i} has no draft block"),
            };
            if c.sampling.params().is_some() {
                assert_eq!(draws(c), draws_expected(c), "step {s} stream {i}: draws");
            }
            lines.push(format!(
                "state {s} stream {i}: records {records:?}, {} draws, next {next:?}, rings {}, cache {:?}",
                draws(c),
                c.rings.offset(),
                cache.digest()
            ));
        }
    }
    check_history(&reqs, &cs, steps);
    write_log(&comm, &dir, lines);
}

/// A child's rank, argument and directory ([`run_ranks`]), its process set up as one of two; None when it was not
/// launched as a child.
fn child_spec() -> Option<(usize, usize, PathBuf)> {
    let spec = std::env::var("LEO_TWO_RANK").ok()?;
    // The parent reserves both ranks' memory; each child opens its own Metal caches.
    leo_lock::test_gpu::init_context(leo_mlx_sys::shim::open_test_context);
    // half of a GPU test's buffer cache limit (`gpu_lock_for`'s) for each rank
    leo_mlx::memory::set_cache_limit(1_000_000_000);
    let mut parts = spec.splitn(3, ':');
    let rank = parts.next()?.parse().unwrap();
    let arg = parts.next()?.parse().unwrap();
    Some((rank, arg, parts.next()?.into()))
}

/// Writes a child's outcomes and the collectives it issued for [`run_ranks`].
fn write_log(comm: &Pair, dir: &Path, mut lines: Vec<String>) {
    let log = comm.log.lock().unwrap();
    lines.push(format!("collectives: {}", log.len()));
    lines.extend(log.iter().map(|c| format!("{c:?}")));
    std::fs::write(dir.join(format!("rank{}.txt", comm.rank)), lines.join("\n")).unwrap();
}

/// The [`Pair`]'s sums without a peer: both of its ranks hold one shard, so its sum is twice a rank's partial. It
/// exchanges nothing, so the selection and the Engram reads stay whole.
struct Twice(Identity);

impl Collective for Twice {
    fn rank(&self) -> usize {
        self.0.rank()
    }
    fn size(&self) -> usize {
        2
    }
    fn sum_partial(&self, x: &Array) -> Result<Array> {
        ops::add(x, x)
    }
    fn all_sum(&self, x: &Array) -> Result<Array> {
        ops::add(x, x)
    }
    fn all_gather(&self, x: &Array) -> Result<Array> {
        self.0.all_gather(x)
    }
    fn window(&self) -> leo_tp::WindowCtx {
        self.0.window()
    }
    fn check(&self) -> Result<()> {
        Ok(())
    }
    fn exchanges(&self) -> bool {
        false
    }
}

/// One rank of [`two_rank_crossing`], as [`two_rank_child`]: a hit one unit past `chunk` tokens, whose suffix is one
/// chunk and a tail, over a [`Pair`] and over [`Twice`].
#[test]
#[ignore = "fixture: launched only by the two-rank crossing test"]
fn crossing_child() {
    use crate::blocks::{BlockState, PREFIX_UNIT};
    use crate::dspark::verify::tests::raw;
    use crate::prefill::{replay_hit_in, run_in};
    let Some((rank, chunk, dir)) = child_spec() else {
        return;
    };
    let m = crate::test_models::plain_rank(rank);
    let comm = Pair::connect(rank, &dir);
    let prefix = chunk + PREFIX_UNIT;
    let tokens = crate::fixtures::token_ids(prefix + chunk + 301, 101, m.cfg.vocab());
    let mut cold = m.new_cache();
    for slice in tokens[..prefix].chunks(chunk) {
        let solo = Identity::new(rank, 2);
        run_in(&m, slice, &mut cold, &solo, false, false, chunk).unwrap();
    }
    let blocks = [(0, chunk), (chunk, prefix)].map(|(a, b)| {
        BlockState::from_bytes(&m.cfg, a, b, &cold.read_block_bytes(a, b).unwrap()).unwrap()
    });
    let restored = Cache::from_blocks(&m.cfg, &blocks).unwrap();
    let hit = |comm: &dyn Collective| {
        let mut c = restored.clone();
        let out = replay_hit_in(&m, &tokens, prefix, &mut c, comm, true, true, chunk, None);
        let out = out.unwrap();
        let taps: Vec<_> = out
            .taps
            .iter()
            .map(|(at, t)| (*at, t.shape(), fnv(raw(t).into_iter().map(u32::from))))
            .collect();
        format!(
            "cache {:?}, taps {taps:?}, blocks {:?}",
            c.digest(),
            out.blocks
        )
    };
    let stager = m.prefill.engram.stager();
    let before = stager.counters();
    let got = hit(&comm);
    // Each of the two chunks' Engram reads took the job staged for it.
    let after = stager.counters();
    let jobs = 2 * m.cfg.engram_layers().len() as u64;
    assert_eq!(after.jobs - before.jobs, jobs);
    assert_eq!(
        (after.dropped, after.declined, stager.untaken()),
        (before.dropped, before.declined, 0)
    );
    // Splitting the selection and the Engram reads changed no bit.
    assert_eq!(got, hit(&Twice(Identity::new(rank, 2))));
    {
        let log = comm.log.lock().unwrap();
        let count = |kind: char, dtype: Dtype, rows: usize| {
            let dtype = format!("{dtype:?}");
            log.iter()
                .filter(|c| c.0 == kind && c.2 == dtype && c.1.contains(&(rows as i32)))
                .count()
        };
        let crossing = m.cfg.window() + chunk;
        for rows in [crossing, 301] {
            assert_eq!(count('a', Dtype::BF16, rows), 2 * m.cfg.n_layers());
        }
        // the crossing's selections, half its rows a rank: four candidate layers, four full scans and the blocks of one
        assert_eq!(count('g', Dtype::I32, crossing / 2), 9);
        let engram = log.iter().filter(|c| c.2 == format!("{:?}", Dtype::U8));
        assert_eq!(engram.count(), 2 * m.cfg.engram_layers().len());
    }
    write_log(&comm, &dir, vec![got]);
}

/// The run was not vacuous: the draft's own drafts both rejected (rolled back without a clamp) and accepted, and in
/// the long test different accepted counts, sampled forced drafts accepted, a clamped block, and next blocks both
/// adopted and drafted after the read.
fn check_history(reqs: &[Req], cs: &[(Cycle, Cache)], steps: usize) {
    let records = |i: usize| cs[i].0.records();
    let all: Vec<&CycleRecord> = cs.iter().flat_map(|(c, _)| c.records()).collect();
    let rejected =
        |r: &CycleRecord| r.accepted == r.accepted_in_graph && r.accepted_in_graph < r.rows - 1;
    for (i, q) in reqs.iter().enumerate() {
        let counts: Vec<_> = records(i)
            .iter()
            .map(|r| (r.rows - 1, r.accepted_in_graph, r.accepted))
            .collect();
        eprintln!(
            "stream {i} (sampled {}): (drafts, accepted in graph, accepted) {counts:?}",
            q.sampling.is_some()
        );
    }
    let natural = |ok: &dyn Fn(&CycleRecord) -> bool| {
        reqs.iter()
            .zip(cs)
            .filter(|(q, _)| q.corrupt.is_none())
            .any(|(_, (c, _))| c.records().iter().any(ok))
    };
    assert!(
        natural(&rejected),
        "none of the draft's own drafts rejected"
    );
    assert!(
        natural(&|r| r.accepted > 0),
        "none of the draft's own drafts accepted"
    );
    let one_token = records(reqs.len() - 1);
    assert_eq!(one_token.len(), steps);
    assert!(
        one_token.iter().all(|r| r.accepted == r.rows - 1),
        "the last request accepts every draft: {one_token:?}"
    );
    if steps < 3 {
        return;
    }
    let accepted: BTreeSet<usize> = all.iter().map(|r| r.accepted).collect();
    assert!(
        accepted.len() >= 3,
        "different accepted counts: {accepted:?}"
    );
    assert!(
        records(1).is_empty() && cs[1].0.ended,
        "the activation alone"
    );
    assert_eq!(records(3).len(), 2, "the fourth request ends in step 1");
    assert!(
        records(5).len() == 3 && records(5).iter().any(rejected),
        "a sampled request with rejected drafts runs to the end"
    );
    assert!(
        records(3).iter().any(|r| r.accepted > 0),
        "a sampled request accepts a draft"
    );
    assert!(
        all.iter().any(|r| r.accepted < r.accepted_in_graph),
        "no accepted draft clamped"
    );
    assert!(all.iter().any(|r| r.adopted), "no prepared block adopted");
    assert!(all.iter().any(|r| !r.prepared), "no draft after the read");
}

/// The complete batched cycle (verify, accept, rollback and draft) on two ranks, in two processes (the verify kernels
/// are a process-global the trunk holds while its collectives wait for the peer, so two threads of one process cannot
/// run two ranks): each holds the reduced target's shard as its rank and its own split of the test draft
/// ([`two_rank_child`], run over a socket that really exchanges the sums and gathers). Both ranks issue the same
/// collectives in the same order (kind, shape, dtype) and get the same bytes back, and emit the same tokens,
/// log-probability bits, verified drafts, targets and taps, records, RNG draws, next drafts and caches. The long test
/// adds different accepted counts, an activation alone and a request that ends and is refused.
///
/// What this does not do: the reduced model has one shard (rank 1's), so the two ranks run the target on the same
/// weights, not on the two halves of a split model (its sums are twice a partial, not a real sum; the draft's are
/// real), and the target's fused TpAllSum producers and consumers need a transport window with a peer, which only the
/// loopback of `Identity` offers here (each rank's own partial). The collectives that exchange (the head's gathers and
/// maxima sums, the Engram's and the draft's sums and gathers) do so for real, so a rank that took another host
/// decision (a different accepted count, grouping, drafting set) would issue another sequence and fail. To save memory
/// the random weights repeat ([`Weights::reduced_repeated`], [`Weights::draft_repeated`]): all 40 layers and three draft
/// stages of 128 experts run, but two layers' and one stage's bytes serve them, so weights taken from a wrong layer
/// could go unnoticed (the single-rank tests, on the whole fixtures, cover that).
#[test]
fn two_rank_step_batch() {
    // One ragged mixed greedy/sampled step, including its next batched draft.
    let log = run_ranks("two_rank_child", 1, ['s', 'g'], 23_000_000_000);
    assert!(log.contains("step 0 stream 1:") && !log.contains(": error"));
}

#[test]
#[ignore = "check-long: three steps on both ranks with changing widths and a refused request"]
fn two_rank_step_batch_long() {
    let log = run_ranks("two_rank_child", 3, ['s', 'g'], 26_000_000_000);
    assert!(
        log.contains("step 1 stream 3: [")
            && log.contains("step 2 stream 3: error the request has ended"),
        "the ended request is refused"
    );
}

/// The same with every window full from the first step on, eight streams and then seven: no call of the tensor unit's
/// kernels packs, all operands come from the kernels before them, and one stream selects on its block, so the index
/// queries of all rows run there too, 292 calls per step ([`full_reqs`]).
#[test]
#[ignore = "check-long: two steps of eight streams with full windows on both ranks"]
fn two_rank_step_batch_full_windows() {
    let log = run_ranks("two_rank_child", FULL_STEPS, ['s', 'g'], 26_000_000_000);
    assert!(
        log.contains("step 0 stream 7: [")
            && log.contains("step 1 stream 0: error the request has ended"),
        "eight streams, then the first is refused"
    );
}

/// A hit whose replay and first chunk are one forward, on two ranks at the production row counts ([`crossing_child`]):
/// both issue the same collectives in the same order and get the same bytes back, and end with the same cache, taps
/// and captured blocks, which are also those of a run that splits neither the selection nor the Engram reads. As
/// above, both ranks hold the reduced model's one shard.
#[test]
#[ignore = "check-long: a crossing chunk of 4224 rows on two ranks"]
fn two_rank_crossing() {
    let chunk = crate::blocks::PREFIX_BLOCK;
    run_ranks("crossing_child", chunk, ['a', 'g'], 20_000_000_000);
}

/// Two sampled requests alone, together and alone again ([`groups::transitions`]) on both ranks: the same widths,
/// depths, collectives and outcomes.
#[test]
#[ignore = "check-long: a request alone, joined and alone again on two ranks"]
fn two_rank_step_batch_alone() {
    let log = run_ranks("two_rank_child", ALONE, ['s', 'g'], 26_000_000_000);
    assert!(log.contains("call 7 of 1, request 0, Ruled"));
}

/// Eight requests in calls of 1, 2, 7, 8 and 8, 7, 2, 1 streams ([`groups::transitions`]) on both ranks, as above.
#[test]
#[ignore = "check-long: calls of one to eight streams that join and leave on two ranks"]
fn two_rank_step_batch_groups() {
    let log = run_ranks("two_rank_child", GROUPS, ['s', 'g'], 26_000_000_000);
    assert!(log.contains("of 8, request 7, Activation") && log.contains("of 8, request 7, Ruled"));
}

/// The same with the shortlist on both ranks, each scoring its half of the list or of the vocabulary: the same tables, too.
#[test]
#[ignore = "check-long: a request alone from the shortlist, joined and alone again on two ranks"]
fn two_rank_step_batch_listed() {
    let log = run_ranks("two_rank_child", LISTED, ['s', 'g'], 30_000_000_000);
    assert!(log.contains("List: call 7 of 1, request 0, Ruled"));
    assert!(log.contains("Vocabulary: call 7 of 1, request 0, Ruled"));
    assert!(log.contains("next Some(List)") && log.contains("next Some(Vocabulary)"));
}

/// The ranks' processes; dropping it (also on a panic) kills and reaps those still running.
pub(crate) struct Ranks {
    pub(crate) dir: tempfile::TempDir,
    children: Vec<(Child, PathBuf)>,
}

impl Drop for Ranks {
    fn drop(&mut self) {
        for (c, _) in &mut self.children {
            c.kill().ok();
            c.wait().ok();
        }
    }
}

impl Ranks {
    pub(crate) fn new(dir: tempfile::TempDir) -> Self {
        Self {
            dir,
            children: vec![],
        }
    }
    pub(crate) fn spawn(&mut self, cmd: &mut Command) -> u32 {
        // Each rank reports privately, never straight to the parent's launcher.
        let report = self
            .dir
            .path()
            .join(format!("rank{}.refusal", self.children.len()));
        let child = cmd.env(test_gpu::REFUSAL_ENV, &report).spawn().unwrap();
        let pid = child.id();
        self.children.push((child, report));
        pid
    }

    /// Waits for both ranks; a rank refused for memory gives this test up, any other failure fails it.
    pub(crate) fn wait(mut self) -> Self {
        let mut refusal = None;
        poll("the ranks are still running", || {
            let mut running = false;
            // Poll both even on a refusal: a failure on the other rank still fails the test.
            for (rank, (child, report)) in self.children.iter_mut().enumerate() {
                let Some(status) = child.try_wait().unwrap() else {
                    running = true;
                    continue;
                };
                if !status.success() {
                    let why = test_gpu::memory_refusal(report, child.id(), status)
                        .unwrap_or_else(|| panic!("rank {rank} failed: {status}"));
                    refusal = Some(format!("rank {rank}: {why}"));
                }
            }
            (!running || refusal.is_some()).then_some(())
        });
        if let Some(why) = refusal {
            // The other rank may be waiting to connect. Reap it and remove the files
            // before stopping the check or exiting without destructors.
            drop(self);
            test_gpu::refuse_memory(&why);
        }
        self
    }
}

/// CPU only: a parent holds an isolated lock; one rank waits for its peer while the other
/// checks a fixture without taking a second turn. A bare 75 must still fail the test.
#[test]
fn rank_memory_refusal() {
    const PROBE: &str = "LEO_TWO_RANK_PROBE";
    let probe = || {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "dspark::tests::two_rank::rank_memory_refusal"]);
        cmd
    };
    match std::env::var(PROBE).as_deref() {
        Ok("fixture") => {
            test_gpu::require_memory(4_000_000_000);
            panic!("fixture admitted");
        }
        Ok("bare") => std::process::exit(75),
        Ok(parent) => {
            let role = parent.strip_prefix("parent-").unwrap();
            let state = PathBuf::from(std::env::var_os("XDG_STATE_HOME").unwrap());
            let _turn = test_gpu::gpu_test_lock(40_000_000_000);
            let mut ranks = Ranks::new(tempfile::tempdir_in(state.join("ranks")).unwrap());
            let peer = ranks.spawn(Command::new("/bin/sleep").arg("10"));
            std::fs::write(state.join("peer"), peer.to_string()).unwrap();
            ranks.spawn(
                probe()
                    .env(PROBE, role)
                    .env(test_gpu::AVAILABLE_ENV, "25000000000"),
            );
            ranks.wait();
            return;
        }
        Err(_) => {}
    }

    for role in ["fixture", "bare"] {
        let root = tempfile::tempdir().unwrap();
        let state = root.path();
        std::fs::create_dir(state.join("ranks")).unwrap();
        let report = state.join("refusal");
        let start = Instant::now();
        let mut parent = probe()
            .env_clear()
            .env(PROBE, format!("parent-{role}"))
            .env("HOME", state)
            .env("XDG_STATE_HOME", state)
            .env(test_gpu::AVAILABLE_ENV, "64000000000")
            .env(test_gpu::TIMEOUT_ENV, "5")
            .env(test_gpu::REFUSAL_ENV, &report)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let status = parent.wait().unwrap();
        assert!(start.elapsed() < Duration::from_secs(4));
        let peer = std::fs::read_to_string(state.join("peer")).unwrap();
        assert!(!leo_paths::host::pid_alive(peer.parse().unwrap()));
        assert_eq!(std::fs::read_dir(state.join("ranks")).unwrap().count(), 0);
        std::fs::File::open(state.join("leo/gpu.lock"))
            .unwrap()
            .try_lock()
            .unwrap();
        if role == "fixture" {
            assert_eq!(status.code(), Some(75));
            let why = test_gpu::memory_refusal(&report, parent.id(), status).unwrap();
            assert!(why.contains("25.0 GB") && why.contains("28.0 GB"), "{why}");
        } else {
            assert_eq!(status.code(), Some(101));
            assert!(!report.exists());
        }
    }
}

/// Runs both ranks' `child` test of this module with `arg` (its steps or chunk rows) and returns their log, the same
/// on both, with collectives of the `kinds` in it. `peak` covers both child ranks together, with the fixture files
/// they map (measured: docs/check-performance.md, "Admission").
fn run_ranks(child: &str, arg: usize, kinds: [char; 2], peak: u64) -> String {
    let _g = leo_mlx::test::gpu_lock_for(peak);
    let exe = std::env::current_exe().unwrap();
    let mut ranks = Ranks::new(tempfile::tempdir().unwrap());
    for rank in 0..2 {
        ranks.spawn(
            Command::new(&exe)
                .args([
                    "--exact",
                    &format!("dspark::tests::two_rank::{child}"),
                    "--ignored",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(
                    "LEO_TWO_RANK",
                    format!("{rank}:{arg}:{}", ranks.dir.path().display()),
                ),
        );
    }
    let ranks = ranks.wait();
    let [a, b] = [0, 1].map(|rank| {
        std::fs::read_to_string(ranks.dir.path().join(format!("rank{rank}.txt"))).unwrap()
    });
    if let Some((x, y)) = a.lines().zip(b.lines()).find(|(x, y)| x != y) {
        panic!("the ranks' collectives and outcomes differ:\n  rank 0 {x}\n  rank 1 {y}");
    }
    assert!(a == b, "the ranks' collectives and outcomes differ");
    let n: usize = a
        .lines()
        .find_map(|l| l.strip_prefix("collectives: "))
        .unwrap()
        .parse()
        .unwrap();
    let issued: Vec<&str> = a
        .lines()
        .skip_while(|l| !l.starts_with("collectives"))
        .skip(1)
        .collect();
    assert_eq!(issued.len(), n);
    for kind in kinds {
        assert!(issued.iter().any(|l| l.starts_with(&format!("('{kind}'"))));
    }
    a
}
