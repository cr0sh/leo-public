//! Two engines (rank 0 and rank 1) over loopback TCP, on two threads of the test. Every wait is bounded.

use std::net::{TcpListener, TcpStream};
use std::num::NonZeroUsize;
use std::sync::mpsc;
use std::time::Duration;

use anyhow::Result;
use leo_engine::engine::ThrottleSource;
use leo_engine::timeline::ServeTimeline;
use leo_engine::{EngineHandle, Event, Hello, Ledger, Patience, PowerSource, PrefixCache};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::timeout;

use super::{FakeCache, FakeModel, Live, Log, Ops, open_ledger};

pub const WAIT: Duration = Duration::from_secs(60);

pub fn hello() -> Hello {
    Hello::new([7; 32], [9; 32], "test-build")
}

pub struct Pair {
    pub handle: EngineHandle,
    pub leader: mpsc::Receiver<Result<()>>,
    pub follower: mpsc::Receiver<Result<()>>,
    pub logs: [Log; 2],
    pub ops: [Ops; 2],
    pub live: [Live; 2],
}

/// How rank 0 admits: the cap and the memory ledger; and from how many DSpark (or not started) sequences on it
/// batches their cycles (None: [`leo_engine::Inbox::with_dspark_batching`] not called).
#[derive(Clone, Copy, Debug)]
pub struct Admission {
    pub cap: usize,
    /// Its `available` and `steady` are also what both ranks sample when idle, unless a model has its own samplers; its `cache`
    /// and `prefix_free` always are.
    pub memory: Ledger,
    pub dspark_batch_from: Option<usize>,
    pub prefill_batch: Option<(usize, usize)>,
    /// `[serve] priority_slots` (None: [`leo_engine::Inbox::with_priority_slots`] not called).
    pub priority_slots: Option<usize>,
    /// How long requests wait for memory (None: [`leo_engine::Inbox::with_patience`] not called).
    pub patience: Option<Patience>,
}

pub fn cap(n: usize) -> Admission {
    Admission {
        cap: n,
        memory: open_ledger(),
        dspark_batch_from: None,
        prefill_batch: None,
        priority_slots: None,
        patience: None,
    }
}

pub fn start_with<P0, P1>(
    h0: Hello,
    h1: Hello,
    m0: FakeModel,
    m1: FakeModel,
    p0: P0,
    p1: P1,
    admission: Admission,
) -> Pair
where
    P0: PrefixCache<FakeCache> + Send + 'static,
    P1: PrefixCache<FakeCache> + Send + 'static,
{
    start_inbox(
        h0,
        h1,
        m0,
        m1,
        p0,
        p1,
        admission,
        None,
        [None, None],
        [None, None],
    )
}

/// [`start_with`], rank 0 with the throttle source `throttle`, and the ranks' power sources.
#[allow(clippy::too_many_arguments)]
pub fn start_inbox<P0, P1>(
    h0: Hello,
    h1: Hello,
    mut m0: FakeModel,
    mut m1: FakeModel,
    mut p0: P0,
    mut p1: P1,
    admission: Admission,
    throttle: Option<ThrottleSource>,
    [power0, power1]: [Option<PowerSource>; 2],
    [trace0, trace1]: [Option<ServeTimeline>; 2],
) -> Pair
where
    P0: PrefixCache<FakeCache> + Send + 'static,
    P1: PrefixCache<FakeCache> + Send + 'static,
{
    let logs = [m0.log(), m1.log()];
    let ops = [m0.ops.clone(), m1.ops.clone()];
    let live = [m0.live.clone(), m1.live.clone()];
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let cap = NonZeroUsize::new(admission.cap).unwrap();
    let guard = admission.memory.guard;
    let (budget, steady) = (guard.available, guard.steady);
    for m in [&mut m0, &mut m1] {
        (m.idle_cache, m.idle_prefix_free) = (guard.cache, guard.prefix_free);
        m.sample_memory
            .get_or_insert_with(|| Box::new(move || Ok(budget)));
        m.sample_steady
            .get_or_insert_with(|| Box::new(move || Ok(steady)));
    }
    let (handle, inbox) = leo_engine::channel(cap, admission.memory);
    let inbox = match admission.dspark_batch_from {
        Some(from) => inbox.with_dspark_batching(from),
        None => inbox,
    };
    let inbox = match admission.prefill_batch {
        Some((from, rows)) => inbox.with_prefill_batching(from, rows),
        None => inbox,
    };
    let inbox = match admission.priority_slots {
        Some(n) => inbox.with_priority_slots(n),
        None => inbox,
    };
    let inbox = match admission.patience {
        Some(patience) => inbox.with_patience(patience),
        None => inbox,
    };
    let inbox = match throttle {
        Some(t) => inbox.with_throttle(t),
        None => inbox,
    };
    let inbox = match power0 {
        Some(p) => inbox.with_power(p),
        None => inbox,
    };
    let inbox = inbox.with_timeline(trace0);
    let (ftx, follower) = mpsc::channel();
    std::thread::spawn(move || {
        let (s, _) = listener.accept().unwrap();
        let r = leo_engine::run_follower(&mut m1, &mut p1, s, &h1, power1, trace1.as_ref());
        drop(m1);
        let _ = ftx.send(r);
    });
    let (ltx, leader) = mpsc::channel();
    std::thread::spawn(move || {
        let s = TcpStream::connect(addr).unwrap();
        let r = leo_engine::run_leader(&mut m0, &mut p0, s, &h0, inbox);
        drop(m0);
        let _ = ltx.send(r);
    });
    Pair {
        handle,
        leader,
        follower,
        logs,
        ops,
        live,
    }
}

pub fn result(rx: &mpsc::Receiver<Result<()>>, who: &str) -> Result<()> {
    rx.recv_timeout(WAIT)
        .unwrap_or_else(|_| panic!("{who} did not finish"))
}

pub async fn next(rx: &mut UnboundedReceiver<Event>) -> Option<Event> {
    timeout(WAIT, rx.recv()).await.expect("event timed out")
}

/// Ends a pair cleanly: drops the handle; both ranks must return Ok.
pub fn finish(pair: Pair) {
    let Pair {
        handle,
        leader,
        follower,
        ..
    } = pair;
    drop(handle);
    result(&leader, "rank 0").expect("rank 0");
    result(&follower, "rank 1").expect("rank 1");
}
