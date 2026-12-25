//! The writer and the lines on synthetic calls (no model, no GPU).

use leo_model::verify_traffic::{LayerRoutes, Path, StreamSlot};

use super::*;

fn header() -> Header {
    let dims = MoeDims {
        layers: 2,
        n_experts: 8,
        topk: 2,
        dim: 256,
        inter: 32,
    };
    Header {
        rank: 1,
        size: 2,
        run: "run".into(),
        bytes: PassBytes::of_dims(&dims),
        dims,
    }
}

fn record(rows: usize, accepted: usize) -> CycleRecord {
    CycleRecord {
        rows,
        depth: 5,
        accepted,
        accepted_in_graph: accepted,
        prepared: true,
        adopted: true,
        exact: true,
        copy: false,
        ms: 12.3456,
        conf: vec![],
        head: vec![],
        survival: false,
        call_rows: 9,
        call_streams: 3,
        others: 0,
        call_draft_rows: 15,
    }
}

fn slot(slot: usize, width: usize) -> StreamSlot {
    StreamSlot {
        slot,
        width,
        uncapped: width,
        context: Some(40 + slot),
        sampled: true,
    }
}

/// A batched call of 3 slots: slot 0 its activation, slots 1 (R 4) and 2 (R 5) in one grouped block of 9 rows; slot
/// 2's cycle failed after the read.
fn call() -> CallTrace {
    // layer 0: rows 0..4 on experts {0, 1}, rows 4..9 on {0, 2}: e0 9, e1 4, e2 5
    let l0: Vec<i32> = (0..9)
        .flat_map(|r| [0, if r < 4 { 1 } else { 2 }])
        .collect();
    // layer 1: every route its own expert pair, cycling
    let l1: Vec<i32> = (0..18).map(|i| i % 8).collect();
    let block = BlockRoutes {
        block: 0,
        streams: vec![slot(1, 4), slot(2, 5)],
        rows: 9,
        layers: vec![
            LayerRoutes {
                layer: 0,
                path: Path::Grouped,
                ids: l0,
            },
            LayerRoutes {
                layer: 1,
                path: Path::Grouped,
                ids: l1,
            },
        ],
    };
    CallTrace {
        streams: 3,
        activations: 1,
        error: None,
        times: Some(BatchTimes {
            total: 30.0,
            read: 20.0,
            blocks: 1,
            ..Default::default()
        }),
        total_ms: 30.5,
        routes: CallRoutes {
            blocks: vec![block],
            unread: 0,
            failed: 0,
        },
        outcomes: vec![
            StreamOutcome {
                id: 7,
                cycle: None,
                record: None,
                error: None,
            },
            StreamOutcome {
                id: 8,
                cycle: Some(3),
                record: Some(record(4, 2)),
                error: None,
            },
            StreamOutcome {
                id: 9,
                cycle: None,
                record: None,
                error: Some("non-finite logits".into()),
            },
        ],
    }
}

#[test]
fn block_lines_account_and_join_outcomes() {
    let h = header();
    let lines = call_lines(&h, 5, &call());
    assert_eq!(lines.len(), 2);
    let c = &lines[0];
    assert_eq!(c["v"], VERSION);
    assert_eq!(c["kind"], "call");
    assert_eq!(c["mode"], "batch");
    assert_eq!((c["call"].as_u64(), c["rank"].as_u64()), (Some(5), Some(1)));
    assert_eq!(c["verified"], 2);
    assert_eq!(c["activations"], 1);
    assert_eq!(c["times_ms"]["scope"], "call");
    assert_eq!(c["times_ms"]["read"], 20.0);
    assert_eq!(c["times_ms"]["total"], 30.5);
    let b = &lines[1];
    assert_eq!(b["kind"], "block");
    assert_eq!(
        (b["n"].as_u64(), b["path"].as_str()),
        (Some(9), Some("grouped"))
    );
    let s = b["streams"].as_array().unwrap();
    assert_eq!(s.len(), 2);
    assert_eq!(
        (&s[0]["slot"], &s[0]["id"], &s[0]["cycle"], &s[0]["width"]),
        (&json!(1), &json!(8), &json!(3), &json!(4))
    );
    let o = &s[0]["outcome"];
    assert_eq!(
        (&o["accepted"], &o["emitted"], &o["ms"]),
        (&json!(2), &json!(3), &json!(12.346))
    );
    assert!(s[0]["error"].is_null());
    assert!(s[1]["outcome"].is_null());
    assert_eq!(s[1]["error"], "non-finite logits");
    assert_eq!(s[1]["context"], 42);
    // layer 0: e0 9 routes (5 up items, 3 down), e1 4 (2, 1), e2 5 (3, 2); layer 1: 8 experts, 18 routes, e0 and e1
    // 3 routes (2 up, 1 down), the others 2 (1, 1)
    let l = b["layers"].as_array().unwrap();
    assert_eq!(l[0]["counts"], json!({"0": 9, "1": 4, "2": 5}));
    assert_eq!(
        (&l[0]["slots"], &l[0]["unique"], &l[0]["up"], &l[0]["down"]),
        (&json!(18), &json!(3), &json!(10), &json!(6))
    );
    assert_eq!(l[0]["prefix"]["unique"].as_array().unwrap().len(), 9);
    assert_eq!(
        (&l[1]["unique"], &l[1]["up"], &l[1]["down"]),
        (&json!(8), &json!(10), &json!(8))
    );
    let t = &b["totals"];
    assert_eq!(
        (
            &t["slots"],
            &t["unique"],
            &t["up"],
            &t["down"],
            &t["shared_up"]
        ),
        (&json!(36), &json!(11), &json!(20), &json!(14), &json!(2))
    );
    let pb = h.bytes;
    let by = &b["bytes"];
    assert_eq!(by["up"], 20 * pb.up_item);
    assert_eq!(by["down"], 14 * pb.down_item);
    assert_eq!(by["actual"], 20 * pb.up_item + 14 * pb.down_item);
    assert_eq!(by["slot"], 36 * pb.expert());
    assert_eq!(by["unique"], 11 * pb.expert());
    assert_eq!(by["shared"], 2 * (pb.shared_up + pb.shared_down));
    assert_eq!(by["router"], 2 * pb.router);
    assert_eq!(b["digest"].as_str().unwrap().len(), 32);
    assert_eq!(b["errors"], json!([]));
    // the digest follows the routes only
    let mut other = call();
    other.outcomes[1].id = 99;
    assert_eq!(call_lines(&h, 5, &other)[1]["digest"], b["digest"]);
    other.routes.blocks[0].layers[1].ids[0] = 7;
    assert_ne!(call_lines(&h, 5, &other)[1]["digest"], b["digest"]);
}

#[test]
fn bad_routes_are_reported_not_counted() {
    let mut c = call();
    c.routes.blocks[0].layers[1].ids.pop();
    let b = &call_lines(&header(), 0, &c)[1];
    assert_eq!(b["layers"].as_array().unwrap().len(), 1);
    assert_eq!(b["errors"].as_array().unwrap().len(), 1);
}

fn lines(path: &std::path::Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

/// An activation-only call: writes nothing.
fn activations_only() -> CallTrace {
    CallTrace {
        streams: 1,
        activations: 1,
        error: None,
        times: None,
        total_ms: 1.0,
        routes: CallRoutes::default(),
        outcomes: vec![],
    }
}

/// `arm` then `submit`, as a traced step does (the capture disarmed in between).
fn step(t: &VerifyMoeTrace, call: CallTrace) -> bool {
    let armed = t.arm();
    if armed {
        VerifyMoeTrace::disarm();
        t.submit(call);
    }
    armed
}

/// Runs `f` on its own thread (the capture's switch is per thread).
fn on_thread(f: impl FnOnce() + Send + 'static) {
    std::thread::spawn(f).join().unwrap();
}

/// The writer: the header first, one call and its blocks per traced call (none for a call of activations only), the
/// summary last, written by [`finish`] or when the trace is dropped; a complete file's summary is `clean`.
#[test]
fn writer_lifecycle() {
    on_thread(|| {
        let dir = tempfile::tempdir().unwrap();
        let t = VerifyMoeTrace::open(dir.path(), header()).unwrap();
        assert!(step(&t, call()));
        assert!(step(&t, activations_only()));
        let mut failed = call();
        failed.routes = CallRoutes {
            blocks: vec![],
            unread: 1,
            failed: 1,
        };
        failed.error = Some("read failed".into());
        assert!(step(&t, failed));
        assert!(t.shared.finish(Duration::from_secs(10)));
        let l = lines(&dir.path().join(FILE));
        let kinds: Vec<&str> = l.iter().map(|v| v["kind"].as_str().unwrap()).collect();
        assert_eq!(kinds, ["header", "call", "block", "call", "summary"]);
        assert!(l.iter().all(|v| v["v"] == VERSION && v["rank"] == 1));
        assert_eq!(l[0]["bytes"]["expert"], header().bytes.expert());
        assert_eq!(l[0]["model"]["caps"], json!({"up": 2, "down": 4}));
        assert_eq!((&l[1]["call"], &l[3]["call"]), (&json!(0), &json!(1)));
        assert_eq!(l[3]["ok"], false);
        let s = &l[4];
        assert_eq!(
            (&s["calls"], &s["blocks"], &s["unread"], &s["failed_blocks"]),
            (&json!(2), &json!(1), &json!(1), &json!(1))
        );
        // complete as a file, but a block unread and one failed: not clean
        assert_eq!(
            (&s["truncated"], &s["interrupted"], &s["clean"]),
            (&json!(false), &json!(false), &json!(false))
        );
        let size = std::fs::metadata(dir.path().join(FILE)).unwrap().len();
        assert!(s["bytes_written"].as_u64().unwrap() < size);
        // after the stop, steps are refused and counted
        assert!(!t.arm());
        assert_eq!(t.shared.n.after_stop_calls.load(Ordering::Relaxed), 1);

        // dropped: the writer ends and writes its summary on its own
        let dir2 = tempfile::tempdir().unwrap();
        let t2 = VerifyMoeTrace::open(dir2.path(), header()).unwrap();
        let shared = t2.shared.clone();
        drop(t2);
        assert!(shared.wait_done(Duration::from_secs(10)));
        let l = lines(&dir2.path().join(FILE));
        assert_eq!(l.last().unwrap()["kind"], "summary");
        assert_eq!(l.last().unwrap()["clean"], true);
    });
}

/// A full queue drops the call (never waits) and a spent budget stops arming; both are counted.
#[test]
fn drops_and_budget_are_counted() {
    on_thread(|| {
        let (tx, _rx) = sync_channel(1);
        let shared = Arc::new(Shared {
            n: Counters::default(),
            stop: Stop::default(),
            max_bytes: MAX_BYTES,
        });
        let t = VerifyMoeTrace {
            tx,
            shared: shared.clone(),
        };
        for _ in 0..3 {
            assert!(step(&t, call()));
        }
        assert_eq!(shared.n.dropped_calls.load(Ordering::Relaxed), 2);
        assert_eq!(shared.n.dropped_blocks.load(Ordering::Relaxed), 2);
        assert_eq!(shared.n.in_flight.load(Ordering::SeqCst), 0);
        shared
            .n
            .bytes
            .store(MAX_BYTES - SUMMARY_RESERVE, Ordering::Relaxed);
        assert!(!t.arm());
        assert_eq!(VerifyMoeTrace::disarm(), CallRoutes::default());
        assert_eq!(shared.n.skipped_calls.load(Ordering::Relaxed), 1);
        let s = summary(0, &shared.n, false);
        assert_eq!(
            (&s["truncated"], &s["clean"]),
            (&json!(true), &json!(false))
        );
        assert_eq!(s["dropped_calls"], 2);
    });
}

/// A `Write` into shared memory, optionally failing its flushes.
#[derive(Clone, Default)]
struct Mem {
    bytes: Arc<Mutex<Vec<u8>>>,
    fail_flush: bool,
}

impl Write for Mem {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.bytes.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if self.fail_flush {
            return Err(std::io::Error::other("disk gone"));
        }
        Ok(())
    }
}

impl Mem {
    fn lines(&self) -> Vec<Value> {
        String::from_utf8(self.bytes.lock().unwrap().clone())
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }
}

/// The writer keeps the file within its budget, summary included: a call that would pass it is skipped whole and
/// counted, and once the budget is spent no step arms; the summary is `truncated`, not `clean`.
#[test]
fn the_budget_is_a_hard_limit() {
    on_thread(|| {
        let one = call_lines(&header(), 0, &call())
            .iter()
            .map(|v| format!("{v}\n").len() as u64)
            .sum::<u64>();
        let head = format!("{}\n", header().line()).len() as u64;
        // room for the header, one call and the summary reserve, not two calls
        let max = head + one + SUMMARY_RESERVE + one / 2;
        let mem = Mem::default();
        let t = VerifyMoeTrace::spawn(Box::new(mem.clone()), header(), max).unwrap();
        assert!(step(&t, call()));
        // the writer may not have written the first yet: the second is armed and skipped by the writer, or not armed
        let second = step(&t, call());
        assert!(t.shared.finish(Duration::from_secs(10)));
        assert!(!t.arm(), "after the stop");
        let l = mem.lines();
        let total = mem.bytes.lock().unwrap().len() as u64;
        assert!(total <= max, "{total} bytes of {max}");
        let s = l.last().unwrap();
        assert_eq!(s["kind"], "summary");
        assert_eq!((&s["calls"], &s["blocks"]), (&json!(1), &json!(1)));
        let (budget, skipped) = (s["budget_calls"].as_u64(), s["skipped_calls"].as_u64());
        if second {
            assert_eq!((budget, s["budget_blocks"].as_u64()), (Some(1), Some(1)));
        } else {
            assert_eq!(skipped, Some(1));
        }
        assert_eq!(
            (&s["truncated"], &s["clean"]),
            (&json!(true), &json!(false))
        );
    });
}

/// A failed flush stops the writer: [`finish`] reports no summary on disk, the trace refuses new steps, and nothing
/// but the header was written (the summary absent).
#[test]
fn a_failed_flush_stops_the_writer() {
    on_thread(|| {
        let mem = Mem {
            fail_flush: true,
            ..Mem::default()
        };
        let t = VerifyMoeTrace::spawn(Box::new(mem.clone()), header(), MAX_BYTES).unwrap();
        assert!(
            !t.shared.wait_done(Duration::from_secs(10)),
            "the idle flush fails"
        );
        assert!(t.shared.stop.failed.load(Ordering::SeqCst));
        assert!(!step(&t, call()), "no step after the failure");
        assert!(!t.shared.finish(Duration::from_secs(1)));
        assert_eq!(t.shared.n.write_errors.load(Ordering::Relaxed), 1);
        let kinds: Vec<Value> = mem.lines().iter().map(|v| v["kind"].clone()).collect();
        assert_eq!(kinds, [json!("header")]);
    });
}

/// A `Write` that takes `room` bytes, then fails: a short successful write, then an error.
struct Short {
    bytes: Arc<Mutex<Vec<u8>>>,
    room: usize,
}

impl Write for Short {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        let mut v = self.bytes.lock().unwrap();
        let take = b.len().min(self.room - v.len().min(self.room));
        if take == 0 {
            return Err(std::io::Error::other("disk full"));
        }
        v.extend_from_slice(&b[..take]);
        Ok(take)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A write that fails after a partial line stops the writer at once: nothing is written after it (no further call,
/// no summary), the bytes never pass the writer's room, the trace refuses new steps and [`finish`] reports failure.
#[test]
fn a_partial_write_stops_the_writer() {
    on_thread(|| {
        let head = format!("{}\n", header().line()).len();
        let bytes = Arc::new(Mutex::new(vec![]));
        let out = Short {
            bytes: bytes.clone(),
            room: head + 10,
        };
        let t = VerifyMoeTrace::spawn(Box::new(out), header(), MAX_BYTES).unwrap();
        assert!(step(&t, call()));
        assert!(!t.shared.wait_done(Duration::from_secs(10)));
        // calls after the failure are refused or never written
        let _ = step(&t, call());
        assert!(!step(&t, call()));
        assert!(!t.shared.finish(Duration::from_secs(1)));
        assert!(t.shared.stop.failed.load(Ordering::SeqCst));
        assert_eq!(t.shared.n.write_errors.load(Ordering::Relaxed), 1);
        assert_eq!(t.shared.n.calls.load(Ordering::Relaxed), 0);
        let v = bytes.lock().unwrap().clone();
        assert_eq!(
            v.len(),
            head + 10,
            "the header and 10 bytes of the call, nothing after"
        );
        let text = String::from_utf8(v).unwrap();
        assert!(!text.contains("summary"));
        assert_eq!(text.lines().count(), 2, "the header and a partial line");
    });
}

/// A stop while a traced step is in flight (armed, its call not yet handed over): the summary says `interrupted` and
/// not `clean`; the late call is refused and counted, never written after the summary.
#[test]
fn a_stop_with_a_step_in_flight_is_interrupted() {
    on_thread(|| {
        let mem = Mem::default();
        let t = VerifyMoeTrace::spawn(Box::new(mem.clone()), header(), MAX_BYTES).unwrap();
        assert!(step(&t, call()));
        assert!(t.arm());
        VerifyMoeTrace::disarm();
        assert!(t.shared.finish(Duration::from_secs(10)));
        t.submit(call());
        assert_eq!(t.shared.n.after_stop_calls.load(Ordering::Relaxed), 1);
        assert_eq!(t.shared.n.in_flight.load(Ordering::SeqCst), 0);
        let l = mem.lines();
        let s = l.last().unwrap();
        assert_eq!(s["kind"], "summary");
        assert_eq!(s["calls"], 1);
        assert_eq!(
            (&s["interrupted"], &s["clean"]),
            (&json!(true), &json!(false))
        );
        // nothing was written after the summary
        let calls = l.iter().filter(|v| v["kind"] == "call").count();
        assert_eq!(calls, 1);
    });
}
