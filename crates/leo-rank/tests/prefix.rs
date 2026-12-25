//! The checkpointed prefix cache over the reduced model (GPU, rank 1 of 2):
//! - engine plans a hit, restores it from memory and SSD, votes it shorter, and repairs a corrupt generation;
//! - a partial prefill can insert completed block ranges from the live cache;
//! - a replay-only hit re-primes the DSpark rings without appending context;
//! - a repeated prompt, above and below the block grid, hits SSD after a reopen exactly as it hit memory before,
//!   once the writer has drained on its own; another build misses;
//! - image requests (as the engine drives them): keys carry each image's position and identity, a hit past an image
//!   needs the same image, rows are needed only for the replayed positions, a hit's replay equals the model's, a
//!   follow-up turn keeps one tail, and an evicted prefix runs cold again.
//!
//! Missing data fails.

use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use leo_engine::control::{Conn, Recv, hello_follower};
use leo_engine::vision::{ImageLayout, ImageSpan, ImageSpans, ProjectedRows, ROW_BYTES, ROW_WIDTH};
use leo_engine::{Control, Event, Hello, Logits, PrefixCache, Request, SamplingParams, StepModel};
use leo_mlx::{Array, Dtype, ops};
use leo_model::fixtures::{WholeHead, bundle, token_ids as prompt};
use leo_model::{
    BlockRange, BlockState, Cache, Config, HIT_ORIGIN_MIN, Model, PREFIX_BLOCK, PREFIX_UNIT,
    RowSpan,
};
use leo_rank::prefix::{Agree, BlockCache, Domain, StateId, StoreConfig, domain};
use leo_rank::rank::{
    DEFAULT_SERVE_MODE, RankCache, RankModel, SpecRun, decode_model, decode_params, spec_generate,
};
use leo_tp::{Collective, Identity};
use sha2::{Digest, Sha256};

#[allow(dead_code)]
mod common;

use common::Fixture;

fn whole_head() -> WholeHead {
    WholeHead(Identity::new(1, 2))
}

/// Use the converted draft with the reduced target. Load once, under `gpu_lock()`.
fn setup() -> MutexGuard<'static, Fixture> {
    static S: OnceLock<Mutex<Fixture>> = OnceLock::new();
    S.get_or_init(|| {
        let t = Instant::now();
        let draft = bundle("dspark-draft");
        let fixture = common::target_and_draft(draft.verified_dir());
        eprintln!("setup: {:.1} s", t.elapsed().as_secs_f64());
        Mutex::new(fixture)
    })
    .lock()
    .unwrap_or_else(|e| e.into_inner())
}

fn test_dir(name: &str) -> tempfile::TempDir {
    tempfile::Builder::new().prefix(name).tempdir().unwrap()
}
fn test_domain(cfg: &Config) -> Domain {
    domain(cfg, [5; 32], &"cd".repeat(32), 1, 2).unwrap()
}

/// Simulates a vote with a peer whose hit is capped by `cap` (u64::MAX: no cap).
fn vote(cap: &Arc<AtomicU64>) -> Agree<'static> {
    let cap = cap.clone();
    Box::new(move |states| Ok(present(states)?.min(cap.load(Ordering::SeqCst) as usize)))
}

fn present(states: &[Option<StateId>]) -> anyhow::Result<usize> {
    Ok(states.iter().take_while(|s| s.is_some()).count())
}

fn open<'a>(cfg: &'a Config, root: &Path, agree: Agree<'a>, run: &Path) -> BlockCache<'a> {
    BlockCache::open(
        cfg,
        test_domain(cfg),
        root,
        StoreConfig {
            ssd_reserve: 0,
            ..StoreConfig::new(1 << 30, 1 << 30)
        },
        agree,
        Some(run),
    )
    .unwrap()
}

fn greedy(id: u64, prompt: &[u32], max_tokens: u32) -> Request {
    Request {
        id,
        prompt: prompt.to_vec(),
        params: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            max_tokens,
            stop_token_ids: vec![],
            logprobs: true,
            top_logprobs: 0,
            ignore_eos: true,
        },
        priority: 0,
    }
}

/// What a request gave: (token, logprob bits) per step, and its `Done.cached_tokens`.
#[derive(Debug, PartialEq)]
struct Out {
    tokens: Vec<(u32, u32)>,
    cached: u32,
}

/// Runs `reqs` in order through the engine's rank 0 (`run_leader`) on this thread, with `model` and `prefix`; rank
/// 1 is a stand-in that answers the Hello and records the plans of the ticks' admissions. Returns each request's output and
/// the plans rank 1 received.
fn run_engine(
    model: &mut RankModel<'_>,
    prefix: &mut BlockCache<'_>,
    reqs: Vec<Request>,
) -> (Vec<Out>, Vec<u32>) {
    let hello = Hello::new([7; 32], [9; 32], "test-build");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let h1 = hello.clone();
    let follower = std::thread::spawn(move || {
        let (s, _) = listener.accept().unwrap();
        let mut conn = Conn::new(s).unwrap();
        hello_follower(&mut conn, &h1).unwrap();
        let mut plans = vec![];
        loop {
            match common::recv(&mut conn) {
                Recv::Msg(Control::Tick(t)) => {
                    plans.extend(t.admit.iter().map(|a| a.plan.tokens));
                }
                Recv::Msg(Control::Shutdown) | Recv::Eof => return plans,
                Recv::Msg(_) => {}
            }
        }
    });
    let (handle, inbox) = common::open_channel(1);
    let client = std::thread::spawn(move || {
        let mut outs = vec![];
        for r in reqs {
            let id = r.id;
            let mut rx = handle.submit(r);
            let mut out = Out {
                tokens: vec![],
                cached: u32::MAX,
            };
            loop {
                match rx.blocking_recv().expect("events end with Done") {
                    Event::Token { token, logprob, .. } => {
                        out.tokens.push((token, logprob.unwrap().to_bits()))
                    }
                    Event::Done { cached_tokens, .. } => {
                        out.cached = cached_tokens;
                        break;
                    }
                    Event::Error { msg, .. } => panic!("request {id}: {msg}"),
                }
            }
            outs.push(out);
        }
        outs
    });
    let s = TcpStream::connect(addr).unwrap();
    leo_engine::run_leader(model, prefix, s, &hello, inbox).unwrap();
    (client.join().unwrap(), follower.join().unwrap())
}

/// `prefix.jsonl`'s lines as (planned, loaded, agreed, from memory, from SSD, inserted).
fn records(run: &Path) -> Vec<[u64; 6]> {
    std::fs::read_to_string(run.join("prefix.jsonl"))
        .unwrap()
        .lines()
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            [
                "planned",
                "loaded",
                "agreed",
                "from_memory",
                "from_ssd",
                "inserted",
            ]
            .map(|k| v[k].as_u64().unwrap())
        })
        .collect()
}

/// The block files under `dir`, sorted.
fn block_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = vec![];
    for shard in std::fs::read_dir(dir).unwrap() {
        let shard = shard.unwrap().path();
        if !shard.is_dir() {
            continue;
        }
        for f in std::fs::read_dir(&shard).unwrap() {
            let f = f.unwrap().path();
            if f.extension().is_some_and(|e| e == "blk") {
                out.push(f);
            }
        }
    }
    out.sort();
    out
}

fn flush(p: &BlockCache<'_>) {
    let o = p.flush(Instant::now() + Duration::from_secs(30));
    assert!(o.drained, "flushed: {o:?}");
}

/// Waits until the store's writer has written every dirty block on its own (no flush).
fn wait_written(p: &BlockCache<'_>) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while p.stats().pending > 0 {
        assert!(Instant::now() < deadline, "the writer did not drain");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// `prefix.jsonl`'s lines.
fn rows(run: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(run.join("prefix.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

/// A short context tail takes the same serving path as a longer prefix: a real memory hit
/// replays and emits the cold run's token/logprob bits. Full blocks, vote shrink, SSD,
/// corrupt payloads and image identities are exercised by the long integration cases.
#[test]
fn engine_memory_prefix_hit_matches_cold() {
    let _g = leo_mlx::test::gpu_lock();
    let m = leo_model::fixtures::Weights::reduced()
        .unwrap()
        .model(1)
        .unwrap();
    let cfg = &m.cfg;
    let comm = Identity::new(1, 2);
    let mut model = RankModel::new(&m, &comm)
        .with_capture()
        .with_idle_memory(0, None, 0);
    let u = PREFIX_UNIT;
    let p = prompt(u + 1, 11, cfg.vocab());
    let root = test_dir("engine-memory-hit");
    let budget = BlockState::byte_len(cfg, 0, u).unwrap() as u64;
    let mut cache = BlockCache::open(
        cfg,
        test_domain(cfg),
        root.path(),
        StoreConfig::new(budget, 0),
        Box::new(present),
        None,
    )
    .unwrap();
    let (outs, plans) = run_engine(
        &mut model,
        &mut cache,
        vec![greedy(1, &p, 2), greedy(2, &p, 2)],
    );
    assert_eq!(plans, [0, u as u32]);
    assert_eq!((outs[0].cached, outs[1].cached), (0, u as u32));
    assert_eq!(outs[0].tokens.len(), 2);
    assert_eq!(outs[1].tokens, outs[0].tokens, "memory hit vs cold");
}

const STEPS: u32 = 8;

#[test]
#[ignore = "check-long: full engine restore matrix with vote shrink, reopen and corrupt blocks"]
fn engine_restores_agreed_prefix_generations_long() {
    let _g = leo_mlx::test::gpu_lock();
    let mut s = setup();
    s.m.head_half = s.half.clone();
    let m = &s.m;
    let cfg = &m.cfg;
    // As step_model.rs: rank 1 of 2 on Identity, its half of the head (the other half's logits are zeros).
    let comm = Identity::new(1, 2);
    let mut model = RankModel::new(m, &comm)
        .with_capture()
        .with_idle_memory(0, None, 0);
    let b = PREFIX_BLOCK;
    let p = prompt(2 * b + 1, 11, cfg.vocab());
    let root = test_dir("engine");
    let run = root.path().join("run");
    let cap = Arc::new(AtomicU64::new(u64::MAX));
    let t = Instant::now();
    let lap = |what: &str| eprintln!("{what}: {:.1} s", t.elapsed().as_secs_f64());

    // Cold, then a memory hit of both blocks.
    let mut pc = open(cfg, root.path(), vote(&cap), &run);
    let (outs, plans) = run_engine(
        &mut model,
        &mut pc,
        vec![greedy(1, &p, STEPS), greedy(2, &p, STEPS)],
    );
    lap("cold + memory hit");
    assert_eq!(plans, [0, 2 * b as u32], "rank 0's plans reach rank 1");
    let cold = &outs[0];
    assert_eq!(cold.tokens.len(), STEPS as usize);
    assert_eq!(cold.cached, 0);
    assert_eq!(outs[1].tokens.len(), STEPS as usize);
    assert_eq!(outs[1].cached, 2 * b as u32);

    // A whole context on the block grid may be a hit.
    assert_eq!(pc.plan(&p[..b - 1], &[]).unwrap(), (b - PREFIX_UNIT) as u32);
    assert_eq!(pc.plan(&p[..b], &[]).unwrap(), b as u32);
    assert_eq!(
        pc.plan(&p[..2 * b - 1], &[]).unwrap(),
        (2 * b - PREFIX_UNIT) as u32
    );
    assert_eq!(pc.plan(&p[..2 * b], &[]).unwrap(), 2 * b as u32);
    assert!(pc.restore(9, &p[..b - 1], &[], b as u32).is_err());
    assert!(pc.restore(9, &p[..2 * b], &[], 100).is_err());

    // The smaller vote changes the replay boundary and may replace the second block.
    cap.store(1, Ordering::SeqCst);
    let (outs, plans) = run_engine(&mut model, &mut pc, vec![greedy(3, &p, STEPS)]);
    lap("vote of one block");
    cap.store(u64::MAX, Ordering::SeqCst);
    assert_eq!(plans, [2 * b as u32]);
    let shorter = &outs[0];
    assert_eq!(shorter.tokens.len(), STEPS as usize);
    assert_eq!(outs[0].cached, b as u32);
    flush(&pc);
    drop(pc);
    let files = block_files(&test_domain(cfg).dir(root.path()));
    assert_eq!(files.len(), 2, "both blocks on SSD");

    // A restart: a fresh BlockCache on the same directory hits on SSD.
    let mut pc = open(cfg, root.path(), vote(&cap), &run);
    let (outs, plans) = run_engine(&mut model, &mut pc, vec![greedy(4, &p, STEPS)]);
    lap("SSD hit");
    assert_eq!(plans, [2 * b as u32]);
    assert_eq!(outs[0].tokens.len(), STEPS as usize);
    assert_eq!(outs[0].cached, 2 * b as u32);
    flush(&pc);
    drop(pc);

    // A corrupt second block: planned from the index, rejected on load (deleted, a miss), a hit of the first block
    // alone; the request's prefill captures the second block again, with the same bytes.
    let good: Vec<Vec<u8>> = files.iter().map(|f| std::fs::read(f).unwrap()).collect();
    let mut pc = open(cfg, root.path(), vote(&cap), &run);
    let ks = leo_rank::prefix::chain_keys(&test_domain(cfg), &p[..2 * b]);
    let second = files
        .iter()
        .position(|f| f.file_stem().unwrap().to_str().unwrap() == hex::encode(ks[1]))
        .unwrap();
    let mut bad = good[second].clone();
    let mid = bad.len() / 2;
    bad[mid] ^= 0x40;
    std::fs::write(&files[second], &bad).unwrap();
    let (outs, plans) = run_engine(&mut model, &mut pc, vec![greedy(5, &p, STEPS)]);
    lap("corrupt second block");
    assert_eq!(plans, [2 * b as u32]);
    assert_eq!(
        outs[0], *shorter,
        "same replay boundary after a corrupt block"
    );
    assert_eq!(outs[0].cached, b as u32);
    let st = pc.stats();
    assert_eq!(st.misses, 1, "the corrupt block is a miss");
    flush(&pc);
    drop(pc);
    for (f, g) in files.iter().zip(&good) {
        assert_eq!(&std::fs::read(f).unwrap(), g, "{} rewritten", f.display());
    }

    // The request log: (planned, loaded, agreed, from memory, from SSD, inserted).
    let (b, b2) = (b as u64, 2 * b as u64);
    let logged = records(&run);
    assert_eq!(logged.len(), 5);
    assert_eq!(logged[0], [0, 0, 0, 0, 0, 2]);
    assert_eq!(logged[1], [b2, 2, b2, 2, 0, 0]);
    assert_eq!(logged[2][..5], [b2, 2, b, 2, 0]);
    assert_eq!(logged[3], [b2, 2, b2, 0, 2, 0]);
    assert_eq!(logged[4], [b2, 1, b, 0, 1, 1]);
    let lines = std::fs::read_to_string(run.join("prefix.jsonl")).unwrap();
    let rows: Vec<serde_json::Value> = lines
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(rows[0]["miss_cause"], "no_entry");
    assert_eq!(rows[2]["miss_cause"], "vote_reduced");
    assert_eq!(rows[4]["miss_cause"], "rejected");
    assert!(rows[1]["mem_ms"].as_f64().unwrap() > 0.0);
    assert!(rows[3]["ssd_ms"].as_f64().unwrap() > 0.0);
    assert!(rows[3]["ssd_bytes"].as_u64().unwrap() > 0);
    assert!(rows[4]["serialize_ms"].as_f64().unwrap() > 0.0);

    // Even under today's key, a checksummed file tagged with the old format must not enter the chain.
    let mut pc = open(cfg, root.path(), vote(&cap), &run);
    assert_eq!(pc.plan(&p[..b2 as usize], &[]).unwrap(), b2 as u32);
    let mut old = good[second].clone();
    old[8..12].copy_from_slice(&1_u32.to_le_bytes()); // Magic is eight bytes; version follows.
    let checksum = old.len() - 32;
    let sum = Sha256::digest(&old[..checksum]);
    old[checksum..].copy_from_slice(&sum);
    std::fs::write(&files[second], old).unwrap();
    let hit = pc
        .restore(6, &p[..b2 as usize], &[], b2 as u32)
        .unwrap()
        .unwrap();
    assert_eq!(hit.tokens, b as usize, "old format cannot extend the hit");
}

/// A request cancelled in the middle of its sliced prefill offers what it prefilled (`ctx[..have]`, one block): the
/// block is stored from the live cache. A later request hits it and adds a warm child that also survives restart.
#[test]
#[ignore = "check-long: partial prefill, warm child and SSD reopen through the engine"]
fn a_partial_prefill_seeds_a_warm_child_that_survives_restart_long() {
    let _g = leo_mlx::test::gpu_lock();
    let mut s = setup();
    s.m.head_half = s.half.clone();
    let m = &s.m;
    let cfg = &m.cfg;
    let comm = Identity::new(1, 2);
    let mut model = RankModel::new(m, &comm)
        .with_capture()
        .with_idle_memory(0, None, 0);
    let b = PREFIX_BLOCK;
    let p = prompt(2 * b + 130 + 1, 17, cfg.vocab());
    let ctx = &p[..p.len() - 1];
    let root = test_dir("partial");
    let run = root.path().join("run");
    let mut pc = open(cfg, root.path(), Box::new(present), &run);
    // As the engine ends a request cancelled after its first slice.
    assert_eq!(pc.plan(ctx, &[]).unwrap(), 0);
    assert!(pc.restore(2, ctx, &[], 0).unwrap().is_none());
    let mut cache = RankCache::new(m.new_cache());
    model.prefill(&ctx[..b], &mut cache).unwrap();
    pc.insert(2, &ctx[..b], &[], &cache).unwrap();
    drop(cache);
    assert_eq!(pc.plan(ctx, &[]).unwrap(), b as u32);
    let u = PREFIX_UNIT;
    let short = &p[..b + u + 1];
    let (outs, plans) = run_engine(&mut model, &mut pc, vec![greedy(7, short, 1)]);
    assert_eq!(plans, [b as u32]);
    assert_eq!(outs[0].cached, b as u32);
    let partial = (b + u) as u32;
    assert_eq!(pc.plan(ctx, &[]).unwrap(), partial);
    let (outs, plans) = run_engine(&mut model, &mut pc, vec![greedy(3, &p, STEPS)]);
    assert_eq!(plans, [partial]);
    assert_eq!(outs[0].cached, partial);
    assert_eq!(outs[0].tokens.len(), STEPS as usize);
    let expected = (2 * b + u) as u32;
    assert_eq!(
        pc.plan(ctx, &[]).unwrap(),
        expected,
        "captured the straddling block and a new tail"
    );
    flush(&pc);
    assert_eq!(
        pc.stats().ssd.blocks,
        3,
        "two full blocks and one tail; the seed tail was superseded"
    );
    drop(pc);

    let cap = Arc::new(AtomicU64::new(u64::MAX));
    let mut pc = open(cfg, root.path(), vote(&cap), &run);
    let deadline = Instant::now() + Duration::from_secs(5);
    while pc.plan(ctx, &[]).unwrap() != expected {
        assert!(
            Instant::now() < deadline,
            "the janitor did not index the tail"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    let (outs, plans) = run_engine(
        &mut model,
        &mut pc,
        vec![greedy(4, &p, STEPS), greedy(5, &p, STEPS)],
    );
    assert_eq!(plans, [expected; 2]);
    assert_eq!(outs[0].cached, expected);
    assert_eq!(outs[0].tokens.len(), STEPS as usize);
    assert_eq!(
        outs[0], outs[1],
        "restoring the same persisted checkpoint is repeatable"
    );

    // The peer has the two full generations but not the partial one.
    cap.store(2, Ordering::SeqCst);
    let (outs, plans) = run_engine(&mut model, &mut pc, vec![greedy(6, &p, 1)]);
    assert_eq!(plans, [expected]);
    assert_eq!(outs[0].cached, (2 * b) as u32);
}

/// A repeated prompt across a reopen: the same prompt above the block grid (a full block and a tail) and a shorter
/// one below it (a clipped alias of that block). Before the reopen, the writer drains with no flush; after it, with
/// empty memory, the first admission of each hits SSD for every planned token, with the same tokens and logprob
/// bits as the memory hit of the same boundary (not a cold prefill), and counts as restart reuse. A store of
/// another build misses (and deletes the files) and decodes as cold.
#[test]
#[ignore = "check-long: compare memory and SSD hits across reopen"]
fn a_repeated_prompt_hits_ssd_after_a_reopen_as_it_hit_memory_long() {
    let _g = leo_mlx::test::gpu_lock();
    let mut s = setup();
    s.m.head_half = s.half.clone();
    let m = &s.m;
    let cfg = &m.cfg;
    let comm = Identity::new(1, 2);
    let mut model = RankModel::new(m, &comm)
        .with_capture()
        .with_idle_memory(0, None, 0);
    let (b, u) = (PREFIX_BLOCK, PREFIX_UNIT);
    let long = prompt(b + 3 * u + 1, 29, cfg.vocab());
    let short = long[..2 * u + 1].to_vec();
    let (long_hit, short_hit) = ((b + 3 * u) as u32, (2 * u) as u32);
    let root = test_dir("reopen");
    let run = root.path().join("run");

    let mut pc = open(cfg, root.path(), Box::new(present), &run);
    let (ram, plans) = run_engine(
        &mut model,
        &mut pc,
        vec![
            greedy(1, &long, STEPS),
            greedy(2, &long, STEPS),
            greedy(3, &short, STEPS),
        ],
    );
    assert_eq!(plans, [0, long_hit, short_hit]);
    assert_eq!(
        ram.iter().map(|o| o.cached).collect::<Vec<_>>(),
        [0, long_hit, short_hit]
    );
    wait_written(&pc);
    assert_eq!(pc.stats().writes, 2, "the block and the tail, each once");
    drop(pc);

    let mut pc = open(cfg, root.path(), Box::new(present), &run);
    assert!(
        pc.store()
            .wait_indexed(Instant::now() + Duration::from_secs(10))
    );
    assert_eq!(pc.stats().memory.blocks, 0, "empty memory");
    assert_eq!(pc.plan(&short[..short.len() - 1], &[]).unwrap(), short_hit);
    let (ssd, plans) = run_engine(
        &mut model,
        &mut pc,
        vec![greedy(4, &short, STEPS), greedy(5, &long, STEPS)],
    );
    assert_eq!(plans, [short_hit, long_hit]);
    assert_eq!(
        ssd[0], ram[2],
        "a clipped alias from SSD equals its memory hit"
    );
    assert_eq!(
        ssd[1], ram[1],
        "a block and tail from SSD equal their memory hit"
    );
    let st = pc.stats();
    assert_eq!((st.writes, st.invalid.total()), (0, 0), "nothing rewritten");
    assert_eq!((st.startup.files, st.startup.compatible), (2, 2));
    let logged = rows(&run);
    let n = logged.len();
    let tokens = |r: &serde_json::Value| {
        ["agreed", "mem_tokens", "ssd_tokens", "reopened_tokens"].map(|k| r[k].as_u64().unwrap())
    };
    let (sh, lo, un) = (u64::from(short_hit), u64::from(long_hit), u as u64);
    // Every planned token restored (not cold): the short prompt loads the block from SSD (cut at its alias), which
    // promotes it; the long one then takes the block from memory and the tail from SSD.
    assert_eq!(tokens(&logged[n - 2]), [sh, 0, sh, sh]);
    assert_eq!(tokens(&logged[n - 1]), [lo, b as u64, 3 * un, 3 * un]);
    drop(pc);

    let other = Domain {
        build_id: [0xee; 32],
        ..test_domain(cfg)
    };
    let mut pc = BlockCache::open(
        cfg,
        other,
        root.path(),
        StoreConfig {
            ssd_reserve: 0,
            ..StoreConfig::new(1 << 30, 1 << 30)
        },
        Box::new(present),
        Some(&run),
    )
    .unwrap();
    assert!(
        pc.store()
            .wait_indexed(Instant::now() + Duration::from_secs(10))
    );
    assert_eq!(
        pc.stats().invalid.build,
        2,
        "another build's files are deleted"
    );
    let (cold, plans) = run_engine(&mut model, &mut pc, vec![greedy(6, &long, STEPS)]);
    assert_eq!(plans, [0]);
    assert_eq!(cold[0], ram[0], "another build misses and decodes as cold");
}

/// The first hit deep enough to count its chunks from itself, through the engine (its stored prefix is synthetic, so
/// nothing prefills it). The lone request's one slice of four forwards and slices of one chunk give the same rows,
/// first token and captured blocks, which are the absolute ones; a prefill on the grid gives other rows. The
/// generation the engine stored holds those rows behind the prefix's untouched ones, restores to the hit as a shorter
/// alias, and hits from SSD after a reopen as from memory. The adapter refuses a slice counted from anything else.
#[test]
#[ignore = "check-long: a hit of 65664 tokens and four forwards through the engine, stored and restored"]
fn a_deep_off_grid_hit_counts_from_the_hit_long() {
    let _g = leo_mlx::test::gpu_lock();
    let mut s = setup();
    s.m.head_half = s.half.clone();
    let m = &s.m;
    let cfg = &m.cfg;
    let comm = Identity::new(1, 2);
    let mut model = RankModel::new(m, &comm)
        .with_capture()
        .with_idle_memory(0, None, 0);
    let b = PREFIX_BLOCK;
    let hit = HIT_ORIGIN_MIN + PREFIX_UNIT;
    // four chunks from the hit, two fewer than on the grid
    let p = prompt(hit + 3 * b + 4000 + 1, 31, cfg.vocab());
    let (&last, ctx) = p.split_last().unwrap();
    let cap = ctx.len() / PREFIX_UNIT * PREFIX_UNIT;
    let root = test_dir("deep-hit");
    let run = root.path().join("run");
    let mut pc = open(cfg, root.path(), Box::new(present), &run);

    let len = BlockState::byte_len(cfg, 0, hit).unwrap();
    let raw: Vec<u8> = (0..len).map(|i| (i % 113) as u8).collect();
    let block = BlockState::from_bytes(cfg, 0, hit, &raw).unwrap();
    let cache = Cache::from_blocks(cfg, &[block]).unwrap();
    let mut stored = RankCache::snapshot(cache, &ctx[..hit]).unwrap();
    let blocks = |ks: std::ops::Range<usize>| -> Vec<BlockRange> {
        ks.map(|k| BlockRange {
            start: k * b,
            end: (k + 1) * b,
        })
        .collect()
    };
    stored.blocks = Arc::new(blocks(0..hit / b));
    pc.insert(1, &ctx[..hit], &[], &stored).unwrap();
    let old = stored.cache.read_block_bytes(HIT_ORIGIN_MIN, hit).unwrap();
    drop(stored);

    let (ram, plans) = run_engine(
        &mut model,
        &mut pc,
        vec![greedy(2, &p, STEPS), greedy(3, &p, STEPS)],
    );
    assert_eq!(plans, [hit as u32, cap as u32]);
    assert_eq!((ram[0].cached, ram[1].cached), (hit as u32, cap as u32));

    let mut restore = |id, to: usize| {
        let got = pc.restore(id, &ctx[..to], &[], to as u32).unwrap().unwrap();
        assert_eq!(got.tokens, to);
        got.cache
    };
    let new = |c: &RankCache| c.cache.read_block_bytes(HIT_ORIGIN_MIN, cap).unwrap();
    let engine = new(&restore(4, cap));
    let mut sliced = restore(5, hit);
    assert_eq!(model.hit_origin(hit, ctx.len(), false), Some(hit));
    assert!(
        model
            .prefill_hit(&ctx[hit..hit + b], hit - b, &mut sliced)
            .is_err()
    );
    let mut sliced = restore(6, hit);
    let mut at = hit;
    for slice in ctx[hit..].chunks(b) {
        if at > hit {
            assert!(model.prefill(slice, &mut sliced).is_err());
            assert!(model.prefill_hit(slice, hit + b, &mut sliced).is_err());
        }
        model.prefill_hit(slice, hit, &mut sliced).unwrap();
        at += slice.len();
    }
    assert_eq!(*sliced.blocks, blocks(hit / b..ctx.len() / b));
    assert!(new(&sliced) == engine, "one slice against one-chunk slices");
    let head = sliced.cache.read_block_bytes(HIT_ORIGIN_MIN, hit).unwrap();
    assert!(head == old, "the restored rows");
    let (token, logprob) = model.decode(last, &mut sliced).unwrap().greedy().unwrap();
    assert_eq!((token, logprob.to_bits()), ram[0].tokens[0]);

    let mut grid = restore(7, hit);
    model.prefill(&ctx[hit..], &mut grid).unwrap();
    assert!(model.prefill_hit(&ctx[..b], hit, &mut grid).is_err());
    assert_eq!(grid.blocks, sliced.blocks);
    assert!(new(&grid) != engine, "the grid's cuts round alike here");

    flush(&pc);
    drop(pc);
    let mut pc = open(cfg, root.path(), Box::new(present), &run);
    let deadline = Instant::now() + Duration::from_secs(10);
    assert!(pc.store().wait_indexed(deadline));
    let (ssd, plans) = run_engine(&mut model, &mut pc, vec![greedy(8, &p, STEPS)]);
    assert_eq!(plans, [cap as u32]);
    assert_eq!(ssd[0], ram[1], "SSD against memory");
}
#[test]
fn short_sessions_restore_clipped_aliases_and_evict_at_the_payload_budget() {
    let _g = leo_mlx::test::gpu_lock();
    let mut s = setup();
    s.m.head_half = s.half.clone();
    let m = &s.m;
    let cfg = &m.cfg;
    let comm = Identity::new(1, 2);
    let mut model = RankModel::new(m, &comm)
        .with_capture()
        .with_idle_memory(0, None, 0);
    let u = PREFIX_UNIT;
    let a = prompt(4 * u + 1, 41, cfg.vocab());
    let root = test_dir("short");
    let budget = BlockState::byte_len(cfg, 0, 7 * u).unwrap() as u64;
    let len = |rows| BlockState::byte_len(cfg, 0, rows).unwrap() as u64;
    let mut pc = BlockCache::open(
        cfg,
        test_domain(cfg),
        root.path(),
        StoreConfig::new(budget, 0),
        Box::new(present),
        Some(root.path()),
    )
    .unwrap();

    let (outs, plans) = run_engine(
        &mut model,
        &mut pc,
        vec![greedy(1, &a[..3 * u + 1], 1), greedy(2, &a, 1)],
    );
    assert_eq!(plans, [0, (3 * u) as u32]);
    assert_eq!(outs[1].cached, (3 * u) as u32);
    assert_eq!(
        pc.stats().memory.bytes,
        len(4 * u),
        "longer turn supersedes a tail that would still fit"
    );
    assert_eq!(pc.stats().memory.blocks, 1);
    assert_eq!(pc.stats().mem_evictions, 0);

    let mut b = a[..2 * u].to_vec();
    b.extend(prompt(37, 42, cfg.vocab()));
    b[2 * u] = (a[2 * u] + 1) % cfg.vocab() as u32;
    let planned = pc.plan(&b, &[]).unwrap();
    assert_eq!(
        planned,
        (2 * u) as u32,
        "interior checkpoint in the longer turn"
    );
    let hit = pc.restore(3, &b, &[], planned).unwrap().unwrap();
    let mut cache = hit.cache;
    let keep = hit.tokens;
    let restored = cache.cache.read_block_bytes(0, keep).unwrap();
    let mut reference = cache.cache.clone();
    m.prefill_replay(&b, &mut reference, &comm, false, false)
        .unwrap();
    model.prefill(&b[keep..], &mut cache).unwrap();
    assert_eq!(
        cache.cache.digest(),
        reference.digest(),
        "the served hit follows bounded replay"
    );
    assert_eq!(cache.prefilled, b);
    assert_eq!(
        cache.cache.read_block_bytes(0, keep).unwrap(),
        restored,
        "replay did not rewrite any restored rows"
    );
    pc.insert(3, &b, &[], &cache).unwrap();
    assert_eq!(
        pc.stats().memory.bytes,
        len(4 * u),
        "an alias hit does not create a duplicate shorter tail"
    );

    let c = prompt(4 * u + 1, 43, cfg.vocab());
    let (_, plans) = run_engine(&mut model, &mut pc, vec![greedy(4, &c, 1)]);
    assert_eq!(plans, [0]);
    assert_eq!(pc.stats().memory.bytes, len(4 * u));
    assert_eq!(pc.stats().mem_evictions, 1);
    assert_eq!(
        pc.plan(&b, &[]).unwrap(),
        0,
        "the evicted tail's alias is now a miss"
    );
    let rows: Vec<serde_json::Value> = std::fs::read_to_string(root.path().join("prefix.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows[1]["partial_tokens"], 3 * u);
    assert_eq!(rows[1]["tail_tokens"], 4 * u);
    assert_eq!(rows[1]["tail_bytes"], len(4 * u));
    assert!(rows[1]["alias_bytes"].as_u64().unwrap() > 0);
}

/// A short context tail hits and replays the whole ring, supplying taps for d5 verification.
/// The long tier runs both full-block and tail hits over longer continuations.
#[test]
fn dspark_replay_only_reprimes_the_rings() {
    check_dspark_replay_only_reprimes_the_rings(&[3 * PREFIX_UNIT], 4);
}

#[test]
#[ignore = "check-long: full-block restore and longer d5 continuations"]
fn dspark_replay_only_reprimes_the_rings_long() {
    check_dspark_replay_only_reprimes_the_rings(&[PREFIX_BLOCK, 3 * PREFIX_UNIT], 16);
}

fn check_dspark_replay_only_reprimes_the_rings(ctx_lens: &[usize], steps: usize) {
    for &ctx_len in ctx_lens {
        assert_dspark_replay_only(ctx_len, steps);
    }
}

fn assert_dspark_replay_only(ctx_len: usize, steps: usize) {
    let _g = leo_mlx::test::gpu_lock();
    let mut s = setup();
    s.m.head_half = s.whole.clone();
    let (m, d) = (&s.m, &s.d);
    let cfg = &m.cfg;
    // As dspark.rs: the prefill on WholeHead, the decode on Identity(0, 1).
    let pcomm = whole_head();
    let comm = Identity::new(0, 1);
    let p = prompt(ctx_len + 1, 23, cfg.vocab());
    let (last, ctx) = p.split_last().unwrap();
    let root = test_dir("dspark");
    let run = root.path().join("run");
    let mut pc = open(cfg, root.path(), Box::new(present), &run);
    let never = |_: u32| false;
    let t = Instant::now();

    // As the engine runs it: restore, prefill (or replay only), decode, insert.
    let mut request = |id: u64| -> (SpecRun, usize) {
        let planned = pc.plan(ctx, &[]).unwrap();
        let (mut cache, have) = match pc.restore(id, ctx, &[], planned).unwrap() {
            Some(hit) => (hit.cache, hit.tokens),
            None => (RankCache::new(m.new_cache()), 0),
        };
        let mut prefill = decode_model(m, &pcomm, Some(d), DEFAULT_SERVE_MODE, &[])
            .unwrap()
            .with_capture();
        if have == ctx.len() {
            assert!(cache.prompt_taps.is_empty());
            prefill.replay_only(&mut cache).unwrap();
            assert_eq!(cache.prompt_taps.len(), 1);
            assert_eq!(cache.prompt_taps[0].0 as usize, ctx_len - cfg.window());
            assert_eq!(cache.prompt_taps[0].1.shape()[1] as usize, cfg.window());
            assert!(cache.blocks.is_empty(), "replay captured no new blocks");
        } else {
            prefill.prefill(&ctx[have..], &mut cache).unwrap();
        }
        assert_eq!(
            cache.prefilled, ctx,
            "replayed tokens are not appended again"
        );
        assert_eq!(cache.position().unwrap(), ctx.len());
        let mut model = decode_model(m, &comm, Some(d), DEFAULT_SERVE_MODE, &[]).unwrap();
        let greedy = decode_params(0.0, 1.0, 0);
        let r = spec_generate(&mut model, &mut cache, *last, steps, &never, &greedy).unwrap();
        pc.insert(id, ctx, &[], &cache).unwrap();
        (r, have)
    };
    let (_, have) = request(1);
    assert_eq!(have, 0);
    let (hit, have) = request(2);
    eprintln!("d5 cold + hit: {:.1} s", t.elapsed().as_secs_f64());
    assert_eq!(have, ctx_len);
    assert_eq!(hit.tokens.len(), steps);
    assert!(hit.logprobs.iter().all(|p| p.is_finite()));
    assert!(!hit.cycles.is_empty());
}

// ---- image requests ----

/// The image placeholder id of the expanded prompt (`RankModel::image_token_id`).
const PLACEHOLDER: u32 = 129_264;
const IMAGE_STEPS: usize = 4;

/// One image of a test prompt: its span and its rows' transport bytes.
#[derive(Clone)]
struct Img {
    span: ImageSpan,
    bytes: Vec<u8>,
}

/// An image of `rows` rows at `start`, identity `[id; 32]`, with small distinct rows (about ±0.01, both signs)
/// seeded by `id`.
fn img(start: usize, rows: u32, id: u8) -> Img {
    let bytes = (0..rows as usize * ROW_WIDTH)
        .flat_map(|i| {
            let sign = if (i / 3) % 2 == 0 { 0 } else { 0x8000 };
            let mantissa = (i as u16).wrapping_mul(31).wrapping_add(u16::from(id)) & 0x3ff;
            (sign | 0x2000 | mantissa).to_le_bytes()
        })
        .collect();
    Img {
        span: ImageSpan {
            start: u32::try_from(start).unwrap(),
            rows,
            identity: [id; 32],
        },
        bytes,
    }
}

/// Sets each image's positions of `p` to the placeholder.
fn place(p: &mut [u32], imgs: &[&Img]) {
    for i in imgs {
        p[i.span.start as usize..i.span.end().unwrap() as usize].fill(PLACEHOLDER);
    }
}

fn layout_of(imgs: &[&Img]) -> Vec<ImageSpan> {
    imgs.iter().map(|i| i.span).collect()
}

/// The rows sent for `imgs` (part of a request's layout) in a context of `ctx_len` tokens; None for none.
fn rows_of(ctx_len: usize, imgs: &[&Img]) -> Option<ImageSpans> {
    if imgs.is_empty() {
        return None;
    }
    let layout = ImageLayout::new(u32::try_from(ctx_len).unwrap(), layout_of(imgs)).unwrap();
    let rows = imgs
        .iter()
        .map(|i| ProjectedRows::new(i.span.rows, i.bytes.clone()).unwrap())
        .collect();
    Some(ImageSpans::new(layout, rows).unwrap())
}

/// Every row of `imgs` as the model's spans, for the reference calls.
fn row_spans(imgs: &[&Img]) -> Vec<RowSpan> {
    imgs.iter()
        .map(|i| {
            let bytes = Array::from_slice(&i.bytes, &[i.span.rows as i32, ROW_BYTES as i32]);
            RowSpan {
                start: i.span.start as usize,
                rows: ops::view(&bytes, Dtype::BF16).unwrap(),
            }
        })
        .collect()
}

/// Gives every layer a synthetic image-row router bias (on) or removes it: the reduced weights carry none, and text
/// rows never read it.
fn set_bias_vl(m: &mut Model, on: bool) {
    let n = m.cfg.text_config.n_routed_experts;
    let bias: Vec<f32> = (0..n).map(|i| 0.25 * i as f32).collect();
    let bias = Array::from_slice(&bias, &[n as i32]);
    for layer in &mut m.layers {
        layer.ffn.gate_bias_vl = on.then(|| bias.clone());
    }
}

/// What an image request gave: the restored tokens, the cache digest after its prefill, the block ranges it
/// captured, and (token, logprob bits) per greedy step.
#[derive(Debug, PartialEq)]
struct ImageOut {
    have: usize,
    digest: [u8; 32],
    blocks: Vec<(usize, usize)>,
    tokens: Vec<(u32, u32)>,
}

/// Runs an image request on one rank as the engine does: plan and restore with its layout; then the replay-only
/// call of a whole-context hit, or the rest in slices ending on the 4096 grid, each given the layout and the rows
/// sent; then greedy decode and the insert. A refused prefill returns its error (nothing inserted).
fn image_request(
    model: &mut RankModel<'_>,
    pc: &mut BlockCache<'_>,
    id: u64,
    p: &[u32],
    layout: &[ImageSpan],
    rows: Option<&ImageSpans>,
) -> anyhow::Result<ImageOut> {
    let (last, ctx) = p.split_last().unwrap();
    let planned = pc.plan(ctx, layout)?;
    let (mut cache, have) = match pc.restore(id, ctx, layout, planned)? {
        Some(hit) => (hit.cache, hit.tokens),
        None => (model.new_cache()?, 0),
    };
    if have == ctx.len() {
        model.prefill_image(&[], layout, rows, &mut cache)?;
    }
    let mut at = have;
    while at < ctx.len() {
        let end = ((at / PREFIX_BLOCK + 1) * PREFIX_BLOCK).min(ctx.len());
        model.prefill_image(&ctx[at..end], layout, rows, &mut cache)?;
        at = end;
    }
    assert_eq!(cache.prefilled, ctx);
    let digest = cache.cache.digest();
    let blocks = cache.blocks.iter().map(|r| (r.start, r.end)).collect();
    let mut tokens = vec![];
    let mut input = *last;
    for _ in 0..IMAGE_STEPS {
        let (t, lp) = model.decode(input, &mut cache)?.greedy()?;
        tokens.push((t, lp.to_bits()));
        input = t;
    }
    pc.insert(id, ctx, layout, &cache)?;
    Ok(ImageOut {
        have,
        digest,
        blocks,
        tokens,
    })
}

/// The model's own run of the hit `ctx` would restore now (restored again, not inserted): its bounded replay to the
/// next grid line and the cold slices after it, all with every row of `all`. Returns the hit and the digest.
fn hit_reference(
    m: &Model,
    comm: &dyn Collective,
    pc: &mut BlockCache<'_>,
    id: u64,
    ctx: &[u32],
    layout: &[ImageSpan],
    all: &[&Img],
) -> (usize, [u8; 32]) {
    let planned = pc.plan(ctx, layout).unwrap();
    let hit = pc
        .restore(id, ctx, layout, planned)
        .unwrap()
        .expect("a hit");
    let mut c = hit.cache.cache;
    let spans = row_spans(all);
    let mut at = ((hit.tokens / PREFIX_BLOCK + 1) * PREFIX_BLOCK).min(ctx.len());
    m.prefill_replay_spans(
        &ctx[..at],
        &RowSpan::clip(&spans, 0, at).unwrap(),
        &mut c,
        comm,
        false,
        false,
    )
    .unwrap();
    while at < ctx.len() {
        let end = ((at / PREFIX_BLOCK + 1) * PREFIX_BLOCK).min(ctx.len());
        let local = RowSpan::clip(&spans, at, end).unwrap();
        m.prefill_spans(&ctx[at..end], &local, &mut c, comm, false, false)
            .unwrap();
        at = end;
    }
    (hit.tokens, c.digest())
}

/// Two images, one cut by the block grid at 8192: a cold request stores both blocks and a tail; warm hits off and on
/// the grid, and one a peer vote shrinks, need rows only for the spans the replay sees, and equal the model's own
/// replay with every row; another image of the same size and placeholders hits only the text before it.
#[test]
#[ignore = "check-long: full image hit, miss and replay matrix"]
fn image_hits_need_the_same_image_and_replay_as_the_model_long() {
    let _g = leo_mlx::test::gpu_lock();
    let mut s = setup();
    s.m.head_half = s.half.clone();
    set_bias_vl(&mut s.m, true);
    let m = &s.m;
    let cfg = &m.cfg;
    let comm = Identity::new(1, 2);
    let mut model = RankModel::new(m, &comm)
        .with_capture()
        .with_idle_memory(0, None, 0);
    let lookback = model.image_row_lookback();
    assert_eq!(
        lookback,
        cfg.window() + cfg.text_config.engram_max_ngram_size - 1
    );
    let (b, u) = (PREFIX_BLOCK, PREFIX_UNIT);
    let a = img(300, 256, 1);
    let c = img(2 * b - 100, 228, 3);
    let mut p = prompt(2 * b + 200 + 1, 31, cfg.vocab());
    place(&mut p, &[&a, &c]);
    let n = p.len() - 1;
    let layout = layout_of(&[&a, &c]);
    let all = rows_of(n, &[&a, &c]);
    let only_c = rows_of(n, &[&c]);
    let root = test_dir("image");
    let run = root.path().join("run");
    let cap = Arc::new(AtomicU64::new(u64::MAX));
    let mut pc = open(cfg, root.path(), vote(&cap), &run);

    let cold = image_request(&mut model, &mut pc, 1, &p, &layout, all.as_ref()).unwrap();
    assert_eq!(cold.have, 0);
    assert_eq!(cold.blocks, [(0, b), (b, 2 * b)]);

    // Off the grid, at the tail's checkpoint: a ends before P - lookback and needs no rows, c does.
    let tail_hit = 2 * b + u;
    let end = |i: &Img| i.span.end().unwrap() as usize;
    assert!(end(&a) + lookback <= tail_hit && end(&c) + lookback > tail_hit);
    let (want_have, want) = hit_reference(m, &comm, &mut pc, 90, &p[..n], &layout, &[&a, &c]);
    assert_eq!(want_have, tail_hit);
    let warm = image_request(&mut model, &mut pc, 2, &p, &layout, only_c.as_ref()).unwrap();
    assert_eq!(warm.have, tail_hit);
    assert_eq!(
        warm.digest, want,
        "the hit's replay is the model's with every row"
    );
    let again = image_request(&mut model, &mut pc, 3, &p, &layout, only_c.as_ref()).unwrap();
    assert_eq!(again, warm, "warm runs are repeatable");
    let err = image_request(&mut model, &mut pc, 4, &p, &layout, None).unwrap_err();
    assert!(err.to_string().contains("were not sent"), "{err:#}");

    // On the grid: a prompt that leaves the cached tail just after c.
    let mut q = p[..2 * b + 28].to_vec();
    q.extend(prompt(150, 37, cfg.vocab()));
    let nq = q.len() - 1;
    let (want_have, want) = hit_reference(m, &comm, &mut pc, 91, &q[..nq], &layout, &[&a, &c]);
    assert_eq!(want_have, 2 * b);
    let grid = image_request(
        &mut model,
        &mut pc,
        5,
        &q,
        &layout,
        rows_of(nq, &[&c]).as_ref(),
    )
    .unwrap();
    assert_eq!(grid.have, 2 * b);
    assert_eq!(grid.digest, want);

    // A peer holding one block: the hit shrinks to 4096 and the suffix captures the second block again.
    cap.store(1, Ordering::SeqCst);
    let (want_have, want) = hit_reference(m, &comm, &mut pc, 92, &p[..n], &layout, &[&a, &c]);
    assert_eq!(want_have, b);
    let short = image_request(&mut model, &mut pc, 6, &p, &layout, only_c.as_ref()).unwrap();
    cap.store(u64::MAX, Ordering::SeqCst);
    assert_eq!(short.have, b);
    assert_eq!(short.digest, want);
    assert_eq!(short.blocks, [(b, 2 * b)]);

    // Another image of the same size and placeholders: no hit past its start, the text before it still hits, and
    // a text request of the same tokens stops there too.
    let other = Img {
        span: ImageSpan {
            identity: [9; 32],
            ..a.span
        },
        bytes: img(300, 256, 9).bytes,
    };
    let other_layout = layout_of(&[&other, &c]);
    assert_eq!(pc.plan(&p[..n], &other_layout).unwrap() as usize, 2 * u);
    assert_eq!(pc.plan(&p[..n], &[]).unwrap() as usize, 2 * u);
    let miss = image_request(
        &mut model,
        &mut pc,
        7,
        &p,
        &other_layout,
        rows_of(n, &[&other, &c]).as_ref(),
    )
    .unwrap();
    assert_eq!(miss.have, 2 * u);
    assert_ne!(miss.tokens, cold.tokens, "another image, another answer");

    let agreed: Vec<u64> = records(&run).iter().map(|r| r[2]).collect();
    let (b, u, t) = (b as u64, u as u64, tail_hit as u64);
    assert_eq!(agreed, [0, t, t, 2 * b, b, 2 * u]);
    drop((model, pc));
    set_bias_vl(&mut s.m, false);
}

/// An image wholly after token 4096: a follow-up turn hits over both images without their rows and keeps one tail;
/// once the store evicts the image's blocks, descriptors alone are refused and every row runs it cold again.
#[test]
#[ignore = "check-long: image follow-ups across eviction and bounded replay"]
fn image_follow_up_keeps_one_tail_and_an_evicted_prefix_runs_cold_long() {
    let _g = leo_mlx::test::gpu_lock();
    let mut s = setup();
    s.m.head_half = s.half.clone();
    set_bias_vl(&mut s.m, true);
    let m = &s.m;
    let cfg = &m.cfg;
    let comm = Identity::new(1, 2);
    let mut model = RankModel::new(m, &comm)
        .with_capture()
        .with_idle_memory(0, None, 0);
    let (b, u) = (PREFIX_BLOCK, PREFIX_UNIT);
    let a = img(300, 256, 1);
    let d = img(b + 50, 200, 2);
    // Ends at 8191: of the Engram positions before the follow-up's replay (from 8192), it covers 8189 and 8190.
    let e = img(2 * b - 60, 59, 4);
    let mut p = prompt(2 * b + 200 + 1, 47, cfg.vocab());
    place(&mut p, &[&a, &d, &e]);
    let n = p.len() - 1;
    let layout = layout_of(&[&a, &d, &e]);
    let all = rows_of(n, &[&a, &d, &e]);
    let root = test_dir("image-turns");
    let run = root.path().join("run");
    let mut pc = open(cfg, root.path(), Box::new(present), &run);

    let cold = image_request(&mut model, &mut pc, 1, &p, &layout, all.as_ref()).unwrap();
    assert_eq!(cold.have, 0);
    let mut f = p.clone();
    f.extend(prompt(300, 53, cfg.vocab()));
    let nf = f.len() - 1;
    // No rows at all: e is only masked in the replay's seeded Engram history, from the layout.
    let (want_have, want) = hit_reference(m, &comm, &mut pc, 90, &f[..nf], &layout, &[&a, &d, &e]);
    assert_eq!(want_have, 2 * b + u);
    let turn = image_request(&mut model, &mut pc, 2, &f, &layout, None).unwrap();
    assert_eq!(
        turn.have,
        2 * b + u,
        "the hit covers the images without rows"
    );
    assert_eq!(
        turn.digest, want,
        "the layout's mask equals the model's with every row"
    );
    assert_eq!(
        pc.stats().memory.blocks,
        3,
        "two blocks and one tail: the follow-up's tail supersedes the first turn's"
    );
    assert_eq!(pc.plan(&f[..nf], &layout).unwrap() as usize, nf / u * u);
    drop(pc);

    // A store that holds the image's prefix and nothing more.
    let budget = 2 * BlockState::byte_len(cfg, 0, b).unwrap() as u64
        + BlockState::byte_len(cfg, 2 * b, 2 * b + u).unwrap() as u64;
    let root = test_dir("image-evict");
    let mut pc = BlockCache::open(
        cfg,
        test_domain(cfg),
        root.path(),
        StoreConfig::new(budget, 0),
        Box::new(present),
        Some(root.path()),
    )
    .unwrap();
    let first = image_request(&mut model, &mut pc, 3, &p, &layout, all.as_ref()).unwrap();
    assert_eq!(first, cold, "cold runs are repeatable");
    assert_eq!(pc.plan(&p[..n], &layout).unwrap() as usize, 2 * b + u);
    // An unrelated text prompt of two blocks evicts them.
    let t = prompt(2 * b + 1, 59, cfg.vocab());
    let tctx = &t[..2 * b];
    assert_eq!(pc.plan(tctx, &[]).unwrap(), 0);
    assert!(pc.restore(4, tctx, &[], 0).unwrap().is_none());
    let mut tc = RankCache::new(m.new_cache());
    model.prefill(&tctx[..b], &mut tc).unwrap();
    model.prefill(&tctx[b..], &mut tc).unwrap();
    pc.insert(4, tctx, &[], &tc).unwrap();
    assert_eq!(pc.plan(&p[..n], &layout).unwrap(), 0, "evicted");
    let err = image_request(&mut model, &mut pc, 5, &p, &layout, None).unwrap_err();
    assert!(err.to_string().contains("were not sent"), "{err:#}");
    let again = image_request(&mut model, &mut pc, 6, &p, &layout, all.as_ref()).unwrap();
    assert_eq!(again, cold, "an evicted prefix runs cold again");
    drop((model, pc));
    set_bias_vl(&mut s.m, false);
}
