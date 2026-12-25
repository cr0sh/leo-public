//! `leo-rank storage-bench`: cold random reads of this host's Engram tables, read-only, at the Engram's own access
//! pattern. No GPU, weights or exchange: under `leoctl run` each rank measures its own Mac at the same time.
//!
//! A read is a weight row drawn uniformly from either table (a scale row costs the same page), or the aligned window of
//! `size` bytes around it. Its pages are not resident when the block is prepared (mincore), and none is drawn twice in
//! a run. Methods, each in a closed loop of `depth` threads with one read outstanding per thread:
//! - `fault`: copy the row out of a shared read-only mapping, the row op's fallback copy (cpp/tp/engram.cpp).
//! - `advise`: one thread advises every row's pages with `madvise`, then copies in order, as a row op without a job.
//!   Its latencies are the copies', its rate counts the advice.
//! - `pread`: the row, buffered, through one shared descriptor.
//! - `direct`: `F_NOCACHE`, no read-ahead, own descriptor and page-aligned buffer. Real rows are not aligned: the
//!   kernel reads their whole page and drops it; aligned reads of 4 KiB or more move just their bytes.
//!
//! A block runs one cell (method, size, depth) until its reads end or [`BLOCK_LIMIT`], in random orders, each followed
//! by its reverse. Its JSON line (`storage_bench`) has its `device` bytes (the process's disk reads, read-ahead
//! included) and no rate: rates are the cells' (`storage_bench_cell`, and a table), over all their blocks, and none for
//! a cell under [`MIN_READS`] or [`MIN_WALL`] (`too_short`). Nothing is written or evicted, but all methods except
//! `direct` leave their device bytes in the page cache: at most `--warm-cap-mib`, printed at the end.

use std::fs::File;
use std::hint::black_box;
use std::io::Error;
use std::ops::Range;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Barrier;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use clap::Args as ClapArgs;
use serde_json::json;

use crate::env::RankEnv;

const MIB: usize = 1 << 20;
const PAGE: usize = 16 << 10;
const BLOCK_LIMIT: Duration = Duration::from_millis(400);
/// No block starts after this.
const RUN_LIMIT: Duration = Duration::from_secs(95);
/// Reads, and seconds, below which a cell reports no rate.
const MIN_READS: usize = 256;
const MIN_WALL: f64 = 0.05;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Method {
    Fault,
    Advise,
    Pread,
    Direct,
}

const METHODS: [Method; 4] = [Method::Fault, Method::Advise, Method::Pread, Method::Direct];

#[derive(ClapArgs)]
pub struct Args {
    /// Bytes per `direct` read: 0 is the real row (256 B), else a power of two from 4096 to 1 MiB.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "0,4096,16384,65536,262144"
    )]
    sizes: Vec<usize>,
    /// Queue depths (threads), 1 to 256. `advise` runs at depth 1 only: without it here, not at all.
    #[arg(long, value_delimiter = ',', default_value = "1,4,8,16,32,64,128")]
    depths: Vec<usize>,
    /// Orders, each run forwards and backwards: twice as many blocks per cell.
    #[arg(long, default_value_t = 2)]
    pairs: usize,
    /// MiB of pages a block brings in (`fault`: 2 times, for enough reads; `direct`, which leaves none cached: 4 times).
    #[arg(long, default_value_t = 64)]
    block_mib: usize,
    /// MiB the run may bring into the page cache; blocks that could pass it are skipped.
    #[arg(long, default_value_t = 6144)]
    warm_cap_mib: usize,
    #[arg(long, default_value_t = 1)]
    seed: u64,
}

/// One table file and its weight rows: byte offset, rows, bytes per row. The mapping is the process's for good.
struct Table {
    buffered: File,
    direct: File,
    map: &'static [u8],
    rows: (usize, usize, usize),
}

impl Table {
    fn open(path: &Path, rows: (usize, usize, usize)) -> Result<Self> {
        let (buffered, direct) = (File::open(path)?, File::open(path)?);
        let len = buffered.metadata()?.len() as usize;
        ensure!(rows.0 + rows.1 * rows.2 <= len, "{rows:?} outside {len} B");
        let (fd, null) = (direct.as_raw_fd(), std::ptr::null_mut());
        let (prot, share, mapped) = (libc::PROT_READ, libc::MAP_SHARED, buffered.as_raw_fd());
        // SAFETY: calls on open descriptors, checked; the mapping is never unmapped and the file is read-only.
        let map = unsafe {
            let p = libc::mmap(null, len, prot, share, mapped, 0);
            if p == libc::MAP_FAILED
                || libc::fcntl(fd, libc::F_NOCACHE, 1) != 0
                || libc::fcntl(fd, libc::F_RDAHEAD, 0) != 0
            {
                bail!("{}: {}", path.display(), Error::last_os_error());
            }
            std::slice::from_raw_parts(p.cast::<u8>(), len)
        };
        Ok(Self {
            buffered,
            direct,
            map,
            rows,
        })
    }

    /// Resident pages among `pages`.
    fn resident(&self, pages: Range<usize>) -> Result<usize> {
        let mut state = vec![0; pages.len()];
        // SAFETY: the pages lie inside the mapping and `state` holds one byte for each.
        let rc = unsafe {
            let at = self.map.as_ptr().add(pages.start * PAGE);
            libc::mincore(at.cast(), state.len() * PAGE, state.as_mut_ptr())
        };
        ensure!(rc == 0, "mincore: {}", Error::last_os_error());
        let resident = |s: &&libc::c_char| i32::from(**s) & libc::MINCORE_INCORE != 0;
        Ok(state.iter().filter(resident).count())
    }
}

/// One read: table, byte offset, bytes.
#[derive(Clone, Copy, Debug)]
struct Op(usize, usize, usize);

impl Op {
    fn pages(&self) -> Range<usize> {
        self.1 / PAGE..(self.1 + self.2).div_ceil(PAGE)
    }
}

/// splitmix64.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((u128::from(z ^ (z >> 31)) * n as u128) >> 64) as usize
    }
}

/// Per table and page: whether this run drew it.
type Used = Vec<Vec<bool>>;

/// `n` cold reads of `size` bytes (0: the row) at random rows, fewer when they run out.
fn draw(t: &[Table], used: &mut Used, rng: &mut Rng, n: usize, size: usize) -> Result<Vec<Op>> {
    let (mut ops, mut misses) = (Vec::with_capacity(n), 0);
    while ops.len() < n && misses < 10_000 {
        let i = rng.below(t.len());
        let (start, rows, bytes) = t[i].rows;
        let at = start + rng.below(rows) * bytes;
        let op = if size == 0 {
            Op(i, at, bytes)
        } else {
            Op(i, at - at % size, size)
        };
        misses += 1;
        let fresh = op.1 + op.2 <= t[i].map.len() && !used[i][op.pages()].contains(&true);
        if fresh && t[i].resident(op.pages())? == 0 {
            used[i][op.pages()].fill(true);
            ops.push(op);
            misses = 0;
        }
    }
    Ok(ops)
}

/// Bytes this process has read from disk.
fn device_bytes() -> Result<usize> {
    // SAFETY: a zeroed rusage_info_v4 is valid, and the flavor matches the struct.
    unsafe {
        let mut info: libc::rusage_info_v4 = std::mem::zeroed();
        let p = (&raw mut info).cast();
        let rc = libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, p);
        ensure!(rc == 0, "rusage: {}", Error::last_os_error());
        Ok(info.ri_diskio_bytesread as usize)
    }
}

fn read(t: &Table, method: Method, op: &Op, buf: &mut [u8]) -> std::io::Result<()> {
    match method {
        Method::Fault | Method::Advise => buf.copy_from_slice(&t.map[op.1..][..op.2]),
        Method::Pread => t.buffered.read_exact_at(buf, op.1 as u64)?,
        Method::Direct => t.direct.read_exact_at(buf, op.1 as u64)?,
    }
    black_box(buf);
    Ok(())
}

/// The row op's advice of every read's pages.
fn advise(tables: &[Table], ops: &[Op]) {
    for op in ops {
        let p = op.pages();
        // SAFETY: the pages lie inside the mapping; the advice changes no memory.
        unsafe {
            let at = tables[op.0].map.as_ptr().add(p.start * PAGE);
            libc::madvise(at.cast_mut().cast(), p.len() * PAGE, libc::MADV_WILLNEED);
        }
    }
}

/// Runs `ops` in order on the cell's threads until they end or `limit`: the latencies of the reads done, and the time
/// from the first one's start to the last one's end.
fn time(tables: &[Table], c: Cell, ops: &[Op], limit: Duration) -> Result<(Vec<u64>, Duration)> {
    let Cell(method, _, depth) = c;
    let (next, gate) = (AtomicUsize::new(0), Barrier::new(depth));
    let len = ops.iter().map(|o| o.2).max().unwrap_or(0);
    let worker = || -> Result<(Vec<u64>, Instant, Instant)> {
        let mut buf = vec![1u8; len + PAGE];
        let skip = buf.as_ptr().align_offset(PAGE); // to a page boundary
        let mut ns = Vec::with_capacity(ops.len());
        gate.wait();
        let start = Instant::now();
        let mut end = start;
        let op = || ops.get(next.fetch_add(1, Ordering::Relaxed));
        while let Some(op) = op().filter(|_| end - start < limit) {
            let t = Instant::now();
            read(&tables[op.0], method, op, &mut buf[skip..][..op.2])?;
            end = Instant::now();
            ns.push((end - t).as_nanos() as u64);
        }
        Ok((ns, start, end))
    };
    let done = std::thread::scope(|s| {
        let threads: Vec<_> = (0..depth).map(|_| s.spawn(worker)).collect();
        let join = |t: std::thread::ScopedJoinHandle<_>| t.join().expect("a reader panicked");
        threads.into_iter().map(join).collect::<Result<Vec<_>>>()
    })?;
    let start = done.iter().map(|d| d.1).min().context("no thread")?;
    let end = done.iter().map(|d| d.2).max().context("no thread")?;
    Ok((done.into_iter().flat_map(|d| d.0).collect(), end - start))
}

/// p50, p95 and p99 (nearest rank) in µs; sorts.
fn percentiles(ns: &mut [u64]) -> [f64; 3] {
    ns.sort_unstable();
    [0.5, 0.95, 0.99].map(|p| {
        let i = (p * ns.len().saturating_sub(1) as f64).round() as usize;
        ns.get(i).map_or(0.0, |&v| v as f64 / 1e3)
    })
}

/// Method, bytes per read (0: the row), depth.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Cell(Method, usize, usize);

impl Cell {
    /// Bytes a read brings from the device, for the caps: whole pages, for faults with the neighbours the kernel adds.
    fn unit(self) -> usize {
        let pages = if self.0 == Method::Fault { 4 } else { 1 };
        self.1.max(pages * PAGE)
    }

    fn reads(self, block_mib: usize) -> usize {
        let times = [2, 1, 1, 4][self.0 as usize]; // in `Method`'s order
        times * block_mib * MIB / self.unit()
    }
}

fn cells(a: &Args) -> Vec<Cell> {
    let mut v = Vec::new();
    for m in METHODS {
        for &d in &a.depths {
            match m {
                Method::Direct => v.extend(a.sizes.iter().map(|&s| Cell(m, s, d))),
                Method::Advise if d != 1 => {}
                _ => v.push(Cell(m, 0, d)),
            }
        }
    }
    v
}

/// `pairs` permutations of `0..n`, each followed by its reverse.
fn order(n: usize, pairs: usize, rng: &mut Rng) -> Vec<usize> {
    let mut perm: Vec<usize> = (0..n).collect();
    let mut out = Vec::with_capacity(2 * n * pairs);
    for _ in 0..pairs {
        (1..n).rev().for_each(|i| perm.swap(i, rng.below(i + 1)));
        out.extend(perm.iter().chain(perm.iter().rev()));
    }
    out
}

pub fn run(a: Args) -> Result<()> {
    let cfg = leo_model::Config::from_dir(&RankEnv::from_env()?.model_dir)?;
    let files = leo_model::engram_tables(&cfg)?;
    let tables = files.iter().map(|(path, rows)| Table::open(path, *rows));
    run_on(&tables.collect::<Result<Vec<_>>>()?, &a).map(|_| ())
}

/// Runs the plan; (each cell's rate, None when too short; blocks skipped; bytes left in the page cache).
fn run_on(tables: &[Table], a: &Args) -> Result<(Vec<Option<f64>>, usize, usize)> {
    let size = |s: &usize| *s == 0 || s.is_power_of_two() && (4096..=MIB).contains(s);
    let depth = |d: &usize| (1..=256).contains(d);
    let valid = a.sizes.iter().all(size) && a.depths.iter().all(depth);
    ensure!(valid, "--sizes or --depths out of range (see --help)");
    let rank = std::env::var("MLX_RANK")
        .ok()
        .and_then(|r| r.parse::<usize>().ok());
    let (t0, mut rng, cells) = (Instant::now(), Rng(a.seed), cells(a));
    let unused = |t: &Table| vec![false; t.map.len().div_ceil(PAGE)];
    let mut used: Used = tables.iter().map(unused).collect();
    let mut sums = vec![(Vec::new(), 0.0, 0); cells.len()];
    let (mut skipped, mut warmed) = (0, 0);
    let plan = order(cells.len(), a.pairs, &mut rng);
    for (block, c) in plan.into_iter().enumerate() {
        let Cell(method, size, depth) = cells[c];
        let (warms, n) = (method != Method::Direct, cells[c].reads(a.block_mib));
        let over = warms && warmed + n * cells[c].unit() > a.warm_cap_mib * MIB;
        let run = !over && t0.elapsed() < RUN_LIMIT;
        let ops = draw(tables, &mut used, &mut rng, n * usize::from(run), size)?;
        if ops.is_empty() {
            skipped += 1;
            continue;
        }
        let (at, d0) = (t0.elapsed(), device_bytes()?);
        if method == Method::Advise {
            advise(tables, &ops);
        }
        let advised = (t0.elapsed() - at).as_secs_f64();
        let (mut ns, wall) = time(tables, cells[c], &ops, BLOCK_LIMIT)?;
        let (device, wall) = (device_bytes()? - d0, wall.as_secs_f64() + advised);
        warmed += if warms { device } else { 0 };
        let [p50, p95, p99] = percentiles(&mut ns);
        leo_obs::data_line(json!({
            "event": "storage_bench", "rank": rank, "block": block, "method": format!("{method:?}").to_lowercase(),
            "size": size, "depth": depth, "at_s": at.as_secs_f64(), "reads": ns.len(), "wall_ms": wall * 1e3,
            "advise_ms": advised * 1e3, "device": device, "p50_us": p50, "p95_us": p95, "p99_us": p99,
        }));
        let s = &mut sums[c];
        s.0.extend(ns);
        s.1 += wall;
        s.2 += device;
    }
    tracing::info!("method    size depth  reads      iops dev MB/s  p50_us  p95_us  p99_us");
    let mut rates = Vec::new();
    for (&Cell(method, size, depth), (mut ns, wall, device)) in cells.iter().zip(sums) {
        let [p50, p95, p99] = percentiles(&mut ns);
        let (method, n) = (format!("{method:?}").to_lowercase(), ns.len());
        let iops = (n >= MIN_READS && wall >= MIN_WALL).then_some(n as f64 / wall);
        let mb_s = iops.map(|_| device as f64 / wall / 1e6);
        leo_obs::data_line(json!({
            "event": "storage_bench_cell", "rank": rank, "method": method, "size": size, "depth": depth, "reads": n,
            "wall_ms": wall * 1e3, "too_short": iops.is_none(), "iops": iops, "device_mb_s": mb_s,
            "p50_us": p50, "p95_us": p95, "p99_us": p99,
        }));
        let show = |v: Option<f64>| v.map_or("too short".into(), |v| format!("{v:.0}"));
        let (rate, mb_s) = (show(iops), show(mb_s));
        tracing::info!(
            "{method:<7} {size:>6} {depth:>5} {n:>6} {rate:>9} {mb_s:>8} {p50:>7.0} {p95:>7.0} {p99:>7.0}"
        );
        rates.push(iops);
    }
    leo_obs::data_line(json!({
        "event": "storage_bench_end", "rank": rank, "skipped": skipped, "warmed": warmed,
        "seconds": t0.elapsed().as_secs_f64(),
    }));
    Ok((rates, skipped, warmed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        a: Args,
    }

    fn args(line: &str) -> Args {
        Cli::parse_from(format!("x {line}").split_whitespace()).a
    }

    /// 200,000 rows whose pages are not in the page cache (written past it), at the real files' offset.
    fn cold_table(dir: &Path) -> Table {
        let path = dir.join("table");
        let f = File::create(&path).unwrap();
        // SAFETY: a plain call on an open descriptor.
        unsafe { assert_eq!(libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1), 0) };
        let buf: Vec<u8> = (0..MIB + PAGE).map(|i| (i / 251) as u8).collect();
        let buf = &buf[buf.as_ptr().align_offset(PAGE)..][..MIB];
        for i in 0..50 {
            f.write_all_at(buf, (i * MIB) as u64).unwrap();
        }
        f.sync_all().unwrap();
        Table::open(&path, (664, 200_000, 256)).unwrap()
    }

    /// The default plan stays inside the warm cap, and an order runs every cell forwards, then backwards.
    #[test]
    fn the_default_plan_is_balanced_and_fits_its_cap() {
        let a = args("");
        let cells = cells(&a);
        assert_eq!(cells.len(), 7 + 1 + 7 + 7 * 5);
        let cached = cells.iter().filter(|c| c.0 != Method::Direct);
        let warm: usize = cached.map(|c| c.reads(a.block_mib) * c.unit()).sum();
        assert!(2 * a.pairs * warm <= a.warm_cap_mib * MIB, "{warm}");
        let mut v = order(7, 2, &mut Rng(3));
        assert_ne!(v[..7], v[14..21]);
        v.truncate(14);
        assert!(v.iter().eq(v.iter().rev()));
        v[..7].sort_unstable();
        assert_eq!(v[..7], [0, 1, 2, 3, 4, 5, 6]);
    }

    /// Whether each method leaves its pages resident, that it reads the file's bytes, and that no page comes twice.
    #[test]
    fn methods_leave_what_they_claim() {
        let d = tempfile::tempdir().unwrap();
        let t = [cold_table(d.path())];
        let (mut used, mut rng) = (vec![vec![false; 3200]], Rng(1));
        let mut seen = std::collections::HashSet::new();
        let mut plan = METHODS.map(|m| (m, 0)).to_vec();
        plan.push((Method::Direct, 4 * PAGE));
        for (m, size) in plan {
            let ops = draw(&t, &mut used, &mut rng, 32, size).unwrap();
            let done = time(&t, Cell(m, size, 4), &ops, Duration::MAX).unwrap().0;
            assert_eq!(done.len(), 32);
            for o in &ops {
                let left = o.pages().len() * usize::from(m != Method::Direct);
                assert_eq!(t[0].resident(o.pages()).unwrap(), left, "{m:?} {o:?}");
                assert!(o.pages().all(|p| seen.insert(p)), "{o:?} again");
            }
            for o in &ops {
                let mut buf = vec![0; o.2];
                read(&t[0], m, o, &mut buf).unwrap();
                assert!(buf == t[0].map[o.1..][..o.2], "{m:?} {o:?}");
            }
        }
    }

    /// Every block of a small plan runs, and its cells are too short for a rate; blocks past the warm cap are skipped.
    #[test]
    fn a_small_run() {
        let d = tempfile::tempdir().unwrap();
        let t = [cold_table(d.path())];
        let small = "--sizes 0,16384 --depths 1 --block-mib 1 --pairs 1";
        let (rates, skipped, warmed) = run_on(&t, &args(small)).unwrap();
        assert_eq!((rates.len(), skipped), (5, 0));
        assert!(rates[..3].iter().all(Option::is_none) && warmed > 0);
        let capped = args(&format!("{small} --warm-cap-mib 0"));
        assert_eq!(run_on(&t, &capped).unwrap().1, 2 * 3);
    }
}
