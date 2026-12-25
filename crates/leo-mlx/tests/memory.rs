//! The allocator's buffer cache against the system's available memory (what the serving memory guard samples, here
//! with the counts of the moment: `leo_lock::mem::live_available_bytes`): whether freed MLX buffers already count as
//! available, and when a lowered cache limit gives them back.

use leo_lock::mem::live_available_bytes;
use leo_mlx::test::gpu_lock_for;
use leo_mlx::{Array, Dtype, eval, memory, ops};

const GB: f64 = 1e9;
/// One array: 512 MiB of f32.
const ROWS: i32 = 1 << 14;
const COLS: i32 = 1 << 13;
const ARRAY_BYTES: usize = ROWS as usize * COLS as usize * 4;
const ARRAYS: usize = 6;
/// What a test here declares: 4.57 GB at its peak (the process's footprint, 2026-12-23) plus 15 %, rounded up.
const PEAK_BYTES: u64 = 6_000_000_000;

/// Live, not the server's figure: two readings are compared, and the copy in that one may be from before the first.
fn available_bytes() -> u64 {
    live_available_bytes().unwrap()
}

/// `ARRAYS` evaluated arrays, each a distinct allocation of `ARRAY_BYTES`.
fn live() -> Vec<Array> {
    let z = ops::zeros(&[ROWS, COLS], Dtype::F32).unwrap();
    let arrays: Vec<Array> = (0..ARRAYS).map(|_| ops::add(&z, &z).unwrap()).collect();
    let refs: Vec<&Array> = arrays.iter().collect();
    eval(&refs).unwrap();
    arrays
}

/// Waits (bounded) until the dropped arrays' buffers are back in the cache: MLX frees a buffer when the command
/// buffer that used it completes, on its own thread, a moment after `synchronize` returns.
fn wait_cached(at_least: usize) {
    leo_mlx::synchronize().unwrap();
    let t0 = std::time::Instant::now();
    while memory::cache() < at_least && t0.elapsed() < std::time::Duration::from_secs(10) {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

fn row(what: &str, avail: u64) {
    println!(
        "{what:<34} avail={:7.2} GB active={:6.2} GB cache={:6.2} GB",
        avail as f64 / GB,
        memory::active() as f64 / GB,
        memory::cache() as f64 / GB
    );
}

/// Freed MLX buffers kept in the cache, and even right after `clear_cache`, are not in the available figure: the
/// guard's credit for the cache is not a double one. Lowering the cache limit does not trim by itself: the next
/// allocation does (MLX's allocator trims after each `malloc`, and `free` stops recycling once the cache is at the
/// limit); `clear_cache` does at once.
#[test]
fn cache_is_not_available_and_trims_at_the_next_allocation() {
    let _g = gpu_lock_for(PEAK_BYTES);
    let limit = ARRAYS * ARRAY_BYTES * 2;
    let old = memory::set_cache_limit(limit);
    memory::clear_cache();
    let cache = (ARRAYS * ARRAY_BYTES) as u64;

    row("start", available_bytes());
    let arrays = live();
    let held = available_bytes();
    row("arrays live", held);
    drop(arrays);
    wait_cached((cache * 9 / 10) as usize);
    let cached = available_bytes();
    row("arrays freed (in the cache)", cached);
    assert!(
        memory::cache() as u64 >= cache * 9 / 10,
        "the freed buffers are cached"
    );
    // the cached bytes did not become available (the live system moves by a few hundred MB between reads)
    assert!(
        cached < held + cache / 2,
        "cached buffers are not available memory"
    );
    memory::clear_cache();
    row("after clear_cache", available_bytes());
    assert!(
        available_bytes() < held + cache / 2,
        "cleared buffers are not available at once"
    );

    // a lowered limit: no trim at once, a trim at the next allocation
    let arrays = live();
    drop(arrays);
    wait_cached((cache * 9 / 10) as usize);
    let before = memory::cache();
    row("arrays freed again", available_bytes());
    assert!(before >= (cache * 9 / 10) as usize, "cache {before}");
    let target = ARRAY_BYTES; // one array's worth
    memory::set_cache_limit(target);
    row("limit lowered to 1 array", available_bytes());
    assert_eq!(
        memory::cache(),
        before,
        "set_cache_limit alone trims nothing"
    );
    let probe = ops::add(
        &ops::zeros(&[16, 16], Dtype::F32).unwrap(),
        &ops::zeros(&[16, 16], Dtype::F32).unwrap(),
    )
    .unwrap();
    eval(&[&probe]).unwrap();
    row("after one small allocation", available_bytes());
    println!(
        "cache {:.2} GB -> {:.2} GB",
        before as f64 / GB,
        memory::cache() as f64 / GB
    );
    assert!(
        memory::cache() <= target + ARRAY_BYTES,
        "the next allocation trims to the limit"
    );

    memory::set_cache_limit(old);
}

/// Measurement (prints, asserts nothing): how long after `clear_cache` the
/// released buffers' pages reappear in the available figure.
#[test]
#[ignore = "timing probe: about 20 s, prints the delay"]
fn released_buffers_return_to_available_after_a_delay() {
    let _g = gpu_lock_for(PEAK_BYTES);
    memory::set_cache_limit(ARRAYS * ARRAY_BYTES * 2);
    memory::clear_cache();
    let cache = (ARRAYS * ARRAY_BYTES) as u64;
    drop(live());
    wait_cached((cache * 9 / 10) as usize);
    let cached = available_bytes();
    memory::clear_cache();
    let t0 = std::time::Instant::now();
    let mut now = available_bytes();
    while now < cached + cache * 8 / 10 && t0.elapsed() < std::time::Duration::from_secs(60) {
        std::thread::sleep(std::time::Duration::from_millis(100));
        now = available_bytes();
    }
    println!(
        "available {:.2} -> {:.2} GB, {:.1} s after clear_cache (cache was {:.2} GB)",
        cached as f64 / GB,
        now as f64 / GB,
        t0.elapsed().as_secs_f64(),
        cache as f64 / GB
    );
    // measured 2026-12-14, one Mac: back after 19-22 s in three runs, 0.7 of 3.2 GB within 60 s in two
}
