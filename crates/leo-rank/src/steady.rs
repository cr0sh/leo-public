//! The steady figure of an idle sample: the part of the available bytes that lasts when the kernel re-sorts its file cache. Only
//! prefix hits past 131,072 tokens that are priced by their own rows are judged by it (`leo_engine::MemoryGuard::steady`;
//! docs/ops.md, section 8). Without it (0) they have the price of the same prompt cold, or the old one.

use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use leo_shm::holder::{VmCounts, available_bytes, page_size};

/// How long a sample waits for vm_stat.
const VM_STAT_LIMIT: Duration = Duration::from_millis(250);

/// This Mac's available memory at one moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Sample {
    /// The counted bytes (`leo_shm::holder::available_bytes`).
    pub counted: u64,
    /// Their steady part, never more, for the server's floor ([`steady`]); 0 when it cannot be told.
    pub steady: u64,
}

impl Sample {
    /// This moment's, for a server that keeps `floor` bytes available.
    pub fn now(floor: u64) -> Self {
        Self::of(available_bytes(), live_counts(), internal_pages(), floor)
    }

    /// Both figures from live counts, for a sample right after a move of file cache ([`crate::table_cache`]): the counts behind
    /// [`Sample::now`]'s counted bytes can be from before it.
    pub fn live(v: VmCounts, floor: u64) -> Self {
        Self::of(
            v.available_bytes(page_size()),
            Some(v),
            internal_pages(),
            floor,
        )
    }

    fn of(counted: u64, live: Option<VmCounts>, internal: u64, floor: u64) -> Self {
        let steady = live.map_or(0, |v| steady(&v, internal, page_size(), floor));
        Sample {
            counted,
            steady: steady.min(counted),
        }
    }
}
/// The steady bytes of `v` with `internal` pageable process pages, for a server that keeps `floor` bytes available. The floor
/// is in it twice: as the least inactive file cache, below which there is no figure, and as what is taken off the total.
///
/// What it protects: a request that fits it keeps the counted bytes (`VmCounts::available_bytes`) at the floor, although
/// they leave out the file cache on the active queue and the kernel moves pages there.
/// - While free memory lasts, a request takes that and the queues stay as they are: the inactive file cache of the sample is
///   still counted, and it is at least the floor by itself.
/// - Once free memory runs out, the kernel moves pages until both queues are as long. The counted bytes are then at least half
///   of `total` (free memory and the whole file cache) and the process pages together, or all of `total`. The figure is what
///   can be taken from `total` with that half still at the floor, plus the floor, which the guard takes off once more.
///   Process pages count a quarter: compressed at 4:3 or better their memory moves into `total`, and `total` and that
///   quarter together do not fall.
///
/// What it does not protect: the equal queues are what the kernel aims at, not a guarantee. They were measured on two Macs in
/// eight sessions (2026-12-24, 43,275 counts: the counted bytes stayed at least 1.0 GB above that half), four of them with
/// moves of file cache by the rank itself ([`crate::table_cache`]). Nor does it cover memory that other processes take after
/// the sample, or a kernel that sorts its queues in another way.
fn steady(v: &VmCounts, internal: u64, page: u64, floor: u64) -> u64 {
    if v.reclaimable_inactive() * page < floor {
        return 0;
    }
    let total = v.free_bytes(page) + v.file_backed.saturating_sub(v.speculative) * page;
    // The reusable and purgeable pages are process pages too, but in `total` already.
    let process = internal.saturating_sub(v.reusable + v.purgeable) * page;
    (total + process / 4)
        .saturating_sub(floor)
        .min(v.available_bytes(page))
}

/// The counts with the inactive pages of this moment. `VmCounts::now` has a copy up to 1 s old; only the system's own tools
/// get the live count, so this runs vm_stat (a few ms), as `leo_lock::mem::live_available_bytes` does. None when that fails
/// or takes longer than [`VM_STAT_LIMIT`].
pub(crate) fn live_counts() -> Option<VmCounts> {
    let mut vm_stat = Command::new("/usr/bin/vm_stat")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let started = Instant::now();
    // Its output fits a pipe, so it ends without a reader. One that cannot be waited for is ended as one that takes too long.
    loop {
        match vm_stat.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if started.elapsed() <= VM_STAT_LIMIT => {
                std::thread::sleep(Duration::from_millis(1));
            }
            Ok(None) | Err(_) => {
                let _ = vm_stat.kill();
                let _ = vm_stat.wait();
                return None;
            }
        }
    }
    let mut text = String::new();
    vm_stat.stdout.take()?.read_to_string(&mut text).ok()?;
    let inactive = text
        .lines()
        .find_map(|l| l.strip_prefix("Pages inactive:"))?;
    Some(VmCounts {
        inactive: inactive.trim().strip_suffix('.')?.parse().ok()?,
        ..VmCounts::now()
    })
}

/// The pageable process pages (`vm.page_pageable_internal_count`), 0 when the kernel does not say.
fn internal_pages() -> u64 {
    let (mut v, mut n) = (0u32, size_of::<u32>());
    // SAFETY: v and n are valid for the call; the counter is 32-bit.
    let rc = unsafe {
        libc::sysctlbyname(
            c"vm.page_pageable_internal_count".as_ptr(),
            (&raw mut v).cast(),
            &mut n,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 { v.into() } else { 0 }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    const PAGE: u64 = 16_384;
    /// The floor these samples were taken under.
    pub(crate) const FLOOR: u64 = 24_000_000_000;

    /// Host-a's sample of the request refused on 2026-12-23, and host-b's before a drop of the cache limit on 2026-12-24, in
    /// GB: free memory, the inactive queue, the file cache, process pages.
    pub(crate) const REFUSED: [f64; 4] = [7.2, 34.17, 66.7, 2.8];
    pub(crate) const BEFORE_A_DROP: [f64; 4] = [12.58, 59.94, 47.46, 17.57];

    /// The counted and the steady bytes of such a sample for a server that keeps `floor` bytes.
    pub(crate) fn of([free, inactive, file, process]: [f64; 4], floor: u64) -> (u64, u64) {
        let pages = |gb: f64| (gb * 1e9 / PAGE as f64) as u64;
        let v = VmCounts {
            free: pages(free),
            inactive: pages(inactive),
            file_backed: pages(file),
            ..Default::default()
        };
        (
            v.available_bytes(PAGE),
            steady(&v, pages(process), PAGE, floor),
        )
    }

    #[test]
    fn the_steady_figure_is_what_re_sorted_file_cache_leaves_above_the_floor() {
        let close = |sample, want: f64| {
            let got = of(sample, FLOOR).1 as f64 / 1e9;
            assert!((got - want).abs() < 0.001, "{sample:?}: {got}, not {want}");
        };
        // The counted figure while half of everything is far above the floor, and never more.
        close(REFUSED, 41.37);
        close([60.0, 60.0, 60.0, 0.0], 96.0);
        close([60.0, 60.0, 60.0, 96.0], 120.0);
        close([60.0, 60.0, 60.0, 200.0], 120.0);
        // Less with less memory: 60.04, a quarter of 17.57 of process pages, less 24.
        close(BEFORE_A_DROP, 40.4325);
        close([12.58, 59.94, 47.46, 0.0], 36.04);
        // 43 of memory and 24 of process pages; 20 of them compressed at 4:3 are 5 more of memory: the same figure.
        close([9.0, 34.0, 34.0, 24.0], 25.0);
        close([14.0, 34.0, 34.0, 4.0], 25.0);
        // The inactive file cache is the floor by itself, or there is no figure: neither more file cache on the active queue
        // nor process pages on the inactive one make up for it.
        close([8.0, 24.001, 24.001, 0.0], 8.001);
        close([60.0, 23.9, 80.0, 20.0], 0.0);
        close([60.0, 80.0, 23.9, 60.0], 0.0);
    }

    /// Both uses of the floor follow it: what is taken off the total, and the least inactive file cache.
    #[test]
    fn the_steady_figure_follows_the_floor() {
        let close = |sample, gb: u64, want: f64| {
            let got = of(sample, gb * 1_000_000_000).1 as f64 / 1e9;
            assert!(
                (got - want).abs() < 0.001,
                "{sample:?} at {gb}: {got}, not {want}"
            );
        };
        // 60.04 and a quarter of 17.57 of process pages, less the floor.
        close(BEFORE_A_DROP, 24, 40.4325);
        close(BEFORE_A_DROP, 16, 48.4325);
        // The counted figure is the limit at either.
        close(REFUSED, 24, 41.37);
        close(REFUSED, 16, 41.37);
        // To the page: no figure with less inactive file cache than the floor.
        let page = 1_000_000_000;
        let at = |inactive, floor| {
            let v = VmCounts {
                free: 30,
                inactive,
                file_backed: 40,
                ..Default::default()
            };
            steady(&v, 0, page, floor * page) / page
        };
        assert_eq!([at(24, 24), at(23, 24), at(16, 24)], [46, 0, 0]);
        assert_eq!([at(24, 16), at(16, 16), at(15, 16)], [54, 46, 0]);
    }

    /// A move of the Engram tables' pages (`table_cache`) changes the inactive count only.
    #[test]
    fn file_cache_moved_to_the_inactive_queue_raises_the_steady_figure_only_up_to_its_own_limit() {
        let with_inactive = |gb| of([20.0, gb, 60.0, 8.0], FLOOR);
        let (counted, steady) = with_inactive(60.0);
        // 80 of memory, 2 of process pages, less 24.
        assert!((steady as f64 / 1e9 - 58.0).abs() < 0.001);
        assert!(counted > with_inactive(40.0).0 + 19_900_000_000);
        assert_eq!(with_inactive(40.0).1, steady);
        // Before the move it was lower: held down by the counted bytes, or none with too little inactive file cache.
        let (counted, steady) = with_inactive(30.0);
        assert!(steady == counted && counted < 50_100_000_000);
        assert_eq!(with_inactive(20.0).1, 0);
    }

    #[test]
    fn every_page_counts_once() {
        let page = 1_000_000_000;
        let at = |inactive| VmCounts {
            free: 30,
            inactive,
            file_backed: 40,
            speculative: 5,
            purgeable: 2,
            reusable: 3,
        };
        // 40 of free memory, 35 of file cache; 5 of the process pages are in the first.
        let steady = |v: &VmCounts, internal| steady(v, internal, page, 24 * page);
        assert_eq!(steady(&at(24), 0), 51 * page);
        assert_eq!(steady(&at(24), 5), 51 * page);
        assert_eq!(steady(&at(24), 25), 56 * page);
        assert_eq!(steady(&at(24), 100), 64 * page, "the counted bytes");
        assert_eq!(steady(&at(23), 100), 0);
    }

    #[test]
    fn this_macs_counts_are_live_and_the_sample_is_never_above_the_counted_one() {
        assert!(internal_pages() > 0);
        assert!(live_counts().unwrap().inactive > 0);
        let now = Sample::now(FLOOR);
        assert!(now.counted > 0 && now.steady <= now.counted);
        let v = live_counts().unwrap();
        let live = Sample::live(v, FLOOR);
        assert_eq!(live.counted, v.available_bytes(page_size()));
        assert!(live.steady <= live.counted);
    }

    #[test]
    fn a_sample_is_never_steadier_than_it_is_large_and_0_without_live_counts() {
        let v = VmCounts {
            free: 2_000_000,
            inactive: 2_000_000,
            file_backed: 2_000_000,
            ..Default::default()
        };
        let whole = v.available_bytes(PAGE);
        let want = |counted, steady| Sample { counted, steady };
        assert_eq!(
            Sample::of(whole, Some(v), 0, FLOOR),
            want(whole, whole - FLOOR)
        );
        // The counted figure has a copy of the inactive count: it can be the lower one.
        assert_eq!(Sample::of(1_000, Some(v), 0, FLOOR), want(1_000, 1_000));
        assert_eq!(Sample::of(whole, None, 0, FLOOR), want(whole, 0));
    }
}
