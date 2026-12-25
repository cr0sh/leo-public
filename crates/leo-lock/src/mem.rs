//! Available memory, as the weight holder, the launch preflight, the server's memory guard and the GPU test lock's
//! floor ([`crate::test_gpu`]) count it.

use std::ffi::CString;
use std::io;
use std::mem::size_of;
use std::process::{Command, Stdio};

/// The page counts behind `vm_avail_b`. The counting rule (a design decision): memory is available when the
/// kernel recovers it without compressing or swapping anonymous pages, and only then. So `available_bytes` counts
/// - free, speculative (read-ahead file pages) and purgeable pages;
/// - reusable pages (MADV_FREE_REUSABLE, e.g. a JS engine's freed heap): anonymous, but the kernel takes them back
///   at once; disjoint from the three above;
/// - the file cache on the inactive queue, estimated as min(inactive, file-backed - speculative): an upper bound
///   (file-backed pages capped by the inactive count), since the kernel has no inactive-file counter. File-backed
///   pages are external, so disjoint from reusable; speculative ones are counted already.
///
/// Never counted: active or inactive anonymous pages, which the kernel recovers only by compressing them. (Before
/// the segment was locked, host-b compressed 83 GiB of an idle resident segment instead of dropping file cache;
/// the holder mlocks it.) `now` takes `inactive` from host_statistics64, whose answer is up to 1 s old: the kernel
/// limits the calls of all processes but its own tools together and repeats one copy to the rest. The other counts
/// are live sysctls. [`live_available_bytes`] has no such copy in it.
///
/// The rule is the kernel's order of reclaim only while there is enough file cache. With little left it takes idle
/// anonymous pages first (XNU's vps_choose_victim_page).
///
/// File cache on the active queue is therefore not counted ([`VmCounts::uncounted_file_bytes`]), although it is as
/// reclaimable. Whoever knows such pages moves them to the inactive queue (MADV_DONTNEED) instead of counting them: the
/// GPU tests their fixtures (`give_back`), the server its Engram tables (leo-rank `table_cache`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VmCounts {
    pub free: u64,
    pub speculative: u64,
    pub purgeable: u64,
    pub reusable: u64,
    pub inactive: u64,
    pub file_backed: u64,
}

impl VmCounts {
    pub fn now() -> Self {
        Self::with(inactive_pages())
    }

    /// `inactive` pages and the other counts as they are now.
    fn with(inactive: u64) -> Self {
        VmCounts {
            free: sysctl_u32("vm.page_free_count"),
            speculative: sysctl_u32("vm.page_speculative_count"),
            purgeable: sysctl_u32("vm.page_purgeable_count"),
            reusable: sysctl_u32("vm.page_reusable_count"),
            inactive,
            file_backed: sysctl_u32("vm.page_pageable_external_count"),
        }
    }

    /// The inactive file cache's upper bound (see the type doc).
    pub fn reclaimable_inactive(&self) -> u64 {
        self.inactive
            .min(self.file_backed.saturating_sub(self.speculative))
    }

    /// free + speculative + purgeable + reusable: pages the kernel hands out without reclaiming anything.
    pub fn free_bytes(&self, page_size: u64) -> u64 {
        (self.free + self.speculative + self.purgeable + self.reusable) * page_size
    }

    /// `free_bytes` plus the inactive file cache (the counting rule in the type doc).
    pub fn available_bytes(&self, page_size: u64) -> u64 {
        self.free_bytes(page_size) + self.reclaimable_inactive() * page_size
    }

    /// The file cache `available_bytes` leaves out: file-backed pages that are neither speculative nor in
    /// [`VmCounts::reclaimable_inactive`]. A lower bound, since that is an upper bound.
    pub fn uncounted_file_bytes(&self, page_size: u64) -> u64 {
        self.file_backed
            .saturating_sub(self.speculative)
            .saturating_sub(self.reclaimable_inactive())
            * page_size
    }
}

/// Available bytes now (see `VmCounts`).
pub fn available_bytes() -> u64 {
    VmCounts::now().available_bytes(page_size())
}

/// [`available_bytes`] with the inactive count of this moment, for the GPU tests' admission: a copy from before the
/// last test mapped its fixtures is too high by their size (up to 22 GB, measured 2026-12-23). Takes a few
/// milliseconds: only the system's own tools get the live count, so it runs vm_stat. An error when that fails, never
/// the copy instead.
pub fn live_available_bytes() -> io::Result<u64> {
    const VM_STAT: &str = "/usr/bin/vm_stat";
    let out = Command::new(VM_STAT)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| io::Error::new(e.kind(), format!("{VM_STAT}: {e}")))?;
    let inactive = out
        .status
        .success()
        .then(|| vm_stat_inactive(&String::from_utf8_lossy(&out.stdout)))
        .flatten()
        .ok_or_else(|| {
            io::Error::other(format!("{VM_STAT}: {}, no inactive page count", out.status))
        })?;
    Ok(VmCounts::with(inactive).available_bytes(page_size()))
}

/// The inactive page count in vm_stat's output.
fn vm_stat_inactive(text: &str) -> Option<u64> {
    let line = text
        .lines()
        .find_map(|l| l.strip_prefix("Pages inactive:"))?;
    line.trim().strip_suffix('.')?.parse().ok()
}

/// host_statistics64's inactive page count (0 when the call fails: nothing extra is counted).
fn inactive_pages() -> u64 {
    static HOST: std::sync::OnceLock<libc::mach_port_t> = std::sync::OnceLock::new();
    // SAFETY: mach_host_self has no preconditions; one send right, kept for the process's life.
    #[allow(deprecated)]
    let host = *HOST.get_or_init(|| unsafe { libc::mach_host_self() });
    // SAFETY: vm_statistics64 is plain data; count is its size in natural_t units, as the call expects.
    unsafe {
        let mut st: libc::vm_statistics64 = std::mem::zeroed();
        let mut count = libc::HOST_VM_INFO64_COUNT;
        let rc = libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            (&mut st as *mut libc::vm_statistics64).cast(),
            &mut count,
        );
        if rc == 0 { st.inactive_count as u64 } else { 0 }
    }
}

fn sysctl_u32(name: &str) -> u64 {
    let c = CString::new(name).expect("sysctl name");
    let mut v: u32 = 0;
    let mut n = size_of::<u32>();
    // SAFETY: v and n are valid for the call; these counters are 32-bit.
    let rc = unsafe {
        libc::sysctlbyname(
            c.as_ptr(),
            (&mut v as *mut u32).cast(),
            &mut n,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 { v as u64 } else { 0 }
}

/// The VM page size (vm_kernel_page_size on Apple silicon).
pub fn page_size() -> u64 {
    // SAFETY: sysconf has no preconditions.
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as u64 }
}

/// All the memory this Mac has.
pub fn physical_bytes() -> u64 {
    // SAFETY: sysconf has no preconditions.
    let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
    pages as u64 * page_size()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_bytes_are_the_macs_memory() {
        let out = Command::new("/usr/sbin/sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .unwrap();
        let bytes: u64 = String::from_utf8(out.stdout)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        assert_eq!(physical_bytes(), bytes);
    }

    #[test]
    fn available_counts_reusable_pages() {
        let c = VmCounts {
            free: 100,
            speculative: 20,
            purgeable: 3,
            reusable: 1000,
            inactive: 0,
            file_backed: 20,
        };
        assert_eq!(c.available_bytes(16384), 1123 * 16384);
        assert_eq!(
            VmCounts { reusable: 0, ..c }.available_bytes(16384),
            123 * 16384
        );
        // reclaimable inactive: min(inactive, file-backed - speculative)
        let c = VmCounts {
            inactive: 500,
            file_backed: 320,
            ..c
        };
        assert_eq!(c.reclaimable_inactive(), 300);
        assert_eq!(c.available_bytes(1), 1423);
        assert_eq!(c.free_bytes(1), 1123);
        assert_eq!(c.uncounted_file_bytes(16384), 0);
        let busy = VmCounts { inactive: 50, ..c };
        assert_eq!(busy.reclaimable_inactive(), 50);
        // the rest of the file cache is on the active queue; with less file cache than speculative pages, none
        assert_eq!(busy.uncounted_file_bytes(16384), 250 * 16384);
        let none = VmCounts {
            file_backed: 10,
            ..busy
        };
        assert_eq!(none.uncounted_file_bytes(16384), 0);
        // inactive pages that are not file cache (anonymous) are not counted
        assert_eq!(
            VmCounts {
                file_backed: 10,
                ..c
            }
            .reclaimable_inactive(),
            0
        );
        let live = VmCounts::now();
        assert!(live.inactive > 0, "host_statistics64 inactive");
        assert!(
            live.file_backed > 0,
            "sysctl vm.page_pageable_external_count"
        );
        assert!(live.reclaimable_inactive() <= live.inactive);
        assert!(live.free > 0, "sysctl vm.page_free_count");
        assert_eq!(page_size(), 16384);
    }

    #[test]
    fn the_live_reading_needs_vm_stats_inactive_line() {
        let text = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
                    Pages free:                                  8060442.\n\
                    Pages active:                                1856975.\n\
                    Pages inactive:                              6235491.\n\
                    Pages speculative:                             21459.\n";
        assert_eq!(vm_stat_inactive(text), Some(6_235_491));
        for bad in [
            "",
            "Pages active:  1856975.\n",
            "Pages inactive:\n",
            "Pages inactive:  many.\n",
        ] {
            assert_eq!(vm_stat_inactive(bad), None, "{bad}");
        }
        assert!(live_available_bytes().unwrap() > 0);
    }
}
