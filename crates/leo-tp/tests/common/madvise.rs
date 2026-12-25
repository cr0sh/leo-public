//! The page advice of a test binary's own code: this file defines the C symbol `madvise`, and the linker binds every
//! use of it in the executable, the statically linked C++ included, to this one instead of the system library's. It
//! records each `MADV_WILLNEED` call, can refuse it, and passes everything else on.
//!
//! For a test binary of its own: it holds for the whole process.

use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

type Madvise = unsafe extern "C" fn(*mut c_void, usize, c_int) -> c_int;

static CALLS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static REFUSE: AtomicBool = AtomicBool::new(false);

/// The (address, length) of every `MADV_WILLNEED` call since the last [`take`], in order.
pub fn take() -> Vec<(usize, usize)> {
    std::mem::take(&mut CALLS.lock().unwrap())
}

/// Whether every further `MADV_WILLNEED` call fails with -1 without reaching the system.
pub fn refuse(on: bool) {
    REFUSE.store(on, Ordering::SeqCst);
}

fn system() -> Madvise {
    static SYSTEM: OnceLock<Madvise> = OnceLock::new();
    *SYSTEM.get_or_init(|| {
        // SAFETY: the next definition of `madvise` after this executable's is the system library's.
        unsafe {
            let f = libc::dlsym(libc::RTLD_NEXT, c"madvise".as_ptr());
            assert!(!f.is_null(), "no system madvise");
            std::mem::transmute::<*mut c_void, Madvise>(f)
        }
    })
}

/// # Safety
/// As the system's `madvise`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int {
    if advice == libc::MADV_WILLNEED {
        CALLS.lock().unwrap().push((addr as usize, len));
        if REFUSE.load(Ordering::SeqCst) {
            return -1;
        }
    }
    // SAFETY: the caller's arguments, unchanged.
    unsafe { system()(addr, len, advice) }
}
