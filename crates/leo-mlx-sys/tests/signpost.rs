//! Pairing without an Instruments session, including the Metal callback with no native JSONL timeline.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use leo_mlx_sys::shim::{self, Dt};
use leo_mlx_sys::tp;

#[test]
fn signpost_opt_in_pairs_across_threads_and_metal() {
    assert!(!tp::signpost_enabled());
    assert!(!tp::timeline_hooks_installed());
    assert_eq!(tp::signpost_begin("serve_request", 1, 1, 2), 0);
    tp::signpost_end(0, 1, 2);
    tp::signpost_event("serve_spec_model_verify", 2, 0, 2, 3);
    let off = tp::signpost_stats();
    assert_eq!((off.begins, off.ends, off.active), (0, 0, 0));

    tp::signpost_start(0);
    assert!(tp::signpost_enabled());
    assert!(tp::timeline_hooks_installed());
    assert!(!tp::timeline_enabled());
    assert_eq!(tp::signpost_begin("not_a_phase", 0, 0, 0), 0);
    let tokens: Vec<Vec<u64>> = std::thread::scope(|scope| {
        (0..8)
            .map(|thread| {
                scope.spawn(move || {
                    (0..128)
                        .map(|i| tp::signpost_begin("serve_prefill_slice", 42, thread * 128 + i, 1))
                        .collect::<Vec<_>>()
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|join| join.join().unwrap())
            .collect()
    });
    let ids = tokens.iter().flatten().copied().collect::<HashSet<_>>();
    let n = 8 * 128;
    assert_eq!(ids.len(), n);
    assert!(!ids.contains(&0));
    assert_eq!(tp::signpost_stats().active, n as u64);
    std::thread::scope(|scope| {
        for row in tokens {
            scope.spawn(move || {
                for token in row {
                    tp::signpost_end(token, 0, 1);
                    tp::signpost_end(token, 0, 1); // Never end a token twice.
                }
            });
        }
    });
    let paired = tp::signpost_stats();
    assert_eq!((paired.begins, paired.ends), (n as u64, n as u64));
    assert_eq!((paired.active, paired.truncated), (0, 0));

    // leo-mlx-sys cannot depend on leo-mlx (which links it); this is the same GPU test lock.
    let _gpu = leo_lock::test_gpu::gpu_test_lock(0);
    leo_lock::test_gpu::init_context(shim::open_test_context);
    let a = shim::array_from_bytes(&[1, 0, 0, 0], &[1], Dt::I32).unwrap();
    let b = shim::add(&a, &a).unwrap();
    assert_eq!(shim::array_to_bytes(&b).unwrap(), [2, 0, 0, 0]);
    shim::synchronize().unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let stats = tp::signpost_stats();
        if stats.gpu_begins != 0 && stats.gpu_begins == stats.gpu_ends {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "Metal intervals unpaired: {stats:?}"
        );
        std::thread::sleep(Duration::from_millis(1));
    }

    let pending = tp::signpost_begin("serve_request", 44, 53, 9);
    tp::signpost_stop();
    tp::signpost_end(pending, 53, 2); // A late callback must not end a drained span twice.
    assert!(!tp::signpost_enabled());
    let stopped = tp::signpost_stats();
    assert_eq!(stopped.begins, stopped.ends);
    assert_eq!((stopped.active, stopped.truncated), (0, 1));
}
