//! Compute-pass timestamps in the native timeline (cpp/tp/compute_pass.{h,cpp}, the pass hook of
//! mlx-patches/0002-trace-hooks.patch): every compute encoder of an MLX command buffer gets a gpu_compute_pass row
//! inside that buffer's GPU span, numbered like its gpu_encoder_end rows; a full slot pool drops encoders visibly
//! without making the capture incomplete, and its slots come back. Its own process: the timeline starts once.

use cxx::UniquePtr;
use leo_mlx_sys::ops_ext;
use leo_mlx_sys::shim::{self, ArrayList, Dt, MlxArray};
use leo_mlx_sys::tp;
use std::collections::HashMap;

/// The rows' containment tolerance (cpp/tp/compute_pass.h kToleranceNs).
const TOL: u64 = 1_000;
/// Sample pairs: few, so a burst of command buffers runs out.
const PAIRS: u32 = 8;

#[derive(Debug, Clone)]
struct Row {
    name: String,
    start_ns: u64,
    end_ns: u64,
    id: u64,
    bytes: u64,
    aux: u64,
}

/// One line as timeline.cpp writes it (gpu_op_name's extra "op" field is not needed here).
fn parse(line: &str) -> Row {
    let field = |key: &str| -> &str {
        let at = line
            .find(&format!("\"{key}\":"))
            .unwrap_or_else(|| panic!("{key} missing in {line}"));
        let rest = &line[at + key.len() + 3..];
        let end = rest.find([',', '}']).unwrap();
        &rest[..end]
    };
    let num = |key: &str| field(key).parse::<u64>().unwrap();
    Row {
        name: field("name").trim_matches('"').to_string(),
        start_ns: num("start_ns"),
        end_ns: num("end_ns"),
        id: num("id"),
        bytes: num("bytes"),
        aux: num("aux"),
    }
}

fn rows(path: &std::path::Path) -> Vec<Row> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(parse)
        .collect()
}

fn bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i32s(v: &[i32]) -> UniquePtr<MlxArray> {
    shim::array_from_bytes(&bytes(v), &[v.len() as i32], Dt::I32).unwrap()
}

fn list(arrays: &[&MlxArray]) -> UniquePtr<ArrayList> {
    let mut l = shim::list_new();
    for a in arrays {
        shim::list_push(l.pin_mut(), a);
    }
    l
}

/// Small GPU work whose buffers have more than one encoder: the fast-fence handoffs between the GPU and the CPU
/// stream (as tests/timeline.rs) end an encoder for each fence update and start one after each fence wait.
fn small_ops() {
    let a = i32s(&[1, 2, 3, 4]);
    let b = i32s(&[5, 6]);
    let s = shim::slice(&a, &[1], &[3], &[1]).unwrap();
    let c = shim::concatenate(&list(&[&s, &b]), 0).unwrap();
    let d = {
        let _cpu = ops_ext::stream_enter(false).unwrap();
        shim::add(&c, &c).unwrap()
    };
    let e = shim::multiply(&d, &a).unwrap();
    let f = shim::add(&e, &e).unwrap();
    shim::eval(&list(&[&f])).unwrap();
    assert_eq!(shim::array_to_bytes(&f).unwrap(), bytes(&[8, 24, 60, 96]));
    shim::synchronize().unwrap();
    // The completed handlers run on Metal's thread after the wait returned: give them a moment.
    std::thread::sleep(std::time::Duration::from_millis(100));
    tp::timeline_flush();
}

/// Every gpu_compute_pass row at or after `since` lies in its buffer's GPU span, and the buffer was committed.
/// Returns the passes per command buffer.
fn check_passes(r: &[Row], since: u64) -> HashMap<u64, Vec<&Row>> {
    let mut by_id: HashMap<u64, Vec<&Row>> = HashMap::new();
    for p in r
        .iter()
        .filter(|x| x.name == "gpu_compute_pass" && x.start_ns >= since)
    {
        assert!(
            r.iter().any(|x| x.name == "gpu_commit" && x.id == p.id),
            "no gpu_commit for {p:?}"
        );
        let cb = r
            .iter()
            .find(|x| x.name == "gpu_command_buffer" && x.id == p.id)
            .unwrap_or_else(|| panic!("no gpu_command_buffer for {p:?}"));
        assert_eq!(cb.aux, 4, "{cb:?}");
        assert_eq!(p.aux, 4, "{p:?}");
        assert!(
            cb.start_ns <= p.start_ns + TOL
                && p.start_ns <= p.end_ns
                && p.end_ns <= cb.end_ns + TOL,
            "pass outside its command buffer: {p:?} {cb:?}"
        );
        by_id.entry(p.id).or_default().push(p);
    }
    by_id
}

fn last<'a>(r: &'a [Row], name: &str) -> &'a Row {
    r.iter()
        .rev()
        .find(|x| x.name == name)
        .unwrap_or_else(|| panic!("no {name}"))
}

/// Encoders that MLX orders only by a fence, in one command buffer and across two, never overlap in the
/// gpu_compute_pass rows: an encoder's start stamp is taken after its fence wait. Without this no encoder interval may
/// be read as its own work. Order only; every encoder is long enough that a stamp taken too early would show.
fn check_fence_order(file: &std::path::Path) {
    const THREADS: u32 = 1 << 18;
    const SPINS: [i32; 6] = [4_000, 1_000, 8_000, 1_000, 2_000, 4_000];
    let kernel = shim::metal_kernel_new(
        "leo_fence_order_test",
        &vec!["a".into(), "spins".into()],
        &vec!["b".into()],
        "uint i = thread_position_in_grid.x; uint x = a[i];
         for (int n = 0; n < spins[0]; n++) x = x * 1664525u + (x >> 13) + 1013904223u;
         b[i] = x;",
        "",
        true,
        false,
    )
    .unwrap();
    let since = tp::timeline_now_ns();
    let mut x = shim::zeros(&[THREADS as i32], Dt::U32).unwrap();
    for (i, spins) in SPINS.into_iter().enumerate() {
        x = ops_ext::encoder_split(&x).unwrap();
        let mut args = shim::kernel_args_new();
        shim::add_input(args.pin_mut(), &x);
        shim::add_input(args.pin_mut(), &i32s(&[spins]));
        shim::add_output(args.pin_mut(), &[THREADS as i32], Dt::U32);
        shim::set_launch(args.pin_mut(), THREADS as i32, 1, 1, 256, 1, 1);
        x = shim::list_get(&shim::metal_kernel_call(&kernel, &args).unwrap(), 0).unwrap();
        // The second half is a buffer of its own, committed while the first one runs.
        if i + 1 == SPINS.len() / 2 {
            shim::async_eval(&list(&[&x])).unwrap();
        }
    }
    shim::eval(&list(&[&x])).unwrap();
    shim::synchronize().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(100));
    tp::timeline_flush();
    let r = rows(file);
    let mut passes: Vec<&Row> = check_passes(&r, since).into_values().flatten().collect();
    passes.sort_by_key(|p| (p.id, p.bytes));
    let passes: Vec<&Row> = passes
        .into_iter()
        .filter(|p| p.end_ns - p.start_ns > 20 * TOL)
        .collect();
    assert_eq!(passes.len(), SPINS.len(), "{passes:?}");
    assert_ne!(passes[0].id, passes[SPINS.len() - 1].id, "one buffer");
    for w in passes.windows(2) {
        assert!(
            w[0].end_ns <= w[1].start_ns + TOL / 10,
            "fence-ordered encoders overlap: {w:?}"
        );
    }
}

#[test]
fn compute_passes_are_timed_inside_their_command_buffers() {
    let _gpu = leo_lock::test_gpu::gpu_test_lock(4 << 30);
    // The ranks' fence mode, as tests/timeline.rs.
    unsafe { std::env::set_var("MLX_METAL_FAST_SYNCH", "1") };
    leo_lock::test_gpu::init_context(shim::open_test_context);
    assert!(
        tp::timeline_passes_start(0).is_err(),
        "passes without a timeline"
    );
    let dir = std::env::temp_dir().join(format!("leo-timeline-passes-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("native-timeline.jsonl");
    tp::timeline_start(file.to_str().unwrap(), 0).unwrap();
    tp::timeline_passes_start(PAIRS).unwrap();
    assert!(tp::timeline_passes_start(PAIRS).is_err(), "started twice");
    assert!(tp::timeline_hooks_installed());

    // 1. Small buffers with several encoders: every encoder timed, numbered like its gpu_encoder_end rows.
    small_ops();
    let r = rows(&file);
    let start: Vec<&Row> = r
        .iter()
        .filter(|x| x.name == "timeline_pass_start")
        .collect();
    assert_eq!(start.len(), 1, "{start:?}");
    assert_eq!(
        (start[0].id, start[0].bytes, start[0].aux),
        (1, PAIRS as u64, 0)
    );
    let clocks: Vec<&Row> = r
        .iter()
        .filter(|x| x.name == "timeline_pass_clock")
        .collect();
    assert!(clocks.len() >= 2, "{clocks:?}");
    for c in &clocks {
        // On this hardware the GPU timestamp is the host clock in ns (compute_pass.h).
        assert_eq!(c.start_ns, c.id, "{c:?}");
    }
    let passes = check_passes(&r, 0);
    assert!(!passes.is_empty(), "no gpu_compute_pass rows");
    assert!(
        passes.values().any(|v| v.len() > 1),
        "no buffer with several encoders: {passes:?}"
    );
    for (id, v) in &passes {
        let mut ord: Vec<u64> = v.iter().map(|x| x.bytes).collect();
        ord.sort();
        let ends = r
            .iter()
            .filter(|x| x.name == "gpu_encoder_end" && x.id == *id)
            .count() as u64;
        assert_eq!(ord, (1..=ends).collect::<Vec<_>>(), "buffer {id}");
    }
    // Every encoder of every buffer that ran ops is in.
    let ends = r.iter().filter(|x| x.name == "gpu_encoder_end").count();
    assert_eq!(passes.values().map(Vec::len).sum::<usize>(), ends);
    let end = last(&r, "timeline_pass_end");
    assert_eq!(
        (end.id as usize, end.bytes, end.aux),
        (ends, 0, 0),
        "{end:?}"
    );

    // 2. A burst of command buffers: each async_eval commits one (one encoder), queued far faster than the GPU runs
    // its Adds, so more encoders are in flight than there are sample pairs.
    const N: usize = 1 << 20;
    const EVALS: usize = 40;
    const ADDS: usize = 20;
    let ones: Vec<u8> = (0..N).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    let y = shim::array_from_bytes(&ones, &[N as i32], Dt::F32).unwrap();
    let mut x = shim::array_from_bytes(&ones, &[N as i32], Dt::F32).unwrap();
    let t_burst = tp::timeline_now_ns();
    for _ in 0..EVALS {
        for _ in 0..ADDS {
            x = shim::add(&x, &y).unwrap();
        }
        shim::async_eval(&list(&[&x])).unwrap();
    }
    shim::eval(&list(&[&x])).unwrap();
    const OPS: usize = EVALS * ADDS;
    let out = shim::array_to_bytes(&x).unwrap();
    let want = (1 + OPS) as f32;
    assert!(
        out.chunks(4)
            .all(|c| f32::from_le_bytes(c.try_into().unwrap()) == want),
        "the burst's result changed"
    );
    shim::synchronize().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(100));
    tp::timeline_flush();
    let r = rows(&file);
    let dropped: u64 = r
        .iter()
        .filter(|x| x.name == "timeline_pass_drop")
        .map(|x| x.aux)
        .sum();
    assert!(dropped > 0, "the burst dropped no encoder");
    assert!(
        r.iter()
            .filter(|x| x.name == "timeline_pass_drop")
            .all(|x| x.bytes == PAIRS as u64 && x.start_ns <= x.end_ns)
    );
    let burst = check_passes(&r, t_burst);
    eprintln!(
        "burst: {} buffers sampled, {} passes, {dropped} encoders dropped",
        burst.len(),
        burst.values().map(Vec::len).sum::<usize>()
    );
    assert!(!burst.is_empty(), "no pass of the burst was sampled");
    let end = last(&r, "timeline_pass_end");
    assert_eq!(end.bytes, dropped, "{end:?}");
    assert_eq!(end.aux, 0, "invalid passes: {end:?}");
    let tl_end = last(&r, "timeline_end");
    assert_eq!(
        tl_end.aux, 0,
        "pass drops are not timeline drops: {tl_end:?}"
    );

    // 3. The slots came back: new work is sampled again, every encoder.
    let t_after = tp::timeline_now_ns();
    small_ops();
    let r = rows(&file);
    let after = check_passes(&r, t_after);
    let ends = r
        .iter()
        .filter(|x| x.name == "gpu_encoder_end" && x.start_ns >= t_after)
        .count();
    assert!(ends > 0);
    assert_eq!(after.values().map(Vec::len).sum::<usize>(), ends);
    assert_eq!(last(&r, "timeline_pass_end").bytes, dropped, "new drops");

    // 4. Fence-ordered encoders do not overlap.
    check_fence_order(&file);
    std::fs::remove_dir_all(&dir).unwrap();
}
