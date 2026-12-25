//! The native timeline (cpp/tp/timeline.{h,cpp}, mlx-patches/0002-trace-hooks.patch): Metal's command-buffer
//! times are on the host clock, MLX's commit hook records every command buffer, the encode hooks record each
//! buffer's ops and waits under its id, and drops are visible. The op rows also show where `stream_enter` puts ops.

use cxx::UniquePtr;
use leo_mlx_sys::ops_ext;
use leo_mlx_sys::shim::{self, ArrayList, Dt, MlxArray};
use leo_mlx_sys::tp;

#[derive(Debug, Clone)]
struct Row {
    name: String,
    start_ns: u64,
    end_ns: u64,
    id: u64,
    bytes: u64,
    aux: u64,
    /// gpu_op_name's name string.
    op: Option<String>,
}

/// One line as timeline.cpp writes it: `{"name":"…","start_ns":…,"end_ns":…,"id":…,"bytes":…,"aux":…}`,
/// plus `"op":"…"` on gpu_op_name rows.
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
        op: line
            .contains("\"op\":")
            .then(|| field("op").trim_matches('"').to_string()),
    }
}

fn rows(path: &std::path::Path) -> Vec<Row> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(parse)
        .collect()
}

/// GPUStartTime/GPUEndTime and the host's mach-absolute-time stamps are one clock: a kernel that spins until the
/// host releases it starts before the host sees its start flag and ends after the host's release, and its
/// completed handler runs after its end. Without this no GPU span may be overlaid on host or transport events.
#[test]
fn metal_command_buffer_times_are_host_clock() {
    let _gpu = leo_lock::test_gpu::gpu_test_lock(0);
    leo_lock::test_gpu::init_context(shim::open_test_context);
    for _ in 0..5 {
        let p = tp::timeline_clock_probe(10_000.0).unwrap();
        assert!(
            p.started,
            "the spin kernel did not start within 10 s: {p:?}"
        );
        assert_eq!(p.status, 4, "command buffer did not complete: {p:?}");
        assert!(
            p.commit_ns <= p.gpu_start_ns,
            "GPU start before commit: {p:?}"
        );
        assert!(
            p.gpu_start_ns <= p.started_seen_ns,
            "GPU start after the host saw the kernel run: {p:?}"
        );
        assert!(
            p.release_ns < p.gpu_end_ns,
            "GPU end before the host released the kernel: {p:?}"
        );
        assert!(
            p.completed_ns >= p.gpu_end_ns,
            "completed handler before GPU end: {p:?}"
        );
        // The kernel saw the release within its own poll loop: the end follows the release closely.
        let lag = p.gpu_end_ns - p.release_ns;
        assert!(
            lag < 10_000_000,
            "GPU end {lag} ns after the release: {p:?}"
        );
        // The encoder's stage-boundary samples (gpu_compute_pass rows' source) bracket the same host stamps: the
        // pass started before the host saw the kernel run and ended after its release, inside the buffer's GPU span
        // within the rows' tolerance (cpp/tp/compute_pass.h kToleranceNs: one timer tick is seen either side).
        const TOL: u64 = 1_000;
        assert!(
            p.pass_start_ns != 0 && p.pass_end_ns != 0,
            "no stage-boundary samples: {p:?}"
        );
        assert!(
            p.gpu_start_ns <= p.pass_start_ns + TOL && p.pass_start_ns <= p.started_seen_ns,
            "pass start outside [GPU start, host saw the kernel run]: {p:?}"
        );
        assert!(
            p.release_ns < p.pass_end_ns && p.pass_end_ns <= p.gpu_end_ns + TOL,
            "pass end outside (host release, GPU end]: {p:?}"
        );
        eprintln!(
            "clock probe: commit->GPU start {} ns, GPU start->host saw {} ns, release->GPU end {} ns, \
             GPU end->handler {} ns, polls {}, pass start-GPU start {} ns, GPU end-pass end {} ns",
            p.gpu_start_ns - p.commit_ns,
            p.started_seen_ns - p.gpu_start_ns,
            lag,
            p.completed_ns - p.gpu_end_ns,
            p.polls,
            p.pass_start_ns as i64 - p.gpu_start_ns as i64,
            p.gpu_end_ns as i64 - p.pass_end_ns as i64
        );
    }
}

/// Every MLX command buffer gets a gpu_commit row and, with the same id, its GPU span and completion; a burst
/// faster than the writer overflows the thread's ring visibly, and the event limit stops the capture visibly.
#[test]
fn timeline_records_command_buffers_and_shows_drops() {
    let _gpu = leo_lock::test_gpu::gpu_test_lock(0);
    // The ranks' fence mode. MLX reads it at the first cross-stream fence; this test (holding the process's GPU
    // test turn) makes the first one.
    unsafe { std::env::set_var("MLX_METAL_FAST_SYNCH", "1") };
    leo_lock::test_gpu::init_context(shim::open_test_context);
    assert!(
        !tp::timeline_hooks_installed(),
        "a hook is installed with the timeline off"
    );
    let dir = std::env::temp_dir().join(format!("leo-timeline-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("native-timeline.jsonl");
    const MAX: u64 = 50_000;
    tp::timeline_start(file.to_str().unwrap(), MAX).unwrap();
    assert!(tp::timeline_enabled());
    assert!(tp::timeline_start(file.to_str().unwrap(), MAX).is_err());
    assert!(tp::timeline_hooks_installed());

    let t_a = tp::timeline_now_ns();
    let a = shim::array_from_bytes(&[1, 0, 0, 0, 2, 0, 0, 0], &[2], Dt::I32).unwrap();
    let b = shim::array_from_bytes(&[3, 0, 0, 0, 4, 0, 0, 0], &[2], Dt::I32).unwrap();
    let c = shim::add(&a, &b).unwrap();
    assert_eq!(shim::array_to_bytes(&c).unwrap(), [4, 0, 0, 0, 6, 0, 0, 0]);
    shim::synchronize().unwrap();
    // The completed handlers run on Metal's thread after the wait returned: give them a moment.
    std::thread::sleep(std::time::Duration::from_millis(100));
    tp::timeline_flush();

    let r = rows(&file);
    assert_eq!(r[0].name, "timeline_start");
    assert_eq!(r[0].bytes, MAX);
    let commits: Vec<&Row> = r
        .iter()
        .filter(|x| x.name == "gpu_commit" && x.aux > 0)
        .collect();
    assert!(!commits.is_empty(), "no gpu_commit row with ops: {r:?}");
    for cm in commits {
        let of = |name: &str| {
            r.iter()
                .find(|x| x.name == name && x.id == cm.id)
                .unwrap_or_else(|| panic!("no {name} for command buffer {}: {r:?}", cm.id))
        };
        let cb = of("gpu_command_buffer");
        let done = of("gpu_completed");
        of("metal_kernel_schedule");
        assert_eq!(cb.aux, 4, "status {cb:?}");
        assert!(t_a <= cm.start_ns && cm.start_ns <= cm.end_ns, "{cm:?}");
        assert!(
            cm.start_ns <= cb.start_ns,
            "GPU start before commit: {cm:?} {cb:?}"
        );
        assert!(cb.start_ns <= cb.end_ns, "{cb:?}");
        assert!(
            cb.end_ns <= done.start_ns,
            "handler before GPU end: {cb:?} {done:?}"
        );
    }
    let end = r.iter().rev().find(|x| x.name == "timeline_end").unwrap();
    assert_eq!(end.aux, 0, "drops without a burst: {end:?}");

    check_dispatches(&file);
    check_ops_and_waits(&file);
    check_engram(&dir, &file);
    check_stream_guard(&file);

    // A burst: the calling thread's ring fills long before the writer's next pass.
    tp::timeline_test_burst(2_000_000);
    std::thread::sleep(std::time::Duration::from_millis(200));
    tp::timeline_flush();
    let r = rows(&file);
    let end = r.iter().rev().find(|x| x.name == "timeline_end").unwrap();
    let overflow: u64 = r
        .iter()
        .filter(|x| x.name == "timeline_overflow")
        .map(|x| x.aux)
        .sum();
    assert!(overflow > 0, "the burst dropped nothing");
    assert_eq!(end.aux, overflow, "timeline_end counts every drop: {end:?}");
    let events = r
        .iter()
        .filter(|x| !x.name.starts_with("timeline_") && x.name != "gpu_op_name")
        .count() as u64;
    assert_eq!(events, MAX, "the event limit");
    assert_eq!(end.bytes, MAX);
    let limit: Vec<&Row> = r.iter().filter(|x| x.name == "timeline_limit").collect();
    assert!(!limit.is_empty(), "no timeline_limit row");
    assert!(limit.iter().all(|x| x.bytes == MAX));
    assert!(!tp::timeline_enabled(), "recording goes on past the limit");
    ops_ext::timeline_set_recording(true);
    assert!(!tp::timeline_enabled(), "toggle revived a capped capture");
    std::fs::remove_dir_all(&dir).unwrap();
}

fn check_dispatches(file: &std::path::Path) {
    let input = shim::array_from_bytes(&[7; 32], &[8], Dt::F32).unwrap();
    let kernel = shim::metal_kernel_new(
        "leo_dispatch_test",
        &vec!["a".into()],
        &vec!["b".into()],
        "uint i = thread_position_in_grid.x; b[i]=a[i];",
        "",
        true,
        false,
    )
    .unwrap();
    let run = |dep: bool, split: bool| {
        let mut outputs = shim::list_new();
        let mut x = shim::array_from_bytes(&[7; 32], &[8], Dt::F32).unwrap();
        for i in 0..3 {
            if split && i == 1 {
                x = ops_ext::encoder_split(&x).unwrap();
            }
            let mut args = shim::kernel_args_new();
            shim::add_input(args.pin_mut(), if dep { &x } else { &input });
            shim::add_output(args.pin_mut(), &[8], Dt::F32);
            shim::set_launch(args.pin_mut(), 8, 1, 1, 8, 1, 1);
            x = shim::list_get(&shim::metal_kernel_call(&kernel, &args).unwrap(), 0).unwrap();
            shim::list_push(outputs.pin_mut(), &x);
        }
        shim::eval(&outputs).unwrap();
        assert_eq!(shim::array_to_bytes(&x).unwrap(), [7; 32]);
    };
    ops_ext::timeline_set_recording(false);
    assert!(!tp::timeline_enabled());
    let off = tp::timeline_now_ns();
    run(true, false);
    tp::timeline_flush();
    assert!(
        !rows(file)
            .iter()
            .any(|r| r.start_ns >= off && r.name == "gpu_dispatch")
    );
    ops_ext::timeline_set_recording(true);
    // MLX tests strict >, so a limit of one cuts the three dispatches after the second.
    let start = tp::timeline_now_ns();
    ops_ext::set_buffer_limits(1, 0);
    run(true, false);
    ops_ext::set_buffer_limits(0, 0);
    tp::timeline_flush();
    let events = rows(file);
    let commits: Vec<_> = events
        .iter()
        .filter(|r| r.name == "gpu_commit" && r.start_ns >= start && r.aux > 0)
        .collect();
    assert_eq!(commits.iter().map(|r| r.aux).collect::<Vec<_>>(), [2, 1]);
    assert!(
        events
            .iter()
            .any(|r| r.name == "gpu_commit_reason" && r.id == commits[0].id && r.aux == 1)
    );
    // Distinct input + output of 2^20 elements cross the size limit, even for a one-dispatch eval.
    let big = shim::array_from_bytes(&vec![2; 1 << 20], &[1 << 20], Dt::U8).unwrap();
    let start = tp::timeline_now_ns();
    ops_ext::set_buffer_limits(0, 1);
    let result = shim::add(&big, &big).unwrap();
    let bytes = shim::array_to_bytes(&result).unwrap();
    ops_ext::set_buffer_limits(0, 0);
    assert_eq!(bytes, vec![4; 1 << 20]);
    tp::timeline_flush();
    assert!(
        rows(file)
            .iter()
            .any(|r| r.name == "gpu_commit_reason" && r.start_ns >= start && r.aux == 2)
    );
    for (dep, split, flags) in [
        (true, false, [0, 1, 1]),
        (false, false, [0, 0, 0]),
        (true, true, [0, 0, 1]),
    ] {
        let start = tp::timeline_now_ns();
        run(dep, split);
        ops_ext::timeline_phase("dispatch_test", start, tp::timeline_now_ns());
        tp::timeline_flush();
        let text = std::fs::read_to_string(file).unwrap();
        let events = rows(file);
        let of = |kind: &str| {
            events
                .iter()
                .filter(|r| r.start_ns >= start && r.name == kind)
                .collect::<Vec<_>>()
        };
        let ds = of("gpu_dispatch");
        assert_eq!(
            ds.iter().map(|r| r.aux).collect::<Vec<_>>(),
            flags,
            "{ds:?}"
        );
        assert_eq!(of("host_phase").len(), 1);
        assert_eq!(of("gpu_encoder_end").len(), if split { 2 } else { 1 });
        assert_eq!(of("gpu_encoder_wait").len(), usize::from(split));
        assert_eq!(of("gpu_commit").iter().filter(|r| r.aux > 0).count(), 1);
        let name = events
            .iter()
            .find(|r| {
                r.op.as_deref()
                    .is_some_and(|s| s.contains("leo_dispatch_test"))
            })
            .unwrap();
        for (i, d) in ds.iter().enumerate() {
            assert_eq!(d.id, ds[0].id);
            assert_eq!(d.bytes, if split && i > 0 { 2 } else { 1 });
            let line = text
                .lines()
                .find(|l| {
                    l.contains("\"name\":\"gpu_dispatch\"") && parse(l).start_ns == d.start_ns
                })
                .unwrap();
            assert!(
                line.ends_with(&format!(
                    "\"kernel\":{},\"grid\":[8,1,1],\"tg\":[8,1,1]}}",
                    name.id
                )),
                "{line}"
            );
        }
    }
}

/// A tiny mapped table exercises both hash advice and row advice on the MLX CPU worker. No step of the chain from the
/// token to the rows, alone or joined, is on the GPU stream: there it would wait for the CPU task before it.
fn check_engram(dir: &std::path::Path, file: &std::path::Path) {
    let gpu_steps = || {
        tp::timeline_flush();
        rows(file)
            .iter()
            .filter(|x| x.name == "gpu_op" || x.name == "gpu_fence_wait")
            .count()
    };
    let gpu_before = gpu_steps();
    let data = dir.join("engram.bin");
    std::fs::write(&data, [10, 11, 20, 21, 30, 31, 40, 41, 127, 127, 127, 127]).unwrap();
    let table = tp::engram_rows_new(data.to_str().unwrap(), 0, 4, 2, 8, 1, 0).unwrap();
    let mut tables = tp::engram_tables_new();
    tp::engram_tables_push(tables.pin_mut(), &table);
    let hash = tp::engram_hasher_new(&[0, 1], &[1, 1], &[4], &[0], 0, 1, 1, 1, &tables).unwrap();
    let token = shim::array_from_bytes(&bytes(&[1, 1]), &[1, 2], Dt::I32).unwrap();
    let hist = shim::array_from_bytes(&(-1i64).to_le_bytes(), &[1, 1], Dt::I64).unwrap();
    let ids = shim::list_get(&tp::engram_hasher_call(&hash, &token, &hist).unwrap(), 1).unwrap();
    let weights = shim::list_get(&tp::engram_rows_call(&table, &ids).unwrap(), 0).unwrap();
    assert_eq!(shim::array_to_bytes(&weights).unwrap(), [20, 21, 10, 11]);
    assert_eq!(gpu_steps(), gpu_before);

    let r = rows(file);
    let row = |name| {
        r.iter()
            .find(|x| x.name == name)
            .unwrap_or_else(|| panic!("missing {name}"))
    };
    let math = row("engram_hash_math");
    let hash = row("engram_hash");
    let gather = row("engram_rows");
    let copy = row("engram_rows_copy");
    assert_eq!((hash.id, hash.bytes), (2, 2));
    assert_eq!((copy.id, copy.bytes), (2, 6));
    assert_eq!(math.start_ns, hash.start_ns);
    assert!(hash.end_ns <= gather.start_ns);
    assert!(copy.end_ns <= gather.end_ns);
    // The op queued on the CPU stream from its enqueue to its task's start; it carries no staged job.
    let queue = row("engram_rows_queue");
    assert_eq!((queue.id, queue.bytes, queue.aux), (2, 0, 0));
    assert!(queue.start_ns <= queue.end_ns && queue.end_ns == gather.start_ns);
    for (advice_name, pages_name, begin, end) in [
        (
            "engram_hash_advice",
            "engram_hash_pages",
            math.end_ns,
            hash.end_ns,
        ),
        (
            "engram_rows_advice",
            "engram_rows_pages",
            gather.start_ns,
            copy.start_ns,
        ),
    ] {
        let mut parts: Vec<_> = r.iter().filter(|x| x.name == advice_name).collect();
        parts.sort_by_key(|x| x.id);
        assert_eq!(parts.iter().map(|x| x.id).collect::<Vec<_>>(), [0, 1]);
        for advice in parts {
            assert!(begin <= advice.start_ns && advice.end_ns <= end);
            assert_eq!(advice.bytes, 2);
            let pages = r
                .iter()
                .find(|x| {
                    x.name == pages_name
                        && x.start_ns == advice.start_ns
                        && x.end_ns == advice.end_ns
                })
                .unwrap();
            assert_eq!((pages.id, pages.bytes), (2, 2));
            assert!(pages.aux <= pages.bytes);
        }
    }
    let twice = tp::engram_rows_call_joined(&table, &list(&[&ids, &ids])).unwrap();
    let weights = shim::list_get(&twice, 0).unwrap();
    assert_eq!(
        shim::array_to_bytes(&weights).unwrap(),
        [20, 21, 10, 11, 20, 21, 10, 11]
    );
    assert_eq!(gpu_steps(), gpu_before);
}

/// Builds and evaluates one Multiply on the current default stream; whether it ran on the GPU (a gpu_op row).
fn multiply_ran_on_gpu(file: &std::path::Path) -> bool {
    let encoded = || {
        tp::timeline_flush();
        let r = rows(file);
        let name = r
            .iter()
            .find(|x| x.name == "gpu_op_name" && x.op.as_deref() == Some("Multiply"))
            .expect("an earlier GPU Multiply");
        r.iter()
            .filter(|x| x.name == "gpu_op" && x.aux == name.id)
            .count()
    };
    let before = encoded();
    let a = i32s(&[2, 3]);
    let y = shim::multiply(&a, &a).unwrap();
    assert_eq!(shim::array_to_bytes(&y).unwrap(), bytes(&[4, 9]));
    let ran = encoded() - before;
    assert!(ran <= 1, "one Multiply encoded {ran} times");
    ran == 1
}

/// The device `stream_enter` switches is the process's: ops another thread builds meanwhile follow it. Dropping the
/// guard restores the GPU, also when a panic unwinds through it.
fn check_stream_guard(file: &std::path::Path) {
    assert!(multiply_ran_on_gpu(file), "the default device");

    let mut inside = None;
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _cpu = ops_ext::stream_enter(false).unwrap();
        inside = Some(multiply_ran_on_gpu(file));
        panic!("inside the guard");
    }));
    assert!(unwound.is_err());
    assert_eq!(inside, Some(false), "under the CPU guard");
    assert!(multiply_ran_on_gpu(file), "after the unwinding");

    let (entered_tx, entered) = std::sync::mpsc::channel();
    let (release, released) = std::sync::mpsc::channel::<()>();
    let other = std::thread::spawn(move || {
        let _cpu = ops_ext::stream_enter(false).unwrap();
        entered_tx.send(()).unwrap();
        released.recv().unwrap();
    });
    entered.recv().unwrap();
    let meanwhile = multiply_ran_on_gpu(file);
    release.send(()).unwrap();
    other.join().unwrap();
    assert!(!meanwhile, "another thread's CPU guard");
    assert!(multiply_ran_on_gpu(file), "after the other thread's guard");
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

/// With the fast fences the ranks use: a GPU slice + concatenate that a CPU-stream op consumes lists both ops on
/// one command buffer with the fence update the CPU task waits for; a GPU op that consumes a CPU-stream output
/// sits behind a fence wait on the value the CPU stream set, in the same buffer, after an encoder wait on it.
fn check_ops_and_waits(file: &std::path::Path) {
    let a = i32s(&[1, 2, 3, 4]);
    let b = i32s(&[5, 6]);
    let s = shim::slice(&a, &[1], &[3], &[1]).unwrap();
    let c = shim::concatenate(&list(&[&s, &b]), 0).unwrap();
    let d = {
        let _cpu = ops_ext::stream_enter(false).unwrap();
        shim::add(&c, &c).unwrap()
    };
    shim::eval(&list(&[&d])).unwrap();
    assert_eq!(shim::array_to_bytes(&d).unwrap(), bytes(&[4, 6, 10, 12]));

    let e = {
        let _cpu = ops_ext::stream_enter(false).unwrap();
        shim::add(&a, &a).unwrap()
    };
    let f = shim::multiply(&e, &a).unwrap();
    shim::eval(&list(&[&f])).unwrap();
    assert_eq!(shim::array_to_bytes(&f).unwrap(), bytes(&[2, 8, 18, 32]));
    shim::synchronize().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(100));
    tp::timeline_flush();

    let r = rows(file);
    let names: std::collections::HashMap<u64, &str> = r
        .iter()
        .filter(|x| x.name == "gpu_op_name")
        .map(|x| (x.id, x.op.as_deref().unwrap()))
        .collect();
    assert_eq!(
        names.len(),
        r.iter().filter(|x| x.name == "gpu_op_name").count(),
        "a name id written twice"
    );
    let last = |name: &str| -> &Row {
        r.iter()
            .rev()
            .find(|x| x.name == "gpu_op" && names.get(&x.aux) == Some(&name))
            .unwrap_or_else(|| panic!("no gpu_op {name}: {r:?}"))
    };
    let one = |name: &str, pred: &dyn Fn(&Row) -> bool| -> &Row {
        let v: Vec<&Row> = r.iter().filter(|x| x.name == name && pred(x)).collect();
        assert_eq!(v.len(), 1, "{name}: {v:?}");
        v[0]
    };
    let committed = |id: u64| {
        assert!(
            r.iter().any(|x| x.name == "gpu_commit" && x.id == id),
            "no gpu_commit for {id}"
        )
    };

    // GPU -> CPU: Slice and Concatenate in one buffer, then the fence update the CPU-stream task waited for.
    let slice = last("Slice");
    let concat = last("Concatenate");
    assert_eq!(slice.id, concat.id, "{slice:?} {concat:?}");
    assert!(slice.start_ns <= slice.end_ns && slice.end_ns <= concat.start_ns);
    assert!(
        concat.bytes >= 1,
        "Concatenate encoded no dispatch: {concat:?}"
    );
    committed(concat.id);
    let update = one("gpu_fence_update", &|x| x.id == concat.id);
    assert!(update.start_ns >= concat.end_ns);
    // One CPU-stream wait per use of the input (Add reads it twice).
    let waited: Vec<&Row> = r
        .iter()
        .filter(|x| x.name == "cpu_fence_wait" && x.id == update.aux && x.bytes == update.bytes)
        .collect();
    assert_eq!(waited.len(), 2, "{update:?} {r:?}");
    assert!(waited.iter().all(|x| x.start_ns <= x.end_ns));

    // CPU -> GPU: the CPU stream set the value that the fence wait kernel ahead of Multiply waits for.
    let mul = last("Multiply");
    committed(mul.id);
    let wait = one("gpu_fence_wait", &|x| x.id == mul.id);
    assert!(wait.start_ns <= mul.start_ns, "{wait:?} {mul:?}");
    one("cpu_fence_set", &|x| {
        x.id == wait.aux && x.bytes == wait.bytes
    });
    // Multiply's encoder waits for the fence wait's encoder (its input was registered there), in the same buffer.
    assert!(
        r.iter().any(|x| x.name == "gpu_encoder_wait"
            && x.id == mul.id
            && x.bytes == mul.id
            && x.aux == 0
            && x.start_ns >= mul.end_ns),
        "no encoder wait of Multiply on its fence wait: {r:?}"
    );
    assert!(
        r.iter()
            .any(|x| x.name == "gpu_encoder_end" && x.id == mul.id && x.start_ns >= mul.end_ns),
        "no encoder end after Multiply in {}",
        mul.id
    );
}
