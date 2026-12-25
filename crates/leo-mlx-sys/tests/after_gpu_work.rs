//! `after_gpu_work` (cpp/ops_ext.cc): the operation starts on the GPU when all the work encoded before it has ended, by
//! the encoders' own timestamps, and runs once. Values, the host and the work upstream of it are unaffected. Its own
//! process: the timeline starts once.

use cxx::UniquePtr;
use leo_mlx_sys::shim::{self, ArrayList, Dt, MetalKernel, MlxArray};
use leo_mlx_sys::{ops_ext, tp};
use std::collections::HashMap;
use std::path::Path;

fn list(arrays: &[&MlxArray]) -> UniquePtr<ArrayList> {
    let mut l = shim::list_new();
    for a in arrays {
        shim::list_push(l.pin_mut(), a);
    }
    l
}

fn u32s(v: &[u32]) -> UniquePtr<MlxArray> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    shim::array_from_bytes(&bytes, &[v.len() as i32], Dt::U32).unwrap()
}

fn values(a: &MlxArray) -> Vec<u32> {
    let bytes = shim::array_to_bytes(a).unwrap();
    let words = bytes.chunks(4).map(|c| c.try_into().unwrap());
    words.map(u32::from_le_bytes).collect()
}

const THREADS: i32 = 1024;

/// A kernel over `THREADS` elements of u32 inputs a, b, ..., out of place; the outputs `out` and, of some, `also`.
struct Kernel(UniquePtr<MetalKernel>, usize);

impl Kernel {
    fn new(name: &str, inputs: &[&str], source: &str) -> Self {
        let source = format!("uint i = thread_position_in_grid.x; {source}");
        let strings = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let n = 1 + usize::from(source.contains("also["));
        let (inputs, outputs) = (strings(inputs), strings(&["out", "also"][..n]));
        let kernel =
            shim::metal_kernel_new(name, &inputs, &outputs, &source, "", true, false).unwrap();
        Self(kernel, n)
    }

    fn outputs(&self, inputs: &[&MlxArray]) -> Vec<UniquePtr<MlxArray>> {
        let mut args = shim::kernel_args_new();
        for a in inputs {
            shim::add_input(args.pin_mut(), a);
        }
        for _ in 0..self.1 {
            shim::add_output(args.pin_mut(), &[THREADS], Dt::U32);
        }
        shim::set_launch(args.pin_mut(), THREADS, 1, 1, 256, 1, 1);
        let out = shim::metal_kernel_call(&self.0, &args).unwrap();
        (0..self.1)
            .map(|i| shim::list_get(&out, i).unwrap())
            .collect()
    }

    fn call(&self, inputs: &[&MlxArray]) -> UniquePtr<MlxArray> {
        self.outputs(inputs).swap_remove(0)
    }
}

fn field(line: &str, key: &str) -> u64 {
    let rest = line.split_once(&format!("\"{key}\":")).unwrap().1;
    rest[..rest.find([',', '}']).unwrap()].parse().unwrap()
}

/// Where a kernel ran: its command buffer, and its encoder's start and end on the GPU, on the host's clock.
#[derive(Debug)]
struct Ran {
    buffer: u64,
    start: u64,
    end: u64,
}

/// The kernels dispatched since `since`, by a part of their names; each of `names` ran once.
fn ran<const N: usize>(file: &Path, since: u64, names: [&str; N]) -> [Ran; N] {
    shim::synchronize().unwrap();
    // The completed handlers run on Metal's thread after the wait returned: give them a moment.
    std::thread::sleep(std::time::Duration::from_millis(100));
    tp::timeline_flush();
    let text = std::fs::read_to_string(file).unwrap();
    let rows = |kind: &str| {
        let kind = format!("{{\"name\":\"{kind}\"");
        text.lines()
            .filter(move |l| l.starts_with(&kind))
            .collect::<Vec<_>>()
    };
    let kernels: HashMap<u64, &str> = rows("gpu_op_name")
        .into_iter()
        .map(|l| (field(l, "id"), l.split_once("\"op\":\"").unwrap().1))
        .collect();
    let (dispatches, passes) = (rows("gpu_dispatch"), rows("gpu_compute_pass"));
    names.map(|name| {
        let mine: Vec<_> = dispatches
            .iter()
            .filter(|l| field(l, "start_ns") >= since)
            .filter(|l| kernels[&field(l, "kernel")].contains(name))
            .collect();
        assert_eq!(mine.len(), 1, "{name}: {mine:?}");
        let encoder = |l: &str| (field(l, "id"), field(l, "bytes"));
        let pass = passes.iter().find(|p| encoder(p) == encoder(mine[0]));
        let pass = pass.unwrap_or_else(|| panic!("{name}: its encoder has no timestamps"));
        Ran {
            buffer: field(pass, "id"),
            start: field(pass, "start_ns"),
            end: field(pass, "end_ns"),
        }
    })
}

#[test]
fn the_operation_starts_after_the_work_before() {
    let _gpu = leo_lock::test_gpu::gpu_test_lock(4 << 30);
    // The ranks' fence mode, as tests/timeline.rs.
    unsafe { std::env::set_var("MLX_METAL_FAST_SYNCH", "1") };
    leo_lock::test_gpu::init_context(shim::open_test_context);
    let dir = std::env::temp_dir().join(format!("leo-after-gpu-work-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("native-timeline.jsonl");
    tp::timeline_start(file.to_str().unwrap(), 0).unwrap();
    tp::timeline_passes_start(0).unwrap();

    // Tens of milliseconds on a few threadgroups, which leave most of the GPU free.
    let long = Kernel::new(
        "leo_after_long",
        &["a"],
        "uint x = i + a[0];
         for (int n = 0; n < 4000000; n++) x = x * 1664525u + (x >> 13) + 1013904223u;
         out[i] = x;",
    );
    let up = Kernel::new("leo_after_up", &["a"], "out[i] = a[i] + 1;");
    let waiter = Kernel::new("leo_after_waiter", &["a", "b"], "out[i] = a[i] + b[i];");
    let pair = Kernel::new(
        "leo_after_pair",
        &["a", "b"],
        "out[i] = a[i] + b[i]; also[i] = a[i] + b[i] + 1;",
    );
    let reader = Kernel::new("leo_after_reader", &["a"], "out[i] = 2 * a[i];");
    let two = u32s(&[2; THREADS as usize]);
    let on_cpu = |x: &MlxArray| {
        let _cpu = ops_ext::stream_enter(false).unwrap();
        shim::add(x, x).unwrap()
    };

    // As two chunks of a prefill: `long` is the other chunk's half; the next half is `up` of a sum from the CPU stream,
    // then `waiter` (or `pair`, of two outputs) and `reader` of its output `read`. `wait`: the output that is marked.
    // `cut`: the command buffer ends after its second dispatch, which is the waiter.
    let half = |two_outputs: bool, wait: Option<usize>, cut: bool, read: usize| {
        let sum = on_cpu(&two);
        shim::async_eval(&list(&[&sum])).unwrap();
        let since = tp::timeline_now_ns();
        let other = long.call(&[&two]);
        shim::async_eval(&list(&[&other])).unwrap();
        let kernel = if two_outputs { &pair } else { &waiter };
        let xs = kernel.outputs(&[&up.call(&[&sum]), &two]);
        let outputs = list(&[&reader.call(&[&xs[read]]), &xs[read]]);
        if let Some(i) = wait {
            // Also for the handles taken before, so that the operation runs once.
            ops_ext::after_gpu_work(&xs[i]).unwrap();
        }
        ops_ext::set_buffer_limits(i32::from(cut), 0);
        shim::async_eval(&outputs).unwrap();
        ops_ext::set_buffer_limits(0, 0);
        let submitted = tp::timeline_now_ns();
        for (i, x) in (0u32..).zip(&xs) {
            assert_eq!(values(x), [4 + 1 + 2 + i; THREADS as usize]);
        }
        let out = shim::list_get(&outputs, 0).unwrap();
        let x = 4 + 1 + 2 + read as u32;
        assert_eq!(values(&out), [2 * x; THREADS as usize]);
        let names = [
            "leo_after_long",
            "leo_after_up",
            ["leo_after_waiter", "leo_after_pair"][usize::from(two_outputs)],
            "leo_after_reader",
        ];
        (submitted, ran(&file, since, names))
    };
    // compiles the kernels
    half(false, Some(0), false, 0);
    half(true, Some(0), false, 0);
    for (two_outputs, wait, cut, read) in [
        (false, None, false, 0),
        (false, Some(0), false, 0),
        (false, Some(0), true, 0),
        (true, None, false, 1),
        // whichever output is marked, and whichever the evaluation starts from
        (true, Some(0), false, 0),
        (true, Some(0), false, 1),
        (true, Some(1), true, 0),
    ] {
        let waits = wait.is_some();
        let (submitted, [other, up, waiter, reader]) = half(two_outputs, wait, cut, read);
        let from_end = |t: u64| (t as f64 - other.end as f64) / 1e6;
        eprintln!(
            "two outputs {two_outputs}, marked {wait:?}, read {read}, cut {cut}; ms from long's end: its start {:.3}, \
             submitted {:.3}, up {:.3}, waiter {:.3}",
            from_end(other.start),
            from_end(submitted),
            from_end(up.start),
            from_end(waiter.start),
        );
        assert!(submitted < other.end, "the host waited");
        assert!(up.start < other.end, "the work upstream waited");
        assert_eq!(waiter.start >= other.end, waits, "{waiter:?} {other:?}");
        assert_eq!(waiter.buffer != reader.buffer, cut);
        if waits {
            assert!(reader.start >= waiter.end, "{reader:?} {waiter:?}");
        }
    }

    // Refused: no operation, one that ran (also by its other output), the CPU stream's.
    let refused = |a: &MlxArray| ops_ext::after_gpu_work(a).unwrap_err().to_string();
    let done = up.call(&[&two]);
    shim::eval(&list(&[&done])).unwrap();
    assert!(refused(&two).contains("without an operation still to run"));
    assert!(refused(&done).contains("without an operation still to run"));
    let ran = pair.outputs(&[&two, &two]);
    shim::eval(&list(&[&ran[0]])).unwrap();
    assert!(refused(&ran[1]).contains("without an operation still to run"));
    assert!(refused(&on_cpu(&two)).contains("the CPU stream"));
    std::fs::remove_dir_all(&dir).unwrap();
}
