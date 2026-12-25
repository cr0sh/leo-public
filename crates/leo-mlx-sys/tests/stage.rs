//! Stage marks (cpp/stage.{h,cc}, mlx-patches/0005-stage-hook.patch): labels on the dispatch rows, one encoder per
//! stage, repeated dispatches, and what none of them may do: change a value, a commit or an unmarked row. Its own
//! process: the timeline starts once.

use cxx::UniquePtr;
use leo_mlx_sys::shim::{self, ArrayList, Dt, MetalKernel, MlxArray};
use leo_mlx_sys::{ops_ext, stage, tp};
use std::collections::HashMap;
use std::path::Path;

fn list(arrays: &[&MlxArray]) -> UniquePtr<ArrayList> {
    let mut l = shim::list_new();
    for a in arrays {
        shim::list_push(l.pin_mut(), a);
    }
    l
}

fn i32s(v: &[i32]) -> UniquePtr<MlxArray> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    shim::array_from_bytes(&bytes, &[v.len() as i32], Dt::I32).unwrap()
}

/// a + 1, out of place.
struct Inc(UniquePtr<MetalKernel>);

impl Inc {
    fn new() -> Self {
        let source = "uint i = thread_position_in_grid.x; b[i] = a[i] + 1;";
        let (a, b) = (vec!["a".into()], vec!["b".into()]);
        Self(shim::metal_kernel_new("leo_stage_test", &a, &b, source, "", true, false).unwrap())
    }

    fn call(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let mut args = shim::kernel_args_new();
        shim::add_input(args.pin_mut(), x);
        shim::add_output(args.pin_mut(), &[8], Dt::I32);
        shim::set_launch(args.pin_mut(), 8, 1, 1, 8, 1, 1);
        shim::list_get(&shim::metal_kernel_call(&self.0, &args).unwrap(), 0).unwrap()
    }
}

/// Tens of milliseconds of GPU work, lazy.
fn busy() -> UniquePtr<MlxArray> {
    const THREADS: i32 = 1 << 18;
    let source = "uint i = thread_position_in_grid.x; uint x = i;
         for (int n = 0; n < 80000; n++) x = x * 1664525u + (x >> 13) + 1013904223u;
         b[i] = x;";
    let (a, b) = (vec!["a".into()], vec!["b".into()]);
    let kernel = shim::metal_kernel_new("leo_stage_busy", &a, &b, source, "", true, false);
    let mut args = shim::kernel_args_new();
    shim::add_input(args.pin_mut(), &i32s(&[0]));
    shim::add_output(args.pin_mut(), &[THREADS], Dt::U32);
    shim::set_launch(args.pin_mut(), THREADS, 1, 1, 256, 1, 1);
    shim::list_get(
        &shim::metal_kernel_call(&kernel.unwrap(), &args).unwrap(),
        0,
    )
    .unwrap()
}

#[derive(Debug, PartialEq)]
struct Seen {
    /// Per dispatch: stage ("" when unmarked), repeat, automatic barrier, encoder.
    dispatches: Vec<(String, u64, u64, u64)>,
    /// Dispatches MLX counted per committed buffer.
    commits: Vec<u64>,
}

fn field(line: &str, key: &str) -> Option<u64> {
    let rest = line.split_once(&format!("\"{key}\":"))?.1;
    rest[..rest.find([',', '}']).unwrap()].parse().ok()
}

fn seen(file: &Path, since: u64) -> Seen {
    tp::timeline_flush();
    let text = std::fs::read_to_string(file).unwrap();
    let names: HashMap<u64, &str> = text
        .lines()
        .filter(|l| l.contains("\"gpu_op_name\""))
        .map(|l| {
            let name = l.split_once("\"op\":\"").unwrap().1;
            (field(l, "id").unwrap(), name.trim_end_matches("\"}"))
        })
        .collect();
    let rows = |kind: &str| {
        let kind = format!("{{\"name\":\"{kind}\"");
        text.lines()
            .filter(move |l| l.starts_with(&kind) && field(l, "start_ns").unwrap() >= since)
    };
    Seen {
        dispatches: rows("gpu_dispatch")
            .map(|l| {
                let stage = field(l, "stage").map_or("", |id| names[&id]);
                (
                    stage.to_string(),
                    field(l, "repeat").unwrap_or(0),
                    field(l, "aux").unwrap(),
                    field(l, "bytes").unwrap(),
                )
            })
            .collect(),
        commits: rows("gpu_commit")
            .map(|l| field(l, "aux").unwrap())
            .filter(|&n| n > 0)
            .collect(),
    }
}

/// inc; two incs; an unmarked inc: three stages of 1, 2 and 1 dispatches. Marked when `repeats` is given.
fn chain(inc: &Inc, repeats: Option<i32>) -> Vec<u8> {
    let a = inc.call(&i32s(&[7; 8]));
    if repeats.is_some() {
        assert_eq!(stage::stage_mark(&list(&[&a]), "0/0/a", 0).unwrap(), 1);
    }
    let b = inc.call(&inc.call(&a));
    if let Some(repeats) = repeats {
        // The walk stops at the stage before.
        assert_eq!(
            stage::stage_mark(&list(&[&b]), "0/0/b", repeats).unwrap(),
            2
        );
        assert_eq!(stage::stage_mark(&list(&[&b]), "0/0/c", 0).unwrap(), 0);
    }
    shim::array_to_bytes(&inc.call(&b)).unwrap()
}

#[test]
fn stages_label_split_and_repeat() {
    let _gpu = leo_lock::test_gpu::gpu_test_lock(0);
    // The ranks' fence mode, as tests/timeline.rs.
    unsafe { std::env::set_var("MLX_METAL_FAST_SYNCH", "1") };
    leo_lock::test_gpu::init_context(shim::open_test_context);
    let dir = std::env::temp_dir().join(format!("leo-stage-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("native-timeline.jsonl");
    tp::timeline_start(file.to_str().unwrap(), 0).unwrap();
    let inc = Inc::new();
    let run = |repeats: Option<i32>| {
        let since = tp::timeline_now_ns();
        let bytes = chain(&inc, repeats);
        assert_eq!(bytes, shim::array_to_bytes(&i32s(&[11; 8])).unwrap());
        seen(&file, since)
    };
    let row = |stage: &str, repeat, barrier, encoder| (stage.to_string(), repeat, barrier, encoder);

    let plain = run(None);
    assert_eq!(
        plain.dispatches,
        [
            row("", 0, 0, 1),
            row("", 0, 1, 1),
            row("", 0, 1, 1),
            row("", 0, 1, 1)
        ]
    );
    assert!(
        stage::stage_mark(&list(&[]), "0/0/a", 0).is_err(),
        "unarmed"
    );

    // Labels alone change no barrier, encoder or commit.
    stage::stage_arm(false).unwrap();
    assert!(stage::stage_arm(false).is_err(), "armed twice");
    let labels = run(Some(0));
    let (a, b) = ("0/0/a", "0/0/b");
    assert_eq!(
        labels.dispatches,
        [
            row(a, 0, 0, 1),
            row(b, 0, 1, 1),
            row(b, 0, 1, 1),
            row("", 0, 1, 1)
        ]
    );
    assert_eq!(labels.commits, plain.commits);
    let counts = stage::stage_finish().unwrap();
    assert_eq!((counts.repeated, counts.skipped.len()), (0, 0));
    assert_eq!(counts.unmarked[0].name, "CustomKernel");

    // Each repeat follows its dispatch behind a barrier, and does not count toward the commit.
    let twice = run(Some(2));
    assert_eq!(
        twice.dispatches,
        [
            row(a, 0, 0, 1),
            row(b, 0, 1, 1),
            row(b, 1, 1, 1),
            row(b, 2, 1, 1),
            row(b, 0, 1, 1),
            row(b, 1, 1, 1),
            row(b, 2, 1, 1),
            row("", 0, 1, 1),
        ]
    );
    assert_eq!(twice.commits, plain.commits);
    assert_eq!(stage::stage_finish().unwrap().repeated, 4);

    // What a stage reads, before its mark: the outputs of the stage before.
    let x = inc.call(&i32s(&[7; 8]));
    stage::stage_mark(&list(&[&x]), a, 0).unwrap();
    let y = inc.call(&inc.call(&x));
    let mut from = Vec::new();
    let reads = stage::stage_inputs(&list(&[&y]), &mut from).unwrap();
    assert_eq!((shim::list_len(&reads), from), (1, vec![a.to_string()]));
    drop((x, y, reads));
    stage::stage_finish().unwrap();

    // An elementwise op that takes over its input's buffer repeats into another one.
    let since = tp::timeline_now_ns();
    let y = {
        let x = inc.call(&i32s(&[7; 8]));
        shim::add(&x, &i32s(&[1])).unwrap()
    };
    stage::stage_mark(&list(&[&y]), "0/0/in_place", 1).unwrap();
    assert_eq!(
        shim::array_to_bytes(&y).unwrap(),
        shim::array_to_bytes(&i32s(&[9; 8])).unwrap()
    );
    let counts = stage::stage_finish().unwrap();
    assert_eq!(counts.repeated, 2, "{counts:?}");
    assert_eq!(counts.skipped.len(), 0, "{counts:?}");
    assert_eq!(seen(&file, since).dispatches.len(), 4);

    // A tag dies with its primitive, whose address the next one may take, and with stage_finish.
    for _ in 0..64 {
        let gone = inc.call(&i32s(&[7; 8]));
        stage::stage_mark(&list(&[&gone]), "0/0/gone", 1).unwrap();
        drop(gone);
        shim::eval(&list(&[&inc.call(&i32s(&[7; 8]))])).unwrap();
    }
    let kept = inc.call(&i32s(&[7; 8]));
    stage::stage_mark(&list(&[&kept]), "0/0/kept", 1).unwrap();
    assert_eq!(stage::stage_finish().unwrap().repeated, 0);
    shim::eval(&list(&[&kept])).unwrap();
    assert_eq!(stage::stage_finish().unwrap().repeated, 0);
    stage::stage_disarm();

    // One encoder per stage, unmarked work and the hand-over to the CPU stream included. The walk stops at that stream.
    stage::stage_arm(true).unwrap();
    let split = run(Some(0));
    assert_eq!(
        split.dispatches,
        [
            row(a, 0, 0, 1),
            row(b, 0, 0, 2),
            row(b, 0, 1, 2),
            row("", 0, 0, 3)
        ]
    );
    assert_eq!(split.commits, plain.commits);
    // Independent work waits for the encoder still running before it only when told to. It waits for others too that MLX
    // has not retired yet, however many those are.
    for serial in [false, true] {
        let since = tp::timeline_now_ns();
        let long = busy();
        shim::async_eval(&list(&[&long])).unwrap();
        if serial {
            stage::stage_serial().unwrap();
        }
        shim::eval(&list(&[&inc.call(&i32s(&[8; 8]))])).unwrap();
        tp::timeline_flush();
        let text = std::fs::read_to_string(&file).unwrap();
        let wait = "{\"name\":\"gpu_encoder_wait\"";
        let waits = text
            .lines()
            .filter(|l| l.starts_with(wait) && field(l, "start_ns").unwrap() >= since);
        assert_eq!(waits.count() > 0, serial);
    }
    let since = tp::timeline_now_ns();
    let x = inc.call(&i32s(&[7; 8]));
    stage::stage_mark(&list(&[&x]), "3/14/x", 0).unwrap();
    let on_cpu = {
        let _cpu = ops_ext::stream_enter(false).unwrap();
        shim::add(&x, &x).unwrap()
    };
    let y = inc.call(&on_cpu);
    assert_eq!(stage::stage_mark(&list(&[&y]), "3/15/y", 0).unwrap(), 1);
    assert_eq!(
        shim::array_to_bytes(&y).unwrap(),
        shim::array_to_bytes(&i32s(&[17; 8])).unwrap()
    );
    let stages: Vec<_> = seen(&file, since).dispatches;
    let (x, crossing) = (&stages[0], &stages[1..3]);
    assert_eq!(x, &row("3/14/x", 0, 0, 1));
    // input_coherent and fence_update, in an encoder of their own.
    assert!(
        crossing.iter().all(|d| d.0 == "3/14/crossing" && d.3 == 2),
        "{stages:?}"
    );
    assert_eq!(stages.last().unwrap().0, "3/15/y", "{stages:?}");
    assert!(
        stages[3..stages.len() - 1].iter().all(|d| d.0.is_empty()),
        "the fence wait has no stage: {stages:?}"
    );
    // An output on that stream stands for what the GPU hands it.
    stage::stage_finish().unwrap();
    let x = inc.call(&i32s(&[7; 8]));
    let on_cpu = {
        let _cpu = ops_ext::stream_enter(false).unwrap();
        shim::add(&x, &x).unwrap()
    };
    let read = list(&[&on_cpu]);
    assert_eq!(stage::stage_mark(&read, "3/16/read", 0).unwrap(), 1);
    assert_eq!(
        shim::array_to_bytes(&on_cpu).unwrap(),
        shim::array_to_bytes(&i32s(&[16; 8])).unwrap()
    );
    let unmarked = stage::stage_finish().unwrap().unmarked;
    assert!(unmarked.is_empty(), "{unmarked:?}");
    stage::stage_disarm();
    assert_eq!(run(None), plain, "disarmed");
    std::fs::remove_dir_all(&dir).unwrap();
}
