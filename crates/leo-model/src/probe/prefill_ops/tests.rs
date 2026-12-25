use std::collections::BTreeMap;

use leo_mlx::test::{pipelines_new, pipelines_record};
use leo_tp::Identity;

use super::*;
use crate::test_models::plain as model;
use crate::{Model, prefill};

const CHUNK: usize = 64;

fn tokens(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 5 + (i * 7) % 90).collect()
}

/// The taps and cache slots of a prefill in chunks of [`CHUNK`] under `pass` (None: unmarked), and what it saw.
fn pass(m: &Model, pass: Option<&Pass>) -> (Vec<Array>, Option<Seen>) {
    let comm = Identity::new(1, 2);
    let mut cache = m.new_cache();
    let run = |cache: &mut Cache| {
        let tokens = tokens(2 * CHUNK);
        prefill::run_in(m, &tokens, cache, &comm, true, false, CHUNK).map(|p| p.taps)
    };
    let (taps, seen) = match pass {
        None => (run(&mut cache).unwrap(), None),
        Some(p) => {
            let (taps, seen) = run_marked(p, Some(&Weights::of(m)), || run(&mut cache)).unwrap();
            (taps, Some(seen))
        }
    };
    let taps = taps.into_iter().map(|t| t.1);
    (taps.chain(slots(&cache)).collect(), seen)
}

/// Labels, one encoder per stage, halves in series and repeats, of in-place work too, leave the residuals, taps and
/// cache as production's; the marks reach all of the pass's GPU work but views and constants.
#[test]
fn marked_passes_keep_the_bytes() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let (plain, _) = pass(&m, None);
    let (got, seen) = pass(&m, Some(&Pass::default()));
    let first = seen.unwrap();
    assert!(same_bits(&got, &plain).unwrap());
    assert_eq!(first.residuals.len(), 2);
    let mut stages = BTreeMap::<&str, usize>::new();
    for l in &first.labels {
        *stages.entry(l.rsplit('/').next().unwrap()).or_default() += 1;
    }
    let layers = m.cfg.n_layers();
    // Of each of the two chunks: every half but the first and the Engram layers' has the update before it in its turn.
    let engram = m.cfg.engram_layers().len();
    assert!(!m.cfg.engram_layers().contains(&0));
    for (stage, count) in [
        ("embed", 2),
        ("hc_turn", 2 * (2 * layers - 1 - engram)),
        ("hc_post", 2 * (engram + 1)),
        ("act_x", 2 * (engram + 1)),
        ("hc_norm", 4 * layers),
        ("hc_mixes", 4 * layers),
        ("rope_attention", 2 * layers),
        ("wo_b", 2 * layers),
        ("gate_up", 2 * layers),
        ("experts_out", 2 * layers),
        ("engram_read", 2 * engram),
        ("engram_gate", 2 * engram),
    ] {
        assert_eq!(stages[stage], count, "{stage}");
    }
    assert_eq!(first.counts.unmarked, [], "every dispatch has a stage");
    let split = Pass {
        split: true,
        ..Pass::default()
    };
    let serial = Pass {
        serial: true,
        ..Pass::default()
    };
    let again = |stage: &str| Pass {
        repeat: Some((stage.to_owned(), 2)),
        ..Pass::default()
    };
    // hc_norm: in most halves it waits for the other chunk's.
    let repeats = [
        "hc_turn",
        "hc_mixes",
        "hc_norm",
        "rope_attention",
        "index_select",
        "compress",
        "routes",
        "down",
    ]
    .map(again);
    for p in [split, serial].into_iter().chain(repeats) {
        let (got, seen) = pass(&m, Some(&p));
        let seen = seen.unwrap();
        assert!(same_bits(&got, &plain).unwrap(), "{p:?}");
        assert!(
            same_bits(&seen.residuals, &first.residuals).unwrap(),
            "{p:?}"
        );
        assert_eq!(seen.counts.repeated > 0, p.repeat.is_some());
        assert_eq!(seen.counts.skipped, []);
    }
    let mut cache = m.new_cache();
    let run = || m.prefill(&tokens(40), &mut cache, &Identity::new(1, 2));
    assert!(run_marked(&again("nothing"), None, run).is_err());
}

#[test]
fn same_bits_sees_shape_type_and_sign() {
    let _g = leo_mlx::test::gpu_lock();
    let f = |v: &[f32]| Array::from_slice(v, &[v.len() as i32]);
    let nan = f32::from_bits(0x7fc0_0042);
    let same = |a: Array, b: Array| same_bits(&[a], &[b]).unwrap();
    assert!(same(f(&[0.0, nan]), f(&[0.0, nan])));
    assert!(!same(f(&[0.0, nan]), f(&[-0.0, nan])));
    assert!(!same(f(&[1.0]), f(&[1.0, 1.0])));
    assert!(!same(f(&[0.0]), Array::from_slice(&[0i32], &[1])));
    assert!(same(
        Array::from_slice(&[1u8, 2, 3], &[3]),
        Array::from_slice(&[1u8, 2, 3], &[3])
    ));
    assert!(!same_bits(&[f(&[1.0])], &[]).unwrap());
}

/// Stages described from the graph: who reads what, and the products' sizes.
#[test]
fn stages_are_described_from_the_graph() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let (_, seen) = pass(&m, Some(&Pass::default()));
    let described = seen.unwrap().described;
    let of = |half: usize, stage: &str| {
        let mut found = described
            .iter()
            .filter(|d| (d.chunk, d.half, d.stage) == (1, half, stage));
        let d = found.next().unwrap();
        assert!(found.next().is_none(), "{stage} once a half");
        d
    };
    let t = &m.cfg.text_config;
    let (rows, dim) = (CHUNK as u64, m.cfg.dim() as u64);
    let (experts, inter) = (t.n_routed_experts, m.cfg.moe_inter_local(2) as u64);
    let routes = rows * t.num_experts_per_tok as u64;
    let classes = |d: &Described| {
        let mut v: Vec<_> = d.reads.iter().map(|r| r.class).collect();
        v.sort_unstable();
        v.dedup();
        v
    };

    let turn = of(7, "hc_turn");
    // "other": the norm's epsilon.
    assert_eq!(
        classes(turn),
        ["mixes", "other", "rank sum", "residual", "weights"]
    );
    let residual = turn.reads.iter().find(|r| r.class == "residual").unwrap();
    assert_eq!(residual.from, "1/6/hc_turn");
    assert_eq!(residual.bytes, rows * 4 * dim * 2);
    let written: Vec<_> = turn.writes.iter().map(|w| w.class).collect();
    assert_eq!(written, ["residual", "intermediate", "intermediate"]);
    assert_eq!(turn.macs, rows * 24 * 4 * dim);

    let gate_up = of(7, "gate_up");
    assert_eq!(gate_up.macs, 2 * routes * inter * dim);
    let (touched, all) = gate_up.experts.unwrap();
    assert!(touched >= t.num_experts_per_tok && touched <= all && all == experts);
    // "other": the kernel's parameters.
    assert_eq!(classes(gate_up), ["intermediate", "other", "weights"]);
    assert_eq!(of(7, "down").macs, routes * inter * dim);

    let wq_b = of(6, "wq_b");
    let q_lora = t.q_lora_rank as u64;
    let heads = (m.cfg.heads_local(2) * m.cfg.head_dim()) as u64;
    assert_eq!(wq_b.macs, rows * q_lora * heads);
    assert_eq!(classes(wq_b), ["intermediate", "weights"]);
    // Every head's rows against the window, in a layer with nothing else.
    let window = m.cfg.window() as u64;
    assert_eq!(of(0, "rope_attention").macs, 2 * rows * heads * window);
    assert!(of(6, "rope_attention").macs > 2 * rows * heads * window);
    assert_eq!(of(6, "hc_norm").macs, 0);
    // Both halves wait for the other chunk's at their norm, which keeps its stage: what reads x or its activation reads
    // it from there. Unmarked, the operation would count as a part of the stage that reads it.
    for (half, reader) in [(6, "wq_a_wkv"), (7, "router"), (7, "shared")] {
        let from: Vec<_> = of(half, reader).reads.iter().map(|r| &*r.from).collect();
        assert!(
            from.contains(&&*format!("1/{half}/hc_norm")),
            "{reader}: {from:?}"
        );
    }
}

/// A replay after [`global_only`] ends in the cache of the uncut prefill's own replay.
#[test]
fn global_only_is_what_a_replay_takes() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let comm = Identity::new(1, 2);
    let prompt = tokens(crate::PREFIX_UNIT * 2);
    let prefix = &prompt[..crate::PREFIX_UNIT];
    let mut cold = m.new_cache();
    m.prefill(prefix, &mut cold, &comm).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("prefix.safetensors");
    cold.save(&file).unwrap();
    let loaded = global_only(&Cache::load(&file, &m).unwrap()).unwrap();
    let replay = |mut cache: Cache| {
        m.prefill_replay(&prompt, &mut cache, &comm, true, false)
            .unwrap();
        slots(&cache)
    };
    let (loaded, live) = (replay(loaded), replay(global_only(&cold).unwrap()));
    assert!(same_bits(&loaded, &live).unwrap());
}

/// The pipelines of the attention half's own kernels among the calls made while it is armed: what MLX names one by
/// (`custom_kernel.cpp`), the kernel, its template, and each array's type and whether it is bound as a constant.
struct Pipelines(std::rc::Rc<std::cell::RefCell<std::collections::BTreeSet<String>>>);

impl tap::Tap for Pipelines {
    fn kernel(
        &mut self,
        kernel: &leo_mlx::MetalKernel,
        c: &leo_mlx::KernelCall<'_>,
        build: &mut tap::Build<'_>,
    ) -> Result<Vec<Array>> {
        if kernel.name().starts_with("leo_prefill_") {
            let inputs = c.inputs.iter().map(|a| {
                let shape = a.shape();
                let small = shape.iter().product::<i32>() < 8;
                (a.dtype(), shape.is_empty(), small)
            });
            let inputs: Vec<_> = inputs.collect();
            let (name, template, outputs) = (kernel.name(), c.template, c.out_dtypes);
            let key = format!("{name} {template:?} {inputs:?} {outputs:?}");
            self.0.borrow_mut().insert(key);
        }
        build(c)
    }
}

/// Loading builds every pipeline of the turn, rounding, norm and attention kernels that prefills use, and no other:
/// chunks of 16 and 300 rows from position 0, then 16 and 33 more, through the window-only and the compressed layers.
/// By MLX's own names, the unpacking of the attention's rows too: with compressed rows, and of the window alone in the
/// layers without any and in those that read the rows a source layer unpacked.
#[test]
fn attention_kernels_are_built_at_load() {
    let _gpu = leo_mlx::test::gpu_lock();
    let m = model();
    let comm = Identity::new(1, 2);
    let pipelines = |f: &dyn Fn()| {
        let seen = std::rc::Rc::default();
        let tap = tap::arm(Pipelines(std::rc::Rc::clone(&seen))).unwrap();
        f();
        drop(tap);
        seen.take()
    };
    let selected = |of: &[&str]| {
        let mut names: Vec<_> = pipelines_new().into_iter().map(|p| p.name).collect();
        names.retain(|n| of.iter().any(|k| n.contains(k)));
        names
    };
    let unpack = "deepseek_v41_unpack_kv_rows";
    pipelines_record().unwrap();
    let load = pipelines(&|| {
        prefill::PrefillAttn::new(&m.cfg).unwrap();
    });
    let built = selected(&[unpack]);
    assert_eq!(built.len(), 2, "{built:#?}");
    assert_eq!(load.len(), 9, "{load:#?}");
    let used = pipelines(&|| {
        for (first, then) in [(16, 33), (300, 16)] {
            let tokens = crate::fixtures::token_ids(first + then, 7, m.cfg.text_config.vocab_size);
            let mut cache = m.new_cache();
            m.prefill(&tokens[..first], &mut cache, &comm).unwrap();
            m.prefill(&tokens[first..], &mut cache, &comm).unwrap();
        }
    });
    assert_eq!(used, load);
    assert_eq!(selected(&[unpack, "leo_prefill_"]), [""; 0]);
}

/// Kernel names by (chunk, half), in order.
type ByHalf = BTreeMap<(usize, usize), Vec<String>>;

/// The kernels on the residual streams built while it is armed; the turn's norm with whether it writes x. A batched
/// prefill does not name its halves: all of them are (0, 0).
#[derive(Default)]
struct Streams {
    at: (usize, usize),
    seen: std::rc::Rc<std::cell::RefCell<ByHalf>>,
}

const POST: &str = "deepseek_v41_hc_post";
const PROJECTION: &str = "deepseek_v41_hc_projection_tiled";
const PRE_NORM: &str = "deepseek_v41_hc_pre_norm";

impl tap::Tap for Streams {
    fn kernel(
        &mut self,
        kernel: &leo_mlx::MetalKernel,
        c: &leo_mlx::KernelCall<'_>,
        build: &mut tap::Build<'_>,
    ) -> Result<Vec<Array>> {
        let name = kernel.name();
        if name.starts_with("leo_prefill_turn") || [POST, PROJECTION, PRE_NORM].contains(&name) {
            let x = c.template.iter().find(|t| t.0 == "WRITE_X");
            let name = x.map_or(name.to_owned(), |x| format!("{name} {:?}", x.1));
            let mut seen = self.seen.borrow_mut();
            seen.entry(self.at).or_default().push(name);
        }
        build(c)
    }

    fn half(&mut self, chunk: usize, half: usize) {
        self.at = (chunk, half);
    }
}

/// The kernels on the streams of half `half` in a chunk of `rows` rows.
fn on_streams(m: &Model, rows: usize, half: usize) -> Vec<String> {
    let (layer, attention) = (half / 2, half.is_multiple_of(2));
    let engram = attention && m.cfg.engram_layers().contains(&layer);
    let mut names = Vec::new();
    if half == 0 || engram || rows == 1 {
        if half > 0 {
            names.push(POST.to_owned());
        }
        if rows > 1 {
            names.push(PROJECTION.to_owned());
        }
        names.push(PRE_NORM.to_owned());
    } else {
        let sources = &m.cfg.text_config;
        let reads_x = !attention
            || sources.kv_source_layer_ids.contains(&layer)
            || sources.index_source_layer_ids.contains(&layer);
        names.push("leo_prefill_turn_project".to_owned());
        names.push(format!(
            "leo_prefill_turn_norm {:?}",
            leo_mlx::TArg::Bool(reads_x)
        ));
    }
    if half == 2 * m.cfg.n_layers() - 1 {
        names.push(POST.to_owned());
    }
    names
}

/// The last half's update and the next half's start run in the turn's two kernels wherever one follows the other, and
/// nowhere else: not in a chunk's first half, not into an Engram layer, not for the last update, not in a one-row
/// chunk. The norm keeps x for the halves that read it alone. A batched prefill's parts the same, each by its own rows.
#[test]
fn turns_are_fused_where_halves_meet() {
    let _gpu = leo_mlx::test::gpu_lock();
    let m = model();
    let comm = Identity::new(1, 2);
    let watch = |f: &mut dyn FnMut()| {
        let streams = Streams::default();
        let seen = std::rc::Rc::clone(&streams.seen);
        let tap = tap::arm(streams).unwrap();
        f();
        drop(tap);
        seen.take()
    };
    let halves = 2 * m.cfg.n_layers();

    let rows = [CHUNK, CHUNK, 1];
    let mut cache = m.new_cache();
    let seen = watch(&mut || {
        let tokens = tokens(rows.iter().sum());
        prefill::run_in(&m, &tokens, &mut cache, &comm, true, false, CHUNK).unwrap();
    });
    assert_eq!(seen.len(), rows.len() * halves);
    let mut turns = 0;
    for ((chunk, half), names) in &seen {
        assert_eq!(
            *names,
            on_streams(&m, rows[*chunk], *half),
            "chunk {chunk}, half {half}"
        );
        turns += usize::from(names[0].starts_with("leo_prefill_turn"));
    }
    assert_eq!(turns, 2 * (halves - 1 - m.cfg.engram_layers().len()));

    let parts = [40, 1, 9];
    let mut caches = parts.map(|_| m.new_cache());
    let prompts = parts.map(tokens);
    let mut seen = watch(&mut || {
        let parts = caches.iter_mut().zip(&prompts);
        let mut parts: Vec<_> = parts
            .map(|(cache, tokens)| crate::PrefillPart {
                tokens,
                cache,
                taps: false,
            })
            .collect();
        m.prefill_batch(&mut parts, &comm).unwrap();
    })
    .remove(&(0, 0))
    .unwrap();
    // No half behind the last MoE: its sum stays pending.
    let last = |half: &usize| *half == halves - 1;
    let mut want: Vec<String> = parts
        .iter()
        .flat_map(|&rows| (0..halves).map(move |half| (rows, half)))
        .flat_map(|(rows, half)| {
            let mut names = on_streams(&m, rows, half);
            if last(&half) {
                names.pop();
            }
            names
        })
        .collect();
    seen.sort_unstable();
    want.sort_unstable();
    assert_eq!(seen, want);
}

/// The compressed rows that each unpacking of a pass writes.
struct Unpacked(Rc<RefCell<Vec<i32>>>);

impl Tap for Unpacked {
    fn kernel(
        &mut self,
        _: &MetalKernel,
        args: &KernelCall<'_>,
        build: &mut Build<'_>,
    ) -> Result<Vec<Array>> {
        build(args)
    }

    fn stage(&mut self, name: &'static str, outputs: &[&Array]) -> Result<()> {
        if name == "unpack" {
            self.0.borrow_mut().push(outputs[1].shape()[1]);
        }
        Ok(())
    }
}

/// No part of a batched prefill keeps its unpacked compressed rows from one layer to the next: every layer unpacks those
/// of each part, where a prefill alone unpacks them at their source layer only. One placeholder row where there are none.
#[test]
fn batched_parts_unpack_in_every_layer() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let comm = Identity::new(1, 2);
    let mut warm = m.new_cache();
    m.prefill(&tokens(100), &mut warm, &comm).unwrap();
    let sizes = [40, 17];
    let unpacked = |run: &dyn Fn()| {
        let rows = Rc::new(RefCell::new(Vec::new()));
        let _tap = tap::arm(Unpacked(rows.clone())).unwrap();
        run();
        rows.take()
    };
    let every = |sizes: &[usize], reads: &dyn Fn(usize) -> bool| -> Vec<i32> {
        let rows = |l: usize, n: usize| match m.cfg.compress_ratio(l) {
            r if r > 0 && reads(l) => ((100 + n) / r) as i32,
            _ => 1,
        };
        let layers = 0..m.cfg.n_layers();
        layers
            .flat_map(|l| sizes.iter().map(move |&n| (l, n)))
            .map(|(l, n)| rows(l, n))
            .collect()
    };
    let batch = unpacked(&|| {
        let texts = sizes.map(tokens);
        let mut caches = sizes.map(|_| warm.clone());
        let mut parts: Vec<_> = texts
            .iter()
            .zip(&mut caches)
            .map(|(tokens, cache)| crate::PrefillPart {
                tokens,
                cache,
                taps: false,
            })
            .collect();
        m.prefill_batch(&mut parts, &comm).unwrap();
    });
    assert_eq!(batch, every(&sizes, &|_| true));
    let alone = unpacked(&|| {
        m.prefill(&tokens(40), &mut warm.clone(), &comm).unwrap();
    });
    let source = |l| m.cfg.kv_source(l) == Some(l);
    assert_eq!(alone, every(&sizes[..1], &source));
}
