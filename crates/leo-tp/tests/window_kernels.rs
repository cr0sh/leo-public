//! Unit mode: window kernels (WindowKernel) against MLX's
//! addition, bitwise. The fused model kernels (oMLX's _DOWN, gemv_fp8, hc_post, mix) are kernels/fused's sources and are
//! tested with their stages; here a producer (own = x + x, LL lines by `leo_fk_produce_m`) and a consumer
//! (out = own + peer, `leo_fk_wait_m`) built on the helper text exercise the window protocol: 1 ... 8 messages
//! per dispatch wrapping around 11-slot rings, the lines, the doorbell and the producer counter, every way a
//! consumer's spin gives up, and the Identity collective's loopback window.

mod common;

use std::time::{Duration, Instant};

use common::{Ring, Rng, TP_HELPERS, bf16_array, bits, mismatches, pack_lines, state};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, eval, ops};
use leo_tp::{Collective, Identity, UnitWindow, WindowCtx, WindowRole, tpc, window_kernel};

const DIM: usize = 5120;
const SLOTS: usize = 11;
const SLOT: usize = 32768;

/// own = x + x for `msgs` rows of DIM; threadgroup t (32 threads) is line t % lines of message t / lines.
fn producer(msgs: usize) -> MetalKernel {
    let name = format!("leo_fkp_test_double_{msgs}");
    let src = format!(
        r#"{TP_HELPERS}
[[kernel]] void {name}(
  leo_cptr leo_ctl [[buffer(2)]],
  device atomic_uint* leo_at [[buffer(3)]],
  leo_lptr leo_slot [[buffer(4)]],
  constant tpc_fk_params& leo_p [[buffer(5)]],
  const device bfloat16_t* x [[buffer(0)]],
  device bfloat16_t* own [[buffer(1)]],
  uint3 tg [[threadgroup_position_in_grid]],
  uint tid [[thread_index_in_threadgroup]]) {{
  const uint lines = {DIM}u / 4u;
  const uint m = tg.x / lines, g = tg.x % lines;
  if (tid != 0u) return;
  uint w[2];
  for (uint h = 0u; h < 2u; ++h) {{
    const uint e = m * {DIM}u + 4u * g + 2u * h;
    const bfloat16_t a = x[e] + x[e], b = x[e + 1u] + x[e + 1u];
    own[e] = a;
    own[e + 1u] = b;
    w[h] = uint(as_type<ushort>(a)) | (uint(as_type<ushort>(b)) << 16);
  }}
  leo_fk_produce_m(leo_ctl, leo_at, leo_slot, leo_p, m, g, w[0], w[1]);
}}
"#
    );
    MetalKernel::new(&name, &["x"], &["own"], &src, "", true, false).unwrap()
}

/// out = own + the peer's message, one thread per line; a line whose wait fails keeps out unwritten.
fn consumer(msgs: usize) -> MetalKernel {
    let name = format!("leo_fkc_test_add_{msgs}");
    let src = format!(
        r#"{TP_HELPERS}
[[kernel]] void {name}(
  leo_cptr leo_ctl [[buffer(2)]],
  device atomic_uint* leo_at [[buffer(3)]],
  leo_lptr leo_slot [[buffer(4)]],
  constant tpc_fk_params& leo_p [[buffer(5)]],
  const device bfloat16_t* own [[buffer(0)]],
  device bfloat16_t* out [[buffer(1)]],
  uint3 thread_position_in_grid [[thread_position_in_grid]]) {{
  const uint lines = {DIM}u / 4u, t = thread_position_in_grid.x;
  if (t >= {msgs}u * lines) return;
  const uint m = t / lines, g = t % lines;
  uint4 v;
  if (!leo_fk_wait_m(leo_ctl, leo_at, leo_slot, leo_p, m, g, v)) return;
  for (uint k = 0u; k < 4u; ++k) {{
    const uint e = m * {DIM}u + 4u * g + k;
    const uint w = k < 2u ? v.x : v.z;
    out[e] = bfloat16_t(own[e] + as_type<bfloat16_t>(ushort(w >> ((k & 1u) * 16u))));
  }}
}}
"#
    );
    MetalKernel::new(&name, &["own"], &["out"], &src, "", true, false).unwrap()
}

fn shape(msgs: usize) -> Vec<i32> {
    vec![msgs as i32, DIM as i32]
}

fn produce(x: &Array, msgs: usize, w: &WindowCtx) -> Array {
    let s = shape(msgs);
    let threads = (msgs * DIM / 4 * 32) as u32;
    let c = KernelCall {
        inputs: &[x],
        template: &[],
        grid: [threads, 1, 1],
        threadgroup: [32, 1, 1],
        out_shapes: &[&s],
        out_dtypes: &[Dtype::BF16],
        init_value: None,
    };
    let role = WindowRole::Producer {
        count_per_tg: 1,
        messages: msgs as u32,
    };
    window_kernel(&producer(msgs), &c, w, role)
        .unwrap()
        .remove(0)
}

fn consume(own: &Array, msgs: usize, w: &WindowCtx) -> Array {
    consume_named(own, own, msgs, w)
}

/// The consumer kernel on `input`, naming `producer` as its producer.
fn consume_named(input: &Array, producer: &Array, msgs: usize, w: &WindowCtx) -> Array {
    let s = shape(msgs);
    let c = KernelCall {
        inputs: &[input],
        template: &[],
        grid: [(msgs * DIM / 4) as u32, 1, 1],
        threadgroup: [64, 1, 1],
        out_shapes: &[&s],
        out_dtypes: &[Dtype::BF16],
        init_value: None,
    };
    let role = WindowRole::Consumer {
        producer,
        messages: msgs as u32,
    };
    window_kernel(&consumer(msgs), &c, w, role)
        .unwrap()
        .remove(0)
}

fn unit(w: &WindowCtx) -> &UnitWindow {
    match w {
        WindowCtx::Unit(u) => u,
        WindowCtx::Transport => unreachable!(),
    }
}

#[test]
fn producer_and_consumer_for_1_to_8_messages() {
    let _gpu = leo_mlx::test::gpu_lock();
    let mut rng = Rng::new(0);
    for i in 0..64 {
        let msgs = i % 8 + 1;
        let seq = rng.range(1, 1000);
        let (xb, pb) = (
            rng.bf16_bits(msgs * DIM, 1.0),
            rng.bf16_bits(msgs * DIM, 0.1),
        );
        let (x, peer) = (bf16_array(&xb, &shape(msgs)), bf16_array(&pb, &shape(msgs)));
        let mut ring = Ring::new(SLOTS, SLOT);
        for k in 0..msgs {
            let s = seq + k as u32;
            ring.write_recv(&pb[k * DIM..(k + 1) * DIM], s, s);
        }
        let w = WindowCtx::Unit(ring.unit(seq, 1_000_000));
        let own = produce(&x, msgs, &w);
        let out = consume(&own, msgs, &w);
        let ref_own = ops::add(&x, &x).unwrap();
        let ref_out = ops::add(&ref_own, &peer).unwrap();
        eval(&[&own, &out, &ref_own, &ref_out]).unwrap();
        let own_bits = bits(&own);
        assert_eq!(
            mismatches(&own_bits, &bits(&ref_own)),
            0,
            "own, {msgs} messages"
        );
        assert_eq!(
            mismatches(&bits(&out), &bits(&ref_out)),
            0,
            "out, {msgs} messages"
        );
        let st = state(unit(&w));
        for k in 0..msgs {
            let s = seq + k as u32;
            let lines = pack_lines(&own_bits[k * DIM..(k + 1) * DIM], s);
            assert_eq!(
                ring.send_words(&st, s, lines.len()),
                &lines[..],
                "lines, {msgs} messages, message {k}"
            );
        }
        assert_eq!(st[tpc::I_POSTED], seq + msgs as u32 - 1, "doorbell");
        assert_eq!(st[tpc::I_FKCNT], 0, "producer counter");
        assert_eq!(st[tpc::I_POISON], 0, "poison");
    }
}

/// (seq in the receive slot or none, abort word, poison word before) -> (poison why, stats word counted); a
/// one-slot window.
#[test]
fn every_consumer_spin_exit_within_one_second() {
    let _gpu = leo_mlx::test::gpu_lock();
    let mut rng = Rng::new(1);
    let ob = rng.bf16_bits(DIM, 1.0);
    let own = bf16_array(&ob, &shape(1));
    let st = |s: usize| tpc::I_STATS + s;
    let cases = [
        (
            "stale",
            Some(49),
            0,
            0,
            Some(tpc::WHY_TIMEOUT),
            st(tpc::ST_TIMEOUTS),
        ),
        ("poisoned", Some(49), 0, 7, None, st(tpc::ST_ABORTED)),
        ("abort", None, 1, 0, None, st(tpc::ST_ABORTED)),
        (
            "ahead",
            Some(60),
            0,
            0,
            Some(tpc::WHY_SKEW),
            st(tpc::ST_SKEW),
        ),
    ];
    for (name, peer_seq, abort, poison, why, stat) in cases {
        let mut ring = Ring::new(1, SLOT);
        ring.words[tpc::I_ABORT] = abort;
        ring.words[tpc::I_POISON] = poison;
        if let Some(p) = peer_seq {
            ring.write_recv(&ob, p, 50);
        }
        let w = WindowCtx::Unit(ring.unit(50, 20_000));
        let t = Instant::now();
        eval(&[&consume(&own, 1, &w)]).unwrap();
        let took = t.elapsed();
        let s = state(unit(&w));
        assert!(took < Duration::from_secs(1), "{name}: {took:?}");
        assert_ne!(s[stat], 0, "{name}: stats word {stat}");
        if let Some(why) = why {
            assert_eq!(s[tpc::I_POISON_WHY], why, "{name}: poison why");
            assert_eq!(s[tpc::I_POISON], 50, "{name}: poison seq");
        }
    }
}

/// A consumer whose inputs do not include its producer's output still depends on the producer: evaluating only the
/// consumer encodes the producer first (its lines and doorbell are in the window), and the sum is right.
#[test]
fn a_consumer_depends_on_a_producer_that_is_not_its_input() {
    let _gpu = leo_mlx::test::gpu_lock();
    let mut rng = Rng::new(4);
    let (xb, pb) = (rng.bf16_bits(DIM, 1.0), rng.bf16_bits(DIM, 0.1));
    let (x, peer) = (bf16_array(&xb, &shape(1)), bf16_array(&pb, &shape(1)));
    let mut ring = Ring::new(SLOTS, SLOT);
    ring.write_recv(&pb, 7, 7);
    let w = WindowCtx::Unit(ring.unit(7, 1_000_000));
    let own = produce(&x, 1, &w);
    let out = consume_named(&x, &own, 1, &w);
    eval(&[&out]).unwrap();
    let st = state(unit(&w));
    assert_eq!(st[tpc::I_POSTED], 7, "the producer rang its doorbell");
    let ref_own = ops::add(&x, &x).unwrap();
    let lines = pack_lines(&bits(&ref_own), 7);
    assert_eq!(ring.send_words(&st, 7, lines.len()), &lines[..]);
    let ref_out = ops::add(&x, &peer).unwrap();
    assert_eq!(bits(&out), bits(&ref_out));
}

/// A consumer of 4 messages from seq 50 (wrapping the ring), the third missing: its spins time out and poison the
/// window with seq 52.
#[test]
fn a_missing_message_of_a_consumer_block_poisons_with_its_seq() {
    let _gpu = leo_mlx::test::gpu_lock();
    let mut rng = Rng::new(2);
    let ob = rng.bf16_bits(4 * DIM, 1.0);
    let own = bf16_array(&ob, &shape(4));
    let mut ring = Ring::new(SLOTS, SLOT);
    for k in [0usize, 1, 3] {
        let s = 50 + k as u32;
        ring.write_recv(&ob[k * DIM..(k + 1) * DIM], s, s);
    }
    let w = WindowCtx::Unit(ring.unit(50, 20_000));
    let t = Instant::now();
    eval(&[&consume(&own, 4, &w)]).unwrap();
    let took = t.elapsed();
    let s = state(unit(&w));
    assert!(took < Duration::from_secs(1), "{took:?}");
    assert_ne!(s[tpc::I_STATS + tpc::ST_TIMEOUTS], 0);
    assert_eq!(s[tpc::I_POISON_WHY], tpc::WHY_TIMEOUT);
    assert_eq!(s[tpc::I_POISON], 52);
}

/// The Identity collective: a fused consumer reads own + -0.0 = own bit for bit (signed zeros included), for 1 ... 8
/// messages; the sums are the partial itself; the gather puts this rank's rows at its place.
#[test]
fn identity_loopback_and_collectives() {
    let _gpu = leo_mlx::test::gpu_lock();
    let comm = Identity::new(1, 2);
    assert_eq!((comm.rank(), comm.size()), (1, 2));
    assert!(!comm.exchanges(), "Identity carries no peer data");
    let mut rng = Rng::new(3);
    for msgs in 1..=8 {
        let mut xb = rng.bf16_bits(msgs * DIM, 1.0);
        xb[0] = 0x8000; // -0.0
        xb[1] = 0x0000; // +0.0
        let x = bf16_array(&xb, &shape(msgs));
        let w = comm.window();
        let own = produce(&x, msgs, &w);
        let out = consume(&own, msgs, &w);
        eval(&[&own, &out]).unwrap();
        let own_bits = bits(&own);
        assert_eq!((own_bits[0], own_bits[1]), (0x8000, 0x0000));
        assert_eq!(bits(&out), own_bits, "{msgs} messages");
        comm.check().unwrap();
    }
    let xb = rng.bf16_bits(2 * 8, 1.0);
    let x = bf16_array(&xb, &[2, 8]);
    assert_eq!(bits(&comm.sum_partial(&x).unwrap()), xb);
    assert_eq!(bits(&comm.all_sum(&x).unwrap()), xb);
    let g = comm.all_gather(&x).unwrap();
    assert_eq!(g.shape(), vec![4, 8]);
    let gb = bits(&g);
    assert!(gb[..16].iter().all(|&b| b == 0));
    assert_eq!(&gb[16..], &xb[..]);
    let solo = Identity::new(0, 1);
    assert_eq!(bits(&solo.all_gather(&x).unwrap()), xb);
}

/// Without a transport, a window kernel in transport mode fails when it is built.
#[test]
fn transport_mode_without_a_transport_is_an_error() {
    let x = bf16_array(&vec![0u16; DIM], &shape(1));
    let s = shape(1);
    let c = KernelCall {
        inputs: &[&x],
        template: &[],
        grid: [(DIM / 4 * 32) as u32, 1, 1],
        threadgroup: [32, 1, 1],
        out_shapes: &[&s],
        out_dtypes: &[Dtype::BF16],
        init_value: None,
    };
    let role = WindowRole::Producer {
        count_per_tg: 1,
        messages: 1,
    };
    let e = window_kernel(&producer(1), &c, &WindowCtx::Transport, role).unwrap_err();
    assert!(format!("{e:#}").contains("not initialised"), "{e:#}");
}
