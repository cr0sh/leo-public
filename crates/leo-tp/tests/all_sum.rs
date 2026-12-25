//! TpAllSum's kernel (cpp/tp/tpc.metal `tpc_one`) in unit mode against
//! MLX's addition, bitwise, at the decode shapes: bf16 [5120] and [R, 5120] for R = 2 ... 32 (R messages in one
//! dispatch, up to `tpc::MAX_MSGS`). One Mac, no peer: the receive ring holds the peer's messages, written here in the
//! wire format; the messages wrap around the end of the 37-slot rings. Then every way a spin gives up, each within 1 s.

mod common;

use std::time::{Duration, Instant};

use common::{Ring, Rng, bf16_array, bits, mismatches, pack_lines, state};
use leo_mlx::{eval, ops};
use leo_tp::{all_sum_unit, sum_in_dispatches, tpc};

const DIM: usize = 5120;
const SLOTS: usize = 37;
const STRIDE: usize = 32768;
const FRAMES: u32 = (DIM * 2 / 8 * 16).div_ceil(4096) as u32;

#[test]
fn sums_lines_and_doorbells_for_1_to_32_messages() {
    let _gpu = leo_mlx::test::gpu_lock();
    assert_eq!(tpc::MAX_MSGS, 32);
    let mut rng = Rng::new(5);
    let mut rows_seen = [0usize; 33];
    for i in 0..192 {
        let r = i % 32 + 1;
        let seq = rng.range(1, 1000);
        let mut ring = Ring::new(SLOTS, STRIDE);
        let (xb, pb) = (rng.bf16_bits(r * DIM, 1.0), rng.bf16_bits(r * DIM, 1.0));
        let shape: Vec<i32> = if r == 1 {
            vec![DIM as i32]
        } else {
            vec![r as i32, DIM as i32]
        };
        let (x, peer) = (bf16_array(&xb, &shape), bf16_array(&pb, &shape));
        for k in 0..r {
            let s = seq + k as u32;
            ring.write_recv(&pb[k * DIM..(k + 1) * DIM], s, s);
        }
        let w = ring.unit(seq, 1_000_000);
        let y = all_sum_unit(&x, &w, r as u32).unwrap();
        let reference = ops::add(&x, &peer).unwrap();
        eval(&[&y, &reference]).unwrap();
        rows_seen[r] += 1;
        assert_eq!(mismatches(&bits(&y), &bits(&reference)), 0, "sum, R = {r}");
        let st = state(&w);
        for k in 0..r {
            let s = seq + k as u32;
            let lines = pack_lines(&xb[k * DIM..(k + 1) * DIM], s);
            assert_eq!(
                ring.send_words(&st, s, lines.len()),
                &lines[..],
                "send lines, R = {r}, message {k}"
            );
            for f in 0..FRAMES {
                assert_eq!(
                    st[tpc::i_tgdb(s, FRAMES, f)],
                    s,
                    "doorbell, R = {r}, message {k}, frame {f}"
                );
            }
        }
        assert_eq!(st[tpc::I_POISON], 0, "poison, R = {r}");
    }
    assert!(rows_seen[1..].iter().all(|&n| n == 6));
}

/// `Tp::sum_partial`'s split (`sum_in_dispatches`) over the kernel in unit mode: strided payloads (a transposed view,
/// which the kernel refuses as it is) of 16 and 70 messages and a row-contiguous one of 33, in dispatches of at most
/// `tpc::MAX_MSGS`, each bitwise x + peer.
#[test]
fn wide_and_strided_payloads_sum_in_dispatches() {
    let _gpu = leo_mlx::test::gpu_lock();
    let mut rng = Rng::new(8);
    for (r, strided, want) in [
        (16usize, true, vec![16usize]),
        (33, false, vec![32, 1]),
        (70, true, vec![32, 32, 6]),
    ] {
        let (xb, pb) = (rng.bf16_bits(r * DIM, 1.0), rng.bf16_bits(r * DIM, 1.0));
        let x = if strided {
            let t: Vec<u16> = (0..DIM * r).map(|k| xb[(k % r) * DIM + k / r]).collect();
            ops::transpose(&bf16_array(&t, &[DIM as i32, r as i32]), &[1, 0]).unwrap()
        } else {
            bf16_array(&xb, &[r as i32, DIM as i32])
        };
        let (mut row, mut seen) = (0usize, Vec::new());
        let y = sum_in_dispatches(&x, (DIM * 2) as u32, |p| {
            let m = p.shape()[0] as usize;
            let seq = 1 + row as u32;
            let mut ring = Ring::new(SLOTS, STRIDE);
            for k in 0..m {
                let (s, i) = (seq + k as u32, row + k);
                ring.write_recv(&pb[i * DIM..(i + 1) * DIM], s, s);
            }
            row += m;
            seen.push(m);
            all_sum_unit(p, &ring.unit(seq, 1_000_000), m as u32)
        })
        .unwrap();
        let reference = ops::add(&x, &bf16_array(&pb, &[r as i32, DIM as i32])).unwrap();
        eval(&[&y, &reference]).unwrap();
        assert_eq!(seen, want, "R = {r}");
        assert_eq!(y.shape(), x.shape(), "R = {r}");
        assert_eq!(mismatches(&bits(&y), &bits(&reference)), 0, "R = {r}");
    }
}

/// (receive slot of seq 50 holds this seq, abort word, poison word before) -> (poison why, stats word counted).
#[test]
fn every_spin_exit_within_one_second() {
    let _gpu = leo_mlx::test::gpu_lock();
    let mut rng = Rng::new(6);
    let xb = rng.bf16_bits(DIM, 1.0);
    let x = bf16_array(&xb, &[DIM as i32]);
    let st = |s: usize| tpc::I_STATS + s;
    let cases = [
        (
            "stale",
            50 - SLOTS as u32,
            0,
            0,
            Some(tpc::WHY_TIMEOUT),
            st(tpc::ST_TIMEOUTS),
        ),
        (
            "poisoned",
            50 - SLOTS as u32,
            0,
            7,
            None,
            st(tpc::ST_ABORTED),
        ),
        ("abort", 50, 1, 0, None, st(tpc::ST_ABORTED)),
        (
            "ahead",
            50 + SLOTS as u32,
            0,
            0,
            Some(tpc::WHY_SKEW),
            st(tpc::ST_SKEW),
        ),
    ];
    for (name, peer_seq, abort, poison, why, stat) in cases {
        let mut ring = Ring::new(SLOTS, STRIDE);
        ring.words[tpc::I_ABORT] = abort;
        ring.words[tpc::I_POISON] = poison;
        ring.write_recv(&xb, peer_seq, 50);
        let w = ring.unit(50, 20_000);
        let t = Instant::now();
        eval(&[&all_sum_unit(&x, &w, 1).unwrap()]).unwrap();
        let took = t.elapsed();
        let s = state(&w);
        assert!(took < Duration::from_secs(1), "{name}: {took:?}");
        assert_ne!(s[stat], 0, "{name}: stats word {stat}");
        if let Some(why) = why {
            assert_eq!(s[tpc::I_POISON_WHY], why, "{name}: poison why");
            assert_eq!(s[tpc::I_POISON], 50, "{name}: poison seq");
        }
    }
}

/// 4 messages from seq 50, the third (seq 52) missing: its spin times out and poisons the window with seq 52.
#[test]
fn a_missing_message_of_a_block_poisons_with_its_seq() {
    let _gpu = leo_mlx::test::gpu_lock();
    let mut rng = Rng::new(7);
    let xb = rng.bf16_bits(4 * DIM, 1.0);
    let x = bf16_array(&xb, &[4, DIM as i32]);
    let mut ring = Ring::new(SLOTS, STRIDE);
    for k in [0usize, 1, 3] {
        let s = 50 + k as u32;
        ring.write_recv(&xb[k * DIM..(k + 1) * DIM], s, s);
    }
    let w = ring.unit(50, 20_000);
    let t = Instant::now();
    eval(&[&all_sum_unit(&x, &w, 4).unwrap()]).unwrap();
    let took = t.elapsed();
    let s = state(&w);
    assert!(took < Duration::from_secs(1), "{took:?}");
    assert_ne!(s[tpc::I_STATS + tpc::ST_TIMEOUTS], 0);
    assert_eq!(s[tpc::I_POISON_WHY], tpc::WHY_TIMEOUT);
    assert_eq!(s[tpc::I_POISON], 52);
}
