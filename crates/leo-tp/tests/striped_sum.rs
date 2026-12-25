//! TpAllSum on two links in unit mode (cpp/tp/tpc.metal `tpc_two`): from `dense_min()` rows the first `split(R, 2)`
//! rows go as LL messages in link 0's window and the others as dense messages (the raw row, then the trailer
//! {seq, seq}) in link 1's, received once the slot's arrival word holds the message's seq and the trailer agrees. One
//! Mac, no peer: the receive rings hold the peer's LL lines and dense messages and link 1's arrival words, as the
//! proxies would leave them. Bitwise against MLX's addition and against the LL kernel (`tpc_one`) on the same inputs;
//! each link's send slots and doorbells; an LL / striped / LL sequence on the same windows; every way a dense spin
//! gives up, each within 1 s; and a lost link-1 message caught as ring skew.

mod common;

use std::time::{Duration, Instant};

use common::{Ring, Rng, bf16_array, bits, mismatches, pack_dense, pack_lines, state};
use leo_mlx::{eval, ops};
use leo_tp::{all_sum_unit, all_sum_unit_striped, dense_min, split, tpc};

const DIM: usize = 5120;
const SLOTS: usize = 37;
const STRIDE: usize = 32768;
const FRAMES: u32 = (DIM * 2 / 8 * 16).div_ceil(4096) as u32;

fn shape(r: usize) -> Vec<i32> {
    if r == 1 {
        vec![DIM as i32]
    } else {
        vec![r as i32, DIM as i32]
    }
}

/// Row k's link and seq: rows 0 .. h - 1 on link 0 from seq0, the rest on link 1 from seq1.
fn place(k: usize, h: usize, seq0: u32, seq1: u32) -> (usize, u32) {
    if k < h {
        (0, seq0 + k as u32)
    } else {
        (1, seq1 + (k - h) as u32)
    }
}

/// The peer's row k as the proxies leave it: LL lines in link 0's ring, a raw row and its arrival word in link 1's.
fn receive(rings: &mut [Ring; 2], row: &[u16], l: usize, s: u32) {
    if l == 0 {
        rings[0].write_recv(row, s, s);
    } else {
        rings[1].write_recv_raw(row, s, s);
        rings[1].arrive(s, s);
    }
}

#[test]
fn striped_rows_match_mlx_and_the_ll_kernel() {
    let _gpu = leo_mlx::test::gpu_lock();
    let t = dense_min() as usize;
    let mut rng = Rng::new(11);
    for r in 1..=32 {
        let (seq0, seq1) = (rng.range(1, 1000), rng.range(1, 1000));
        let h = split(r as u32, 2) as usize;
        assert_eq!(h == r, r < t, "R = {r}");
        let (xb, pb) = (rng.bf16_bits(r * DIM, 1.0), rng.bf16_bits(r * DIM, 1.0));
        let (x, peer) = (bf16_array(&xb, &shape(r)), bf16_array(&pb, &shape(r)));
        let mut rings = [Ring::new(SLOTS, STRIDE), Ring::new(SLOTS, STRIDE)];
        for k in 0..r {
            let (l, s) = place(k, h, seq0, seq1);
            receive(&mut rings, &pb[k * DIM..(k + 1) * DIM], l, s);
        }
        let (w0, w1) = (
            rings[0].unit(seq0, 1_000_000),
            rings[1].unit(seq1, 1_000_000),
        );
        let y = all_sum_unit_striped(&x, &w0, &w1, r as u32).unwrap();
        // the LL kernel on the same inputs, every row on one link
        let mut ll = Ring::new(SLOTS, STRIDE);
        for k in 0..r {
            let s = seq0 + k as u32;
            ll.write_recv(&pb[k * DIM..(k + 1) * DIM], s, s);
        }
        let y_ll = all_sum_unit(&x, &ll.unit(seq0, 1_000_000), r as u32).unwrap();
        let reference = ops::add(&x, &peer).unwrap();
        eval(&[&y, &y_ll, &reference]).unwrap();
        assert_eq!(
            mismatches(&bits(&y), &bits(&reference)),
            0,
            "vs MLX, R = {r}"
        );
        assert_eq!(
            mismatches(&bits(&y), &bits(&y_ll)),
            0,
            "vs tpc_one, R = {r}"
        );
        let st = [state(&w0), state(&w1)];
        for k in 0..r {
            let (l, s) = place(k, h, seq0, seq1);
            let row = &xb[k * DIM..(k + 1) * DIM];
            let want = if l == 0 {
                pack_lines(row, s)
            } else {
                pack_dense(row, s)
            };
            assert_eq!(
                rings[l].send_words(&st[l], s, want.len()),
                &want[..],
                "send slot, R = {r}, row {k}"
            );
            for f in 0..FRAMES {
                assert_eq!(
                    st[l][tpc::i_tgdb(s, FRAMES, f)],
                    s,
                    "doorbell, R = {r}, row {k}, frame {f}"
                );
            }
        }
        if h == r {
            assert_eq!(
                st[1], rings[1].words,
                "link 1 untouched below dense_min, R = {r}"
            );
        }
        for (l, s) in st.iter().enumerate() {
            assert_eq!(s[tpc::I_POISON], 0, "poison on window {l}, R = {r}");
        }
    }
}

/// An LL dispatch below `dense_min` rows, a striped one, an LL one, on the same two windows: link 0's seqs run on
/// across all three (30 onward, wrapping the 37-slot ring), link 1's only through the striped one. Each sums right and
/// each message is in its seq's send slot in its link's format.
#[test]
fn ll_striped_ll_in_consecutive_seqs() {
    let _gpu = leo_mlx::test::gpu_lock();
    let t = dense_min() as usize;
    let mut rng = Rng::new(12);
    let mut rings = [Ring::new(SLOTS, STRIDE), Ring::new(SLOTS, STRIDE)];
    let (mut next0, mut next1) = (30u32, 1u32);
    let mut sent: Vec<(usize, u32, Vec<u16>)> = Vec::new();
    for r in [t - 1, 2 * t + 1, 1] {
        let (xb, pb) = (rng.bf16_bits(r * DIM, 1.0), rng.bf16_bits(r * DIM, 1.0));
        let (x, peer) = (bf16_array(&xb, &shape(r)), bf16_array(&pb, &shape(r)));
        let h = split(r as u32, 2) as usize;
        let (seq0, seq1) = (next0, next1);
        for k in 0..r {
            let (l, s) = place(k, h, seq0, seq1);
            receive(&mut rings, &pb[k * DIM..(k + 1) * DIM], l, s);
            sent.push((l, s, xb[k * DIM..(k + 1) * DIM].to_vec()));
        }
        let (w0, w1) = (
            rings[0].unit(seq0, 1_000_000),
            rings[1].unit(seq1, 1_000_000),
        );
        let y = all_sum_unit_striped(&x, &w0, &w1, r as u32).unwrap();
        let reference = ops::add(&x, &peer).unwrap();
        eval(&[&y, &reference]).unwrap();
        assert_eq!(mismatches(&bits(&y), &bits(&reference)), 0, "R = {r}");
        rings[0].update(state(&w0));
        rings[1].update(state(&w1));
        next0 += h as u32;
        next1 += (r - h) as u32;
    }
    let h = split(2 * t as u32 + 1, 2);
    assert_eq!(next0, 30 + (t as u32 - 1) + h + 1);
    assert_eq!(next1, 1 + 2 * t as u32 + 1 - h);
    for (l, s, xb) in &sent {
        let want = if *l == 0 {
            pack_lines(xb, *s)
        } else {
            pack_dense(xb, *s)
        };
        let st = &rings[*l].words;
        assert_eq!(
            rings[*l].send_words(st, *s, want.len()),
            &want[..],
            "link {l} seq {s}"
        );
        for f in 0..FRAMES {
            assert_eq!(
                st[tpc::i_tgdb(*s, FRAMES, f)],
                *s,
                "doorbell, link {l} seq {s}"
            );
        }
    }
    assert_eq!(rings[0].words[tpc::I_POISON], 0);
}

/// One striped dispatch of 4 rows (row 0 LL on link 0 from seq 50; rows 1 .. 3 dense on link 1 from seq 60).
/// `setup` changes link 1's arrival words or a window's control words; every spin leaves within 1 s, and link 0's
/// window holds the expected poison (or none) and stats word.
#[test]
fn every_dense_spin_exit_within_one_second() {
    let _gpu = leo_mlx::test::gpu_lock();
    let r = 4usize.max(dense_min() as usize);
    let h = split(r as u32, 2) as usize;
    assert!(h < r);
    let (seq0, seq1) = (50u32, 60u32);
    let last1 = seq1 + (r - h) as u32 - 1;
    let mut rng = Rng::new(13);
    let xb = rng.bf16_bits(r * DIM, 1.0);
    let x = bf16_array(&xb, &shape(r));
    let st = |s: usize| tpc::I_STATS + s;
    let link1 = 1 << tpc::WHY_LINK_SHIFT;
    type Setup = fn(&mut [Ring; 2], u32);
    // (name, setup (rings, link 1's last seq), poison (seq, why) or none, stats word counted)
    type Case = (&'static str, Setup, Option<(u32, u32)>, usize);
    let cases: [Case; 5] = [
        (
            "link 1 missing",
            |rg, s| rg[1].arrive(s - SLOTS as u32, s),
            Some((last1, tpc::WHY_TIMEOUT | link1)),
            st(tpc::ST_TIMEOUTS),
        ),
        (
            "link 1 ahead",
            |rg, s| rg[1].arrive(s + SLOTS as u32, s),
            Some((last1, tpc::WHY_SKEW | link1)),
            st(tpc::ST_SKEW),
        ),
        (
            "abort on window 1",
            |rg, s| {
                rg[1].arrive(0, s);
                rg[1].words[tpc::I_ABORT] = 1;
            },
            None,
            st(tpc::ST_ABORTED),
        ),
        (
            "abort on window 0",
            |rg, s| {
                rg[1].arrive(0, s);
                rg[0].words[tpc::I_ABORT] = 1;
            },
            None,
            st(tpc::ST_ABORTED),
        ),
        (
            "poison on window 0",
            |rg, s| {
                rg[1].arrive(0, s);
                rg[0].words[tpc::I_POISON] = 7;
            },
            Some((7, 0)),
            st(tpc::ST_ABORTED),
        ),
    ];
    for (name, setup, poison, stat) in cases {
        let mut rings = [Ring::new(SLOTS, STRIDE), Ring::new(SLOTS, STRIDE)];
        for k in 0..r {
            let (l, s) = place(k, h, seq0, seq1);
            receive(&mut rings, &xb[k * DIM..(k + 1) * DIM], l, s);
        }
        setup(&mut rings, last1);
        let (w0, w1) = (rings[0].unit(seq0, 20_000), rings[1].unit(seq1, 20_000));
        let t = Instant::now();
        eval(&[&all_sum_unit_striped(&x, &w0, &w1, r as u32).unwrap()]).unwrap();
        let took = t.elapsed();
        let s = state(&w0);
        assert!(took < Duration::from_secs(1), "{name}: {took:?}");
        assert_ne!(s[stat], 0, "{name}: stats word {stat}");
        match poison {
            Some((seq, why)) => {
                assert_eq!(s[tpc::I_POISON], seq, "{name}: poison seq");
                if why != 0 {
                    assert_eq!(s[tpc::I_POISON_WHY], why, "{name}: poison why");
                }
            }
            None => assert_eq!(s[tpc::I_POISON], 0, "{name}: no poison"),
        }
    }
}

/// A link-1 message lost on the wire (UC does not retransmit): the next one lands in its receive with the right length,
/// so the arrival word holds the lost message's seq while the slot holds the next seq's row. The consumer must see the
/// trailer's seq, poison with ring skew on link 1, and add nothing. Rows 0, 1 LL on link 0 from seq 50; rows 2, 3 dense
/// on link 1 from seq 60, seq 60's slot holding seq 61's message.
#[test]
fn a_lost_link1_message_is_ring_skew_not_a_shifted_row() {
    let _gpu = leo_mlx::test::gpu_lock();
    let r = 4usize.max(dense_min() as usize);
    let h = split(r as u32, 2) as usize;
    assert!(r - h >= 2, "two dense rows");
    let (seq0, seq1) = (50u32, 60u32);
    let mut rng = Rng::new(14);
    let (xb, pb) = (rng.bf16_bits(r * DIM, 1.0), rng.bf16_bits(r * DIM, 1.0));
    let x = bf16_array(&xb, &shape(r));
    let mut rings = [Ring::new(SLOTS, STRIDE), Ring::new(SLOTS, STRIDE)];
    for k in 0..r {
        let (l, s) = place(k, h, seq0, seq1);
        receive(&mut rings, &pb[k * DIM..(k + 1) * DIM], l, s);
    }
    // seq 60's receive got seq 61's message; its arrival word says 60
    let next = &pb[(h + 1) * DIM..(h + 2) * DIM];
    rings[1].write_recv_raw(next, seq1 + 1, seq1);
    rings[1].arrive(seq1, seq1);
    let (w0, w1) = (rings[0].unit(seq0, 20_000), rings[1].unit(seq1, 20_000));
    let t = Instant::now();
    let y = all_sum_unit_striped(&x, &w0, &w1, r as u32).unwrap();
    eval(&[&y]).unwrap();
    let took = t.elapsed();
    let s = state(&w0);
    assert!(took < Duration::from_secs(1), "{took:?}");
    assert_eq!(s[tpc::I_POISON], seq1, "poison seq");
    assert_eq!(
        s[tpc::I_POISON_WHY],
        tpc::WHY_SKEW | 1 << tpc::WHY_LINK_SHIFT,
        "skew on link 1"
    );
    assert_ne!(s[tpc::I_STATS + tpc::ST_SKEW], 0);
    // row h (seq 60) was not summed with the next row
    let shifted = ops::add(
        &bf16_array(&xb[h * DIM..(h + 1) * DIM], &[DIM as i32]),
        &bf16_array(next, &[DIM as i32]),
    )
    .unwrap();
    eval(&[&shifted]).unwrap();
    let got = bits(&y);
    assert_ne!(
        &got[h * DIM..(h + 1) * DIM],
        &bits(&shifted)[..],
        "row {h} summed with the next row"
    );
}
