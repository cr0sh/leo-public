//! Shared by the unit-mode tests: random bf16 data, the LL wire format, and ring windows the tests fill and read.
//! tp_helpers.metal is the fused kernels' TpAllSum helper text (as in kernels/fused/*.metal).
#![allow(dead_code)]

use half::bf16;
use leo_mlx::Array;
use leo_tp::{UnitWindow, tpc};

pub const TP_HELPERS: &str = include_str!("tp_helpers.metal");

/// splitmix64 with Box-Muller normals.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [lo, hi).
    pub fn range(&mut self, lo: u32, hi: u32) -> u32 {
        lo + (self.next_u64() % u64::from(hi - lo)) as u32
    }

    fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f32 {
        let (u, v) = (self.unit(), self.unit());
        ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
    }

    /// Bit patterns of `n` random bf16 values (standard normal times `scale`).
    pub fn bf16_bits(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n)
            .map(|_| bf16::from_f32(self.normal() * scale).to_bits())
            .collect()
    }
}

pub fn bf16_array(bits: &[u16], shape: &[i32]) -> Array {
    let v: Vec<bf16> = bits.iter().map(|&b| bf16::from_bits(b)).collect();
    Array::from_slice(&v, shape)
}

pub fn bits(a: &Array) -> Vec<u16> {
    a.to_vec::<bf16>()
        .unwrap()
        .into_iter()
        .map(bf16::to_bits)
        .collect()
}

/// LL lines {d0, seq, d1, seq} of a bf16 message (4 words per line).
pub fn pack_lines(bits: &[u16], seq: u32) -> Vec<u32> {
    assert_eq!(bits.len() % 4, 0);
    bits.as_chunks::<4>()
        .0
        .iter()
        .flat_map(|q| {
            let w = |a: u16, b: u16| u32::from(a) | (u32::from(b) << 16);
            [w(q[0], q[1]), seq, w(q[2], q[3]), seq]
        })
        .collect()
}

/// A dense message of a bf16 row: its raw words (two elements per word, little-endian), then the trailer {seq, seq}.
pub fn pack_dense(bits: &[u16], seq: u32) -> Vec<u32> {
    assert_eq!(bits.len() % 4, 0);
    let mut w: Vec<u32> = bits
        .as_chunks::<2>()
        .0
        .iter()
        .map(|q| u32::from(q[0]) | (u32::from(q[1]) << 16))
        .collect();
    w.extend([seq, seq]);
    w
}

pub fn mismatches<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

/// Control pages + a send and a receive ring of `slots` slots of `slot` bytes, as host words (the tests' copy of
/// the window; the kernels write the array made from it).
pub struct Ring {
    pub words: Vec<u32>,
    pub slots: usize,
    pub slot: usize,
}

impl Ring {
    pub fn new(slots: usize, slot: usize) -> Self {
        let mut words = vec![0u32; (tpc::OFF_RINGS + 2 * slots * slot) / 4];
        words[tpc::I_STATS + tpc::ST_TIMEOUT_FIRST] = u32::MAX; // as the transport initialises it
        Self { words, slots, slot }
    }

    pub fn send_off(&self) -> usize {
        tpc::OFF_RINGS
    }

    pub fn recv_off(&self) -> usize {
        tpc::OFF_RINGS + self.slots * self.slot
    }

    fn slot_word(&self, base: usize, seq: u32) -> usize {
        (base + (seq as usize - 1) % self.slots * self.slot) / 4
    }

    /// The peer's message `seq` into the receive slot of seq `slot_of`.
    pub fn write_recv(&mut self, bits: &[u16], seq: u32, slot_of: u32) {
        let at = self.slot_word(self.recv_off(), slot_of);
        let lines = pack_lines(bits, seq);
        self.words[at..at + lines.len()].copy_from_slice(&lines);
    }

    /// The peer's dense message `seq` (raw words, then the trailer {seq, seq}) into the receive slot of seq `slot_of`,
    /// without its arrival word.
    pub fn write_recv_raw(&mut self, bits: &[u16], seq: u32, slot_of: u32) {
        let at = self.slot_word(self.recv_off(), slot_of);
        let words = pack_dense(bits, seq);
        self.words[at..at + words.len()].copy_from_slice(&words);
    }

    /// The arrival word of the receive slot of seq `slot_of`, as the proxy of the dense link stores it on reaping a
    /// recv CQE: the message's seq.
    pub fn arrive(&mut self, seq: u32, slot_of: u32) {
        let slot = (slot_of as usize - 1) % self.slots;
        self.words[tpc::I_ARR + slot] = seq;
    }

    /// The window array for a dispatch starting at `seq`.
    pub fn unit(&self, seq: u32, maxpolls: u32) -> UnitWindow {
        UnitWindow {
            window: Array::from_slice(&self.words, &[self.words.len() as i32]),
            seq,
            send_off: self.send_off() as u64,
            recv_off: self.recv_off() as u64,
            maxpolls,
            stride: (self.slot / tpc::LINE) as u32,
            slots: self.slots as u32,
        }
    }

    /// Message `seq`'s `words` words of the send ring, in `state` (the window read back).
    pub fn send_words<'a>(&self, state: &'a [u32], seq: u32, words: usize) -> &'a [u32] {
        let at = self.slot_word(self.send_off(), seq);
        &state[at..at + words]
    }

    /// Takes the window as a dispatch left it (`state`), for the next dispatch on the same rings.
    pub fn update(&mut self, state: Vec<u32>) {
        assert_eq!(state.len(), self.words.len());
        self.words = state;
    }
}

/// The window's words as the kernels left them.
pub fn state(w: &UnitWindow) -> Vec<u32> {
    w.window.to_vec::<u32>().unwrap()
}
