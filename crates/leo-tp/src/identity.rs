//! The one-Mac collective: every sum is this rank's own partial, and window kernels run in unit mode on a loopback
//! window whose receive slots hold a peer message of bf16 -0.0, so a fused consumer computes f(own + -0.0) =
//! f(own) bit for bit (x + -0.0 = x for every x, -0.0 included) and the fused kernels run unchanged.

use std::sync::atomic::{AtomicU32, Ordering};

use anyhow::{Result, ensure};
use leo_mlx::{Array, ops, tap};

use crate::window::tpc;
use crate::{Collective, UnitWindow, WindowCtx};

/// Bytes between the loopback window's ring slots: a message of up to 8192 bf16 (2048 lines).
const LOOPBACK_SLOT: usize = 32768;
/// Messages of one window kernel dispatch on the loopback window, at most: a fused sum carries one decode message or
/// a verify block of fewer than 5 rows (TpAllSum's dispatches of up to `tpc::MAX_MSGS` never use a window).
pub const LOOPBACK_MSGS: u32 = 8;
/// Poll bound of the loopback window's spins (the transport's MAXPOLLS, about 2 s; the peer message is always there).
const LOOPBACK_MAXPOLLS: u32 = 6_000_000;
/// Two bf16 -0.0 in one data word.
const NEG_ZERO_WORD: u32 = 0x8000_8000;

pub struct Identity {
    rank: usize,
    size: usize,
    seq: AtomicU32,
}

impl Identity {
    /// Rank `rank` of `size` (the shard the caller loaded); nothing is exchanged.
    pub fn new(rank: usize, size: usize) -> Self {
        assert!(rank < size, "rank {rank} outside a group of {size}");
        Self {
            rank,
            size,
            seq: AtomicU32::new(0),
        }
    }
}

impl Collective for Identity {
    fn rank(&self) -> usize {
        self.rank
    }

    fn size(&self) -> usize {
        self.size
    }

    fn sum_partial(&self, x: &Array) -> Result<Array> {
        tap::collective("sum_partial", x, |x| Ok(x.clone()))
    }

    fn all_sum(&self, x: &Array) -> Result<Array> {
        Ok(x.clone())
    }

    /// This rank's rows at its place along axis 0, zeros for the other ranks' (the one-Mac stand-in).
    fn all_gather(&self, x: &Array) -> Result<Array> {
        let shape = x.shape();
        ensure!(!shape.is_empty(), "all_gather of a scalar");
        let zeros = ops::zeros(&shape, x.dtype())?;
        tap::collective("all_gather", x, |x| {
            let parts: Vec<&Array> = (0..self.size)
                .map(|r| if r == self.rank { x } else { &zeros })
                .collect();
            ops::concatenate(&parts, 0)
        })
    }

    /// Nothing is exchanged: the gathers hold zeros for the other ranks.
    fn exchanges(&self) -> bool {
        false
    }

    /// A fresh loopback window for one dispatch of up to `LOOPBACK_MSGS` messages: rings of that many slots of
    /// `LOOPBACK_SLOT` bytes, the receive slots of the dispatch's seqs filled with -0.0 lines. It is freed with the
    /// last kernel that holds it.
    fn window(&self) -> WindowCtx {
        let first = self.seq.fetch_add(LOOPBACK_MSGS, Ordering::Relaxed) + 1;
        let slots = LOOPBACK_MSGS as usize;
        let send = tpc::OFF_RINGS;
        let recv = send + slots * LOOPBACK_SLOT;
        let mut words = vec![0u32; (recv + slots * LOOPBACK_SLOT) / 4];
        words[tpc::I_STATS + tpc::ST_TIMEOUT_FIRST] = u32::MAX; // as the transport initialises it
        let slot = |seq: u32| ((seq - 1) as usize % slots) * LOOPBACK_SLOT;
        for m in 0..LOOPBACK_MSGS {
            let seq = first + m;
            let at = (recv + slot(seq)) / 4;
            for line in words[at..at + LOOPBACK_SLOT / 4].as_chunks_mut::<4>().0 {
                *line = [NEG_ZERO_WORD, seq, NEG_ZERO_WORD, seq];
            }
        }
        let n = i32::try_from(words.len()).expect("window size");
        WindowCtx::Unit(UnitWindow {
            window: Array::from_slice(&words, &[n]),
            seq: first,
            send_off: send as u64,
            recv_off: recv as u64,
            maxpolls: LOOPBACK_MAXPOLLS,
            stride: (LOOPBACK_SLOT / tpc::LINE) as u32,
            slots: LOOPBACK_MSGS,
        })
    }

    /// The loopback cannot fail: every window is fresh and holds its messages.
    fn check(&self) -> Result<()> {
        Ok(())
    }
}
