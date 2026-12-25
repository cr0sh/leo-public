//! How many drafts of a block to verify, from what the draft itself tells: the chance that each row is accepted, and
//! the leading run of rows worth verifying; and by how many streams share a call, how deep to draft and what is worth a
//! row ([`Rule`]). Which requests use it is the cycle's choice (`super`, "Drafting by survival").
//!
//! **The estimate.** pi_j, the chance that draft j (from 1) is accepted once the drafts before it were, is a logistic
//! function ([`ESTIMATE`]) of the top log-probability lp_j of its row and of the checkpoint's confidence head h_j. Both
//! are known before draft j is drawn. The survival S_j = pi_1 .. pi_j is the chance that rows 1 to j are all accepted.
//!
//! **The rule.** Row 1 is always verified, row j while S_j is at least its threshold, up to the *first* row that fails.
//! The width is therefore a stopping time: whether row j is verified depends on the drafts before it only, never on
//! draft j itself, and so the emitted tokens keep the target's distribution. Counting the rows that pass instead would
//! break that: with thresholds that differ, a later row can pass behind one that failed, and its survival depends on
//! the failed row's draft (`tests::distribution` shows both). The thresholds may depend on the number of streams of the
//! call that drafts the block, which is known before any of its drafts, but not on what those streams draft or accept.
//!
//! The rule runs on the GPU (`leo_draft_width`), as today's keep count does: both ranks take the same bits from the
//! same kernel, and no host library's `exp` or `log` enters.
//!
//! **The constants** were fitted on 2026-12-24 to 12 recorded requests (thinking on, T 1.0, top_p 0.95, blocks of depth
//! 4 at every position; `leo-rank probe spec-policy`, docs/dspark.md section 5). Other sampling settings and the blocks
//! of depth 3 use the same ones; that may cost speed, never exactness.

use anyhow::Result;
use leo_mlx::Array;

use crate::kernels::draft_stage::StageKernels;

/// The depth of a block that a call of one stream drafts, and of those the constants were fitted to.
pub const DEPTH: usize = 4;

/// The depth of the blocks that a call of several streams drafts.
pub const GROUP_DEPTH: usize = 3;

/// c0 .. c5 of logit pi_j = c0 + c1 f + c2 max(f, 0) + c3 [j = 2] + c4 [j ≥ 3] + c5 h, with f = lp − ln(1 − e^lp) for
/// lp ≤ −1e-6, clipped to −4 .. 12, and the head's logit h clipped to −8 .. 12.
#[allow(clippy::excessive_precision)] // the fit's f64 values
pub const ESTIMATE: [f32; 6] = [
    -0.1189904356748012,
    0.21964817210456886,
    0.11088426207831506,
    -0.10372486481515958,
    -0.14297025745074465,
    0.7439124843013022,
];

/// The least survival rows 2, 3 and 4 of a block that a call of one stream drafts are verified at.
pub const ALONE: [f32; DEPTH - 1] = [0.51, 0.265, 0.3025];

/// The rule of a block, fixed by the call that drafts it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// The call has one stream.
    Alone,
    /// It has this many, whatever each of them does in it.
    Group(usize),
}

impl Rule {
    /// The rule of the blocks that a call of `streams` streams drafts.
    pub fn of(streams: usize) -> Self {
        match streams {
            0 | 1 => Self::Alone,
            n => Self::Group(n),
        }
    }

    pub fn depth(self) -> usize {
        match self {
            Self::Alone => DEPTH,
            Self::Group(_) => GROUP_DEPTH,
        }
    }

    /// The least survival each row from the second on is verified at. One for the whole block in a group: a row costs the
    /// call the same time whichever it is, and that time is worth more tokens the more streams wait for it.
    pub fn thresholds(self) -> Vec<f32> {
        match self {
            Self::Alone => ALONE.to_vec(),
            Self::Group(n) => vec![(0.1 + 0.08 * n as f64).min(0.6) as f32; GROUP_DEPTH - 1],
        }
    }
}

/// The survival f32 [K] and the width i32 [1] (1 ..= K) of a block of K = `thresholds.len() + 1` rows with top
/// log-probabilities `lp` and confidence-head logits `head`, f32 [K] each. Lazy, one dispatch.
pub(crate) fn width(
    k: &StageKernels,
    lp: &Array,
    head: &Array,
    thresholds: &[f32],
) -> Result<(Array, Array)> {
    k.width(lp, head, &ESTIMATE, thresholds)
}

#[cfg(test)]
pub(crate) mod tests;
