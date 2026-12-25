//! The shortlist: which tokens the draft of a sampled request that runs alone considers, in two steps.
//!
//! **The list.** The draft's head scores only the [`SIZE`] ids at the front of a fixed order, which holds the control
//! tokens and the most frequent tokens of code and English text (`shortlist/README.md`). Text in another script would
//! lose most of its drafts to that, so a block whose request has [`MISSES`] of its last [`WINDOW`] tokens outside the
//! list scores the whole vocabulary ([`Shortlist::rows`]). Its tokens are the cycle's committed ones when the block is
//! encoded, the same on both ranks: the prompt and what earlier steps emitted, not the step that drafts the block.
//!
//! **The late list.** Of the scored logits each draft row takes the 256 best, ranked with the mean Markov bias, before
//! the first draft is drawn. The four dependent draws then run in one dispatch, each on those entries and the 64 tokens
//! the Markov head ranks highest behind the token before it, with their exact logits (`kernels::draft_list`).
//!
//! **Exactness.** Draft j's entries depend on row j's logits, on fixed tables and on the token before it, never on draft
//! j itself. It is drawn from q_j, the sampling distribution over those entries, which is zero elsewhere, and the verify
//! accepts and resamples with that same q_j over the whole vocabulary. So the emitted tokens keep the target's
//! distribution whatever the list holds; a poor list costs accepted drafts only (`tests::distribution`).
//!
//! **Tables,** computed at load from the checkpoint's Markov head, the same bytes on both ranks, which compare
//! [`Shortlist::digest`] before they serve: each token's successors u32 [V, 64], the mean bias f32 [V] and the places of the
//! list, 35 MB in all. The head's rows are read by id from the whole head, which the resident weights hold; a rank that
//! loads files instead keeps the whole head, 1.3 GB, beside its half.

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, eval, ops};
use sha2::{Digest, Sha256};

use crate::kernels::draft_list::{Draws, ListKernels, Positions, SUCCESSORS, Tables};

/// The tokens of the list.
pub(crate) const SIZE: usize = 49_152;
/// The vocabulary the order was made for.
const VOCAB: usize = 129_280;
/// A block scores the whole vocabulary when at least [`MISSES`] of the last [`WINDOW`] known tokens are not on the list.
const WINDOW: usize = 64;
const MISSES: usize = 3;
/// The temperature it was measured at (docs/dspark.md): a higher one spreads a row's distribution over more tokens than
/// its entries.
const MAX_TEMPERATURE: f32 = 1.0;

/// Ids (u32) and weights (f32), little endian: the list, then the other tokens with a weight.
static ORDER: &[u8] = include_bytes!("shortlist/order.bin");

/// The tokens a block's head scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rows {
    /// The list's.
    List,
    /// All: the request writes tokens the list lacks.
    Vocabulary,
}

/// The head's rows for a request whose committed tokens are `history`; `listed`: the list by token.
fn rows(listed: &[bool], history: &[u32]) -> Rows {
    let missed = |t: &&u32| !listed.get(**t as usize).copied().unwrap_or(false);
    match history.iter().rev().take(WINDOW).filter(missed).count() >= MISSES {
        true => Rows::Vocabulary,
        false => Rows::List,
    }
}

/// The entries of [`ORDER`].
fn order() -> impl Iterator<Item = (u32, f32)> {
    ORDER.as_chunks::<8>().0.iter().map(|b| {
        let [a, b] = [[b[0], b[1], b[2], b[3]], [b[4], b[5], b[6], b[7]]];
        (u32::from_le_bytes(a), f32::from_le_bytes(b))
    })
}

/// The list and its tables on one rank.
pub struct Shortlist {
    /// By token: whether the list holds it.
    listed: Vec<bool>,
    kernels: ListKernels,
    /// The whole head bf16 [V, dim].
    head: Array,
    /// u32 [SIZE / ranks]: the ids this rank scores.
    own: Array,
    /// u32 [SIZE]: the ids as the ranks' logits are joined.
    ids: Array,
    /// u32 [V]: an id's place among them, u32::MAX for the others.
    place: Array,
    /// f32 [V]: the mean Markov bias by id, and f32 [SIZE] in the joined order.
    bias: Array,
    bias_listed: Array,
    /// u32 [V, 64].
    successors: Array,
    digest: [u8; 32],
}

/// The mean Markov bias of every token v: M_v · (Σ_a f_a E_a / Σ_a f_a), in f64, rounded once. `e` and `m` hold rows of
/// `width` values.
fn mean_bias(e: &[f32], m: &[f32], width: usize, weights: &[(u32, f32)]) -> Vec<f32> {
    let mut mean = vec![0f64; width];
    let mut all = 0f64;
    for &(t, f) in weights {
        let (at, f) = (t as usize * width, f64::from(f));
        for (sum, &x) in mean.iter_mut().zip(&e[at..at + width]) {
            *sum += f * f64::from(x);
        }
        all += f;
    }
    mean.iter_mut().for_each(|x| *x /= all);
    m.chunks_exact(width)
        .map(|row| {
            let dot: f64 = row.iter().zip(&mean).map(|(&a, b)| f64::from(a) * b).sum();
            dot as f32
        })
        .collect()
}

impl Shortlist {
    /// Whether the order is one of a vocabulary of `vocab` tokens.
    pub(crate) fn fits(vocab: usize) -> bool {
        vocab == VOCAB
    }

    /// Whether requests sampled at this temperature draft from the list, whatever their top_p.
    pub(crate) fn takes(temperature: f32) -> bool {
        temperature <= MAX_TEMPERATURE
    }

    /// The list for rank `rank` of `size`, on the whole head bf16 [V, dim], the Markov embedding and head bf16 [V, W] and
    /// the `table` of their successors.
    pub(crate) fn new(
        table: Vec<u32>,
        head: Array,
        (e, m): (&Array, &Array),
        rank: usize,
        size: usize,
    ) -> Result<Self> {
        ensure!(
            head.shape()[0] as usize == VOCAB
                && e.shape() == m.shape()
                && e.shape()[0] as usize == VOCAB
                && table.len() == VOCAB * SUCCESSORS,
            "a shortlist of {VOCAB} tokens for a head {:?}, a Markov head {:?} and {} successors",
            head.shape(),
            m.shape(),
            table.len()
        );
        ensure!(
            rank < size && SIZE.is_multiple_of(size),
            "a list of {SIZE} tokens on rank {rank} of {size}"
        );
        let weights: Vec<(u32, f32)> = order().collect();
        let list: Vec<u32> = weights[..SIZE].iter().map(|w| w.0).collect();
        // rank r scores the places r, r + size, ..; the gather joins the ranks' parts
        let part = |r: usize| list[r..].iter().step_by(size).copied();
        let joined: Vec<u32> = (0..size).flat_map(part).collect();
        let own: Vec<u32> = part(rank).collect();
        let mut listed = vec![false; VOCAB];
        let mut place = vec![u32::MAX; VOCAB];
        for (p, &t) in joined.iter().enumerate() {
            listed[t as usize] = true;
            place[t as usize] = p as u32;
        }
        let wide = |a: &Array| -> Result<Vec<f32>> { ops::astype(a, Dtype::F32)?.to_vec::<f32>() };
        let bias = mean_bias(&wide(e)?, &wide(m)?, e.shape()[1] as usize, &weights);
        let mut digest = Sha256::new();
        digest.update(ORDER);
        for t in &table {
            digest.update(t.to_le_bytes());
        }
        for b in &bias {
            digest.update(b.to_le_bytes());
        }
        let bias_listed: Vec<f32> = joined.iter().map(|&t| bias[t as usize]).collect();
        let row = |v: &[u32]| Array::from_slice(v, &[v.len() as i32]);
        let out = Self {
            listed,
            kernels: ListKernels::new()?,
            head,
            own: row(&own),
            ids: row(&joined),
            place: row(&place),
            bias: Array::from_slice(&bias, &[VOCAB as i32]),
            bias_listed: Array::from_slice(&bias_listed, &[SIZE as i32]),
            successors: Array::from_slice(&table, &[VOCAB as i32, SUCCESSORS as i32]),
            digest: digest.finalize().into(),
        };
        eval(&[
            &out.head,
            &out.own,
            &out.ids,
            &out.place,
            &out.bias,
            &out.bias_listed,
            &out.successors,
        ])?;
        Ok(out)
    }

    /// sha256 of the order, the successors and the mean bias: what both ranks must hold alike.
    pub(crate) fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// The tokens the next block's head scores, from the request's committed tokens (prompt and emitted).
    pub(crate) fn rows(&self, history: &[u32]) -> Rows {
        rows(&self.listed, history)
    }

    /// This rank's part of the draft rows' logits over the list: x [.., R, dim] -> f32 [R, SIZE / ranks].
    pub(crate) fn head(&self, x: &Array) -> Result<Array> {
        self.kernels.head(x, &self.head, &self.own)
    }

    /// The drafts of the joined logits z f32 [R, N] of `rows`, behind `anchor` (u32 [1]), on the Markov embedding and head.
    pub(crate) fn draw(
        &self,
        z: &Array,
        rows: Rows,
        markov: (&Array, &Array),
        anchor: &Array,
        uniforms: &[f32],
        sampling: (f32, f32),
    ) -> Result<Draws> {
        let listed = rows == Rows::List;
        let positions = match listed {
            true => Positions {
                ids: Some(&self.ids),
                bias: &self.bias_listed,
            },
            false => Positions {
                ids: None,
                bias: &self.bias,
            },
        };
        let tables = Tables {
            successors: &self.successors,
            place: &self.place,
            markov,
        };
        let picks = self.kernels.pick(z, positions)?;
        self.kernels
            .draw(z, &picks, listed, tables, anchor, uniforms, sampling)
    }
}

#[cfg(test)]
pub(crate) mod tests;
