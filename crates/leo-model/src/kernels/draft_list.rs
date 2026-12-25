//! The kernels of a draft block whose rows are drawn from a short list of entries (`dspark::shortlist`,
//! `kernels/leo/draft_list/`): the head on rows by id ([`ListKernels::head`]), then for the block's R rows of logits
//! the [`PICKS`] best entries of each row ([`ListKernels::pick`]) and the R dependent draws from those and the
//! [`SUCCESSORS`] likeliest successors of the token before ([`ListKernels::draw`]). [`successors`] computes that table at
//! load.

use anyhow::{Context, Result, anyhow, ensure};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, TArg, eval, ops};

use super::def::{KernelDef, Launch, Spec, check_tensor, int_template, kernel_file};
use super::dspark_draft::DraftKernels;

/// The entries of a row picked from its logits.
pub(crate) const PICKS: i32 = 256;
/// The successors of a token.
pub(crate) const SUCCESSORS: usize = 64;
/// `leo_list_keep`: 16 entries of each of 64 chunks of 32-position tiles.
const CHUNKS: i32 = 64;
const KEPT: i32 = CHUNKS * 16;

const HEADER: Option<(&str, &str)> = Some(kernel_file!("leo/draft_list/draft_list.h"));

const HEAD: KernelDef = KernelDef {
    name: "leo_list_head",
    inputs: &["x", "w", "ids"],
    outputs: &["y"],
    source: kernel_file!("leo/draft_list/head.metal"),
    header: None,
};
const KEEP: KernelDef = KernelDef {
    name: "leo_list_keep",
    inputs: &["z", "bias"],
    outputs: &["keys", "places", "bad"],
    source: kernel_file!("leo/draft_list/keep.metal"),
    header: HEADER,
};
const PICK: KernelDef = KernelDef {
    name: "leo_list_pick",
    inputs: &["keys", "places", "z", "ids"],
    outputs: &["pick_place", "pick_id", "pick_z"],
    source: kernel_file!("leo/draft_list/pick.metal"),
    header: HEADER,
};
const DRAW: KernelDef = KernelDef {
    name: "leo_list_draw",
    inputs: &[
        "z",
        "pick_place",
        "pick_id",
        "pick_z",
        "bad",
        "succ",
        "place",
        "e",
        "w",
        "anchor",
        "u",
        "params",
    ],
    outputs: &["x", "lp", "q"],
    source: kernel_file!("leo/draft_list/draw.metal"),
    header: HEADER,
};
const LARGEST: KernelDef = KernelDef {
    name: "leo_list_successors",
    inputs: &["s"],
    outputs: &["keys", "ids", "count"],
    source: kernel_file!("leo/draft_list/successors.metal"),
    header: HEADER,
};

/// What the positions of a row of logits stand for: the ids of a list of N, or every id of the vocabulary (N = V).
#[derive(Clone, Copy)]
pub(crate) struct Positions<'a> {
    /// u32 [N]: the id at each position; None when positions are ids.
    pub ids: Option<&'a Array>,
    /// f32 [N]: the mean Markov bias at each position.
    pub bias: &'a Array,
}

/// The tables of a list by token id, the same for every list of the vocabulary but `place`.
#[derive(Clone, Copy)]
pub(crate) struct Tables<'a> {
    /// u32 [V, 64]: [`successors`].
    pub successors: &'a Array,
    /// u32 [V]: an id's position in the list, u32::MAX outside it.
    pub place: &'a Array,
    /// The Markov embedding and head bf16 [V, W].
    pub markov: (&'a Array, &'a Array),
}

/// The picks of R rows: u32 [R, 256] positions and ids, f32 [R, 256] logits, and u32 [R, 64] the chunks with a score
/// that is not finite.
pub(crate) struct Picks {
    pub place: Array,
    pub id: Array,
    pub z: Array,
    pub bad: Array,
}

/// The draws of R rows.
pub(crate) struct Draws {
    /// u32 [R].
    pub tokens: Array,
    /// f32 [R]: each row's top log-probability over its entries.
    pub top: Array,
    /// f32 [R, V]: the distribution each draft was drawn from.
    pub q: Array,
}

/// The kernels of a listed block.
pub(crate) struct ListKernels {
    head: MetalKernel,
    keep: MetalKernel,
    pick: MetalKernel,
    draw: MetalKernel,
}

fn threads(n: i32) -> Result<u32> {
    Ok(u32::try_from(n)?)
}

impl ListKernels {
    pub fn new() -> Result<Self> {
        Ok(Self {
            head: HEAD.build()?,
            keep: KEEP.build()?,
            pick: PICK.build()?,
            draw: DRAW.build()?,
        })
    }

    /// `DraftKernels::head` of the rows x [.., R, K] on the rows `ids` u32 [N] of w bf16 [V, K]: f32 [R, N], each value
    /// with that call's bits.
    pub fn head(&self, x: &Array, w: &Array, ids: &Array) -> Result<Array> {
        let (n, k) = (ids.shape()[0], w.shape()[1]);
        let total: i32 = x.shape().iter().product();
        let rows = total / k;
        ensure!(
            k % 64 == 0 && x.shape().last() == Some(&k) && (1..=16).contains(&rows),
            "listed head input {:?} for rows of {k}",
            x.shape()
        );
        let launch = Launch {
            template: int_template([("N", n), ("K", k), ("NQ", rows)]),
            grid: [threads((n * 16 + 63) / 64 * 64)?, 1, 1],
            threadgroup: [64, 1, 1],
            outputs: vec![(vec![rows, n], Dtype::F32)],
        };
        let x = ops::astype(x, Dtype::F32)?;
        Ok(launch.call(&self.head, &[&x, w, ids])?.remove(0))
    }

    /// The picks of the logits z f32 [R, N]: per row the 16 best of each chunk, then the best 256 of those, by logit
    /// plus mean bias (then the lower position).
    pub fn pick(&self, z: &Array, p: Positions<'_>) -> Result<Picks> {
        let s = z.shape();
        // from here on the chunks keep at least as many as are picked: 16 of every 32 positions
        ensure!(
            s.len() == 2 && s[1] >= 2 * PICKS,
            "logits {s:?} to pick from"
        );
        let (r, n) = (s[0], s[1]);
        let keep = Spec {
            inputs: vec![(s.clone(), Dtype::F32), (vec![n], Dtype::F32)],
            template: int_template([("N", n)]),
            grid: [32, threads(CHUNKS)?, threads(r)?],
            threadgroup: [32, 1, 1],
            outputs: vec![
                (vec![r, KEPT], Dtype::U32),
                (vec![r, KEPT], Dtype::U32),
                (vec![r, CHUNKS], Dtype::U32),
            ],
        };
        let [keys, places, bad]: [Array; 3] = keep
            .call(&self.keep, &[z, p.bias])?
            .try_into()
            .map_err(|_| anyhow!("list keep: outputs"))?;
        let none = Array::from_slice(&[0u32; 8], &[8]);
        let mut template = int_template([("N", n)]);
        template.push(("ALL", TArg::Bool(p.ids.is_none())));
        let ids = p.ids.unwrap_or(&none);
        let pick = Spec {
            inputs: vec![
                (vec![r, KEPT], Dtype::U32),
                (vec![r, KEPT], Dtype::U32),
                (s, Dtype::F32),
                (vec![if p.ids.is_some() { n } else { 8 }], Dtype::U32),
            ],
            template,
            grid: [threads(KEPT)?, threads(r)?, 1],
            threadgroup: [threads(KEPT)?, 1, 1],
            outputs: vec![
                (vec![r, PICKS], Dtype::U32),
                (vec![r, PICKS], Dtype::U32),
                (vec![r, PICKS], Dtype::F32),
            ],
        };
        let [place, id, z]: [Array; 3] = pick
            .call(&self.pick, &[&keys, &places, z, ids])?
            .try_into()
            .map_err(|_| anyhow!("list pick: outputs"))?;
        Ok(Picks { place, id, z, bad })
    }

    /// The drafts of the rows z f32 [R, N] behind `anchor` (u32 [1]), row j drawn at `uniforms[j]` from its picks and
    /// the successors of the token before it. `listed`: positions are places of the list, not ids.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &self,
        z: &Array,
        picks: &Picks,
        listed: bool,
        t: Tables<'_>,
        anchor: &Array,
        uniforms: &[f32],
        (temperature, top_p): (f32, f32),
    ) -> Result<Draws> {
        let (s, (e, w)) = (z.shape(), t.markov);
        let (r, n) = (s[0], s[1]);
        let (v, width) = (w.shape()[0], w.shape()[1]);
        ensure!(
            uniforms.len() == r as usize && width % 64 == 0 && (listed || n == v),
            "a listed draw of {r} rows with {} uniforms, {n} of {v} tokens",
            uniforms.len()
        );
        for (what, a, shape, dt) in [
            ("anchor", anchor, vec![1], Dtype::U32),
            ("bad", &picks.bad, vec![r, CHUNKS], Dtype::U32),
            (
                "successors",
                t.successors,
                vec![v, SUCCESSORS as i32],
                Dtype::U32,
            ),
            ("place", t.place, vec![v], Dtype::U32),
            ("embedding", e, vec![v, width], Dtype::BF16),
            ("head", w, vec![v, width], Dtype::BF16),
        ] {
            check_tensor(what, a, &shape, dt).context("leo_list_draw")?;
        }
        let u = Array::from_slice(uniforms, &[r]);
        let params = Array::from_slice(&[temperature, top_p], &[2]);
        let mut template = int_template([("R", r), ("N", n), ("V", v), ("W", width)]);
        template.push(("ALL", TArg::Bool(!listed)));
        let out = self.draw.call(&KernelCall {
            inputs: &[
                z,
                &picks.place,
                &picks.id,
                &picks.z,
                &picks.bad,
                t.successors,
                t.place,
                e,
                w,
                anchor,
                &u,
                &params,
            ],
            template: &template,
            grid: [1024, 1, 1],
            threadgroup: [1024, 1, 1],
            out_shapes: &[&[r], &[r], &[r, v]],
            out_dtypes: &[Dtype::U32, Dtype::F32, Dtype::F32],
            // the zeros of q
            init_value: Some(0.0),
        })?;
        let [tokens, top, q]: [Array; 3] =
            out.try_into().map_err(|_| anyhow!("list draw: outputs"))?;
        Ok(Draws { tokens, top, q })
    }
}

/// The slots of a row in `leo_list_successors`: 64, and more scores equal to the 64th.
const CAP: usize = 128;

/// The table of successors, row after row: for each token t the 64 ids v with the largest Markov score M_v · E_t, largest
/// first, equal ones by id. `e` / `m` bf16 [V, W]: the Markov embedding and head; the scores are the sampling loop's.
pub(crate) fn successors(k: &DraftKernels, e: &Array, m: &Array) -> Result<Vec<u32>> {
    /// Tokens of one head call, and calls evaluated together.
    const BATCH: i32 = 16;
    const CALLS: usize = 32;
    let (v, w) = (e.shape()[0], e.shape()[1]);
    ensure!(v >= SUCCESSORS as i32, "successors in {v} tokens");
    let largest = LARGEST.build()?;
    let mut table = Vec::with_capacity(v as usize * SUCCESSORS);
    let starts: Vec<i32> = (0..v).step_by(BATCH as usize).collect();
    for some in starts.chunks(CALLS) {
        let calls = some
            .iter()
            .map(|&a| {
                let b = (a + BATCH).min(v);
                let s = k.head(&ops::slice(e, &[a, 0], &[b, w], &[1, 1])?, m)?;
                let r = b - a;
                let spec = Spec {
                    inputs: vec![(vec![r, v], Dtype::F32)],
                    template: int_template([("V", v), ("CAP", CAP as i32)]),
                    grid: [1024, threads(r)?, 1],
                    threadgroup: [1024, 1, 1],
                    outputs: vec![
                        (vec![r, CAP as i32], Dtype::U32),
                        (vec![r, CAP as i32], Dtype::U32),
                        (vec![r], Dtype::U32),
                    ],
                };
                Ok((s.clone(), spec.call(&largest, &[&s])?))
            })
            .collect::<Result<Vec<_>>>()?;
        eval(&calls.iter().flat_map(|c| &c.1).collect::<Vec<_>>())?;
        for (scores, found) in &calls {
            let [keys, ids, count] = [&found[0], &found[1], &found[2]].map(|a| a.to_vec::<u32>());
            let (keys, ids) = (keys?, ids?);
            for (j, n) in count?.into_iter().enumerate() {
                let n = n as usize;
                ensure!(n >= SUCCESSORS, "{n} successors from the 64th on");
                if n > CAP {
                    // many scores equal the 64th: the kernel has no room for them
                    table.extend(largest_of(&row(scores, j as i32)?));
                    continue;
                }
                let at = j * CAP..j * CAP + n;
                let mut found: Vec<(u32, u32)> = keys[at.clone()]
                    .iter()
                    .map(|k| !k)
                    .zip(ids[at].iter().copied())
                    .collect();
                found.sort_unstable();
                table.extend(found[..SUCCESSORS].iter().map(|f| f.1));
            }
        }
    }
    Ok(table)
}

/// Row j of scores f32 [R, V].
fn row(scores: &Array, j: i32) -> Result<Vec<f32>> {
    let v = scores.shape()[1];
    let r = ops::contiguous(&ops::slice(scores, &[j, 0], &[j + 1, v], &[1, 1])?)?;
    eval(&[&r])?;
    r.to_vec::<f32>()
}

/// The ids of the 64 largest scores, largest first, equal ones by id.
fn largest_of(scores: &[f32]) -> Vec<u32> {
    let mut ids: Vec<u32> = (0..scores.len() as u32).collect();
    ids.sort_by(|&a, &b| {
        scores[b as usize]
            .total_cmp(&scores[a as usize])
            .then(a.cmp(&b))
    });
    ids.truncate(SUCCESSORS);
    ids
}

#[cfg(test)]
pub(crate) mod tests;
