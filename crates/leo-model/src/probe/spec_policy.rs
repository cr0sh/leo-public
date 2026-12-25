//! What `probe spec-policy` records of one sampled request (its record: `leo-rank`'s `probe::spec_policy`): live verify
//! cycles under a forced schedule, then the draft's blocks at every position of the emitted text.
//!
//! Positions are indices s into the emitted ids. A cycle or block at s has the anchor `ids[s]` and rings through s − 1;
//! its row j (from 1) drafts `ids[s + j]`. `ids[0]` and `ids[1]` come from the activation, so the first is s = 1.
//!
//! **Why the text can be replayed.** Given the emitted token t and what came before it, a verified row's draft was
//! accepted (it was t) with probability min(1, q(t) / p(t)), and a rejected draft x is independent of t, with the law
//! of (q − p)⁺ normalized: P(accept, t) = min(p(t), q(t)), P(x, t) = (q − p)⁺(x) · (p − q)⁺(t) / (1 − A) and
//! P(t) = p(t). So q(t) and p(t) give the accepts, and rows drafted after an x drawn from (q − p)⁺ what a cycle that
//! misses there reads of the rows behind the miss.

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, Dtype, async_eval, eval, ops};
use leo_tp::Collective;
use sha2::{Digest, Sha256};

pub use crate::dspark::Forced;
use crate::dspark::draft::batch::anchors::RingHistory;
use crate::dspark::draft::batch::top_lp;
use crate::dspark::draft::{Draft, Rings};
pub use crate::dspark::probe_replay::ForcedCycle;
use crate::dspark::probe_replay::KeptRows;
use crate::dspark::{Cycle, Limits, sample};
use crate::{Cache, Model};

/// Anchors of one draft pass.
pub const ANCHORS: usize = crate::batch::MAX_BATCH;

/// One anchor in this many is drafted alone as well (`single_A`), from the middle one on.
const SINGLE_EVERY: usize = 25;

/// Passes queued on the GPU before the oldest one's results are read.
const QUEUED: usize = 2;

/// Kept cycles whose position columns are evaluated at once.
const CYCLES: usize = 32;

/// The request's text and what its cycles left for the draft blocks.
pub struct Generation {
    /// The emitted ids and their raw log-probabilities.
    pub ids: Vec<u32>,
    pub logprobs: Vec<f32>,
    /// The cache position of `ids[0]`: the prompt's length.
    first: i64,
    /// The rings after the activation, through `ids[0]`.
    rings: Rings,
    rows: Vec<KeptRows>,
}

impl Generation {
    /// After the activation step, which emitted `ids`: the cycle keeps its committed rows from here on.
    pub fn start(cycle: &mut Cycle, ids: Vec<u32>, logprobs: Vec<f32>) -> Result<Self> {
        let rings = cycle.rings().clone();
        ensure!(
            cycle.records().is_empty() && !ids.is_empty() && ids.len() == logprobs.len(),
            "a generation starts right after the activation"
        );
        cycle.keep_rows()?;
        Ok(Self {
            ids,
            logprobs,
            first: rings.offset() - 1,
            rings,
            rows: vec![],
        })
    }

    /// One verify cycle under `forced`; with `head` its next block also gets the confidence head's logits.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        cycle: &mut Cycle,
        m: &Model,
        d: &Draft,
        cache: &mut Cache,
        lim: &Limits,
        forced: Forced,
        head: bool,
        comm: &dyn Collective,
    ) -> Result<ForcedCycle> {
        let out = cycle.forced_step(m, d, cache, lim, forced, head, comm)?;
        self.rows.extend(cycle.take_rows());
        self.ids.extend(&out.emitted.tokens);
        self.logprobs.extend(&out.emitted.logprobs);
        Ok(out)
    }

    /// Per id its kept (cycle, row), None for the activation's.
    fn kept(&self) -> Result<Vec<Option<(usize, i32)>>> {
        let mut at = vec![None; self.ids.len()];
        for (i, k) in self.rows.iter().enumerate() {
            for r in 0..k.committed {
                let s = usize::try_from(k.at + 1 - self.first)? + r;
                let slot = at.get_mut(s).context("a kept row past the text")?;
                ensure!(slot.is_none(), "two kept rows for id {s}");
                *slot = Some((i, i32::try_from(r)?));
            }
        }
        ensure!(
            at.iter().skip(2).all(Option::is_some),
            "ids without a kept row"
        );
        Ok(at)
    }
}

/// A recorded array.
#[derive(Clone, Debug, PartialEq)]
pub struct Column {
    pub name: String,
    pub shape: Vec<usize>,
    pub values: Values,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Values {
    F32(Vec<f32>),
    I32(Vec<i32>),
}

fn column(name: impl Into<String>, shape: &[usize], values: Vec<f32>) -> Column {
    Column {
        name: name.into(),
        shape: shape.to_vec(),
        values: Values::F32(values),
    }
}

/// A live block drafted again alone: its rows' `lp` and `head`.
pub type LiveRows = [Vec<f32>; 2];

/// The columns of one depth D, n positions: NaN (x: −1) where there is no value.
struct Table {
    n: usize,
    depth: usize,
    /// [n, D] each, by [`ON`].
    on: Vec<Vec<f32>>,
    /// [n, D, D] each (the missed row, the row), by [`OFF`].
    off: Vec<Vec<f32>>,
    off_x: Vec<i32>,
    /// [n, D]
    off_p_x: Vec<f32>,
}

const ON: [&str; 8] = ["base_lp", "lp", "lp2", "ent", "q_t", "p_t", "A", "head"];
/// The first columns of [`ON`] whose rows need only their previous token, as does `head`.
const ON_DRAFT: usize = 4;
const OFF: [&str; 5] = ["q_x", "lp", "lp2", "ent", "head"];

impl Table {
    fn new(n: usize, depth: usize) -> Self {
        let columns = |names: usize, len: usize| vec![vec![f32::NAN; len]; names];
        Self {
            n,
            depth,
            on: columns(ON.len(), n * depth),
            off: columns(OFF.len(), n * depth * depth),
            off_x: vec![-1; n * depth * depth],
            off_p_x: vec![f32::NAN; n * depth],
        }
    }

    fn columns(self) -> Vec<Column> {
        let (n, d) = (self.n, self.depth);
        let mut out: Vec<Column> = ON
            .iter()
            .zip(self.on)
            .map(|(name, v)| column(format!("d{d}.{name}"), &[n, d], v))
            .collect();
        out.push(Column {
            name: format!("d{d}.off.x"),
            shape: vec![n, d, d],
            values: Values::I32(self.off_x),
        });
        out.push(column(format!("d{d}.off.p_x"), &[n, d], self.off_p_x));
        out.extend(
            OFF.iter()
                .zip(self.off)
                .map(|(name, v)| column(format!("d{d}.off.{name}"), &[n, d, d], v)),
        );
        out
    }
}

/// The recorder of a request's draft blocks: the draft, the request's sampling and the key of its own uniforms.
pub struct Anchors<'a> {
    pub draft: &'a Draft,
    pub temperature: f32,
    pub top_p: f32,
    /// Names the request in the uniforms' seeds, which are apart from the request's own random stream.
    pub key: &'a str,
    pub comm: &'a dyn Collective,
}

/// The uniform in [0, 1) of row `row`'s draw behind a miss at row `miss` (at the missed row: the miss's own).
fn uniform(key: &str, s: usize, depth: usize, miss: usize, row: usize) -> f32 {
    let h = Sha256::digest(format!(
        "spec-policy draws\n{key}\n{s} {depth} {miss} {row}"
    ));
    let word = u64::from_le_bytes(h.first_chunk().copied().expect("32 bytes"));
    (word >> 40) as f32 * (1.0 / (1u32 << 24) as f32)
}

/// Entropy (nats) of distributions f32 [N, V]: f32 [N]. A probability's logarithm is taken from at least 2^-24.
fn entropy(q: &Array) -> Result<Array> {
    let one = Array::from_slice(&[1f32], &[]);
    let x = ops::maximum(q, &Array::from_slice(&[f32::EPSILON / 2.0], &[]))?;
    let ln = ops::log1p(&ops::subtract(&x, &one)?)?;
    ops::negative(&ops::sum(&ops::multiply(q, &ln)?, &[1], false)?)
}

/// `a[i, ids[i]]` of a f32 [N, V], ids i32 [N].
fn at(a: &Array, ids: &Array) -> Result<Array> {
    let ids = ops::expand_dims(ids, &[-1])?;
    ops::squeeze(&ops::take_along_axis(a, &ids, 1)?, &[-1])
}

/// The rejected draft of rows q, p f32 [N, V], drawn at u f32 [N] from (q − p)⁺: (x i32 [N], Σ (q − p)⁺ f32 [N]). Where
/// the sum is 0 no draft is ever rejected, and x means nothing.
fn missed(q: &Array, p: &Array, u: &Array) -> Result<(Array, Array)> {
    let w = ops::maximum(&ops::subtract(q, p)?, &Array::from_slice(&[0f32], &[]))?;
    Ok((sample::draw(&w, u)?, ops::sum(&w, &[1], false)?))
}

fn rows(a: &Array, idx: &[usize]) -> Result<Array> {
    let idx: Vec<i32> = idx.iter().map(|&i| i as i32).collect();
    ops::take(a, &Array::from_slice(&idx, &[idx.len() as i32]), 0)
}

/// The rows behind a miss at step `row`: the paths (missed row `path / blocks`, block `path % blocks`) come in this
/// order, so the ones missed before `row` are the first `row * blocks`.
struct Behind {
    row: usize,
    /// By [`OFF`].
    columns: Vec<Array>,
    /// The drafts drawn, i32.
    token: Array,
}

/// A queued pass of blocks of `depth` anchored at the positions `at`.
struct Pass {
    at: Vec<usize>,
    depth: usize,
    /// The rows on the text, by [`ON`].
    on: Vec<Array>,
    /// The rejected drafts: Σ (q − p)⁺, q(x), p(x), x; empty without the rows behind them.
    miss: Vec<Array>,
    behind: Vec<Behind>,
}

/// The text of a generation as the passes take it.
struct Text<'a> {
    g: &'a Generation,
    kept: Vec<Option<(usize, i32)>>,
    history: &'a RingHistory,
}

impl Anchors<'_> {
    /// Every column of `g`: one per position ([n]), then per depth of `depths` its rows on the text ([n, D]) and
    /// behind every miss ([n, D, D]), and for one anchor in [`SINGLE_EVERY`] `A` from a pass of its own. Then, per
    /// (position, depth) of `live`, blocks that cycles verified, each drafted in a pass of its own: the rows' `lp` and
    /// `head` on the text, the live ones bit for bit.
    pub fn record(
        &self,
        g: &Generation,
        depths: &[usize],
        live: &[(usize, usize)],
    ) -> Result<(Vec<Column>, Vec<LiveRows>)> {
        let n = g.ids.len();
        let kept = g.kept()?;
        let mut out = self.positions(g)?;
        let history = self.draft.ring_history(&g.rings, &g.rows)?;
        let text = Text {
            g,
            kept,
            history: &history,
        };
        let anchors: Vec<usize> = (1..n).collect();
        let single: Vec<usize> = anchors
            .iter()
            .copied()
            .filter(|s| s % SINGLE_EVERY == SINGLE_EVERY / 2)
            .collect();
        out.push(Column {
            name: "single.s".into(),
            shape: vec![single.len()],
            values: Values::I32(single.iter().map(|&s| s as i32).collect()),
        });
        let tables = |depths: &mut dyn Iterator<Item = usize>| -> Vec<Table> {
            depths.map(|d| Table::new(n, d)).collect()
        };
        let mut batched = tables(&mut depths.iter().copied());
        self.passes(&text, anchors.chunks(ANCHORS), &mut batched, true)?;
        let mut alone = tables(&mut depths.iter().copied());
        self.passes(&text, single.chunks(1), &mut alone, false)?;
        let column_of = |name: &str| ON.iter().position(|c| *c == name).expect("a column");
        for (table, alone) in batched.into_iter().zip(alone) {
            let depth = table.depth;
            out.extend(table.columns());
            let a = &alone.on[column_of("A")];
            out.push(column(
                format!("d{depth}.single_A"),
                &[single.len(), depth],
                single
                    .iter()
                    .flat_map(|s| &a[s * depth..(s + 1) * depth])
                    .copied()
                    .collect(),
            ));
        }
        let live = live
            .iter()
            .map(|&(s, depth)| {
                let mut table = tables(&mut std::iter::once(depth));
                self.passes(&text, [s].chunks(1), &mut table, false)?;
                let rows =
                    |name: &str| table[0].on[column_of(name)][s * depth..(s + 1) * depth].to_vec();
                Ok([rows("lp"), rows("head")])
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((out, live))
    }

    /// `raw_lp`, and of the p each id was drawn from `p_ent` and `p_top` (NaN for the activation's two). Checks that
    /// every id has the kept row it was drawn from: p > 0, and with T = 1 p over the raw probability is 1 over the
    /// nucleus' mass, in [1, 1 / top_p].
    fn positions(&self, g: &Generation) -> Result<Vec<Column>> {
        let n = g.ids.len();
        let (mut ent, mut top) = (vec![f32::NAN; n], vec![f32::NAN; n]);
        let mut s = 2;
        for cycles in g.rows.chunks(CYCLES) {
            let mut lazy = vec![];
            for k in cycles {
                let count = k.committed as i32;
                let v = k.probs.shape()[1];
                let p = ops::slice(&k.probs, &[0, 0], &[count, v], &[1, 1])?;
                let from = usize::try_from(k.at + 1 - g.first)?;
                let ids: Vec<i32> = g.ids[from..from + k.committed]
                    .iter()
                    .map(|&t| t as i32)
                    .collect();
                let ids = Array::from_slice(&ids, &[count]);
                lazy.push([entropy(&p)?, ops::max(&p, &[1], false)?, at(&p, &ids)?]);
            }
            eval(&lazy.iter().flatten().collect::<Vec<_>>())?;
            for [e, t, p] in &lazy {
                let (e, t, p) = (e.to_vec::<f32>()?, t.to_vec::<f32>()?, p.to_vec::<f32>()?);
                for ((e, t), p) in e.into_iter().zip(t).zip(p) {
                    ensure!(p > 0.0, "id {s} was emitted with p = {p}");
                    if self.temperature == 1.0 {
                        let mass = g.logprobs[s] - p.ln();
                        ensure!(
                            (self.top_p.ln() - 1e-3..1e-3).contains(&mass),
                            "id {s}: p = {p}, its raw log-probability {}: another row's",
                            g.logprobs[s]
                        );
                    }
                    (ent[s], top[s]) = (e, t);
                    s += 1;
                }
            }
        }
        ensure!(s == n.max(2), "{} of {n} ids have a distribution", s);
        Ok(vec![
            column("raw_lp", &[n], g.logprobs.clone()),
            column("p_ent", &[n], ent),
            column("p_top", &[n], top),
        ])
    }

    /// Fills `tables` (one per depth) from a pass of every depth per group of anchors.
    fn passes<'t>(
        &self,
        text: &Text<'_>,
        groups: impl Iterator<Item = &'t [usize]>,
        tables: &mut [Table],
        off: bool,
    ) -> Result<()> {
        let Some(widest) = tables.iter().map(|t| t.depth).max() else {
            return Ok(()); // no depth is recorded
        };
        let mut queued = std::collections::VecDeque::new();
        for at in groups {
            let rings = at
                .iter()
                .map(|&s| text.history.rings(text.g.first + s as i64))
                .collect::<Result<Vec<_>>>()?;
            let p = self.targets(text, at, widest)?;
            for (i, table) in tables.iter_mut().enumerate() {
                let pass = self.pass(text.g, &rings, &p, at, table.depth, off)?;
                queued.push_back((i, pass));
            }
            while queued.len() > QUEUED {
                let (i, pass) = queued.pop_front().expect("not empty");
                self.read(&mut tables[i], pass)?;
            }
        }
        for (i, pass) in queued {
            self.read(&mut tables[i], pass)?;
        }
        Ok(())
    }

    /// The p of the ids that blocks of up to `depth` anchored at the consecutive positions `at` draft: f32 [.., V], row
    /// i that of `ids[at[0] + 1 + i]`, zeros past the text.
    fn targets(&self, text: &Text<'_>, at: &[usize], depth: usize) -> Result<Array> {
        let vocab = self.draft.vocab();
        let zeros = ops::zeros(&[1, vocab], Dtype::F32)?;
        let mut parts = vec![];
        for s in at[0] + 1..=at[at.len() - 1] + depth {
            parts.push(match text.kept.get(s) {
                None => zeros.clone(),
                Some(at) => {
                    let (cycle, r) = at.context("the p of an id of the activation")?;
                    let p = &text.g.rows[cycle].probs;
                    ops::slice(p, &[r, 0], &[r + 1, vocab], &[1, 1])?
                }
            });
        }
        ops::concatenate(&parts.iter().collect::<Vec<_>>(), 0)
    }

    /// Queues one pass of blocks of `depth` anchored at `at`, over `rings` and with the p of [`Anchors::targets`]: its
    /// rows on the text and, with `off`, behind every miss.
    fn pass(
        &self,
        g: &Generation,
        rings: &[Rings],
        p: &Array,
        at_s: &[usize],
        depth: usize,
        off: bool,
    ) -> Result<Pass> {
        let b = at_s.len();
        let anchors: Vec<u32> = at_s.iter().map(|&s| g.ids[s]).collect();
        let pass = self
            .draft
            .anchor_blocks(rings, &anchors, depth, self.comm)?;
        let sampling = (self.temperature, self.top_p);
        let (h, pre) = (&pass.last.0, &pass.last.1);
        let nrows = (b * depth) as i32;
        // on the text: row j (from 0) of the block at s follows ids[s + j] and drafts ids[s + j + 1]; 0 past the end
        let id = |s: usize| g.ids.get(s).copied().unwrap_or(0);
        let row_s: Vec<usize> = at_s
            .iter()
            .flat_map(|&s| (0..depth).map(move |j| s + j))
            .collect();
        let previous: Vec<u32> = row_s.iter().map(|&s| id(s)).collect();
        let target: Vec<i32> = row_s.iter().map(|&s| id(s + 1) as i32).collect();
        let target = Array::from_slice(&target, &[nrows]);
        let on = self.draft.draft_rows(
            &pass.logits,
            (h, pre),
            &Array::from_slice(&previous, &[nrows]),
            sampling,
            None,
        )?;
        let drafted: Vec<usize> = row_s.iter().map(|&s| s - at_s[0]).collect();
        let p = rows(p, &drafted)?;
        let lazy = vec![
            top_lp(&pass.logits)?,
            on.top.clone(),
            on.second.clone(),
            entropy(&on.q)?,
            at(&on.q, &target)?,
            at(&p, &target)?,
            ops::sum(&ops::minimum(&p, &on.q)?, &[1], false)?,
            on.head.clone(),
        ];
        // behind a miss at row i < depth - 1: x_i from (q_i - p_i)+, then the draft's own draws
        let paths: Vec<(usize, usize)> = match off {
            true => (0..depth - 1)
                .flat_map(|i| (0..b).map(move |a| (i, a)))
                .collect(),
            false => vec![],
        };
        let draws = |row: Option<usize>, paths: &[(usize, usize)]| -> Array {
            let u: Vec<f32> = paths
                .iter()
                .map(|&(i, a)| uniform(self.key, at_s[a], depth, i, row.unwrap_or(i)))
                .collect();
            Array::from_slice(&u, &[u.len() as i32])
        };
        let mut miss = vec![];
        let mut behind: Vec<Behind> = vec![];
        if !paths.is_empty() {
            let idx: Vec<usize> = paths.iter().map(|&(i, a)| a * depth + i).collect();
            let (q, p) = (rows(&on.q, &idx)?, rows(&p, &idx)?);
            let (x, total) = missed(&q, &p, &draws(None, &paths))?;
            miss = vec![total, at(&q, &x)?, at(&p, &x)?, x.clone()];
            let mut token: Option<Array> = None;
            for row in 1..depth {
                let active = &paths[..row * b];
                let new = ops::slice(&x, &[((row - 1) * b) as i32], &[(row * b) as i32], &[1])?;
                let previous = match &token {
                    None => new,
                    Some(t) => ops::concatenate(&[t, &new], 0)?,
                };
                let idx: Vec<usize> = active.iter().map(|&(_, a)| a * depth + row).collect();
                let draft = self.draft.draft_rows(
                    &rows(&pass.logits, &idx)?,
                    (&rows(h, &idx)?, &rows(pre, &idx)?),
                    &ops::astype(&previous, Dtype::U32)?,
                    sampling,
                    Some(&draws(Some(row), active)),
                )?;
                let t = draft.token.clone().context("a row without its draw")?;
                let columns = vec![
                    at(&draft.q, &t)?,
                    draft.top,
                    draft.second,
                    entropy(&draft.q)?,
                    draft.head,
                ];
                behind.push(Behind {
                    row,
                    columns,
                    token: t.clone(),
                });
                token = Some(t);
            }
        }
        let mut all: Vec<&Array> = lazy.iter().chain(&miss).collect();
        for r in &behind {
            all.extend(r.columns.iter().chain([&r.token]));
        }
        async_eval(&all)?;
        Ok(Pass {
            at: at_s.to_vec(),
            depth,
            on: lazy,
            miss,
            behind,
        })
    }

    /// Waits for `pass` and writes it into the table of its depth.
    fn read(&self, table: &mut Table, pass: Pass) -> Result<()> {
        let Pass {
            at: at_s,
            depth,
            on: lazy,
            miss,
            behind,
        } = pass;
        let (n, b) = (table.n, at_s.len());
        let mut all: Vec<&Array> = lazy.iter().chain(&miss).collect();
        for r in &behind {
            all.extend(r.columns.iter().chain([&r.token]));
        }
        eval(&all)?;
        self.comm.check()?;

        for (c, a) in lazy.iter().enumerate() {
            let draft_only = c < ON_DRAFT || ON[c] == "head";
            for (r, v) in a.to_vec::<f32>()?.into_iter().enumerate() {
                let (s, j) = (at_s[r / depth], r % depth);
                // base_lp needs no text at all, the draft's rows their previous token, the others the token itself
                if c == 0 || s + j + usize::from(!draft_only) < n {
                    ensure!(v.is_finite(), "{} of row {} at {s}: {v}", ON[c], j + 1);
                    ensure!(
                        ON[c] != "p_t" || v > 0.0,
                        "id {} was emitted with p = {v}",
                        s + j + 1
                    );
                    table.on[c][s * depth + j] = v;
                }
            }
        }
        let [total, q_x, p_x, x] = &miss[..] else {
            return Ok(());
        };
        let total = total.to_vec::<f32>()?;
        let possible = |path: usize| -> Option<(usize, usize)> {
            let (i, s) = (path / b, at_s[path % b]);
            (s + i + 1 < n && total[path] > 0.0).then_some((s, i))
        };
        let (q_x, p_x, x) = (
            q_x.to_vec::<f32>()?,
            p_x.to_vec::<f32>()?,
            x.to_vec::<i32>()?,
        );
        for path in 0..x.len() {
            if let Some((s, i)) = possible(path) {
                ensure!(
                    q_x[path] > p_x[path],
                    "a draft with q {} and p {} was rejected",
                    q_x[path],
                    p_x[path]
                );
                let cell = (s * depth + i) * depth + i;
                table.off_x[cell] = x[path];
                table.off[0][cell] = q_x[path];
                table.off_p_x[s * depth + i] = p_x[path];
            }
        }
        for r in &behind {
            let token = r.token.to_vec::<i32>()?;
            for (c, a) in r.columns.iter().enumerate() {
                for (path, v) in a.to_vec::<f32>()?.into_iter().enumerate() {
                    if let Some((s, i)) = possible(path) {
                        ensure!(v.is_finite(), "{} behind a miss at {s}: {v}", OFF[c]);
                        let cell = (s * depth + i) * depth + r.row;
                        table.off[c][cell] = v;
                        table.off_x[cell] = token[path];
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
