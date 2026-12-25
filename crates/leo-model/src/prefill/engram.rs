//! Prefill Engram stage: oMLX's Engram on a chunk of L rows (docs/kernels-prefill.md, "Engram (prefill)";
//! `omlx:patches/deepseek_v41/engram.py` `NgramHash.__call__`, `Engram.__call__`; `storage.py` `dedupe_tuple_ids`,
//! `DiskEngramEmbedding`).
//!
//! - The host n-gram hash of the whole chunk ([`ngram_hash`], a port of `NgramHash.__call__` for one request, with
//!   its image mask): compressed ids (-1 at masked positions), the history from cache slot 6 of layer 0, the rolling
//!   xor of the multiplied lookback, modulo each head's prime, plus the table offsets.
//! - Per Engram layer, read ahead of the layer ([`PrefillEngram::read`]): the chunk's 24-id tuples deduplicated
//!   (`np.unique(axis=0)`, only when some repeat) and their rows read from the SSD table
//!   (`leo_tp::engram::EngramRows`, on MLX's CPU stream), taken from the staging [`PrefillEngram::stage`] read them
//!   into earlier where they are ready (`leo_tp::engram::EngramStager`). At the layer ([`PrefillEngram::apply`]): the
//!   rows decoded to bf16, the **full** `wkv` (fp8 act-quant, MXFP8 `quantized_matmul`) on those rows, then the fp32
//!   gate (0 on masked rows) and residual of `engram.py:206-222` on all hc streams, in one kernel that reads each
//!   token's row by its index (`kernels::engram_gate`). Every rank computes the same full result (no wkv split:
//!   oMLX's split needs a decode token).
//!
//! The wkv projection follows oMLX's shapes: 2..=8 rows are projected row by row (`gemv.py`'s `mxfp8_gemv_each`
//! kernel, no dedupe), a chunk whose tuples dedupe to 4 or 5 rows takes `mxfp8_gemv`'s 4/5-row kernel, any other
//! `quantized_matmul`.
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail, ensure};
use leo_mlx::ops;
use leo_mlx::tap::stage;
use leo_mlx::{Array, Dtype, async_eval, eval};
use leo_tp::Collective;
use leo_tp::engram::{EngramRows, EngramStager};
use leo_weights::WeightSource;

use super::pipeline::READS_AHEAD;
use super::rows::{self, RowSpan};
use crate::decode::engram::{EngramCfg, HashConsts, TokenMap, decode_rows};
use crate::kernels::engram::Fp8Act;
use crate::kernels::engram_gate::EngramGate;
use crate::kernels::ffn::Mx;
use crate::kernels::prefill_ffn::Mxfp8Gemv;

pub(super) mod split;

/// `NgramHash.__call__(ids [1, T], history [1, D], image_mask [1, T])` (engram.py:112-133) on the host: (ids per
/// Engram layer, each [T, D · H] row-major with the table offsets added, new history [D]). `history` holds
/// compressed ids, -1 for none. `masked` (one flag per token; None: none masked) sets a token's compressed id to -1:
/// the lookback stops there and the new history keeps the -1. Fails on a token outside the token map, masked or not,
/// as NgramHash raises.
pub(crate) fn ngram_hash(
    c: &HashConsts,
    history: &[i64],
    tokens: &[u32],
    masked: Option<&[bool]>,
) -> Result<(Vec<Vec<i64>>, Vec<i64>)> {
    let (d, h) = (c.depth, c.heads);
    ensure!(
        history.len() == d,
        "Engram history of {} ids, expected {d}",
        history.len()
    );
    if let Some(m) = masked {
        ensure!(
            m.len() == tokens.len(),
            "an image mask of {} rows for {} tokens",
            m.len(),
            tokens.len()
        );
    }
    let mut joined = history.to_vec();
    for (i, &t) in tokens.iter().enumerate() {
        let id = c
            .token_map
            .get(t as usize)
            .ok_or_else(|| anyhow!("token {t} outside the Engram token map"))?;
        joined.push(if masked.is_some_and(|m| m[i]) {
            -1
        } else {
            *id
        });
    }
    let mut ids = vec![Vec::with_capacity(tokens.len() * d * h); c.layers];
    let mut look = vec![0i64; d + 1];
    for t in 0..tokens.len() {
        let mut blocked = false;
        for (s, v) in look.iter_mut().enumerate() {
            let src = joined[d + t - s];
            blocked |= src == -1;
            *v = if blocked { c.pad_id } else { src };
        }
        for (l, out) in ids.iter_mut().enumerate() {
            let m = &c.multipliers[l * (d + 1)..(l + 1) * (d + 1)];
            // NumPy int64: products wrap, `%` by a positive prime is non-negative
            let mut rolling = look[0].wrapping_mul(m[0]);
            for s in 1..=d {
                rolling ^= look[s].wrapping_mul(m[s]);
                for k in 0..h {
                    let j = (s - 1) * h + k;
                    out.push(
                        rolling.rem_euclid(c.primes[l * d * h + j]) + c.offsets[l * d * h + j],
                    );
                }
            }
        }
    }
    Ok((ids, joined[tokens.len()..].to_vec()))
}

/// `dedupe_tuple_ids` for one request: rows of `width` ids. None when every row is unique (or there are at most 8
/// rows); else (the unique rows, sorted lexicographically, and each row's index among them).
pub(crate) fn dedupe(ids: &[i64], width: usize) -> Option<(Vec<i64>, Vec<i32>)> {
    let rows: Vec<&[i64]> = ids.chunks(width).collect();
    if rows.len() <= 8 {
        return None;
    }
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by(|&a, &b| rows[a].cmp(rows[b]));
    let mut unique: Vec<i64> = Vec::new();
    let mut inverse = vec![0i32; rows.len()];
    let mut last: Option<&[i64]> = None;
    let mut n = 0i32;
    for &i in &order {
        if last != Some(rows[i]) {
            unique.extend_from_slice(rows[i]);
            last = Some(rows[i]);
            n += 1;
        }
        inverse[i] = n - 1;
    }
    (n as usize != rows.len()).then_some((unique, inverse))
}

/// The table rows a request whose prefill has not started will read, ascending, as (table, rows) in the order its
/// slices need them: per table those of its `first` leading tokens, then the others'. `tokens` start at the history
/// its first slice hashes after, but are hashed here after none: after a prefix hit, the ids of the first `depth`
/// name a few rows nobody reads, which only costs their reads. `split`: as [`split::Stripe::stage_ids`]. Empty when
/// the hash refuses a token (the request's own slice reports it).
fn ahead_rows(
    c: &HashConsts,
    stripes: &[split::Stripe],
    tokens: &[u32],
    first: usize,
    split: Option<(usize, usize)>,
) -> Vec<(usize, Vec<i64>)> {
    let Ok((ids, _)) = ngram_hash(c, &vec![-1; c.depth], tokens, None) else {
        return Vec::new();
    };
    let first = first.min(tokens.len()) * c.depth * c.heads;
    let mut out = Vec::new();
    for (table, (ids, stripe)) in ids.iter().zip(stripes).enumerate() {
        for part in [&ids[..first], &ids[first..]] {
            let mut rows = stripe.stage_ids(part, split).into_owned();
            rows.sort_unstable();
            rows.dedup();
            out.push((table, rows));
        }
    }
    out
}

/// One Engram layer with its whole wkv (every rank holds and projects all of it in prefill).
struct Layer {
    /// MXFP8 u32 [(hc + 1) dim, k / 4] and u8 scales [(hc + 1) dim, k / 32]
    wkv: Mx,
    /// q_weight.f32 · k_weight.f32: f32 [hc, dim]
    weight: Array,
}

/// One chunk's rows of one Engram layer, read ahead ([`PrefillEngram::read`]) for [`PrefillEngram::apply`].
pub(crate) struct EngramRead {
    /// The layer's index among the Engram layers.
    table: usize,
    /// The chunk's rows L.
    rows: i32,
    /// The table rows (deduplicated when some repeat): weights u8 and scales f32, read on the CPU stream.
    data: split::Rows,
    /// The decoded rows' shape: [unique, k] or [1, L, k].
    shape: Vec<i32>,
    /// With dedupe: each row's index among the unique rows.
    inverse: Option<Vec<i32>>,
}

/// [`split::Stripe::stage_ids`]'s split of a read split over `comm`: (this rank, the ranks).
fn ranks(comm: Option<&dyn Collective>) -> Option<(usize, usize)> {
    comm.map(|c| (c.rank(), c.size()))
}

/// A read a prefill run staged in its tail for the next run ([`PrefillEngram::carry`]): the table, the next run's
/// chunk position (the job's key) and the ids it was staged from.
#[derive(Debug)]
pub(crate) struct Carried {
    pub(crate) table: usize,
    pub(crate) start: i32,
    pub(crate) ids: Vec<i64>,
}

/// The prefill Engram: the hash constants, the SSD tables, their stager and every Engram layer.
pub(crate) struct PrefillEngram {
    /// The rows read ahead of the layers' reads. At most `READS_AHEAD` staged jobs wait for their read, and at most
    /// 2 · `READS_AHEAD` are alive at all (taken by an op or still finishing their reads; the stager declines more),
    /// each allocating at most 27.6 MB at 4,224 rows × 24 ids, a hit's replay and first chunk in one
    /// (cpp/tp/engram_stage.h: the staging and the row index, until the job is freed): at most 166 MB.
    /// Its reader stops when the last reference goes: this one, dropped first, or a [`Self::read_ahead`] thread's.
    stager: Arc<EngramStager>,
    /// The reads the last run carried for the next one, while that run has not started ([`Self::take_carried`]).
    /// They are among the stager's `READS_AHEAD` untaken jobs (staged once the run had no untaken read left).
    carried: std::sync::Mutex<Vec<Carried>>,
    consts: Arc<HashConsts>,
    tables: std::sync::Arc<[EngramRows]>,
    logical_rows: Vec<i64>,
    layer_ids: Vec<usize>,
    layers: Vec<Layer>,
    act: Fp8Act,
    gemv: Mxfp8Gemv,
    gate: EngramGate,
    hc: i32,
    dim: i32,
    head_dim: i32,
    /// ids per token and layer: (max_ngram - 1) · n_heads
    width: usize,
}

impl PrefillEngram {
    /// The token map and tables from `model_dir` (tokenizer.json, engram/*.safetensors), each Engram layer's
    /// `language_model.layers.{l}.engram.{wkv.weight, wkv.scales, q_weight, k_weight}` from `w`.
    pub(crate) fn load(
        cfg: &EngramCfg,
        model_dir: &Path,
        w: &dyn WeightSource,
        token_map: TokenMap,
        tables: std::sync::Arc<[EngramRows]>,
    ) -> Result<Self> {
        let (map, _) = token_map(&model_dir.join("tokenizer.json"))?;
        let consts = Arc::new(HashConsts::new(cfg, map)?);
        ensure!(
            cfg.tables.len() == consts.layers,
            "Engram: {} tables for {} layers",
            cfg.tables.len(),
            consts.layers
        );
        let stager = EngramStager::new(&tables.iter().collect::<Vec<_>>(), READS_AHEAD)?;
        let (dim, hc) = (cfg.dim as i32, cfg.hc_mult as i32);
        let k = (cfg.max_ngram - 1) * cfg.n_heads * cfg.head_dim;
        ensure!(
            k.is_multiple_of(32),
            "Engram wkv input {k} is not a multiple of 32"
        );
        let layers = cfg
            .layer_ids
            .iter()
            .map(|&l| -> Result<Layer> {
                let get = |n: &str| w.get(&format!("language_model.layers.{l}.engram.{n}"));
                let (wkv_w, wkv_s) = (get("wkv.weight")?, get("wkv.scales")?);
                let (q, kw) = (get("q_weight")?, get("k_weight")?);
                let n = (hc + 1) * dim;
                let ki = k as i32;
                for (what, a, dt, shape) in [
                    ("wkv weight", &wkv_w, Dtype::U32, vec![n, ki / 4]),
                    ("wkv scales", &wkv_s, Dtype::U8, vec![n, ki / 32]),
                    ("q_weight", &q, q.dtype(), vec![hc, dim]),
                    ("k_weight", &kw, kw.dtype(), vec![hc, dim]),
                ] {
                    ensure!(
                        a.dtype() == dt && a.shape() == shape,
                        "Engram {what} is {:?} {:?}, not {dt:?} {shape:?}",
                        a.dtype(),
                        a.shape()
                    );
                }
                let weight = ops::multiply(
                    &ops::astype(&q, Dtype::F32)?,
                    &ops::astype(&kw, Dtype::F32)?,
                )?;
                eval(&[&weight])?;
                Ok(Layer {
                    wkv: Mx {
                        weight: wkv_w,
                        scales: wkv_s,
                    },
                    weight,
                })
            })
            .enumerate()
            .map(|(i, r)| r.with_context(|| format!("Engram layer {}", cfg.layer_ids[i])))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            stager: Arc::new(stager),
            carried: std::sync::Mutex::new(Vec::new()),
            width: consts.depth * consts.heads,
            consts,
            tables,
            logical_rows: cfg.num_embeddings.clone(),
            layer_ids: cfg.layer_ids.clone(),
            layers,
            act: Fp8Act::new()?,
            gemv: Mxfp8Gemv::new()?,
            gate: EngramGate::new(hc, dim, cfg.norm_eps as f32)?,
            hc,
            dim,
            head_dim: cfg.head_dim as i32,
        })
    }

    /// The layers' weights, for the probe.
    pub(crate) fn weights(&self) -> impl Iterator<Item = &Array> {
        self.layers
            .iter()
            .flat_map(|l| [&l.wkv.weight, &l.wkv.scales, &l.weight])
    }

    /// The chunk's hash (before the layers): (ids per Engram layer [L · width], the new history for cache slot 6 of
    /// layer 0). `history` is that slot's [D] compressed ids, None for a fresh cache (all -1). No position masked.
    pub(crate) fn hash(
        &self,
        tokens: &[u32],
        history: Option<&[i64]>,
    ) -> Result<(Vec<Vec<i64>>, Vec<i64>)> {
        self.hash_masked(tokens, history, None)
    }

    /// [`Self::hash`] with the positions `masked` flags (one per token; replaced rows) masked as image positions
    /// ([`ngram_hash`]).
    pub(crate) fn hash_masked(
        &self,
        tokens: &[u32],
        history: Option<&[i64]>,
        masked: Option<&[bool]>,
    ) -> Result<(Vec<Vec<i64>>, Vec<i64>)> {
        let fresh = vec![-1i64; self.consts.depth];
        ngram_hash(&self.consts, history.unwrap_or(&fresh), tokens, masked)
    }

    /// Seed bounded replay with just the last history-length raw tokens before it, mapped by the normal hash, with
    /// the positions `spans` replaces masked (`before` starts at position 0).
    pub(crate) fn seed_history(&self, before: &[u32], spans: &[RowSpan]) -> Result<Vec<i64>> {
        let from = before.len().saturating_sub(self.consts.depth);
        let masked = rows::mask(spans, from, before.len());
        Ok(self
            .hash_masked(&before[from..], None, masked.as_deref())?
            .1)
    }

    fn stripe(&self, table: usize) -> split::Stripe {
        split::Stripe {
            rows: self.logical_rows[table],
            depth: self.consts.depth,
        }
    }

    /// Starts reading table `table`'s rows of a chunk's ids of that layer [L · width] (from [`Self::hash`]) ahead
    /// of the chunk's [`Self::read`] for it, keyed by the chunk's position `start`; returns at once. Reads nothing for a
    /// chunk whose graph is only collected (`crate::served`).
    pub(crate) fn stage(
        &self,
        table: usize,
        start: i32,
        ids: &[i64],
        split: Option<&dyn Collective>,
    ) {
        if leo_mlx::pipelines::collecting() {
            return;
        }
        self.stager.stage(
            table,
            i64::from(start),
            &self.stripe(table).stage_ids(ids, ranks(split)),
        );
    }

    /// Starts reading, in a prefill run's tail, table `table`'s rows of the next run's chunk at `start` (its ids of
    /// that layer, from [`Self::hash`]), for that run's first reads; returns at once. Recorded only when the stager
    /// queued it ([`Self::take_carried`] hands the record to the next run).
    pub(crate) fn carry(
        &self,
        table: usize,
        start: i32,
        ids: Vec<i64>,
        split: Option<&dyn Collective>,
    ) {
        if self.stager.carry(
            table,
            i64::from(start),
            &self.stripe(table).stage_ids(&ids, ranks(split)),
        ) {
            self.carried_list().push(Carried { table, start, ids });
        }
    }

    /// The reads the previous run carried for this one, now ordinary staged jobs: the run keeps those its first reads
    /// match exactly (table, position and ids) and [`Self::discard`]s the others.
    pub(crate) fn take_carried(&self) -> Vec<Carried> {
        std::mem::take(&mut *self.carried_list())
    }

    /// Drops the staged job of table `table` at `start`, if no read has taken it, and stops its reads.
    pub(crate) fn discard(&self, table: usize, start: i32) {
        self.stager.discard(table, i64::from(start));
    }

    /// Ends a prefill run's staging (also on errors): drops the staged reads no [`Self::read`] has taken and stops
    /// the remaining reads of the ones taken. With `keep_carried` (a run that ended well), the reads it carried for
    /// the next run read on; else they are dropped too.
    pub(crate) fn clear_staged(&self, keep_carried: bool) {
        if keep_carried {
            self.stager.clear_keeping_carried();
        } else {
            self.carried_list().clear();
            self.stager.clear();
        }
    }

    /// Drops the reads carried for a next run that will not come (its request ended, or the engine went idle), so
    /// their staging does not stay allocated until the next prefill run. Between runs only: nothing else is staged.
    pub(crate) fn drop_carried(&self) {
        let mut carried = self.carried_list();
        if !carried.is_empty() {
            carried.clear();
            self.stager.clear();
        }
    }

    /// The requests in line to prefill, in order: (id, the tokens whose rows its first chunks read, or none when an
    /// earlier call had them). Drops what is left to read ahead for any other request, and brings the pages of the
    /// named tokens' rows into the file cache while the stager has nothing staged to read: a hint, which no read
    /// depends on. The rows of the `first` leading tokens (and the history's) come first ([`ahead_rows`]). Returns at
    /// once: a thread of its own hashes the tokens, in line order; without one there is no hint.
    pub(crate) fn read_ahead(&self, line: &[(u64, &[u32])], first: usize, comm: &dyn Collective) {
        let ids: Vec<u64> = line.iter().map(|&(id, _)| id).collect();
        self.stager.set_line(&ids);
        let named = line.iter().filter(|(_, tokens)| !tokens.is_empty());
        let named: Vec<_> = named.map(|&(id, tokens)| (id, tokens.to_vec())).collect();
        if named.is_empty() {
            return;
        }
        let split = ranks(split::enabled(Some(comm)).then_some(comm));
        let first = first + self.consts.depth;
        let (consts, stager) = (self.consts.clone(), self.stager.clone());
        let stripes: Vec<_> = (0..self.tables.len()).map(|t| self.stripe(t)).collect();
        let hash = move || {
            for (id, tokens) in named {
                for (table, rows) in ahead_rows(&consts, &stripes, &tokens, first, split) {
                    stager.ahead(id, table, &rows);
                }
            }
        };
        let name = "engram-ahead".to_owned();
        let _ = std::thread::Builder::new().name(name).spawn(hash);
    }

    /// The stager (tests: its counters and untaken jobs).
    #[cfg(test)]
    pub(crate) fn stager(&self) -> &EngramStager {
        &self.stager
    }

    /// Reads carried for the next run, not yet taken by it (tests).
    #[cfg(test)]
    pub(crate) fn carried_count(&self) -> usize {
        self.carried_list().len()
    }

    fn carried_list(&self) -> std::sync::MutexGuard<'_, Vec<Carried>> {
        self.carried.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Starts Engram layer `layer`'s row read for the chunk at position `start` and its ids of that layer [L · width]
    /// (from [`Self::hash`]): the ids deduplicated as the layer needs them and their table rows read on MLX's CPU
    /// stream (from the rows [`Self::stage`]d for this chunk where they were read in time, else from the table),
    /// submitted at once (`async_eval`), so the read runs while the GPU works through the layers before this one
    /// ([`Self::apply`] takes the rows).
    pub(crate) fn read(
        &self,
        layer: usize,
        start: i32,
        ids: &[i64],
        split: Option<&dyn Collective>,
    ) -> Result<EngramRead> {
        let Some(table) = self.layer_ids.iter().position(|&l| l == layer) else {
            bail!("layer {layer} has no Engram")
        };
        ensure!(
            !ids.is_empty() && ids.len().is_multiple_of(self.width),
            "Engram ids: {} not whole rows of {}",
            ids.len(),
            self.width
        );
        let l = i32::try_from(ids.len() / self.width)?;
        let k = self.width as i32 * self.head_dim;
        let deduped = dedupe(ids, self.width);
        let (host, shape) = match &deduped {
            Some((unique, _)) => (
                unique.as_slice(),
                vec![(unique.len() / self.width) as i32, k],
            ),
            None => (ids, vec![1, l, k]),
        };
        let read = |local: &[i64]| {
            let (w, s) = self.tables[table].call_prefill(
                &Array::from_slice(local, &[i32::try_from(local.len())?]),
                &self.stager,
                i64::from(start),
                split.is_some(),
            )?;
            // The GPU's part: the ids handed to the CPU stream.
            stage("engram_read", &[&w, &s])?;
            Ok((w, s))
        };
        let data = if let Some(comm) = split {
            self.stripe(table)
                .read(host, comm, self.head_dim, &self.tables[table], read)?
        } else {
            let (w, s) = read(host)?;
            async_eval(&[&w, &s])?;
            split::Rows { w, s, index: None }
        };
        Ok(EngramRead {
            table,
            rows: l,
            data,
            shape,
            inverse: deduped.map(|(_, inverse)| inverse),
        })
    }

    /// The Engram layer of `read` ([`Self::read`]) on the residual h bf16 [1, L, hc, dim] of the chunk it read for ->
    /// the new residual bf16 [1, L, hc, dim]. `image` (bool [1, L, 1], the chunk's replaced rows) sets those rows'
    /// gate to 0 before the residual add, as `engram.py`'s `image_mask` (so a masked row is `x + 0 · value`).
    pub(crate) fn apply(
        &self,
        read: &EngramRead,
        h: &Array,
        image: Option<&Array>,
    ) -> Result<Array> {
        let (hc, dim) = (self.hc, self.dim);
        let hs = h.shape();
        ensure!(
            h.dtype() == Dtype::BF16 && hs.len() == 4 && hs[0] == 1 && hs[2] == hc && hs[3] == dim,
            "Engram residual {:?} {hs:?}, expected bf16 [1, L, {hc}, {dim}]",
            h.dtype()
        );
        let l = hs[1];
        ensure!(
            read.rows == l,
            "Engram rows read for {} rows, residual of {l}",
            read.rows
        );
        let out = self.gate.call(
            h,
            &self.project(read)?,
            read.inverse.as_deref(),
            &self.layers[read.table].weight,
            image,
        )?;
        stage("engram_gate", &[&out])?;
        Ok(out)
    }

    /// The rows of `read` decoded and projected by the full `wkv`: bf16 [unique, (hc + 1) · dim] or, not
    /// deduplicated, [1, L, (hc + 1) · dim]; the keys by stream, then the value.
    fn project(&self, read: &EngramRead) -> Result<Array> {
        let l = read.rows;
        let k = self.width as i32 * self.head_dim;
        let (w, s) = read.data.ordered()?;
        let rows = ops::reshape(&decode_rows(&w, &s)?, &read.shape)?;
        stage("engram_rows", &[&rows])?;
        let wkv = &self.layers[read.table].wkv;
        let kv = if (2..=8).contains(&l) {
            // `_project_each`: [L, k] act-quantized, each row on its own, back to [1, L, n]
            let x = self.act.call(&ops::reshape(&rows, &[l, k])?)?;
            let kv = self.gemv.each(&x, wkv)?;
            ops::reshape(&kv, &[1, l, -1])?
        } else {
            self.gemv.project(&self.act.call(&rows)?, wkv)?
        };
        stage("engram_project", &[&kv])?;
        Ok(kv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::engram::TableFiles;
    use crate::dspark::verify::tests::assert_bits;
    use crate::fixtures::json;
    use crate::prefill::ffn::tests::{bundle, model_dir};

    /// The reduced model's Engram config from its config.json (what the loader passes).
    fn cfg() -> EngramCfg {
        let j = json(&model_dir().join("config.json"));
        let t = &j["text_config"];
        let u = |k: &str| t[k].as_u64().unwrap_or_else(|| panic!("text_config.{k}")) as usize;
        let list = |k: &str| -> Vec<i64> {
            t[k].as_array()
                .unwrap_or_else(|| panic!("text_config.{k}"))
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect()
        };
        let layer_ids: Vec<usize> = list("engram_layer_ids")
            .iter()
            .map(|&l| l as usize)
            .collect();
        let tables = layer_ids
            .iter()
            .map(|l| {
                let e = &j["omlx_deepseek_v41"]["engram_tables"]
                    [format!("language_model.layers.{l}.engram.embed")];
                let s = |k: &str| e[k].as_str().unwrap_or_else(|| panic!("{k}")).to_owned();
                TableFiles {
                    weight_file: s("weight_file"),
                    weight_key: s("weight_key"),
                    scale_file: s("scale_file"),
                    scale_key: s("scale_key"),
                }
            })
            .collect();
        EngramCfg {
            dim: u("hidden_size"),
            hc_mult: u("hc_mult"),
            norm_eps: t["rms_norm_eps"].as_f64().unwrap(),
            layer_ids,
            max_ngram: u("engram_max_ngram_size"),
            n_heads: u("engram_n_heads"),
            head_dim: u("engram_head_dim"),
            vocab_size: u("engram_vocab_size") as i64,
            pad_token_id: u("engram_pad_token_id"),
            compressed_vocab_size: u("engram_compressed_vocab_size"),
            num_embeddings: list("engram_num_embeddings"),
            tables,
        }
    }

    fn engram() -> PrefillEngram {
        let w = crate::fixtures::Weights::reduced().unwrap();
        let tables = crate::decode::engram::open_tables(&cfg(), &model_dir()).unwrap();
        PrefillEngram::load(&cfg(), &model_dir(), &w, crate::fixtures::token_map, tables).unwrap()
    }

    #[test]
    fn split_carry_matches_full_ids_and_tuple_order() {
        let _gpu = leo_mlx::test::gpu_lock();
        let e = engram();
        // Force the split helper past the gate for this fixture. Identity's
        // all-zero peer shard is exactly right when every id belongs to rank 0.
        let comm = leo_tp::Identity::new(0, 2);
        let ids: Vec<_> = (0..12).flat_map(|i| vec![i % 3; e.width]).collect();
        let mut wrong = ids.clone();
        wrong[0] = e.logical_rows[0] - 1;
        e.carry(0, 7, wrong.clone(), Some(&comm));
        e.clear_staged(true);
        let carried = e.take_carried().pop().unwrap();
        assert_eq!(carried.ids, wrong, "the peer's id is part of the key");
        e.discard(0, 7);
        e.carry(0, 7, ids.clone(), Some(&comm));
        e.clear_staged(true);
        e.drop_carried();
        assert_eq!(e.stager.untaken(), 0);
        e.carry(0, 7, ids.clone(), Some(&comm));
        e.clear_staged(true);
        assert_eq!(e.take_carried().pop().unwrap().ids, ids);
        let split = e.read(e.layer_ids[0], 7, &ids, Some(&comm)).unwrap();
        let plain = e.read(e.layer_ids[0], 7, &ids, None).unwrap();
        assert!(split.inverse.is_some());
        assert_eq!(split.inverse, plain.inverse);
        let bits = |read: EngramRead| {
            let (w, s) = read.data.ordered().unwrap();
            eval(&[&w, &s]).unwrap();
            (
                w.to_vec::<u8>().unwrap(),
                s.to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
            )
        };
        assert_eq!(bits(split), bits(plain));
    }
    fn i64s(a: &Array) -> Vec<i64> {
        a.to_vec::<i64>().unwrap()
    }

    /// The hash against oMLX's NgramHash outputs in the refs bundle (engram/hashes.safetensors): every case (the
    /// three prefills, the edge cases, each sequence's decode tokens hashed in one call after the prefill's history,
    /// and the two image-mask cases, hashed with their recorded mask), ids and new history equal.
    #[test]
    fn hash_matches_ngram_hash() {
        let _gpu = leo_mlx::test::gpu_lock();
        let e = engram();
        let refs = crate::fixtures::bundle("refs");
        let doc = json(&refs.file("engram/hashes.json"));
        let t = leo_mlx::safetensors::load(&refs.file("engram/hashes.safetensors")).unwrap();
        let (mut checked, mut images) = (0, 0);
        for case in doc["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let get = |k: &str| &t[&format!("{name}.{k}")];
            let masked: Option<Vec<bool>> = case["image_mask"].as_bool().unwrap().then(|| {
                get("image_mask")
                    .to_vec::<u8>()
                    .unwrap()
                    .iter()
                    .map(|&b| b != 0)
                    .collect()
            });
            let tokens: Vec<u32> = i64s(get("ids")).iter().map(|&v| v as u32).collect();
            let history = i64s(get("history_in"));
            let (ids, new) = e
                .hash_masked(&tokens, Some(&history), masked.as_deref())
                .unwrap();
            assert_eq!(new, i64s(get("history_out")), "{name}: history");
            // [1, T, L, D H] -> per layer [T, D H]
            let want = i64s(get("hashes"));
            let (layers, width) = (ids.len(), e.width);
            for (l, got) in ids.iter().enumerate() {
                let w: Vec<i64> = want
                    .chunks(layers * width)
                    .flat_map(|row| row[l * width..(l + 1) * width].to_vec())
                    .collect();
                assert_eq!(got, &w, "{name}: layer {l} ids");
            }
            checked += 1;
            images += usize::from(masked.is_some_and(|m| m.contains(&true)));
        }
        assert!(checked >= 17, "{checked} cases");
        assert_eq!(images, 2, "image-mask cases");
        assert!(e.hash(&[u32::MAX], None).is_err());
        assert!(
            e.hash_masked(&[u32::MAX], None, Some(&[true])).is_err(),
            "a masked token is still checked against the token map"
        );
    }

    /// The rows read ahead for a request in line hold every row its first two chunks read, on each rank and unsplit:
    /// cold, after a hit on and off the chunk grid (the replayed rows too), with chunks on the grid or counted from the
    /// hit, and with a short context. The first part of each table alone holds the replay's and the first chunk's.
    #[test]
    fn rows_read_ahead_hold_the_first_two_chunks_reads() {
        let _gpu = leo_mlx::test::gpu_lock();
        let e = engram();
        let (window, chunk) = (8, 16);
        let prompt = crate::fixtures::token_ids(90, 3, 100_000);
        let stripes = [0, 1].map(|t| e.stripe(t));
        for (hit, end) in [(0usize, 90), (0, 10), (4, 90), (32, 90), (40, 90), (40, 50)] {
            let prompt = &prompt[..end];
            let from = hit.saturating_sub(window + e.consts.depth);
            let named = &prompt[from..end.min(hit + 2 * chunk)];
            // the chunks as the request's own slices hash them: on the grid, and counted from a deep off-grid hit
            let start = hit.saturating_sub(window);
            let mut cuts = vec![(
                crate::prefill::replay_chunks(prompt, start, hit, chunk),
                hit / chunk * chunk,
            )];
            if hit > window && !hit.is_multiple_of(chunk) && end >= hit + chunk {
                let parts = crate::prefill::hit_parts(prompt, start, hit, chunk, window);
                assert_eq!(parts[0].len(), window + chunk);
                cuts.push((parts, hit));
            }
            let mut reads = Vec::new();
            for (parts, origin) in cuts {
                let mut at = start;
                let mut history = (hit > 0).then(|| e.seed_history(&prompt[..start], &[]).unwrap());
                for c in parts {
                    if at < origin + 2 * chunk {
                        let (ids, h) = e.hash(c, history.as_deref()).unwrap();
                        reads.push((at < origin + chunk, ids));
                        (at, history) = (at + c.len(), Some(h));
                    }
                }
            }
            for split in [None, Some((0, 2)), Some((1, 2))] {
                let first = chunk + window + e.consts.depth;
                let got = ahead_rows(&e.consts, &stripes, named, first, split);
                assert_eq!(got.iter().map(|p| p.0).collect::<Vec<_>>(), [0, 0, 1, 1]);
                assert!(got.iter().all(|(_, rows)| rows.is_sorted_by(|a, b| a < b)));
                for (is_first, ids) in &reads {
                    for (table, ids) in ids.iter().enumerate() {
                        let parts = &got[2 * table..][..if *is_first { 1 } else { 2 }];
                        let missing = stripes[table].stage_ids(ids, split).iter().any(|id| {
                            parts
                                .iter()
                                .all(|(_, rows)| rows.binary_search(id).is_err())
                        });
                        assert!(!missing, "hit {hit} of {end}, {split:?}, table {table}");
                    }
                }
            }
        }
        let bad = ahead_rows(&e.consts, &stripes, &[u32::MAX], 1, None);
        assert!(bad.is_empty(), "a refused token gives no hint");
    }

    #[test]
    fn dedupe_matches_numpy_unique() {
        // rows (width 2): [3,1] [0,5] [3,1] [0,2] then five unique rows
        let ids = [3, 1, 0, 5, 3, 1, 0, 2, 9, 9, 8, 8, 7, 7, 6, 6, 5, 5];
        let (u, inv) = dedupe(&ids, 2).unwrap();
        assert_eq!(u, [0, 2, 0, 5, 3, 1, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9]);
        assert_eq!(inv, [2, 1, 2, 0, 7, 6, 5, 4, 3]);
        assert!(dedupe(&ids[..16], 2).is_none(), "8 rows: no dedupe");
        let unique: Vec<i64> = (0..20).collect();
        assert!(dedupe(&unique, 2).is_none(), "all unique");
    }

    /// Bit-exactness against oMLX for the recorded entries `max_rows` selects ((Engram layer, most rows) per layer),
    /// covering every wkv path: rows3 / rows5 (3 and 5 rows: mxfp8_gemv_each), repeat1 / repeat2 (11 rows deduped to
    /// 4 and 5: mxfp8_gemv's 4/5-row kernel), s1 / s2 / s3 (15, 159, 1099 rows: quantized_matmul, with and without
    /// dedupe), tail1 (a 1-row last chunk after 5 rows, through the pipelined prefill: quantized_matmul, its hash's
    /// history from the earlier chunk): the chunk's hash equals the ids oMLX used, and the layer's output on the
    /// recorded residual is byte-equal.
    fn replay_engram_bundle(max_rows: &[(usize, usize)]) {
        let _gpu = leo_mlx::test::gpu_lock();
        let e = engram();
        let (refs, index) = bundle();
        let (mut checked, mut unique) = (
            std::collections::BTreeSet::new(),
            std::collections::BTreeSet::new(),
        );
        for entry in index["entries"].as_array().unwrap() {
            let in_cases = |layer: usize, rows: usize| {
                max_rows.iter().any(|&(l, max)| l == layer && rows <= max)
            };
            if entry["kind"] != "engram"
                || !in_cases(
                    entry["layer"].as_u64().unwrap() as usize,
                    entry["rows"].as_u64().unwrap() as usize,
                )
            {
                continue;
            }
            let file = entry["file"].as_str().unwrap();
            let layer = entry["layer"].as_u64().unwrap() as usize;
            let tokens: Vec<u32> = entry["prefill_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            // the recorded chunk is the last `rows` of the prefilled rows: hashing is causal, so the whole prompt's
            // hash holds the chunk's ids with the earlier rows as history
            let rows = entry["rows"].as_u64().unwrap() as usize;
            let (all, _) = e.hash(&tokens, None).unwrap();
            let li = e.layer_ids.iter().position(|&l| l == layer).unwrap();
            let ids = &all[li][(tokens.len() - rows) * e.width..];
            let t = leo_mlx::safetensors::load(&refs.file(file)).unwrap();
            assert_eq!(ids, i64s(&t["engram.in.ids"]), "{file}: ids");
            let out = e
                .apply(
                    &e.read(layer, 0, ids, None).unwrap(),
                    &t["engram.in.h"],
                    None,
                )
                .unwrap();
            assert_bits(&format!("{file} engram"), &out, &t["engram.out.h"]);
            checked.insert(rows);
            unique.insert(dedupe(ids, e.width).map_or(0, |(u, _)| u.len() / e.width));
        }
        assert_eq!(
            checked.into_iter().collect::<Vec<_>>(),
            [1, 3, 5, 11, 15, 159, 1099]
        );
        assert!(
            unique.contains(&0) && unique.contains(&4) && unique.contains(&5) && unique.len() > 3,
            "deduplicated row counts {unique:?}: no dedupe, 4, 5 and a wide one covered"
        );
    }

    /// Bit-exactness against oMLX on the trimmed cases: both Engram layers for rows <= 15 (every wkv path below the
    /// quantized_matmul one: rows3 / rows5, the 4/5-row dedupes, tail1, s1) and layer 1 for 159 and 1099 rows (the
    /// quantized_matmul path with and without dedupe). The layers share the code (a layer is only its weights and
    /// hash ids); layer 14 at 159 and 1099 rows is `matches_omlx_bundle_all`.
    #[test]
    fn matches_omlx_bundle() {
        replay_engram_bundle(&[(1, usize::MAX), (14, 15)]);
    }

    #[test]
    #[ignore = "check-long: layer 14 at 159 and 1099 rows (same path as layer 1, other weights and ids)"]
    fn matches_omlx_bundle_all() {
        replay_engram_bundle(&[(1, usize::MAX), (14, usize::MAX)]);
    }

    /// The image mask on a recorded entry (layer 1, 15 rows: the bundle's s1): unmasked rows byte-equal to the
    /// recorded output, masked rows the input (gate 0: `x + 0 · value`, equal as numbers), and no mask the recorded
    /// output.
    #[test]
    fn span_masked_rows_take_no_engram() {
        let _gpu = leo_mlx::test::gpu_lock();
        let e = engram();
        let (refs, index) = bundle();
        let entry = index["entries"]
            .as_array()
            .unwrap()
            .iter()
            .find(|en| en["kind"] == "engram" && en["layer"] == 1 && en["rows"] == 15)
            .expect("an Engram entry of layer 1, 15 rows");
        let t = leo_mlx::safetensors::load(&refs.file(entry["file"].as_str().unwrap())).unwrap();
        let ids = i64s(&t["engram.in.ids"]);
        let (h, want) = (&t["engram.in.h"], &t["engram.out.h"]);
        let out = e
            .apply(&e.read(1, 0, &ids, None).unwrap(), h, None)
            .unwrap();
        assert_bits("no mask", &out, want);
        let masked: Vec<bool> = (0..15)
            .map(|i| i == 0 || (3..7).contains(&i) || i == 14)
            .collect();
        let image = Array::from_slice(&masked, &[1, 15, 1]);
        let out = e
            .apply(&e.read(1, 0, &ids, None).unwrap(), h, Some(&image))
            .unwrap();
        let row = |a: &Array, i: i32| {
            let s = a.shape();
            ops::slice(a, &[0, i, 0, 0], &[1, i + 1, s[2], s[3]], &[1, 1, 1, 1]).unwrap()
        };
        let f32s = |a: &Array| ops::astype(a, Dtype::F32).unwrap().to_vec::<f32>().unwrap();
        for (i, &m) in masked.iter().enumerate() {
            let i = i as i32;
            if m {
                assert_eq!(f32s(&row(&out, i)), f32s(&row(h, i)), "masked row {i}");
            } else {
                assert_bits(&format!("unmasked row {i}"), &row(&out, i), &row(want, i));
            }
        }
        assert_ne!(
            f32s(&row(want, 0)),
            f32s(&row(h, 0)),
            "the recorded layer changes row 0"
        );
    }

    /// Short chunks run (2..=8 rows: row by row) with the residual's shape.
    #[test]
    fn short_chunks() {
        let _gpu = leo_mlx::test::gpu_lock();
        let e = engram();
        for rows in [1usize, 2, 8] {
            let tokens: Vec<u32> = (0..rows as u32).map(|i| 1000 + 37 * i).collect();
            let (ids, _) = e.hash(&tokens, None).unwrap();
            let h = ops::zeros(&[1, rows as i32, e.hc, e.dim], Dtype::BF16).unwrap();
            let out = e
                .apply(&e.read(1, 0, &ids[0], None).unwrap(), &h, None)
                .unwrap();
            assert_eq!(out.shape(), [1, rows as i32, e.hc, e.dim]);
        }
    }

    /// [`PrefillEngram::apply`] equals the MLX gate graph on its projected rows bit for bit, with and without an image
    /// mask, at each (rows, distinct tokens) of `chunks`.
    fn check_apply(chunks: &[(u32, u32)]) {
        use crate::kernels::engram_gate::tests::{assert_same, mlx_gate};
        use crate::kernels::ffn::tests::{Rng, bf16};
        let _gpu = leo_mlx::test::gpu_lock();
        let e = engram();
        let eps = cfg().norm_eps as f32;
        let mut r = Rng::new(31);
        for &(rows, distinct) in chunks {
            let tokens: Vec<u32> = (0..rows).map(|i| 1000 + 37 * (i % distinct)).collect();
            let (ids, _) = e.hash(&tokens, None).unwrap();
            let shape = [1, rows as i32, e.hc, e.dim];
            let h = bf16(&r.f32s((rows as i32 * e.hc * e.dim) as usize, 2.0), &shape);
            let masked: Vec<bool> = (0..rows).map(|i| i % 3 == 0).collect();
            let image = Array::from_slice(&masked, &[1, rows as i32, 1]);
            let read = e.read(e.layer_ids[0], 0, &ids[0], None).unwrap();
            assert_eq!(
                read.inverse.is_some(),
                rows > 8 && distinct < rows,
                "{rows} rows of {distinct} tokens: dedupe"
            );
            let kv = e.project(&read).unwrap();
            for image in [None, Some(&image)] {
                let got = e.apply(&read, &h, image).unwrap();
                let want = mlx_gate(
                    &h,
                    &kv,
                    read.inverse.as_deref(),
                    &e.layers[0].weight,
                    image,
                    eps,
                )
                .unwrap();
                assert_same(
                    &format!(
                        "{rows} rows of {distinct} tokens, masked {}",
                        image.is_some()
                    ),
                    &got,
                    &want,
                );
            }
        }
    }

    /// Every shape the projected rows take: one row, 2..=8 rows projected row by row, a longer chunk whose tuples are
    /// all distinct, and deduplicated ones.
    #[test]
    fn apply_matches_mlx_gate() {
        check_apply(&[(1, 1), (2, 2), (5, 5), (8, 8), (20, 20), (20, 5), (40, 9)]);
    }

    #[test]
    #[ignore = "check-long: the other short chunks (each row count compiles its own projection kernel)"]
    fn apply_matches_mlx_gate_all_short() {
        check_apply(&[(3, 3), (4, 4), (6, 6), (7, 7)]);
    }
}
