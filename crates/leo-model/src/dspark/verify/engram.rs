//! The verify block's Engram (one-pass row GEMVs, the reference runtime's `engram_split_rows`): the block's hash and
//! rows (`EngramHasher::call` on [1, R] ids, as CPU-stream ops), this rank's split wkv rows for all R rows in one
//! weight read (`each_row`: each row its single-row projection's bits; on the tensor unit where the block's other
//! projections run there, `kernels::dspark_verify::native::engram`), the R rows' gate payloads [R, dim] in one
//! `sum_partial` of R messages, and the multi-row residual (`kernels::dspark_verify::engram`, one dispatch on each side
//! of the sum). Off the tensor unit every row equals the decode one-token Engram of that row.

use anyhow::{Result, bail, ensure};
use leo_mlx::{Array, Dtype, async_eval, ops, tap};
use leo_tp::Collective;

use crate::Model;
use crate::config::{QuantMode, QuantSpec};
use crate::decode::engram::{EngramLayer, decode_rows};
use crate::kernels::dspark_verify::engram::VerifyEngram;
use crate::kernels::dspark_verify::native::engram::EngramProj;
use crate::load::Proj;

/// The block's Engram rows: per Engram layer (in `layer_ids` order) the decoded rows bf16 [R, D H head_dim].
pub(crate) struct EngramBlock {
    pub rows: Vec<Array>,
    /// The next Engram layer and its projection (key, value), once [`project_ahead`] has submitted it.
    pub ahead: Option<(usize, Array, Array)>,
}

/// The hash of the block's ids (u32 or i32 [R], lazy) after `history` (layer 0's slot 6: i64 [1, D], or None for a
/// fresh cache) -> (the new history i64 [1, D], the block's rows). Submitted to evaluation; nothing waits. Each table is
/// an evaluation of its own, as in `batch::engram::prepare`: layer 1's projection must not wait for layer 14's rows. For
/// the same reason the hash advises no page: that sleeps for a missing one. Each table's row op asks for its own rows'
/// pages, layer 1's first, layer 14's once layer 1's rows are copied.
pub(crate) fn prepare(
    m: &Model,
    ids: &Array,
    history: Option<&Array>,
) -> Result<(Array, EngramBlock)> {
    let e = &m.engram;
    let s = ids.shape();
    ensure!(
        s.len() == 1 && s[0] >= 1,
        "Engram block ids {s:?}, expected [R]"
    );
    let r = s[0];
    let fresh;
    let history = match history {
        Some(h) => h,
        None => {
            fresh = Array::from_slice(&vec![-1i64; e.depth], &[1, e.depth as i32]);
            &fresh
        }
    };
    let (new_history, hashed) = e.hash_only.call(&ops::reshape(ids, &[1, r])?, history)?;
    let mut rows = Vec::with_capacity(hashed.len());
    for (i, (ids, t)) in hashed.iter().zip(e.tables.iter()).enumerate() {
        let (w, s) = t.call(ids)?;
        let mut submit = Vec::new();
        if i == 0 {
            submit.push(&new_history);
            submit.extend(&hashed);
        }
        submit.extend([&w, &s]);
        async_eval(&submit)?;
        rows.push(ops::reshape(&decode_rows(&w, &s)?, &[r, -1])?);
    }
    Ok((new_history, EngramBlock { rows, ahead: None }))
}

/// Called when layer `l` was just submitted, with its residual h bf16 [R, hc · dim]: submits the next Engram layer's
/// projection, which needs only the ids, to run beside the layers before it. The first one follows the layer before its
/// own, each later one the Engram layer before its own.
///
/// The first one is not submitted before layer 0: a command buffer that waits for the CPU stream (the rows) holds back
/// every later buffer of its queue. A later one also waits for h: with its rows ready it would pass layer `l` and run
/// beside the projection before it.
pub(crate) fn project_ahead<'a>(
    m: &Model,
    proj: impl Into<EngramProj<'a>>,
    l: usize,
    h: &Array,
    block: &mut EngramBlock,
) -> Result<()> {
    let e = &m.engram;
    let i = match e.layer_ids.iter().position(|&at| at == l) {
        Some(i) => i + 1,
        None if e.layer_ids.first() == Some(&(l + 1)) => 0,
        None => return Ok(()),
    };
    let Some(&layer) = e.layer_ids.get(i) else {
        return Ok(());
    };
    leo_mlx::tap::layer(layer);
    let rows = &block.rows[i];
    let rows = if i == 0 {
        rows.clone()
    } else {
        after(rows, h)?
    };
    let (key, value) = project_rows(&e.layers[i], proj, &rows)?;
    // Under a probe's cadence, only with the layer it follows.
    if leo_mlx::tap::eval_layer(l, m.cfg.n_layers()) {
        async_eval(&[&key, &value])?;
    }
    block.ahead = Some((layer, key, value));
    Ok(())
}

/// `rows` bf16 [R, k] unchanged, but computed only after `h` bf16 [R, n]. A `where` that never takes h's entry binds h:
/// the GPU waits only for buffers a kernel binds, so `leo_mlx::graph::after`, which binds none, would order the encoding
/// alone. It works on integer bits, because on bf16 `where` flushes denormals.
fn after(rows: &Array, h: &Array) -> Result<Array> {
    let bits = |a: &Array| ops::view(a, Dtype::U16);
    let entry = ops::slice(h, &[0, 0], &[1, 1], &[1, 1])?;
    let yes = Array::from_slice(&[true], &[1, 1]);
    let rows = ops::where_(&yes, &bits(rows)?, &bits(&entry)?)?;
    ops::view(&rows, Dtype::BF16)
}

/// Engram layer `layer`'s output for the residual h bf16 [R, hc · dim], from its projection ahead if there is one.
pub(crate) fn run<'a>(
    m: &Model,
    proj: impl Into<EngramProj<'a>>,
    layer: usize,
    h: &Array,
    block: &EngramBlock,
    comm: &dyn Collective,
) -> Result<Array> {
    let e = &m.engram;
    let Some(i) = e.layer_ids.iter().position(|&l| l == layer) else {
        bail!("layer {layer} has no Engram")
    };
    let ly = &e.layers[i];
    let (key, value) = match &block.ahead {
        Some((ahead, key, value)) if *ahead == layer => (key.clone(), value.clone()),
        _ => project_rows(ly, proj, &block.rows[i])?,
    };
    forward_rows(&e.fold, ly, h, &key, &value, comm)
}

/// This rank's wkv rows (its streams' keys, then the value) as a projection.
pub(crate) fn wkv(ly: &EngramLayer) -> Proj {
    Proj {
        weight: ly.w.clone(),
        scales: ly.s.clone(),
        spec: QuantSpec {
            bits: 8,
            mode: QuantMode::Mxfp8,
            group_size: 32,
        },
    }
}

/// rows bf16 [R, k] -> (key [R, per dim], value [R, dim]): this rank's wkv rows of every row in one weight read.
fn project_rows<'a>(
    ly: &EngramLayer,
    proj: impl Into<EngramProj<'a>>,
    rows: &Array,
) -> Result<(Array, Array)> {
    let kv = proj.into().project(rows, &wkv(ly))?;
    let mut parts = ops::split_at(&kv, &[(ly.per * ly.dim) as i32], -1)?;
    let value = parts.pop().expect("two parts");
    Ok((parts.pop().expect("two parts"), value))
}

/// One Engram layer for the R rows: h bf16 [R, hc · dim] and the projection (key [R, per · dim], value [R, dim]); one
/// `comm.sum_partial` of R messages.
fn forward_rows(
    k: &VerifyEngram,
    ly: &EngramLayer,
    h: &Array,
    key: &Array,
    value: &Array,
    comm: &dyn Collective,
) -> Result<Array> {
    let payload = k.payload(ly, h, key)?;
    tap::role("engram sum");
    let summed = comm.sum_partial(&payload)?;
    tap::role("engram");
    k.residual(h, value, &summed)
}

#[cfg(test)]
mod tests {
    use leo_mlx::graph;
    use leo_mlx::test::gpu_lock;
    use leo_tp::Identity;
    use leo_weights::WeightSource;

    use super::*;
    use crate::decode::engram_cfg;
    use crate::dspark::verify::tests::{CASES, Case, ROWS, assert_bits, model};
    use crate::fixtures::token_ids;
    use crate::kernels::dspark_verify::proj::ProjKernels;
    use crate::kernels::engram::Fp8Act;

    /// The projection kernels of the reduced model's rank (only `each_row` is used here).
    fn proj_kernels() -> ProjKernels {
        ProjKernels::new(crate::kernels::attn::tests::REDUCED_TP2).unwrap()
    }

    fn engram_shards() -> crate::fixtures::Weights {
        crate::fixtures::Weights::reduced().unwrap()
    }

    /// Engram layer `l` for rank `rank` of `size` from the checkpoint tensors.
    fn layer(
        m: &Model,
        w: &crate::fixtures::Weights,
        l: usize,
        rank: usize,
        size: usize,
    ) -> EngramLayer {
        let get = |n: &str| {
            w.get(&format!("language_model.layers.{l}.engram.{n}"))
                .unwrap()
        };
        EngramLayer::new(
            &engram_cfg(&m.cfg).unwrap(),
            rank,
            size,
            &get("wkv.weight"),
            &get("wkv.scales"),
            &get("q_weight"),
            &get("k_weight"),
        )
        .unwrap()
    }

    /// splitmix64
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn normal(&mut self) -> f32 {
            let u = 1.0 - (self.next() >> 11) as f64 / (1u64 << 53) as f64;
            let v = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
            ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
        }
    }

    /// Residuals h bf16 [R, hc · dim] at a scale per row (1e-2 .. 1e2); row 0 of the first case is all zeros (the
    /// dot == 0 gate).
    fn residuals(rng: &mut Rng, r: usize, n: usize, zero_first: bool) -> Array {
        let mut v = Vec::with_capacity(r * n);
        for j in 0..r {
            let s = 10f32.powi((j % 5) as i32 - 2);
            v.extend((0..n).map(|_| {
                if zero_first && j == 0 {
                    0.0
                } else {
                    rng.normal() * s
                }
            }));
        }
        ops::astype(&Array::from_slice(&v, &[r as i32, n as i32]), Dtype::BF16).unwrap()
    }

    fn row(a: &Array, j: i32) -> Array {
        let s = a.shape();
        ops::slice(a, &[j, 0], &[j + 1, s[1]], &[1, 1]).unwrap()
    }

    /// A short masked span can leave older real ids behind the -1. A verify block must
    /// read exactly the rows it would after a fresh start at the first post-image token.
    #[test]
    fn image_history_hash_verify_rows() {
        let _g = gpu_lock();
        let m = model();
        let prefix = [41, 52, 63];
        let tokens = [74, 85, 96, 107, 118, 129];
        let d = m.engram.depth;
        for bits in 0..1 << d {
            let mask: Vec<_> = (0..d).map(|i| bits & (1 << i) != 0).collect();
            let (_, history) = m
                .prefill
                .engram
                .hash_masked(&prefix, None, Some(&mask))
                .unwrap();
            let start = Array::from_slice(&history, &[1, d as i32]);
            let after = mask.iter().rposition(|&b| b).map_or(0, |i| i + 1);
            let (_, clean) = m.prefill.engram.hash(&prefix[after..], None).unwrap();
            for r in ROWS {
                let ids = &tokens[..r];
                let (next, block) =
                    prepare(&m, &Array::from_slice(ids, &[r as i32]), Some(&start)).unwrap();
                let (_, want_h) = m.prefill.engram.hash(ids, Some(&history)).unwrap();
                assert_eq!(next.to_vec::<i64>().unwrap(), want_h, "{mask:?} R{r}");
                let (want, _) = m.prefill.engram.hash(ids, Some(&clean)).unwrap();
                for (i, table) in m.engram.tables.iter().enumerate() {
                    let hashed =
                        Array::from_slice(&want[i], &[1, r as i32, (want[i].len() / r) as i32]);
                    let (w, s) = table.call(&hashed).unwrap();
                    let rows =
                        ops::reshape(&decode_rows(&w, &s).unwrap(), &[r as i32, -1]).unwrap();
                    assert_bits(&format!("{mask:?} R{r} layer {i}"), &block.rows[i], &rows);
                }
            }
        }
    }

    /// The block's hash on every case and R equals R one-token hashes chained through the history (ids per
    /// layer, rows and history), and the new history equals the verify cache's slot 6 (`rollback_R<r>_a<r-1>` /
    /// `decode_<r>`).
    #[test]
    fn block_hash_equals_sequential_tokens() {
        let _g = gpu_lock();
        let m = model();
        let e = &m.engram;
        for name in CASES {
            let case = Case::open(name);
            let start = case.prefill(&m.cfg).layers[0].history.clone();
            for r in ROWS {
                let ids = case.ids(r);
                let (history, block) =
                    prepare(&m, &Array::from_slice(&ids, &[r as i32]), Some(&start)).unwrap();
                let after = case.rollback(r, r - 1, &m.cfg);
                assert_bits(
                    &format!("{name} R{r} history"),
                    &history,
                    &after.layers[0].history,
                );
                let mut h = start.clone();
                let mut seq: Vec<Vec<Array>> = vec![Vec::new(); e.tables.len()];
                for &t in &ids {
                    let (next, hashed) = e
                        .hasher
                        .call(&Array::from_slice(&[t], &[1, 1]), &h)
                        .unwrap();
                    for (i, (ids, table)) in hashed.iter().zip(e.tables.iter()).enumerate() {
                        let (w, s) = table.call(ids).unwrap();
                        seq[i].push(decode_rows(&w, &s).unwrap());
                    }
                    h = next;
                }
                assert_bits(&format!("{name} R{r} chained history"), &history, &h);
                for (i, rows) in block.rows.iter().enumerate() {
                    let want = ops::concatenate(&seq[i].iter().collect::<Vec<_>>(), 0).unwrap();
                    assert_bits(&format!("{name} R{r} Engram {i} rows"), rows, &want);
                }
            }
        }
        // a fresh cache: the all -1 history
        let ids = [11u32, 22, 33];
        let (h0, b0) = prepare(&m, &Array::from_slice(&ids, &[3]), None).unwrap();
        let fresh = Array::from_slice(&vec![-1i64; e.depth], &[1, e.depth as i32]);
        let (h1, b1) = prepare(&m, &Array::from_slice(&ids, &[3]), Some(&fresh)).unwrap();
        assert_bits("fresh history", &h0, &h1);
        assert_bits("fresh rows", &b0.rows[0], &b1.rows[0]);
    }

    /// `each_row` of this rank's wkv rows equals each row's single-row projection (the decode `project`) bitwise, on
    /// a real block's rows, for the whole wkv and both halves of the split.
    #[test]
    fn each_row_equals_single_row_projection() {
        let _g = gpu_lock();
        let m = model();
        let pk = proj_kernels();
        let act = Fp8Act::new().unwrap();
        let w = engram_shards();
        let case = Case::open("300-random");
        let start = case.prefill(&m.cfg).layers[0].history.clone();
        let r = 6;
        let (_, block) = prepare(
            &m,
            &Array::from_slice(&case.ids(r), &[r as i32]),
            Some(&start),
        )
        .unwrap();
        for (i, &l) in m.engram.layer_ids.iter().enumerate() {
            for (rank, size) in [(0, 1), (0, 2), (1, 2)] {
                let ly = layer(&m, &w, l, rank, size);
                let (key, value) = project_rows(&ly, &pk, &block.rows[i]).unwrap();
                for j in 0..r as i32 {
                    let (k1, v1) = ly.project(&row(&block.rows[i], j), &act).unwrap();
                    let what = format!("layer {l} rank {rank}/{size} row {j}");
                    assert_bits(&format!("{what} key"), &row(&key, j), &k1);
                    assert_bits(&format!("{what} value"), &row(&value, j), &v1);
                }
            }
        }
    }

    /// The projections ahead give each Engram layer the output that `run` alone gives, bit for bit, for R = 1 ..= 6;
    /// each is submitted after the layer it follows, and the wait for that layer keeps every bf16 bit pattern.
    #[test]
    fn ahead_equals_run() {
        let _g = gpu_lock();
        let m = model();
        let pk = proj_kernels();
        let comm = Identity::new(0, 1);
        let mut rng = Rng(0xa4ead);
        let next = |b: &EngramBlock| b.ahead.as_ref().map(|a| a.0);
        for r in 1..=6 {
            let h = residuals(&mut rng, r, m.cfg.hc_mult() * m.cfg.dim(), false);
            let ids: Vec<u32> = (0..r as u32).map(|j| 1000 * j + 7).collect();
            let ids = Array::from_slice(&ids, &[r as i32]);
            let [mut block, alone] = [(); 2].map(|()| prepare(&m, &ids, None).unwrap().1);
            let mut due = Vec::new();
            for l in 0..m.cfg.n_layers() {
                if m.engram.layer_ids.contains(&l) {
                    assert_eq!(next(&block), Some(l));
                    let [got, want] =
                        [&block, &alone].map(|b| run(&m, &pk, l, &h, b, &comm).unwrap());
                    assert_bits(&format!("R{r} layer {l}"), &got, &want);
                }
                let before = next(&block);
                project_ahead(&m, &pk, l, &h, &mut block).unwrap();
                if next(&block) != before {
                    due.push((l, next(&block).unwrap()));
                }
            }
            assert_eq!(due, [(0, 1), (1, 14)]);
        }
        let every: Vec<u16> = (0..=u16::MAX).collect();
        let every = ops::view(&Array::from_slice(&every, &[2, 1 << 15]), Dtype::BF16).unwrap();
        let h = residuals(&mut rng, 1, 8, false);
        let waiting = after(&every, &h).unwrap();
        let mut seen = vec![waiting.clone()];
        let mut at = 0;
        while at < seen.len() {
            seen.extend(graph::inputs(&seen[at]).unwrap());
            at += 1;
        }
        assert!(
            seen.iter().any(|a| graph::id(a) == graph::id(&h)),
            "the rows do not wait for h"
        );
        assert_bits("every bf16", &waiting, &every);
    }

    /// What the tests of whole blocks share: the kernels, the decode Engram's activation, each Engram layer split over two
    /// ranks.
    struct Bench<'a> {
        m: &'a Model,
        proj: ProjKernels,
        act: Fp8Act,
        split: Vec<[EngramLayer; 2]>,
    }

    impl<'a> Bench<'a> {
        fn new(m: &'a Model) -> Self {
            let w = engram_shards();
            let ids = &m.engram.layer_ids;
            Self {
                m,
                proj: proj_kernels(),
                act: Fp8Act::new().unwrap(),
                split: ids
                    .iter()
                    .map(|&l| [0, 1].map(|rank| layer(m, &w, l, rank, 2)))
                    .collect(),
            }
        }

        /// `run` of every Engram layer on `block` and a random residual, on the whole wkv (`Identity(0, 1)`): the same as
        /// the split path (ranks 0 and 1 of 2, their payloads summed as TpAllSum does) and as the decode one-token Engram
        /// of each row alone, whose decoded table rows are `alone`'s, per Engram layer.
        fn check(&self, rng: &mut Rng, what: &str, block: &EngramBlock, alone: &[Array]) {
            let (e, comm) = (&self.m.engram, Identity::new(0, 1));
            let (hc, dim) = (self.m.cfg.hc_mult(), self.m.cfg.dim());
            for (i, &l) in e.layer_ids.iter().enumerate() {
                let rows = &block.rows[i];
                let r = rows.shape()[0];
                let h = residuals(rng, r as usize, hc * dim, r == 2);
                let whole = run(self.m, &self.proj, l, &h, block, &comm).unwrap();
                let split = self.split[i].each_ref();
                let kv = split.map(|ly| project_rows(ly, &self.proj, rows).unwrap());
                let p = [0, 1].map(|k| e.fold.payload(split[k], &h, &kv[k].0).unwrap());
                let total = ops::add(&p[0], &p[1]).unwrap();
                for (rank, (_, value)) in kv.iter().enumerate() {
                    let got = e.fold.residual(&h, value, &total).unwrap();
                    assert_bits(&format!("{what} layer {l} rank {rank} split"), &got, &whole);
                }
                for j in 0..r {
                    let hj = ops::reshape(&row(&h, j), &[hc as i32, dim as i32]).unwrap();
                    let want = e.layers[i]
                        .forward(&hj, &row(&alone[i], j), &self.act, &comm)
                        .unwrap();
                    let want = ops::reshape(&want, &[1, (hc * dim) as i32]).unwrap();
                    let what = format!("{what} layer {l} row {j} = one token");
                    assert_bits(&what, &row(&whole, j), &want);
                }
            }
        }
    }

    /// One stream's block of 1 to 6 and 8 rows: the split path, the whole one and the decode one-token Engram agree.
    #[test]
    fn split_equals_whole_and_one_token_rows() {
        let _g = gpu_lock();
        let m = model();
        let bench = Bench::new(&m);
        let case = Case::open("1101-random");
        let start = case.prefill(&m.cfg).layers[0].history.clone();
        let mut rng = Rng(0xd3e7);
        for r in [1usize, 2, 3, 4, 5, 6, 8] {
            let ids: Vec<u32> = (0..r).map(|j| case.ids(6)[j % 6] + j as u32 / 6).collect();
            let (_, block) =
                prepare(&m, &Array::from_slice(&ids, &[r as i32]), Some(&start)).unwrap();
            bench.check(&mut rng, &format!("R{r}"), &block, &block.rows);
        }
        // layer 0 has no Engram
        let (_, block) = prepare(&m, &Array::from_slice(&[1u32], &[1]), None).unwrap();
        let h = residuals(&mut rng, 1, m.cfg.hc_mult() * m.cfg.dim(), false);
        assert!(run(&m, &bench.proj, 0, &h, &block, &Identity::new(0, 1)).is_err());
    }

    /// The joined rows of 1 to 8 streams, as the batched step (a row each) and the batched verify (1 to 3 rows each, 24 at
    /// most) give them: every row equals the decode one-token Engram of its stream alone. Stream 0 starts fresh.
    #[test]
    fn streams_equal_one_token_rows() {
        let _g = gpu_lock();
        let m = model();
        let bench = Bench::new(&m);
        let ids = |v: &[u32]| Array::from_slice(v, &[v.len() as i32]);
        let mut caches: Vec<crate::Cache> = (0..8u64)
            .map(|s| {
                let mut cache = m.new_cache();
                cache.layers.truncate(1);
                if s > 0 {
                    let prompt = token_ids(s as usize, 40 + s, m.cfg.vocab());
                    cache.layers[0].history = prepare(&m, &ids(&prompt), None).unwrap().0;
                }
                cache
            })
            .collect();
        let mut rng = Rng(0x57e4);
        for n in 1..=8usize {
            for verify in [false, true] {
                let blocks: Vec<Array> = (0..n)
                    .map(|s| {
                        let r = if !verify {
                            1
                        } else if n == 8 {
                            3
                        } else {
                            1 + (s + n) % 3
                        };
                        ids(&token_ids(r, (10 * n + s) as u64, m.cfg.vocab()))
                    })
                    .collect();
                let mut alone: Vec<Vec<Array>> = vec![Vec::new(); m.engram.layer_ids.len()];
                for (s, block) in blocks.iter().enumerate() {
                    let history = (s > 0).then(|| &caches[s].layers[0].history);
                    let (_, own) = prepare(&m, block, history).unwrap();
                    for (all, rows) in alone.iter_mut().zip(own.rows) {
                        all.push(rows);
                    }
                }
                let alone: Vec<Array> = alone
                    .iter()
                    .map(|a| ops::concatenate(&a.iter().collect::<Vec<_>>(), 0).unwrap())
                    .collect();
                let streams: Vec<&mut crate::Cache> = caches[..n].iter_mut().collect();
                let (_, block) = crate::batch::engram::prepare(&m, &blocks, &streams).unwrap();
                let what = format!("{n} streams, {} rows", alone[0].shape()[0]);
                bench.check(&mut rng, &what, &block, &alone);
            }
        }
    }

    /// Blocks of 1 to 6 rows and the 8 to 24 of several streams reach exactly the pipelines compiled at load, on the
    /// whole wkv and on either rank of two.
    #[test]
    fn blocks_reach_the_pipelines_compiled_at_load() {
        let _g = gpu_lock();
        let m = model();
        let bench = Bench::new(&m);
        let (hc, dim) = (m.cfg.hc_mult(), m.cfg.dim());
        let mut rng = Rng(0x1ad);
        for of in 0..3 {
            let layers: Vec<&EngramLayer> = (0..m.engram.layers.len())
                .map(|i| match of {
                    0 => &m.engram.layers[i],
                    rank => &bench.split[i][rank - 1],
                })
                .collect();
            let fold = VerifyEngram::new(hc, dim, m.cfg.norm_eps()).unwrap();
            fold.warm(layers[0]).unwrap();
            let compiled = fold.ran.take();
            assert_eq!(compiled.len(), 2, "{compiled:?}");
            for r in [1, 2, 3, 4, 5, 6, 8, 16, 24] {
                let h = residuals(&mut rng, r, hc * dim, false);
                let ids = token_ids(r, r as u64, m.cfg.vocab());
                let (_, block) = prepare(&m, &Array::from_slice(&ids, &[r as i32]), None).unwrap();
                for (ly, rows) in layers.iter().zip(&block.rows) {
                    let (key, value) = project_rows(ly, &bench.proj, rows).unwrap();
                    forward_rows(&fold, ly, &h, &key, &value, &Identity::new(0, 1)).unwrap();
                }
            }
            assert_eq!(fold.ran.take(), compiled);
        }
    }
}
