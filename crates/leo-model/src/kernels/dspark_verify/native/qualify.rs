//! Whether a launch runs batched calls on the tensor unit, [`NativeProj`], with Engram's projection, the index queries and
//! the MoE's shared expert, and [`NativeHead`] together: [`Model::qualify_tensor_unit`], once per launch, on every rank. A
//! rank passes when
//!
//! 1. its GPU and macOS build are in [`QUALIFIED`] (the runtime Metal compiler belongs to the build). The kernel
//!    sources and the tiles are pinned by the unit tests `sources_are_qualified`;
//! 2. the fixtures ([`fixture`], the head's, [`native_head::qualify`], Engram's, [`super::engram`], the index queries',
//!    [`super::query`], and the shared expert's, [`super::shared`]) give every row the same bytes at every tile position,
//!    beside every neighbour and at every N they run: a short form of the byte tests in `native::tests`,
//!    `native_head::tests`, `native::engram::tests`, `native::query::tests` and `native::shared::tests`;
//! 3. the weights keep the limits inside which no sum overflows, and with them, for the projections, Engram's, the index
//!    queries and the shared expert of every layer, every product is a normal fp32 value ([`Weights`],
//!    [`native_head::qualify::check`]).
//!
//! The ranks then exchange the results with one digest of the fixtures. Unless all pass with the same digest, every rank
//! keeps [`super::super::proj`]'s kernels, the grouped MoE's tiles and `crate::head`'s.

use std::time::Instant;

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, eval, ops};
use leo_tp::Collective;
use sha2::{Digest, Sha256};

use super::{NativeProj, Operand, TILE_OUTPUTS, Tile};
use crate::Model;
use crate::config::{QuantMode, QuantSpec};
use crate::dspark::draft::Draft;
use crate::kernels::def::{KernelDef, Spec, int_template, kernel_file};
use crate::kernels::dspark_verify::native_head::{self, NativeHead};
use crate::kernels::dspark_verify::proj::{int, threads, v};
use crate::load::{LayerWeights, Proj};

/// The (GPU, macOS build) pairs on which the byte tests have passed. Requalify before adding one: docs/kernels.md,
/// "Dense projections on the tensor unit".
const QUALIFIED: [(&str, &str); 1] = [("Apple M5 Ultra", "26C62")];

pub(super) fn pinned(gpu: &str, build: &str) -> Result<()> {
    ensure!(
        QUALIFIED.contains(&(gpu, build)),
        "{gpu} on macOS build {build} is not qualified"
    );
    Ok(())
}

/// Err unless this machine is in [`QUALIFIED`].
pub(crate) fn qualified_machine() -> Result<()> {
    pinned(&leo_mlx::gpu_name()?, &leo_lock::os_build()?)
}

const WEIGHTS: KernelDef = KernelDef {
    name: "leo_native_weights",
    inputs: &["w", "s"],
    outputs: &["bad"],
    source: kernel_file!("leo/native_proj/weights.metal"),
    header: None,
};

/// The scale bytes of weights with a value other than zero. While an activation's byte (105, act_quant's floor, or more)
/// and a weight's sum to 146 ..= 351, a product of two nonzero codes is a normal fp32 value and no sum of 6,144 products
/// overflows.
const SCALE_MIN: usize = 41;
const SCALE_MAX: usize = 246;

/// The scan of a matrix for groups outside the limits: an E4M3 NaN code, or a scale byte outside [`SCALE_MIN`] ..=
/// [`SCALE_MAX`] (0 is taken for a group of zeros: `load::woa_mxfp8` writes it there).
pub(super) struct Weights(MetalKernel);

impl Weights {
    /// Groups of 32 values per threadgroup.
    const GROUPS: usize = 32;

    pub fn new() -> Result<Self> {
        Ok(Self(WEIGHTS.build()?))
    }

    /// Lazy: u32 counts, whose sum is `p`'s groups outside the limits.
    pub fn bad(&self, p: &Proj) -> Result<Array> {
        let groups: usize = p.scales.shape().iter().map(|&n| n as usize).product();
        let spec = Spec {
            inputs: vec![
                (p.weight.shape(), Dtype::U32),
                (p.scales.shape(), Dtype::U8),
            ],
            template: int_template([("LO", int(SCALE_MIN)), ("HI", int(SCALE_MAX))]),
            grid: [threads(groups * 32), 1, 1],
            threadgroup: [threads(Self::GROUPS * 32), 1, 1],
            outputs: vec![v(&[groups.div_ceil(Self::GROUPS)], Dtype::U32)],
        };
        Ok(spec.call(&self.0, &[&p.weight, &p.scales])?.remove(0))
    }

    /// Err naming the first matrix of `layers` outside the limits.
    fn check(&self, layers: &[LayerWeights]) -> Result<()> {
        let mut all = Vec::with_capacity(5 * layers.len());
        for (l, w) in layers.iter().enumerate() {
            let a = &w.attn;
            all.extend([
                (l, "wq_a", &a.wq_a),
                (l, "wkv", &a.wkv),
                (l, "wq_b", &a.wq_b),
                (l, "wo_a", &a.wo_a_mx),
                (l, "wo_b", &a.wo_b),
            ]);
        }
        self.limits(&all)
    }

    /// Err naming the first of the matrices (layer, name, weights) outside the limits.
    fn limits(&self, all: &[(usize, &str, &Proj)]) -> Result<()> {
        let bad = (all.iter())
            .map(|m| self.bad(m.2))
            .collect::<Result<Vec<_>>>()?;
        eval(&bad.iter().collect::<Vec<_>>())?;
        for ((l, what, _), b) in all.iter().zip(bad) {
            let n: u32 = b.to_vec::<u32>()?.iter().sum();
            ensure!(
                n == 0,
                "layer {l} {what}: {n} groups of 32 weights outside the limits"
            );
        }
        Ok(())
    }
}

/// The shape (N, K) of the matrices `all` of one operator, each with its layer: one shape, which whole tiles `t` cover, and
/// weights inside the limits. None without a matrix.
pub(super) fn one_shape(
    what: &str,
    t: &Tile,
    all: &[(usize, &Proj)],
) -> Result<Option<(usize, usize)>> {
    let Some((_, first)) = all.first() else {
        return Ok(None);
    };
    let shape = t.covers(what, first)?;
    for (l, w) in all {
        ensure!(
            t.covers(what, w)? == shape,
            "layer {l} {what}: another shape than the first layer's"
        );
    }
    let all: Vec<_> = all.iter().map(|&(l, w)| (l, what, w)).collect();
    Weights::new()?.limits(&all)?;
    Ok(Some(shape))
}

/// The fixture's activation rows.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Row {
    /// Random codes and scales.
    Random,
    /// 2^8, 2^-9, -2^8, ... against [`cancelling`] weights: what a sum keeps of the small products depends on its order.
    Cancel,
    /// [`Row::Random`] with its columns in reverse.
    Reverse,
    Zero,
    /// The largest codes at a large scale.
    Large,
    /// A NaN and an infinity among [`Row::Random`]'s values.
    NonFinite,
}

use Row::{Cancel, Large, NonFinite, Random, Reverse, Zero};

pub(crate) const KINDS: [Row; 6] = [Random, Cancel, Reverse, Zero, Large, NonFinite];

/// A call of a fixture: N, and its rows from the first on, repeated.
pub(crate) type Call = (usize, &'static [Row]);

/// The fixture's calls. The first call holds the two rows whose bytes every later occurrence must have; the next two
/// have both at every tile position.
pub(super) const CALLS: [Call; 8] = [
    (9, &[Random, Zero, Zero, Zero, Cancel, Zero, Zero, Zero]),
    (32, &[Random, Cancel]),
    (32, &[Cancel, Random]),
    (16, &[NonFinite, Random, Large, Cancel]),
    (17, &[Cancel, Reverse, Random, NonFinite]),
    (24, &[Large, Cancel, NonFinite, Random, Reverse]),
    (31, &[Random, NonFinite, Cancel]),
    (12, &[Zero, Cancel, Large, Random, Reverse]),
];

/// splitmix32: the fixture's fixed pseudo-random numbers.
pub(crate) fn mix(i: usize) -> u32 {
    let mut z = (i as u32).wrapping_mul(0x9E37_79B9);
    z = (z ^ (z >> 16)).wrapping_mul(0x21F0_AAAD);
    z = (z ^ (z >> 15)).wrapping_mul(0x735A_2D97);
    z ^ (z >> 15)
}

/// An E4M3 value.
pub(super) fn e4m3(code: u8) -> f32 {
    let (e, m) = (i32::from(code >> 3 & 15), f32::from(code & 7));
    let a = if e == 0 {
        m * 2f32.powi(-9)
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    };
    if code & 128 != 0 { -a } else { a }
}

/// A random E4M3 code other than its two NaNs.
pub(super) fn code(i: usize) -> u8 {
    let c = (mix(i) >> 9) as u8;
    if c & 127 == 127 { c - 1 } else { c }
}

/// The [`KINDS`] of an operand of `k` columns: f32 [6, k].
pub(super) fn rows(k: usize) -> Array {
    let random = |j: usize| e4m3(code(j)) * 2f32.powi((mix(j / 32 + 7919) % 9) as i32 - 6);
    let value = |kind: Row, j: usize| match kind {
        Random => random(j),
        Cancel => [256.0, 2f32.powi(-9), -256.0][j % 3],
        Reverse => random(k - 1 - j),
        Zero => 0.0,
        Large => 448.0 * 2f32.powi(40) * if j.is_multiple_of(2) { 1.0 } else { -1.0 },
        NonFinite => match j % (k / 4) {
            37 => f32::NAN,
            1000 => f32::INFINITY,
            _ => random(j),
        },
    };
    let x: Vec<f32> = KINDS
        .iter()
        .flat_map(|&kind| (0..k).map(move |j| value(kind, j)))
        .collect();
    Array::from_slice(&x, &[KINDS.len() as i32, int(k)])
}

/// Codes of one row of weights for [`Row::Cancel`]: zeros but for three triples 2^8, 2^-9, 2^8 at columns 0, 1 and 2
/// (mod 3), whose products are 2^16, 2^-18 and -2^16: one within a step of K, one across steps, one across parts.
fn cancelling(row: usize, k: usize) -> Vec<u8> {
    let mut w = vec![0u8; k];
    let part = k / 8;
    let near = mix(row) as usize % (k / 32) * 32;
    let mut put = |at: [usize; 3]| {
        for (class, (at, c)) in at.into_iter().zip([0x78, 0x01, 0x78]).enumerate() {
            // the next column of the class
            w[at + (class + 3 - at % 3) % 3] = c;
        }
    };
    put([near, near + 6, near + 12]);
    let start = row % 8 * part;
    let spread = |i: usize| start + mix(row * 3 + i) as usize % (part - 3);
    put([spread(0), spread(1), spread(2)]);
    let far = |i: usize| (row + 3 * i) % 8 * part + mix(row * 5 + i) as usize % (part - 3);
    put([far(0), far(1), far(2)]);
    w
}

/// MXFP8 weights [n, k]: tiles of 32 random rows and of 32 [`cancelling`] rows in turn.
pub(super) fn weights(n: usize, k: usize) -> Result<Proj> {
    const DISTINCT: usize = 2 * TILE_OUTPUTS;
    let (mut codes, mut scales) = (Vec::with_capacity(DISTINCT * k), Vec::new());
    for row in 0..DISTINCT {
        let random = row < TILE_OUTPUTS;
        if random {
            codes.extend((0..k).map(|j| code(row * k + j + 104_729)));
        } else {
            codes.extend(cancelling(row, k));
        }
        scales.extend((0..k / 32).map(|g| match random {
            true => 122 + (mix(row * k + g + 1_299_709) % 8) as u8,
            false => 127,
        }));
    }
    let words: Vec<u32> = codes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let index: Vec<i32> = (0..n).map(|row| int(row % DISTINCT)).collect();
    let index = Array::from_slice(&index, &[int(n)]);
    let all = |a: &Array| ops::take(a, &index, 0);
    let p = Proj {
        weight: all(&Array::from_slice(&words, &[int(DISTINCT), int(k / 4)]))?,
        scales: all(&Array::from_slice(&scales, &[int(DISTINCT), int(k / 32)]))?,
        spec: QuantSpec {
            bits: 8,
            mode: QuantMode::Mxfp8,
            group_size: 32,
        },
    };
    eval(&[&p.weight, &p.scales])?;
    Ok(p)
}

/// The first N rows of an operand, as outputs of a call.
pub(super) fn stored(o: Operand) -> Result<Vec<Array>> {
    let cut = |a: &Array| ops::slice(a, &[0, 0], &[int(o.rows), a.shape()[1]], &[1, 1]);
    Ok(vec![cut(&o.codes)?, cut(&o.scales)?])
}

/// Runs [`CALLS`] of every operator on fixed weights and compares, by bytes, every occurrence of [`Row::Random`] and
/// [`Row::Cancel`] with the first. Returns the digest of those first rows' outputs, the same on every rank.
pub(super) fn fixture(k: &NativeProj) -> Result<[u8; 32]> {
    let d = k.dims;
    let angles: Vec<f32> = (0..KINDS.len() * d.rope_dim / 2)
        .map(|i| mix(i + 31) as f32 * 2f32.powi(-30))
        .collect();
    let table = |f: fn(f32) -> f32| {
        let v: Vec<f32> = angles.iter().map(|&a| f(a)).collect();
        Array::from_slice(&v, &[KINDS.len() as i32, int(d.rope_dim / 2)])
    };
    let (cos, sin) = (table(f32::cos), table(f32::sin));
    let mut digest = Sha256::new();

    let (wq_a, wkv) = (weights(d.q_lora, d.dim)?, weights(d.head_dim, d.dim)?);
    same_rows("wq_a + wkv", &rows(d.dim), &CALLS, &mut digest, |x, _| {
        let (qa, kv) = k.pair(&k.pack(x)?, &wq_a, &wkv)?;
        Ok(vec![qa, kv])
    })?;
    drop((wq_a, wkv));
    let wq_b = weights(d.heads * d.head_dim, d.q_lora)?;
    same_rows("wq_b", &rows(d.q_lora), &CALLS, &mut digest, |x, rows| {
        let at = |t: &Array| ops::take(t, rows, 0);
        Ok(vec![k.wqb_rope(
            &k.pack(x)?,
            &wq_b,
            &at(&cos)?,
            &at(&sin)?,
        )?])
    })?;
    drop(wq_b);
    let wo_a = weights(d.o_groups * d.o_lora, d.woa_k())?;
    let heads = rows(d.heads * d.head_dim);
    same_rows("wo_a", &heads, &CALLS, &mut digest, |x, _| {
        stored(k.woa(&k.pack(x)?, &wo_a)?)
    })?;
    drop(wo_a);
    let wo_b = weights(d.dim, d.wo_b_k())?;
    same_rows("wo_b", &rows(d.wo_b_k()), &CALLS, &mut digest, |x, _| {
        Ok(vec![k.wo_b(&k.pack(x)?, &wo_b)?])
    })?;
    Ok(digest.finalize().into())
}

/// The fixture of one operator: `calls` on the rows `kinds` f32 [6, K] ([`KINDS`]). `call` takes the rows and their
/// [`KINDS`] indices i32 [N].
pub(crate) fn same_rows(
    what: &str,
    kinds: &Array,
    calls: &[Call],
    digest: &mut Sha256,
    call: impl Fn(&Array, &Array) -> Result<Vec<Array>>,
) -> Result<()> {
    let mut outs = Vec::with_capacity(calls.len());
    for &(n, pattern) in calls {
        let index: Vec<i32> = (0..n)
            .map(|r| KINDS.iter().position(|x| *x == pattern[r % pattern.len()]))
            .map(|i| i.expect("a kind") as i32)
            .collect();
        let index = Array::from_slice(&index, &[int(n)]);
        outs.push(call(&ops::take(kinds, &index, 0)?, &index)?);
    }
    eval(&outs.iter().flatten().collect::<Vec<_>>())?;
    let mut first: [Option<Vec<Vec<u8>>>; 2] = [None, None];
    for ((n, pattern), out) in calls.iter().zip(&outs) {
        let bytes = out
            .iter()
            .map(|a| {
                let words = ops::view(a, Dtype::U8)?.to_vec::<u8>()?;
                ensure!(words.len().is_multiple_of(*n), "{what}: {n} rows");
                Ok(words)
            })
            .collect::<Result<Vec<_>>>()?;
        for r in 0..*n {
            let slot = match pattern[r % pattern.len()] {
                Random => 0,
                Cancel => 1,
                _ => continue,
            };
            let row = || {
                bytes
                    .iter()
                    .map(|b| &b[r * b.len() / n..(r + 1) * b.len() / n])
            };
            match &first[slot] {
                Some(want) => ensure!(
                    row().eq(want.iter().map(Vec::as_slice)),
                    "{what}: row {r} of {n} has other bytes than the same row in the first call"
                ),
                None => {
                    row().for_each(|b| digest.update(b));
                    first[slot] = Some(row().map(<[u8]>::to_vec).collect());
                }
            }
        }
    }
    Ok(())
}

/// What a rank tells the others: 1 and its digest, or zeros when it did not pass.
const WORDS: usize = 9;

pub(super) fn words(digest: Option<[u8; 32]>) -> [i32; WORDS] {
    let mut words = [0i32; WORDS];
    if let Some(d) = digest {
        words[0] = 1;
        for (w, b) in words[1..].iter_mut().zip(d.as_chunks::<4>().0) {
            *w = i32::from_le_bytes(*b);
        }
    }
    words
}

/// Why the ranks do not all run the kernels, None when every rank passed with the same digest; the same answer on every
/// rank. `mine`: this rank's digest, None when it did not pass. Every rank must call it. Err: the exchange itself failed.
pub(super) fn disagreement(
    comm: &dyn Collective,
    mine: Option<[u8; 32]>,
) -> Result<Option<String>> {
    let all = comm.all_gather(&Array::from_slice(&words(mine), &[1, WORDS as i32]))?;
    let all = all.to_vec::<i32>()?;
    ensure!(
        all.len() == comm.size() * WORDS,
        "{} words of {} ranks",
        all.len(),
        comm.size()
    );
    let ranks = all.as_chunks::<WORDS>().0;
    if let Some(rank) = ranks.iter().position(|w| w[0] != 1) {
        return Ok(Some(format!("rank {rank} does not qualify")));
    }
    Ok(ranks
        .iter()
        .any(|w| w != &ranks[0])
        .then(|| "the ranks' fixtures have other bytes".into()))
}

impl Model {
    /// Puts batched calls of two or more streams on the tensor unit if every rank qualifies (the module's text): the dense
    /// projections, Engram's, the index queries, the MoE's shared expert and the head of ragged verifies of 9 to 32 rows, and
    /// the head of `draft`'s passes of 9 to 40. Else leaves them all on their other kernels. Logs which, and why. Every rank
    /// calls it once, after its load and before its first verify; a rank whose own check fails still takes part in the
    /// exchange. Returns whether they are on. Err when the verify kernels do not build or the exchange fails, never for a
    /// check.
    pub fn qualify_tensor_unit(
        &self,
        draft: Option<&mut Draft>,
        comm: &dyn Collective,
    ) -> Result<bool> {
        let mut kernels = crate::dspark::verify::kernels(self)?;
        let k = &mut kernels.2;
        let t = Instant::now();
        let mut fixture_ms = 0.0;
        let mine = (|| {
            qualified_machine()?;
            let native = NativeProj::new(k.attn.dims)?;
            let head = NativeHead::new()?;
            NativeHead::check(&self.head_half.shape())?;
            let mut digest = Sha256::new();
            digest.update(fixture(&native).context("the start-up fixture")?);
            native_head::qualify::fixture(&head, k.attn.dims.dim, &mut digest)
                .context("the head's start-up fixture")?;
            fixture_ms = t.elapsed().as_secs_f64() * 1e3;
            Weights::new()?.check(&self.layers)?;
            let mut norms = vec![("the final norm", &self.norm)];
            norms.extend(draft.iter().map(|d| ("the draft's final norm", d.norm())));
            // the draft's head too: `Draft::load` gives it this very array
            native_head::qualify::check(&self.head_half, &norms)?;
            let of_draft = draft.is_some().then(NativeHead::new).transpose()?;
            let e = &self.engram;
            let wkv = e.layers.iter().map(crate::dspark::verify::engram::wkv);
            let wkv: Vec<_> = e.layer_ids.iter().copied().zip(wkv).collect();
            let digest = super::engram::qualify(&native, &wkv, digest.finalize().into())?;
            let indexers = self.layers.iter().map(|w| w.attn.indexer.as_ref());
            let wq_b: Vec<_> = (indexers.enumerate())
                .filter_map(|(l, i)| Some((l, &i?.wq_b)))
                .collect();
            let digest = super::query::qualify(&native, &wq_b, digest)?;
            let shared: Vec<_> = (self.layers.iter().map(|w| &w.ffn).enumerate())
                .map(|(l, w)| {
                    let w = [
                        &w.shared_experts_w1,
                        &w.shared_experts_w2,
                        &w.shared_experts_w3,
                    ];
                    (l, w)
                })
                .collect();
            let digest = super::shared::qualify(&native, &shared, digest)?;
            anyhow::Ok((native, head, of_draft, digest))
        })();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let others = disagreement(comm, mine.as_ref().ok().map(|m| m.3))?;
        let why = match (&mine, others) {
            (Err(e), _) => Some(format!("{e:#}")),
            (Ok(_), others) => others,
        };
        let (native, head, of_draft) = match (mine, why) {
            (Ok((native, head, of_draft, digest)), None) => {
                tracing::info!(
                    ms,
                    fixture_ms,
                    digest = hex::encode(&digest[..8]),
                    "batched calls: verify projections, Engram, index queries, shared expert and head on the tensor unit at 9 to 32 rows, draft head at 9 to 40"
                );
                (Some(native), Some(head), of_draft)
            }
            (_, why) => {
                let why = why.unwrap_or_default();
                tracing::warn!(
                    ms,
                    why,
                    "batched calls: verify projections and shared expert on the wide tiles, Engram and index queries on each_row, verify and draft head on leo_head_rows"
                );
                (None, None, None)
            }
        };
        (k.native, k.native_head) = (native, head);
        if let Some(d) = draft {
            d.native_head = of_draft;
        }
        Ok(k.native.is_some())
    }
}
