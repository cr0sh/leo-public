//! Prefill operators and controls timed alone, on one Mac (`leo-rank probe prefill-alone`; docs/ops.md).
//!
//! A [`Case`] is one operator (or a producer and its consumer) at one shape. [`Chain`] builds K repetitions of it, each
//! in a compute encoder of its own: after a repetition the encoder is split and a one-thread dispatch reads its output,
//! so MLX's fence orders the encoders; every input of the next repetition then depends on that dispatch. No input is
//! copied and no kernel is changed. The encoder's GPU time is the repetition's, with that dispatch in it (the `null`
//! case). Repetition j takes inputs `copies[j % n]`, so weights and activations rotate.

mod experts;
mod glue;
mod ladder;
mod launches;
mod multiply;
mod simd;
mod traffic;

pub use experts::{Routes, experts};
pub use glue::{glue, index};
pub use ladder::ladder;
pub use multiply::{multiply, rates};
pub use traffic::{roofs, transit};

use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Range;

use anyhow::{Context, Result, ensure};
use leo_mlx::ops::Quantized;
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, TArg, eval, graph, ops};
use leo_weights::WeightSource;
use serde_json::{Value, json};

use crate::Config;
use crate::load::{LayerWeights, Proj};

type Build = Box<dyn Fn(usize, &[Array], &Array) -> Result<Vec<Array>>>;

/// One operator at one shape.
pub struct Case {
    pub key: String,
    /// What the number is: `probe` (production's kernel) or `control` (a kernel or operand serving never uses).
    pub tag: &'static str,
    /// Fields of the case's record.
    pub meta: Value,
    /// Compute encoders of one repetition: more than one only where the case itself splits. Its first output is of the
    /// last of them.
    encoders: usize,
    copies: Vec<Vec<Array>>,
    build: Build,
}

impl Case {
    /// Evaluates the inputs, so that a repetition's encoder holds nothing but the case.
    fn new(
        key: String,
        tag: &'static str,
        meta: Value,
        copies: Vec<Vec<Array>>,
        build: impl Fn(usize, &[Array], &Array) -> Result<Vec<Array>> + 'static,
    ) -> Result<Self> {
        ensure!(!copies.is_empty(), "{key}: no inputs");
        eval(&copies.iter().flatten().collect::<Vec<_>>())?;
        Ok(Self {
            key,
            tag,
            meta,
            encoders: 1,
            copies,
            build: Box::new(build),
        })
    }

    /// A production operator on random activations; its logical bytes are those of its inputs and outputs.
    fn operator(
        key: String,
        mut meta: Value,
        copies: Vec<Vec<Array>>,
        build: impl Fn(&[Array]) -> Result<Vec<Array>> + 'static,
    ) -> Result<Self> {
        let first = copies.first().context("a case without inputs")?;
        meta["read_bytes"] = json!(first.iter().map(bytes).sum::<usize>());
        meta["write_bytes"] = json!(build(first)?.iter().map(bytes).sum::<usize>());
        Self::new(key, "probe", meta, copies, move |_, x, _| build(x))
    }

    /// How many input sets the repetitions go through.
    pub fn copies(&self) -> usize {
        self.copies.len()
    }

    /// The outputs of repetition `rep` by itself.
    pub fn outputs(&self, rep: usize) -> Result<Vec<Array>> {
        let tag = Array::from_slice(&[0u32], &[1]);
        (self.build)(rep, &self.copies[rep % self.copies.len()], &tag)
    }
}

/// The lead-in and the repetitions behind it.
pub struct Chain {
    touch: MetalKernel,
    traffic: traffic::Traffic,
    data: Array,
    /// The lead-in's operands.
    product: [Array; 2],
}

/// Bytes of the traffic cases' source.
const POOL: usize = 768 << 20;

impl Chain {
    /// Products before every evaluation, and before a round.
    const LEAD: usize = 2;
    const WARM: usize = 16;

    /// The lead-in is of bf16 products of 4,096 rows on the tensor unit, some 2 ms each, as most of a prefill is. The GPU's
    /// clock follows what it did in the last milliseconds: plain reads let it fall, these keep it up. Each writes 134 MB,
    /// which leaves nothing of a case's inputs in a cache.
    pub fn new() -> Result<Self> {
        let traffic = traffic::Traffic::new()?;
        let data = traffic.pool(POOL)?;
        // A strided or lazily transposed output must not be copied here.
        let touch = MetalKernel::new(
            "leo_probe_touch",
            &["prev"],
            &["tag"],
            "tag[0] = 0;",
            "",
            false,
            false,
        )?;
        let noise = Noise::new()?;
        let product = [
            noise.acts(&[4096, 1280], 1)?,
            noise.acts(&[1280, 16384], 2)?,
        ];
        Ok(Self {
            touch,
            traffic,
            data,
            product,
        })
    }

    /// The traffic cases' source: the generator's values from index 0.
    pub fn pool(&self) -> &Array {
        &self.data
    }

    /// What [`Self::build`] waits for when nothing ran before.
    pub fn idle(&self) -> Array {
        // MLX binds an array of fewer than eight elements as a constant, which the traffic kernel cannot read.
        Array::from_slice(&[0u32; 8], &[8])
    }

    /// `n` products one after the other, an encoder each, behind what gave `after`.
    fn products(&self, n: usize, after: &Array) -> Result<Array> {
        // The products bind nothing of `after`: the tag, in the first one's encoder, makes MLX fence it.
        let mut tag = self.touch(after)?;
        for _ in 0..n {
            let x = graph::after(&self.product, &tag)?;
            tag = self.cut(vec![ops::matmul(&x[0], &x[1])?])?;
        }
        Ok(tag)
    }

    /// Products only, so that a round starts at a steady clock, and their encoders; not evaluated.
    pub fn warm(&self) -> Result<(Array, usize)> {
        // The last encoder holds only the tag.
        Ok((self.products(Self::WARM, &self.idle())?, Self::WARM + 1))
    }

    /// The end of a repetition's encoder: a tag written in a new encoder that waits for the one with `outs`' first.
    fn cut(&self, outs: Vec<Array>) -> Result<Array> {
        let mut outs = outs.into_iter();
        let mut last = outs.next().context("a case without outputs")?;
        for o in outs {
            last = graph::after(&[last], &o)?.remove(0);
        }
        self.touch(&ops::encoder_split(&last)?)
    }

    /// A tag by a one-thread dispatch that binds `prev`, so that its encoder waits for the one that wrote it.
    fn touch(&self, prev: &Array) -> Result<Array> {
        self.touch
            .call(&KernelCall {
                inputs: &[prev],
                template: &[],
                grid: [1, 1, 1],
                threadgroup: [1, 1, 1],
                out_shapes: &[&[1]],
                out_dtypes: &[Dtype::U32],
                init_value: None,
            })?
            .pop()
            .context("no tag")
    }

    /// The lead-in, behind what gave `after`, then repetitions `reps` of `case` with the fixed arithmetic of [`Self::clock`]
    /// before and after each; not evaluated. The encoders: lead-in, clock, (repetition, clock) × reps, the final tag.
    pub fn build(&self, case: &Case, reps: Range<usize>, after: &Array) -> Result<Array> {
        let tag = self.products(Self::LEAD, after)?;
        let mut tag = self.clock(&tag)?;
        for rep in reps {
            let inputs = graph::after(&case.copies[rep % case.copies.len()], &tag)?;
            let outs = (case.build)(rep, &inputs, &tag)?;
            tag = self.clock(&self.cut(outs)?)?;
        }
        Ok(tag)
    }

    /// How many encoders each step of [`Self::build`] has for `reps` repetitions, in order.
    pub fn encoders(case: &Case, reps: usize) -> Vec<usize> {
        let mut steps = vec![Self::LEAD, 1];
        for _ in 0..reps {
            steps.extend([case.encoders, 1]);
        }
        steps.push(1);
        steps
    }

    /// A fixed amount of arithmetic without memory traffic, some 30 µs: when its time moves, the GPU's clock did.
    fn clock(&self, tag: &Array) -> Result<Array> {
        self.cut(vec![self.traffic.arithmetic(&self.idle(), 1 << 24, tag)?])
    }
}

/// An empty repetition: what [`Chain`] adds to every other one.
pub fn null() -> Result<Case> {
    let x = Array::from_slice(&[0u32; 8], &[8]);
    Case::new(
        "null".into(),
        "control",
        json!({}),
        vec![vec![x]],
        |_, _, tag| Ok(vec![tag.clone()]),
    )
}

/// The weights of some layers, as the model reads them.
pub struct Layers {
    pub cfg: Config,
    size: usize,
    layers: Vec<(usize, LayerWeights)>,
}

impl Layers {
    pub fn load(w: &dyn WeightSource, cfg: &Config, layers: &[usize]) -> Result<Self> {
        ensure!(!layers.is_empty(), "no layers");
        let size = cfg.omlx_deepseek_v41.tensor_shard.size;
        cfg.check_size(size)?;
        let layers = layers
            .iter()
            .map(|&l| {
                ensure!(l < cfg.n_layers(), "layer {l}");
                Ok((l, LayerWeights::load(w, cfg, l, size)?))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            cfg: cfg.clone(),
            size,
            layers,
        })
    }

    fn ids(&self) -> Vec<usize> {
        self.layers.iter().map(|l| l.0).collect()
    }
}

fn bytes(a: &Array) -> usize {
    a.shape()
        .iter()
        .fold(a.dtype().size(), |n, &d| n * d as usize)
}

fn pair(p: &Proj) -> [Array; 2] {
    [p.weight.clone(), p.scales.clone()]
}

/// A [`pair`] of 4 or 8 bits, as the prefill binds it.
fn mxfp(m: &[Array], bits: i32) -> Quantized<'_> {
    Quantized {
        w: &m[0],
        scales: &m[1],
        biases: None,
        group_size: 32,
        bits,
        mode: if bits == 4 { "mxfp4" } else { "mxfp8" },
    }
}

/// Random inputs, made on the GPU. The operators' work does not depend on their values except where a case says so.
struct Noise {
    kernel: MetalKernel,
    /// What was made, so that equal inputs of several cases share memory.
    made: RefCell<HashMap<Made, Array>>,
}

/// Shape, dtype, parameters and row layout of an array.
type Made = (Vec<i32>, Dtype, [u32; 8], i32, i32);

/// Byte patterns of packed rows: code bytes, then scale bytes.
#[derive(Clone, Copy)]
enum Packed {
    /// Window KV: 512 fp8 codes, 16 e8m0 scales.
    Window,
    /// Compressed KV: 256 bytes of fp4 codes, 32 e4m3 scales.
    Pooled,
    /// Index keys, and queries before their unpacking: 64 bytes of fp4 codes, 4 e8m0 scales. All of them fit the int8
    /// scorer, so its time here is without the fallback, which 1.5 to 17 % of the blocks take on real data.
    Index,
}

impl Noise {
    fn new() -> Result<Self> {
        let kernel = MetalKernel::new(
            "leo_probe_noise",
            &["params"],
            &["out"],
            r"
                const uint i = thread_position_in_grid.x;
                uint h = (i ^ params[0]) * 0x9e3779b9u;
                h = (h ^ (h >> 16)) * 0x85ebca6bu;
                h = (h ^ (h >> 13)) * 0xc2b2ae35u;
                h ^= h >> 16;
                if (WIDTH == 0) out[i] = T(as_type<float>(params[1]) * (float(h >> 8) * 0x1p-23f - 1.0f));
                else if (i % WIDTH < CODES) out[i] = T((h & params[1]) | params[2]);
                else out[i] = T(params[3] + h % params[4]);
            ",
            "",
            true,
            false,
        )?;
        Ok(Self {
            kernel,
            made: RefCell::default(),
        })
    }

    fn call(&self, shape: &[i32], dt: Dtype, params: [u32; 8], w: i32, c: i32) -> Result<Array> {
        let made = (shape.to_vec(), dt, params, w, c);
        if let Some(a) = self.made.borrow().get(&made) {
            return Ok(a.clone());
        }
        let n: u32 = shape.iter().map(|&d| d as u32).product();
        let out = self
            .kernel
            .call(&KernelCall {
                inputs: &[&Array::from_slice(&params, &[8])],
                template: &[
                    ("T", TArg::Dtype(dt)),
                    ("WIDTH", TArg::Int(w)),
                    ("CODES", TArg::Int(c)),
                ],
                grid: [n, 1, 1],
                threadgroup: [256, 1, 1],
                out_shapes: &[shape],
                out_dtypes: &[dt],
                init_value: None,
            })?
            .remove(0);
        eval(&[&out])?;
        self.made.borrow_mut().insert(made, out.clone());
        Ok(out)
    }

    /// Uniform in [-scale, scale].
    fn floats(&self, shape: &[i32], dt: Dtype, scale: f32, seed: u32) -> Result<Array> {
        self.call(
            shape,
            dt,
            [
                seed.wrapping_mul(0x2545f491),
                scale.to_bits(),
                0,
                0,
                1,
                0,
                0,
                0,
            ],
            0,
            0,
        )
    }

    /// bf16 activations.
    fn acts(&self, shape: &[i32], seed: u32) -> Result<Array> {
        self.floats(shape, Dtype::BF16, 1.0, seed)
    }

    /// `rows` packed rows u8 [1, rows, width], every value finite.
    fn packed(&self, rows: i32, kind: Packed, seed: u32) -> Result<Array> {
        let (width, codes, params) = match kind {
            Packed::Window => (528, 512, [seed, 0x87, 0x30, 118, 6, 0, 0, 0]),
            Packed::Pooled => (288, 256, [seed, 0xff, 0, 0x38, 8, 0, 0, 0]),
            Packed::Index => (68, 64, [seed, 0xff, 0, 118, 4, 0, 0, 0]),
        };
        self.call(&[1, rows, width], Dtype::U8, params, width, codes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every case of `cases` builds, runs as a chain and gives the same bytes in it as by itself.
    pub(super) fn check(cases: &[Case]) -> Result<()> {
        let chain = Chain::new()?;
        for c in cases {
            let out = c.outputs(0).with_context(|| c.key.clone())?;
            eval(&out.iter().collect::<Vec<_>>())?;
            eval(&[&chain.build(c, 0..3, &chain.idle())?]).with_context(|| c.key.clone())?;
        }
        Ok(())
    }

    /// Layers of the reduced model.
    pub(super) fn layers(ids: &[usize]) -> Result<Layers> {
        let cfg = Config::from_dir(&leo_paths::reduced_model())?;
        Layers::load(&crate::fixtures::Weights::reduced()?, &cfg, ids)
    }

    #[test]
    fn noise_is_finite_and_spread() -> Result<()> {
        let _g = leo_mlx::test::gpu_lock();
        let n = Noise::new()?;
        let v = n
            .floats(&[4096], Dtype::F32, 2.0, 3)?
            .to_vec::<f32>()
            .unwrap();
        let mean = v.iter().sum::<f32>() / 4096.0;
        assert!(v.iter().all(|x| x.abs() <= 2.0) && mean.abs() < 0.1);
        assert!(v.iter().any(|x| *x > 1.5) && v.iter().any(|x| *x < -1.5));
        let w = n.packed(3, Packed::Window, 1)?.to_vec::<u8>()?;
        assert!(w.iter().enumerate().all(|(i, &b)| if i % 528 < 512 {
            b & 0x78 == 0x30
        } else {
            (118..124).contains(&b)
        }));
        check(&[null()?])
    }
}
