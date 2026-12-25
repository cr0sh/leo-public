//! `leo_engram_gate` (`kernels/leo/engram_gate/engram_gate.metal`, Leo's own kernel, outside the census): the prefill
//! Engram's gate and residual add (`engram.py:206-222`) in one dispatch, with the bits of the MLX ops they are.

use anyhow::{Result, anyhow, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, ops};

use super::def::{KernelDef, Spec, int_template, kernel_file};

const DEF: KernelDef = KernelDef {
    name: "leo_engram_gate",
    inputs: &["x", "kv", "index", "image", "weight", "consts"],
    outputs: &["y"],
    source: kernel_file!("leo/engram_gate/engram_gate.metal"),
    header: Some(kernel_file!("omlx/headers/no_contract_no_reassociate.h")),
};

/// Threads per threadgroup: what MLX's row reduction takes for the kernel's `dim`s. The sums' order follows from it.
const THREADS: u32 = 1024;

/// The call for `rows` rows on the projected rows `kv` (shape).
fn spec(kv: &[i32], rows: i32, hc: i32, dim: i32) -> Result<Spec> {
    ensure!(
        rows > 0 && hc > 0,
        "Engram gate of {rows} rows, {hc} streams"
    );
    let x = vec![1, rows, hc, dim];
    Ok(Spec {
        inputs: vec![
            (x.clone(), Dtype::BF16),
            (kv.to_vec(), Dtype::BF16),
            (vec![rows], Dtype::I32),
            (vec![1, rows, 1], Dtype::Bool),
            (vec![hc, dim], Dtype::F32),
            (vec![4], Dtype::F32),
        ],
        template: int_template([("HC", hc), ("DIM", dim)]),
        grid: [THREADS, u32::try_from(hc)?, u32::try_from(rows)?],
        threadgroup: [THREADS, 1, 1],
        outputs: vec![(x, Dtype::BF16)],
    })
}

/// The kernel and the constants every Engram layer shares.
pub(crate) struct EngramGate {
    kernel: MetalKernel,
    /// f32 [4]: 1 / dim, the norm's eps, dim^-0.5 and MLX's sigmoid(0.001), the gate where dot == 0
    consts: Array,
    hc: i32,
    dim: i32,
}

impl EngramGate {
    /// Fails for a `dim` whose sums MLX splits otherwise than the kernel.
    pub(crate) fn new(hc: i32, dim: i32, eps: f32) -> Result<Self> {
        ensure!(
            (4096..=8192).contains(&dim) && dim % 4 == 0,
            "Engram gate of dim {dim}: the kernel sums a multiple of 4 in 4096 ..= 8192"
        );
        let ungated = ops::sigmoid(&Array::from_slice(&[0.001f32], &[]))?.to_vec::<f32>()?;
        // 1 / dim as MLX's `mean` and dim^-0.5 as Python: computed in f64, then f32
        let consts = [
            (1.0 / f64::from(dim)) as f32,
            eps,
            f64::from(dim).powf(-0.5) as f32,
            ungated[0],
        ];
        Ok(Self {
            kernel: DEF.build()?,
            consts: Array::from_slice(&consts, &[4]),
            hc,
            dim,
        })
    }

    /// The new residual bf16 [1, L, hc, dim] of the residual `h` (the same shape and dtype). `kv` bf16
    /// [.., (hc + 1) · dim] holds the projected rows, `inverse` each row's index among them (None: row i's is i),
    /// `weight` is f32 [hc, dim]. `image` (bool [1, L, 1]) flags the rows whose gate is 0: `x + 0 · value`.
    pub(crate) fn call(
        &self,
        h: &Array,
        kv: &Array,
        inverse: Option<&[i32]>,
        weight: &Array,
        image: Option<&Array>,
    ) -> Result<Array> {
        let (hs, ks) = (h.shape(), kv.shape());
        ensure!(hs.len() == 4, "Engram gate: residual {hs:?}");
        let l = hs[1];
        let Some((&width, lead)) = ks.split_last() else {
            anyhow::bail!("Engram gate: projected rows without a shape")
        };
        ensure!(
            width == (self.hc + 1) * self.dim,
            "Engram gate: projected rows {ks:?}, expected [.., {}]",
            (self.hc + 1) * self.dim
        );
        let unique: i32 = lead.iter().product();
        let identity: Vec<i32>;
        let index = match inverse {
            Some(i) => i,
            None => {
                identity = (0..l).collect();
                &identity
            }
        };
        // the kernel reads `kv` at these rows unchecked
        ensure!(
            index.len() == usize::try_from(l)? && index.iter().all(|i| (0..unique).contains(i)),
            "Engram gate: {l} rows from {unique} projected rows by {} indices",
            index.len()
        );
        let index = Array::from_slice(index, &[l]);
        let unmasked;
        let image = match image {
            Some(m) => m,
            None => {
                unmasked = Array::from_slice(&vec![false; usize::try_from(l)?], &[1, l, 1]);
                &unmasked
            }
        };
        let mut y = spec(&ks, l, self.hc, self.dim)?
            .call(&self.kernel, &[h, kv, &index, image, weight, &self.consts])?;
        y.pop().ok_or_else(|| anyhow!("Engram gate: no output"))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::dspark::verify::tests::assert_bits;
    use crate::kernels::ffn::tests::Rng;
    use leo_mlx::eval;
    use leo_mlx::test::{gpu_lock, gpu_lock_for};

    const HC: i32 = 4;
    const DIM: i32 = 5120;
    /// The model's norm eps.
    const EPS: f32 = 1e-20;

    fn scalar(v: f32) -> Array {
        Array::from_slice(&[v], &[])
    }

    /// The unfused fp32 graph of `engram.py:206-222`, which the kernel replaces: [`EngramGate::call`]'s arguments and
    /// result, each op its own dispatch.
    pub(crate) fn mlx_gate(
        h: &Array,
        kv: &Array,
        inverse: Option<&[i32]>,
        weight: &Array,
        image: Option<&Array>,
        eps: f32,
    ) -> Result<Array> {
        let hs = h.shape();
        let (l, hc, dim) = (hs[1], hs[2], hs[3]);
        let ungated = ops::sigmoid(&scalar(0.001))?;
        let scale = f64::from(dim).powf(-0.5) as f32;
        let mut kv = kv.clone();
        if let Some(inverse) = inverse {
            kv = ops::take(&kv, &Array::from_slice(inverse, &[1, l]), 0)?;
        }
        let mut parts = ops::split_at(&kv, &[hc * dim], -1)?;
        let value = parts.pop().expect("two parts");
        let key = ops::reshape(
            &ops::astype(&parts.pop().expect("two parts"), Dtype::F32)?,
            &hs,
        )?;
        let x = ops::astype(h, Dtype::F32)?;
        let eps = scalar(eps);
        let norm = |a: &Array| -> Result<Array> {
            ops::rsqrt(&ops::add(
                &ops::mean(&ops::multiply(a, a)?, &[-1], false)?,
                &eps,
            )?)
        };
        let inv = ops::multiply(&norm(&x)?, &norm(&key)?)?;
        let prod = ops::multiply(&ops::multiply(&x, weight)?, &key)?;
        let dot = ops::multiply(
            &ops::multiply(&ops::sum(&prod, &[-1], false)?, &inv)?,
            &scalar(scale),
        )?;
        let mag = ops::sqrt(&ops::maximum(&ops::abs(&dot)?, &scalar(1e-6))?)?;
        let gate = ops::sigmoid(&ops::multiply(&ops::sign(&dot)?, &mag)?)?;
        let gate = ops::where_(&ops::equal(&dot, &scalar(0.0))?, &ungated, &gate)?;
        let gate = match image {
            Some(m) => ops::where_(m, &scalar(0.0), &gate)?,
            None => gate,
        };
        let gv = ops::multiply(
            &ops::expand_dims(&gate, &[-1])?,
            &ops::expand_dims(&ops::astype(&value, Dtype::F32)?, &[-2])?,
        )?;
        ops::astype(&ops::add(&x, &gv)?, Dtype::BF16)
    }

    /// The kernel's bits equal the MLX graph's.
    #[track_caller]
    pub(crate) fn assert_same(what: &str, got: &Array, want: &Array) {
        assert_eq!(got.shape(), want.shape(), "{what}: shape");
        let bits = |a| ops::view(a, Dtype::U16).unwrap();
        let axes: Vec<i32> = (0..got.shape().len() as i32).collect();
        let differ = ops::any(
            &ops::not_equal(&bits(got), &bits(want)).unwrap(),
            &axes,
            false,
        )
        .unwrap();
        if got.dtype() != want.dtype()
            || ops::astype(&differ, Dtype::U8)
                .unwrap()
                .to_vec::<u8>()
                .unwrap()[0]
                != 0
        {
            assert_bits(what, got, want);
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Data {
        /// Uniform in [-1, 1).
        Uniform,
        /// Random signs and mantissas, exponents uniform over 2^-12 ..= 2^12.
        Wide,
        /// `Wide`, each half of a row mirroring the other: x and the weight even, the key odd. The dot product's terms
        /// cancel, so its sum is only what the order of the additions leaves.
        Cancel,
        /// `Uniform` with x about -gate · value ([`opposed`]): the residual add cancels, so its bf16 output shows a gate
        /// that is one f32 step off, from any of the three sums.
        Opposed,
    }

    const KINDS: [Data; 4] = [Data::Uniform, Data::Wide, Data::Cancel, Data::Opposed];
    /// The peak of a comparison at 4,224 rows (3.5 GB measured), rounded up.
    const LARGE_PEAK: u64 = 5_000_000_000;
    /// Random bf16 rows [1, rows, streams, DIM] made on the GPU: a hash of (seed, position).
    fn random(data: Data, odd: bool, seed: i32, rows: i32, streams: i32) -> Array {
        const SOURCE: &str = "
            const uint n = thread_position_in_grid.x;
            uint d = n % DIM;
            const bool upper = MIRROR && d >= DIM / 2;
            if (upper) d = DIM - 1 - d;
            uint h = (n / DIM * DIM + d) * 0x9E3779B9u ^ uint(seed[0]) * 0x85EBCA6Bu;
            h = (h ^ (h >> 16)) * 0x7FEB352Du;
            h = (h ^ (h >> 15)) * 0x846CA68Bu;
            h ^= h >> 16;
            const uint wide = (h & 0x807Fu) | ((115u + (h >> 16) % 25u) << 7);
            const uint flat = as_type<ushort>(bfloat16_t(float(int(h) >> 8) / 8388608.0f));
            out[n] = ushort((WIDE ? wide : flat) ^ (upper && ODD ? 0x8000u : 0u));";
        let k = MetalKernel::new(
            "test_random_bf16",
            &["seed"],
            &["out"],
            SOURCE,
            "",
            true,
            false,
        )
        .unwrap();
        let s = Spec {
            inputs: vec![(vec![1], Dtype::I32)],
            template: int_template([
                ("DIM", DIM),
                ("WIDE", i32::from(matches!(data, Data::Wide | Data::Cancel))),
                ("MIRROR", i32::from(data == Data::Cancel)),
                ("ODD", i32::from(odd)),
            ]),
            grid: [(rows * streams * DIM) as u32, 1, 1],
            threadgroup: [256, 1, 1],
            outputs: vec![(vec![1, rows, streams, DIM], Dtype::U16)],
        };
        let out = s.call(&k, &[&Array::from_slice(&[seed], &[1])]).unwrap();
        ops::view(&out[0], Dtype::BF16).unwrap()
    }

    /// q_weight · k_weight-like values, mirrored for [`Data::Cancel`].
    fn weight(r: &mut Rng) -> Array {
        let half = DIM as usize / 2;
        let mut v: Vec<f32> = Vec::new();
        for _ in 0..HC {
            let w = r.f32s(half, 1.5);
            v.extend(&w);
            v.extend(w.iter().rev());
        }
        Array::from_slice(&v, &[HC, DIM])
    }

    /// The residual bf16 [1, l, HC, DIM] that the gate's `gate · value` nearly cancels. The gate depends on x only by
    /// its direction, so the one of x = -value serves for x = -gate · value.
    fn opposed(kv: &Array, inverse: Option<&[i32]>, weight: &Array, l: i32) -> Array {
        let identity: Vec<i32> = (0..l).collect();
        let rows = ops::reshape(kv, &[-1, (HC + 1) * DIM]).unwrap();
        let index = Array::from_slice(inverse.unwrap_or(&identity), &[l]);
        let rows = ops::take(&rows, &index, 0).unwrap();
        let value = ops::slice(&rows, &[0, HC * DIM], &[l, (HC + 1) * DIM], &[1, 1]).unwrap();
        let value = ops::reshape(&value, &[1, l, 1, DIM]).unwrap();
        let value = ops::contiguous(&ops::broadcast_to(&value, &[1, l, HC, DIM]).unwrap()).unwrap();
        // x + gate · value at x = -value
        let y = mlx_gate(
            &ops::negative(&value).unwrap(),
            kv,
            inverse,
            weight,
            None,
            EPS,
        )
        .unwrap();
        let f32s = |a| ops::astype(a, Dtype::F32).unwrap();
        let x = ops::negative(&ops::add(&f32s(&value), &f32s(&y)).unwrap()).unwrap();
        ops::astype(&x, Dtype::BF16).unwrap()
    }
    /// One comparison on random rows: `l` rows, with `dedupe` from fewer projected rows in random order, with `masked`
    /// about a third of them image rows.
    fn check(gate: &EngramGate, r: &mut Rng, l: i32, data: Data, dedupe: bool, masked: bool) {
        let seed = r.next_u64() as i32;
        let unique = if dedupe { (l * 7 / 10).max(1) } else { l };
        let kv = random(data, true, seed ^ 0x55aa, unique, HC + 1);
        let shape = [unique, (HC + 1) * DIM];
        let kv = if dedupe {
            ops::reshape(&kv, &shape)
        } else {
            ops::reshape(&kv, &[1, shape[0], shape[1]])
        }
        .unwrap();
        let inverse: Option<Vec<i32>> = dedupe.then(|| {
            (0..l)
                .map(|_| (r.next_u64() >> 33) as i32 % unique)
                .collect()
        });
        let image = masked.then(|| {
            let m: Vec<bool> = (0..l).map(|_| r.next_u64() >> 40 & 0xff < 85).collect();
            Array::from_slice(&m, &[1, l, 1])
        });
        let w = weight(r);
        let h = match data {
            Data::Opposed => opposed(&kv, inverse.as_deref(), &w, l),
            _ => random(data, false, seed, l, HC),
        };
        eval(&[&h, &kv, &w]).unwrap();
        let args = (inverse.as_deref(), image.as_ref());
        let got = gate.call(&h, &kv, args.0, &w, args.1).unwrap();
        let want = mlx_gate(&h, &kv, args.0, &w, args.1, EPS).unwrap();
        assert_same(
            &format!("{l} rows, {data:?}, dedupe {dedupe}, masked {masked}"),
            &got,
            &want,
        );
    }

    /// Bytes equal to the MLX graph's at short chunks and around the row counts where MLX changes its reduction kernel
    /// (32 sums: 8 rows) and its shapes.
    #[test]
    fn matches_mlx_graph() {
        let _g = gpu_lock();
        let gate = EngramGate::new(HC, DIM, EPS).unwrap();
        let mut r = Rng::new(17);
        for l in [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129,
        ] {
            for data in KINDS {
                for (dedupe, masked) in [(false, false), (true, false), (false, true), (true, true)]
                {
                    check(&gate, &mut r, l, data, dedupe, masked);
                }
            }
        }
    }

    /// The same at whole chunks.
    #[test]
    fn matches_mlx_graph_large() {
        let _g = gpu_lock_for(LARGE_PEAK);
        let gate = EngramGate::new(HC, DIM, EPS).unwrap();
        let mut r = Rng::new(18);
        check(&gate, &mut r, 2000, Data::Cancel, false, false);
        check(&gate, &mut r, 4096, Data::Opposed, true, false);
        check(&gate, &mut r, 4224, Data::Wide, true, true);
    }

    #[test]
    #[ignore = "check-long: every data kind, with and without dedupe and mask, at whole chunks"]
    fn matches_mlx_graph_large_all() {
        let _g = gpu_lock_for(LARGE_PEAK);
        let gate = EngramGate::new(HC, DIM, EPS).unwrap();
        let mut r = Rng::new(19);
        for l in [2000, 4096, 4224] {
            for data in KINDS {
                for (dedupe, masked) in [(false, false), (true, false), (false, true), (true, true)]
                {
                    check(&gate, &mut r, l, data, dedupe, masked);
                }
            }
        }
    }

    /// One row of a special-value case, as bf16 bits: the stream's x and key, and the value.
    struct Row {
        x: Vec<u16>,
        key: Vec<u16>,
        value: Vec<u16>,
    }

    /// bf16 bits of ±2^e.
    fn pow2(e: i32, negative: bool) -> u16 {
        ((e + 127) as u16) << 7 | u16::from(negative) << 15
    }

    /// Zeros, cancelling dots, subnormals, overflow, infinities and NaNs in x, the key and the value, each case one
    /// row (its four streams alike but for the weight), unmasked and masked, at more and at fewer than 8 rows.
    #[test]
    fn matches_mlx_graph_special_values() {
        const INF: u16 = 0x7f80;
        const MAX: u16 = 0x7f7f;
        const NEG: u16 = 0x8000;
        let _g = gpu_lock();
        let gate = EngramGate::new(HC, DIM, EPS).unwrap();
        let mut r = Rng::new(23);
        let n = DIM as usize;
        let mut cases: Vec<(String, Row)> = Vec::new();
        let mut add = |name: String, edit: &dyn Fn(&mut Row)| {
            let mut noise = || -> Vec<u16> {
                r.f32s(n, 1.0)
                    .iter()
                    .map(|v| (v.to_bits() >> 16) as u16)
                    .collect()
            };
            let mut row = Row {
                x: noise(),
                key: noise(),
                value: noise(),
            };
            edit(&mut row);
            cases.push((name, row));
        };
        // a dot product of the terms at 0 and n - 1 alone (equal weights)
        let two = |r: &mut Row, a: u16, b: u16| {
            r.x[1..n - 1].fill(0);
            (r.x[0], r.x[n - 1]) = (a, a);
            (r.key[0], r.key[n - 1]) = (b, b ^ NEG);
        };
        add("dot 0: opposite terms".into(), &|r| two(r, 0x3fc0, 0x4040));
        for (name, v) in [("0", 0), ("-0", NEG)] {
            add(format!("x {name}"), &|r| r.x.fill(v));
            add(format!("key {name}"), &|r| r.key.fill(v));
            add(format!("value {name}"), &|r| r.value.fill(v));
            add(format!("x and value {name}"), &|r| {
                r.x.fill(v);
                r.value.fill(v);
            });
            add(format!("all {name}"), &|r| {
                r.x.fill(v);
                r.key.fill(v);
                r.value.fill(v);
            });
        }
        add("x -0, value 0".into(), &|r| {
            r.x.fill(NEG);
            r.value.fill(0);
        });
        // bf16 subnormals: every value, and among normal ones
        let subnormal = |i: usize| (i % 127 + 1) as u16 | (i as u16 & 1) << 15;
        for every in [1, 3] {
            let fill = |v: &mut Vec<u16>| {
                v.iter_mut()
                    .enumerate()
                    .step_by(every)
                    .for_each(|(i, v)| *v = subnormal(i));
            };
            add(format!("subnormal x / {every}"), &|r| fill(&mut r.x));
            add(format!("subnormal key / {every}"), &|r| fill(&mut r.key));
            add(format!("subnormal value / {every}"), &|r| {
                fill(&mut r.value)
            });
            add(format!("subnormal x and value / {every}"), &|r| {
                fill(&mut r.x);
                fill(&mut r.value);
            });
            add(format!("all subnormal / {every}"), &|r| {
                fill(&mut r.x);
                fill(&mut r.key);
                fill(&mut r.value);
            });
        }
        // whole rows scaled by 2^e: squares and products that are subnormal, vanish or overflow
        let scale = |v: &mut Vec<u16>, e: i32| {
            for v in v {
                let biased = i32::from(*v >> 7 & 0xff) + e;
                *v = if (1..255).contains(&biased) {
                    *v & 0x807f | (biased as u16) << 7
                } else {
                    *v & NEG
                };
            }
        };
        for e in [-110, -76, -70, -66, -62, -40, 40, 58, 62, 64, 70, 120] {
            add(format!("x * 2^{e}"), &|r| scale(&mut r.x, e));
            add(format!("key * 2^{e}"), &|r| scale(&mut r.key, e));
            add(format!("x and key * 2^{e}"), &|r| {
                scale(&mut r.x, e);
                scale(&mut r.key, e);
            });
            add(format!("value * 2^{e}"), &|r| scale(&mut r.value, e));
        }
        // |dot| down to the smallest normal f32 and past it, where the GPU flushes it to 0: one term 2^-120, the norms
        // set by other elements
        for e in (-20..=22).step_by(2) {
            for negative in [false, true] {
                add(format!("dot 2^-120 / 2^{e}, negative {negative}"), &|r| {
                    r.x.fill(0);
                    r.key.fill(0);
                    r.x[8] = pow2(-100, negative);
                    r.key[8] = pow2(-20, false);
                    r.x[9] = pow2(e, false);
                    r.key[10] = pow2(e, false);
                });
            }
        }
        // |dot| around the 1e-6 floor
        for e in -26..=-14 {
            add(format!("dot 2^{e}"), &|r| {
                r.x.fill(pow2(0, false));
                r.key.fill(0);
                r.key[10] = pow2(0, e % 2 == 0);
                r.key[11] = pow2(-e, false);
                r.x[11] = 0;
            });
        }
        // residual adds past the largest value, in f32 and only by the rounding to bf16: x² overflows, so dot is 0
        for sign in [0, NEG] {
            for (name, x) in [("f32", 0x7f20), ("bf16", 0x7f00)] {
                add(format!("add overflows {name}, sign {sign:04x}"), &|r| {
                    r.x[5] = x | sign;
                    r.key[5] = 0;
                    r.value[5] = MAX | sign;
                });
            }
        }
        // one infinity or NaN (quiet, signalling, with payloads, either sign), alone and with others
        for v in [
            INF,
            INF | NEG,
            0x7fc0,
            0xffc0,
            0x7f81,
            0xff81,
            0x7fd5,
            0xffff,
        ] {
            for at in [0, 5, 4100] {
                add(format!("x[{at}] = {v:04x}"), &|r| r.x[at] = v);
                add(format!("key[{at}] = {v:04x}"), &|r| r.key[at] = v);
                add(format!("value[{at}] = {v:04x}"), &|r| r.value[at] = v);
            }
            add(format!("x and value {v:04x}"), &|r| {
                r.x[7] = v;
                r.value[7] = v;
            });
            add(format!("x {v:04x}, value ffd1"), &|r| {
                r.x[7] = v;
                r.value[7] = 0xffd1;
            });
            add(format!("value {v:04x} under dot 0"), &|r| {
                r.key.fill(0);
                r.value[7] = v;
            });
        }
        add("x inf and -inf".into(), &|r| {
            r.x[3] = INF;
            r.x[4000] = INF | NEG;
        });
        add("key inf, x 0 there".into(), &|r| {
            r.key[3] = INF;
            r.x[3] = 0;
        });

        let l = cases.len();
        let (mut h, mut kv) = (Vec::new(), Vec::new());
        for (_, c) in &cases {
            for _ in 0..HC {
                h.extend_from_slice(&c.x);
                kv.extend_from_slice(&c.key);
            }
            kv.extend_from_slice(&c.value);
        }
        let bf16 = |v: &[u16], s: &[i32]| ops::view(&Array::from_slice(v, s), Dtype::BF16).unwrap();
        let w = weight(&mut r);
        let row = n * HC as usize;
        let mut wrong = Vec::new();
        for chunk in [l, 5] {
            for from in (0..l).step_by(chunk) {
                let rows = chunk.min(l - from);
                let li = rows as i32;
                let h = bf16(&h[from * row..(from + rows) * row], &[1, li, HC, DIM]);
                let kv = bf16(
                    &kv[from * (row + n)..(from + rows) * (row + n)],
                    &[1, li, (HC + 1) * DIM],
                );
                for masked in [false, true] {
                    let image = masked.then(|| Array::from_slice(&vec![true; rows], &[1, li, 1]));
                    let got = gate.call(&h, &kv, None, &w, image.as_ref()).unwrap();
                    let want = mlx_gate(&h, &kv, None, &w, image.as_ref(), EPS).unwrap();
                    let bits =
                        |a: &Array| ops::view(a, Dtype::U16).unwrap().to_vec::<u16>().unwrap();
                    let (got, want) = (bits(&got), bits(&want));
                    for (i, (g, w)) in got.chunks(row).zip(want.chunks(row)).enumerate() {
                        if g != w {
                            let at = g.iter().zip(w).position(|(g, w)| g != w).unwrap();
                            let count = g.iter().zip(w).filter(|(g, w)| g != w).count();
                            wrong.push(format!(
                                "{} (masked {masked}, chunk {chunk}): {count} differ, first at {at}: {:04x} vs {:04x}",
                                cases[from + i].0, g[at], w[at]
                            ));
                        }
                    }
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "{} cases:\n{}",
            wrong.len(),
            wrong.join("\n")
        );
    }

    #[test]
    fn rejects_other_shapes() {
        let _g = gpu_lock();
        for dim in [1024, 4092, 5118, 8196] {
            assert!(EngramGate::new(HC, dim, EPS).is_err(), "dim {dim}");
        }
        let gate = EngramGate::new(HC, DIM, EPS).unwrap();
        let mut r = Rng::new(29);
        let h = random(Data::Uniform, false, 1, 3, HC);
        let kv = ops::reshape(
            &random(Data::Uniform, true, 2, 2, HC + 1),
            &[2, (HC + 1) * DIM],
        )
        .unwrap();
        let w = weight(&mut r);
        let call = |inverse| gate.call(&h, &kv, inverse, &w, None);
        assert!(call(Some(&[0, 1, 1])).is_ok());
        assert!(call(None).is_err(), "3 rows, 2 projected");
        assert!(call(Some(&[0, 1])).is_err(), "too few indices");
        assert!(call(Some(&[0, 1, 2])).is_err(), "an index past the rows");
        assert!(call(Some(&[0, -1, 1])).is_err(), "a negative index");
        let image = Array::from_slice(&[true, false], &[1, 2, 1]);
        assert!(
            gate.call(&h, &kv, Some(&[0, 1, 1]), &w, Some(&image))
                .is_err(),
            "a mask of other rows"
        );
    }
}
