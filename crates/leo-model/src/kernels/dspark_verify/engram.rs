//! The verify Engram's gate and residual around the rank sum (`kernels/leo/verify_engram`), each in one dispatch with the
//! bits of the MLX ops it replaces: [`VerifyEngram::payload`] from the residual and this rank's keys to the gates as the
//! sum's payload, [`VerifyEngram::residual`] from the summed payload to the new residual. The prefill's kernel
//! (`kernels::engram_gate`) does both at once, since there a rank holds every stream's key.

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, ops};

use super::attn::{outs, threads};
use crate::decode::engram::EngramLayer;
use crate::kernels::def::{Spec, int_template, kernel_file};

/// Turns contraction and reassociation off.
const HEADER: (&str, &str) = kernel_file!("omlx/headers/no_contract_no_reassociate.h");
const GATE: (&str, &str) = kernel_file!("leo/verify_engram/gate.metal");
const RESIDUAL: (&str, &str) = kernel_file!("leo/verify_engram/residual.metal");

/// The kernels and the constants every Engram layer shares.
pub(crate) struct VerifyEngram {
    gate: MetalKernel,
    residual: MetalKernel,
    /// f32 [4]: 1 / dim, the norm's eps, dim^-0.5 and MLX's sigmoid(0.001), the gate where dot == 0
    consts: Array,
    hc: i32,
    dim: i32,
    /// The pipelines of every call so far.
    #[cfg(test)]
    pub ran: std::cell::RefCell<std::collections::BTreeSet<String>>,
}

impl VerifyEngram {
    /// Fails for a `dim` whose sums MLX splits otherwise than the kernel.
    pub(crate) fn new(hc: usize, dim: usize, eps: f32) -> Result<Self> {
        ensure!(
            (4096..=8192).contains(&dim) && dim.is_multiple_of(4) && hc > 0 && 4 * hc <= dim,
            "verify Engram of {hc} streams of {dim}: the kernel sums a multiple of 4 in 4096 ..= 8192"
        );
        let ungated = ops::sigmoid(&Array::from_slice(&[0.001f32], &[]))?.to_vec::<f32>()?;
        // 1 / dim as MLX's `mean` and dim^-0.5 as Python: computed in f64, then f32
        let consts = [
            (1.0 / dim as f64) as f32,
            eps,
            (dim as f64).powf(-0.5) as f32,
            ungated[0],
        ];
        // the keys and the value are slices of one projection's rows: read by their strides, not copied first
        let strided = |name, inputs: &[&str], output, source: (&str, &str)| {
            MetalKernel::new(name, inputs, &[output], source.1, HEADER.1, false, false)
        };
        Ok(Self {
            gate: strided(
                "leo_verify_engram_gate",
                &["h", "key", "weight", "consts"],
                "payload",
                GATE,
            )?,
            residual: strided(
                "leo_verify_engram_residual",
                &["h", "value", "summed"],
                "y",
                RESIDUAL,
            )?,
            consts: Array::from_slice(&consts, &[4]),
            hc: i32::try_from(hc)?,
            dim: i32::try_from(dim)?,
            #[cfg(test)]
            ran: Default::default(),
        })
    }

    /// Runs both pipelines of `ly`'s rank once on a row of zeros, so that MLX compiles them at load and not in a request. The
    /// row count is no template constant: they serve every block, and every Engram layer of the rank.
    pub(crate) fn warm(&self, ly: &EngramLayer) -> Result<()> {
        let start = std::time::Instant::now();
        let per = i32::try_from(ly.per)?;
        let zeros = |width: i32| ops::zeros(&[1, width], Dtype::BF16);
        let (h, row) = (zeros(self.hc * self.dim)?, zeros(self.dim)?);
        let payload = self.payload(ly, &h, &zeros(per * self.dim)?)?;
        leo_mlx::eval(&[&payload, &self.residual(&h, &row, &row)?])?;
        tracing::info!(
            ms = start.elapsed().as_millis() as u64,
            "verify Engram: gate and residual kernels compiled"
        );
        Ok(())
    }

    /// Rows may lie apart in h, the keys and the value, whose kernels read them by their row strides.
    fn call(&self, kernel: &MetalKernel, spec: &Spec, inputs: &[&Array]) -> Result<Array> {
        #[cfg(test)]
        self.ran
            .borrow_mut()
            .insert(super::source::tests::pipeline(kernel, spec));
        let [y] = outs(kernel, spec.call(kernel, inputs)?)?;
        Ok(y)
    }

    /// The gates that `ly`'s rank computes, of the residual h bf16 [R, hc · dim] and the rank's keys bf16 [R, per · dim],
    /// as payload bf16 [R, dim]: per row the f32 gates' little-endian bytes as integers in slots
    /// [4 per r, 4 per (r + 1)), -0.0 elsewhere.
    pub(crate) fn payload(&self, ly: &EngramLayer, h: &Array, key: &Array) -> Result<Array> {
        let (per, rank) = (i32::try_from(ly.per)?, i32::try_from(ly.rank)?);
        let (hc, dim) = (self.hc, self.dim);
        ensure!(
            (rank + 1) * per <= hc,
            "verify Engram gate: {per} of {hc} streams on rank {rank}"
        );
        let r = row_count(h)?;
        let spec = Spec {
            inputs: vec![
                (vec![r, hc * dim], Dtype::BF16),
                (vec![r, per * dim], Dtype::BF16),
                (vec![per, dim], Dtype::F32),
                (vec![4], Dtype::F32),
            ],
            template: int_template([("HC", hc), ("DIM", dim), ("PER", per), ("RANK", rank)]),
            grid: [1024, threads(ly.per)?, threads(r as usize)?],
            threadgroup: [1024, 1, 1],
            outputs: vec![(vec![r, dim], Dtype::BF16)],
        };
        self.call(&self.gate, &spec, &[h, key, &ly.weight, &self.consts])
    }

    /// The Engram output bf16 [R, hc · dim]: h + gate · value in f32, rounded once, from the value bf16 [R, dim] and the
    /// payloads summed over the ranks bf16 [R, dim].
    pub(crate) fn residual(&self, h: &Array, value: &Array, summed: &Array) -> Result<Array> {
        let (r, hc, dim) = (row_count(h)?, self.hc, self.dim);
        let (wide, row) = (
            (vec![r, hc * dim], Dtype::BF16),
            (vec![r, dim], Dtype::BF16),
        );
        let spec = Spec {
            inputs: vec![wide.clone(), row.clone(), row],
            template: int_template([("HC", hc), ("DIM", dim)]),
            grid: [threads((r * hc * dim / 4) as usize)?, 1, 1],
            threadgroup: [256, 1, 1],
            outputs: vec![wide],
        };
        self.call(&self.residual, &spec, &[h, value, summed])
    }
}

/// The rows of a residual [R, width].
fn row_count(h: &Array) -> Result<i32> {
    let s = h.shape();
    ensure!(
        s.len() == 2 && s[0] > 0,
        "verify Engram residual {s:?}, expected [R, width]"
    );
    Ok(s[0])
}

#[cfg(test)]
mod tests {
    //! Both kernels against the decode Engram's separate MLX ops (`EngramLayer::gate_payload`, `EngramLayer::residual`)
    //! row by row, bit for bit. The payload holds the f32 gate's four bytes, so a last-bit difference shows.

    use leo_mlx::test::gpu_lock;

    use super::*;
    use crate::dspark::verify::tests::{assert_bits, raw};
    use crate::kernels::attn::tests::{Rng, bf16_array};

    const HC: i32 = 4;
    const DIM: i32 = 5120;
    /// The model's norm eps.
    const EPS: f32 = 1e-20;

    fn kernels() -> VerifyEngram {
        VerifyEngram::new(HC as usize, DIM as usize, EPS).unwrap()
    }

    fn layer(weight: &Array, rank: usize, size: usize) -> EngramLayer {
        let none = Array::from_slice(&[0.0f32], &[1]);
        EngramLayer {
            rank,
            per: HC as usize / size,
            hc: HC as usize,
            dim: DIM as usize,
            w: none.clone(),
            s: none,
            weight: weight.clone(),
            ungated: ops::sigmoid(&Array::from_slice(&[0.001f32], &[])).unwrap(),
            eps: EPS,
            scale: f64::from(DIM).powf(-0.5) as f32,
        }
    }

    fn row(a: &Array, r: i32) -> Array {
        ops::slice(a, &[r, 0], &[r + 1, a.shape()[1]], &[1, 1]).unwrap()
    }

    /// Values of a stream's x or key: uniform at the row's scale; exponents over 2^-12 .. 2^12; halves that mirror each
    /// other, x even and the key odd, so that the dot product's terms cancel; tiny ones, whose squares are subnormal;
    /// huge ones, whose squares overflow; zeros of either sign; an infinity; a NaN; subnormal ones among others.
    fn stream(rng: &mut Rng, kind: usize, odd: bool) -> Vec<f32> {
        let n = DIM as usize;
        let u = rng.uniforms(n, 1.0);
        let scale = 10f32.powf(rng.uniforms(1, 2.0)[0]);
        match kind {
            0 | 1 => u.iter().map(|x| x * scale).collect(),
            2 => u
                .iter()
                .map(|x| x * 2f32.powi(rng.below(25) as i32 - 12))
                .collect(),
            3 => {
                let sign = if odd { -1.0 } else { 1.0 };
                let half = &u[..n / 2];
                let back = half.iter().rev().map(|x| x * sign);
                half.iter().copied().chain(back).collect()
            }
            4 => u.iter().map(|x| x * 1e-21).collect(),
            5 => u.iter().map(|x| x * 1e20).collect(),
            6 => vec![if odd { -0.0 } else { 0.0 }; n],
            7 | 8 => {
                let mut v = u;
                v[n / 3] = if kind == 7 { f32::INFINITY } else { f32::NAN };
                v
            }
            _ => (0..n)
                .map(|i| u[i] * if i % 3 == 0 { 1.0 } else { 1e-38 })
                .collect(),
        }
    }

    const KINDS: usize = 10;

    /// `rows` rows of `streams` streams, stream s of row r of the kind `kind` gives.
    fn rows(
        rng: &mut Rng,
        rows: i32,
        streams: i32,
        odd: bool,
        kind: &dyn Fn(usize) -> usize,
    ) -> Array {
        let v: Vec<f32> = (0..(rows * streams) as usize)
            .flat_map(|i| stream(rng, kind(i) % KINDS, odd))
            .collect();
        bf16_array(&v, &[rows, streams * DIM])
    }

    /// Weights as q · k gives them, mirrored so that the odd rows' products cancel.
    fn weight(rng: &mut Rng, per: i32) -> Array {
        let v: Vec<f32> = (0..per)
            .flat_map(|_| {
                let half = rng.uniforms(DIM as usize / 2, 1.5);
                let back: Vec<f32> = half.iter().rev().copied().collect();
                [half, back].concat()
            })
            .collect();
        Array::from_slice(&v, &[per, DIM])
    }

    /// Both kernels on the residual h, for the ranks of a cluster: per rank its weight and its projection's rows, its
    /// streams' keys and then the value. The keys and the value go in as slices of those rows. Every rank's payload, then
    /// the residual of the summed payloads with the last rank's value.
    fn check(what: &str, h: &Array, ranks: &[(Array, Array)]) {
        let k = kernels();
        let r = h.shape()[0];
        let joined = |rows: Vec<Array>| -> Array {
            ops::concatenate(&rows.iter().collect::<Vec<_>>(), 0).unwrap()
        };
        let streams = |j| ops::reshape(&row(h, j), &[HC, DIM]).unwrap();
        let mut summed: Option<Array> = None;
        let mut last = None;
        for (rank, (w, kv)) in ranks.iter().enumerate() {
            let ly = layer(w, rank, ranks.len());
            let mut parts = ops::split_at(kv, &[ly.per as i32 * DIM], -1).unwrap();
            let (value, key) = (parts.pop().unwrap(), parts.pop().unwrap());
            let got = k.payload(&ly, h, &key).unwrap();
            let want = (0..r).map(|j| ly.gate_payload(&streams(j), &row(&key, j)).unwrap());
            let what = format!("payload, {what}, rank {rank} of {}", ranks.len());
            assert_bits(&what, &got, &joined(want.collect()));
            summed = Some(match summed {
                Some(s) => ops::add(&s, &got).unwrap(),
                None => got,
            });
            last = Some((ly, value));
        }
        let (summed, (ly, value)) = (summed.unwrap(), last.unwrap());
        let got = k.residual(h, &value, &summed).unwrap();
        let want = (0..r).map(|j| {
            let y = ly.residual(&streams(j), &row(&value, j), &row(&summed, j));
            ops::reshape(&y.unwrap(), &[1, HC * DIM]).unwrap()
        });
        let what = format!("residual, {what}, {} ranks", ranks.len());
        assert_bits(&what, &got, &joined(want.collect()));
    }

    /// Every rank of 1, 2 and 4 on every kind of x and key: one stream's 1 to 6 rows, and up to the 24 of eight streams.
    #[test]
    fn gate_and_residual_are_mlxs() {
        let _g = gpu_lock();
        let mut rng = Rng(0xe46a_0001);
        let counts = [1, 2, 3, 4, 5, 6, 9, 2, 2, 2, 8, 16, 24];
        for (round, r) in counts.into_iter().enumerate() {
            for size in [1usize, 2, 4] {
                let per = HC / size as i32;
                let h = rows(&mut rng, r, HC, false, &|i| i + round);
                let ranks: Vec<(Array, Array)> = (0..size)
                    .map(|rank| {
                        // mostly the kind of its x, so that whole dot products cancel, vanish or overflow
                        let (own, first) = (per as usize + 1, rank * per as usize);
                        let kind = |i: usize| {
                            let x = i / own * HC as usize + first + i % own;
                            if round % 3 == 2 { 0 } else { x + round }
                        };
                        let w = weight(&mut rng, per);
                        (w, rows(&mut rng, r, per + 1, true, &kind))
                    })
                    .collect();
                check(&format!("round {round}, {r} rows"), &h, &ranks);
            }
        }
    }

    /// The dot products that random values miss: 0 from terms that cancel, down to f32's smallest normal and past it,
    /// where the GPU flushes them to 0, and about the 1e-6 floor; residual sums past the largest value, in f32 and only
    /// by the rounding to bf16; infinities and NaNs of either sign, with payloads, in x, the key and the value.
    #[test]
    fn edge_values_are_mlxs() {
        const NEG: u16 = 0x8000;
        let _g = gpu_lock();
        let n = DIM as usize;
        let pow2 = |e: i32| ((e + 127) as u16) << 7;
        let mut rng = Rng(0xe46a_0003);
        // the bf16 bits of a stream's x and key, and of its row's value
        let mut cases: Vec<[Vec<u16>; 3]> = Vec::new();
        let zeros = || [vec![0u16; n], vec![0; n], vec![0x3f80; n]];
        let [mut x, mut key, value] = zeros();
        ((x[0], key[0]), (x[n - 1], key[n - 1])) = ((0x3fc0, 0x4040), (0x3fc0, 0x4040 | NEG));
        cases.push([x, key, value]);
        for e in (-20..=22).step_by(2) {
            for sign in [0, NEG] {
                let [mut x, mut key, value] = zeros();
                ((x[8], key[8]), x[9], key[10]) =
                    ((pow2(-100) | sign, pow2(-20)), pow2(e), pow2(e));
                cases.push([x, key, value]);
            }
        }
        for e in -26..=-14 {
            let [mut x, mut key, value] = zeros();
            x.fill(pow2(0));
            let sign = if e % 2 == 0 { 0 } else { NEG };
            (key[10], key[11], x[11]) = (pow2(0) | sign, pow2(-e), 0);
            cases.push([x, key, value]);
        }
        let mut noise = || {
            [(); 3].map(|()| {
                let u = rng.uniforms(n, 1.0);
                u.iter()
                    .map(|&v| half::bf16::from_f32(v).to_bits())
                    .collect::<Vec<_>>()
            })
        };
        for sign in [0, NEG] {
            for x in [0x7f20, 0x7f00] {
                let mut case = noise();
                (case[0][5], case[1][5], case[2][5]) = (x | sign, 0, 0x7f7f | sign);
                cases.push(case);
            }
        }
        for v in [
            0x7f80, 0xff80, 0x7fc0, 0xffc0, 0x7f81, 0xff81, 0x7fd5, 0xffff,
        ] {
            for of in 0..3 {
                let mut case = noise();
                case[of][4100] = v;
                cases.push(case);
            }
        }
        // every row holds a case and the three after it; its value is the first one's
        let r = cases.len();
        let case = |j: usize, s: usize| &cases[(j + s) % r];
        let array = |v: Vec<u16>, width: i32| {
            ops::view(
                &Array::from_slice(&v, &[r as i32, width * DIM]),
                Dtype::BF16,
            )
            .unwrap()
        };
        let hc = HC as usize;
        let x = (0..r).flat_map(|j| (0..hc).flat_map(move |s| case(j, s)[0].clone()));
        let h = array(x.collect(), HC);
        for size in [1usize, 2] {
            let per = hc / size;
            let ranks: Vec<(Array, Array)> = (0..size)
                .map(|rank| {
                    let kv = (0..r).flat_map(|j| {
                        let keys = (0..per).flat_map(move |s| case(j, rank * per + s)[1].clone());
                        keys.chain(case(j, 0)[2].clone())
                    });
                    let ones = Array::from_slice(&vec![1.0f32; per * n], &[per as i32, DIM]);
                    (ones, array(kv.collect(), per as i32 + 1))
                })
                .collect();
            check("edge values", &h, &ranks);
        }
    }
    /// A gate bit by bit into the residual: gates over f32's whole range as payload bytes, and a residual the product
    /// nearly cancels, so that a fused or twice rounded sum shows.
    #[test]
    fn residual_rounds_product_then_sum() {
        let _g = gpu_lock();
        let k = kernels();
        let ly = layer(&Array::from_slice(&[0.0f32], &[1]), 0, 1);
        let mut rng = Rng(0xe46a_0002);
        let mut fused = 0usize;
        for round in 0..24 {
            let gates: Vec<f32> = (0..HC)
                .map(|_| match round % 4 {
                    3 => f32::from_bits(rng.step() as u32),
                    _ => (rng.uniform() + 1.0) / 2.0,
                })
                .collect();
            let mut payload = vec![-0.0f32; DIM as usize];
            for (i, b) in gates.iter().flat_map(|g| g.to_le_bytes()).enumerate() {
                payload[i] = f32::from(b);
            }
            let value: Vec<f32> = rng
                .uniforms(DIM as usize, 3.0)
                .into_iter()
                .map(|x| half::bf16::from_f32(x).to_f32())
                .collect();
            let h: Vec<f32> = gates
                .iter()
                .flat_map(|g| {
                    value
                        .iter()
                        .map(move |v| half::bf16::from_f32(-g * v).to_f32())
                })
                .collect();
            for (i, x) in h.iter().enumerate() {
                let (g, v) = (gates[i / DIM as usize], value[i % DIM as usize]);
                let (one, two) = (g.mul_add(v, *x), g * v + x);
                fused += usize::from(half::bf16::from_f32(one) != half::bf16::from_f32(two));
            }
            let h = bf16_array(&h, &[1, HC * DIM]);
            let value = bf16_array(&value, &[1, DIM]);
            let payload = bf16_array(&payload, &[1, DIM]);
            let got = k.residual(&h, &value, &payload).unwrap();
            let hs = ops::reshape(&h, &[HC, DIM]).unwrap();
            let want = ly.residual(&hs, &value, &payload).unwrap();
            assert!(raw(&got) == raw(&want), "round {round}");
        }
        assert!(fused > 1000, "a fused sum would show on {fused} values");
    }
}
