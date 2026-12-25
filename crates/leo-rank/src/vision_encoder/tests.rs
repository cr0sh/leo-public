//! One-Mac unit tests of the vision encoder on a tiny random config: the RoPE tables, the 3x3 unfold, the span
//! packing, input and weight errors, determinism, and the whole forward against a CPU reference in Rust.

use std::collections::HashMap;

use anyhow::{Result, anyhow};
use half::bf16;
use leo_mlx::test::gpu_lock;
use leo_mlx::{Array, Dtype, ops};

use super::{Config, MAX_SPAN_ROWS, PATCH_LEN, VisionEncoder, rope_tables, span_rows_len, unfold3};

const TINY: Config = Config {
    dim: 128,
    heads: 2,
    head_dim: 64,
    blocks: 2,
    inter: 64,
    out_dim: 32,
    eps: 1e-6,
    theta: 10000.0,
};

unsafe extern "C" {
    /// The C library's double-precision erf.
    #[link_name = "erf"]
    safe fn libm_erf(x: f64) -> f64;
}

/// A deterministic LCG: values uniform in [-scale, scale), rounded to bf16 (returned as their f32 values).
fn values(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
            bf16::from_f32(u * scale).to_f32()
        })
        .collect()
}

fn to_bf16(v: &[f32]) -> Vec<bf16> {
    v.iter().map(|&x| bf16::from_f32(x)).collect()
}

/// Rounds to bf16 and back, as the reference does at each of its bf16 tensors.
fn rb(v: &mut [f32]) {
    for x in v {
        *x = bf16::from_f32(*x).to_f32();
    }
}

fn f32s(a: &Array) -> Vec<f32> {
    let a = ops::astype(&ops::contiguous(a).unwrap(), Dtype::F32).unwrap();
    a.to_vec::<f32>().unwrap()
}

fn bf16_bits(a: &Array) -> Vec<u16> {
    assert_eq!(a.dtype(), Dtype::BF16);
    let a = ops::contiguous(a).unwrap();
    a.to_vec::<bf16>()
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

/// The tiny checkpoint: name -> (bf16 values as f32, shape).
struct Weights(HashMap<String, (Vec<f32>, Vec<usize>)>);

impl Weights {
    fn random(cfg: &Config) -> Self {
        let (d, i, o) = (cfg.dim, cfg.inter, cfg.out_dim);
        let mut m = HashMap::new();
        let mut seed = 100;
        let mut add = |name: String, shape: Vec<usize>, scale: f32, offset: f32| {
            seed += 1;
            let n = shape.iter().product();
            let v = values(n, seed, scale)
                .into_iter()
                .map(|x| bf16::from_f32(x + offset).to_f32())
                .collect();
            m.insert(name, (v, shape));
        };
        let lin = |fan_in: usize| 1.0 / (fan_in as f32).sqrt();
        add(
            "vision.patch_embed.proj.weight".into(),
            vec![d, PATCH_LEN],
            lin(PATCH_LEN),
            0.0,
        );
        add("vision.patch_embed.proj.bias".into(), vec![d], 0.1, 0.0);
        for b in 0..cfg.blocks {
            let p = format!("vision.blocks.{b}.");
            add(format!("{p}norm1.weight"), vec![d], 0.2, 1.0);
            add(
                format!("{p}attn.wqkv.weight"),
                vec![3 * d, d],
                2.0 * lin(d),
                0.0,
            );
            add(format!("{p}attn.wqkv.bias"), vec![3 * d], 0.1, 0.0);
            add(format!("{p}attn.wo.weight"), vec![d, d], lin(d), 0.0);
            add(format!("{p}attn.wo.bias"), vec![d], 0.1, 0.0);
            add(format!("{p}norm2.weight"), vec![d], 0.2, 1.0);
            add(
                format!("{p}mlp.w1.weight"),
                vec![2 * i, d],
                2.0 * lin(d),
                0.0,
            );
            add(format!("{p}mlp.w2.weight"), vec![d, i], 2.0 * lin(i), 0.0);
        }
        add("vision.norm.weight".into(), vec![d], 0.2, 1.0);
        add(
            "aligner.w1.weight".into(),
            vec![o, 9 * d],
            2.0 * lin(9 * d),
            0.0,
        );
        add("aligner.w1.bias".into(), vec![o], 0.1, 0.0);
        add("aligner.w2.weight".into(), vec![o, o], lin(o), 0.0);
        add("aligner.w2.bias".into(), vec![o], 0.1, 0.0);
        for name in ["image_start", "image_newline", "image_end"] {
            add(name.into(), vec![o], 1.0, 0.0);
        }
        Self(m)
    }

    fn get(&self, name: &str) -> &[f32] {
        &self.0.get(name).unwrap_or_else(|| panic!("no {name}")).0
    }

    fn array(&self, name: &str) -> Result<Array> {
        let (v, shape) = self
            .0
            .get(name)
            .ok_or_else(|| anyhow!("{name}: not found"))?;
        let shape: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
        Ok(Array::from_slice(&to_bf16(v), &shape))
    }

    fn encoder(&self, cfg: Config) -> Result<VisionEncoder> {
        VisionEncoder::from_lookup(cfg, |n| self.array(n))
    }
}

/// Random patches as little-endian bf16 bytes, and their values.
fn patches(n: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let v = values(n * PATCH_LEN, seed, 1.0);
    let bytes = v
        .iter()
        .flat_map(|&x| bf16::from_f32(x).to_bits().to_le_bytes())
        .collect();
    (bytes, v)
}

#[test]
fn rope_tables_closed_form() {
    let (h, w, hd) = (3u32, 5u32, 64usize);
    let (cos, sin) = rope_tables(h, w, hd, 10000.0);
    let half = hd / 2;
    assert_eq!(cos.len(), (h * w) as usize * half);
    assert_eq!(sin.len(), cos.len());
    for r in 0..h as usize {
        for c in 0..w as usize {
            let p = r * w as usize + c;
            for i in 0..half {
                // The first quarter of the head rotates with the row, the second with the column.
                let pos = if i < half / 2 { r } else { c } as f64;
                let k = (i % (half / 2)) as f64;
                let a = pos / 10000f64.powf(2.0 * k / half as f64);
                let (gc, gs) = (cos[p * half + i] as f64, sin[p * half + i] as f64);
                assert!(
                    (gc - a.cos()).abs() <= 1e-6,
                    "cos p {p} i {i}: {gc} vs {}",
                    a.cos()
                );
                assert!(
                    (gs - a.sin()).abs() <= 1e-6,
                    "sin p {p} i {i}: {gs} vs {}",
                    a.sin()
                );
            }
        }
    }
}

/// The CPU 3x3 unfold of a row-major [h*w, c] grid: zero padding bottom/right, feature `ch*9 + dy*3 + dx`.
fn unfold3_cpu(x: &[f32], h: usize, w: usize, c: usize) -> Vec<f32> {
    let (h3, w3) = (h.div_ceil(3), w.div_ceil(3));
    let mut out = Vec::with_capacity(h3 * w3 * 9 * c);
    for wr in 0..h3 {
        for wc in 0..w3 {
            for ch in 0..c {
                for dy in 0..3 {
                    for dx in 0..3 {
                        let (y, xx) = (wr * 3 + dy, wc * 3 + dx);
                        out.push(if y < h && xx < w {
                            x[(y * w + xx) * c + ch]
                        } else {
                            0.0
                        });
                    }
                }
            }
        }
    }
    out
}

#[test]
fn unfold3_matches_cpu_loop() {
    let _g = gpu_lock();
    let (h, w, c) = (4usize, 5usize, 2usize);
    // Distinct nonzero values, so a padded zero or a misplaced element shows.
    let v: Vec<f32> = (0..h * w * c).map(|i| i as f32 + 1.0).collect();
    let x = Array::from_slice(&v, &[(h * w) as i32, c as i32]);
    let y = unfold3(&x, h as u32, w as u32).unwrap();
    assert_eq!(y.shape(), [4, 18]);
    assert_eq!(f32s(&y), unfold3_cpu(&v, h, w, c));
    // bf16 too (the encoder's dtype).
    let xb = ops::astype(&x, Dtype::BF16).unwrap();
    let yb = unfold3(&xb, h as u32, w as u32).unwrap();
    assert_eq!(yb.dtype(), Dtype::BF16);
    assert_eq!(f32s(&yb), unfold3_cpu(&v, h, w, c));
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Tok {
    Start,
    Image(usize),
    Newline,
    End,
}

/// The token-type layout `[START] + ([IMAGE] * w + [NEWLINE]) * h + [END]`, image rows numbered row-major.
fn layout(h: usize, w: usize) -> Vec<Tok> {
    let mut t = vec![Tok::Start];
    for r in 0..h {
        t.extend((0..w).map(|c| Tok::Image(r * w + c)));
        t.push(Tok::Newline);
    }
    t.push(Tok::End);
    t
}

#[test]
fn span_rows_len_matches_layout() {
    for (vh, vw) in [
        (1, 1),
        (3, 3),
        (4, 5),
        (2, 7),
        (9, 9),
        (93, 93),
        (3, 3063),
        (3063, 3),
    ] {
        let (h, w) = ((vh as usize).div_ceil(3), (vw as usize).div_ceil(3));
        assert_eq!(span_rows_len(vh, vw), Some(layout(h, w).len()), "{vh}x{vw}");
    }
    assert_eq!(span_rows_len(1, 1), Some(4));
    assert_eq!(span_rows_len(3, 3063), Some(MAX_SPAN_ROWS));
    assert_eq!(span_rows_len(3, 3066), Some(MAX_SPAN_ROWS + 1));
    // Empty grids have no span; the extreme grid's count does not overflow.
    for (vh, vw) in [(0, 0), (0, 5), (5, 0), (0, u32::MAX), (u32::MAX, 0)] {
        assert_eq!(span_rows_len(vh, vw), None, "{vh}x{vw}");
    }
    let n = (u32::MAX as usize).div_ceil(3);
    assert_eq!(span_rows_len(u32::MAX, u32::MAX), Some(n * (n + 1) + 2));
}

#[test]
fn pack_layout_is_exact() {
    let _g = gpu_lock();
    let wts = Weights::random(&TINY);
    let enc = wts.encoder(TINY).unwrap();
    let (h, w, d) = (2usize, 3usize, TINY.out_dim);
    let img = values(h * w * d, 7, 4.0);
    let rows = Array::from_slice(&to_bf16(&img), &[(h * w) as i32, d as i32]);
    let span = enc.pack(&rows, h as u32, w as u32).unwrap();
    let lay = layout(h, w);
    assert_eq!(span.shape(), [lay.len() as i32, d as i32]);
    assert_eq!(span.dtype(), Dtype::BF16);
    let got = f32s(&span);
    assert_eq!(lay[0], Tok::Start);
    assert_eq!(lay[lay.len() - 1], Tok::End);
    for r in 0..h {
        assert_eq!(lay[1 + (w + 1) * r + w], Tok::Newline);
    }
    for (i, t) in lay.iter().enumerate() {
        let want: &[f32] = match *t {
            Tok::Start => wts.get("image_start"),
            Tok::Newline => wts.get("image_newline"),
            Tok::End => wts.get("image_end"),
            Tok::Image(k) => &img[k * d..(k + 1) * d],
        };
        assert_eq!(&got[i * d..(i + 1) * d], want, "row {i} ({t:?})");
    }
    // A row count that does not match the grid is an error.
    assert!(enc.pack(&rows, 3, 3).is_err());
    // Empty, oversized and overflowing grids, and rows that are not bf16, are errors too.
    for (gh, gw) in [
        (0, 3),
        (2, 0),
        (1, 1023),
        (u32::MAX, u32::MAX),
        (u32::MAX, 1),
        (65536, 65536),
    ] {
        let e = err(enc.pack(&rows, gh, gw));
        assert!(
            e.contains("empty or its span is over 1024"),
            "{gh}x{gw}: {e}"
        );
    }
    let rows_f32 = ops::astype(&rows, Dtype::F32).unwrap();
    assert!(err(enc.pack(&rows_f32, h as u32, w as u32)).contains("not BF16"));
}

// ---- The CPU reference: vision.py's forward in f32, rounding to bf16 where torch's bf16 tensors are. ----

/// `x [n, k] @ w[n_out, k].T (+ b)`, f32 accumulate.
fn linear(x: &[f32], n: usize, k: usize, w: &[f32], b: Option<&[f32]>) -> Vec<f32> {
    let m = w.len() / k;
    let mut y = vec![0f32; n * m];
    for i in 0..n {
        let xi = &x[i * k..(i + 1) * k];
        for j in 0..m {
            let wj = &w[j * k..(j + 1) * k];
            let s: f32 = xi.iter().zip(wj).map(|(a, b)| a * b).sum();
            y[i * m + j] = s + b.map_or(0.0, |b| b[j]);
        }
    }
    rb(&mut y);
    y
}

fn rms_norm(x: &[f32], d: usize, w: &[f32], eps: f32) -> Vec<f32> {
    let mut y = Vec::with_capacity(x.len());
    for row in x.chunks(d) {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let r = 1.0 / (ms + eps).sqrt();
        y.extend(row.iter().zip(w).map(|(v, w)| w * (v * r)));
    }
    rb(&mut y);
    y
}

fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
    rb(x);
}

/// Every stage of the reference forward, named as the encoder's tap names them.
fn reference(
    cfg: &Config,
    wts: &Weights,
    p: &[f32],
    vh: usize,
    vw: usize,
) -> Vec<(String, Vec<f32>)> {
    let (d, nh, hd, inter) = (cfg.dim, cfg.heads, cfg.head_dim, cfg.inter);
    let n = vh * vw;
    let half = hd / 2;
    let quarter = hd / 4;
    let mut stages = vec![];
    // RoPE: per patch, angles [row * inv, col * inv] with inv[i] = theta^(-2i / half).
    let mut cos = vec![0f32; n * half];
    let mut sin = vec![0f32; n * half];
    for r in 0..vh {
        for c in 0..vw {
            for i in 0..half {
                let pos = if i < quarter { r } else { c } as f32;
                let inv = 1.0 / cfg.theta.powf((2 * (i % quarter)) as f32 / half as f32);
                let a = pos * inv;
                cos[(r * vw + c) * half + i] = a.cos();
                sin[(r * vw + c) * half + i] = a.sin();
            }
        }
    }
    let rotary = |t: &mut [f32]| {
        for i in 0..n {
            for h in 0..nh {
                let base = (i * nh + h) * hd;
                for j in 0..half {
                    let (x1, x2) = (t[base + j], t[base + half + j]);
                    let (c, s) = (cos[i * half + j], sin[i * half + j]);
                    t[base + j] = x1 * c - x2 * s;
                    t[base + half + j] = x2 * c + x1 * s;
                }
            }
        }
        rb(t);
    };
    let mut x = linear(
        p,
        n,
        PATCH_LEN,
        wts.get("vision.patch_embed.proj.weight"),
        Some(wts.get("vision.patch_embed.proj.bias")),
    );
    stages.push(("patch_embed".to_string(), x.clone()));
    let scale = 1.0 / (hd as f32).sqrt();
    for b in 0..cfg.blocks {
        let g = |s: &str| wts.get(&format!("vision.blocks.{b}.{s}"));
        let h = rms_norm(&x, d, g("norm1.weight"), cfg.eps);
        let qkv = linear(&h, n, d, g("attn.wqkv.weight"), Some(g("attn.wqkv.bias")));
        let (mut q, mut k, mut v) = (vec![], vec![], vec![]);
        for row in qkv.chunks(3 * d) {
            q.extend_from_slice(&row[..d]);
            k.extend_from_slice(&row[d..2 * d]);
            v.extend_from_slice(&row[2 * d..]);
        }
        rotary(&mut q);
        rotary(&mut k);
        // Full bidirectional attention per head, f32 softmax, output rounded to bf16.
        let mut o = vec![0f32; n * d];
        for hh in 0..nh {
            for i in 0..n {
                let qi = &q[(i * nh + hh) * hd..][..hd];
                let sc: Vec<f32> = (0..n)
                    .map(|j| {
                        let kj = &k[(j * nh + hh) * hd..][..hd];
                        qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let m = sc.iter().copied().fold(f32::MIN, f32::max);
                let e: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
                let den: f32 = e.iter().sum();
                for t in 0..hd {
                    o[i * d + hh * hd + t] = (0..n)
                        .map(|j| e[j] * v[(j * nh + hh) * hd + t])
                        .sum::<f32>()
                        / den;
                }
            }
        }
        rb(&mut o);
        let a = linear(&o, n, d, g("attn.wo.weight"), Some(g("attn.wo.bias")));
        add(&mut x, &a);

        let h = rms_norm(&x, d, g("norm2.weight"), cfg.eps);
        let gu = linear(&h, n, d, g("mlp.w1.weight"), None);
        let mut act = Vec::with_capacity(n * inter);
        for row in gu.chunks(2 * inter) {
            let (gate, up) = row.split_at(inter);
            for (gv, uv) in gate.iter().zip(up) {
                let s = bf16::from_f32(gv / (1.0 + (-gv).exp())).to_f32();
                act.push(s * uv);
            }
        }
        rb(&mut act);
        let m = linear(&act, n, inter, g("mlp.w2.weight"), None);
        add(&mut x, &m);
        stages.push((format!("block_{b}"), x.clone()));
    }
    let x = rms_norm(&x, d, wts.get("vision.norm.weight"), cfg.eps);
    stages.push(("vit_norm".to_string(), x.clone()));

    let merged = unfold3_cpu(&x, vh, vw, d);
    let rows = vh.div_ceil(3) * vw.div_ceil(3);
    let mut y = linear(
        &merged,
        rows,
        9 * d,
        wts.get("aligner.w1.weight"),
        Some(wts.get("aligner.w1.bias")),
    );
    for v in &mut y {
        let x = f64::from(*v);
        *v = (0.5 * x * (1.0 + libm_erf(x / std::f64::consts::SQRT_2))) as f32;
    }
    rb(&mut y);
    let out = linear(
        &y,
        rows,
        cfg.out_dim,
        wts.get("aligner.w2.weight"),
        Some(wts.get("aligner.w2.bias")),
    );
    stages.push(("aligner".to_string(), out));
    stages
}

/// (relative Frobenius error, minimum row cosine) of `got` against `want`, rows of `d`.
fn compare(got: &[f32], want: &[f32], d: usize) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let (mut err, mut norm) = (0f64, 0f64);
    let mut min_cos = 1f64;
    for (g, w) in got.chunks(d).zip(want.chunks(d)) {
        let (mut gw, mut gg, mut ww) = (0f64, 0f64, 0f64);
        for (&a, &b) in g.iter().zip(w) {
            let (a, b) = (f64::from(a), f64::from(b));
            err += (a - b) * (a - b);
            norm += b * b;
            gw += a * b;
            gg += a * a;
            ww += b * b;
        }
        min_cos = min_cos.min(gw / (gg.sqrt() * ww.sqrt()).max(1e-30));
    }
    ((err / norm).sqrt(), min_cos)
}

/// The whole tiny forward against the CPU reference, stage by stage, on a 4x5 grid (the aligner pads).
#[test]
fn forward_matches_cpu_reference() {
    let _g = gpu_lock();
    let wts = Weights::random(&TINY);
    let enc = wts.encoder(TINY).unwrap();
    let (vh, vw) = (4usize, 5usize);
    let (bytes, p) = patches(vh * vw, 3);
    let mut taps: Vec<(String, Array)> = vec![];
    let out = enc
        .encode_with(&bytes, vh as u32, vw as u32, &mut |name, a| {
            taps.push((name.to_string(), a.clone()));
            Ok(())
        })
        .unwrap();
    let names: Vec<&str> = taps.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "rope_cos",
            "rope_sin",
            "patch_embed",
            "block_0",
            "block_1",
            "vit_norm",
            "aligner"
        ]
    );
    let rows = vh.div_ceil(3) * vw.div_ceil(3);
    assert_eq!(out.shape(), [rows as i32, TINY.out_dim as i32]);
    assert_eq!(out.dtype(), Dtype::BF16);
    let tapped: HashMap<&str, &Array> = taps.iter().map(|(n, a)| (n.as_str(), a)).collect();
    assert_eq!(f32s(tapped["aligner"]), f32s(&out));
    for (name, want) in reference(&TINY, &wts, &p, vh, vw) {
        let a = tapped[name.as_str()];
        assert_eq!(a.dtype(), Dtype::BF16, "{name}");
        let d = if name == "aligner" {
            TINY.out_dim
        } else {
            TINY.dim
        };
        let (rel, cos) = compare(&f32s(a), &want, d);
        assert!(
            rel <= 2e-2 && cos >= 0.999,
            "{name}: rel {rel:.3e}, cos {cos:.6}"
        );
    }
}

/// The error message of a call that must fail.
fn err<T>(r: Result<T>) -> String {
    match r {
        Ok(_) => panic!("expected an error"),
        Err(e) => format!("{e:#}"),
    }
}

#[test]
fn input_errors() {
    let _g = gpu_lock();
    let wts = Weights::random(&TINY);
    let enc = wts.encoder(TINY).unwrap();
    let (bytes, _) = patches(4 * 5, 1);
    let msg = err::<Array>;
    // Wrong byte length: one byte short, and a grid that does not match the bytes.
    assert!(msg(enc.encode(&bytes[1..], 4, 5)).contains("patch bytes"));
    assert!(enc.encode(&bytes, 5, 4).is_ok());
    assert!(msg(enc.encode(&bytes, 4, 6)).contains("patch bytes"));
    // An empty grid.
    assert!(msg(enc.encode(&[], 0, 5)).contains("empty"));
    assert!(msg(enc.span_rows(&[], 3, 0)).contains("empty"));
    // A span over MAX_SPAN_ROWS: 3x3066 patches make 1x1022 rows, 1025 with the delimiters.
    let big = vec![0u8; 3 * 3066 * PATCH_LEN * 2];
    assert!(msg(enc.span_rows(&big, 3, 3066)).contains("over 1024"));
    // Extreme grids fail on the span bound, before any size arithmetic or MLX work.
    for (vh, vw) in [
        (u32::MAX, u32::MAX),
        (u32::MAX, 1),
        (1, u32::MAX),
        (65536, 65536),
    ] {
        assert!(
            msg(enc.encode(&[], vh, vw)).contains("over 1024"),
            "{vh}x{vw}"
        );
    }
    assert!(msg(enc.encode(&[], u32::MAX, 0)).contains("empty"));
}

#[test]
fn weight_errors() {
    let _g = gpu_lock();
    let mut wts = Weights::random(&TINY);
    let name = "vision.blocks.1.attn.wo.weight";
    let (v, shape) = wts.0.get_mut(name).unwrap();
    v.truncate(v.len() - TINY.dim);
    shape[0] -= 1;
    let e = err(wts.encoder(TINY));
    assert!(e.contains(name), "{e}");
    // A wrong dtype is refused too.
    let wts = Weights::random(&TINY);
    let e = VisionEncoder::from_lookup(TINY, |n| {
        let a = wts.array(n)?;
        if n == "aligner.w2.bias" {
            ops::astype(&a, Dtype::F32)
        } else {
            Ok(a)
        }
    });
    let e = err(e);
    assert!(e.contains("aligner.w2.bias"), "{e}");
    // A missing tensor's error comes through.
    let e = VisionEncoder::from_lookup(TINY, |n| {
        if n == "image_end" {
            Err(anyhow!("{n}: not found"))
        } else {
            wts.array(n)
        }
    });
    let e = err(e);
    assert!(e.contains("image_end"), "{e}");
}

#[test]
fn span_rows_is_deterministic_and_packs_encode() {
    let _g = gpu_lock();
    let wts = Weights::random(&TINY);
    let enc = wts.encoder(TINY).unwrap();
    let (vh, vw) = (7u32, 5u32);
    let (bytes, _) = patches((vh * vw) as usize, 9);
    let a = enc.span_rows(&bytes, vh, vw).unwrap();
    let b = enc.span_rows(&bytes, vh, vw).unwrap();
    assert_eq!(
        a.shape(),
        [span_rows_len(vh, vw).unwrap() as i32, TINY.out_dim as i32]
    );
    let (a, b) = (bf16_bits(&a), bf16_bits(&b));
    assert_eq!(a, b);
    // The IMAGE rows are encode's output, in row-major order between the delimiters.
    let rows = bf16_bits(&enc.encode(&bytes, vh, vw).unwrap());
    let (h, w, d) = (3usize, 2usize, TINY.out_dim);
    for (i, t) in layout(h, w).iter().enumerate() {
        if let Tok::Image(k) = *t {
            assert_eq!(&a[i * d..(i + 1) * d], &rows[k * d..(k + 1) * d], "row {i}");
        }
    }
}
