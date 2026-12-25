//! Byte tests of Leo's own prefill attention kernels (`kernels/leo/prefill_attn/`) against the kernels and ops they
//! replace, on inputs made on the GPU: values over many binades and every kind of special value, at row counts around the
//! kernels' thread and slot groups. The chunks of the oracle bundle are in `prefill::attn`'s tests.

use anyhow::Result;
use leo_mlx::test::{gpu_lock, gpu_lock_for};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, TArg, memory, ops};

use super::attn::{AttnKernels, AttnShape, HEAD_DIM, NAX_MIN_ROWS, POOLED_WIDTH, Pack, nax_spec};
use super::norm::{NormKernel, norm_spec};
use super::oracle::diff;
use super::round::{RoundKernel, round_spec};
use super::stock::Stock;
use crate::kernels::engram::Fp8Act;
use crate::kernels::ffn::tests::{Rng, bits};
use crate::prefill::norm;

const ROWS: [i32; 17] = [
    1, 5, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 2000, 4096, 4224,
];

/// bf16 test values in groups of `group`. A group of kind 0-5 has magnitudes 2^±spread and smaller ones; the other
/// kinds are any exponent, any bits, ±0, subnormals, one NaN, all NaN, +inf in it, -inf among zeros, all ±inf and
/// values around fp8's 1e-4 floor.
struct Noise(MetalKernel);

const KINDS: u32 = 16;

impl Noise {
    fn new() -> Self {
        let source = r"
            const uint i = thread_position_in_grid.x, g = i / G, at = i % G;
            auto hash = [](uint v) {
                v = (v ^ (v >> 16)) * 0x85ebca6bu;
                v = (v ^ (v >> 13)) * 0xc2b2ae35u;
                return v ^ (v >> 16);
            };
            const uint a = hash((g + 1) * 0x9e3779b9u ^ params[0]), b = hash((i + 1) * 0x2545f491u ^ params[0]);
            const uint kind = (params[1] & 1) ? (g + params[2]) % 16 : a % 6;
            const uint sign = (b & 1) << 15, m = (b >> 1) & 127;
            const int spread = int(params[3]), below = int(ctz((b >> 8) | (1u << 20)));
            const uint pick = a >> 8;
            int e = 127 + int(pick % uint(2 * spread + 1)) - spread - below;
            if (kind == 6) e = max(1 + int(pick % 254) - below, 0);
            if (kind == 15) e = 127 - 12 - below;
            uint v = sign | uint(e) << 7 | m;
            const uint nan = sign | 0x7f80 | max(m, 1u), inf = 0x7f80;
            if (kind == 7) v = (b >> 8) & 0xffff;
            if (kind == 8) v = sign;
            if (kind == 9) v = sign | m;
            if (kind == 10 && at == pick % G) v = nan;
            if (kind == 11) v = nan;
            if (kind == 12 && at == pick % G) v = inf;
            if (kind == 13) v = at == pick % G ? 0x8000 | inf : sign;
            if (kind == 14) v = sign | inf;
            if ((params[1] & 2) && !(v & 0x7f80)) v &= 0x8000;
            if ((params[1] & 4) && !((b >> 20) & 15)) v = sign | max(m, 1u);
            if ((params[1] & 8) && at >= 32) v = sign | max(m, 1u);
            out[i] = ushort(v);
        ";
        Self(
            MetalKernel::new(
                "leo_test_noise",
                &["params"],
                &["out"],
                source,
                "",
                true,
                false,
            )
            .unwrap(),
        )
    }

    fn call(&self, shape: &[i32], group: i32, params: [u32; 4]) -> Array {
        let out = self
            .0
            .call(&KernelCall {
                inputs: &[&Array::from_slice(&params, &[4])],
                template: &[("G", TArg::Int(group))],
                grid: [shape.iter().product::<i32>() as u32, 1, 1],
                threadgroup: [256, 1, 1],
                out_shapes: &[shape],
                out_dtypes: &[Dtype::U16],
                init_value: None,
            })
            .unwrap()
            .remove(0);
        ops::view(&out, Dtype::BF16).unwrap()
    }

    /// Finite values only.
    fn plain(&self, shape: &[i32], group: i32, spread: u32, seed: u32) -> Array {
        self.call(shape, group, [seed, 0, 0, spread])
    }

    /// Every kind in turn, from kind `first` on.
    fn special(&self, shape: &[i32], group: i32, spread: u32, seed: u32, first: u32) -> Array {
        self.call(shape, group, [seed, 1, first, spread])
    }

    /// [`Self::plain`] with a subnormal in place of about one value in 16.
    fn sprinkled(&self, shape: &[i32], group: i32, spread: u32, seed: u32) -> Array {
        self.call(shape, group, [seed, 4, 0, spread])
    }

    /// [`Self::plain`] in the first 32 values of each group, subnormals in the others.
    fn headed(&self, shape: &[i32], group: i32, spread: u32, seed: u32) -> Array {
        self.call(shape, group, [seed, 8, 0, spread])
    }

    /// [`Self::special`] with zeros in place of its subnormals.
    fn flushed(&self, shape: &[i32], group: i32, spread: u32, seed: u32, first: u32) -> Array {
        self.call(shape, group, [seed, 3, first, spread])
    }
}

/// `got` is `want` byte for byte; else fails with the first differing groups of `group` values and their input `x`
/// (laid out as the outputs).
fn assert_bytes(what: &str, got: &Array, want: &Array, x: &Array, group: usize) {
    let d = diff(what, got, want);
    if d.differ == 0 {
        return;
    }
    let (g, w, x) = (bits(got), bits(want), bits(x));
    let hex = |v: &[u16]| {
        let v: Vec<String> = v.iter().map(|b| format!("{b:04x}")).collect();
        v.join(" ")
    };
    let groups: Vec<String> = (0..g.len() / group)
        .filter(|i| g[i * group..][..group] != w[i * group..][..group])
        .take(4)
        .map(|i| {
            let r = i * group..(i + 1) * group;
            let (x, g, w) = (hex(&x[r.clone()]), hex(&g[r.clone()]), hex(&w[r]));
            format!("group {i}\n  in   {x}\n  got  {g}\n  want {w}")
        })
        .collect();
    panic!("{what}: {d:?}\n{}", groups.join("\n"));
}

/// Nothing in the templates depends on the rows, the context or the position: a chunk length not seen before compiles no
/// pipeline of these kernels.
#[test]
fn pipelines_do_not_depend_on_the_chunk() {
    let templates = |rows: i32, start: i32, ratio: i32, keys: i32| {
        let shape = AttnShape {
            rows,
            heads: HEADS,
            dim: HEAD_DIM,
            window_rows: start.min(WINDOW) + rows,
            pooled_rows: keys,
            window_slots: WINDOW,
            pooled_slots: keys.min(512),
        };
        [
            round_spec(&[1, rows, 5120], false),
            round_spec(&[1, 4, rows, 1024], true),
            norm_spec(&[1, rows, 1280], 1e-6),
            norm_spec(&[1, rows, HEAD_DIM], 1e-6),
            nax_spec(&shape, start, WINDOW, ratio, scale()),
        ]
        .map(|s| s.unwrap().template)
    };
    let one = templates(16, 0, 1, 0);
    assert_eq!(one, templates(2001, 131_072, 1, 133_073));
    assert_eq!(one, templates(4096, 9000, 2, 6548));
}

/// `RoundKernel` gives `Fp8Act`'s bytes: on x, q and the output of wo_a at every row count, wo_a's group-major
/// product against the layout copy and `Fp8Act`, and with every bf16 value as the largest of its group and beside 1.
#[test]
fn round_matches_fp8_act() {
    let _g = gpu_lock_for(1_000_000_000);
    let (k, act, noise) = (
        RoundKernel::new().unwrap(),
        Fp8Act::new().unwrap(),
        Noise::new(),
    );
    for (i, rows) in ROWS.into_iter().enumerate() {
        for width in [5120, 1280] {
            let x = noise.special(&[1, rows, width], 32, 20, 7 + i as u32, 0);
            let (got, want) = (k.call(&x).unwrap(), act.call(&x).unwrap());
            assert_bytes(&format!("{rows} x {width}"), &got, &want, &x, 32);
        }
        let x = noise.special(&[1, 4, rows, 1024], 32, 20, 70 + i as u32, 0);
        let by_row = ops::contiguous(&ops::transpose(&x, &[0, 2, 1, 3]).unwrap()).unwrap();
        let (got, want) = (k.group_major(&x).unwrap(), act.call(&by_row).unwrap());
        assert_eq!(got.shape(), [1, rows, 4, 1024]);
        assert_bytes(
            &format!("{rows} rows group-major"),
            &got,
            &want,
            &by_row,
            32,
        );
    }
    for rest in [0u16, 0x3f80] {
        let mut v = vec![rest; 32 << 16];
        for b in 0..1usize << 16 {
            v[b * 32 + b % 32] = b as u16;
        }
        let x = ops::view(&Array::from_slice(&v, &[1 << 16, 32]), Dtype::BF16).unwrap();
        let (got, want) = (k.call(&x).unwrap(), act.call(&x).unwrap());
        assert_bytes(
            &format!("every value beside {rest:04x}"),
            &got,
            &want,
            &x,
            32,
        );
    }
}

/// `NormKernel` gives `prefill::norm`'s bytes at both widths and every row count (one row and fewer than 32 take
/// another MLX kernel than the rest), every kind of row at each.
#[test]
fn norm_matches_ops() {
    let _g = gpu_lock();
    let (k, noise) = (NormKernel::new().unwrap(), Noise::new());
    for d in [1280, HEAD_DIM] {
        let w = noise.plain(&[d], d, 1, 3);
        for (i, rows) in ROWS.into_iter().enumerate() {
            let starts = KINDS.div_ceil(rows as u32);
            for first in (0..starts).map(|s| s * rows as u32) {
                let x = noise.special(&[1, rows, d], d, 20, 11 + i as u32, first);
                for eps in [1e-6, 1e-20] {
                    let (got, want) = (k.call(&x, &w, eps).unwrap(), norm(&x, &w, eps).unwrap());
                    let what = format!("{rows} x {d}, eps {eps}, kinds from {first}");
                    assert_bytes(&what, &got, &want, &x, d as usize);
                }
            }
        }
    }
    for d in [64, 1024, 5120] {
        assert!(norm_spec(&[1, 2, d], 1e-6).is_err(), "width {d}");
    }
}

/// One attention call: q, cos, sin, window, pooled, ci, sink; start and ratio.
struct Call {
    x: [Array; 7],
    start: i32,
    ratio: i32,
}

const WINDOW: i32 = 128;
const HEADS: i32 = 32;

impl Call {
    /// oMLX's attention on q after its RoPE, bf16 [1, H, L, D].
    fn stock(&self, k: &AttnKernels, stock: &Stock) -> (Array, bool) {
        let [q, cos, sin, window, pooled, ci, sink] = &self.x;
        let q = k.rope(q, cos, sin, false, false).unwrap();
        // only the other paths read the window's ids
        let wi = ops::zeros(&[1, q.shape()[1], 0], Dtype::I32).unwrap();
        let (start, ratio) = (self.start, self.ratio);
        let out = stock
            .attention(
                k,
                &q,
                window,
                pooled,
                &wi,
                ci,
                sink,
                scale(),
                start,
                ratio,
                WINDOW,
            )
            .unwrap();
        assert!(out.1, "not on the tensor unit");
        out
    }

    /// The one kernel's output [1, L, H, D].
    fn fused(&self, k: &AttnKernels) -> Array {
        self.keeping(k, &mut None).unwrap()
    }

    /// [`Self::fused`] with the compressed rows of `kept`, if it holds them, or left there.
    fn keeping(&self, k: &AttnKernels, kept: &mut Option<Array>) -> Result<Array> {
        let [q, cos, sin, window, pooled, ci, sink] = &self.x;
        let (start, ratio) = (self.start, self.ratio);
        k.nax_attention(
            q,
            cos,
            sin,
            window,
            pooled,
            kept,
            ci,
            sink,
            scale(),
            start,
            ratio,
            WINDOW,
        )
    }

    /// The one kernel against the three: RoPE, the attention, inverse RoPE + act_quant to token-major. Returns the
    /// attention's output [1, H, L, D].
    fn check(&self, k: &AttnKernels, stock: &Stock, what: &str) -> Array {
        let [q, cos, sin, ..] = &self.x;
        let got = self.fused(k);
        let out = self.stock(k, stock);
        let want = stock.activation(k, &out, cos, sin).unwrap();
        assert_bytes(what, &got, &want, q, HEAD_DIM as usize);
        out.0
    }
}

fn scale() -> f32 {
    f64::from(HEAD_DIM).powf(-0.5) as f32
}

/// cos and sin [rows, 32] of positions from `start` on.
fn tables(start: i32, rows: i32) -> [Array; 2] {
    let (mut c, mut s) = (vec![], vec![]);
    for p in start..start + rows {
        for j in 0..32 {
            let a = f64::from(p) * 1e4f64.powf(-f64::from(j) / 32.0);
            c.push(a.cos() as f32);
            s.push(a.sin() as f32);
        }
    }
    [c, s].map(|v| Array::from_slice(&v, &[rows, 32]))
}

/// Fills column group `g` (32 columns) of a packed window row: an e8m0 scale byte and its values' e4m3 codes.
fn window_group(row: &mut [u8], g: usize, scale: u8, code: impl Fn(usize) -> u8) {
    for (j, c) in row[g * 32..][..32].iter_mut().enumerate() {
        *c = code(j);
    }
    row[512 + g] = scale;
}

/// `packed` rows u8 [1, S, width] with `f(row index, row)` applied to each.
fn patch(packed: &Array, f: impl Fn(usize, &mut [u8])) -> Array {
    let shape = packed.shape();
    let mut v = packed.to_vec::<u8>().unwrap();
    for (i, row) in v.chunks_mut(shape[2] as usize).enumerate() {
        f(i, row);
    }
    Array::from_slice(&v, &shape)
}

/// The column that [`Special::Overflow`] fills: q is zero there.
const HUGE: usize = 5 * 32 + 9;

/// Keys/values that give the store the groups plain ones do not. e4m3 codes: 0x38 is 1.0, 0x3d 1.625, 0x3e 1.75,
/// 0x7e 448; a scale byte b is 2^(b − 127).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Special {
    None,
    /// Every row, compressed ones too, is zero in one group; every fourth has values up to 448 in the next, past every key
    /// that [`keys_are_bounded_by_the_norm`] allows the checkpoint's weights.
    Extremes,
    /// Row 0, which the query at position 0 sees alone and passes through: groups of zeros, of fp32 subnormals and
    /// with a maximum of 1.625 and 1.75 · 2^-14, on both sides of 1e-4. Rows 1 and 2 hold one infinity each: a query of
    /// the other sign in that column scores −inf there, and 0 · inf leaves one NaN among finite values. Its q has no
    /// subnormals ([`subnormal_queries_are_zero_to_the_old_kernels`]).
    Edges,
    /// Every other row has 448 · 2^119 in a column where q is zero: the weighted sum overflows to one infinity among
    /// finite values.
    Overflow,
}

impl Special {
    fn apply(self, c: &mut Call) {
        let small = |j: usize| [0x21, 0xa9][j % 2]; // 0.14 and −0.28
        let window = match self {
            Special::None => return,
            Special::Extremes => patch(&c.x[3], |i, r| {
                window_group(r, 1, 130, |_| 0);
                if i % 4 == 0 {
                    window_group(r, 2, 127, |j| [0x7e, 0xf9, 0x65, 0xee][j % 4]); // 448, −288, 52 and −112
                }
            }),
            Special::Edges => patch(&c.x[3], |i, r| match i {
                0 => {
                    window_group(r, 0, 130, |_| 0);
                    window_group(r, 1, 1, |j| [0x30, 0xb4][j % 2]); // 0.5 and −0.75, times 2^-126
                    window_group(r, 2, 113, |j| if j == 7 { 0x3d } else { small(j) });
                    window_group(r, 3, 113, |j| if j == 30 { 0xbe } else { small(j) });
                }
                1 => window_group(r, 6, 255, |j| if j == 5 { 0x38 } else { 0 }),
                2 => window_group(r, 7, 255, |j| if j == 18 { 0xb8 } else { 0 }),
                _ => {}
            }),
            Special::Overflow => patch(&c.x[3], |i, r| {
                if i % 2 == 0 {
                    window_group(r, HUGE / 32, 246, |j| if j == HUGE % 32 { 0x7e } else { 0 });
                }
            }),
        };
        c.x[3] = window;
        match self {
            // fp4 codes, two a byte, and an fp8 scale per 16: 0x69 is 72, times at most 6
            Special::Extremes => {
                c.x[4] = patch(&c.x[4], |i, r| {
                    r[16..32].fill(0);
                    if i % 4 == 0 {
                        r[256 + 4..256 + 6].fill(0x69);
                    }
                })
            }
            // the query at position 0 keeps row 0 as it is in every other head: no weight on the sink
            Special::Edges => {
                let mut sink = c.x[6].to_vec::<f32>().unwrap();
                sink.iter_mut().step_by(2).for_each(|s| *s = -1e4);
                c.x[6] = Array::from_slice(&sink, &[HEADS]);
            }
            Special::Overflow => {
                let mut keep = vec![true; HEAD_DIM as usize];
                keep[HUGE] = false;
                let keep = Array::from_slice(&keep, &[HEAD_DIM]);
                let zero = ops::zeros(&[1], Dtype::BF16).unwrap();
                c.x[0] = ops::where_(&keep, &c.x[0], &zero).unwrap();
            }
            Special::None => {}
        }
    }
}

/// How many 32-column groups of an attention's output [1, H, L, 512], ahead of its activation and of its rotated
/// columns, are of each kind the activation could treat apart.
#[derive(Debug, Default)]
struct Groups {
    zero: usize,
    subnormal: usize,
    /// Largest magnitude within 10 % under, or over, 1e-4.
    under: usize,
    over: usize,
    /// One NaN, the rest finite and not all zero.
    one_nan: usize,
    /// One infinity, the rest finite.
    one_inf: usize,
}

impl Groups {
    fn of(out: &Array) -> Self {
        let mut n = Self::default();
        for row in bits(out).chunks(HEAD_DIM as usize) {
            for g in row[..448].chunks(32) {
                let v = g.iter().map(|&b| half::bf16::from_bits(b).to_f32().abs());
                let (mut max, mut nans, mut infs) = (0f32, 0, 0);
                for v in v {
                    nans += usize::from(v.is_nan());
                    infs += usize::from(v.is_infinite());
                    if v.is_finite() {
                        max = max.max(v);
                    }
                }
                match (nans, infs) {
                    (1, 0) => n.one_nan += usize::from(max > 0.0),
                    (0, 1) => n.one_inf += 1,
                    (0, 0) => {
                        n.zero += usize::from(max == 0.0);
                        n.subnormal += usize::from(max > 0.0 && max < f32::MIN_POSITIVE);
                        n.under += usize::from((0.9e-4..1e-4).contains(&max));
                        n.over += usize::from((1e-4..1.1e-4).contains(&max));
                    }
                    _ => {}
                }
            }
        }
        n
    }
}

/// `rows` queries from `start` on over the window and `slots` of the compressed rows of `ratio` (0: none).
fn call(
    k: &AttnKernels,
    n: &Noise,
    q: Array,
    start: i32,
    ratio: i32,
    slots: i32,
    seed: u32,
) -> Call {
    let rows = q.shape()[1];
    let d = HEAD_DIM;
    let packed = |rows: i32, mode, seed| k.pack(&n.plain(&[1, rows, d], d, 2, seed), mode).unwrap();
    let window = packed(start.min(WINDOW) + rows, Pack::Window, seed + 1);
    let (pooled, ci) = if ratio == 0 {
        (
            ops::zeros(&[1, 0, POOLED_WIDTH], Dtype::U8).unwrap(),
            ops::zeros(&[1, rows, 0], Dtype::I32).unwrap(),
        )
    } else {
        // ascending ids, the first few of some rows -1 and the last ones past the row's causal limit
        let keys = (start + rows) / ratio;
        let slots = slots.min(keys);
        let ids: Vec<i32> = (0..rows)
            .flat_map(|r| {
                (0..slots).map(move |j| {
                    let id = (i64::from(j) * i64::from(keys) / i64::from(slots)) as i32;
                    if j < r % 5 { -1 } else { id }
                })
            })
            .collect();
        (
            packed(keys, Pack::Compressed, seed + 2),
            Array::from_slice(&ids, &[1, rows, slots]),
        )
    };
    let sink = Array::from_slice(&Rng::new(seed.into()).f32s(HEADS as usize, 1.0), &[HEADS]);
    let [cos, sin] = tables(start, rows);
    Call {
        x: [q, cos, sin, window, pooled, ci, sink],
        start,
        ratio,
    }
}

/// `leo_prefill_attention` gives the bytes of RoPE, oMLX's tensor-unit attention and the inverse RoPE + act_quant:
/// window-only and with 512 slots of ratio 1 and 2, from position 0 and deep (a full window, 8,000 to 132,000
/// positions), queries of every kind of value at every row count the kernel takes, and keys/values that make the groups
/// of [`Groups`].
#[test]
fn attention_matches_the_three_kernels() {
    let _g = gpu_lock_for(4_000_000_000);
    let (k, noise) = (AttnKernels::new().unwrap(), Noise::new());
    let stock = Stock::new().unwrap();
    let mut n = 0;
    for rows in ROWS.into_iter().filter(|&r| r >= NAX_MIN_ROWS) {
        // the kernel takes at most 512 compressed rows per query
        let deep = (512 * rows - rows).min(128_000);
        let cases = [
            (0, 1, 512, Special::None),
            (deep, 1, 512, Special::None),
            (deep, 2, 512, Special::None),
            (0, 2, 40, Special::Extremes),
            (0, 0, 0, Special::Edges),
            (deep, 0, 0, Special::Overflow),
        ];
        for (i, (start, ratio, slots, special)) in cases.into_iter().enumerate() {
            // the long chunks take one case each
            if rows >= 2000 && i != (rows / 100) as usize % 3 {
                continue;
            }
            let seed = 100 * rows as u32 + i as u32;
            let shape = [1, rows, HEADS, HEAD_DIM];
            let q = if special == Special::Edges {
                noise.flushed(&shape, HEAD_DIM, 2, seed, i as u32)
            } else {
                noise.special(&shape, HEAD_DIM, 2, seed, i as u32)
            };
            let mut c = call(&k, &noise, q, start, ratio, slots, seed);
            special.apply(&mut c);
            let what =
                format!("{rows} rows from {start}, ratio {ratio}, {slots} slots, {special:?}");
            let out = c.check(&k, &stock, &what);
            n += 1;
            if special == Special::None {
                continue;
            }
            // the groups are there, whatever becomes of the inputs
            let g = Groups::of(&out);
            println!("{what}: {g:?}");
            assert!(
                match special {
                    Special::Extremes => g.zero > 0,
                    Special::Edges => {
                        // The GPU flushes fp32 and bf16 subnormals: row 0's group of them comes through as zeros.
                        let first = &bits(&out)[..64];
                        first.iter().all(|b| b & 0x7fff == 0)
                            && g.subnormal == 0
                            && g.under > 0
                            && g.over > 0
                            && g.one_nan > 0
                    }
                    Special::Overflow => g.one_inf > 0,
                    Special::None => true,
                },
                "{what}: {g:?}"
            );
        }
        leo_mlx::memory::clear_cache();
    }
    assert_eq!(n, 11 * 6 + 3);
}

/// The compressed rows one call unpacked and kept give the next call, on another q and window, the bytes its own
/// unpacking gives: one row, an odd number and the most that 16 query rows take. What stays is their buffer alone,
/// without the unpacked window, the packed rows or a graph. Rows of another extent are refused, and a call without
/// compressed rows keeps none.
#[test]
fn kept_rows_replace_the_unpacking() {
    let _g = gpu_lock();
    let (k, noise) = (AttnKernels::new().unwrap(), Noise::new());
    let rows = NAX_MIN_ROWS;
    let make = |start, ratio, seed| {
        let q = noise.plain(&[1, rows, HEADS, HEAD_DIM], HEAD_DIM, 2, seed);
        let c = call(&k, &noise, q, start, ratio, 512, seed);
        leo_mlx::eval(&c.x.each_ref()).unwrap();
        c
    };
    for (i, (start, ratio)) in [(0, rows), (1, 1), (512 * rows - rows, 1)]
        .into_iter()
        .enumerate()
    {
        let first = make(start, ratio, 40 + i as u32);
        let mut next = make(start, ratio, 50 + i as u32);
        next.x[4] = first.x[4].clone();
        let keys = first.x[4].shape()[1];
        assert_eq!(keys, (start + rows) / ratio);
        let own = [&first, &next].map(|c| bits(&c.fused(&k)));
        assert_ne!(own[0], own[1]);

        leo_mlx::synchronize().unwrap();
        let before = memory::active();
        let mut kept = None;
        for (c, own) in [&first, &next].into_iter().zip(&own) {
            let got = c.keeping(&k, &mut kept).unwrap();
            assert_eq!(&bits(&got), own, "{keys} rows");
            let rows = kept.as_ref().unwrap();
            assert_eq!(rows.shape(), [1, keys, HEAD_DIM]);
            drop(got);
            leo_mlx::synchronize().unwrap();
            let held = memory::active() - before;
            let own = (keys * HEAD_DIM * 2) as usize;
            assert!(
                (own..own + (16 << 10)).contains(&held),
                "{keys} rows: {held}"
            );
        }
        let other = make(start + ratio, ratio, 60);
        let refused = other.keeping(&k, &mut kept).unwrap_err().to_string();
        assert!(refused.contains("unpacked rows"), "{refused}");
        kept = None;
        let window_only = make(start, 0, 61);
        window_only.keeping(&k, &mut kept).unwrap();
        assert!(kept.is_none());
    }
}

/// Subnormals in q that lie outside its rotated columns.
fn subnormals(q: &Array) -> usize {
    let q = bits(q);
    let own = q.chunks(HEAD_DIM as usize).flat_map(|row| &row[..448]);
    own.filter(|&&b| b & 0x7f80 == 0 && b & 0x7f != 0).count()
}

/// The RoPE pass that rotated q wrote all of it, and flushed the subnormals in all 512 columns; the kernel reads the 448
/// that are not rotated as they are, so its scores have terms of up to 1.2e-38 · |key| more. Against an infinite key
/// they show (0 · inf is NaN, and a subnormal times inf is not); with the subnormals zero the bytes are the same even
/// then. Finite keys: [`subnormal_terms_vanish_beside_finite_keys`].
#[test]
fn subnormal_queries_are_zero_to_the_old_kernels() {
    let _g = gpu_lock();
    let (k, noise) = (AttnKernels::new().unwrap(), Noise::new());
    let stock = Stock::new().unwrap();
    let (rows, seed, first) = (16, 1604, 4);
    let shape = [1, rows, HEADS, HEAD_DIM];
    let q = noise.special(&shape, HEAD_DIM, 2, seed, first);
    let mut old = call(&k, &noise, q.clone(), 0, 0, 0, seed);
    Special::Edges.apply(&mut old);

    let [_, cos, sin, ..] = &old.x;
    let rotated = bits(&k.rope(&q, cos, sin, false, false).unwrap());
    for (i, (x, y)) in bits(&q).into_iter().zip(rotated).enumerate() {
        if i % 512 < 448 && x & 0x7f80 == 0 {
            assert_eq!(y & 0x7fff, 0, "{x:04x} at {i}");
        }
    }
    assert!(subnormals(&q) > 10_000);

    let want = stock
        .activation(&k, &old.stock(&k, &stock), cos, sin)
        .unwrap();
    let zero = noise.flushed(&shape, HEAD_DIM, 2, seed, first);
    let mut new = call(&k, &noise, zero, 0, 0, 0, seed);
    Special::Edges.apply(&mut new);
    let got = new.fused(&k);
    assert_bytes("subnormals as zeros", &got, &want, &q, HEAD_DIM as usize);
}

/// Subnormals among q's ordinary values, or in all its columns but 32, change no byte against finite keys: their terms
/// vanish beside ordinary ones, and a score of nothing else is so small that its exponential is that of 0.
#[test]
fn subnormal_terms_vanish_beside_finite_keys() {
    let _g = gpu_lock_for(4_000_000_000);
    let (k, noise) = (AttnKernels::new().unwrap(), Noise::new());
    let stock = Stock::new().unwrap();
    let rows = 129;
    let deep = 512 * rows - rows;
    let shape = [1, rows, HEADS, HEAD_DIM];
    let run = |what: &str, c: &Call| {
        let n = subnormals(&c.x[0]);
        assert!(n > 100_000, "{what}: {n} subnormals");
        let out = c.check(&k, &stock, what);
        let finite = |b: u16| half::bf16::from_bits(b).is_finite();
        assert!(bits(&out).into_iter().all(finite), "{what}: not finite");
    };

    let q = |seed| noise.sprinkled(&shape, HEAD_DIM, 2, seed);
    run("plain keys", &call(&k, &noise, q(31), deep, 1, 512, 31));
    let mut c = call(&k, &noise, q(32), 0, 2, 40, 32);
    Special::Extremes.apply(&mut c);
    run("the largest keys", &c);

    // Every other key is zero where q has its ordinary values: one softmax has ordinary scores and scores of subnormal
    // terms alone, the largest of them against values up to 448.
    let q = noise.headed(&shape, HEAD_DIM, 2, 33);
    let mut c = call(&k, &noise, q, deep, 1, 512, 33);
    c.x[3] = patch(&c.x[3], |i, r| {
        if i % 2 == 0 {
            window_group(r, 0, 130, |_| 0);
        }
        window_group(r, 2, 127, |j| [0x7e, 0xf9, 0x65, 0xee][j % 4]);
    });
    c.x[4] = patch(&c.x[4], |i, r| {
        if i % 2 == 0 {
            r[..16].fill(0);
        }
        r[256 + 4..256 + 6].fill(0x69);
    });
    run("scores of subnormals alone", &c);
}

/// Every key the attention meets is packed right after an RMS norm and RoPE, in the window's format or the compressed
/// one: at most sqrt(512) times the norm's largest weight and the packing's rounding, whatever comes in. A row with an
/// infinity or a NaN comes out of the norm as zeros and NaN, which both formats store as finite values, and one whose
/// squares overflow as zeros. So no key is infinite, though the window's format could hold that.
#[test]
fn keys_are_bounded_by_the_norm() {
    let _g = gpu_lock();
    let (k, noise) = (AttnKernels::new().unwrap(), Noise::new());
    let (rows, d) = (512, HEAD_DIM);
    let shape = [1, rows, d];
    let w = noise.plain(&[d], d, 2, 3);
    let largest = |v: &[u16]| {
        let v = v.iter().map(|&b| half::bf16::from_bits(b).to_f32().abs());
        v.fold(0f32, |m, v| {
            assert!(v.is_finite());
            m.max(v)
        })
    };
    // one value a row, the others zero: the most a norm lets through
    let single: Vec<f32> = (0..rows * d)
        .map(|i| if i % d == i / d { 2f32.powi(30) } else { 0.0 })
        .collect();
    let single = ops::astype(&Array::from_slice(&single, &shape), Dtype::BF16).unwrap();
    let window_norm = NormKernel::new().unwrap();
    let [cos, sin] = tables(0, rows);
    let root = f64::from(d).sqrt() as f32;
    let bound = root * largest(&bits(&w));
    for (what, x) in [
        ("kinds of rows", noise.special(&shape, d, 100, 21, 0)),
        ("kinds of groups", noise.special(&shape, 32, 100, 22, 0)),
        ("2^±100", noise.plain(&shape, 32, 100, 23)),
        ("single values", single),
    ] {
        let key = |normed: Array, mode| {
            let rotated = k.rope(&normed, &cos, &sin, false, false).unwrap();
            k.pack(&rotated, mode).unwrap()
        };
        let eps = 1e-6;
        let window = key(window_norm.call(&x, &w, eps).unwrap(), Pack::Window);
        let compressed = key(norm(&x, &w, eps).unwrap(), Pack::Compressed);
        let (window, compressed) = k.unpack_kv_rows(&window, &compressed).unwrap();
        for (format, keys) in [("window", window), ("compressed", compressed)] {
            let most = largest(&bits(&keys));
            println!("{what}, {format}: at most {most}, the norm's bound {bound}");
            // both formats round up by at most 1/16
            assert!(most <= 1.1 * bound, "{what}, {format}: {most} of {bound}");
            if what == "single values" {
                let reached = root * largest(&bits(&w)[..448]);
                assert!(most >= 0.9 * reached, "{format}: {most} of {reached}");
            }
        }
    }
}

/// The products and sums of both rotations are fused as `v41_rope_activation`'s are, a·cos − b·sin and a·sin + b·cos:
/// tables for which a fused and an unfused one round to different values, for each of the two in turn. On the load the
/// rotated value is what is left of two near-equal products, and the only one the scores depend on; on the store it is
/// next to a tie of fp8.
#[test]
fn rotations_keep_the_contraction() {
    let _g = gpu_lock();
    let (k, noise) = (AttnKernels::new().unwrap(), Noise::new());
    let stock = Stock::new().unwrap();
    let mut r = Rng::new(5);
    let (rows, h, d) = (32usize, HEADS as usize, HEAD_DIM as usize);
    let shape = [1, rows as i32, HEADS, HEAD_DIM];
    let bf = |v: f32| half::bf16::from_f32(v).to_f32();
    let array = |v: &[f32]| ops::astype(&Array::from_slice(v, &shape), Dtype::BF16).unwrap();
    let table = |v: &[f32]| Array::from_slice(v, &[rows as i32, 32]);
    for second in [false, true] {
        // whether bf16 of the pair's first (or second) rotated value depends on the fusion that Metal's safe math mode
        // does, whichever of the second's products it keeps exact
        let differ = |a: f32, b: f32, c: f32, s: f32| {
            usize::from(if second {
                let split = bf(a * s + b * c);
                bf(a.mul_add(s, b * c)) != split && bf(b.mul_add(c, a * s)) != split
            } else {
                bf(a.mul_add(c, -(b * s))) != bf(a * c - b * s)
            })
        };
        let what = |at: &str| format!("rotation of {at}, second value {second}");

        // the load: only this value of each rotated pair meets a key
        let mut q = vec![0f32; rows * h * d];
        let (mut c, mut s, mut n) = (vec![], vec![], 0);
        for l in 0..rows {
            for j in 0..32 {
                let [a, b, cs] = [0; 3].map(|_| r.f32() + 1.5f32.copysign(r.f32()));
                let (a, b) = (bf(a * 2f32.powi(26)), bf(b * 2f32.powi(26)));
                let [x, y, z] = [a, b, cs].map(f64::from);
                let sn = if second { -y * z / x } else { x * z / y } as f32;
                for i in 0..h {
                    let at = (l * h + i) * d + d - 64 + 2 * j;
                    q[at] = a / 2f32.powi(i as i32 % 4);
                    q[at + 1] = b / 2f32.powi(i as i32 % 4);
                }
                n += differ(a, b, cs, sn);
                c.push(cs);
                s.push(sn);
            }
        }
        assert!(n > 100, "{}: {n} pairs tell the modes apart", what("q"));
        let mut call = call(&k, &noise, array(&q), 0, 0, 0, 9);
        let other = usize::from(!second);
        let kv: Vec<f32> = r
            .f32s(rows * d, 2.0)
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                if i % d >= d - 64 && i % 2 == other {
                    0.0
                } else {
                    v
                }
            })
            .collect();
        let kv = Array::from_slice(&kv, &[1, rows as i32, HEAD_DIM]);
        call.x[1] = table(&c);
        call.x[2] = table(&s);
        call.x[3] = k
            .pack(&ops::astype(&kv, Dtype::BF16).unwrap(), Pack::Window)
            .unwrap();
        call.check(&k, &stock, &what("q"));

        // the store: a q without rotated values gives the same output whatever the tables are
        let q: Vec<f32> = r
            .f32s(rows * h * d, 2.0)
            .into_iter()
            .enumerate()
            .map(|(i, v)| if i % d >= d - 64 { 0.0 } else { v })
            .collect();
        call.x[0] = array(&q);
        call.x[3] = k
            .pack(
                &noise.plain(&[1, rows as i32, HEAD_DIM], HEAD_DIM, 1, 8),
                Pack::Window,
            )
            .unwrap();
        let out = bits(&call.stock(&k, &stock).0); // [1, H, L, D]
        let (mut c, mut s, mut n) = (vec![], vec![], 0);
        for l in 0..rows {
            for j in 0..32 {
                let at = ((l + j / 16) % h * rows + l) * d + d - 64 + 2 * j;
                let [a, b] = [out[at], out[at + 1]].map(|v| half::bf16::from_bits(v).to_f32());
                // between the bf16 value on fp8's tie and the next one: the first of some angles that lands so near
                // the middle that the modes round it apart. The inverse rotation takes −sin.
                let size = f64::from(if second { b } else { a }).abs().max(1e-3);
                let tie = 1.06640625 * 2f64.powi(size.log2().floor() as i32);
                let mut angle = || {
                    let cs = r.f32();
                    let (a, b, c) = (f64::from(a), f64::from(b), f64::from(cs));
                    let sn = if second {
                        (b * c - tie) / a
                    } else {
                        (tie - a * c) / b
                    };
                    (cs, if sn.is_finite() { sn as f32 } else { 0.0 })
                };
                let (cs, sn) = (0..1000)
                    .map(|_| angle())
                    .find(|&(cs, sn)| differ(a, b, cs, -sn) == 1)
                    .unwrap_or((1.0, 0.0));
                n += differ(a, b, cs, -sn);
                c.push(cs);
                s.push(sn);
            }
        }
        assert!(
            n > 100,
            "{}: {n} pairs tell the modes apart",
            what("the output")
        );
        call.x[1] = table(&c);
        call.x[2] = table(&s);
        call.check(&k, &stock, &what("the output"));
    }
}
