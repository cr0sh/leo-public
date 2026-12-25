//! The fused GPU sampler: Leo's own Metal kernels (`kernels/leo/sampler.metal`, outside the census) behind
//! `dspark::sample`'s `probs_rows`, `pick_token`, `pick_token_rows` and `spec_accept`, the draft's picks and the verify's
//! sampled heads.
//!
//! - [`sample_rows`]: per row of logits f32 [R, V] (biases applied): the max, e = exp((x − max) / T), Σe, the top-p
//!   nucleus by selection (no sort of the row), p = e / Σ kept e, and optionally the draw at u.
//! - `draw_rows` (tests only): the draw alone over weights f32 [R, V] ≥ 0, the reference of the draws in the other two.
//! - [`accept_rows`]: the accept rule of a verify's sampled streams and each one's next token, drawn from the residual
//!   `max(0, p_m − q_m)` or from p_m, without writing those weights.
//!
//! A row is split into chunks of 4096 entries, one threadgroup each, so a single row runs on many GPU cores (the
//! draft rows and plain decode sample one row at a time). Each kernel writes per-chunk partials that the next
//! combines in chunk order, every simdgroup the same way and in its registers; no float atomics. So the outputs are a
//! function of the row alone: the same on both ranks, the same alone or in a batch. The temperature and top_p are a kernel
//! input (no compile per request); V is a template constant. Dispatches per call: 4 with top_p = 1 (max, sum,
//! write, draw), 8 with top_p < 1 (+ two selection levels, compact, cut), 2 for `accept_rows`, at any number of rows or
//! streams.

use std::sync::{Mutex, OnceLock};

use anyhow::{Result, anyhow, ensure};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, TArg};

const HEADER: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../kernels/leo/sampler.metal"
));

/// `sampler.metal`'s constants: entries per chunk, threads of a chunk threadgroup (one segment per simdgroup),
/// thresholds per selection level, entries the cut sorts, threads of the cut threadgroup.
const CHUNK: i32 = 4096;
const CTG: u32 = 256;
const CSG: i32 = 8;
const NS: i32 = 16;
const CAP: i32 = 2048;
const FTG: u32 = 1024;

/// The bodies' common start: the thread's place, the row-relative inputs of size G (chunks) per row.
const PREAMBLE: &str = "
    uint lid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int c = int(threadgroup_position_in_grid.y);
    size_t row = threadgroup_position_in_grid.z;
    constexpr int G = Geo<V>::G;
";

/// The kernels, by name: (inputs, outputs, body after the preamble).
const KERNELS: &[(&str, &[&str], &[&str], &str)] = &[
    (
        "leo_sample_max",
        &["x"],
        &["part1"],
        "threadgroup float sh[CSG];
         k_max<V>(x + row * V, part1 + row * G * 2, c, sh, lane, sg);",
    ),
    (
        "leo_sample_sum",
        &["x", "params", "part1"],
        &["esum", "lev0", "cnt0"],
        "threadgroup float sh[CSG];
         threadgroup float sh_lf[CSG * NS];
         threadgroup uint sh_lc[CSG * NS];
         k_sum<V>(x + row * V, params + row * 2, part1 + row * G * 2, esum + row * G, lev0 + row * G * NS,
                  cnt0 + row * G * NS, c, sh, sh_lf, sh_lc, lid, lane, sg);",
    ),
    (
        "leo_sample_level1",
        &["x", "params", "part1", "esum", "lev0", "cnt0"],
        &["lev1", "cnt1"],
        "threadgroup float sh_lf[CSG * NS];
         threadgroup uint sh_lc[CSG * NS];
         k_level<V>(x + row * V, params + row * 2, part1 + row * G * 2, esum + row * G, lev0 + row * G * NS,
                    cnt0 + row * G * NS, lev0 + row * G * NS, cnt0 + row * G * NS, 1,
                    lev1 + (row * G + c) * NS, cnt1 + (row * G + c) * NS, c, sh_lf, sh_lc, lid, lane, sg);",
    ),
    (
        "leo_sample_level2",
        &["x", "params", "part1", "esum", "lev0", "cnt0", "lev1", "cnt1"],
        &["lev2", "cnt2"],
        "threadgroup float sh_lf[CSG * NS];
         threadgroup uint sh_lc[CSG * NS];
         k_level<V>(x + row * V, params + row * 2, part1 + row * G * 2, esum + row * G, lev0 + row * G * NS,
                    cnt0 + row * G * NS, lev1 + row * G * NS, cnt1 + row * G * NS, 2,
                    lev2 + (row * G + c) * NS, cnt2 + (row * G + c) * NS, c, sh_lf, sh_lc, lid, lane, sg);",
    ),
    (
        "leo_sample_compact",
        &["x", "params", "part1", "esum", "lev0", "cnt0", "lev1", "cnt1", "lev2", "cnt2"],
        &["cand"],
        "threadgroup atomic_uint sh_n[1];
         threadgroup float sh_lf[NS];
         threadgroup uint sh_lc[NS];
         k_compact<V>(x + row * V, params + row * 2, part1 + row * G * 2, esum + row * G, lev0 + row * G * NS,
                      cnt0 + row * G * NS, lev1 + row * G * NS, cnt1 + row * G * NS, lev2 + row * G * NS,
                      cnt2 + row * G * NS, cand + row * CAP * 2, c, sh_n, sh_lf, sh_lc, lid, lane, sg);",
    ),
    (
        "leo_sample_cut",
        &["x", "params", "part1", "esum", "lev0", "cnt0", "lev1", "cnt1", "lev2", "cnt2", "cand"],
        &["cut"],
        "threadgroup float sh_f[FSG];
         threadgroup int sh_i[FSG];
         threadgroup float sh_lf[FSG * NS];
         threadgroup uint sh_lc[FSG * NS];
         threadgroup ulong sh_sort[CAP];
         threadgroup atomic_uint sh_n[1];
         CutShared sh{sh_f, sh_i, sh_lf, sh_lc, sh_sort, sh_n};
         k_cut<V>(x + row * V, params + row * 2, part1 + row * G * 2, esum + row * G, lev0 + row * G * NS,
                  cnt0 + row * G * NS, lev1 + row * G * NS, cnt1 + row * G * NS, lev2 + row * G * NS,
                  cnt2 + row * G * NS, cand + row * CAP * 2, cut + row * 4, sh, lid, lane, sg);",
    ),
    (
        "leo_sample_write_p",
        &["x", "params", "part1", "esum", "cut"],
        &["p", "finite", "segsum", "seglast"],
        "bool ok = k_write<V, true>(x + row * V, params + row * 2, part1 + row * G * 2, esum + row * G, cut + row * 4,
                                    p + row * V, segsum + row * G * CSG, seglast + row * G * CSG, c, lane, sg);
         if (c == 0 && lid == 0) {
           finite[row] = ok;
         }",
    ),
    (
        "leo_sample_write",
        &["x", "params", "part1", "esum", "cut"],
        &["segsum", "seglast"],
        "k_write<V, false>(x + row * V, params + row * 2, part1 + row * G * 2, esum + row * G, cut + row * 4,
                           (device float*)nullptr, segsum + row * G * CSG, seglast + row * G * CSG, c, lane, sg);",
    ),
    (
        "leo_sample_draw",
        &["x", "params", "part1", "esum", "cut", "segsum", "seglast", "u"],
        &["tok"],
        "int t = k_draw<V>(x + row * V, params + row * 2, part1 + row * G * 2, esum + row * G, cut + row * 4,
                           segsum + row * G * CSG, seglast + row * G * CSG, u[row], lane);
         if (lane == 0) {
           tok[row] = t;
         }",
    ),
    (
        "leo_sample_wsum",
        &["w"],
        &["segsum", "seglast"],
        "Row<V, decltype(w + row * V)> rw{w + row * V};
         int seg = c * CSG + int(sg);
         int last;
         float2 s = segment_sum<V, false>(rw, (device float*)nullptr, seg, lane, last);
         if (lane == 0) {
           segsum[row * G * CSG + seg] = s.x;
           seglast[row * G * CSG + seg] = last;
         }",
    ),
    (
        "leo_sample_wdraw",
        &["w", "segsum", "seglast", "u"],
        &["tok"],
        "Row<V, decltype(w + row * V)> rw{w + row * V};
         int t = draw_at<V>(rw, find_segment<V>(segsum + row * G * CSG, seglast + row * G * CSG, u[row], lane), lane);
         if (lane == 0) {
           tok[row] = t;
         }",
    ),
    (
        "leo_sample_asum",
        &["p", "q", "x", "a", "streams"],
        &["segsum", "seglast"],
        "size_t d = streams[2 * row];
         k_accept_sum<V>(p + (d + row) * V, q + d * V, x + d, a + d, streams[2 * row + 1],
                         segsum + row * 2 * G * CSG, seglast + row * 2 * G * CSG, c * CSG + int(sg), lane);",
    ),
    (
        "leo_sample_adraw",
        &["p", "q", "x", "a", "streams", "finite", "segsum", "seglast", "u"],
        &["packets", "targets", "accepted", "anchors"],
        "size_t d = streams[2 * row];
         k_accept_draw<V>(p + (d + row) * V, q + d * V, x + d, a + d, streams[2 * row + 1], finite + d + row,
                          segsum + row * 2 * G * CSG, seglast + row * 2 * G * CSG, u[row], packets + 2 * d + 3 * row,
                          targets + d + row, accepted[row], anchors[row], lane);",
    ),
];

struct Kernels(Vec<MetalKernel>);

impl Kernels {
    fn new() -> Result<Self> {
        KERNELS
            .iter()
            .map(|(name, inputs, outputs, body)| {
                MetalKernel::new(
                    name,
                    inputs,
                    outputs,
                    &format!("{PREAMBLE}{body}"),
                    HEADER,
                    true,
                    false,
                )
            })
            .collect::<Result<Vec<_>>>()
            .map(Self)
    }

    fn get(&self, name: &str) -> Result<&MetalKernel> {
        self.0
            .iter()
            .find(|k| k.name() == name)
            .ok_or_else(|| anyhow!("no sampler kernel {name}"))
    }
}

fn with_kernels<T>(f: impl FnOnce(&Kernels) -> Result<T>) -> Result<T> {
    static K: OnceLock<Mutex<Kernels>> = OnceLock::new();
    if K.get().is_none() {
        let _ = K.set(Mutex::new(Kernels::new()?));
    }
    let k = K
        .get()
        .ok_or_else(|| anyhow!("sampler kernels"))?
        .lock()
        .map_err(|_| anyhow!("sampler kernels poisoned"))?;
    f(&k)
}

/// [R, V] of a f32 [R, V] array.
fn dims(a: &Array, what: &str) -> Result<(i32, i32)> {
    let s = a.shape();
    ensure!(
        a.dtype() == Dtype::F32 && s.len() == 2 && s[0] >= 1 && s[1] >= 1,
        "{what}: {:?} {s:?}, expected f32 [R, V]",
        a.dtype()
    );
    Ok((s[0], s[1]))
}

fn check_u(u: &Array, r: i32) -> Result<()> {
    ensure!(
        u.dtype() == Dtype::F32 && u.shape() == [r],
        "sampler uniforms {:?} {:?}, expected f32 [{r}]",
        u.dtype(),
        u.shape()
    );
    Ok(())
}

/// One row's launch geometry: V, chunks, rows.
#[derive(Clone, Copy)]
struct Geo {
    v: i32,
    g: i32,
    r: i32,
}

impl Geo {
    fn new(r: i32, v: i32) -> Self {
        Self {
            v,
            g: (v + CHUNK - 1) / CHUNK,
            r,
        }
    }

    /// Runs kernel `name`: one threadgroup per chunk and row (`per_chunk`), else `threads` per row.
    fn run(
        self,
        k: &Kernels,
        name: &str,
        inputs: &[&Array],
        per_chunk: bool,
        threads: u32,
        outs: &[(&[i32], Dtype)],
    ) -> Result<Vec<Array>> {
        let (shapes, dtypes): (Vec<&[i32]>, Vec<Dtype>) = outs.iter().copied().unzip();
        let tg = if per_chunk { CTG } else { threads };
        let g = if per_chunk { self.g } else { 1 };
        k.get(name)?.call(&KernelCall {
            inputs,
            template: &[("V", TArg::Int(self.v))],
            grid: [tg, u32::try_from(g)?, u32::try_from(self.r)?],
            threadgroup: [tg, 1, 1],
            out_shapes: &shapes,
            out_dtypes: &dtypes,
            init_value: None,
        })
    }
}

/// [`sample_rows_params`] with one temperature and top_p broadcast to every row.
pub(crate) fn sample_rows(
    rows: &Array,
    temperature: f32,
    top_p: f32,
    u: Option<&Array>,
    want_probs: bool,
) -> Result<(Option<Array>, Option<Array>)> {
    let (r, _) = dims(rows, "sample_rows")?;
    let params: Vec<f32> = (0..r).flat_map(|_| [temperature, top_p]).collect();
    sample_rows_params(rows, &params, u, want_probs)
}

/// Per row of `rows` f32 [R, V], with `parameters` holding (T, top_p) pairs (finite T > 0, top_p in (0, 1],
/// checked by the caller): p f32 [R, V] when `want_probs`, and token i32 [R] drawn at `u` f32 [R] when given,
/// lazy. A row with a non-finite entry gets p = NaN and token 0.
pub(crate) fn sample_rows_params(
    rows: &Array,
    parameters: &[f32],
    u: Option<&Array>,
    want_probs: bool,
) -> Result<(Option<Array>, Option<Array>)> {
    let (written, token) = run_rows(rows, parameters, u, want_probs)?;
    Ok((written.map(|(p, _)| p), token))
}

/// [`sample_rows_params`]'s p f32 [R, V] with each row's finite flag i32 [R]: 1 iff all its logits are finite.
pub(crate) fn probs_rows(rows: &Array, parameters: &[f32]) -> Result<(Array, Array)> {
    run_rows(rows, parameters, None, true)?
        .0
        .ok_or_else(|| anyhow!("probs_rows: no output"))
}

/// What the write kernel gives when p is wanted: (p f32 [R, V], the rows' finite flags i32 [R]).
type Written = (Array, Array);

/// The kernels of [`sample_rows_params`] and [`probs_rows`].
fn run_rows(
    rows: &Array,
    parameters: &[f32],
    u: Option<&Array>,
    want_probs: bool,
) -> Result<(Option<Written>, Option<Array>)> {
    let (r, v) = dims(rows, "sample_rows")?;
    ensure!(
        parameters.len() == r as usize * 2,
        "sample_rows: parameter count"
    );
    ensure!(
        want_probs || u.is_some(),
        "sample_rows: neither probs nor a token"
    );
    if let Some(u) = u {
        check_u(u, r)?;
    }
    let geo = Geo::new(r, v);
    let g = geo.g;
    let params = Array::from_slice(parameters, &[r, 2]);
    with_kernels(|k| {
        let part1 = geo
            .run(
                k,
                "leo_sample_max",
                &[rows],
                true,
                0,
                &[(&[r, g, 2], Dtype::F32)],
            )?
            .remove(0);
        let sum = geo.run(
            k,
            "leo_sample_sum",
            &[rows, &params, &part1],
            true,
            0,
            &[
                (&[r, g], Dtype::F32),
                (&[r, g, NS], Dtype::F32),
                (&[r, g, NS], Dtype::U32),
            ],
        )?;
        let (esum, lev0, cnt0) = (&sum[0], &sum[1], &sum[2]);
        let cut = if parameters.as_chunks::<2>().0.iter().any(|p| p[1] < 1.0) {
            let levels = |name: &str, inputs: &[&Array]| {
                geo.run(
                    k,
                    name,
                    inputs,
                    true,
                    0,
                    &[(&[r, g, NS], Dtype::F32), (&[r, g, NS], Dtype::U32)],
                )
            };
            let l1 = levels(
                "leo_sample_level1",
                &[rows, &params, &part1, esum, lev0, cnt0],
            )?;
            let l2 = levels(
                "leo_sample_level2",
                &[rows, &params, &part1, esum, lev0, cnt0, &l1[0], &l1[1]],
            )?;
            let all = [
                rows, &params, &part1, esum, lev0, cnt0, &l1[0], &l1[1], &l2[0], &l2[1],
            ];
            let cand = geo
                .run(
                    k,
                    "leo_sample_compact",
                    &all,
                    true,
                    0,
                    &[(&[r, CAP, 2], Dtype::U32)],
                )?
                .remove(0);
            let mut with_cand = all.to_vec();
            with_cand.push(&cand);
            geo.run(
                k,
                "leo_sample_cut",
                &with_cand,
                false,
                FTG,
                &[(&[r, 4], Dtype::U32)],
            )?
            .remove(0)
        } else {
            Array::from_slice(&vec![0u32; 4 * r as usize], &[r, 4])
        };
        let nsegs = g * CSG;
        let write_in = [rows, &params, &part1, esum, &cut];
        let segs: [(&[i32], Dtype); 2] = [(&[r, nsegs], Dtype::F32), (&[r, nsegs], Dtype::I32)];
        let (p, segsum, seglast) = if want_probs {
            let mut out = geo.run(
                k,
                "leo_sample_write_p",
                &write_in,
                true,
                0,
                &[(&[r, v], Dtype::F32), (&[r], Dtype::I32), segs[0], segs[1]],
            )?;
            let seglast = out.pop();
            let segsum = out.pop();
            let finite = out.pop();
            (out.pop().zip(finite), segsum, seglast)
        } else {
            let mut out = geo.run(k, "leo_sample_write", &write_in, true, 0, &segs)?;
            let seglast = out.pop();
            (None, out.pop(), seglast)
        };
        let (segsum, seglast) = segsum
            .zip(seglast)
            .ok_or_else(|| anyhow!("sample_rows: no segment sums"))?;
        let tok = match u {
            Some(u) => Some(
                geo.run(
                    k,
                    "leo_sample_draw",
                    &[rows, &params, &part1, esum, &cut, &segsum, &seglast, u],
                    false,
                    32,
                    &[(&[r], Dtype::I32)],
                )?
                .remove(0),
            ),
            None => None,
        };
        Ok((p, tok))
    })
}

/// Draws per row of weights `w` f32 [R, V] (≥ 0) at `u` f32 [R]: i32 [R], lazy (`sample::draw`'s rule).
pub(crate) fn draw_rows(w: &Array, u: &Array) -> Result<Array> {
    let (r, v) = dims(w, "draw_rows")?;
    check_u(u, r)?;
    let geo = Geo::new(r, v);
    let nsegs = geo.g * CSG;
    with_kernels(|k| {
        let segs = geo.run(
            k,
            "leo_sample_wsum",
            &[w],
            true,
            0,
            &[(&[r, nsegs], Dtype::F32), (&[r, nsegs], Dtype::I32)],
        )?;
        Ok(geo
            .run(
                k,
                "leo_sample_wdraw",
                &[w, &segs[0], &segs[1], u],
                false,
                32,
                &[(&[r], Dtype::I32)],
            )?
            .remove(0))
    })
}

/// The D drafts of an [`accept_rows`] call, stream after stream.
pub(crate) struct Drafts {
    /// f32 [D, V]: the distributions they were drawn from.
    pub q: Array,
    /// i32 or u32 [D].
    pub tokens: Array,
    /// f32 [D]: their accept uniforms.
    pub accept: Array,
}

/// The outputs of an [`accept_rows`] call of B streams with D drafts and N = D + B rows, stream after stream.
pub(crate) struct Accepted {
    /// i32 [2D + 3B]: each stream's packet, 2K + 3 entries.
    pub packets: Array,
    /// i32 [N]: the packets' targets.
    pub targets: Array,
    /// i32 [B]: each stream's m.
    pub accepted: Array,
    /// u32 [B]: each stream's drawn token.
    pub anchors: Array,
}

/// `sample::spec_accept`'s rule for B streams at once, stream b with `ks[b]` >= 0 drafts: the target's p f32 [N, V] and
/// its rows' `finite` flags i32 [N] (stream b's K + 1 rows after those before it), the `drafts` (None when D = 0) and
/// each stream's draw uniform `u` f32 [B]. A stream's outputs depend on its own inputs only. Lazy.
pub(crate) fn accept_rows(
    p: &Array,
    finite: &Array,
    drafts: Option<&Drafts>,
    u: &Array,
    ks: &[i32],
) -> Result<Accepted> {
    let (n, v) = dims(p, "accept_rows")?;
    let b = i32::try_from(ks.len())?;
    let mut streams = Vec::with_capacity(2 * ks.len());
    let mut d = 0;
    for &k in ks {
        ensure!(k >= 0, "accept_rows: a stream of {k} drafts");
        streams.extend([d, k]);
        d += k;
    }
    ensure!(
        b >= 1 && n == d + b && finite.dtype() == Dtype::I32 && finite.shape() == [n],
        "accept_rows: p of {n} rows and finite {:?} {:?} for {b} streams of {d} drafts",
        finite.dtype(),
        finite.shape()
    );
    check_u(u, b)?;
    let (q, x, a) = match drafts {
        Some(Drafts { q, tokens, accept }) => {
            ensure!(
                d >= 1 && dims(q, "accept_rows: q")? == (d, v),
                "accept_rows: q {:?} for {d} drafts over {v}",
                q.shape()
            );
            ensure!(
                matches!(tokens.dtype(), Dtype::I32 | Dtype::U32) && tokens.shape() == [d],
                "accept_rows: drafts {:?} {:?}, expected i32 or u32 [{d}]",
                tokens.dtype(),
                tokens.shape()
            );
            check_u(accept, d)?;
            (q, tokens, accept)
        }
        // no stream reads these: any bound buffers do
        None => {
            ensure!(d == 0, "accept_rows: {d} drafts not given");
            (p, finite, u)
        }
    };
    let streams = Array::from_slice(&streams, &[b, 2]);
    let geo = Geo::new(b, v);
    let nsegs = geo.g * CSG;
    with_kernels(|kernels| {
        let segs = geo.run(
            kernels,
            "leo_sample_asum",
            &[p, q, x, a, &streams],
            true,
            0,
            &[(&[b, 2, nsegs], Dtype::F32), (&[b, 2, nsegs], Dtype::I32)],
        )?;
        let out = geo.run(
            kernels,
            "leo_sample_adraw",
            &[p, q, x, a, &streams, finite, &segs[0], &segs[1], u],
            false,
            32,
            &[
                (&[2 * d + 3 * b], Dtype::I32),
                (&[n], Dtype::I32),
                (&[b], Dtype::I32),
                (&[b], Dtype::U32),
            ],
        )?;
        let [packets, targets, accepted, anchors] =
            <[Array; 4]>::try_from(out).map_err(|o| anyhow!("accept_rows: {} outputs", o.len()))?;
        Ok(Accepted {
            packets,
            targets,
            accepted,
            anchors,
        })
    })
}

#[cfg(test)]
mod tests;
