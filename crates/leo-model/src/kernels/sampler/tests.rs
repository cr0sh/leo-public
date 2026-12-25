//! The helpers of `sampler.metal` that combine per-chunk partials in a simdgroup's registers, against the plain loops they
//! stand for.

use leo_mlx::eval;
use rand_chacha::ChaCha20Rng;
use rand_core::{Rng, SeedableRng};

use super::*;

/// Rows of partials per vocabulary size.
const ROWS: usize = 64;
/// Entries behind a row's last partial that no helper may take: a full round of lanes.
const TAIL: usize = 32;
const LANES: usize = 32;
const US: usize = 5;

/// One vocabulary size's random partials, every row followed by a tail of entries that would change each result.
struct Partials {
    chunks: usize,
    segs: usize,
    part1: Vec<f32>,
    esum: Vec<f32>,
    lev: Vec<f32>,
    cnt: Vec<u32>,
    segsum: Vec<f32>,
    seglast: Vec<i32>,
    /// The threshold whose entries the offsets count.
    js: Vec<i32>,
    u: Vec<f32>,
}

impl Partials {
    fn new(v: usize) -> Self {
        let chunks = v.div_ceil(CHUNK as usize);
        let segs = chunks * CSG as usize;
        let mut rng = ChaCha20Rng::seed_from_u64(0x5a3b + v as u64);
        let mut unit = move || (rng.next_u64() >> 40) as f32 / (1u32 << 24) as f32;
        let mut out = Self {
            chunks,
            segs,
            part1: vec![],
            esum: vec![],
            lev: vec![],
            cnt: vec![],
            segsum: vec![],
            seglast: vec![],
            js: vec![],
            u: vec![],
        };
        for row in 0..ROWS {
            for c in 0..chunks + TAIL {
                let inside = c < chunks;
                // a quarter of the rows have negative maxima only, a quarter a non-finite entry in one chunk: over the
                // rows in both of 2 chunks, and in 32 and 33 of 34, which a second round of lanes holds
                let max = unit() * 30.0 - if row % 4 == 0 { 40.0 } else { 15.0 };
                let bad = row % 4 == 1 && c == (33 + 15 * (row / 4)) % chunks;
                out.part1.extend(match inside {
                    true => [max, f32::from(u8::from(bad))],
                    false => [1e6, 1.0],
                });
                out.esum.push((-20.0 * unit()).exp2());
                for _ in 0..NS {
                    out.lev.push((-20.0 * unit()).exp2());
                    out.cnt.push(1 + (unit() * 4096.0) as u32);
                }
            }
            for s in 0..segs + TAIL {
                let inside = s < segs;
                let sum = (-20.0 * unit()).exp2();
                // a third of the segments are empty, and every one of an eighth of the rows
                let empty = inside && (unit() < 1.0 / 3.0 || row % 8 == 7);
                out.segsum.push(if empty { 0.0 } else { sum });
                let last = (s * 512) as i32 + (unit() * 512.0) as i32;
                out.seglast.push(if empty { -1 } else { last });
            }
            out.js.push((unit() * 16.0) as i32);
            out.u
                .extend([0.0, (-24f32).exp2(), 0.5, 1.0 - (-24f32).exp2(), unit()]);
        }
        out
    }

    /// Row `r` of a list of `n` partials of `width` values each.
    fn row<T>(list: &[T], r: usize, n: usize, width: usize) -> &[T] {
        &list[r * (n + TAIL) * width..][..n * width]
    }

    /// (max, flag, Σe, the levels' masses), then (their counts, the entries before every chunk), by plain loops in
    /// index order.
    fn chunk_loops(&self) -> (Vec<u32>, Vec<u32>) {
        let (mut floats, mut counts) = (vec![], vec![]);
        for r in 0..ROWS {
            let part1 = Self::row(&self.part1, r, self.chunks, 2);
            let (mut max, mut bad, mut sum) = (f32::NEG_INFINITY, 0f32, 0f32);
            for p in part1.chunks(2) {
                max = max.max(p[0]);
                bad = bad.max(p[1]);
            }
            for e in Self::row(&self.esum, r, self.chunks, 1) {
                sum += e;
            }
            let (mut mass, mut count) = ([0f32; NS as usize], [0u32; NS as usize]);
            let lev = Self::row(&self.lev, r, self.chunks, NS as usize);
            let cnt = Self::row(&self.cnt, r, self.chunks, NS as usize);
            for (l, n) in lev.chunks(NS as usize).zip(cnt.chunks(NS as usize)) {
                for j in 0..NS as usize {
                    mass[j] += l[j];
                    count[j] += n[j];
                }
            }
            floats.extend([max, bad, sum].iter().chain(&mass).map(|v| v.to_bits()));
            counts.extend(count);
            let js = self.js[r] as usize;
            let mut before = 0u32;
            for n in cnt.chunks(NS as usize) {
                counts.push(before);
                before = before.wrapping_add(n[js]);
                before = before.wrapping_sub(if js == 0 { 0 } else { n[js - 1] });
            }
        }
        (floats, counts)
    }

    /// Per row and uniform: (total, r, the segment that holds the draw, the sum before it, the last positive index).
    fn segment_loops(&self) -> Vec<[u32; 5]> {
        let mut out = vec![];
        for r in 0..ROWS {
            let sums = Self::row(&self.segsum, r, self.segs, 1);
            let last = Self::row(&self.seglast, r, self.segs, 1);
            let last = *last.iter().max().unwrap();
            for u in &self.u[r * US..][..US] {
                let mut total = 0f32;
                for s in sums {
                    total += s;
                }
                let at = u * total;
                let (mut seg, mut base, mut before) = (self.segs, 0f32, 0f32);
                for (s, sum) in sums.iter().enumerate() {
                    let next = before + sum;
                    if next > at {
                        (seg, base) = (s, before);
                        break;
                    }
                    before = next;
                }
                let bits = [
                    total.to_bits(),
                    at.to_bits(),
                    seg as u32,
                    base.to_bits(),
                    last as u32,
                ];
                out.push(bits);
            }
        }
        out
    }
}

/// The helpers' results, all as bits, by threadgroups of NSG simdgroups; every lane writes where it finds the draw.
const BODY: &str = "
    uint lid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    size_t row = threadgroup_position_in_grid.y;
    constexpr int G = Geo<V>::G;
    constexpr int NSEGS = Geo<V>::NSEGS;
    size_t chunks = row * (G + TAIL);
    float2 mb = row_max<V>(part1 + chunks * 2, lane);
    float all = fold(column<G, float>(esum + chunks, 1, 0.0f, lane));
    threadgroup float sf[NS];
    threadgroup uint sc[NS];
    float acc[NS];
    uint cn[NS];
    level_totals(level_columns<V, NSG>(lev + chunks * NS, cnt + chunks * NS, lane, sg), acc, cn, sf, sc, lane, sg);
    device uint* f = floats + row * (3 + NS);
    device uint* n = counts + row * (NS + G);
    if (lid == 0) {
      f[0] = as_type<uint>(mb.x);
      f[1] = as_type<uint>(mb.y);
      f[2] = as_type<uint>(all);
    }
    if (lid < uint(NS)) {
      f[3 + lid] = as_type<uint>(acc[lid]);
      n[lid] = cn[lid];
    }
    for (int c = 0; c < G; c++) {
      uint before = entries_before(cnt + chunks * NS, js[row], c, lane);
      if (lid == 0) {
        n[NS + c] = before;
      }
    }
    if (sg == 0) {
      size_t segs = row * (NSEGS + TAIL);
      for (int k = 0; k < US; k++) {
        Place at = find_segment<V>(segsum + segs, seglast + segs, u[row * US + k], lane);
        device uint* p = places + ((row * US + k) * 32 + lane) * 5;
        p[0] = as_type<uint>(at.total);
        p[1] = as_type<uint>(at.r);
        p[2] = uint(at.seg);
        p[3] = as_type<uint>(at.base);
        p[4] = uint(at.last);
      }
    }
";

/// Every helper on [`Partials`] of 1, 2, 32 and 34 chunks, in threadgroups of 8 (level and compact kernels) and 32
/// simdgroups (the cut), bit for bit. The masses are far apart, so another order of additions gives other bits.
#[test]
fn partial_folds_match_loops() {
    let _g = leo_mlx::test::gpu_lock();
    let inputs = [
        "part1", "esum", "lev", "cnt", "segsum", "seglast", "js", "u",
    ];
    let header = format!(
        "{HEADER}\nconstant constexpr int TAIL = {TAIL};\nconstant constexpr int US = {US};\n"
    );
    let outputs = ["floats", "counts", "places"];
    let k = MetalKernel::new(
        "leo_sample_partials",
        &inputs,
        &outputs,
        BODY,
        &header,
        true,
        false,
    )
    .unwrap();
    for v in [1000, 4097, 129_280, 135_169] {
        let p = Partials::new(v);
        let (floats, counts) = p.chunk_loops();
        let places = p.segment_loops();
        let f = |x: &[f32]| Array::from_slice(x, &[x.len() as i32]);
        let i = |x: &[i32]| Array::from_slice(x, &[x.len() as i32]);
        let lists = [
            f(&p.part1),
            f(&p.esum),
            f(&p.lev),
            Array::from_slice(&p.cnt, &[p.cnt.len() as i32]),
            f(&p.segsum),
            i(&p.seglast),
            i(&p.js),
            f(&p.u),
        ];
        for groups in [CSG, FTG as i32 / 32] {
            let threads = groups as u32 * 32;
            let sizes = [floats.len(), counts.len(), places.len() * LANES * 5].map(|n| [n as i32]);
            let out = k.call(&KernelCall {
                inputs: &lists.iter().collect::<Vec<_>>(),
                template: &[("V", TArg::Int(v as i32)), ("NSG", TArg::Int(groups))],
                grid: [threads, ROWS as u32, 1],
                threadgroup: [threads, 1, 1],
                out_shapes: &sizes.each_ref().map(|s| &s[..]),
                out_dtypes: &[Dtype::U32; 3],
                init_value: None,
            });
            let out = out.unwrap();
            eval(&out.iter().collect::<Vec<_>>()).unwrap();
            let [got_floats, got_counts, got_places] =
                [0, 1, 2].map(|i| out[i].to_vec::<u32>().unwrap());
            let what = format!("V {v}, {groups} simdgroups");
            assert_eq!(got_floats, floats, "{what}: max, flag, sum, masses by row");
            assert_eq!(
                got_counts, counts,
                "{what}: counts, entries before each chunk by row"
            );
            for (at, got) in got_places.as_chunks::<5>().0.iter().enumerate() {
                let (draw, lane) = (at / LANES, at % LANES);
                let place = format!("{what}, row {}, u {}, lane {lane}", draw / US, draw % US);
                assert_eq!(*got, places[draw], "{place}: total, r, segment, base, last");
            }
        }
    }
}
