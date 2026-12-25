//! No prefill builds a Metal pipeline once the load step ([`crate::served`]) has run, whatever its length, what is cached
//! before it, or what else runs in the pass. A pipeline built at its first use costs some 30 ms before the first token,
//! which decoding streams wait for too. Each test prints a line per pipeline that is not built ahead: `NEW`, the
//! prefill, MLX's name for the pipeline, the primitive and its encode milliseconds.

use leo_mlx::Array;
use leo_mlx::test::gpu_lock;
use leo_tp::{Collective, Identity, WindowCtx};

use crate::blocks::{HIT_ORIGIN_MIN, PREFIX_BLOCK, PREFIX_UNIT};
use crate::dspark::tests::pipelines::Recorder;
use crate::fixtures::server_picks;
use crate::served;
use crate::test_models::{BiasVl, plain_rank, with_bias_vl};
use crate::{Cache, Model, PrefillPart, RowSpan};

/// One of two ranks whose peer answers zeros: the selection and the Engram reads are split as serving splits them. The
/// tables then keep zeros as the peer's rows, so a test loads a model of its own.
struct Half(Identity);

impl Collective for Half {
    fn rank(&self) -> usize {
        self.0.rank()
    }
    fn size(&self) -> usize {
        self.0.size()
    }
    fn sum_partial(&self, x: &Array) -> anyhow::Result<Array> {
        self.0.sum_partial(x)
    }
    fn all_sum(&self, x: &Array) -> anyhow::Result<Array> {
        self.0.all_sum(x)
    }
    fn all_gather(&self, x: &Array) -> anyhow::Result<Array> {
        self.0.all_gather(x)
    }
    fn window(&self) -> WindowCtx {
        self.0.window()
    }
    fn check(&self) -> anyhow::Result<()> {
        Ok(())
    }
}

/// The prefills of a test, on one model.
struct Sweep<'a> {
    m: &'a Model,
    comm: Half,
    rec: Recorder,
    seed: u64,
}

impl<'a> Sweep<'a> {
    /// After the load step of a server without a draft.
    fn new(m: &'a Model) -> Self {
        let mut rec = Recorder::start();
        let load = || served::build(m, None, Identity::new(m.rank, m.size), &server_picks);
        println!("{:?}", rec.load(load).unwrap());
        let comm = Half(Identity::new(m.rank, m.size));
        Self {
            m,
            comm,
            rec,
            seed: 17,
        }
    }

    /// A number below `n`, the next of the test's.
    fn next(&mut self, n: usize) -> usize {
        self.seed = self
            .seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (self.seed >> 33) as usize % n
    }

    /// `n` token ids, of `of` different ones.
    fn tokens(&mut self, n: usize, of: usize) -> Vec<u32> {
        (0..n).map(|_| 100 + self.next(of) as u32).collect()
    }

    fn cache(&self, context: usize) -> Cache {
        match context {
            0 => self.m.new_cache(),
            _ => served::cache(self.m, context).unwrap(),
        }
    }

    /// `n` more tokens in `cache`, of `of` different ones.
    fn prefill(&mut self, cache: &mut Cache, n: usize, of: usize) {
        let ids = self.tokens(n, of);
        let at = crate::decode::position(cache).unwrap();
        let (m, comm) = (self.m, &self.comm);
        self.rec.call(format!("{n} rows of {of} after {at}"), || {
            // with taps and without, on and off the block grid
            if (at as usize).is_multiple_of(PREFIX_BLOCK) {
                m.prefill_capture(&ids, cache, comm, true).map(drop)
            } else {
                m.prefill(&ids, cache, comm)
            }
            .unwrap()
        });
    }

    fn after(&mut self, context: usize, n: usize) -> Cache {
        let mut cache = self.cache(context);
        self.prefill(&mut cache, n, 50_000);
        cache
    }

    /// A hit of `prefix` tokens and `n` new ones, chunked from the hit where serving does so.
    fn hit(&mut self, prefix: usize, n: usize) {
        let ids = self.tokens(prefix + n, 50_000);
        let mut cache = served::prefill::restored(self.m, prefix).unwrap();
        let origin = crate::hit_origin(prefix, ids.len(), false);
        let (m, comm) = (self.m, &self.comm);
        let what = format!("{n} rows after a hit of {prefix}, chunked from {origin:?}");
        self.rec.call(what, || {
            match origin {
                Some(o) => m.prefill_replay_hit(&ids, o, &mut cache, comm, true, true),
                None => m.prefill_replay(&ids, &mut cache, comm, true, true),
            }
            .unwrap()
        });
    }

    fn batch(&mut self, parts: &[(usize, usize)]) {
        let ids: Vec<Vec<u32>> = parts.iter().map(|p| self.tokens(p.1, 50_000)).collect();
        let mut caches: Vec<Cache> = parts.iter().map(|p| self.cache(p.0)).collect();
        let (m, comm) = (self.m, &self.comm);
        self.rec.call(format!("batch of {parts:?}"), || {
            let mut parts: Vec<PrefillPart<'_>> = ids
                .iter()
                .zip(&mut caches)
                .map(|(tokens, cache)| PrefillPart {
                    tokens,
                    cache,
                    taps: true,
                })
                .collect();
            m.prefill_batch(&mut parts, comm).unwrap()
        });
    }

    /// `n` rows after `context` cached ones, `image` (start among them, rows) of them image rows.
    fn image(&mut self, context: usize, n: usize, image: &[(usize, usize)]) {
        let ids = self.tokens(n, 50_000);
        let mut cache = self.cache(context);
        let (m, comm) = (self.m, &self.comm);
        // from the host: making them is no part of the prefill
        let spans: Vec<RowSpan> = image
            .iter()
            .map(|&(at, n)| {
                let rows = vec![half::bf16::ZERO; n * m.cfg.dim()];
                RowSpan {
                    start: context + at,
                    rows: Array::from_slice(&rows, &[n as i32, m.cfg.dim() as i32]),
                }
            })
            .collect();
        let what = format!("{n} rows after {context} with image rows {image:?}");
        self.rec.call(what, || {
            m.prefill_spans(&ids, &spans, &mut cache, comm, false, false)
                .unwrap()
        });
    }
}

/// Cold prompts of every length up to 40 rows, at the thresholds, and at random ones to 9,000 rows, each followed by a
/// short chunk on the cache it left.
#[test]
#[ignore = "check-long: cold prefills of some 160 lengths after the load"]
fn cold_prefills_build_nothing() {
    let _g = gpu_lock();
    let m = plain_rank(1);
    let mut s = Sweep::new(&m);
    let mut lengths: Vec<usize> = (1..=40).collect();
    for at in [
        64, 128, 171, 256, 342, 512, 1_024, 1_707, 2_048, 2_731, 4_096,
    ] {
        lengths.extend([at - 1, at, at + 1]);
    }
    lengths.extend([192, 320, 640, 768, 1_280, 1_536, 3_072]);
    // the last group of query rows is one row
    lengths.extend([513, 1_537, 2_561, 3_070, 3_073]);
    for tail in [
        2, 3, 4, 5, 6, 7, 8, 9, 17, 100, 1_000, 1_920, 4_095, 4_096, 4_097,
    ] {
        lengths.push(PREFIX_BLOCK + tail);
    }
    for most in [300, 1_000, 4_096, 9_000] {
        for _ in 0..12 {
            lengths.push(1 + s.next(most));
        }
    }
    for n in lengths {
        let mut cache = s.after(0, n);
        let more = 1 + s.next(40);
        s.prefill(&mut cache, more, 50_000);
    }
    // few different tokens: the Engram projects each different row once
    for n in [9, 40, 700, 4_096] {
        for of in [1, 2, 3, 4, 5, 9] {
            let mut cache = m.new_cache();
            s.prefill(&mut cache, n, of);
        }
    }
    s.rec.finish();
}

/// Prefills of 1 to 17 rows, and of a few longer ones, after contexts around each change of the selection and the
/// attention.
#[test]
#[ignore = "check-long: prefills of 22 row counts after 36 contexts after the load"]
fn later_prefills_build_nothing() {
    let _g = gpu_lock();
    let m = plain_rank(1);
    let mut s = Sweep::new(&m);
    let mut contexts: Vec<usize> = (1..=17).map(|i| 48 * i - 5).collect();
    contexts.extend([
        1, 31, 128, 1_024, 1_100, 2_047, 4_096, 5_001, 8_192, 12_288, 16_384, 20_480, 33_000,
        65_536, 131_072, 262_144, 300_000, 600_000, 1_044_480,
    ]);
    for context in contexts {
        for n in 1..=17 {
            s.after(context, n);
        }
        for most in [40, 300, 600, 2_000, 4_096] {
            let n = 17 + s.next(most);
            s.after(context, n);
        }
    }
    // the last group of query rows is one row, or nearly, among fewer than 4,096 keys
    for (context, last) in [(1_024, 513), (1_280, 513), (2_944, 350), (3_737, 263)] {
        for n in last - 2..=last + 2 {
            s.after(context, n);
        }
    }
    s.rec.finish();
}

/// Prefix hits: the replay alone and with new rows on the absolute grid, and chunked from the hit; batched prefills;
/// and image rows.
#[test]
#[ignore = "check-long: prefills after prefix hits, of several prompts and with image rows after the load"]
fn hits_batches_and_images_build_nothing() {
    let _g = gpu_lock();
    let mut m = plain_rank(1);
    {
        let mut s = Sweep::new(&m);
        for prefix in [
            128,
            256,
            1_024,
            4_096,
            4_224,
            16_384,
            20_608,
            HIT_ORIGIN_MIN,
            129_024,
        ] {
            for n in [0, 1, 5, 9, 300, 4_100] {
                s.hit(prefix, n);
            }
            let n = 1 + s.next(5_000);
            s.hit(prefix, n);
        }
        // chunked from the hit
        for prefix in [
            HIT_ORIGIN_MIN + PREFIX_UNIT,
            129_024 + 5 * PREFIX_UNIT,
            300_032,
        ] {
            for new in [
                2 * PREFIX_BLOCK,
                2 * PREFIX_BLOCK - 1,
                2 * PREFIX_BLOCK - 1_003,
            ] {
                assert!(crate::hit_origin(prefix, prefix + new, false).is_some());
                s.hit(prefix, new);
            }
        }
        for parts in 2..=8 {
            for most in [1, 8, 40, 500] {
                let of: Vec<_> = (0..parts)
                    .map(|i| (PREFIX_BLOCK * (i % 3), 1 + s.next(most)))
                    .collect();
                s.batch(&of);
            }
        }
        s.batch(&[(0, 2_048), (0, 2_048)]);
        s.batch(&[(0, 4_095), (4_096, 1)]);
        s.rec.finish();
    }
    let m = with_bias_vl(&mut m, &BiasVl::Same);
    let mut s = Sweep::new(&m);
    for n in [1, 2, 5, 7, 8, 9, 20, 40, 300, 1_001, 2_000, 4_096, 5_000] {
        s.image(0, n, &[(0, 1)]);
        s.image(4_096, n, &[(n / 2, n - n / 2)]);
        s.image(0, n, &[(0, n)]);
        if n >= 5 {
            s.image(0, n, &[(1, 1), (3, n - 4)]);
        }
    }
    s.rec.finish();
}

/// No prefill builds a pipeline after the load: a representative of each kind, at lengths that the load step does not
/// build from.
#[test]
fn prefills_build_nothing_after_the_load() {
    let _g = gpu_lock();
    let m = plain_rank(1);
    let mut s = Sweep::new(&m);
    let mut cache = s.after(0, 1_837);
    s.prefill(&mut cache, 13, 50_000);
    s.after(20_480, 3);
    s.after(4_096, 611);
    s.hit(1_024, 77);
    s.batch(&[(0, 29), (4_096, 7), (0, 210)]);
    s.rec.finish();
}
