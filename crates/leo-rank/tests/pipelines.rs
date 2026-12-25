//! What a server builds at load ([`build_pipelines`]) is all that its requests select (GPU, reduced model, rank 1 of 2
//! with this rank's half of the head, as served): `RankModel`'s prefills and its speculative and plain paths as the
//! engine calls them. Every length and context of a prefill is the subject of leo-model's `prefill::pipelines`, every
//! row count, context and kind of pick that of its `dspark::tests::pipelines`.

use leo_engine::timeline::TickTrace;
use leo_engine::{PrefillRow, RowPick, SamplingParams, SpecRow, StepModel};
use leo_mlx::synchronize;
use leo_mlx::test::{pipelines_new, pipelines_record};
use leo_model::Config;
use leo_model::dspark::draft::Draft;
use leo_model::fixtures::token_ids;
use leo_rank::rank::{DEFAULT_SERVE_MODE, RankCache, RankModel, build_pipelines, decode_model};
use leo_tp::Identity;
use leo_weights::FileWeights;

#[allow(dead_code)]
mod common;

fn params(temperature: f32, top_logprobs: u16) -> SamplingParams {
    SamplingParams {
        temperature,
        top_p: 0.95,
        seed: 3,
        max_tokens: 100,
        stop_token_ids: vec![],
        logprobs: true,
        top_logprobs,
        ignore_eos: true,
    }
}

/// The pipelines that the calls built, with what each call was.
#[derive(Default)]
struct Built(Vec<String>);

impl Built {
    /// Notes those of the calls since the last time.
    fn by(&mut self, what: &str) {
        synchronize().unwrap();
        let of = |p: leo_mlx::test::PipelineUse| format!("{what}: {} ({})", p.name, p.primitive);
        self.0.extend(pipelines_new().into_iter().map(of));
    }
}

#[test]
#[ignore = "check-long: loads and prefills the reduced model with this rank's half of the head"]
fn requests_build_nothing_after_the_load() {
    let _g = leo_mlx::test::gpu_lock();
    let ddir = leo_paths::test_draft();
    let common::Fixture { mut m, half, .. } = common::target_and_draft(&ddir);
    let cfg = Config::from_dir(&ddir).unwrap();
    let weights = FileWeights::open(&ddir).unwrap();
    let mut d = Draft::load_parts(&weights, &cfg, m.embed.clone(), half.clone(), 1, 2).unwrap();
    m.head_half = half;
    let comm = Identity::new(1, 2);
    assert!(
        m.qualify_tensor_unit(Some(&mut d), &Identity::new(0, 1))
            .unwrap()
    );
    let mut model = decode_model(&m, &comm, Some(&d), DEFAULT_SERVE_MODE, &[]).unwrap();
    pipelines_record().unwrap();
    build_pipelines(&m, Some(&d)).unwrap();
    pipelines_new();
    let mut built = Built::default();

    // Prompts alone, one in two slices, and two short ones in one pass.
    let prompt = token_ids(4_500, 5, m.cfg.vocab());
    let mut prefilled = |model: &mut RankModel<'_>, slices: &[usize]| -> RankCache {
        let mut cache = model.new_cache().unwrap();
        let mut at = 0;
        for n in slices {
            model.prefill(&prompt[at..at + n], &mut cache).unwrap();
            at += n;
            built.by("a prefill slice");
        }
        cache
    };
    let mut caches = [37, 150, 599].map(|n| prefilled(&mut model, &[n]));
    let mut plain = caches.clone();
    prefilled(&mut model, &[4_096, 211]);
    let mut short = [(); 2].map(|()| model.new_cache().unwrap());
    let mut parts: Vec<_> = short
        .iter_mut()
        .zip([&prompt[..90], &prompt[100..111]])
        .map(|(cache, tokens)| PrefillRow { tokens, cache })
        .collect();
    model.prefill_batch(&mut parts).unwrap();
    built.by("a batched prefill");

    let never = |_: u32| false;
    let asked = [params(1.0, 3), params(0.0, 0), params(0.7, 0)];
    // One request alone, then the others joining it.
    let mut specs = vec![];
    for (i, (cache, params)) in caches.iter_mut().zip(&asked).enumerate() {
        let spec = match i {
            0 => model.spec_start(7, cache, params),
            _ => model.spec_join(7, cache, params),
        };
        specs.push(spec.unwrap().unwrap());
        built.by("a request's start");
    }
    for _ in 0..3 {
        model
            .spec_step(&mut specs[0], &mut caches[0], 50, &never)
            .unwrap();
        built.by("a cycle alone");
    }
    for streams in [2, 3, 3, 3] {
        let mut rows: Vec<SpecRow<'_, _, _>> = specs
            .iter_mut()
            .zip(&mut caches)
            .take(streams)
            .map(|(spec, cache)| SpecRow {
                spec,
                cache,
                max_emit: 50,
                stop: &never,
            })
            .collect();
        model
            .spec_step_batch(&mut rows, TickTrace::default())
            .unwrap();
        built.by("a batched cycle");
    }

    // Plain requests.
    let mut picks = vec![];
    for cache in &mut plain {
        let logits = model.decode(11, cache).unwrap();
        let mut pick = model.sample_lazy(&logits, 0.7, 0.9, 0.3).unwrap();
        model.top_lazy(&logits, &mut pick, 4).unwrap();
        model.read_pick(&pick).unwrap();
        model.read_top(&pick).unwrap();
        picks.push(model.greedy_lazy(&logits).unwrap());
        built.by("a plain step");
    }
    let sampled = RowPick::Sampled {
        temperature: 1.3,
        top_p: 0.8,
        u: 0.4,
    };
    for rows in [
        [RowPick::Greedy, sampled, sampled],
        [RowPick::Greedy; 3],
        [sampled; 3],
    ] {
        let inputs: Vec<_> = picks.iter().collect();
        let mut of: Vec<&mut RankCache> = plain.iter_mut().collect();
        let tops = [0, 5, 0];
        picks = model
            .decode_batch(&inputs, &mut of, &rows, Some(&tops), TickTrace::default())
            .unwrap();
        for pick in &picks {
            model.read_pick(pick).unwrap();
            model.read_top(pick).unwrap();
        }
        built.by("a batched plain step");
    }
    assert!(built.0.is_empty(), "{:#?}", built.0);
}
