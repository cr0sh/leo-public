//! `RankModel` as the engine drives it (GPU, reduced model, rank 1 of 2 with Identity): the greedy lookahead
//! leaves the plain decode cache, and prefill with projected image rows plus scalar decode of the final prompt
//! token matches the direct model calls.

use leo_engine::vision::{ImageLayout, ImageSpan, ImageSpans, ProjectedRows, ROW_BYTES, ROW_WIDTH};
use leo_engine::{Logits, StepModel};
use leo_mlx::{Array, Dtype, ops};
use leo_model::fixtures::bundle;
use leo_model::{Cache, Model, RowSpan};
use leo_rank::rank::{RankCache, RankModel};

fn reduced_model() -> Model {
    leo_model::fixtures::Weights::reduced()
        .unwrap()
        .model(1)
        .unwrap()
}

/// Steps decoded before the request "ends" (a stop decided on the host), and steps decoded after it.
const STEPS: usize = 6;
const AFTER: usize = 3;

#[test]
fn lookahead_discard_leaves_the_plain_decode_cache() {
    let _g = leo_mlx::test::gpu_lock();
    let m = reduced_model();
    let comm = leo_tp::Identity::new(1, 2);
    let mut model = RankModel::new(&m, &comm);

    let refs = bundle("refs");
    let tokens: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(refs.file("s1/tokens.json")).unwrap())
            .unwrap();
    let first = tokens["decode_input_ids"][0].as_u64().unwrap() as u32;
    let prefill = refs.file("s1/prefill.safetensors");
    let bits = |v: &[(u32, f32)]| v.iter().map(|&(t, l)| (t, l.to_bits())).collect::<Vec<_>>();

    // Plain decode: each token read on the host before the next step; the cache after STEPS steps, then AFTER more.
    let mut plain = RankCache::new(Cache::load(&prefill, &m).unwrap());
    let mut picks = vec![];
    let mut input = first;
    let mut digest_at_end = None;
    for s in 0..STEPS + AFTER {
        if s == STEPS {
            digest_at_end = Some(plain.cache.digest());
        }
        let pick = model.decode(input, &mut plain).unwrap().greedy().unwrap();
        picks.push(pick);
        input = pick.0;
    }
    let digest_at_end = digest_at_end.unwrap();

    // The engine's greedy loop: step s + 1 is built from step s's lazy pick before token s is read. The request
    // ends at step STEPS − 1, after step STEPS was built: the cache clone from before it is restored.
    let mut cache = RankCache::new(Cache::load(&prefill, &m).unwrap());
    let logits = model.decode(first, &mut cache).unwrap();
    let mut pick = model.greedy_lazy(&logits).unwrap();
    let mut ahead = vec![];
    for s in 0..STEPS {
        let kept = cache.clone();
        let logits = model.decode_pick(&pick, &mut cache).unwrap();
        let next = model.greedy_lazy(&logits).unwrap();
        ahead.push(model.read_pick(&pick).unwrap());
        if s + 1 == STEPS {
            cache = kept;
        } else {
            drop(kept);
            pick = next;
        }
    }
    assert_eq!(bits(&ahead), bits(&picks[..STEPS]), "lookahead picks");
    assert_eq!(
        cache.cache.digest(),
        digest_at_end,
        "cache after the discard"
    );

    // The next request on that cache decodes as on the plain one.
    let mut after = vec![];
    let mut input = ahead[STEPS - 1].0;
    for _ in 0..AFTER {
        let pick = model.decode(input, &mut cache).unwrap().greedy().unwrap();
        after.push(pick);
        input = pick.0;
    }
    assert_eq!(
        bits(&after),
        bits(&picks[STEPS..]),
        "picks after the discard"
    );
    assert_eq!(
        cache.cache.digest(),
        plain.cache.digest(),
        "cache after the next steps"
    );
}

#[test]
fn vision_rank_prefill_then_last_text_matches_model() {
    let _g = leo_mlx::test::gpu_lock();
    let mut m = reduced_model();
    let comm = leo_tp::Identity::new(1, 2);
    const PLACEHOLDER: u32 = 129_264;
    assert_eq!(m.cfg.dim(), ROW_WIDTH);
    assert!((PLACEHOLDER as usize) < m.cfg.vocab());

    // Each row is distinct, as are adjacent elements. Include both signs of zero and unequal LE bytes.
    let mut bits: Vec<u16> = (0..2 * ROW_WIDTH)
        .map(|i| if i < ROW_WIDTH { 0x3d00 } else { 0xbc00 } | (i % 127) as u16)
        .collect();
    bits[..4].copy_from_slice(&[0x8000, 0x0000, 0x3d81, 0xbd87]);
    let bytes: Vec<u8> = bits.iter().flat_map(|x| x.to_le_bytes()).collect();
    // Verify the bit-view primitive used by the adapter, independently of the prefill arithmetic.
    let copied = Array::from_slice(&bytes, &[2, ROW_BYTES as i32]);
    let viewed = ops::view(&copied, Dtype::BF16).unwrap();
    assert_eq!(viewed.shape(), [2, ROW_WIDTH as i32]);
    assert_eq!(
        ops::view(&viewed, Dtype::U16)
            .unwrap()
            .to_vec::<u16>()
            .unwrap(),
        bits
    );

    // The image ends at the last prefill position; ordinary decode then takes the real final prompt token.
    let ctx = [17, 33, PLACEHOLDER, PLACEHOLDER];
    let layout = ImageLayout::new(
        ctx.len() as u32,
        vec![ImageSpan {
            start: 2,
            rows: 2,
            identity: [1; 32],
        }],
    )
    .unwrap();
    let images = ImageSpans::new(layout, vec![ProjectedRows::new(2, bytes).unwrap()]).unwrap();

    let mut model = RankModel::new(&m, &comm).with_capture();
    let mut cache = model.new_cache().unwrap();
    assert_eq!(model.image_token_id(), None);
    let err = model
        .prefill_image(&ctx, images.spans(), Some(&images), &mut cache)
        .unwrap_err();
    assert!(err.to_string().contains("ffn.gate.bias_vl"));
    assert_eq!(cache.position().unwrap(), 0);
    assert!(cache.prefilled.is_empty());

    // The reduced weights do not carry vision routing biases. Set synthetic, nonuniform biases
    // on this owned model, leaving the loader and shared fixtures unchanged.
    let n_experts = m.cfg.text_config.n_routed_experts;
    let bias: Vec<f32> = (0..n_experts).map(|i| 0.25 * i as f32).collect();
    let bias = Array::from_slice(&bias, &[n_experts as i32]);
    for layer in &mut m.layers {
        layer.ffn.gate_bias_vl = Some(bias.clone());
    }

    let mut model = RankModel::new(&m, &comm).with_capture();
    assert_eq!(model.image_token_id(), Some(PLACEHOLDER));
    model
        .prefill_image(&ctx, images.spans(), Some(&images), &mut cache)
        .unwrap();
    assert_eq!(cache.position().unwrap(), ctx.len());
    assert_eq!(cache.prefilled, ctx);
    assert!(cache.blocks.is_empty());
    assert!(cache.prompt_taps.is_empty());

    // The reference uses the original 16-bit words, not the transport bytes or the adapter's conversion.
    let words = Array::from_slice(&bits, &[2, ROW_WIDTH as i32]);
    let rows = RowSpan {
        start: 2,
        rows: ops::view(&words, Dtype::BF16).unwrap(),
    };
    let mut direct = m.new_cache();
    m.prefill_spans(&ctx, &[rows], &mut direct, &comm, false, false)
        .unwrap();
    assert_eq!(cache.cache.digest(), direct.digest());
    let history = cache.cache.layers[0].history.to_vec::<i64>().unwrap();
    assert!(history.ends_with(&[-1, -1]), "{history:?}");

    let last_text = 65;
    let actual = model.decode(last_text, &mut cache).unwrap().0;
    let expected = m.decode(last_text, &mut direct, &comm).unwrap().0;
    let logit_bits = |x: Array| {
        x.to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    assert_eq!(logit_bits(actual), logit_bits(expected));
    assert_eq!(cache.position().unwrap(), ctx.len() + 1);
    assert_eq!(cache.cache.digest(), direct.digest());
}

/// Small distinct bf16 rows (about ±0.01, both signs), `n` of them, as the little-endian transport bytes.
fn row_bytes(n: u32, seed: u16) -> Vec<u8> {
    (0..n as usize * ROW_WIDTH)
        .flat_map(|i| {
            let sign = if (i / 3) % 2 == 0 { 0 } else { 0x8000 };
            let word: u16 =
                sign | 0x2000 | ((i as u16).wrapping_mul(31).wrapping_add(seed) & 0x3ff);
            word.to_le_bytes()
        })
        .collect()
}

/// A small image crosses two prefill calls. Serving clips its rows to each call;
/// compare to feeding the explicitly cut rows into the model. The long tier checks
/// the real block grid and equality to one cold call, including block capture.
#[test]
fn vision_slices_clip_rows_at_the_slice_boundary() {
    let _g = leo_mlx::test::gpu_lock();
    let mut m = reduced_model();
    let comm = leo_tp::Identity::new(1, 2);
    let n_experts = m.cfg.text_config.n_routed_experts;
    let bias: Vec<f32> = (0..n_experts).map(|i| 0.25 * i as f32).collect();
    let bias = Array::from_slice(&bias, &[n_experts as i32]);
    for layer in &mut m.layers {
        layer.ffn.gate_bias_vl = Some(bias.clone());
    }
    let cut = leo_model::PREFIX_UNIT;
    let span = ImageSpan {
        start: (cut - 2) as u32,
        rows: 5,
        identity: [1; 32],
    };
    let mut ctx: Vec<u32> = (0..cut as u32 + 32)
        .map(|i| (i * 7919 + 13) % 30_000)
        .collect();
    ctx[span.start as usize..span.end().unwrap() as usize].fill(129_264);
    let payload = row_bytes(span.rows, 1);
    let images = ImageSpans::new(
        ImageLayout::new(ctx.len() as u32, vec![span]).unwrap(),
        vec![ProjectedRows::new(span.rows, payload.clone()).unwrap()],
    )
    .unwrap();
    let mut model = RankModel::new(&m, &comm);
    let mut cache = model.new_cache().unwrap();
    let err = model
        .prefill_image(&ctx[..cut], &[span], None, &mut cache)
        .unwrap_err();
    assert!(err.to_string().contains("were not sent"), "{err}");
    assert_eq!(cache.position().unwrap(), 0);
    let mut direct = m.new_cache();
    for (tokens, start, raw) in [
        (&ctx[..cut], cut - 2, &payload[..2 * ROW_BYTES]),
        (&ctx[cut..], cut, &payload[2 * ROW_BYTES..]),
    ] {
        model
            .prefill_image(tokens, &[span], Some(&images), &mut cache)
            .unwrap();
        let words = Array::from_slice(raw, &[(raw.len() / ROW_BYTES) as i32, ROW_BYTES as i32]);
        let rows = RowSpan {
            start,
            rows: ops::view(&words, Dtype::BF16).unwrap(),
        };
        m.prefill_spans(tokens, &[rows], &mut direct, &comm, false, false)
            .unwrap();
        assert_eq!(cache.cache.digest(), direct.digest());
    }
    assert_eq!(cache.prefilled, ctx);
    assert!(cache.prompt_taps.is_empty());
}

/// Images anywhere in the prompt, prefilled in the engine's 4096-token slices through `prefill_image` (the whole
/// layout and rows on every slice), equal one cold `Model::prefill_spans` call bit for bit: one image inside the
/// first chunk, one wholly after token 4096 and one cut by the second chunk boundary. The slices capture the full
/// blocks; rows absent for computed positions are refused before the cache is touched.
#[test]
#[ignore = "check-long: two full captured blocks, three images and a cross-block image"]
fn vision_slices_anywhere_match_one_cold_call_long() {
    let _g = leo_mlx::test::gpu_lock();
    let mut m = reduced_model();
    let comm = leo_tp::Identity::new(1, 2);
    const PLACEHOLDER: u32 = 129_264;
    let n_experts = m.cfg.text_config.n_routed_experts;
    let bias: Vec<f32> = (0..n_experts).map(|i| 0.25 * i as f32).collect();
    let bias = Array::from_slice(&bias, &[n_experts as i32]);
    for layer in &mut m.layers {
        layer.ffn.gate_bias_vl = Some(bias.clone());
    }
    let b = leo_model::PREFIX_BLOCK;
    let n = 2 * b + 200;
    let mut ctx: Vec<u32> = (0..n as u32).map(|i| (i * 7919 + 13) % 30_000).collect();
    let spans = [
        ImageSpan {
            start: 300,
            rows: 256,
            identity: [1; 32],
        },
        ImageSpan {
            start: (b + 50) as u32,
            rows: 200,
            identity: [2; 32],
        },
        ImageSpan {
            start: (2 * b - 100) as u32,
            rows: 228,
            identity: [3; 32],
        },
    ];
    for s in &spans {
        ctx[s.start as usize..s.end().unwrap() as usize].fill(PLACEHOLDER);
    }
    let payloads: Vec<Vec<u8>> = spans
        .iter()
        .zip(1u16..)
        .map(|(s, seed)| row_bytes(s.rows, seed))
        .collect();
    let layout = ImageLayout::new(n as u32, spans.to_vec()).unwrap();
    let images = ImageSpans::new(
        layout,
        spans
            .iter()
            .zip(&payloads)
            .map(|(s, p)| ProjectedRows::new(s.rows, p.clone()).unwrap())
            .collect(),
    )
    .unwrap();

    let mut model = RankModel::new(&m, &comm).with_capture();
    let mut cache = model.new_cache().unwrap();
    let err = model
        .prefill_image(&ctx[..b], &spans, None, &mut cache)
        .unwrap_err();
    assert!(err.to_string().contains("were not sent"), "{err}");
    assert_eq!(cache.position().unwrap(), 0);
    let mut at = 0;
    while at < n {
        let end = ((at / b + 1) * b).min(n);
        model
            .prefill_image(&ctx[at..end], &spans, Some(&images), &mut cache)
            .unwrap();
        at = end;
    }
    assert_eq!(cache.prefilled, ctx);
    assert_eq!(
        cache
            .blocks
            .iter()
            .map(|r| (r.start, r.end))
            .collect::<Vec<_>>(),
        [(0, b), (b, 2 * b)],
        "every slice captures its full block"
    );
    assert!(cache.prompt_taps.is_empty());

    let rows: Vec<RowSpan> = spans
        .iter()
        .zip(&payloads)
        .map(|(s, p)| {
            let words = Array::from_slice(p, &[s.rows as i32, ROW_BYTES as i32]);
            RowSpan {
                start: s.start as usize,
                rows: ops::view(&words, Dtype::BF16).unwrap(),
            }
        })
        .collect();
    let mut direct = m.new_cache();
    m.prefill_spans(&ctx, &rows, &mut direct, &comm, false, false)
        .unwrap();
    assert_eq!(
        cache.cache.digest(),
        direct.digest(),
        "slices equal one call"
    );
}
