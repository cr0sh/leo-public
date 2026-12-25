//! Engram cache continuity when a prompt ends at or just after an image.

use leo_mlx::{Array, eval, ops, test::gpu_lock};
use leo_tp::Identity;

use crate::dspark::{Cycle, Limits, Sampling, tests::draft, verify::tests::model};
use crate::test_models::{BiasVl, with_bias_vl};
use crate::{Cache, Model, RowSpan};

const P: usize = 16;

// A single replaced row leaves real ids behind the -1 in the three-id history.
fn prompt(m: &Model, image: usize) -> (Vec<u32>, RowSpan) {
    let mut ids: Vec<u32> = (270..270 + P as u32 + 5).collect();
    ids[image] = 129264;
    let rows = ops::take(&m.embed, &Array::from_slice(&[42i32], &[1]), 0).unwrap();
    (ids, RowSpan { start: image, rows })
}

fn check(m: &Model, cache: &Cache, ids: &[u32], image: Option<usize>) {
    let mut mask = vec![false; ids.len()];
    if let Some(i) = image {
        mask[i] = true;
    }
    let (_, want) = m
        .prefill
        .engram
        .hash_masked(ids, None, Some(&mask))
        .unwrap();
    assert_eq!(crate::decode::position(cache).unwrap() as usize, ids.len());
    assert_eq!(
        cache.layers[0].history.to_vec::<i64>().unwrap(),
        want,
        "image {image:?}, {} rows",
        ids.len()
    );
}

#[test]
fn decode_batch_and_rollback_after_image() {
    let _gpu = gpu_lock();
    let mut g = model();
    let m = with_bias_vl(&mut g, &BiasVl::Same);
    let comm = Identity::new(1, 2);
    let text: Vec<_> = (100u32..117).collect();
    let mut plain = m.new_cache();
    m.prefill(&text[..P], &mut plain, &comm).unwrap();
    for tail in 0..3 {
        let image = P - 1 - tail;
        let (ids, span) = prompt(&m, image);
        let mut cache = m.new_cache();
        m.prefill_spans(&ids[..P], &[span], &mut cache, &comm, false, false)
            .unwrap();
        check(&m, &cache, &ids[..P], Some(image));

        let mut single = cache.clone();
        for i in P..ids.len() {
            let logits = m
                .decode_lazy(&Array::from_slice(&ids[i..=i], &[1]), &mut single, &comm)
                .unwrap();
            eval(&[&logits.0]).unwrap();
            check(&m, &single, &ids[..=i], Some(image));
        }

        let mut batch = cache.clone();
        let mut other = plain.clone();
        let main = Array::from_slice(&ids[P..P + 1], &[1]);
        let logits = m
            .decode_batch(
                &[&main, &Array::from_slice(&text[P..], &[1])],
                &mut [&mut batch, &mut other],
                &comm,
            )
            .unwrap();
        eval(&[&logits.0]).unwrap();
        check(&m, &batch, &ids[..P + 1], Some(image));
        check(&m, &other, &text, None);

        // The reference model has a full vocabulary head for verify.
        let drafts = Array::from_slice(&ids[P + 1..P + 4], &[3]);
        let (out, stash) = m
            .verify(&main, &drafts, &[], &mut cache, &Identity::new(0, 1))
            .unwrap();
        eval(&[&out.packet]).unwrap();
        check(&m, &cache, &ids[..P + 4], Some(image));
        m.rollback(&mut cache, stash, 1).unwrap();
        check(&m, &cache, &ids[..P + 2], Some(image));
    }
}

#[test]
fn image_at_prefill_boundary() {
    let _gpu = gpu_lock();
    let mut g = model();
    let m = with_bias_vl(&mut g, &BiasVl::Same);
    let comm = Identity::new(1, 2);
    let (ids, span) = prompt(&m, P - 1);
    let spans = &[span];
    let mut split = m.new_cache();
    // A span reaching the token reserved for decode must not be silently clipped.
    let err = m
        .prefill_spans(&ids[..P - 1], spans, &mut split, &comm, false, false)
        .err()
        .unwrap();
    assert!(
        err.to_string().contains("outside this prefill's positions"),
        "{err}"
    );
    assert_eq!(crate::decode::position(&split).unwrap(), 0);
    m.prefill_spans(&ids[..P], spans, &mut split, &comm, false, false)
        .unwrap();
    m.prefill(&ids[P..], &mut split, &comm).unwrap();
    // Hold chunk sizes fixed: only the call boundary changes.
    let mut one = m.new_cache();
    crate::prefill::run_spans_in(&m, &ids, spans, &mut one, &comm, false, false, P).unwrap();
    assert_eq!(split.digest(), one.digest());
}

#[test]
fn dspark_after_image() {
    let _gpu = gpu_lock();
    let mut g = model();
    let m = with_bias_vl(&mut g, &BiasVl::Same);
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    let (mut ids, span) = prompt(&m, P - 1);
    ids.truncate(P + 1);
    let mut cache = m.new_cache();
    let prefill = m
        .prefill_spans(
            &ids[..P],
            &[span],
            &mut cache,
            &Identity::new(1, 2),
            true,
            false,
        )
        .unwrap();
    let mut cycle = Cycle::start(
        &m,
        &d,
        &mut cache,
        &ids,
        &prefill.taps,
        5,
        &[],
        Sampling::Greedy,
        &comm,
    )
    .unwrap();
    for _ in 0..3 {
        let emitted = cycle
            .step(
                &m,
                &d,
                &mut cache,
                &Limits {
                    max_emit: 32,
                    stop: &|_| false,
                },
                &comm,
            )
            .unwrap();
        assert!(!emitted.tokens.is_empty());
        ids.extend(emitted.tokens);
        // The last emitted token is the next anchor, not yet forwarded.
        check(&m, &cache, &ids[..ids.len() - 1], Some(P - 1));
    }
    assert_eq!(cycle.records().len(), 2);
}
