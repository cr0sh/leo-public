//! The regression gate's pinned prompts, baselines and thresholds, and (GPU, reduced model, Identity) its scoring.

use std::collections::BTreeMap;

use leo_rank::chat::DeepseekV41Chat;
use leo_rank::regression::{
    BASELINES, Baseline, BaselineItem, Item, VERIFY_TOKENS, items, passes, pinned_sha, prompts,
    prompts_sha, score, select,
};
use leo_rank::scoring::{REFS_LOCK, logprob_stats};
use leo_shm::hf::Provenance;
use sha2::{Digest, Sha256};

const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";

fn hex_of(v: &[f32]) -> String {
    v.iter().map(|x| hex::encode(x.to_le_bytes())).collect()
}

fn source(revision: &str) -> Provenance {
    Provenance {
        repo: "org/model".into(),
        revision: revision.into(),
        conversion: 1,
        files: BTreeMap::new(),
    }
}

fn baseline(items: &[Item]) -> Baseline {
    Baseline {
        hf_repo: "org/model".into(),
        hf_revision: REVISION.into(),
        leo_conversion: 1,
        prompts_sha256: prompts_sha(),
        build: "b".repeat(64),
        mlx: "0.0.0".into(),
        recorded: "20260102".into(),
        items: items
            .iter()
            .map(|i| BaselineItem {
                name: i.name.clone(),
                prefill_digest: "0".repeat(64),
                decode_digest: "1".repeat(64),
                logprobs_hex: hex_of(&vec![-0.1; i.continuation_ids.len()]),
            })
            .collect(),
    }
}

fn pin(path: &str, text: &str) -> String {
    format!(
        "refs {}\nregression-baseline {} {path}\n",
        "a".repeat(64),
        hex::encode(Sha256::digest(text))
    )
}

/// `prompts.json` holds the ids of the texts beside it: the prompt as one user message of a plain chat, the
/// continuation as the text that follows it. After a deliberate change of a text, copy the file this test writes (every
/// baseline must then be recorded again).
#[test]
fn prompts_are_the_ids_of_their_texts() {
    let path = leo_paths::model_meta().join("tokenizer.json");
    let chat = DeepseekV41Chat::from_file(&path, 1).unwrap();
    let tokenizer = tokenizers::Tokenizer::from_file(&path).unwrap();
    let dir = leo_paths::source_root().join("tests/regression");
    let text = |name: String| std::fs::read_to_string(dir.join(name)).unwrap();
    let want: Vec<Item> = ["r1", "r2", "r3"]
        .into_iter()
        .map(|n| Item {
            name: format!("regression-{n}"),
            prompt_ids: chat
                .user_chat_ids(text(format!("{n}-prompt.txt")).trim_end())
                .unwrap(),
            continuation_ids: tokenizer
                .encode(text(format!("{n}-continuation.txt")).trim_end(), false)
                .unwrap()
                .get_ids()
                .to_vec(),
        })
        .collect();
    let got = items().unwrap();
    if got != want {
        let out = std::env::temp_dir().join("leo-regression-prompts.json");
        std::fs::write(&out, serde_json::to_string(&want).unwrap() + "\n").unwrap();
        panic!(
            "tests/regression/prompts.json is not its texts' ids; those are in {}",
            out.display()
        );
    }

    assert_eq!(got[0].prompt_ids.len(), 2048);
    for i in &got {
        assert!(
            (1024..=1536).contains(&i.continuation_ids.len()),
            "{}: {} tokens",
            i.name,
            i.continuation_ids.len()
        );
    }
    let ids: Vec<_> = got.into_iter().map(|i| (i.name, i.prompt_ids)).collect();
    assert_eq!(prompts().unwrap(), ids);
}

/// Every compiled-in baseline is pinned and fits the prompts, and the served checkpoint has one.
#[test]
fn compiled_in_baselines_are_usable() {
    let items = items().unwrap();
    for (path, text) in BASELINES {
        let b = Baseline::parse(text).unwrap();
        let source = Provenance {
            repo: b.hf_repo.clone(),
            revision: b.hf_revision.clone(),
            conversion: b.leo_conversion,
            files: BTreeMap::new(),
        };
        let (got, sha) = select(BASELINES, REFS_LOCK, &source, &items).unwrap();
        assert_eq!(got, b, "{path}: two baselines for one checkpoint");
        assert_eq!(pinned_sha(REFS_LOCK, path), Some(sha.as_str()));
    }
    let pins = REFS_LOCK
        .lines()
        .filter(|l| l.starts_with("regression-baseline "))
        .count();
    assert_eq!(
        pins,
        BASELINES.len(),
        "a pin without a compiled-in baseline"
    );

    let served = Provenance {
        repo: "deepseek-ai/DeepSeek-V4.1-Flash-1214".into(),
        revision: "8108c1f477ea07125394e8be834696f6f9b13cfe".into(),
        conversion: 1,
        files: BTreeMap::new(),
    };
    select(BASELINES, REFS_LOCK, &served, &items).unwrap();
}

#[test]
fn baseline_text_round_trips() {
    let mut b = baseline(&items().unwrap());
    let lps = [-0.0f32, -1.5, f32::MIN_POSITIVE, -0.664_833_07];
    b.items[0].logprobs_hex = hex_of(&lps);
    let back = Baseline::parse(&b.to_text().unwrap()).unwrap();
    assert_eq!(back, b);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&back.items[0].logprobs().unwrap()), bits(&lps));

    for bad in [
        hex_of(&[f32::NAN]),
        hex_of(&[f32::NEG_INFINITY]),
        "00".into(),
        "zz".into(),
    ] {
        b.items[0].logprobs_hex = bad;
        assert!(b.items[0].logprobs().is_err());
    }
}

#[test]
fn select_takes_only_the_checkpoints_own_pinned_baseline() {
    let items = items().unwrap();
    let path = "tests/regression/x.json";
    let text = baseline(&items).to_text().unwrap();
    let lock = pin(path, &text);
    let known = [(path, text.as_str())];

    let (b, sha) = select(&known, &lock, &source(REVISION), &items).unwrap();
    assert_eq!(b.hf_revision, REVISION);
    assert_eq!(pinned_sha(&lock, path), Some(sha.as_str()));

    // Another revision, conversion or repo has no baseline; the refusal names both sides and the way out.
    let other = "f".repeat(40);
    let e = select(&known, &lock, &source(&other), &items)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains(&other) && e.contains(REVISION) && e.contains("docs/ops.md"),
        "{e}"
    );
    let mut s = source(REVISION);
    s.conversion = 2;
    assert!(select(&known, &lock, &s, &items).is_err());
    let mut s = source(REVISION);
    s.repo = "org/other".into();
    assert!(select(&known, &lock, &s, &items).is_err());
    assert!(select(&[], &lock, &source(REVISION), &items).is_err());

    // No pin, a pin of another path, or a pin of other bytes.
    for lock in ["", &pin("tests/regression/y.json", &text), &pin(path, "x")] {
        let e = select(&known, lock, &source(REVISION), &items).unwrap_err();
        assert!(e.to_string().contains("tests/refs.lock pins"), "{e}");
    }
}

#[test]
fn baseline_of_other_prompts_is_refused() {
    let items = items().unwrap();
    let good = baseline(&items);
    good.check(&items).unwrap();
    let mut b = good.clone();
    b.prompts_sha256 = "0".repeat(64);
    assert!(b.check(&items).is_err());
    let mut b = good.clone();
    b.items.swap(0, 1);
    assert!(b.check(&items).is_err());
    let mut b = good.clone();
    b.items.pop();
    assert!(b.check(&items).is_err());
    let mut b = good;
    b.items[2].logprobs_hex.truncate(8);
    assert!(b.check(&items).is_err());
}

#[test]
fn thresholds() {
    let reference = [-1.0f32, -0.5, -2.0, -0.25];
    let gate = |v: &[f32]| passes(logprob_stats(v, &reference[..v.len()]).as_ref());
    assert!(gate(&reference));
    // One token off by 0.016: mean 0.004 in both measures.
    assert!(gate(&[-1.016, -0.5, -2.0, -0.25]));
    // The NLL moves by 0.0075, the mean |Δ| of 0.0075 alone would pass.
    assert!(!gate(&[-1.03, -0.5, -2.0, -0.25]));
    // The NLL does not move, the mean |Δ| is 0.02.
    assert!(!gate(&[-1.04, -0.46, -2.0, -0.25]));
    assert!(!gate(&[f32::NAN, -0.5, -2.0, -0.25]));
    assert!(!gate(&[]));
}

/// Reduced model, rank 1 of 2 with Identity (the head's other half is zeros): scoring twice gives the same bits, scores
/// every token, and leaves the returned cache as the prefill left it. Verify against plain is the gate's to judge on
/// the real model.
#[test]
fn score_repeats_and_keeps_the_prefill_cache() {
    let _g = leo_mlx::test::gpu_lock();
    let m = leo_model::fixtures::Weights::reduced()
        .unwrap()
        .model(1)
        .unwrap();
    let comm = leo_tp::Identity::new(1, 2);
    let item = Item {
        name: "short".into(),
        prompt_ids: (0..24).map(|i| 1000 + 37 * i).collect(),
        continuation_ids: (0..7).map(|i| 2000 + 91 * i).collect(),
    };
    let a = score(&m, &comm, &item).unwrap();
    let b = score(&m, &comm, &item).unwrap();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a.plain), bits(&b.plain));
    assert_eq!(bits(&a.verify), bits(&b.verify));
    assert_eq!(
        (a.prefill_digest, a.decode_digest, a.verify_digest),
        (b.prefill_digest, b.decode_digest, b.verify_digest)
    );
    assert_eq!((a.plain.len(), a.verify.len()), (7, 7.min(VERIFY_TOKENS)));

    // The returned cache is still the prefill's: the passes ran on clones.
    assert_eq!(a.cache.digest(), a.prefill_digest);
    assert_ne!(a.decode_digest, a.prefill_digest);
    assert_eq!(a.cache.layers[0].offset, 23);
    assert!(passes(logprob_stats(&a.plain, &b.plain).as_ref()));
    let shifted: Vec<f32> = b.plain.iter().map(|x| x - 0.02).collect();
    assert!(!passes(logprob_stats(&a.plain, &shifted).as_ref()));
}
