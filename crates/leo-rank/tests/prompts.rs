//! Identity prompts match the `golden_*` cases of tests/fixtures/chat_cases.json (recorded from Python); timed runs'
//! nonces match Python's sha256 and timed prompts match their pinned digests.

use leo_rank::chat::DeepseekV41Chat;
use leo_rank::prompts::{
    IDENTITY_LENGTHS, IDENTITY_NONCE_PREFIX, build_prompt_ids, identity_prompts, timed_nonce,
    timed_prompt,
};
use serde_json::Value;
use sha2::{Digest, Sha256};

#[allow(dead_code)]
mod common;

use common::tokenizer_path;
fn tokenizer() -> DeepseekV41Chat {
    DeepseekV41Chat::from_file(&tokenizer_path(), 1).unwrap()
}

/// The fixture's `golden_<name>` ids.
fn golden(name: &str) -> Vec<u32> {
    let fixtures: Value = serde_json::from_str(include_str!("fixtures/chat_cases.json")).unwrap();
    let case = fixtures["chat"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == format!("golden_{name}"))
        .unwrap_or_else(|| panic!("no golden_{name} fixture"));
    case["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i.as_u64().unwrap() as u32)
        .collect()
}

#[test]
fn fixed_prompts_match_the_reference() {
    let tok = tokenizer();
    for n in IDENTITY_LENGTHS {
        let ids = build_prompt_ids(&tok, n, &format!("{IDENTITY_NONCE_PREFIX}{n}")).unwrap();
        assert_eq!(ids.len(), n);
        assert_eq!(ids, golden(&format!("fixed{n}")), "fixed{n}");
    }
}

#[test]
fn identity_prompts_are_the_references_five_in_order() {
    let tok = tokenizer();
    let prompts = identity_prompts(&tok).unwrap();
    let names: Vec<&str> = prompts.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "stage0-factual",
            "stage0-reasoning",
            "stage0-code",
            "fixed128",
            "fixed2048"
        ]
    );
    for (name, ids) in &prompts {
        assert_eq!(*ids, golden(&name.replace('-', "_")), "{name}");
    }
}

#[test]
fn timed_nonces_match_python() {
    // hashlib.sha256(b"leo-timed:128:<i>").hexdigest()[:32]
    assert_eq!(timed_nonce(128, 0), "fbce24f9bcbf0258c3fac5776a24493f");
    assert_eq!(timed_nonce(128, 5), "4c8cc90c683a4d64119153c9fadc7453");
}

#[test]
fn timed_prompts_are_exact_and_fresh() {
    let tok = tokenizer();
    let a = timed_prompt(&tok, 128, 0).unwrap();
    let b = timed_prompt(&tok, 128, 1).unwrap();
    assert_eq!((a.len(), b.len()), (128, 128));
    assert_ne!(a, b);
    assert!(build_prompt_ids(&tok, 8, &format!("{IDENTITY_NONCE_PREFIX}8")).is_err());
}

/// sha256 of the ids (u32 little-endian) of `timed_prompt(n, i)` for i in 0..6, recorded 2026-12-03 when the timed
/// seed became `leo-timed`. Under the previous seed the same test held the timed prompts equal to those of Leo's
/// first encoder (a port of oMLX's encoding.py), so deepseek-recipe left them unchanged.
const TIMED_DIGESTS: [(usize, [&str; 6]); 2] = [
    (
        128,
        [
            "83d73bb4afbc8ad1b1e7ee55d8a8abb0f19ec4f8644f20c4b5f0e7b6ed166ad0",
            "09360a42c4987961d301f2733a9a7281c0ecfcaa73fa6f12303ea93ff0f59a65",
            "9cb2921841291df8d0fd13fd4ccdedf2f26907c9bedd8dac4a8a1ccc7dcb0694",
            "f1b3c1f01973df35d362026429df28bbe76bb9a4b81f975d1ded16b3c5897af7",
            "7e6de5f788d8210823a00625e22cf6bb795d4505aec303db4fd232757fde8d75",
            "cfd03d15ba58ffb69cd0f396bb5798357a9c39fe9569c0c29f66b266e0d34cd0",
        ],
    ),
    (
        2048,
        [
            "829da7ef0acd5d8ce466d5d9fbe5e989b916988e6b1d006ccfd997451f865b75",
            "21d349bc9a10762ce9fd47ce3fe9dd5ecd208a14a748fa54d96dae2eba5f3fcc",
            "c76420f94e4dc28e5ca93201618a214ebc8283a64c8243fdcd50194001de88fd",
            "0fa5dc90e58b27eb696540c300728fd36951e81889258ddccc97128782ed67a6",
            "68c09061cf4c35a11937a275f2e2cfbc2e3feaa0ec204780df3a6cad2b390d9f",
            "d52ce32475c85f28bdef39fa5cfe462c806b2fb7610e61f32d588028c0695c1c",
        ],
    ),
];

#[test]
fn timed_prompts_equal_their_pinned_digests() {
    let tok = tokenizer();
    for (n, want) in TIMED_DIGESTS {
        let got: Vec<String> = (0..want.len())
            .map(|i| {
                let ids = timed_prompt(&tok, n, i).unwrap();
                assert_eq!(ids.len(), n);
                let mut h = Sha256::new();
                for id in &ids {
                    h.update(id.to_le_bytes());
                }
                hex::encode(h.finalize())
            })
            .collect();
        assert_eq!(got, want, "timed {n}");
    }
}
