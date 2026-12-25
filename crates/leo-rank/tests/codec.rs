//! The codec against the real tokenizer: token bytes equal what `tokenizers` decodes, the streaming decoder
//! concatenates to the full decode and holds back split characters, and raw encoding equals the Python reference
//! (tests/fixtures/chat_cases.json). Chat prompts are tests/chat.rs'.

use leo_rank::codec::TokCodec;
use leo_server::Codec;
use serde_json::Value;

#[allow(dead_code)]
mod common;

use common::tokenizer_path;
fn codec() -> TokCodec {
    TokCodec::from_file(&tokenizer_path(), vec![1]).unwrap()
}

/// tests/fixtures/chat_cases.json, recorded once from the Python reference: oMLX's DeepSeek-V4.1 encoding patch
/// (`omlx.patches.deepseek_v41.encoding`) with the `tokenizers` package (encode_messages arguments, prompt string
/// and token ids per chat case; parse_message_from_completion_text results per parse case).
fn fixtures() -> Value {
    serde_json::from_str(include_str!("fixtures/chat_cases.json")).unwrap()
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|i| i.as_u64().unwrap() as u32)
        .collect()
}

/// The streamed chunks of `ids` (pushes, then the flush), with the pending byte count after each push.
fn stream(c: &TokCodec, ids: &[u32]) -> (Vec<String>, Vec<usize>) {
    let mut d = c.decoder();
    let mut chunks = Vec::new();
    let mut pending = Vec::new();
    for &id in ids {
        chunks.push(d.push(id));
        pending.push(d.pending_bytes());
    }
    chunks.push(d.flush());
    assert_eq!(d.pending_bytes(), 0);
    (chunks, pending)
}

#[test]
fn every_token_decodes_to_its_bytes() {
    let c = codec();
    let tok = c.tokenizer();
    let mut checked = 0;
    for id in 0..130_000u32 {
        let b = c.token_bytes(id);
        let Ok(s) = std::str::from_utf8(&b) else {
            continue;
        };
        if b.is_empty() {
            continue;
        }
        assert_eq!(tok.decode(&[id]).unwrap(), s, "token {id}");
        checked += 1;
    }
    assert!(checked > 100_000, "only {checked} tokens checked");
}

#[test]
fn special_tokens_are_their_text() {
    let c = codec();
    assert_eq!(c.token_bytes(0), "<｜begin▁of▁sentence｜>".as_bytes());
    assert_eq!(c.token_bytes(1), "<｜end▁of▁sentence｜>".as_bytes());
    assert_eq!(c.eos_ids(), vec![1]);
    assert!(c.token_bytes(u32::MAX).is_empty());
}

#[test]
fn split_characters_are_held_back() {
    let c = codec();
    let tok = c.tokenizer();
    // A CJK character and an emoji, each encoded as tokens that split its UTF-8 bytes somewhere.
    for text in [
        "热海大滚锅 🌏 x",
        "你好，世界 🌏\n\n- item",
        "naïve café 😀😀",
        "👩‍👩‍👧‍👦 🧱🐉 龘 𠜎𠜱 한국어 ½",
    ] {
        let ids = tok.encode(text).unwrap();
        let (chunks, pending) = stream(&c, &ids);
        assert_eq!(chunks.concat(), text);
        assert_eq!(chunks.concat(), tok.decode(&ids).unwrap());
        assert!(chunks.iter().all(|s| !s.contains('\u{FFFD}')), "{chunks:?}");
        assert_eq!(chunks.last().unwrap(), "", "nothing is left for the flush");
        // The held-back bytes are exactly those not yet emitted.
        let mut emitted = 0;
        let mut fed = 0;
        for (i, &id) in ids.iter().enumerate() {
            fed += c.token_bytes(id).len();
            emitted += chunks[i].len();
            assert_eq!(pending[i], fed - emitted, "{text:?} token {i}");
        }
    }
    // A token holding a lone lead byte of a 3-byte character: pending until the rest arrives.
    let lead = (0..130_000u32)
        .find(|&id| c.token_bytes(id) == [0xe7])
        .or_else(|| {
            (0..130_000u32).find(|&id| c.token_bytes(id).len() == 1 && c.token_bytes(id)[0] >= 0xe0)
        })
        .expect("a lone lead-byte token");
    let mut d = c.decoder();
    assert_eq!(d.push(lead), "");
    assert_eq!(d.pending_bytes(), 1);
    assert_eq!(d.flush(), "\u{FFFD}");
    assert_eq!(tok.decode(&[lead]).unwrap(), "\u{FFFD}");
}

#[test]
fn fixture_and_random_streams_equal_full_decode() {
    let c = codec();
    let tok = c.tokenizer();
    let f = fixtures();
    let all: Vec<Vec<u32>> = f["chat"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|case| case.get("ids").map(ids))
        .collect();
    for ids in &all {
        let (chunks, _) = stream(&c, ids);
        assert!(chunks.iter().all(|s| !s.contains('\u{FFFD}')), "{chunks:?}");
        assert_eq!(chunks.concat(), tok.decode(ids).unwrap());
    }
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut below = |n: usize| {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        (x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as usize % n
    };
    // Random windows of the fixture ids, which may start or end inside a character.
    for _ in 0..300 {
        let ids = &all[below(all.len())];
        let start = below(ids.len());
        let end = start + 1 + below(ids.len() - start);
        let window = &ids[start..end];
        let (chunks, _) = stream(&c, window);
        assert_eq!(chunks.concat(), tok.decode(window).unwrap(), "{window:?}");
    }
    // Random ids: invalid byte runs decode as U+FFFD exactly as the full decode does.
    for _ in 0..200 {
        let ids: Vec<u32> = (0..64).map(|_| below(128_000) as u32).collect();
        let (chunks, _) = stream(&c, &ids);
        assert_eq!(chunks.concat(), tok.decode(&ids).unwrap(), "{ids:?}");
    }
}

/// `/v1/completions`' raw text: the reference prompts, special tokens spelled out, encode to the reference ids.
#[test]
fn raw_encoding_matches_the_reference() {
    let c = codec();
    let f = fixtures();
    let mut checked = 0;
    for case in f["chat"].as_array().unwrap() {
        let (Some(prompt), Some(want)) = (case["prompt"].as_str(), case.get("ids")) else {
            continue;
        };
        assert_eq!(c.encode(prompt).unwrap(), ids(want), "{}", case["name"]);
        checked += 1;
    }
    assert!(checked >= 40, "only {checked} chat cases checked");
}
