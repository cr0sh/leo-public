//! The context-copy proposer against oMLX's (`tests/fixtures/context_copy.json`, recorded once
//! from oMLX's Python proposer): every session's calls replayed on a fresh
//! `ContextCopy`, every `extend`'s rebuilt flag and every proposal equal.

use leo_model::dspark::copy::ContextCopy;
use serde_json::Value;

fn u32s(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

#[test]
fn context_copy_matches_omlx() {
    let p = leo_paths::source_root().join("crates/leo-model/tests/fixtures/context_copy.json");
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    let c = &doc["constants"];
    assert_eq!(
        (
            c["MAX_MATCH"].as_u64(),
            c["ENTER_MATCH"].as_u64(),
            c["MIN_COPY"].as_u64(),
            c["CANDIDATES"].as_u64(),
            c["MISSES_BEFORE_QUIET"].as_u64(),
            c["QUIET_CYCLES"].as_u64(),
            c["NARROW_COPY"].as_u64(),
            c["KEY_BITS"].as_u64(),
        ),
        (
            Some(64),
            Some(12),
            Some(2),
            Some(32),
            Some(4),
            Some(8),
            Some(7),
            Some(20)
        ),
        "the fixture's constants"
    );
    let (mut proposals, mut copies) = (0, 0);
    for s in doc["sessions"].as_array().unwrap() {
        let name = s["name"].as_str().unwrap();
        let mut cc = ContextCopy::new();
        let mut history: Vec<u32> = vec![];
        for (i, op) in s["ops"].as_array().unwrap().iter().enumerate() {
            let at = format!("{name} op {i}");
            match op["op"].as_str().unwrap() {
                "extend" => {
                    if !op["history"].is_null() {
                        history = u32s(&op["history"]);
                    }
                    let committed = u32s(&op["committed"]);
                    let rebuilt = cc.extend(&history, &committed);
                    assert_eq!(rebuilt, op["rebuilt"].as_bool().unwrap(), "{at} rebuilt");
                    history.extend(&committed);
                }
                "propose" => {
                    let got = cc.propose(op["limit"].as_i64().unwrap());
                    assert_eq!(got, u32s(&op["tokens"]), "{at} proposal");
                    proposals += 1;
                    copies += usize::from(!got.is_empty());
                }
                "observe" => cc.observe(
                    op["accepted"].as_u64().unwrap() as usize,
                    op["drafted"].as_u64().unwrap() as usize,
                ),
                o => panic!("{at}: op {o}"),
            }
        }
    }
    assert!(
        proposals > 1000 && copies > 300,
        "{proposals} proposals, {copies} copies"
    );
}

/// The driver's rule: only a copy of exactly `depth` tokens, and none without room for depth + 1 more tokens.
#[test]
fn drafts_need_a_full_block() {
    let base: Vec<u32> = (100..140).collect();
    let mut history = base.clone();
    history.extend(200..210);
    history.extend(&base[..20]);
    let mut cc = ContextCopy::new();
    assert_eq!(cc.drafts(&history, &[], 100, 5), Some((120..125).collect()));
    let mut cc = ContextCopy::new();
    assert_eq!(cc.drafts(&history, &[], 6, 5), Some((120..125).collect()));
    let mut cc = ContextCopy::new();
    assert_eq!(cc.drafts(&history, &[], 5, 5), None);
    let mut cc = ContextCopy::new();
    assert_eq!(cc.drafts(&history, &[], 100, 8), None);
}
