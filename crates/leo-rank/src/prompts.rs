//! Bench prompts: one user message each, rendered by the serving path's [`DeepseekV41Chat`]
//! (plain chat, default options).
//!
//! - Timed runs: a fresh prompt of exactly `--prompt-tokens` tokens per run, nonce [`timed_nonce`].
//! - Identity: the 3 Stage 0 prompts ([`STAGE0`]) and fixed-nonce prompts of [`IDENTITY_LENGTHS`] tokens
//!   ([`identity_prompts`]).

use anyhow::{Result, bail};
use sha2::{Digest, Sha256};

use crate::chat::DeepseekV41Chat;

/// `omlx:scripts/dsv41_tp_prompts.json`: the Stage 0 prompts (name, user message), in file order.
pub const STAGE0: [(&str, &str); 3] = [
    (
        "factual",
        "What is the capital of France? Answer in one short sentence.",
    ),
    (
        "reasoning",
        "A box has 3 red balls and 5 blue balls. Two blue balls are removed, then 4 red balls are added. How many \
         balls are now in the box? Explain briefly.",
    ),
    (
        "code",
        "Write a Python function named sum_even(numbers) that returns the sum of the even integers in numbers. \
         Include one short example. Return only a Python code block.",
    ),
];

/// The lengths of the fixed-nonce identity prompts.
pub const IDENTITY_LENGTHS: [usize; 2] = [128, 2048];

/// Fixed identity nonce prefix (`<prefix><n>`) used in the `golden_fixed*` cases of tests/fixtures/chat_cases.json.
pub const IDENTITY_NONCE_PREFIX: &str = "kent-identity-";

/// The seed of the timed runs' nonces. (Timings measured before 2026-12-03 used another seed, so their prompts
/// differ in the nonce.)
pub const TIMED_SEED: &str = "leo-timed";

/// The repeated units `build_prompt_ids` tries, in order.
const UNITS: [&str; 4] = [" a", " 1", "\nx", "x"];
const SUFFIX: &str = "\nNow write a detailed essay of at least 600 words about ocean exploration.";

/// Token ids of `content` as one user message, plain chat, default options.
pub fn chat_ids(chat: &DeepseekV41Chat, content: &str) -> Result<Vec<u32>> {
    chat.user_chat_ids(content)
}

/// Token ids of a chat prompt of exactly `target` tokens: `"<nonce>\nContext:\n"`,
/// a unit repeated, and the essay instruction; per unit a binary search for the shortest repetition count that
/// reaches `target`, then a scan of ±8 around it for an exact fit.
pub fn build_prompt_ids(chat: &DeepseekV41Chat, target: usize, nonce: &str) -> Result<Vec<u32>> {
    let prefix = format!("{nonce}\nContext:\n");
    let enc =
        |unit: &str, reps: usize| chat_ids(chat, &format!("{prefix}{}{SUFFIX}", unit.repeat(reps)));
    if enc("", 0)?.len() > target {
        bail!("target {target} is shorter than the nonce, instruction and chat template");
    }
    for unit in UNITS {
        let (mut low, mut high) = (0, target * 2);
        while low < high {
            let middle = (low + high) / 2;
            if enc(unit, middle)?.len() < target {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        for reps in low.saturating_sub(8)..=low + 8 {
            let ids = enc(unit, reps)?;
            if ids.len() == target {
                return Ok(ids);
            }
        }
    }
    bail!("cannot construct exactly {target} templated tokens")
}

/// The nonce of timed run `index` with prompts of `prompt_tokens` tokens: the first 32 hex chars of
/// `sha256("<TIMED_SEED>:<prompt_tokens>:<index>")`.
pub fn timed_nonce(prompt_tokens: usize, index: usize) -> String {
    let h = hex::encode(Sha256::digest(format!(
        "{TIMED_SEED}:{prompt_tokens}:{index}"
    )));
    h[..32].to_string()
}

/// The prompt of timed run `index`: exactly `prompt_tokens` tokens, nonce [`timed_nonce`].
pub fn timed_prompt(
    chat: &DeepseekV41Chat,
    prompt_tokens: usize,
    index: usize,
) -> Result<Vec<u32>> {
    build_prompt_ids(chat, prompt_tokens, &timed_nonce(prompt_tokens, index))
}

/// The 5 identity prompts (name, ids): `stage0-<name>` for [`STAGE0`], then
/// `fixed<n>` for [`IDENTITY_LENGTHS`] (nonce [`IDENTITY_NONCE_PREFIX`]`<n>`).
pub fn identity_prompts(chat: &DeepseekV41Chat) -> Result<Vec<(String, Vec<u32>)>> {
    let mut out = Vec::new();
    for (name, text) in STAGE0 {
        out.push((format!("stage0-{name}"), chat_ids(chat, text)?));
    }
    for n in IDENTITY_LENGTHS {
        out.push((
            format!("fixed{n}"),
            build_prompt_ids(chat, n, &format!("{IDENTITY_NONCE_PREFIX}{n}"))?,
        ));
    }
    Ok(out)
}
