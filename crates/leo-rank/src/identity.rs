//! `identity-<name>.json` and `regression-prompts-<name>.json`: bench records for cross-rank
//! and served-vs-bench comparisons.
//!
//! `{"config": "leo", "rank", "prefill_step", "prompts": [{"prompt", "prompt_tokens", "tokens", "logprob_hex",
//! "p50_ms", "dspark", "logprob_raw_hex"}]}`. `logprob_hex`: per generated token its logprob under the
//! EOS-biased logits, as the f32's little-endian bytes in hex. `logprob_raw_hex`: the same under the
//! unbiased logits, what the HTTP server reports. A DSpark config (`leo@d<K>`,
//! `bench --identity-config d<K>`) decodes as served, with no bias: both are then the unbiased logprob, the
//! tokens end at the first EOS (included), and `dspark` is the DSpark record (null for plain).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::bench::DsparkRecord;

/// The plain identity record's config name, also the timed runs' `config`; DSpark
/// configs are `leo@d<K>` (`bench::Mode::name`).
pub const CONFIG: &str = "leo";
/// Tokens generated per identity prompt (256, whatever `--tokens` says).
pub const IDENTITY_TOKENS: usize = 256;
/// Leo's prompt chunk rows (leo-model's `prefill::CHUNK`), the reference record's `prefill_step` field.
pub const PREFILL_STEP: usize = 4096;

/// The whole identity record of one rank.
#[derive(Clone, Debug, Serialize)]
pub struct Identity {
    pub config: String,
    pub rank: usize,
    pub prefill_step: usize,
    pub prompts: Vec<IdentityPrompt>,
}

/// One identity prompt's greedy continuation.
#[derive(Clone, Debug, Serialize)]
pub struct IdentityPrompt {
    pub prompt: String,
    pub prompt_tokens: usize,
    pub tokens: Vec<u32>,
    /// [`logprob_hex`] of each token's EOS-biased logprob (DSpark: unbiased).
    pub logprob_hex: Vec<String>,
    /// The median gap between generated tokens, first 3 dropped (`bench::stats`' p50); null with no gap left.
    pub p50_ms: Option<f64>,
    /// The DSpark record; null for plain decode.
    pub dspark: Option<DsparkRecord>,
    /// [`logprob_hex`] of each token's unbiased logprob.
    pub logprob_raw_hex: Vec<String>,
}

impl IdentityPrompt {
    /// From the run's tokens and logprobs (`logprob_hex`'s and raw, one per token), with no DSpark record.
    pub fn new(
        prompt: String,
        prompt_tokens: usize,
        tokens: Vec<u32>,
        biased: &[f32],
        raw: &[f32],
        p50_ms: Option<f64>,
    ) -> Self {
        IdentityPrompt {
            prompt,
            prompt_tokens,
            tokens,
            logprob_hex: biased.iter().copied().map(logprob_hex).collect(),
            p50_ms,
            dspark: None,
            logprob_raw_hex: raw.iter().copied().map(logprob_hex).collect(),
        }
    }
}

impl Identity {
    /// What must be bit-identical on every rank: the config, per prompt its name, tokens and both logprobs' bits,
    /// in order.
    pub fn digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(self.config.as_bytes());
        h.update([0]);
        for p in &self.prompts {
            h.update(p.prompt.as_bytes());
            h.update([0]);
            for t in &p.tokens {
                h.update(t.to_le_bytes());
            }
            for x in p.logprob_hex.iter().chain(&p.logprob_raw_hex) {
                h.update(x.as_bytes());
            }
        }
        h.finalize().into()
    }

    /// Writes one line to `<dir>/<kind>-<config>.json` (`kind`: `identity` or `regression-prompts`).
    pub fn write(&self, dir: &Path, kind: &str) -> Result<PathBuf> {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let path = dir.join(format!("{kind}-{}.json", self.config));
        std::fs::write(&path, serde_json::to_string(self)?)
            .with_context(|| format!("writing {}", path.display()))?;
        Ok(path)
    }
}

/// `x`'s little-endian f32 bytes in hex: numpy's `np.float32(x).tobytes().hex()`.
pub fn logprob_hex(x: f32) -> String {
    hex::encode(x.to_le_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::Mode;

    #[test]
    fn logprob_hex_is_numpy_tobytes() {
        // struct.pack('<f', x).hex() in Python.
        assert_eq!(logprob_hex(1.0), "0000803f");
        assert_eq!(logprob_hex(-1.5), "0000c0bf");
        assert_eq!(logprob_hex(0.1), "cdcccc3d");
        assert_eq!(logprob_hex(0.0), "00000000");
        assert_eq!(logprob_hex(-0.0), "00000080");
    }

    fn sample() -> Identity {
        Identity {
            config: CONFIG.into(),
            rank: 1,
            prefill_step: PREFILL_STEP,
            prompts: vec![IdentityPrompt::new(
                "fixed128".into(),
                128,
                vec![7, 9],
                &[-0.5, 0.0],
                &[-0.25, 0.0],
                Some(11.5),
            )],
        }
    }

    /// A `leo@d5` record as `bench --identity-config d5` writes it: unbiased logprobs in both fields, ended at EOS
    /// (token 1), the DSpark record.
    fn dspark_sample() -> Identity {
        let mut p = IdentityPrompt::new(
            "stage0-factual".into(),
            20,
            vec![7, 9, 1],
            &[-0.25, 0.0, -1.5],
            &[-0.25, 0.0, -1.5],
            None,
        );
        p.dspark = Some(DsparkRecord {
            steps: vec![(6, 0, None)],
            tokens_per_step: 1.0,
            accept: vec![Some(0.0), None, None, None, None],
            depths: Vec::new(),
        });
        Identity {
            config: Mode::DSpark(5).name(),
            rank: 0,
            prefill_step: PREFILL_STEP,
            prompts: vec![p],
        }
    }

    #[test]
    fn identity_json_has_the_reference_schema() {
        let v: serde_json::Value = serde_json::to_value(sample()).unwrap();
        assert_eq!(
            v,
            serde_json::json!({
                "config": "leo", "rank": 1, "prefill_step": 4096,
                "prompts": [{"prompt": "fixed128", "prompt_tokens": 128, "tokens": [7, 9],
                             "logprob_hex": ["000000bf", "00000000"], "p50_ms": 11.5, "dspark": null,
                             "logprob_raw_hex": ["000080be", "00000000"]}]
            })
        );
        let v: serde_json::Value = serde_json::to_value(dspark_sample()).unwrap();
        assert_eq!(
            v,
            serde_json::json!({
                "config": "leo@d5", "rank": 0, "prefill_step": 4096,
                "prompts": [{"prompt": "stage0-factual", "prompt_tokens": 20, "tokens": [7, 9, 1],
                             "logprob_hex": ["000080be", "00000000", "0000c0bf"], "p50_ms": null,
                             "dspark": {"steps": [[6, 0, null]], "tokens_per_step": 1.0,
                                        "accept": [0.0, null, null, null, null]},
                             "logprob_raw_hex": ["000080be", "00000000", "0000c0bf"]}]
            })
        );
    }

    #[test]
    fn digest_sees_config_tokens_and_logprob_bits() {
        let a = sample();
        let mut b = sample();
        assert_eq!(a.digest(), b.digest());
        b.prompts[0].logprob_raw_hex[1] = logprob_hex(-0.0);
        assert_ne!(a.digest(), b.digest());
        let mut c = sample();
        c.prompts[0].tokens[0] = 8;
        assert_ne!(a.digest(), c.digest());
        let mut d = sample();
        d.config = "leo@d5".into();
        assert_ne!(a.digest(), d.digest());
    }

    #[test]
    fn write_names_the_file_after_the_kind_and_config() {
        let dir = std::env::temp_dir().join(format!("leo-identity-test-{}", std::process::id()));
        let path = sample().write(&dir, "identity").unwrap();
        assert_eq!(path, dir.join("identity-leo.json"));
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains('\n'));
        let back: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(back["prompts"][0]["tokens"], serde_json::json!([7, 9]));
        let d = dspark_sample();
        assert_eq!(
            d.write(&dir, "regression-prompts").unwrap(),
            dir.join("regression-prompts-leo@d5.json")
        );
        assert_eq!(
            d.write(&dir, "identity").unwrap(),
            dir.join("identity-leo@d5.json")
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
