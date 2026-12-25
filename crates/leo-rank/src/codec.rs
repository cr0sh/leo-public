//! The model's [`Tokenizer`], and [`TokCodec`]: the tokenizer as leo-server's `Codec`, with the byte-level token bytes
//! the server's logprobs and the streaming detokenizer need. Chat prompts are the chat format's ([`crate::chat`]);
//! `encode` is the raw text of `/v1/completions`, where special-token spellings in the text are matched as special
//! tokens (a raw prompt may spell out the template).
//!
//! DeepSeek-V4.1's tokenizer decodes with the GPT-2 byte-level decoder: a token's string maps char by char
//! through the byte↔unicode table; a token with a char outside the table (the special tokens) is its own
//! UTF-8. The text of ids is the lossy UTF-8 of their concatenated bytes, as `tokenizers` decodes it.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Result, anyhow};
use leo_server::{Codec, TokenDecoder};

/// The model's tokenizer (`tokenizer.json`).
pub struct Tokenizer {
    pub(crate) inner: Arc<tokenizers::Tokenizer>,
}

impl Tokenizer {
    pub fn from_file(path: &Path) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| anyhow!("loading {}: {e}", path.display()))?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Token ids of `text`, special tokens matched in place and none added (`add_special_tokens=False`): the raw
    /// text of `/v1/completions`, where a prompt may spell out the chat template's special tokens.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow!("encode: {e}"))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// The text of `ids`, special tokens included.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner
            .decode(ids, false)
            .map_err(|e| anyhow!("decode: {e}"))
    }
}

pub struct TokCodec {
    tok: Tokenizer,
    /// Token id → its bytes (empty for ids outside the vocab).
    bytes: Arc<Vec<Vec<u8>>>,
    eos: Vec<u32>,
}

impl TokCodec {
    /// The tokenizer of `tokenizer.json`; `eos` are the ids that end generation (the config's EOS).
    pub fn from_file(path: &Path, eos: Vec<u32>) -> Result<Self> {
        let tok = Tokenizer::from_file(path)?;
        let vocab = tok.inner.get_vocab(true);
        let n = vocab.values().max().map_or(0, |&m| m as usize + 1);
        let table = unicode_to_byte();
        let mut bytes = vec![Vec::new(); n];
        for (s, id) in vocab {
            bytes[id as usize] = token_string_bytes(&s, &table);
        }
        Ok(TokCodec {
            tok,
            bytes: Arc::new(bytes),
            eos,
        })
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tok
    }
}

impl Codec for TokCodec {
    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        self.tok.encode(text).map_err(|e| format!("{e:#}"))
    }

    fn eos_ids(&self) -> Vec<u32> {
        self.eos.clone()
    }

    fn token_bytes(&self, token: u32) -> Vec<u8> {
        self.bytes.get(token as usize).cloned().unwrap_or_default()
    }

    fn decoder(&self) -> Box<dyn TokenDecoder> {
        Box::new(ByteDecoder {
            bytes: self.bytes.clone(),
            pending: Vec::new(),
        })
    }
}

/// Streams the tokens' bytes as text, holding back a trailing incomplete UTF-8 character; invalid bytes become
/// U+FFFD as in a full decode, so the pushes and the flush concatenate to the full decode.
struct ByteDecoder {
    bytes: Arc<Vec<Vec<u8>>>,
    pending: Vec<u8>,
}

impl TokenDecoder for ByteDecoder {
    fn push(&mut self, token: u32) -> String {
        if let Some(b) = self.bytes.get(token as usize) {
            self.pending.extend_from_slice(b);
        }
        let n = complete_len(&self.pending);
        let text = String::from_utf8_lossy(&self.pending[..n]).into_owned();
        self.pending.drain(..n);
        text
    }

    fn pending_bytes(&self) -> usize {
        self.pending.len()
    }

    fn flush(&mut self) -> String {
        let text = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        text
    }
}

/// The length of `b` without a trailing incomplete (but so far valid) UTF-8 sequence.
fn complete_len(b: &[u8]) -> usize {
    let mut at = 0;
    loop {
        match std::str::from_utf8(&b[at..]) {
            Ok(_) => return b.len(),
            Err(e) => match e.error_len() {
                None => return at + e.valid_up_to(),
                Some(bad) => at += e.valid_up_to() + bad,
            },
        }
    }
}

/// A token string's bytes: through the byte-level table when every char is in it, else its own UTF-8
/// (`tokenizers`' ByteLevel decoder).
fn token_string_bytes(s: &str, table: &HashMap<char, u8>) -> Vec<u8> {
    s.chars()
        .map(|c| table.get(&c).copied())
        .collect::<Option<Vec<u8>>>()
        .unwrap_or_else(|| s.as_bytes().to_vec())
}

/// GPT-2's `bytes_to_unicode`, inverted: the printable bytes stand for themselves, the other bytes for
/// U+0100 onwards in byte order.
fn unicode_to_byte() -> HashMap<char, u8> {
    let printable = |b: u8| matches!(b, b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff);
    let mut next = 256u32;
    (0..=255u8)
        .map(|b| {
            let c = if printable(b) {
                char::from(b)
            } else {
                next += 1;
                char::from_u32(next - 1).expect("U+0100.. are chars")
            };
            (c, b)
        })
        .collect()
}
