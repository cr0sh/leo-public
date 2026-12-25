//! What the server needs from the tokenizer for `/v1/completions`. leo-rank adapts the model's tokenizer to this
//! trait, so the server has no dependency on it and tests use a fake. Chat goes through [`crate::ChatFormat`].

/// Incremental detokenizer for one request: bytes of partial UTF-8 sequences are held back.
pub trait TokenDecoder: Send {
    /// Feed one token; returns the text that became complete (possibly empty).
    fn push(&mut self, token: u32) -> String;
    /// Bytes of an incomplete character currently held back.
    fn pending_bytes(&self) -> usize;
    /// End of stream; returns any text still held back.
    fn flush(&mut self) -> String;
}

pub trait Codec: Send + Sync {
    /// Encode a raw completion prompt.
    fn encode(&self, text: &str) -> Result<Vec<u32>, String>;
    /// Token ids that end generation (EOS and friends); passed to the engine as stop ids.
    fn eos_ids(&self) -> Vec<u32>;
    /// The bytes of one token, for logprobs (a token may be part of a UTF-8 character).
    fn token_bytes(&self, token: u32) -> Vec<u8>;
    fn decoder(&self) -> Box<dyn TokenDecoder>;
}
