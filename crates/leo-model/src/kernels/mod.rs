//! Kernel call definitions for model stages.

pub(crate) mod attn;
pub(crate) mod batch_window;
#[cfg(test)]
pub(crate) mod census;
pub(crate) mod def;
pub(crate) mod draft_list;
pub(crate) mod draft_stage;
pub(crate) mod dspark_draft;
pub(crate) mod dspark_verify;
pub(crate) mod engram;
pub(crate) mod engram_gate;
pub(crate) mod ffn;
pub(crate) mod hc;
pub(crate) mod index;
pub(crate) mod index_ragged;
pub(crate) mod moe_grouped;
pub(crate) mod moe_rows;
pub(crate) mod prefill_attn;
pub(crate) mod prefill_ffn;
pub(crate) mod prefill_router;
pub(crate) mod prefill_routes;
pub(crate) mod sampler;
pub(crate) mod verify_mq;
