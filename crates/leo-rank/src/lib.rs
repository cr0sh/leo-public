#![deny(clippy::print_stdout, clippy::print_stderr)]
//! One rank of the Leo runtime: its launch env, the model as the engine drives it, the tokenizer codec,
//! serving mode, and the `regression` and `bench` commands. [`run`] is the `leo-rank` command line (the `leo` executable's
//! `leo-rank` applet).

mod cli;
mod failtest;
mod jaccl_bench;
mod lease;
#[cfg(test)]
mod long_prompts;
mod steady;
mod storage_bench;
mod table_cache;

pub mod bench;
pub mod chat;
pub mod codec;
pub mod drain;
pub mod env;
pub mod identity;
pub mod nll;
pub mod prefix;
pub mod probe;
pub mod prompts;
pub mod rank;
pub mod regression;
pub mod resources;
pub mod scoring;
pub mod serve;
pub mod stop;
pub mod verify_moe;
pub mod vision_admit;
pub mod vision_choice;
pub mod vision_encoder;

pub use cli::run;
