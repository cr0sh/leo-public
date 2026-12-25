//! The served-identity client: Leo's HTTP API against `leo-rank bench`, bit for bit; the live chat
//! checks (`thinking_request`, `tool_call_round_trip`); sampled serving (`sampled_request` per decode config,
//! `sampled_speed`); several requests in flight (`concurrent_equals_bench`, `concurrent_speed`, `cancel_under_load`,
//! `concurrent_prefix_hits`, `preempt_under_load`; tools/concurrency-session.sh and tools/batching-session.sh).
//! Streamed answers are compared as their concatenated text and per-token logprob sequence, never chunk by chunk.
//!
//! Normal `cargo test` (one Mac, no GPU): `client_against_fake_server` (the client and the comparator, both rules,
//! against leo-server's router over a fake engine), `concurrent_client_against_fake_server` (the concurrent client
//! over the same) and `served_prompts_reconstruct` (every identity and regression prompt's chat round trip).
//!
//! The `#[ignore]` tests run against a live `leoctl serve`, only from the acceptance runs (docs/ops.md §8; under
//! `leoctl acquire` on the lock host). Environment:
//! - `LEO_E2E_URL`: the server, `ip:port` or `http://ip:port[/v1]` (default `http://127.0.0.1:18080`, the serve
//!   forward);
//! - `LEO_E2E_CONFIG`: the reference config the launch serves (default `leo`, plain; `leo@d5` for the default
//!   launch, `leo@d1` for `--decode d1`): the files `identity-<cfg>.json` / `regression-prompts-<cfg>.json` and the workload
//!   records of that config. Plain references are EOS-biased, so a served answer is a prefix
//!   of them ([`compare`]'s prefix rule); DSpark references (`bench --identity-config d<K>`) are decoded as served,
//!   so a served answer equals them exactly (the exact rule);
//! - `LEO_E2E_BENCH`: the run dir of `bench --identity --regression-prompts` (`rank{0,1}/{identity,regression-prompts}-<cfg>.json`) and of
//!   its timed 128-token runs (`rank0/runs.jsonl`); `LEO_E2E_BENCH_2K` (optional: http_speed skips 2K without it):
//!   a timed 2K bench run dir;
//! - `LEO_E2E_LONG=1`: http_speed also measures TTFT at 16K and 128K;
//! - `LEO_E2E_WORKLOADS`: the workload prompts (`workloads.jsonl`); `LEO_E2E_BENCH_WORK`: the run dir of the same
//!   bench's `--prompts-jsonl` records (`rank{0,1}/prompts.jsonl`, config `<cfg>`, `--prompts-tokens 512`);
//! - `LEO_E2E_SAMPLED`: a directory of the sampled request's records, one per config (`sampled-<cfg>.json`: written
//!   by the first launch of that config, compared by the next);
//! - `LEO_E2E_KILL=0|1`, `LEO_E2E_KILL_LABEL`, `LEO_E2E_KILL_IDLE=1`: peer_kill's rank, launch label, idle mode;
//! - `LEO_E2E_PROSE_OUT`: where `prose_workload` (no server) writes `sampled_speed`'s prose prompts as a workload;
//! - `LEO_E2E_SPEED_SETTINGS`, `LEO_E2E_SPEED_TOKENS`, `LEO_E2E_SPEED_N`: optional knobs for `sampled_speed`
//!   (comma-separated subset of `thinking,t0.6,t0.7`, max tokens default 512, prompts per group `N` or `set=n,...`);
//! - `LEO_E2E_STREAMS`: `concurrent_equals_bench`'s concurrent clients (default 4); `LEO_E2E_SPEED_STREAMS`
//!   (default `1,2,4,6`), `LEO_E2E_SPEED_SETS` (default `code,gsm8k,thinking`), `LEO_E2E_THINK_TOKENS` (default
//!   1024): `concurrent_speed`'s stream counts, sets and thinking `max_tokens`;
//!   The `mix` set interleaves code, GSM8K and thinking prompts.
//! - `LEO_E2E_VERIFY_SETS` (default `code,prose`), `LEO_E2E_VERIFY_STREAMS` (default `1,4`), `LEO_E2E_VERIFY_TOKENS`
//!   (default 128), `LEO_E2E_VERIFY_WAVES` (default 1): `verify_moe_cells`' thinking-mode cells (docs/dspark.md §13);
//! - `LEO_E2E_ARRIVALS`: `closed` (default, refill slots as they free up) or `burst` (barrier rounds);
//! - `LEO_E2E_CONCURRENT_MAX_TOKENS`: optional lower token cap for `concurrent_speed` and `staggered_join`
//!   when collecting bounded timelines;
//! - `LEO_E2E_EXACT=0`: report concurrent divergence instead of requiring bit equality in batched serving;
//!   both cancel survivors must still complete with valid usage and finish reasons. The lone follow-up is exact.
//! - `LEO_E2E_PREFIX_REF`: a directory of `concurrent_prefix_hits`' cold answers (`shared-prefix-<cfg>.json`: written
//!   on a launch with the prefix cache off, compared on one with it on);
//! - `LEO_E2E_DRAIN_PID`, `LEO_E2E_DRAIN_GRACE_S`: `preempt_under_load`'s launcher PID (as recorded by the session)
//!   and the launch's `--drain-grace`;
//! - `LEO_E2E_OUT`: the append-only JSON-lines results file.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::net::SocketAddr;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use leo_engine::{CheckedSubmit, Engine, Event, FinishReason, Request, Submission};
use leo_rank::chat::DeepseekV41Chat;
use leo_rank::{bench, codec::TokCodec, identity, prompts, regression};
use leo_server::{Codec, ServerConfig};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc::unbounded_channel;

mod client;
#[allow(dead_code)]
mod common;

use common::tokenizer_path;

use client::{Client, Sse, env_path, server_addr, server_url};
const MODEL: &str = "deepseek-v4.1-flash";
const CHAT: &str = "/v1/chat/completions";
const COMPLETION: &str = "/v1/completions";
const COUNT: usize = identity::IDENTITY_TOKENS;
/// The model's EOS id (`eos_token_id` in config.json; `served_prompts_reconstruct` checks the token): a DSpark
/// reference ends with it when its decode stopped there, and the server never reports it.
const EOS: u32 = 1;
/// Workload prompts per set and their token budget.
const WORK_SETS: [&str; 3] = ["gsm8k", "humaneval", "mbpp"];
const WORK_LIMIT: usize = 20;
const WORK_TOKENS: usize = 512;
const IO_TIMEOUT: Duration = Duration::from_secs(180);
/// Peer-kill gate: the transport's spin bound (TpConfig: 6e6 polls, about 2 s) plus 1 s for the survivor's
/// exit and the launcher's status write (measured 0.97-1.83 s from kill to both ranks ended).
const PEER_LIMIT: Duration = Duration::from_secs(3);
/// How long peer_kill keeps observing past the gate, so a miss still records its time.
const PEER_OBSERVE: Duration = Duration::from_secs(15);

/// Rank 0's text side: the codec (raw text, token bytes, decoding) and the chat format (chat prompts).
struct Text {
    codec: TokCodec,
    chat: DeepseekV41Chat,
}

fn text() -> Result<Text> {
    Ok(Text {
        codec: TokCodec::from_file(&tokenizer_path(), vec![])?,
        chat: DeepseekV41Chat::from_file(&tokenizer_path(), EOS)?,
    })
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_slice(&fs::read(path).with_context(|| format!("reading {}", path.display()))?)
        .with_context(|| format!("parsing {}", path.display()))
}

fn record(v: Value) -> Result<()> {
    println!("{v}");
    writeln!(
        OpenOptions::new()
            .append(true)
            .create(true)
            .open(env_path("LEO_E2E_OUT")?)?,
        "{v}"
    )?;
    Ok(())
}

fn live_client() -> Result<Client> {
    Ok(Client::new(
        server_addr(&server_url())?,
        IO_TIMEOUT,
        IO_TIMEOUT,
    ))
}

#[derive(Debug, PartialEq)]
struct TokenLogprob(Vec<u8>, u32);

#[derive(Debug, Default)]
struct Served {
    id: Option<String>,
    text: String,
    tokens: Vec<TokenLogprob>,
    finish: String,
    usage: Option<(usize, usize)>,
    /// `usage.prompt_tokens_details.cached_tokens`, when the usage has it.
    cached: Option<u64>,
    stamps: Vec<Instant>,
}

impl Served {
    fn add(&mut self, v: &Value, at: Instant) -> Result<()> {
        if let Some(id) = v["id"].as_str() {
            match &self.id {
                Some(previous) => ensure!(previous == id, "response ID changed within the stream"),
                None => self.id = Some(id.to_owned()),
            }
        }
        ensure!(v.get("error").is_none(), "server error: {}", v["error"]);
        if v["usage"].is_object() {
            let p = serde_json::from_value(v["usage"]["prompt_tokens"].clone())?;
            let n = serde_json::from_value(v["usage"]["completion_tokens"].clone())?;
            ensure!(
                v["usage"]["total_tokens"] == p + n,
                "bad usage: {}",
                v["usage"]
            );
            ensure!(self.usage.replace((p, n)).is_none(), "duplicate usage");
            self.cached = v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64();
        }
        let choices = v["choices"].as_array().context("missing choices")?;
        let [choice] = choices.as_slice() else {
            ensure!(
                choices.is_empty() && v["usage"].is_object(),
                "bad choices: {choices:?}"
            );
            return Ok(());
        };
        let text = [
            &choice["message"]["content"],
            &choice["delta"]["content"],
            &choice["text"],
        ]
        .into_iter()
        .find_map(Value::as_str)
        .context("missing response text")?;
        self.text.push_str(text);
        if let Some(reason) = choice["finish_reason"].as_str() {
            ensure!(self.finish.is_empty(), "duplicate finish");
            self.finish = reason.into();
        }
        let lp = &choice["logprobs"];
        let before = self.tokens.len();
        let bits = |j: &Value| -> Result<u32> {
            Ok((j.as_f64().context("missing logprob")? as f32).to_bits())
        };
        if let Some(xs) = lp["content"].as_array() {
            for x in xs {
                self.tokens.push(TokenLogprob(
                    serde_json::from_value(x["bytes"].clone())?,
                    bits(&x["logprob"])?,
                ));
            }
        } else if !lp.is_null() {
            let ts = lp["tokens"]
                .as_array()
                .context("missing completion tokens")?;
            let ps = lp["token_logprobs"]
                .as_array()
                .context("missing completion logprobs")?;
            ensure!(ts.len() == ps.len(), "completion logprob count differs");
            for (t, p) in ts.iter().zip(ps) {
                self.tokens.push(TokenLogprob(
                    t.as_str()
                        .context("missing token text")?
                        .as_bytes()
                        .to_vec(),
                    bits(p)?,
                ));
            }
        }
        self.stamps
            .resize(self.stamps.len() + self.tokens.len() - before, at);
        Ok(())
    }
}

fn stream_read(s: &mut Sse, limit: Option<usize>) -> Result<Served> {
    stream_continue(s, Served::default(), limit)
}

/// Reads on from `out` (what `s` gave so far) to `[DONE]`, or to `limit` tokens in all.
fn stream_continue(s: &mut Sse, mut out: Served, limit: Option<usize>) -> Result<Served> {
    while let Some((at, data)) = s.next()? {
        if data == "[DONE]" {
            ensure!(limit.is_none(), "stream finished before {limit:?} tokens");
            ensure!(
                out.usage.is_some() && !out.finish.is_empty(),
                "incomplete SSE result"
            );
            return Ok(out);
        }
        out.add(&serde_json::from_str(&data)?, at)?;
        if limit.is_some_and(|n| out.tokens.len() >= n) {
            return Ok(out);
        }
    }
    bail!("SSE ended without [DONE]");
}

fn chat_content(t: &Text, ids: &[u32]) -> Result<Option<String>> {
    const MARKER: &str = "<<BODY>>";
    let tok = t.codec.tokenizer();
    let (template, _) = t
        .chat
        .render(&json!({"messages": [{"role": "user", "content": MARKER}]}))?;
    let (head, tail) = template
        .split_once(MARKER)
        .context("chat template omitted content")?;
    let head = tok.encode(head)?;
    let tail = tok.encode(tail)?;
    let Some(body) = ids
        .strip_prefix(head.as_slice())
        .and_then(|s| s.strip_suffix(tail.as_slice()))
    else {
        return Ok(None);
    };
    let text = tok.decode(body)?;
    Ok((prompts::chat_ids(&t.chat, &text)? == ids).then_some(text))
}

fn request(t: &Text, ids: &[u32], max: usize, raw: bool) -> Result<(&'static str, Value)> {
    let mut body = json!({"model": MODEL, "temperature": 0, "max_tokens": max});
    if !raw && let Some(content) = chat_content(t, ids)? {
        body["messages"] = json!([{"role": "user", "content": content}]);
        body["logprobs"] = json!(true);
        Ok((CHAT, body))
    } else {
        body["prompt"] = json!(ids);
        body["logprobs"] = json!(1);
        Ok((COMPLETION, body))
    }
}

fn streaming(mut body: Value) -> Value {
    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage": true});
    body
}

fn full(c: Client, path: &str, body: &Value) -> Result<Served> {
    let mut s = Served::default();
    s.add(&c.json(path, Some(body))?, Instant::now())?;
    Ok(s)
}

#[derive(Deserialize, PartialEq, Debug, Clone)]
struct Golden {
    prompt: String,
    prompt_tokens: usize,
    tokens: Vec<u32>,
    logprob_hex: Vec<String>,
    logprob_raw_hex: Vec<String>,
}

#[derive(Deserialize)]
struct GoldenFile {
    rank: usize,
    prompts: Vec<Golden>,
}

fn references(file: &str) -> Result<Vec<Golden>> {
    let base = env_path("LEO_E2E_BENCH")?;
    let a: GoldenFile = read_json(&base.join("rank0").join(file))?;
    let b: GoldenFile = read_json(&base.join("rank1").join(file))?;
    ensure!(
        (a.rank, b.rank) == (0, 1) && a.prompts == b.prompts,
        "bench ranks differ in {file}"
    );
    Ok(a.prompts)
}

/// The reference config the launch serves (`LEO_E2E_CONFIG`, default `leo`).
fn config() -> String {
    std::env::var("LEO_E2E_CONFIG").unwrap_or_else(|_| identity::CONFIG.into())
}

/// Whether references of `config` take the exact rule: DSpark ones (`leo@d<K>`) decode as served.
fn exact(config: &str) -> bool {
    config != identity::CONFIG
}

/// Served output against a bench reference, per token its bytes and logprob bits, then text and usage. Both APIs
/// omit ids; legacy completions expose lossy per-token strings rather than bytes, so those are compared, plus the
/// whole decoded text. `max` is the request's `max_tokens`.
/// - Prefix rule (plain references, EOS-biased: HTTP has no ignore_eos): all the reference's
///   tokens with `finish: length`, or a natural EOS ends an exact prefix with `finish: stop`.
/// - Exact rule (`exact`; references decoded as served, ending at their first EOS, which the server never reports):
///   a reference ending with EOS is served without it and `finish: stop`; else all of it (`max` tokens) with
///   `finish: length`.
fn compare(
    s: &Served,
    g: &Golden,
    codec: &TokCodec,
    path: &str,
    max: usize,
    exact: bool,
) -> Result<()> {
    let n = s.tokens.len();
    ensure!(
        g.logprob_raw_hex.len() == g.tokens.len(),
        "incomplete bench logprobs"
    );
    let finish_ok = if exact {
        match g.tokens.split_last() {
            Some((&EOS, body)) => s.finish == "stop" && n == body.len(),
            _ => s.finish == "length" && n == g.tokens.len() && n == max,
        }
    } else {
        let all = g.tokens.len();
        (s.finish == "length" && n == all) || (s.finish == "stop" && n < all)
    };
    ensure!(
        finish_ok,
        "{}: unexpected finish {:?}, {n} tokens served, reference {} tokens (last {:?}), max {max}, exact {exact}",
        g.prompt,
        s.finish,
        g.tokens.len(),
        g.tokens.last()
    );
    ensure!(
        s.usage == Some((g.prompt_tokens, n)),
        "{}: unexpected usage {:?}, wanted ({}, {n})",
        g.prompt,
        s.usage,
        g.prompt_tokens
    );
    for (i, (got, &id)) in s.tokens.iter().zip(&g.tokens).enumerate() {
        let mut bytes = codec.token_bytes(id);
        if path == COMPLETION {
            bytes = String::from_utf8_lossy(&bytes).as_bytes().to_vec();
        }
        let lp = hex::encode(got.1.to_le_bytes());
        ensure!(
            got.0 == bytes && lp == g.logprob_raw_hex[i],
            "{} token {i} (bench id {id}): served bytes {:?} lp {}, bench bytes {:?} lp {}",
            g.prompt,
            got.0,
            lp,
            bytes,
            g.logprob_raw_hex[i]
        );
    }
    ensure!(
        s.text == codec.tokenizer().decode(&g.tokens[..n])?,
        "{}: decoded text differs",
        g.prompt
    );
    Ok(())
}

fn ready(c: Client) -> Result<()> {
    let v = c.json("/v1/models", None)?;
    ensure!(
        v["data"]
            .as_array()
            .context("missing model list")?
            .iter()
            .any(|m| m["id"] == MODEL),
        "missing {MODEL} in {v}"
    );
    Ok(())
}

#[test]
fn served_prompts_reconstruct() -> Result<()> {
    let t = &text()?;
    let codec = &t.codec;
    let mut inputs = prompts::identity_prompts(&t.chat)?;
    inputs.extend(regression::prompts()?);
    for (name, ids) in &inputs {
        ensure!(
            chat_content(t, ids)?.is_some(),
            "{name} cannot round-trip via chat"
        );
    }
    ensure!(
        codec.token_bytes(EOS) == "<｜end▁of▁sentence｜>".as_bytes(),
        "token {EOS} is not the model's EOS"
    );
    Ok(())
}

/// Send one request at a time. Even on a batching-enabled launch, these all exercise the exact B=1 path.
#[test]
#[ignore = "two-Mac live serving under leoctl acquire"]
fn served_equals_bench() -> Result<()> {
    let c = live_client()?;
    ready(c)?;
    let t = &text()?;
    let codec = &t.codec;
    let identity = prompts::identity_prompts(&t.chat)?;
    let regression = regression::prompts()?;
    let cfg = config();
    let exact = exact(&cfg);
    let mut failures = Vec::new();
    for (inputs, file) in [
        (&identity, format!("identity-{cfg}.json")),
        (&regression, format!("regression-prompts-{cfg}.json")),
    ] {
        let refs = references(&file)?;
        ensure!(
            refs.len() == inputs.len(),
            "unexpected prompt count in {file}"
        );
        for ((name, ids), g) in inputs.iter().zip(&refs) {
            // Plain: all COUNT tokens (EOS biased away); DSpark: up to COUNT, ending at the first EOS.
            let eos_at = g.tokens.iter().position(|&x| x == EOS);
            let length_ok = if exact {
                match eos_at {
                    Some(i) => i + 1 == g.tokens.len() && g.tokens.len() <= COUNT,
                    None => g.tokens.len() == COUNT,
                }
            } else {
                g.tokens.len() == COUNT
            };
            ensure!(
                g.prompt == *name && g.prompt_tokens == ids.len() && length_ok,
                "wrong reference metadata for {name} in {file}"
            );
            for raw in [false, true]
                .into_iter()
                .filter(|raw| !raw || name == "fixed128")
            {
                let (path, body) = request(t, ids, COUNT, raw)?;
                for stream in [false, true] {
                    let check = (|| -> Result<Served> {
                        let s = if stream {
                            stream_read(&mut c.stream(path, &streaming(body.clone()))?, None)?
                        } else {
                            full(c, path, &body)?
                        };
                        compare(&s, g, codec, path, COUNT, exact)?;
                        Ok(s)
                    })();
                    match check {
                        Ok(s) => record(
                            json!({"event":"identity", "config": cfg, "prompt": name, "path": path, "stream": stream, "tokens": s.tokens.len(), "finish": s.finish, "pass": true}),
                        )?,
                        Err(e) => {
                            record(
                                json!({"event":"identity", "config": cfg, "prompt": name, "path": path, "stream": stream, "pass": false, "error": format!("{e:#}")}),
                            )?;
                            failures.push(format!("{name} {path} stream={stream}: {e:#}"));
                        }
                    }
                }
            }
        }
    }
    ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

fn fixed<'a>(ids: &'a [(String, Vec<u32>)], name: &str) -> &'a [u32] {
    &ids.iter().find(|(n, _)| n == name).expect("fixed prompt").1
}

fn launch() -> Result<Value> {
    read_json(&leo_paths::launch_status())
}

/// fixed128's stop-string case: a stop text from its served continuation (the reference without a final EOS under
/// the exact rule, tokens 30..33) and the text served before it.
fn stop_case(codec: &TokCodec, g: &Golden, exact: bool) -> Result<(String, String)> {
    let body = match g.tokens.split_last() {
        Some((&EOS, body)) if exact => body,
        _ => &g.tokens[..],
    };
    ensure!(
        body.len() > 40,
        "fixed128's reference is too short for the stop-string case"
    );
    let stop = codec.tokenizer().decode(&body[30..33])?;
    let expected = codec.tokenizer().decode(body)?;
    let before = expected
        .split_once(&stop)
        .context("stop text absent from continuation")?
        .0;
    ensure!(!before.is_empty(), "stop must exercise decoding");
    Ok((stop, before.to_owned()))
}

/// The visible output never includes the stop marker. With an exact reference we also know
/// where it first occurs; with batching an unseen marker may instead let generation run to length.
fn check_stop_response(s: &Served, marker: &str, expected_prefix: Option<&str>) -> Result<()> {
    let expected = if let Some(prefix) = expected_prefix {
        s.finish == "stop" && s.text == prefix
    } else {
        matches!(s.finish.as_str(), "stop" | "length")
    };
    ensure!(
        expected && !s.text.contains(marker),
        "unexpected response to stop marker {marker:?}: finish={:?}, text={:?}",
        s.finish,
        s.text
    );
    Ok(())
}

#[test]
fn stop_response_allows_a_batched_continuation_to_miss_the_marker() {
    let check = |text: &str, finish: &str, exact| {
        check_stop_response(
            &Served {
                text: text.into(),
                finish: finish.into(),
                ..Served::default()
            },
            ". ",
            exact,
        )
    };
    assert!(check("Diverged before the first sentence boundary", "stop", None).is_ok());
    assert!(check("Diverged without a sentence boundary", "length", None).is_ok());
    for finish in ["stop", "length"] {
        assert!(check("Boundary leaked. More text", finish, None).is_err());
    }
    assert!(check("Wrong prefix", "stop", Some("Reference prefix")).is_err());
    assert!(check("Reference prefix", "length", Some("Reference prefix")).is_err());
    assert!(check("Reference prefix", "stop", Some("Reference prefix")).is_ok());
}

#[test]
#[ignore = "two-Mac live serving under leoctl acquire"]
fn cancel_then_next_is_exact() -> Result<()> {
    let c = live_client()?;
    let t = &text()?;
    let codec = &t.codec;
    let inputs = prompts::identity_prompts(&t.chat)?;
    let cfg = config();
    let exact = exact(&cfg);
    let refs = references(&format!("identity-{cfg}.json"))?;
    let g = refs
        .iter()
        .find(|g| g.prompt == "fixed128")
        .context("missing fixed128 reference")?;
    let (short_path, short) = request(t, fixed(&inputs, "fixed128"), COUNT, false)?;
    let (long_path, long) = request(t, fixed(&inputs, "fixed2048"), COUNT, false)?;
    let long = streaming(long);
    // R's latency shows whether the cancelled request still ran on (FIFO: R waits behind it).
    let check = |case: &str| -> Result<()> {
        let sent = Instant::now();
        let s = full(c, short_path, &short)?;
        let r_ms = sent.elapsed().as_secs_f64() * 1e3;
        compare(&s, g, codec, short_path, COUNT, exact)?;
        ready(c)?;
        let l = launch()?;
        ensure!(
            l["phase"] == "ready" && active_ranks(&l)?,
            "launch not healthy: {l}"
        );
        record(
            json!({"event":"cancel-follow-up", "config": cfg, "case": case, "tokens": s.tokens.len(), "r_ms": r_ms, "pass":true}),
        )
    };
    check("baseline")?;
    let mut stream = c.stream(long_path, &long)?;
    stream_read(&mut stream, Some(20))?;
    drop(stream);
    check("disconnect-during-decode")?;
    let (stop, before) = stop_case(codec, g, exact)?;
    let mut req = streaming(short.clone());
    req["stop"] = json!(stop);
    let s = stream_read(&mut c.stream(short_path, &req)?, None)?;
    ensure!(
        s.finish == "stop" && s.text == before,
        "unexpected stop string result: {:?}, {:?}",
        s.finish,
        s.text
    );
    check("stop-string")?;
    let stream = c.send(long_path, Some(&long))?;
    thread::sleep(Duration::from_millis(150)); // Deliberately interrupt the 2K prefill.
    drop(stream);
    check("disconnect-during-prefill")?;
    // Submit a second request while the first is already generating.
    let mut stream = c.stream(short_path, &streaming(short.clone()))?;
    let mut partial = stream_read(&mut stream, Some(4))?;
    let second = c.send(short_path, Some(&short))?;
    let mut done = false;
    while let Some((at, data)) = stream.next()? {
        if data == "[DONE]" {
            done = true;
            break;
        }
        partial.add(&serde_json::from_str(&data)?, at)?;
    }
    ensure!(done, "first FIFO request did not finish");
    compare(&partial, g, codec, short_path, COUNT, exact)?;
    let mut next = Served::default();
    next.add(
        &serde_json::from_reader(Client::response(second)?)?,
        Instant::now(),
    )?;
    compare(&next, g, codec, short_path, COUNT, exact)?;
    check("queued-requests")
}

fn active_ranks(l: &Value) -> Result<bool> {
    let ranks = l["ranks"].as_array().context("missing launch ranks")?;
    ensure!(ranks.len() == 2, "expected the two-Mac launch");
    Ok(ranks.iter().all(|r| r["exit_code"].is_null()))
}

#[derive(Deserialize)]
struct Timed {
    index: usize,
    tokens: Vec<u32>,
}

/// The served decode rate of one request over its stamps' span:
/// (n − 1) / (t_last − t_first) over its token stamps, tok/s; None with fewer than 2 tokens or all in one burst.
fn span_tok_s(stamps: &[Instant]) -> Option<f64> {
    let (first, last) = (stamps.first()?, stamps.last()?);
    let s = (*last - *first).as_secs_f64();
    (stamps.len() >= 2 && s > 0.0).then(|| (stamps.len() - 1) as f64 / s)
}

/// Speeds over a set of requests' stamps: the median of per-request [`span_tok_s`] (the reference serving bench's
/// table) and the pooled rate (all gaps / all decode time).
fn speed_summary(runs: &[&[Instant]]) -> Value {
    let per: Vec<f64> = runs.iter().filter_map(|s| span_tok_s(s)).collect();
    let gaps: usize = runs.iter().map(|s| s.len().saturating_sub(1)).sum();
    let secs: f64 = runs
        .iter()
        .filter_map(|s| Some((*s.last()? - *s.first()?).as_secs_f64()))
        .sum();
    json!({"requests": runs.len(), "tok_s_p50": (!per.is_empty()).then(|| bench::median(&per)),
           "tok_s_pooled": (secs > 0.0).then(|| gaps as f64 / secs)})
}

#[test]
#[ignore = "timing live two-Mac serving under leoctl acquire"]
fn http_speed() -> Result<()> {
    let c = live_client()?;
    let t = &text()?;
    let codec = &t.codec;
    let mut cases = vec![(128, 6, COUNT, Some("LEO_E2E_BENCH"))];
    // The 2K case needs its bench run (the d1 launch runs the 128 case only).
    if std::env::var_os("LEO_E2E_BENCH_2K").is_some() {
        cases.push((2048, 4, COUNT, Some("LEO_E2E_BENCH_2K")));
    }
    if std::env::var("LEO_E2E_LONG").as_deref() == Ok("1") {
        cases.extend([(16_384, 1, 8, None), (131_072, 1, 8, None)]);
    }
    let cfg = config();
    let mut errors = Vec::new();
    for (n, reps, max, bench_env) in cases {
        let refs = if let Some(key) = bench_env {
            fs::read_to_string(env_path(key)?.join("rank0/runs.jsonl"))?
                .lines()
                .map(serde_json::from_str::<Timed>)
                .collect::<serde_json::Result<Vec<_>>>()?
        } else {
            vec![]
        };
        let (mut ttfts, mut speeds, mut span) = (Vec::new(), Vec::new(), Vec::new());
        for index in 0..reps {
            let warmup = reps > 1 && index == 0;
            let mut run = || -> Result<()> {
                let ids = prompts::timed_prompt(&t.chat, n, index)?;
                let (path, body) = request(t, &ids, max, false)?;
                ensure!(path == CHAT, "timed prompt must round-trip via chat");
                let body = streaming(body);
                let start = Instant::now();
                let s = stream_read(&mut c.stream(path, &body)?, None)?;
                let Some((prompt_n, completion_n)) = s.usage else {
                    bail!("missing usage");
                };
                ensure!(
                    (prompt_n, completion_n) == (n, s.tokens.len()),
                    "wrong timed usage"
                );
                // Send to the first token's event (as bench: to the first token on the host).
                let ttft = s
                    .stamps
                    .first()
                    .context("no tokens")?
                    .duration_since(start)
                    .as_secs_f64()
                    * 1e3;
                let speed = (n <= 2048)
                    .then(|| bench::stats(&bench::token_gaps_ms(&s.stamps)).map(|s| s.tok_s))
                    .transpose()?;
                // A DSpark cycle's tokens share one stamp (bursts): the per-request span rate is the headline.
                let span_speed = (n <= 2048).then(|| span_tok_s(&s.stamps)).flatten();
                record(
                    json!({"event":"http-speed", "config": cfg, "prompt_tokens":n, "index":index,
                    "warmup": warmup, "tokens":completion_n, "finish": s.finish,
                    "ttft_ms":ttft, "tok_s":speed, "tok_s_span": span_speed, "logprobs":true}),
                )?;
                if !warmup {
                    ttfts.push(ttft);
                    speeds.extend(speed);
                    span.extend(span_speed);
                }
                // The served tokens are an unbiased prefix of the EOS-biased bench run of the same index.
                if bench_env.is_some() {
                    let g = refs
                        .iter()
                        .find(|r| r.index == index)
                        .context("missing timed bench record")?;
                    ensure!(
                        s.tokens.len() == g.tokens.len() || s.finish == "stop",
                        "timed token count differs"
                    );
                    ensure!(s.tokens.len() <= g.tokens.len(), "too many timed tokens");
                    for (i, (served, &id)) in s.tokens.iter().zip(&g.tokens).enumerate() {
                        ensure!(
                            served.0 == codec.token_bytes(id),
                            "timed {n}/{index}: token {i} differs (bench id {id})"
                        );
                    }
                }
                Ok(())
            };
            let run = run();
            if let Err(e) = run {
                errors.push(format!("{n}/{index}: {e:#}"));
            }
        }
        if !ttfts.is_empty() {
            record(
                json!({"event":"http-speed-summary", "config": cfg, "prompt_tokens":n, "runs":ttfts.len(),
                "ttft_ms_median":bench::median(&ttfts),
                "tok_s_median":(!speeds.is_empty()).then(|| bench::median(&speeds)),
                "tok_s_span_median":(!span.is_empty()).then(|| bench::median(&span))}),
            )?;
        }
    }
    ensure!(errors.is_empty(), "{}", errors.join("\n"));
    Ok(())
}

/// One request's TTFT (ms) and token stamps.
type Timing = (f64, Vec<Instant>);

/// One line of bench's `prompts.jsonl` (the fields the client compares).
#[derive(Deserialize, PartialEq, Debug)]
struct WorkRecord {
    id: Value,
    set: String,
    config: String,
    tokens: Vec<u32>,
    logprob_hex: Vec<String>,
    eos: bool,
}

/// `LEO_E2E_BENCH_WORK`'s workload records of `config` by (set, id), equal on both ranks.
fn work_references(config: &str) -> Result<BTreeMap<(String, String), WorkRecord>> {
    let base = env_path("LEO_E2E_BENCH_WORK")?;
    let read = |rank: usize| -> Result<Vec<WorkRecord>> {
        let path = base.join(format!("rank{rank}/prompts.jsonl"));
        let text =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let mut v = Vec::new();
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let r: WorkRecord = serde_json::from_str(line)?;
            if r.config == config {
                v.push(r);
            }
        }
        Ok(v)
    };
    let a = read(0)?;
    ensure!(
        a == read(1)?,
        "bench ranks differ in the {config} workload records"
    );
    let mut out = BTreeMap::new();
    for r in a {
        ensure!(
            r.eos == (r.tokens.last() == Some(&EOS)),
            "{} {}: eos flag",
            r.set,
            r.id
        );
        ensure!(
            out.insert((r.set.clone(), r.id.to_string()), r).is_none(),
            "duplicate workload record"
        );
    }
    Ok(out)
}

#[test]
#[ignore = "timing live two-Mac serving under leoctl acquire"]
fn served_workload_equals_bench() -> Result<()> {
    let c = live_client()?;
    ready(c)?;
    let t = &text()?;
    let codec = &t.codec;
    let cfg = config();
    let text = fs::read_to_string(env_path("LEO_E2E_WORKLOADS")?)?;
    let sets: Vec<String> = WORK_SETS.iter().map(|s| s.to_string()).collect();
    let work = bench::workload(&text, &sets, WORK_LIMIT)?;
    ensure!(
        work.len() == WORK_SETS.len() * WORK_LIMIT,
        "{} workload prompts, want {}",
        work.len(),
        WORK_SETS.len() * WORK_LIMIT
    );
    let refs = work_references(&cfg)?;
    let mut failures = Vec::new();
    // Per set: (TTFT ms, token stamps) of each request that matched.
    let mut done: BTreeMap<String, Vec<Timing>> = BTreeMap::new();
    for p in &work {
        let name = format!("{} {}", p.set, p.id);
        let run = || -> Result<(Served, f64)> {
            let g = refs
                .get(&(p.set.clone(), p.id.to_string()))
                .context("no bench record")?;
            let (path, body) = request(t, &p.ids, WORK_TOKENS, false)?;
            // As the reference serving bench: the chat content must re-encode to the prompt's ids exactly.
            ensure!(path == CHAT, "the prompt does not round-trip via chat");
            let start = Instant::now();
            let s = stream_read(&mut c.stream(path, &streaming(body))?, None)?;
            let ttft = s
                .stamps
                .first()
                .map_or(0.0, |f| f.duration_since(start).as_secs_f64() * 1e3);
            let golden = Golden {
                prompt: name.clone(),
                prompt_tokens: p.ids.len(),
                tokens: g.tokens.clone(),
                logprob_hex: vec![],
                logprob_raw_hex: g.logprob_hex.clone(),
            };
            // Workload records decode with no bias and end at EOS in every config: the exact rule.
            compare(&s, &golden, codec, path, WORK_TOKENS, true)?;
            Ok((s, ttft))
        };
        match run() {
            Ok((s, ttft)) => {
                record(
                    json!({"event": "workload", "config": cfg, "set": p.set, "id": p.id,
                    "tokens": s.tokens.len(), "finish": s.finish, "ttft_ms": ttft,
                    "tok_s_span": span_tok_s(&s.stamps), "logprobs": true, "pass": true}),
                )?;
                done.entry(p.set.clone())
                    .or_default()
                    .push((ttft, s.stamps));
            }
            Err(e) => {
                record(
                    json!({"event": "workload", "config": cfg, "set": p.set, "id": p.id,
                    "pass": false, "error": format!("{e:#}")}),
                )?;
                failures.push(format!("{name}: {e:#}"));
            }
        }
    }
    let mut groups: Vec<(String, Vec<&Timing>)> = done
        .iter()
        .map(|(s, v)| (s.clone(), v.iter().collect()))
        .collect();
    groups.push((
        "code".into(),
        ["humaneval", "mbpp"]
            .iter()
            .flat_map(|s| done.get(*s).into_iter().flatten())
            .collect(),
    ));
    for (set, v) in groups {
        let ttfts: Vec<f64> = v.iter().map(|x| x.0).collect();
        let stamps: Vec<&[Instant]> = v.iter().map(|x| &x.1[..]).collect();
        record(
            json!({"event": "workload-summary", "config": cfg, "set": set,
            "ttft_ms_median": (!ttfts.is_empty()).then(|| bench::median(&ttfts)),
            "speed": speed_summary(&stamps)}),
        )?;
    }
    ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[test]
#[ignore = "timing live two-Mac serving under leoctl acquire"]
fn http_filler_speed() -> Result<()> {
    // The reference serving bench's `fixed128` step: the timed 128-token filler prompts (bench's nonces), 512 tokens
    // each, a warm-up first.
    const RUNS: usize = 6;
    let c = live_client()?;
    ready(c)?;
    let t = &text()?;
    let cfg = config();
    let (mut ttfts, mut stamps) = (Vec::new(), Vec::new());
    for index in 0..RUNS {
        let ids = prompts::timed_prompt(&t.chat, 128, index)?;
        let (path, body) = request(t, &ids, WORK_TOKENS, false)?;
        ensure!(path == CHAT, "timed prompt must round-trip via chat");
        let start = Instant::now();
        let s = stream_read(&mut c.stream(path, &streaming(body))?, None)?;
        let ttft = s
            .stamps
            .first()
            .context("no tokens")?
            .duration_since(start)
            .as_secs_f64()
            * 1e3;
        let warmup = index == 0;
        record(
            json!({"event": "filler-speed", "config": cfg, "index": index, "warmup": warmup,
            "tokens": s.tokens.len(), "finish": s.finish, "ttft_ms": ttft,
            "tok_s_span": span_tok_s(&s.stamps), "logprobs": true}),
        )?;
        if !warmup {
            ttfts.push(ttft);
            stamps.push(s.stamps);
        }
    }
    let runs: Vec<&[Instant]> = stamps.iter().map(|s| &s[..]).collect();
    record(
        json!({"event": "filler-summary", "config": cfg, "runs": runs.len(),
        "ttft_ms_median": bench::median(&ttfts), "speed": speed_summary(&runs)}),
    )
}

/// A sampled request's answer: text, finish, usage and per token its bytes and logprob bits.
fn sampled_answer(s: &Served) -> Value {
    json!({"text": s.text, "finish": s.finish, "usage": s.usage,
        "tokens": s.tokens.iter().map(|x| json!([hex::encode(&x.0), x.1])).collect::<Vec<_>>()})
}

/// [`sampled_request`]'s body (a chat request).
fn sampled_body(t: &Text) -> Result<Value> {
    let ids = prompts::timed_prompt(&t.chat, 128, 0)?;
    let (path, mut body) = request(t, &ids, 64, false)?;
    ensure!(path == CHAT, "timed prompt must round-trip via chat");
    body["temperature"] = json!(1.0);
    body["seed"] = json!(1234);
    Ok(body)
}

/// A sampled request (temperature 1.0, seed 1234) in the launch's decode config (`LEO_E2E_CONFIG`): plain (`leo`)
/// samples on the GPU with the lookahead (24-bit uniforms, the draw in index order: other tokens for a seed than the
/// earlier host-side sampler drew, so compare only with answers
/// recorded since), a DSpark config speculatively (equally distributed, other tokens for the same
/// seed). Sent twice, the answers must be the same bit for bit (same-seed determinism within the config); then
/// compared with `LEO_E2E_SAMPLED/sampled-<cfg>.json` when an earlier launch of the config wrote it, else written.
#[test]
#[ignore = "two-Mac live serving under leoctl acquire"]
fn sampled_request() -> Result<()> {
    let c = live_client()?;
    ready(c)?;
    let t = &text()?;
    let body = sampled_body(t)?;
    let path = CHAT;
    let s = full(c, path, &body)?;
    ensure!(!s.tokens.is_empty(), "no sampled tokens");
    let got = sampled_answer(&s);
    let again = sampled_answer(&full(c, path, &body)?);
    let cfg = config();
    record(
        json!({"event": "sampled-twice", "config": cfg, "tokens": s.tokens.len(), "same": got == again}),
    )?;
    ensure!(
        got == again,
        "the same request twice gave different answers"
    );
    let dir = env_path("LEO_E2E_SAMPLED")?;
    fs::create_dir_all(&dir)?;
    let file = dir.join(format!("sampled-{cfg}.json"));
    if file.exists() {
        let want: Value = read_json(&file)?;
        let same = want == got;
        record(
            json!({"event": "sampled", "config": cfg, "compared": file, "tokens": s.tokens.len(),
            "same": same}),
        )?;
        ensure!(same, "sampled answer differs from {}", file.display());
    } else {
        fs::write(&file, format!("{got}\n"))?;
        record(
            json!({"event": "sampled", "config": cfg, "written": file, "tokens": s.tokens.len()}),
        )?;
    }
    Ok(())
}

/// Prose prompts of [`sampled_speed`] (no reference set has prose).
const PROSE: [&str; 5] = [
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Explain to a curious teenager why the sky is blue and sunsets are red.",
    "Write a persuasive letter to a city council asking for more public libraries.",
    "Describe a walk through a busy morning market in a coastal town.",
    "Summarize the causes and consequences of the printing press in Europe.",
];

/// [`PROSE`] as a workload (`set` "prose", ids 0..5) for `bench --prompts-jsonl`: the chat prompts the server
/// builds for them (non-thinking), one JSON line each, to `LEO_E2E_PROSE_OUT`. No server needed.
#[test]
#[ignore = "writes the prose workload file for a hardware sweep"]
fn prose_workload() -> Result<()> {
    let t = text()?;
    let lines: Vec<String> = PROSE
        .iter()
        .enumerate()
        .map(|(i, s)| {
            Ok(json!({"id": i, "set": "prose", "ids": prompts::chat_ids(&t.chat, s)?}).to_string())
        })
        .collect::<Result<_>>()?;
    fs::write(env_path("LEO_E2E_PROSE_OUT")?, lines.join("\n") + "\n")?;
    Ok(())
}

/// One streamed chat answer as it arrived: per SSE event that carried tokens, its time and how many (the entries
/// of its `logprobs.content` and `logprobs.reasoning_content`); the finish reason and the usage.
struct Arrivals {
    id: Option<String>,
    events: Vec<(Instant, usize)>,
    finish: String,
    usage: Value,
}

impl Arrivals {
    fn read(c: Client, body: &Value) -> Result<Self> {
        let mut s = c.stream(CHAT, &streaming(body.clone()))?;
        let mut a = Arrivals {
            id: None,
            events: Vec::new(),
            finish: String::new(),
            usage: Value::Null,
        };
        while let Some((at, data)) = s.next()? {
            if data == "[DONE]" {
                ensure!(
                    !a.finish.is_empty() && a.usage.is_object(),
                    "incomplete stream"
                );
                return Ok(a);
            }
            let v: Value = serde_json::from_str(&data)?;
            ensure!(v.get("error").is_none(), "server error: {}", v["error"]);
            if let Some(id) = v["id"].as_str() {
                if let Some(previous) = &a.id {
                    ensure!(previous == id, "response ID changed during stream");
                } else {
                    a.id = Some(id.to_owned());
                }
            }
            if v["usage"].is_object() {
                a.usage = v["usage"].clone();
            }
            let Some(choice) = v["choices"].get(0) else {
                continue;
            };
            let lp = &choice["logprobs"];
            let n: usize = [&lp["content"], &lp["reasoning_content"]]
                .iter()
                .filter_map(|x| x.as_array())
                .map(Vec::len)
                .sum();
            if n > 0 {
                a.events.push((at, n));
            }
            if let Some(f) = choice["finish_reason"].as_str() {
                a.finish = f.into();
            }
        }
        bail!("SSE ended without [DONE]")
    }

    fn tokens(&self) -> usize {
        self.events.iter().map(|e| e.1).sum()
    }

    /// One stamp per token: its event's time.
    fn stamps(&self) -> Vec<Instant> {
        self.events
            .iter()
            .flat_map(|&(at, n)| std::iter::repeat_n(at, n))
            .collect()
    }
}

fn parse_speed_settings(raw: Option<&str>) -> Result<Vec<(&'static str, Value)>> {
    let all = [
        (
            "thinking",
            json!({"reasoning_effort": "high", "top_p": 0.95}),
        ),
        ("t0.6", json!({"temperature": 0.6, "top_p": 0.95})),
        ("t0.7", json!({"temperature": 0.7, "top_p": 0.95})),
    ];
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(all.to_vec());
    };
    let mut out = Vec::new();
    for part in raw.split(',') {
        let name = part.trim();
        let entry = all
            .iter()
            .find(|(k, _)| *k == name)
            .with_context(|| format!("unknown LEO_E2E_SPEED_SETTINGS entry {name:?}"))?;
        out.push(entry.clone());
    }
    ensure!(!out.is_empty(), "LEO_E2E_SPEED_SETTINGS must not be empty");
    Ok(out)
}

fn parse_speed_tokens(raw: Option<&str>) -> Result<usize> {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(512);
    };
    let n: usize = raw
        .parse()
        .with_context(|| format!("invalid LEO_E2E_SPEED_TOKENS {raw:?}"))?;
    ensure!(n > 0, "LEO_E2E_SPEED_TOKENS must be > 0");
    Ok(n)
}

/// Returns `(gsm8k, humaneval, mbpp, prose)` prompt counts for `sampled_speed`.
/// Accepts a single integer `N` (prompts per group: `gsm8k=N`, `humaneval=ceil(N/2)`, `mbpp=N/2`,
/// `prose=min(N, PROSE.len())`; default `N=5` gives `(5, 3, 2, 5)`) or explicit `set=count,...`.
fn parse_speed_counts(raw: Option<&str>) -> Result<(usize, usize, usize, usize)> {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok((5, 3, 2, PROSE.len()));
    };
    if let Ok(n) = raw.parse::<usize>() {
        ensure!(n > 0, "LEO_E2E_SPEED_N must be > 0");
        return Ok((n, n.div_ceil(2), n / 2, n.min(PROSE.len())));
    }
    let (mut gsm8k, mut humaneval, mut mbpp, mut prose) = (0usize, 0usize, 0usize, 0usize);
    for part in raw.split(',') {
        let (k, v) = part
            .split_once('=')
            .with_context(|| format!("invalid LEO_E2E_SPEED_N entry {part:?}"))?;
        let n: usize = v
            .trim()
            .parse()
            .with_context(|| format!("invalid LEO_E2E_SPEED_N count in {part:?}"))?;
        match k.trim() {
            "gsm8k" => gsm8k = n,
            "humaneval" => humaneval = n,
            "mbpp" => mbpp = n,
            "prose" => {
                ensure!(
                    n <= PROSE.len(),
                    "prose count {n} exceeds PROSE.len() ({})",
                    PROSE.len()
                );
                prose = n;
            }
            other => bail!("unknown LEO_E2E_SPEED_N set {other:?}"),
        }
    }
    ensure!(
        gsm8k + humaneval + mbpp + prose > 0,
        "LEO_E2E_SPEED_N total must be > 0"
    );
    Ok((gsm8k, humaneval, mbpp, prose))
}

#[test]
fn sampled_speed_env_knobs_parse() -> Result<()> {
    let def_s = parse_speed_settings(None)?;
    assert_eq!(
        def_s.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
        vec!["thinking", "t0.6", "t0.7"]
    );
    let sub_s = parse_speed_settings(Some("thinking, t0.6"))?;
    assert_eq!(
        sub_s.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
        vec!["thinking", "t0.6"]
    );
    assert!(parse_speed_settings(Some("bogus")).is_err());

    assert_eq!(parse_speed_tokens(None)?, 512);
    assert_eq!(parse_speed_tokens(Some("1024"))?, 1024);
    assert!(parse_speed_tokens(Some("0")).is_err());

    assert_eq!(parse_speed_counts(None)?, (5, 3, 2, 5));
    assert_eq!(parse_speed_counts(Some("5"))?, (5, 3, 2, 5));
    assert_eq!(parse_speed_counts(Some("10"))?, (10, 5, 5, 5));
    assert_eq!(
        parse_speed_counts(Some("gsm8k=10,humaneval=5,mbpp=5,prose=5"))?,
        (10, 5, 5, 5)
    );
    assert!(parse_speed_counts(Some("prose=99")).is_err());
    assert!(parse_speed_counts(Some("0")).is_err());
    Ok(())
}

/// Sampled serving speed in the launch's decode config: chat requests in thinking mode
/// (`reasoning_effort: "high"`: the recipe forces temperature 1.0; `top_p` 0.95 sent, else it is 1.0) and non-thinking
/// at temperature 0.6 and 0.7 (the recipe serves non-thinking requests at `top_p` 1.0 whatever is sent), over GSM8K,
/// code (HumanEval and MBPP) and prose prompts, default 5 per group and `max_tokens` 512 (overridable via
/// `LEO_E2E_SPEED_SETTINGS`, `LEO_E2E_SPEED_TOKENS`, `LEO_E2E_SPEED_N`),
/// streamed with logprobs, a fixed seed per prompt. Per request: the served span tok/s ([`span_tok_s`]) and the tokens
/// per SSE event (the server sends one event per token, also when a DSpark cycle emits several at once); a summary
/// per setting and set. An extra first request (the first setting's first prompt) warms up and is not counted.
#[test]
#[ignore = "timing live two-Mac serving under leoctl acquire"]
fn sampled_speed() -> Result<()> {
    let tokens = parse_speed_tokens(std::env::var("LEO_E2E_SPEED_TOKENS").ok().as_deref())?;
    let settings = parse_speed_settings(std::env::var("LEO_E2E_SPEED_SETTINGS").ok().as_deref())?;
    let (n_gsm8k, n_humaneval, n_mbpp, n_prose) =
        parse_speed_counts(std::env::var("LEO_E2E_SPEED_N").ok().as_deref())?;
    let c = live_client()?;
    ready(c)?;
    let t = &text()?;
    let cfg = config();
    let work = fs::read_to_string(env_path("LEO_E2E_WORKLOADS")?)?;
    let mut prompts: Vec<(String, String, String)> = Vec::new();
    for (set, group, n) in [
        ("gsm8k", "gsm8k", n_gsm8k),
        ("humaneval", "code", n_humaneval),
        ("mbpp", "code", n_mbpp),
    ] {
        if n == 0 {
            continue;
        }
        let w = bench::workload(&work, &[set.to_string()], n)?;
        ensure!(w.len() == n, "{} {set} prompts, want {n}", w.len());
        for p in w {
            let content = chat_content(t, &p.ids)?
                .with_context(|| format!("{set} {} does not round-trip via chat", p.id))?;
            prompts.push((group.into(), format!("{set}/{}", p.id), content));
        }
    }
    for (i, s) in PROSE.iter().take(n_prose).enumerate() {
        prompts.push(("prose".into(), format!("prose/{i}"), s.to_string()));
    }
    let mut failures = Vec::new();
    // (setting, group) -> (token stamps, tokens, events) of each counted request.
    type Counted = (Vec<Instant>, usize, usize);
    let mut done: BTreeMap<(String, String), Vec<Counted>> = BTreeMap::new();
    // One uncounted warm-up request (the first setting's first prompt), then every request counted.
    let passes = std::iter::once((true, &settings[0])).chain(settings.iter().map(|s| (false, s)));
    for (warmup, (setting, extra)) in passes {
        let count = if warmup { 1 } else { prompts.len() };
        for (i, (group, id, content)) in prompts.iter().enumerate().take(count) {
            let seed = 1000 + i;
            let mut body = json!({"model": MODEL, "max_tokens": tokens, "logprobs": true, "seed": seed,
                "messages": [{"role": "user", "content": content}]});
            for (k, v) in extra.as_object().context("setting")? {
                body[k] = v.clone();
            }
            let start = Instant::now();
            match Arrivals::read(c, &body) {
                Ok(a) => {
                    let stamps = a.stamps();
                    let (n, events) = (a.tokens(), a.events.len());
                    let ttft = stamps
                        .first()
                        .map(|f| f.duration_since(start).as_secs_f64() * 1e3);
                    record(
                        json!({"event": "sampled-speed", "config": cfg, "setting": setting,
                        "set": group, "id": id, "seed": seed, "warmup": warmup, "tokens": n,
                        "completion_tokens": a.usage["completion_tokens"],
                        "reasoning_tokens": a.usage["completion_tokens_details"]["reasoning_tokens"],
                        "finish": a.finish, "events": events,
                        "tokens_per_event": (events > 0).then(|| n as f64 / events as f64),
                        "ttft_ms": ttft, "tok_s_span": span_tok_s(&stamps)}),
                    )?;
                    if n == 0 {
                        failures.push(format!("{setting} {id}: no tokens"));
                    } else if !warmup {
                        done.entry((setting.to_string(), group.clone()))
                            .or_default()
                            .push((stamps, n, events));
                    }
                }
                Err(e) => {
                    record(
                        json!({"event": "sampled-speed", "config": cfg, "setting": setting,
                        "set": group, "id": id, "seed": seed, "error": format!("{e:#}")}),
                    )?;
                    failures.push(format!("{setting} {id}: {e:#}"));
                }
            }
        }
    }
    let mut groups: Vec<((String, String), Vec<&Counted>)> = done
        .iter()
        .map(|(k, v)| (k.clone(), v.iter().collect()))
        .collect();
    for (setting, _) in &settings {
        let all = done
            .iter()
            .filter(|(k, _)| k.0 == *setting)
            .flat_map(|(_, v)| v)
            .collect();
        groups.push(((setting.to_string(), "all".into()), all));
    }
    for ((setting, set), v) in groups {
        let stamps: Vec<&[Instant]> = v.iter().map(|x| &x.0[..]).collect();
        let (n, events) = v.iter().fold((0, 0), |a, x| (a.0 + x.1, a.1 + x.2));
        record(
            json!({"event": "sampled-speed-summary", "config": cfg, "setting": setting, "set": set,
            "tokens": n, "tokens_per_event": (events > 0).then(|| n as f64 / events as f64),
            "speed": speed_summary(&stamps)}),
        )?;
    }
    ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// A chat answer, from a full body or the concatenated stream: reasoning, content, tool calls (id, name, arguments),
/// finish reason and usage.
#[derive(Debug, Default, PartialEq)]
struct Answer {
    reasoning: String,
    content: String,
    calls: Vec<(String, String, String)>,
    finish: String,
    usage: Value,
}

impl Answer {
    fn full(c: Client, body: &Value) -> Result<Self> {
        let v = c.json(CHAT, Some(body))?;
        let choice = &v["choices"][0];
        let m = &choice["message"];
        let calls = m["tool_calls"].as_array().cloned().unwrap_or_default();
        let s = |v: &Value| v.as_str().unwrap_or_default().to_owned();
        Ok(Answer {
            reasoning: s(&m["reasoning_content"]),
            content: s(&m["content"]),
            calls: calls
                .iter()
                .map(|x| {
                    (
                        s(&x["id"]),
                        s(&x["function"]["name"]),
                        s(&x["function"]["arguments"]),
                    )
                })
                .collect(),
            finish: choice["finish_reason"]
                .as_str()
                .context("no finish")?
                .into(),
            usage: v["usage"].clone(),
        })
    }

    fn streamed(c: Client, body: &Value) -> Result<Self> {
        let mut s = c.stream(CHAT, &streaming(body.clone()))?;
        let mut a = Answer::default();
        while let Some((_, data)) = s.next()? {
            if data == "[DONE]" {
                ensure!(
                    !a.finish.is_empty() && a.usage.is_object(),
                    "incomplete stream"
                );
                return Ok(a);
            }
            let v: Value = serde_json::from_str(&data)?;
            ensure!(v.get("error").is_none(), "server error: {}", v["error"]);
            if v["usage"].is_object() {
                a.usage = v["usage"].clone();
            }
            let Some(choice) = v["choices"].get(0) else {
                continue;
            };
            let d = &choice["delta"];
            a.reasoning += d["reasoning_content"].as_str().unwrap_or_default();
            a.content += d["content"].as_str().unwrap_or_default();
            for x in d["tool_calls"].as_array().into_iter().flatten() {
                let i = x["index"].as_u64().context("tool call index")? as usize;
                if i == a.calls.len() {
                    a.calls.push(Default::default());
                }
                let call = a.calls.get_mut(i).context("tool call index out of order")?;
                call.0 += x["id"].as_str().unwrap_or_default();
                call.1 += x["function"]["name"].as_str().unwrap_or_default();
                call.2 += x["function"]["arguments"].as_str().unwrap_or_default();
            }
            if let Some(f) = choice["finish_reason"].as_str() {
                a.finish = f.into();
            }
        }
        bail!("SSE ended without [DONE]")
    }

    fn json(&self) -> Value {
        json!({"reasoning": self.reasoning, "content": self.content, "tool_calls": self.calls,
            "finish": self.finish, "usage": self.usage})
    }
}

/// A real thinking-mode request: reasoning and an answer, `reasoning_tokens` within the completion. Thinking
/// mode samples (temperature 1.0, forced), so a seed makes the full and the streamed answer the same.
#[test]
#[ignore = "two-Mac live serving under leoctl acquire"]
fn thinking_request() -> Result<()> {
    let c = live_client()?;
    ready(c)?;
    let body = json!({"model": MODEL, "reasoning_effort": "high", "seed": 7, "max_tokens": 2048,
        "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}]});
    let full = Answer::full(c, &body)?;
    let streamed = Answer::streamed(c, &body)?;
    record(
        json!({"event": "thinking", "config": config(), "request": body, "full": full.json(),
        "streamed": streamed.json()}),
    )?;
    for a in [&full, &streamed] {
        let reasoning_tokens = a.usage["completion_tokens_details"]["reasoning_tokens"]
            .as_u64()
            .context("no reasoning_tokens")?;
        let completion = a.usage["completion_tokens"]
            .as_u64()
            .context("no completion_tokens")?;
        ensure!(
            !a.reasoning.is_empty() && !a.content.is_empty() && a.finish == "stop",
            "unexpected thinking answer: {a:?}"
        );
        ensure!(
            0 < reasoning_tokens && reasoning_tokens < completion,
            "reasoning_tokens {reasoning_tokens} of {completion}"
        );
    }
    ensure!(
        full == streamed,
        "streamed differs from full: {full:?} vs {streamed:?}"
    );
    Ok(())
}

/// A real tool-call round trip: the model calls `get_weather`, gets the `tool` result and answers; full,
/// then streamed. Greedy (plain chat, temperature 0).
#[test]
#[ignore = "two-Mac live serving under leoctl acquire"]
fn tool_call_round_trip() -> Result<()> {
    let c = live_client()?;
    ready(c)?;
    let tools = json!([{"type": "function", "function": {"name": "get_weather",
        "description": "Get the current weather in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"]}}}]);
    let user = json!({"role": "user", "content": "What's the weather in Seoul?"});
    let ask = json!({"model": MODEL, "temperature": 0, "max_tokens": 512, "tools": tools, "messages": [user]});
    for stream in [false, true] {
        let answer = |b: &Value| {
            if stream {
                Answer::streamed(c, b)
            } else {
                Answer::full(c, b)
            }
        };
        let call = answer(&ask)?;
        let [(id, name, arguments)] = call.calls.as_slice() else {
            bail!("expected one tool call: {call:?}");
        };
        let args: Value = serde_json::from_str(arguments).context("tool call arguments")?;
        ensure!(
            call.finish == "tool_calls"
                && name == "get_weather"
                && args["city"].is_string()
                && !id.is_empty(),
            "unexpected tool call: {call:?}"
        );
        let follow = json!({"model": MODEL, "temperature": 0, "max_tokens": 512, "tools": tools, "messages": [
            user,
            {"role": "assistant", "content": call.content, "tool_calls": [{"id": id, "type": "function",
                "function": {"name": name, "arguments": arguments}}]},
            {"role": "tool", "tool_call_id": id, "content": "{\"temp_c\": 3, \"sky\": \"clear\"}"}]});
        let done = answer(&follow)?;
        record(
            json!({"event": "tool-call", "config": config(), "stream": stream, "request": ask,
            "call": call.json(), "follow_up": follow, "answer": done.json()}),
        )?;
        ensure!(
            done.finish == "stop" && !done.content.is_empty() && done.calls.is_empty(),
            "unexpected final answer: {done:?}"
        );
    }
    Ok(())
}
#[test]
#[ignore = "destructive; requires a dedicated acceptance serve under leoctl acquire"]
fn peer_kill() -> Result<()> {
    let c = live_client()?;
    let kill: usize = std::env::var("LEO_E2E_KILL")?.parse()?;
    ensure!(kill <= 1, "LEO_E2E_KILL must name rank 0 or 1");
    let idle = std::env::var("LEO_E2E_KILL_IDLE").as_deref() == Ok("1");
    let l = launch()?;
    let label = std::env::var("LEO_E2E_KILL_LABEL")
        .context("require an explicit launch label for the kill")?;
    ensure!(
        l["label"] == label && l["kind"] == "serve" && l["phase"] == "ready" && active_ranks(&l)?,
        "wrong launch for peer kill: {l}"
    );
    let r = &l["ranks"][kill];
    ensure!(r["rank"] == kill, "wrong rank in launch metadata");
    let pid = r["pid"]
        .as_u64()
        .filter(|&x| x > 1)
        .context("invalid rank pid")?
        .to_string();
    // The rank's SSH alias as the launch recorded it (rank 1 runs on this host, the lock host).
    let host = r["ssh"]
        .as_str()
        .filter(|h| !h.is_empty())
        .context("no ssh alias for the rank")?;
    ensure!(r["local"] == (kill == 1), "unexpected rank host");
    let mut stream = if idle {
        None
    } else {
        let t = &text()?;
        let ids = prompts::identity_prompts(&t.chat)?;
        let (path, req) = request(t, fixed(&ids, "fixed2048"), COUNT, false)?;
        let mut s = c.stream(path, &streaming(req))?;
        stream_read(&mut s, Some(10))?;
        Some(s)
    };
    ensure!(
        launch()?["run_dir"] == l["run_dir"],
        "launch changed before kill"
    );
    let mut cmd = if kill == 0 {
        let mut ssh = Command::new("ssh");
        ssh.args(["-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host]);
        ssh
    } else {
        Command::new("/bin/sh")
    };
    // PID reuse guard: the serving rank is the synced `<bin>/leo-rank` with no arguments (leoctl serve's
    // default). All dynamic input in this command is a validated decimal PID.
    let shell = format!("ps -o command= -p {pid} | grep -Eq '/[l]eo-rank *$' && kill -9 {pid}");
    if kill == 0 {
        cmd.arg(shell);
    } else {
        cmd.args(["-c", &shell]);
    }
    let start = Instant::now();
    ensure!(cmd.status()?.success(), "peer kill refused or failed");
    let end = if let Some(s) = &mut stream {
        let outcome = loop {
            let remaining = PEER_OBSERVE.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                break "timeout";
            }
            s.set_read_timeout(remaining)?;
            match s.next() {
                Ok(None) => break "eof",
                Ok(Some((_, data))) if data == "[DONE]" => break "done-without-error",
                Ok(Some((_, data)))
                    if serde_json::from_str::<Value>(&data)?["error"].is_object() =>
                {
                    break "error";
                }
                Ok(Some(_)) => (),
                Err(e)
                    if e.downcast_ref::<std::io::Error>().is_some_and(|e| {
                        matches!(
                            e.kind(),
                            std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                        )
                    }) =>
                {
                    break "timeout";
                }
                Err(e)
                    if e.downcast_ref::<std::io::Error>()
                        .is_some_and(|e| e.kind() == std::io::ErrorKind::ConnectionReset) =>
                {
                    break "reset";
                }
                Err(e) => return Err(e),
            }
        };
        Some((outcome, start.elapsed().as_secs_f64()))
    } else {
        None
    };
    let exited = loop {
        let now = launch()?;
        ensure!(
            now["run_dir"] == l["run_dir"],
            "launch changed during peer kill"
        );
        if now["ranks"]
            .as_array()
            .is_some_and(|rs| rs.len() == 2 && rs.iter().all(|r| r["exit_code"].is_number()))
            && now["exit_code"].is_number()
        {
            break Some(start.elapsed().as_secs_f64());
        }
        if start.elapsed() >= PEER_OBSERVE {
            break None;
        }
        thread::sleep(Duration::from_millis(50));
    };
    record(
        json!({"event":"peer-kill", "rank":kill, "idle":idle, "stream_end":end, "both_exited_s":exited,
        "run_dir":l["run_dir"], "status":launch()?}),
    )?;
    let stream_ok = end.is_none_or(|(why, sec)| {
        matches!(why, "error" | "eof" | "reset") && sec <= PEER_LIMIT.as_secs_f64()
    });
    ensure!(
        stream_ok && exited.is_some_and(|t| t <= PEER_LIMIT.as_secs_f64()),
        "peer failure (idle: {idle}) did not end both ranks within {PEER_LIMIT:?}: stream {end:?}, exited {exited:?}"
    );
    Ok(())
}

// Several requests in flight: the engine's running set (leo.toml `[serve] max_sequences`), interleaved per step or
// DSpark cycle. The launch must allow at least `LEO_E2E_STREAMS` sequences, or the extra requests queue.

/// Workload prompts per set in [`concurrent_equals_bench`].
const CONCURRENT_WORK: usize = 3;
/// Workload prompts loaded per set for [`concurrent_speed`] (requests reuse them in turn).
const SPEED_PROMPTS: usize = 12;

/// Runs `jobs` on `clients` threads at once: all start together, and each sends its next job as its previous one
/// ends (a closed loop), so `clients` requests are in flight until the jobs run out. Per job, in job order: when it
/// was sent, when it ended, and `run`'s result.
fn run_concurrent<J: Sync, R: Send>(
    jobs: &[J],
    clients: usize,
    run: impl Fn(&J) -> R + Sync,
) -> Vec<(Instant, Instant, R)> {
    assert!(clients > 0, "no clients");
    let next = AtomicUsize::new(0);
    let start = Barrier::new(clients);
    let slots: Vec<Mutex<Option<(Instant, Instant, R)>>> =
        jobs.iter().map(|_| Mutex::new(None)).collect();
    thread::scope(|s| {
        for _ in 0..clients {
            s.spawn(|| {
                start.wait();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(i) else { break };
                    let sent = Instant::now();
                    let r = run(job);
                    *slots[i].lock().unwrap() = Some((sent, Instant::now(), r));
                }
            });
        }
    });
    slots
        .into_iter()
        .map(|m| m.into_inner().unwrap().expect("every job ran"))
        .collect()
}

/// A barrier releases one worker per request. Joining the whole round before spawning the next
/// keeps arrivals out of the decode span of the previous round.
fn run_bursts<J: Sync, R: Send>(
    jobs: &[J],
    clients: usize,
    run: impl Fn(&J) -> R + Sync,
) -> Vec<(Instant, Instant, R)> {
    let mut out = Vec::with_capacity(jobs.len());
    for round in jobs.chunks(clients) {
        let start = Barrier::new(round.len());
        thread::scope(|s| {
            let workers: Vec<_> = round
                .iter()
                .map(|job| {
                    s.spawn(|| {
                        start.wait();
                        let sent = Instant::now();
                        let r = run(job);
                        (sent, Instant::now(), r)
                    })
                })
                .collect();
            out.extend(workers.into_iter().map(|w| w.join().unwrap()));
        });
    }
    out
}

#[test]
fn server_addr_takes_a_bare_authority() {
    let want = SocketAddr::from(([127, 0, 0, 1], 18080));
    assert_eq!(server_addr("127.0.0.1:18080").unwrap(), want);
}

#[test]
fn server_addr_takes_an_http_url() {
    let want = SocketAddr::from(([127, 0, 0, 1], 18080));
    assert_eq!(server_addr("http://127.0.0.1:18080").unwrap(), want);
}

#[test]
fn server_addr_takes_the_reported_v1_url() {
    let want = SocketAddr::from(([127, 0, 0, 1], 18080));
    assert_eq!(server_addr("http://127.0.0.1:18080/v1").unwrap(), want);
}

#[test]
fn server_addr_rejects_other_forms() {
    for url in [
        "",
        "127.0.0.1",
        "127.0.0.1:18080/v1",
        "https://127.0.0.1:18080",
        "http://127.0.0.1:18080/",
        "http://127.0.0.1:18080/v1/",
        "http://127.0.0.1:18080/v2",
    ] {
        let e = server_addr(url).unwrap_err().to_string();
        assert!(e.contains("http://ip:port[/v1]"), "{url:?}: {e}");
    }
    assert!(server_addr("http://10.0.0.1:18080/v1").is_err());
}

#[test]
fn burst_rounds_do_not_overlap() {
    let jobs = [0, 1, 2, 3, 4];
    let out = run_bursts(&jobs, 2, |&i| {
        if i == 0 {
            thread::sleep(Duration::from_millis(20));
        }
        i
    });
    for (i, row) in out.iter().enumerate() {
        assert_eq!(row.2, i);
    }
    for (i, j) in [(0, 2), (2, 4)] {
        let ended = out[i..j].iter().map(|r| r.1).max().unwrap();
        assert!(out[j..(j + 2).min(out.len())].iter().all(|r| r.0 >= ended));
    }
}

/// Linear percentile (as in the in-rank timing summary) of sorted TTFT samples.
fn ttft_percentile(sorted: &[f64], fraction: f64) -> Option<f64> {
    let i = sorted.len().checked_sub(1)? as f64 * fraction;
    let (lo, hi) = (sorted[i.floor() as usize], sorted[i.ceil() as usize]);
    Some(lo + (hi - lo) * i.fract())
}

#[test]
fn ttft_percentiles_are_interpolated() {
    let times = [10.0, 20.0, 30.0, 40.0];
    assert_eq!(ttft_percentile(&[], 0.9), None);
    assert_eq!(ttft_percentile(&[10.0], 0.9), Some(10.0));
    assert_eq!(ttft_percentile(&times, 0.5), Some(25.0));
    assert_eq!(ttft_percentile(&times, 0.9), Some(37.0));
}

fn env_parse<T: std::str::FromStr>(name: &str, default: T) -> Result<T>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    match std::env::var(name) {
        Ok(s) if !s.trim().is_empty() => s
            .trim()
            .parse()
            .with_context(|| format!("invalid {name} {s:?}")),
        _ => Ok(default),
    }
}

/// A comma-separated list from `name`, else `default`.
fn env_list(name: &str, default: &str) -> Vec<String> {
    let raw = std::env::var(name).unwrap_or_default();
    let raw = if raw.trim().is_empty() { default } else { &raw };
    raw.split(',')
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect()
}

/// The concurrent clients of [`concurrent_equals_bench`] (`LEO_E2E_STREAMS`, default 4).
fn streams() -> Result<usize> {
    let n = env_parse("LEO_E2E_STREAMS", 4usize)?;
    ensure!(n >= 1, "LEO_E2E_STREAMS must be at least 1");
    Ok(n)
}

/// The first `per_set` workload prompts of each of [`WORK_SETS`] (`LEO_E2E_WORKLOADS`) as chat requests of
/// [`WORK_TOKENS`] tokens, each with its bench record of `cfg` (`LEO_E2E_BENCH_WORK`) as a golden: name, body, golden.
fn work_goldens(t: &Text, cfg: &str, per_set: usize) -> Result<Vec<(String, Value, Golden)>> {
    let text = fs::read_to_string(env_path("LEO_E2E_WORKLOADS")?)?;
    let sets: Vec<String> = WORK_SETS.iter().map(|s| s.to_string()).collect();
    let work = bench::workload(&text, &sets, per_set)?;
    ensure!(
        work.len() == WORK_SETS.len() * per_set,
        "{} workload prompts, want {}",
        work.len(),
        WORK_SETS.len() * per_set
    );
    let refs = work_references(cfg)?;
    work.iter()
        .map(|p| {
            let name = format!("{} {}", p.set, p.id);
            let g = refs
                .get(&(p.set.clone(), p.id.to_string()))
                .with_context(|| format!("{name}: no bench record"))?;
            let (path, body) = request(t, &p.ids, WORK_TOKENS, false)?;
            ensure!(path == CHAT, "{name} does not round-trip via chat");
            let golden = Golden {
                prompt: name.clone(),
                prompt_tokens: p.ids.len(),
                tokens: g.tokens.clone(),
                logprob_hex: vec![],
                logprob_raw_hex: g.logprob_hex.clone(),
            };
            Ok((name, body, golden))
        })
        .collect()
}

/// What a concurrent request's answer must equal.
enum Want {
    /// A bench reference: [`compare`] with this `max_tokens` and rule (`exact`).
    Bench(Golden, usize, bool),
    /// The same request's answer served alone ([`sampled_answer`]).
    Alone(Value),
}

/// One request of [`concurrent_equals_bench`].
struct EqJob {
    name: String,
    path: &'static str,
    body: Value,
    stream: bool,
    want: Want,
}

impl EqJob {
    fn run(&self, c: Client) -> Result<Served> {
        if self.stream {
            stream_read(
                &mut c.stream(self.path, &streaming(self.body.clone()))?,
                None,
            )
        } else {
            full(c, self.path, &self.body)
        }
    }

    fn check(&self, s: &Served, codec: &TokCodec) -> Result<()> {
        match &self.want {
            Want::Bench(g, max, exact) => compare(s, g, codec, self.path, *max, *exact),
            Want::Alone(want) => {
                ensure!(
                    sampled_answer(s) == *want,
                    "{}: differs from the answer served alone",
                    self.name
                );
                Ok(())
            }
        }
    }
}

/// Keep strict comparisons unless explicitly measuring batched output up to rounding.
fn exact_under_load() -> Result<bool> {
    match env_parse("LEO_E2E_EXACT", 1u8)? {
        0 => Ok(false),
        1 => Ok(true),
        _ => bail!("LEO_E2E_EXACT must be 0 or 1"),
    }
}

/// Zero-based divergences; an early ending differs at the length of the common prefix. Average
/// logprob error only where the histories and token bytes still match (including last-bit differences).
fn divergence(got: &[TokenLogprob], want: &[TokenLogprob]) -> Value {
    let mut prefix = 0;
    let mut sum = 0.0;
    let mut first_lp = None;
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        if a.0 != b.0 {
            break;
        }
        if a.1 != b.1 {
            first_lp.get_or_insert(i);
        }
        sum += (f64::from(f32::from_bits(a.1)) - f64::from(f32::from_bits(b.1))).abs();
        prefix += 1;
    }
    let first_token = (prefix < got.len().max(want.len())).then_some(prefix);
    json!({"first_divergence": first_lp.or(first_token), "first_token_divergence": first_token,
        "first_logprob_divergence": first_lp, "common_prefix_tokens": prefix,
        "mean_abs_delta_logprob": (prefix > 0).then(|| sum / prefix as f64), "reference_tokens": want.len()})
}

#[test]
fn divergence_uses_only_the_matching_token_prefix() {
    let token = |b, lp: f32| TokenLogprob(vec![b], lp.to_bits());
    let want = [token(b'a', -1.), token(b'b', -2.), token(b'c', -3.)];
    let got = [token(b'a', -1.), token(b'b', -1.), token(b'd', -100.)];
    let d = divergence(&got, &want);
    assert_eq!(d["first_divergence"], 1);
    assert_eq!(d["first_token_divergence"], 2);
    assert_eq!(d["common_prefix_tokens"], 2);
    assert_eq!(d["mean_abs_delta_logprob"], 0.5);
    assert_eq!(divergence(&want[..1], &want)["first_divergence"], 1);
    assert!(divergence(&want, &want)["first_divergence"].is_null());
}

/// Check completed requests without a text stop string. Natural stop IDs (including EOS) are
/// not sent over HTTP; a `stop` finish ends below the token budget, while `length` exhausts it.
fn check_usage(s: &Served, prompt: usize, max: usize) -> Result<()> {
    let n = s.tokens.len();
    ensure!(
        s.usage == Some((prompt, n)),
        "unexpected usage: {:?}",
        s.usage
    );
    ensure!(
        (s.finish == "stop" && n < max) || (s.finish == "length" && n == max),
        "unexpected finish {:?} at {n} tokens (limit {max})",
        s.finish
    );
    Ok(())
}

fn bench_divergence(
    s: &Served,
    g: &Golden,
    codec: &TokCodec,
    path: &str,
    max: usize,
    bench_exact: bool,
) -> Result<Value> {
    check_usage(s, g.prompt_tokens, max)?;
    let eos = bench_exact && g.tokens.last() == Some(&EOS);
    let n = g.tokens.len() - usize::from(eos);
    let finish = if eos { "stop" } else { "length" };
    ensure!(
        g.logprob_raw_hex.len() == g.tokens.len(),
        "incomplete bench logprobs"
    );
    let want = g.tokens[..n]
        .iter()
        .zip(&g.logprob_raw_hex)
        .map(|(&id, lp)| {
            let mut bytes = codec.token_bytes(id);
            if path == COMPLETION {
                bytes = String::from_utf8_lossy(&bytes).as_bytes().to_vec();
            }
            let mut raw = [0; 4];
            hex::decode_to_slice(lp, &mut raw)?;
            Ok(TokenLogprob(bytes, u32::from_le_bytes(raw)))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut d = divergence(&s.tokens, &want);
    d["reference_finish"] = json!(finish);
    Ok(d)
}

#[test]
fn batched_survivor_can_reach_eos_after_the_bench_answer() -> Result<()> {
    let codec = &text()?.codec;
    let id = 42;
    let mut tokens = vec![id; 105];
    tokens.push(EOS);
    let g = Golden {
        prompt: "test".into(),
        prompt_tokens: 10,
        logprob_hex: vec![],
        logprob_raw_hex: vec!["000080bf".into(); tokens.len()],
        tokens,
    };
    let s = Served {
        tokens: (0..109)
            .map(|_| TokenLogprob(codec.token_bytes(id), (-1.0_f32).to_bits()))
            .collect(),
        finish: "stop".into(),
        usage: Some((g.prompt_tokens, 109)),
        ..Served::default()
    };
    let d = bench_divergence(&s, &g, codec, CHAT, COUNT, true)?;
    assert_eq!(d["first_token_divergence"], 105);
    assert_eq!(d["reference_finish"], "stop");
    assert_eq!(d["mean_abs_delta_logprob"], 0.0);
    assert!(compare(&s, &g, codec, CHAT, COUNT, true).is_err());
    let bad = Served {
        finish: "length".into(),
        ..s
    };
    assert!(
        check_usage(&bad, g.prompt_tokens, COUNT).is_err(),
        "length must exhaust the request budget"
    );
    Ok(())
}

impl EqJob {
    fn rounding(&self, s: &Served, codec: &TokCodec) -> Result<Value> {
        match &self.want {
            Want::Bench(g, max, exact) => bench_divergence(s, g, codec, self.path, *max, *exact),
            Want::Alone(want) => {
                let (prompt, _): (usize, usize) = serde_json::from_value(want["usage"].clone())?;
                let max = serde_json::from_value(self.body["max_tokens"].clone())?;
                check_usage(s, prompt, max)?;
                let tokens: Vec<(String, u32)> = serde_json::from_value(want["tokens"].clone())?;
                let tokens = tokens
                    .into_iter()
                    .map(|(bytes, bits)| Ok(TokenLogprob(hex::decode(bytes)?, bits)))
                    .collect::<Result<Vec<_>>>()?;
                let mut d = divergence(&s.tokens, &tokens);
                d["reference_finish"] = want["finish"].clone();
                Ok(d)
            }
        }
    }
}
/// The identity and regression prompts with their bench references of `cfg`, each streamed and not.
fn bench_jobs(t: &Text, cfg: &str) -> Result<Vec<EqJob>> {
    let identity = prompts::identity_prompts(&t.chat)?;
    let regression = regression::prompts()?;
    let mut jobs = Vec::new();
    for (inputs, file) in [
        (&identity, format!("identity-{cfg}.json")),
        (&regression, format!("regression-prompts-{cfg}.json")),
    ] {
        let refs = references(&file)?;
        ensure!(
            refs.len() == inputs.len(),
            "unexpected prompt count in {file}"
        );
        for ((name, ids), g) in inputs.iter().zip(refs) {
            ensure!(
                g.prompt == *name && g.prompt_tokens == ids.len(),
                "wrong reference metadata for {name} in {file}"
            );
            let (path, body) = request(t, ids, COUNT, false)?;
            for stream in [true, false] {
                jobs.push(EqJob {
                    name: name.clone(),
                    path,
                    body: body.clone(),
                    stream,
                    want: Want::Bench(g.clone(), COUNT, exact(cfg)),
                });
            }
        }
    }
    Ok(jobs)
}

/// `LEO_E2E_STREAMS` clients at once (closed loop) over the identity and regression prompts (each streamed and not), the
/// first [`CONCURRENT_WORK`] workload prompts per set (when `LEO_E2E_BENCH_WORK` is set) and the sampled request:
/// every answer equals bench as [`served_equals_bench`] compares it, and the sampled one equals its answer served
/// alone (`LEO_E2E_SAMPLED/sampled-<cfg>.json`: run [`sampled_request`] on a launch of the config first).
/// With `LEO_E2E_EXACT=0`, check response structure and report divergences instead of requiring byte equality.
#[test]
#[ignore = "two-Mac live serving under leoctl acquire"]
fn concurrent_equals_bench() -> Result<()> {
    let c = live_client()?;
    ready(c)?;
    let t = &text()?;
    let cfg = config();
    let n = streams()?;
    let strict = exact_under_load()?;
    let sampled = env_path("LEO_E2E_SAMPLED")?.join(format!("sampled-{cfg}.json"));
    let alone: Value =
        read_json(&sampled).context("run sampled_request on a launch of this config first")?;
    // The sampled request first, so it runs among the others.
    let mut jobs = vec![EqJob {
        name: "sampled".into(),
        path: CHAT,
        body: sampled_body(t)?,
        stream: false,
        want: Want::Alone(alone),
    }];
    jobs.extend(bench_jobs(t, &cfg)?);
    if std::env::var_os("LEO_E2E_BENCH_WORK").is_some() {
        for (name, body, g) in work_goldens(t, &cfg, CONCURRENT_WORK)? {
            jobs.push(EqJob {
                name,
                path: CHAT,
                body,
                stream: true,
                want: Want::Bench(g, WORK_TOKENS, true),
            });
        }
    }
    let start = Instant::now();
    let out = run_concurrent(&jobs, n, |j| j.run(c));
    let mut failures = Vec::new();
    let mut tokens = 0;
    for (j, (sent, ended, r)) in jobs.iter().zip(&out) {
        let checked = match r {
            Ok(s) if strict => j.check(s, &t.codec).map(|()| (s, Value::Null)),
            Ok(s) => j.rounding(s, &t.codec).map(|d| (s, d)),
            Err(e) => Err(anyhow!("{e:#}")),
        };
        let at = json!({"event": "concurrent-identity", "config": cfg, "streams": n, "prompt": j.name,
            "path": j.path, "stream": j.stream, "sent_s": sent.duration_since(start).as_secs_f64(),
            "ms": ended.duration_since(*sent).as_secs_f64() * 1e3});
        let mut v = at;
        v["exact"] = json!(strict);
        match checked {
            Ok((s, d)) => {
                if !strict {
                    v["divergence"] = d;
                }
                tokens += s.tokens.len();
                v["tokens"] = json!(s.tokens.len());
                v["finish"] = json!(s.finish);
                v["pass"] = json!(true);
            }
            Err(e) => {
                v["pass"] = json!(false);
                v["error"] = json!(format!("{e:#}"));
                failures.push(format!("{} stream={}: {e:#}", j.name, j.stream));
            }
        }
        record(v)?;
    }
    let wall = start.elapsed().as_secs_f64();
    record(
        json!({"event": "concurrent-identity-summary", "config": cfg, "streams": n, "requests": jobs.len(),
        "failed": failures.len(), "tokens": tokens, "wall_s": wall, "aggregate_tok_s": tokens as f64 / wall}),
    )?;
    ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// [`concurrent_speed`]'s requests of `set` (`code`: HumanEval and MBPP in turn, `gsm8k`: greedy, [`WORK_TOKENS`];
/// `thinking`: the GSM8K prompts in thinking mode, a seed per prompt, `think` tokens), streamed with logprobs: (id,
/// chat body).
fn speed_prompts(t: &Text, set: &str, think: usize) -> Result<Vec<(String, Value)>> {
    let work = fs::read_to_string(env_path("LEO_E2E_WORKLOADS")?)?;
    let load = |name: &str, n: usize| -> Result<Vec<(String, String)>> {
        let w = bench::workload(&work, &[name.to_string()], n)?;
        ensure!(w.len() == n, "{} {name} prompts, want {n}", w.len());
        w.iter()
            .map(|p| {
                let content = chat_content(t, &p.ids)?
                    .with_context(|| format!("{name} {} does not round-trip via chat", p.id))?;
                Ok((format!("{name}/{}", p.id), content))
            })
            .collect()
    };
    let greedy = |(id, content): (String, String)| {
        let body = json!({"model": MODEL, "temperature": 0, "max_tokens": WORK_TOKENS, "logprobs": true,
            "messages": [{"role": "user", "content": content}]});
        (id, body)
    };
    Ok(match set {
        "code" => {
            let (h, m) = (
                load("humaneval", SPEED_PROMPTS / 2)?,
                load("mbpp", SPEED_PROMPTS / 2)?,
            );
            h.into_iter()
                .zip(m)
                .flat_map(|(a, b)| [a, b])
                .map(greedy)
                .collect()
        }
        "gsm8k" => load("gsm8k", SPEED_PROMPTS)?
            .into_iter()
            .map(greedy)
            .collect(),
        "thinking" => load("gsm8k", SPEED_PROMPTS)?
            .into_iter()
            .enumerate()
            .map(|(i, (id, content))| {
                let body = json!({"model": MODEL, "reasoning_effort": "high", "top_p": 0.95,
                    "seed": 1000 + i, "max_tokens": think, "logprobs": true,
                    "messages": [{"role": "user", "content": content}]});
                (id, body)
            })
            .collect(),
        "mix" => {
            let code = speed_prompts(t, "code", think)?;
            let gsm8k = speed_prompts(t, "gsm8k", think)?;
            let thinking = speed_prompts(t, "thinking", think)?;
            code.into_iter()
                .zip(gsm8k)
                .zip(thinking)
                .flat_map(|((a, b), c)| [a, b, (format!("thinking/{}", c.0), c.1)])
                .collect()
        }
        other => bail!("unknown LEO_E2E_SPEED_SETS entry {other:?}"),
    })
}

/// Serving speed with several streams: for each set of `LEO_E2E_SPEED_SETS` (default `code,gsm8k,thinking`, see
/// [`speed_prompts`]) and each stream count, `LEO_E2E_ARRIVALS=closed` refills slots as they free up;
/// `burst` sends full barrier rounds, rounding up the number of requests from max(6, 2·S).
/// Per request: TTFT (send to the first token event) and served decode rate ([`span_tok_s`]).
/// Per cell: p50/p90 TTFT, p50 and pooled served decode rate, plus the aggregate completion rate from
/// first send to last end. One uncounted warm-up request first.
#[test]
#[ignore = "timing live two-Mac serving under leoctl acquire"]
fn concurrent_speed() -> Result<()> {
    let c = live_client()?;
    ready(c)?;
    let t = &text()?;
    let cfg = config();
    let think = env_parse("LEO_E2E_THINK_TOKENS", 1024usize)?;
    let cap = env_parse("LEO_E2E_CONCURRENT_MAX_TOKENS", usize::MAX)?;
    let arrivals = std::env::var("LEO_E2E_ARRIVALS").unwrap_or_else(|_| "closed".into());
    ensure!(
        matches!(arrivals.as_str(), "closed" | "burst"),
        "LEO_E2E_ARRIVALS must be closed or burst"
    );
    ensure!(cap >= 2, "concurrent max tokens must be at least 2");
    let counts = env_list("LEO_E2E_SPEED_STREAMS", "1,2,4,6")
        .iter()
        .map(|s| {
            let n: usize = s
                .parse()
                .with_context(|| format!("invalid LEO_E2E_SPEED_STREAMS entry {s:?}"))?;
            ensure!(n >= 1, "LEO_E2E_SPEED_STREAMS entries must be at least 1");
            Ok(n)
        })
        .collect::<Result<Vec<usize>>>()?;
    let sets = env_list("LEO_E2E_SPEED_SETS", "code,gsm8k,thinking");
    let prompts = sets
        .iter()
        .map(|s| {
            let mut prompts = speed_prompts(t, s, think)?;
            for (_, body) in &mut prompts {
                let tokens = body["max_tokens"].as_u64().context("missing max_tokens")?;
                body["max_tokens"] = json!(tokens.min(cap as u64));
            }
            Ok((s.clone(), prompts))
        })
        .collect::<Result<Vec<_>>>()?;
    let (_, first) = prompts.first().context("no LEO_E2E_SPEED_SETS")?;
    Arrivals::read(c, &first[0].1).context("warm-up")?;
    let mut failures = Vec::new();
    for (set, list) in &prompts {
        for &s in &counts {
            let requests = (2 * s).max(6);
            let requests = if arrivals == "burst" {
                requests.next_multiple_of(s)
            } else {
                requests
            };
            let jobs: Vec<_> = (0..requests).map(|i| &list[i % list.len()]).collect();
            let run = |(_, body): &&(String, Value)| Arrivals::read(c, body);
            let out = if arrivals == "burst" {
                run_bursts(&jobs, s, run)
            } else {
                run_concurrent(&jobs, s, run)
            };
            let (mut ttfts, mut stamps, mut tokens, mut failed) = (Vec::new(), Vec::new(), 0, 0);
            for (i, ((id, _), (sent, ended, r))) in jobs.iter().zip(&out).enumerate() {
                let mut v = json!({"event": "concurrent-speed", "config": cfg, "set": set, "streams": s,
                    "arrivals": arrivals,
                    "index": i, "id": id, "ms": ended.duration_since(*sent).as_secs_f64() * 1e3});
                match r {
                    Ok(a) => {
                        let st = a.stamps();
                        let ttft = st
                            .first()
                            .map(|f| f.duration_since(*sent).as_secs_f64() * 1e3);
                        let n = a.usage["completion_tokens"]
                            .as_u64()
                            .map_or(a.tokens(), |n| n as usize);
                        tokens += n;
                        v["tokens"] = json!(n);
                        v["response_id"] = json!(a.id);
                        v["finish"] = json!(a.finish);
                        v["ttft_ms"] = json!(ttft);
                        v["tok_s_span"] = json!(span_tok_s(&st));
                        ttfts.extend(ttft);
                        stamps.push(st);
                    }
                    Err(e) => {
                        failed += 1;
                        v["error"] = json!(format!("{e:#}"));
                        failures.push(format!("{set} streams={s} {id}: {e:#}"));
                    }
                }
                record(v)?;
            }
            let first = out.iter().map(|o| o.0).min().context("no requests")?;
            let last = out.iter().map(|o| o.1).max().context("no requests")?;
            let wall = last.duration_since(first).as_secs_f64();
            let runs: Vec<&[Instant]> = stamps.iter().map(|s| &s[..]).collect();
            ttfts.sort_unstable_by(f64::total_cmp);
            let ttft_p50 = ttft_percentile(&ttfts, 0.5);
            record(
                json!({"event": "concurrent-speed-summary", "config": cfg, "set": set, "streams": s,
                "arrivals": arrivals, "requests": jobs.len(), "failed": failed, "tokens": tokens, "wall_s": wall,
                "aggregate_tok_s": tokens as f64 / wall,
                "ttft_ms_median": ttft_p50,
                "ttft_ms_p50": ttft_p50,
                "ttft_ms_p90": ttft_percentile(&ttfts, 0.9),
                "ttft_ms_max": ttfts.iter().copied().reduce(f64::max),
                "speed": speed_summary(&runs)}),
            )?;
        }
    }
    ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// [`verify_moe_cells`]' prompts of `set`: `code` alternates HumanEval and MBPP, `prose` cycles [`PROSE`]. Each is a
/// thinking-mode chat request (`reasoning_effort` high, `top_p` 0.95; the chat recipe fixes temperature 1.0), a seed
/// per prompt index, logprobs, `tokens` max tokens. Separate from [`speed_prompts`], whose settings stay as they are.
fn verify_moe_prompts(
    t: &Text,
    set: &str,
    n: usize,
    tokens: usize,
) -> Result<Vec<(String, Value)>> {
    let contents: Vec<(String, String)> = match set {
        "code" => {
            let work = fs::read_to_string(env_path("LEO_E2E_WORKLOADS")?)?;
            let load = |name: &str, n: usize| -> Result<Vec<(String, String)>> {
                let w = bench::workload(&work, &[name.to_string()], n)?;
                ensure!(w.len() == n, "{} {name} prompts, want {n}", w.len());
                w.iter()
                    .map(|p| {
                        let content = chat_content(t, &p.ids)?.with_context(|| {
                            format!("{name} {} does not round-trip via chat", p.id)
                        })?;
                        Ok((format!("{name}/{}", p.id), content))
                    })
                    .collect()
            };
            let (h, m) = (load("humaneval", n.div_ceil(2))?, load("mbpp", n / 2)?);
            let mut m = m.into_iter();
            h.into_iter()
                .flat_map(|a| [Some(a), m.next()])
                .flatten()
                .collect()
        }
        "prose" => (0..n)
            .map(|i| {
                (
                    format!("prose/{}", i % PROSE.len()),
                    PROSE[i % PROSE.len()].to_string(),
                )
            })
            .collect(),
        other => bail!("unknown LEO_E2E_VERIFY_SETS entry {other:?} (code, prose)"),
    };
    Ok(contents
        .into_iter()
        .enumerate()
        .map(|(i, (id, content))| {
            let body = json!({"model": MODEL, "reasoning_effort": "high", "top_p": 0.95,
                "seed": 2000 + i, "max_tokens": tokens, "logprobs": true,
                "messages": [{"role": "user", "content": content}]});
            (id, body)
        })
        .collect())
}

/// Clients for the verification MoE traffic probe (tools/verify-moe-report.py): thinking-mode code and prose cells at
/// one or several concurrent streams, run against a launch with `--verify-moe-trace` (docs/dspark.md section 13).
/// `LEO_E2E_VERIFY_SETS` (default `code,prose`), `LEO_E2E_VERIFY_STREAMS` (default `1,4`), `LEO_E2E_VERIFY_TOKENS`
/// (default 128), `LEO_E2E_VERIFY_WAVES` (default 1: each cell sends `streams * waves` requests, `streams` at once,
/// refilled as they finish). One uncounted warm-up request first. Per request a `verify-moe-cell` record with the
/// response ID, usage, finish reason and wall-clock send/end (Unix ms) for joining with the rank files; per cell a
/// `verify-moe-cell-summary`. The same seeds and prompts per cell in every launch, so d1 and d5 runs are paired.
#[test]
#[ignore = "timing live two-Mac serving under leoctl acquire"]
fn verify_moe_cells() -> Result<()> {
    let c = live_client()?;
    ready(c)?;
    let t = &text()?;
    let cfg = config();
    let tokens = env_parse("LEO_E2E_VERIFY_TOKENS", 128usize)?;
    let waves = env_parse("LEO_E2E_VERIFY_WAVES", 1usize)?;
    ensure!(tokens >= 2 && waves >= 1, "tokens must be >= 2, waves >= 1");
    let counts = env_list("LEO_E2E_VERIFY_STREAMS", "1,4")
        .iter()
        .map(|s| {
            let n: usize = s
                .parse()
                .with_context(|| format!("invalid LEO_E2E_VERIFY_STREAMS entry {s:?}"))?;
            ensure!(n >= 1, "LEO_E2E_VERIFY_STREAMS entries must be at least 1");
            Ok(n)
        })
        .collect::<Result<Vec<usize>>>()?;
    let sets = env_list("LEO_E2E_VERIFY_SETS", "code,prose");
    let most = counts.iter().max().context("no streams")? * waves;
    let lists = sets
        .iter()
        .map(|s| Ok((s.clone(), verify_moe_prompts(t, s, most, tokens)?)))
        .collect::<Result<Vec<_>>>()?;
    Arrivals::read(c, &lists[0].1[0].1).context("warm-up")?;
    let unix_ms = |at: Instant| {
        let ago = Instant::now().duration_since(at);
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.saturating_sub(ago).as_millis() as u64)
            .unwrap_or(0)
    };
    let mut failures = Vec::new();
    for (set, list) in &lists {
        for &s in &counts {
            let jobs: Vec<_> = list.iter().take(s * waves).collect();
            let out = run_concurrent(&jobs, s, |(_, body)| Arrivals::read(c, body));
            let (mut stamps, mut tokens_out, mut failed) = (Vec::new(), 0, 0);
            for (i, ((id, _), (sent, ended, r))) in jobs.iter().zip(&out).enumerate() {
                let mut v = json!({"event": "verify-moe-cell", "config": cfg, "set": set, "streams": s,
                    "index": i, "id": id, "seed": 2000 + i, "sent_unix_ms": unix_ms(*sent),
                    "ended_unix_ms": unix_ms(*ended),
                    "ms": ended.duration_since(*sent).as_secs_f64() * 1e3});
                match r {
                    Ok(a) => {
                        let st = a.stamps();
                        let n = a.usage["completion_tokens"]
                            .as_u64()
                            .map_or(a.tokens(), |n| n as usize);
                        tokens_out += n;
                        v["tokens"] = json!(n);
                        v["response_id"] = json!(a.id);
                        v["finish"] = json!(a.finish);
                        v["ttft_ms"] = json!(
                            st.first()
                                .map(|f| f.duration_since(*sent).as_secs_f64() * 1e3)
                        );
                        v["tok_s_span"] = json!(span_tok_s(&st));
                        stamps.push(st);
                    }
                    Err(e) => {
                        failed += 1;
                        v["error"] = json!(format!("{e:#}"));
                        failures.push(format!("{set} streams={s} {id}: {e:#}"));
                    }
                }
                record(v)?;
            }
            let first = out.iter().map(|o| o.0).min().context("no requests")?;
            let last = out.iter().map(|o| o.1).max().context("no requests")?;
            let runs: Vec<&[Instant]> = stamps.iter().map(|s| &s[..]).collect();
            record(
                json!({"event": "verify-moe-cell-summary", "config": cfg, "set": set, "streams": s,
                "requests": jobs.len(), "failed": failed, "tokens": tokens_out,
                "wall_s": last.duration_since(first).as_secs_f64(), "speed": speed_summary(&runs)}),
            )?;
        }
    }
    ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// Start two streams and observe output from both before opening two more, so the late requests join streams that
/// already decode. Both waves contain a greedy and a seeded sampled request; the session checks how each request
/// decoded and its digests in the rank logs, rather than inferring the mode from HTTP timing.
#[test]
#[ignore = "timing live two-Mac serving under leoctl acquire"]
fn staggered_join() -> Result<()> {
    const EARLY: usize = 2;
    const STREAMS: usize = 4;
    const EARLY_TOKENS: usize = 12;
    let limit = env_parse("LEO_E2E_CONCURRENT_MAX_TOKENS", 1024usize)?.min(1024);
    ensure!(
        limit > 2 * EARLY_TOKENS,
        "staggered streams must outlast both arrival barriers"
    );
    let c = live_client()?;
    ready(c)?;
    let t = &text()?;
    let inputs = prompts::identity_prompts(&t.chat)?;
    let ids = fixed(&inputs, "fixed128");
    let (path, body) = request(t, ids, limit, false)?;
    let bodies: Vec<_> = (0..STREAMS)
        .map(|i| {
            let mut body = streaming(body.clone());
            if i % 2 == 1 {
                body["temperature"] = json!(0.8);
                body["seed"] = json!(1234 + i);
            }
            body
        })
        .collect();
    let start = Instant::now();
    let mut early = Vec::new();
    for body in &bodies[..EARLY] {
        let sent = Instant::now();
        let mut stream = c.stream(path, body)?;
        let head = stream_read(&mut stream, Some(EARLY_TOKENS))
            .context("early stream never reached the arrival barrier")?;
        early.push((sent, stream, head));
    }
    let rows = thread::scope(|scope| -> Result<Vec<_>> {
        let mut clients = Vec::new();
        for (i, (sent, mut stream, head)) in early.into_iter().enumerate() {
            clients.push(scope.spawn(move || -> Result<_> {
                let prefix = head.tokens.len();
                let result = stream_continue(&mut stream, head, None)?;
                Ok((i, sent, Instant::now(), prefix, result))
            }));
        }
        for (i, body) in bodies.iter().enumerate().skip(EARLY) {
            clients.push(scope.spawn(move || -> Result<_> {
                let sent = Instant::now();
                let result = stream_read(&mut c.stream(path, body)?, None)?;
                Ok((i, sent, Instant::now(), 0, result))
            }));
        }
        clients
            .into_iter()
            .map(|client| client.join().expect("staggered client thread"))
            .collect()
    })?;
    let ms = |at: Instant| at.duration_since(start).as_secs_f64() * 1e3;
    let mut tokens = 0;
    for (i, sent, ended, prefix, s) in &rows {
        check_usage(s, ids.len(), limit).with_context(|| format!("staggered stream {i}"))?;
        let rate = span_tok_s(&s.stamps).context("staggered stream missing token timing")?;
        let request_id =
            s.id.as_deref()
                .and_then(|id| {
                    id.strip_prefix("chatcmpl-")
                        .or_else(|| id.strip_prefix("cmpl-"))
                })
                .context("missing staggered response ID")?
                .parse::<u64>()?;
        let first = s.stamps[0];
        tokens += s.tokens.len();
        record(
            json!({"event": "staggered-join", "stream": i, "request_id": request_id, "early": *i < EARLY,
            "sampled": i % 2 == 1, "prefix_before_join": prefix, "limit": limit,
            "tokens": s.tokens.len(), "finish": s.finish, "sent_ms": ms(*sent), "first_ms": ms(first),
            "ended_ms": ms(*ended), "ttft_ms": ms(first) - ms(*sent), "tok_s_span": rate}),
        )?;
    }
    let first = rows
        .iter()
        .map(|r| r.1)
        .min()
        .context("no staggered streams")?;
    let last = rows
        .iter()
        .map(|r| r.2)
        .max()
        .context("no staggered streams")?;
    let wall = last.duration_since(first).as_secs_f64();
    record(
        json!({"event": "staggered-join-summary", "streams": STREAMS, "early": EARLY,
        "tokens": tokens, "wall_s": wall, "aggregate_tok_s": tokens as f64 / wall}),
    )?;
    Ok(())
}
/// Cancels among running streams. Five clients at once: a 16K prompt disconnected 1 s after it was sent (mid
/// prefill), fixed2048 disconnected after 20 tokens (mid decode), fixed128 ending on a stop string, and two
/// survivors (fixed128 streamed, stage0-reasoning full). Then fixed128 runs alone and must equal bench; the launch must still
/// be ready with both ranks running. In exact mode compare the survivors with bench; otherwise check their
/// framing, usage and finish independently and record any divergence.
#[test]
#[ignore = "two-Mac live serving under leoctl acquire"]
fn cancel_under_load() -> Result<()> {
    let c = live_client()?;
    ready(c)?;
    let t = &text()?;
    let codec = &t.codec;
    let inputs = prompts::identity_prompts(&t.chat)?;
    let cfg = config();
    let exact = exact(&cfg);
    let strict = exact_under_load()?;
    let refs = references(&format!("identity-{cfg}.json"))?;
    let golden = |name: &str| {
        refs.iter()
            .find(|g| g.prompt == name)
            .with_context(|| format!("missing {name} reference"))
    };
    const SURVIVOR: &str = "stage0-reasoning";
    let (g128, g_surv) = (golden("fixed128")?, golden(SURVIVOR)?);
    let (short_path, short) = request(t, fixed(&inputs, "fixed128"), COUNT, false)?;
    let (long_path, long) = request(t, fixed(&inputs, "fixed2048"), COUNT, false)?;
    let (surv_path, surv) = request(t, fixed(&inputs, SURVIVOR), COUNT, false)?;
    let (huge_path, huge) = request(t, &prompts::timed_prompt(&t.chat, 16_384, 0)?, 8, false)?;
    let reference_stop = strict.then(|| stop_case(codec, g128, exact)).transpose()?;
    let mut stopped = streaming(short.clone());
    // A short sentence boundary is much more likely to survive batched rounding than the
    // reference's particular three-token phrase. The exact path still uses that phrase.
    let (stop, before) = reference_stop
        .as_ref()
        .map_or((". ", None), |(stop, prefix)| {
            (stop.as_str(), Some(prefix.as_str()))
        });
    stopped["stop"] = json!(stop);
    let check_completion = |s: &Served, g: &Golden, path: &str| -> Result<Value> {
        if strict {
            compare(s, g, codec, path, COUNT, exact)?;
            Ok(Value::Null)
        } else {
            bench_divergence(s, g, codec, path, COUNT, exact)
        }
    };
    let start = Barrier::new(5);
    let t0 = Instant::now();
    let ms = || t0.elapsed().as_secs_f64() * 1e3;
    type Case = Result<Value>;
    let cases: Vec<(&str, Case)> = thread::scope(|s| {
        let prefill = s.spawn(|| -> Case {
            start.wait();
            let r = c.send(huge_path, Some(&streaming(huge.clone())))?;
            thread::sleep(Duration::from_secs(1));
            drop(r);
            Ok(json!({"dropped_ms": ms()}))
        });
        let decode = s.spawn(|| -> Case {
            start.wait();
            let mut st = c.stream(long_path, &streaming(long.clone()))?;
            let p = stream_read(&mut st, Some(20))?;
            drop(st);
            Ok(json!({"tokens": p.tokens.len(), "dropped_ms": ms()}))
        });
        let stop = s.spawn(|| -> Case {
            start.wait();
            let r = stream_read(&mut c.stream(short_path, &stopped)?, None)?;
            check_stop_response(&r, stop, before)?;
            Ok(json!({"tokens": r.tokens.len(), "finish": r.finish, "stop_string": stop, "ended_ms": ms()}))
        });
        let streamed = s.spawn(|| -> Case {
            start.wait();
            let r = stream_read(&mut c.stream(short_path, &streaming(short.clone()))?, None)?;
            let divergence = check_completion(&r, g128, short_path)?;
            Ok(json!({"tokens": r.tokens.len(), "finish": r.finish, "ended_ms": ms(), "divergence": divergence}))
        });
        let whole = s.spawn(|| -> Case {
            start.wait();
            let r = full(c, surv_path, &surv)?;
            let divergence = check_completion(&r, g_surv, surv_path)?;
            Ok(json!({"tokens": r.tokens.len(), "finish": r.finish, "ended_ms": ms(), "divergence": divergence}))
        });
        [
            ("disconnect-during-prefill", prefill),
            ("disconnect-during-decode", decode),
            ("stop-string", stop),
            ("survivor-fixed128", streamed),
            ("survivor-stage0-reasoning", whole),
        ]
        .map(|(name, h)| (name, h.join().expect("client thread")))
        .into()
    });
    let after = (|| -> Case {
        let sent = Instant::now();
        let s = full(c, short_path, &short)?;
        let r_ms = sent.elapsed().as_secs_f64() * 1e3;
        compare(&s, g128, codec, short_path, COUNT, exact)?;
        ready(c)?;
        let l = launch()?;
        ensure!(
            l["phase"] == "ready" && active_ranks(&l)?,
            "launch not healthy: {l}"
        );
        Ok(json!({"tokens": s.tokens.len(), "finish": s.finish, "r_ms": r_ms}))
    })();
    let mut failures = Vec::new();
    for (case, r) in cases.into_iter().chain([("after", after)]) {
        let mut v = match r {
            Ok(mut v) => {
                v["pass"] = json!(true);
                v
            }
            Err(e) => {
                failures.push(format!("{case}: {e:#}"));
                json!({"pass": false, "error": format!("{e:#}")})
            }
        };
        v["event"] = json!("cancel-under-load");
        v["config"] = json!(cfg);
        v["case"] = json!(case);
        record(v)?;
    }
    ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// Two requests sharing a 16K prefix (4 prefix-cache blocks), sent at once after a warm-up request with the same
/// prefix: both hit the cache and equal their cold answers. The cold answers (three requests: the warm-up's and the
/// pair's) come from `LEO_E2E_PREFIX_REF/shared-prefix-<cfg>.json`: written by the first run, on a launch with the
/// prefix cache off (no request may report cached tokens), compared by the next, on a launch with it on.
#[test]
#[ignore = "two-Mac live serving under leoctl acquire"]
fn concurrent_prefix_hits() -> Result<()> {
    let c = live_client()?;
    ready(c)?;
    let t = &text()?;
    let cfg = config();
    let base = prompts::timed_prompt(&t.chat, 16_384, 5)?;
    let bodies = (0..3)
        .map(|i| {
            let mut ids = base.clone();
            ids.extend(t.codec.tokenizer().encode(&format!(
                "\n\nFollow-up {i}: list three facts about the deep ocean.\n"
            ))?);
            let (path, body) = request(t, &ids, 64, true)?;
            ensure!(path == COMPLETION, "raw ids go to completions");
            Ok((format!("shared-{i}"), streaming(body)))
        })
        .collect::<Result<Vec<(String, Value)>>>()?;
    let one = |body: &Value| stream_read(&mut c.stream(COMPLETION, body)?, None);
    let file = env_path("LEO_E2E_PREFIX_REF")?.join(format!("shared-prefix-{cfg}.json"));
    if !file.exists() {
        let mut answers = serde_json::Map::new();
        for (name, body) in &bodies {
            let s = one(body)?;
            ensure!(
                s.cached.unwrap_or(0) == 0,
                "{name}: {:?} cached tokens; the cold record needs a launch with the prefix cache off",
                s.cached
            );
            answers.insert(name.clone(), sampled_answer(&s));
        }
        fs::create_dir_all(file.parent().context("no parent")?)?;
        fs::write(&file, format!("{}\n", Value::Object(answers)))?;
        return record(json!({"event": "shared-prefix", "config": cfg, "written": file}));
    }
    let want: Value = read_json(&file)?;
    // The warm-up alone: its insert lands before the pair is admitted (requests admitted together both miss).
    let warm = one(&bodies[0].1);
    let pair = run_concurrent(&bodies[1..], 2, |(_, body)| one(body));
    let mut failures = Vec::new();
    for ((name, _), (warmup, r)) in bodies
        .iter()
        .zip(std::iter::once((true, warm)).chain(pair.into_iter().map(|(_, _, r)| (false, r))))
    {
        let checked = r.and_then(|s| {
            ensure!(
                sampled_answer(&s) == want[name],
                "{name}: differs from its cold answer"
            );
            ensure!(
                warmup || s.cached.unwrap_or(0) > 0,
                "{name}: no prefix-cache hit (cached {:?})",
                s.cached
            );
            Ok(s)
        });
        let v = match checked {
            Ok(s) => {
                json!({"event": "shared-prefix", "config": cfg, "request": name, "warmup": warmup,
                "prompt_tokens": s.usage.map(|u| u.0), "cached": s.cached, "pass": true})
            }
            Err(e) => {
                failures.push(format!("{name}: {e:#}"));
                json!({"event": "shared-prefix", "config": cfg, "request": name, "warmup": warmup,
                    "pass": false, "error": format!("{e:#}")})
            }
        };
        record(v)?;
    }
    ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// A drain (preemption) under load, on a launch run for it (`leoctl serve -- --drain-grace G`; it ends the launch):
/// four streams (fixed128, stage0-reasoning, fixed2048 and a 2K prompt asking for 4096 tokens) each get a first
/// token, then SIGUSR1 goes to the launcher, `LEO_E2E_DRAIN_PID` (the session's recorded `leoctl serve` PID, checked
/// against `launch.json`'s `launcher_pid`). Each stream either completes equal to bench (the 4096-token one has no
/// reference) or ends with the server's shutdown error within G + 5 s (`LEO_E2E_DRAIN_GRACE_S` = G), and at least
/// one ends so; a new connection is refused; the launcher and both ranks exit 0. (The session checks both ranks'
/// prefix flush in their logs.)
/// With `LEO_E2E_EXACT=0`, completed requests may differ from bench (the default policy can batch them).
#[test]
#[ignore = "destructive: drains the launch under leoctl acquire"]
fn preempt_under_load() -> Result<()> {
    const SHUTDOWN: &str = "server shutting down";
    let c = live_client()?;
    ready(c)?;
    let pid: u32 = std::env::var("LEO_E2E_DRAIN_PID")
        .context("LEO_E2E_DRAIN_PID: the launcher PID the session recorded")?
        .parse()?;
    ensure!(pid > 1, "invalid LEO_E2E_DRAIN_PID");
    let grace = Duration::from_secs(
        std::env::var("LEO_E2E_DRAIN_GRACE_S")
            .context("LEO_E2E_DRAIN_GRACE_S: the launch's --drain-grace")?
            .parse()?,
    );
    let l = launch()?;
    ensure!(
        l["kind"] == "serve"
            && l["phase"] == "ready"
            && l["launcher_pid"] == pid
            && active_ranks(&l)?,
        "wrong launch for the drain (launcher pid {pid}): {l}"
    );
    let t = &text()?;
    let codec = &t.codec;
    let inputs = prompts::identity_prompts(&t.chat)?;
    let cfg = config();
    let exact = exact(&cfg);
    let strict = exact_under_load()?;
    let refs = references(&format!("identity-{cfg}.json"))?;
    let mut jobs = Vec::new();
    for name in ["fixed128", "stage0-reasoning", "fixed2048"] {
        let g = refs
            .iter()
            .find(|g| g.prompt == name)
            .with_context(|| format!("missing {name} reference"))?;
        let (path, body) = request(t, fixed(&inputs, name), COUNT, false)?;
        jobs.push((name.to_string(), path, streaming(body), Some(g)));
    }
    let (path, body) = request(t, &prompts::timed_prompt(&t.chat, 2048, 1)?, 4096, false)?;
    jobs.push(("long-4096".into(), path, streaming(body), None));
    let first = Barrier::new(jobs.len() + 1);
    let (signalled, outcomes, refused) = thread::scope(|s| -> Result<_> {
        let handles: Vec<_> = jobs
            .iter()
            .map(|(_, path, body, _)| {
                let first = &first;
                s.spawn(move || {
                    // Every thread reaches the barrier, also after an error.
                    let opened = c
                        .stream(path, body)
                        .and_then(|mut st| stream_read(&mut st, Some(1)).map(|p| (st, p)));
                    first.wait();
                    let r = opened.and_then(|(mut st, p)| stream_continue(&mut st, p, None));
                    (Instant::now(), r)
                })
            })
            .collect();
        first.wait();
        let signalled = Instant::now();
        let sent = Command::new("kill")
            .args(["-USR1", &pid.to_string()])
            .status();
        thread::sleep(Duration::from_millis(500));
        let drain_timeout = Duration::from_secs(10);
        let refused = c
            .with_timeout(drain_timeout)
            .send("/v1/models", None)
            .and_then(Client::response)
            .is_err();
        let outcomes: Vec<_> = handles
            .into_iter()
            .map(|h| h.join().expect("client thread"))
            .collect();
        ensure!(sent?.success(), "kill -USR1 {pid} failed");
        Ok((signalled, outcomes, refused))
    })?;
    let mut failures = Vec::new();
    let mut cut = 0;
    let bound = grace + Duration::from_secs(5);
    for ((name, path, _, g), (ended, r)) in jobs.iter().zip(outcomes) {
        let after_ms = ended.duration_since(signalled).as_secs_f64() * 1e3;
        let mut v = json!({"event": "preempt-under-load", "config": cfg, "request": name, "after_signal_ms": after_ms});
        let checked = match r {
            Ok(s) => {
                v["outcome"] = json!("completed");
                v["tokens"] = json!(s.tokens.len());
                g.map_or(Ok(()), |g| {
                    if strict {
                        compare(&s, g, codec, path, COUNT, exact)
                    } else {
                        bench_divergence(&s, g, codec, path, COUNT, exact).map(|d| {
                            v["divergence"] = d;
                        })
                    }
                })
            }
            Err(e) if format!("{e:#}").contains(SHUTDOWN) => {
                cut += 1;
                v["outcome"] = json!("shutdown-error");
                ensure!(
                    ended.duration_since(signalled) <= bound,
                    "{name}: the shutdown error came {after_ms:.0} ms after the signal"
                );
                Ok(())
            }
            Err(e) => Err(e),
        };
        if let Err(e) = checked {
            v["error"] = json!(format!("{e:#}"));
            failures.push(format!("{name}: {e:#}"));
        }
        v["pass"] = json!(v["error"].is_null());
        record(v)?;
    }
    // The launcher ends once both ranks have (rank 0 after its drain, rank 1 when rank 0 closes the engine).
    let exited = loop {
        let now = launch()?;
        ensure!(
            now["run_dir"] == l["run_dir"],
            "launch changed during the drain"
        );
        if now["exit_code"].is_number() {
            break Some(now);
        }
        if signalled.elapsed() >= grace + Duration::from_secs(60) {
            break None;
        }
        thread::sleep(Duration::from_millis(200));
    };
    let exit_s = signalled.elapsed().as_secs_f64();
    let clean = exited.as_ref().is_some_and(|l| {
        l["exit_code"] == 0
            && l["ranks"]
                .as_array()
                .is_some_and(|rs| rs.len() == 2 && rs.iter().all(|r| r["exit_code"] == 0))
    });
    record(
        json!({"event": "preempt", "config": cfg, "refused": refused, "cut": cut, "clean_exit": clean,
        "exit_s": exit_s, "status": exited}),
    )?;
    ensure!(refused, "a new connection was accepted during the drain");
    ensure!(
        cut > 0,
        "no stream was cut by the drain: use a shorter --drain-grace"
    );
    ensure!(
        clean,
        "the launcher or a rank did not exit 0 after the drain: {exited:?}"
    );
    ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

struct FakeEngine {
    pieces: Vec<(u32, f32)>,
    alternatives: Option<[u32; 2]>,
    hanging: std::sync::Mutex<Option<tokio::sync::mpsc::UnboundedSender<Event>>>,
    cancelled: std::sync::mpsc::Sender<u64>,
}

impl Engine for FakeEngine {
    fn submit_checked(&self, r: Request, _: leo_obs::request::Ctx) -> CheckedSubmit<'_> {
        let (tx, rx) = unbounded_channel();
        for (step, &(token, logprob)) in self
            .pieces
            .iter()
            .take(r.params.max_tokens as usize)
            .enumerate()
        {
            let top = if let Some([a, b]) = self.alternatives
                && r.params.top_logprobs >= 2
            {
                [(token, logprob), (a, -4.0), (b, -8.0)]
                    .into_iter()
                    .chain(
                        (0..)
                            .filter(|id| ![token, a, b].contains(id))
                            .enumerate()
                            .map(|(i, id)| (id, -9.0 - i as f32)),
                    )
                    .take(usize::from(r.params.top_logprobs))
                    .collect()
            } else {
                vec![]
            };
            tx.send(Event::Token {
                id: r.id,
                step: step as u32,
                token,
                logprob: Some(logprob),
                top,
            })
            .unwrap();
        }
        let max = r.params.max_tokens as usize;
        if max == self.pieces.len() + 1 {
            *self.hanging.lock().unwrap() = Some(tx);
        } else {
            tx.send(Event::Done {
                id: r.id,
                reason: if max <= self.pieces.len() {
                    FinishReason::Length
                } else {
                    FinishReason::Stop
                },
                prompt_tokens: r.prompt.len() as u32,
                completion_tokens: max.min(self.pieces.len()) as u32,
                cached_tokens: 0,
            })
            .unwrap();
        }
        Box::pin(std::future::ready(Submission {
            events: Ok(rx),
            max_prompt_tokens: None,
        }))
    }

    fn cancel(&self, id: u64) {
        self.hanging.lock().unwrap().take();
        let _ = self.cancelled.send(id);
    }
}

/// leo-server's router over a [`FakeEngine`] that answers every request with `pieces`, on a loopback port, with
/// Leo's codec and chat format.
struct FakeServer {
    client: Client,
    cancels: std::sync::mpsc::Receiver<u64>,
    shutdown: tokio::sync::oneshot::Sender<()>,
    server: thread::JoinHandle<Result<()>>,
}

fn fake_server(
    codec: Arc<TokCodec>,
    pieces: Vec<(u32, f32)>,
    alternatives: Option<[u32; 2]>,
) -> Result<FakeServer> {
    let (cancelled, cancels) = std::sync::mpsc::channel();
    let (addr_tx, addr_rx) = std::sync::mpsc::channel();
    let (shutdown, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
    let app = leo_server::router(
        Arc::new(FakeEngine {
            pieces,
            alternatives,
            hanging: Default::default(),
            cancelled,
        }),
        codec,
        Arc::new(DeepseekV41Chat::from_file(&tokenizer_path(), EOS)?),
        ServerConfig {
            model: MODEL.into(),
            aliases: vec![],
            default_max_tokens: 64,
            context_tokens: 1 << 20,
            max_top_logprobs: u32::from(leo_engine::MAX_TOP_LOGPROBS),
        },
        None,
    );
    let server = thread::spawn(move || -> Result<()> {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?
            .block_on(async move {
                let listener = leo_server::bind(0).await?;
                addr_tx.send(listener.local_addr()?)?;
                tokio::select! { r = async { axum::serve(listener, app).await } => r?, _ = shutdown_rx => () }
                Ok(())
            })
    });
    let client = Client::new(
        addr_rx.recv_timeout(Duration::from_secs(5))?,
        IO_TIMEOUT,
        IO_TIMEOUT,
    );
    ready(client)?;
    Ok(FakeServer {
        client,
        cancels,
        shutdown,
        server,
    })
}

impl FakeServer {
    fn close(self) -> Result<()> {
        let _ = self.shutdown.send(());
        self.server.join().expect("fake server thread")
    }
}

/// A stop string that starts inside a token (` world`, stop `orld`): the text before it is returned, and the cut
/// token's logprob is not reported, full and streamed.
#[test]
fn stop_inside_a_token_reports_no_logprob_for_it() -> Result<()> {
    let t = &text()?;
    let codec = Arc::new(TokCodec::from_file(&tokenizer_path(), vec![])?);
    let out = codec.tokenizer().encode("Hello world tail")?;
    let pieces: Vec<(u32, f32)> = out
        .iter()
        .zip([-0.5, -0.25, -0.125])
        .map(|(&id, lp)| (id, lp))
        .collect();
    ensure!(
        pieces.len() == 3 && codec.token_bytes(out[1]) == b" world",
        "unexpected tokens {out:?}"
    );
    let f = fake_server(codec.clone(), pieces, None)?;
    let check = (|| -> Result<()> {
        let ids = prompts::chat_ids(&t.chat, "hello")?;
        let (path, mut req) = request(t, &ids, 3, false)?;
        ensure!(path == CHAT, "chat request expected");
        req["stop"] = json!(["orld"]);
        let one = full(f.client, path, &req)?;
        let many = stream_read(&mut f.client.stream(path, &streaming(req))?, None)?;
        for s in [&one, &many] {
            ensure!(s.text == "Hello w" && s.finish == "stop", "{s:?}");
            ensure!(
                s.tokens == [TokenLogprob(b"Hello".to_vec(), (-0.5f32).to_bits())],
                "{:?}",
                s.tokens
            );
        }
        Ok(())
    })();
    f.close()?;
    check
}

/// Chat carries alternatives on the same reasoning/content deltas as the sampled token;
/// a token cut by the stop string (and the hidden thinking delimiter) contributes none.
#[test]
fn ranked_chat_logprobs_follow_emitted_text() -> Result<()> {
    let codec = Arc::new(TokCodec::from_file(&tokenizer_path(), vec![])?);
    let ids = codec.tokenizer().encode("Hello</think>Hello world")?;
    let bytes: Vec<_> = ids.iter().map(|&id| codec.token_bytes(id)).collect();
    assert_eq!(
        bytes,
        [b"Hello".as_slice(), b"</think>", b"Hello", b" world"]
    );
    let hello = ids[0];
    let pieces = ids.into_iter().zip([-0.5, -0.25, -0.75, -1.0]).collect();
    let partial = (0..130_000)
        .find(|&id| codec.token_bytes(id) == [0xc3])
        .context("token for first byte of é")?;
    let special_bytes = codec.token_bytes(EOS);
    assert_eq!(special_bytes, "<｜end▁of▁sentence｜>".as_bytes());
    let f = fake_server(codec.clone(), pieces, Some([partial, EOS]))?;
    let body = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "high", "max_tokens": 4, "stop": ["orld"],
        "logprobs": true, "top_logprobs": 256,
    });
    let check = (|| -> Result<()> {
        let complete = f.client.json(CHAT, Some(&body))?;
        let choice = &complete["choices"][0];
        assert_eq!(choice["message"]["reasoning_content"], "Hello");
        assert_eq!(choice["message"]["content"], "Hello w");
        assert_eq!(choice["finish_reason"], "stop");
        let fields = [("reasoning_content", -0.5), ("content", -0.75)];
        for (field, picked) in fields {
            let entries = choice["logprobs"][field]
                .as_array()
                .context("missing logprobs")?;
            assert_eq!(entries.len(), 1, "{field}: {entries:?}");
            let entry = &entries[0];
            assert_eq!(entry["token"], "Hello");
            assert_eq!(entry["logprob"], picked);
            let top = entry["top_logprobs"]
                .as_array()
                .context("missing alternatives")?;
            assert_eq!(top.len(), 256);
            for (alternative, (id, lp)) in
                top.iter()
                    .zip([(hello, picked), (partial, -4.0), (EOS, -8.0)])
            {
                assert_eq!(alternative["bytes"], json!(codec.token_bytes(id)));
                assert_eq!(alternative["logprob"], lp);
            }
        }
        let mut sse = f.client.stream(CHAT, &streaming(body))?;
        let mut seen = [0, 0];
        while let Some((_, data)) = sse.next()? {
            if data == "[DONE]" {
                break;
            }
            let chunk: Value = serde_json::from_str(&data)?;
            assert!(chunk.get("error").is_none(), "{chunk}");
            let frame = &chunk["choices"][0];
            for (i, (field, _)) in fields.iter().enumerate() {
                let field = *field;
                if let Some(entries) = frame["logprobs"][field]
                    .as_array()
                    .filter(|a| !a.is_empty())
                {
                    assert!(
                        frame["delta"][field]
                            .as_str()
                            .is_some_and(|s| !s.is_empty())
                    );
                    assert_eq!(entries, choice["logprobs"][field].as_array().unwrap());
                    seen[i] += 1;
                }
            }
        }
        assert_eq!(seen, [1, 1]);
        Ok(())
    })();
    f.close()?;
    check
}

#[test]
fn client_against_fake_server() -> Result<()> {
    let t = &text()?;
    let codec = Arc::new(TokCodec::from_file(&tokenizer_path(), vec![])?);
    // The first two tokens jointly encode é, so both logprobs can arrive together.
    let find = |bytes: &[u8]| {
        (0..130_000)
            .find(|&t| codec.token_bytes(t) == bytes)
            .unwrap()
    };
    let split = [find(&[0xc3]), find(&[0xa9]), find(b"x"), find(b"y")];
    let mut pieces: Vec<_> = split
        .into_iter()
        .zip([-0.0f32, -1e-8, -f32::MIN_POSITIVE, -87.3])
        .collect();
    let mut rand = 42u32;
    while pieces.len() < 1004 {
        rand = rand.wrapping_mul(1664525).wrapping_add(1013904223);
        let value = f32::from_bits(rand | (1 << 31));
        if value.is_finite() {
            pieces.push((split[2], value));
        }
    }
    let f = fake_server(codec.clone(), pieces.clone(), None)?;
    let (c, cancels) = (f.client, &f.cancels);
    let check = (|| -> Result<()> {
        let ids = prompts::chat_ids(&t.chat, "hello")?;
        let g = Golden {
            prompt: "fake".into(),
            prompt_tokens: ids.len(),
            tokens: pieces.iter().map(|x| x.0).collect(),
            logprob_hex: vec![],
            logprob_raw_hex: pieces.iter().map(|x| identity::logprob_hex(x.1)).collect(),
        };
        let n = pieces.len();
        for raw in [false, true] {
            let (path, req) = request(t, &ids, n, raw)?;
            let one = full(c, path, &req)?;
            // All `max` tokens with finish length: both rules.
            for exact in [false, true] {
                compare(&one, &g, &codec, path, n, exact)?;
            }
            let many = stream_read(&mut c.stream(path, &streaming(req))?, None)?;
            compare(&many, &g, &codec, path, n, false)?;
            compare(&many, &g, &codec, path, n, true)?;
            assert_eq!(
                many.stamps[0], many.stamps[1],
                "multiple logprobs in one SSE frame"
            );
        }
        let (path, req) = request(t, &ids, n + 2, false)?;
        let mut stopped = full(c, path, &req)?;
        // The fake engine actually stopped before the requested budget. The reference's
        // next EOS-biased token is deliberately not checked for this exact prefix.
        let mut longer = g.clone();
        longer.tokens.push(split[2]);
        longer.logprob_raw_hex.push(identity::logprob_hex(-0.25));
        compare(&stopped, &longer, &codec, path, n + 2, false)?;
        // The exact rule: only a reference that ended with EOS (dropped from the served answer) gives finish stop.
        let mut eos = g.clone();
        eos.tokens.push(EOS);
        eos.logprob_raw_hex.push(identity::logprob_hex(-0.5));
        compare(&stopped, &eos, &codec, path, n + 2, true)?;
        assert!(
            compare(&stopped, &longer, &codec, path, n + 2, true).is_err(),
            "an exact reference without the EOS"
        );
        assert!(
            compare(&stopped, &g, &codec, path, n + 2, true).is_err(),
            "an exact reference neither at EOS nor at max_tokens"
        );
        let (_, req) = request(t, &ids, n, false)?;
        let at_max = full(c, path, &req)?;
        assert!(
            compare(&at_max, &eos, &codec, path, n, true).is_err(),
            "finish length against a reference at EOS"
        );
        assert!(
            compare(&at_max, &g, &codec, path, n + 1, true).is_err(),
            "finish length below max_tokens"
        );
        for (rule, r) in [(false, &longer), (true, &eos)] {
            stopped.finish = "length".into();
            assert!(compare(&stopped, r, &codec, path, n + 2, rule).is_err());
            stopped.finish = "stop".into();
            stopped.tokens[0].1 ^= 1;
            assert!(compare(&stopped, r, &codec, path, n + 2, rule).is_err());
            stopped.tokens[0].1 ^= 1;
            stopped.tokens[0].0[0] ^= 1;
            assert!(compare(&stopped, r, &codec, path, n + 2, rule).is_err());
            stopped.tokens[0].0[0] ^= 1;
            compare(&stopped, r, &codec, path, n + 2, rule)?;
        }
        let (_, req) = request(t, &ids, n + 1, false)?;
        let mut s = c.stream(path, &streaming(req))?;
        stream_read(&mut s, Some(20))?;
        assert!(cancels.try_recv().is_err());
        drop(s);
        cancels.recv_timeout(Duration::from_secs(5))?;
        Ok(())
    })();
    f.close()?;
    check
}

/// The concurrent client over the fake server: [`run_concurrent`] keeps results in job order (each job asks for
/// another `max_tokens`, so its answer is its own), and a stream read on after its first token
/// ([`stream_continue`]) equals one read whole.
#[test]
fn concurrent_client_against_fake_server() -> Result<()> {
    let t = &text()?;
    let codec = Arc::new(TokCodec::from_file(&tokenizer_path(), vec![])?);
    let out = codec
        .tokenizer()
        .encode("one two three four five six seven eight nine ten eleven twelve thirteen")?;
    let pieces: Vec<(u32, f32)> = out
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, -0.125 * (i + 1) as f32))
        .collect();
    ensure!(pieces.len() >= 12, "unexpected tokens {out:?}");
    let f = fake_server(codec.clone(), pieces.clone(), None)?;
    let c = f.client;
    let check = (|| -> Result<()> {
        let ids = prompts::chat_ids(&t.chat, "hello")?;
        let golden = |m: usize| Golden {
            prompt: format!("fake-{m}"),
            prompt_tokens: ids.len(),
            tokens: pieces[..m].iter().map(|x| x.0).collect(),
            logprob_hex: vec![],
            logprob_raw_hex: pieces[..m]
                .iter()
                .map(|x| identity::logprob_hex(x.1))
                .collect(),
        };
        let jobs = (1..=12)
            .map(|m| {
                let (path, body) = request(t, &ids, m, false)?;
                Ok(EqJob {
                    name: format!("fake-{m}"),
                    path,
                    body,
                    stream: m % 2 == 0,
                    want: Want::Bench(golden(m), m, false),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let results = run_concurrent(&jobs, 4, |j| j.run(c));
        ensure!(results.len() == jobs.len(), "a job is missing");
        for (j, (sent, ended, r)) in jobs.iter().zip(&results) {
            ensure!(sent <= ended, "{}: ended before it was sent", j.name);
            let s = r.as_ref().map_err(|e| anyhow!("{}: {e:#}", j.name))?;
            j.check(s, &codec)?;
        }
        let (path, body) = request(t, &ids, 12, false)?;
        let body = streaming(body);
        let mut st = c.stream(path, &body)?;
        let first = stream_read(&mut st, Some(1))?;
        ensure!((1..12).contains(&first.tokens.len()), "{:?}", first.tokens);
        let rest = stream_continue(&mut st, first, None)?;
        let whole = stream_read(&mut c.stream(path, &body)?, None)?;
        ensure!(
            rest.tokens == whole.tokens && rest.text == whole.text && rest.finish == whole.finish,
            "continued {rest:?} vs whole {whole:?}"
        );
        compare(&rest, &golden(12), &codec, path, 12, false)
    })();
    f.close()?;
    check
}
