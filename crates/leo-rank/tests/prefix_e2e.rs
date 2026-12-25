//! The prefix-cache sweep's client (`tools/prefix-cache-sweep.sh`, docs/ops.md): streamed requests against a live
//! launch, one JSON line per request. Its one ignored test, `prefix_cases`, runs under `leoctl acquire` from the sweep;
//! the normal tests check the stream reader against a canned loopback server.
//!
//! Environment:
//! - `PREFIX_CASES`: the cases, comma-separated, run in order (below);
//! - `PREFIX_PHASE`: the launch's label in the records (`off`, `on1`, `on2`);
//! - `PREFIX_OUT`: the append-only JSON-lines file; `T2` reads the `off` phase's `T1` reply from it (`PREFIX_REF`
//!   overrides the file it reads);
//! - `PREFIX_W_TOKENS`: the length of `WY`'s writer-load prompt (default 65,536 = 16 blocks);
//! - `LEO_E2E_URL` (default `http://127.0.0.1:18080`), `LEO_TOKENIZER_JSON`.
//!
//! Chat prompts' ids come from the server's own chat format ([`DeepseekV41Chat::render`] of the request body).
//!
//! Cases (prompts are built from token ids, the same in every phase):
//! - `P1`..`P4`: D (16,384 tokens of a generated document) + a distinct 200-token question, `/v1/completions`;
//! - `T1`: `/v1/chat/completions`, system = a second document, user = q1, sized so the prompt ends about 30
//!   tokens past 12,288: the third block holds the start of q1, so `T2`'s hit needs turn 1's own capture;
//! - `T2`: T1's messages + the assistant's reply (the `off` T1's text) + q2 (about 200 tokens), so its prefill
//!   context passes 12,288 and can hit T1's three blocks;
//! - `S`: D's first 3·4096 + 61 tokens (three full blocks and a 60-token uncached suffix);
//! - `sampled`: D + its own question, temperature 1, seed 1234;
//! - `C`: a third document's first 2·4096 tokens + a 200-token question (its own two-block chain, used by no
//!   other case): the sweep corrupts its block 1 on rank 1's SSD between launches, so the restarted `C` plans two
//!   blocks and the ranks' vote agrees on one;
//! - `Y0`: a short chat prompt decoded 256 tokens, temperature 1, seed 7 (plain decode, one token per event): the
//!   decode speed with no SSD write in flight;
//! - `WY`: `W` (a fresh `PREFIX_W_TOKENS` document, 8 tokens: its insert queues that many blocks' SSD writes),
//!   then, 2 s later while W prefills, `Y` (= `Y0`'s request), queued behind it: Y decodes right after W's insert.
//!
//! Greedy requests decode 64 tokens (DSpark d5 by default); every request asks for logprobs and the usage chunk.
//! A record: phase, case, endpoint, prompt length (local count) and the chain hashes of its prefilled context's
//! full blocks (`blocks`, for the report's expected hits), the text, `[token, logprob f32 bits]` per token, finish,
//! usage, unix ms of the send, TTFT, the events' `[ms since send, tokens]`, the per-token decode p50; `error` on
//! failure (the remaining cases still run; the test fails at the end).
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use leo_rank::chat::DeepseekV41Chat;
use leo_rank::codec::{TokCodec, Tokenizer};
use leo_rank::prompts;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

#[allow(dead_code)]
mod client;
#[allow(dead_code)]
mod common;

use common::tokenizer_path;

use client::{Client, env_path, server_addr, server_url};

/// Tokens per prefix-cache block (`leo_model::PREFIX_BLOCK`).
const BLOCK: usize = 4096;
const D_TOKENS: usize = 16384;
const SUFFIX_TOKENS: usize = 200;
const GREEDY_TOKENS: u32 = 64;
const Y_TOKENS: u32 = 256;
const TIMEOUT: Duration = Duration::from_secs(300);
const MODEL: &str = "deepseek-v4.1-flash";

/// The raw-text tokenizer (completion prompts) and the server's chat format (chat prompts).
struct Tok {
    codec: TokCodec,
    chat: DeepseekV41Chat,
}

impl Tok {
    fn load() -> Result<Self> {
        let path = tokenizer_path();
        Ok(Self {
            codec: TokCodec::from_file(&path, vec![])?,
            // The EOS id only sets the engine's stop ids; the rendered prompt does not depend on it.
            chat: DeepseekV41Chat::from_file(&path, 1)?,
        })
    }

    fn raw(&self) -> &Tokenizer {
        self.codec.tokenizer()
    }

    /// The prompt ids the server renders for a chat body.
    fn chat_ids(&self, body: &Value) -> Result<Vec<u32>> {
        Ok(self.chat.render(body)?.1)
    }
}

fn unix_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64() * 1e3)
}

// ------------------------------------------------------------------------------------------------ prompts

/// A deterministic document: numbered sentences, varied enough not to collapse into a repeated token.
fn document(seed: usize, sentences: usize) -> String {
    const WHO: [&str; 8] = [
        "the archivist",
        "a ferry pilot",
        "the river survey",
        "an old cartographer",
        "the harbor office",
        "a night clerk",
        "the lighthouse crew",
        "a visiting engineer",
    ];
    const DID: [&str; 6] = [
        "recorded",
        "measured",
        "corrected",
        "copied out",
        "argued about",
        "mislaid",
    ];
    const WHAT: [&str; 7] = [
        "the tide table",
        "a depth sounding",
        "the bridge clearance",
        "a shipping manifest",
        "the storm log",
        "a boundary marker",
        "the lamp schedule",
    ];
    let mut s = format!("Ledger {seed}.\n");
    for i in 0..sentences {
        let k = i * 31 + seed * 17;
        s.push_str(&format!(
            "Entry {i}: on day {} {} {} {} at {:02}:{:02}, near mile {}.\n",
            k % 365 + 1,
            WHO[k % WHO.len()],
            DID[(k / 3) % DID.len()],
            WHAT[(k / 7) % WHAT.len()],
            (k / 11) % 24,
            (k * 13) % 60,
            (k * 7) % 97,
        ));
    }
    s
}

/// The first `n` token ids of `document(seed, ..)`.
fn document_ids(tok: &Tokenizer, seed: usize, n: usize) -> Result<Vec<u32>> {
    let mut sentences = n / 12 + 16;
    loop {
        let ids = tok.encode(&document(seed, sentences))?;
        if ids.len() >= n {
            return Ok(ids[..n].to_vec());
        }
        sentences *= 2;
    }
}

/// A question of exactly `n` tokens about the ledger, ending with an answer cue.
fn question_ids(tok: &Tokenizer, name: &str, n: usize) -> Result<Vec<u32>> {
    let cue = tok.encode("\nAnswer:")?;
    let mut text = format!("\n\nQuestion {name}: ");
    for i in 0..40 {
        text.push_str(&format!(
            "Considering entry {} and the entries around it, what does it say about the {} of the harbor? ",
            i * 37 + name.len(),
            ["tides", "traffic", "staff", "weather"][i % 4]
        ));
    }
    let mut ids = tok.encode(&text)?;
    ensure!(ids.len() >= n, "question {name}: too short");
    ids.truncate(n - cue.len());
    ids.extend(cue);
    Ok(ids)
}

fn q1() -> &'static str {
    "Question one: list three entries of this ledger that mention the tide table, with their days and times, \
     and say which person recorded each of them. Keep the answer short."
}

fn q2() -> String {
    let mut s = String::from(
        "Question two: now compare those three entries with every entry that mentions the storm log. ",
    );
    for i in 0..12 {
        s.push_str(&format!(
            "For entry group {i}, say whether the times overlap, whether the same person appears, and whether the \
             mile markers are close to each other. "
        ));
    }
    s
}

const Y_PROMPT: &str = "Write a long, detailed essay about the history of mapmaking, from clay tablets to \
                        satellite surveys. Cover at least ten distinct eras.";

/// One request: its endpoint and body (without the stream options, added by [`run`]).
struct Request {
    endpoint: &'static str,
    body: Value,
    /// The prompt's token ids, as the server will see them.
    ids: Vec<u32>,
}

fn completion(ids: Vec<u32>, max_tokens: u32, sampled: Option<u64>) -> Request {
    let mut body =
        json!({"prompt": ids, "max_tokens": max_tokens, "temperature": 0, "logprobs": 1});
    if let Some(seed) = sampled {
        body["temperature"] = json!(1.0);
        body["seed"] = json!(seed);
    }
    Request {
        endpoint: "/v1/completions",
        body,
        ids,
    }
}

fn chat(tok: &Tok, messages: Vec<Value>, max_tokens: u32) -> Result<Request> {
    let body =
        json!({"messages": messages, "max_tokens": max_tokens, "temperature": 0, "logprobs": true});
    Ok(Request {
        endpoint: "/v1/chat/completions",
        ids: tok.chat_ids(&body)?,
        body,
    })
}

/// T1's system document: sized so T1's prompt ends about 30 tokens past 3 blocks (inside q1).
fn t_messages(tok: &Tok) -> Result<(Vec<Value>, usize)> {
    let target = 3 * BLOCK + 30;
    let full = document_ids(tok.raw(), 1, target + 2048)?;
    let mut n = target - 80;
    for _ in 0..8 {
        let doc = tok.raw().decode(&full[..n])?;
        let msgs = vec![
            json!({"role": "system", "content": doc}),
            json!({"role": "user", "content": q1()}),
        ];
        let len = tok.chat_ids(&json!({ "messages": msgs }))?.len();
        if len.abs_diff(target) <= 6 {
            return Ok((msgs, len));
        }
        n = (n as isize + target as isize - len as isize) as usize;
    }
    bail!("cannot size T1 near {target} tokens")
}

/// The `off` phase's T1 reply (the record's text), from `PREFIX_REF` or `PREFIX_OUT`.
fn t1_reply() -> Result<String> {
    let path = env_path("PREFIX_REF").or_else(|_| env_path("PREFIX_OUT"))?;
    let raw = fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    raw.lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .rfind(|v| v["phase"] == "off" && v["case"] == "T1" && v["error"].is_null())
        .and_then(|v| v["text"].as_str().map(str::to_owned))
        .context("no `off` T1 record to continue (run T1 in the off phase first)")
}

fn build(t: &Tok, case: &str) -> Result<Request> {
    let tok = t.raw();
    let d = || document_ids(tok, 0, D_TOKENS);
    Ok(match case {
        "P1" | "P2" | "P3" | "P4" => {
            let mut ids = d()?;
            ids.extend(question_ids(tok, case, SUFFIX_TOKENS)?);
            completion(ids, GREEDY_TOKENS, None)
        }
        "sampled" => {
            let mut ids = d()?;
            ids.extend(question_ids(tok, case, SUFFIX_TOKENS)?);
            completion(ids, GREEDY_TOKENS, Some(1234))
        }
        "C" => {
            let mut ids = document_ids(tok, 3, 2 * BLOCK)?;
            ids.extend(question_ids(tok, case, SUFFIX_TOKENS)?);
            completion(ids, GREEDY_TOKENS, None)
        }
        "S" => {
            let mut ids = d()?;
            ids.truncate(3 * BLOCK + 61);
            completion(ids, GREEDY_TOKENS, None)
        }
        "T1" => chat(t, t_messages(t)?.0, GREEDY_TOKENS)?,
        "T2" => {
            let mut msgs = t_messages(t)?.0;
            msgs.push(json!({"role": "assistant", "content": t1_reply()?}));
            msgs.push(json!({"role": "user", "content": q2()}));
            chat(t, msgs, GREEDY_TOKENS)?
        }
        "Y0" | "Y" => completion(prompts::chat_ids(&t.chat, Y_PROMPT)?, Y_TOKENS, Some(7)),
        "W" => {
            let n: usize = std::env::var("PREFIX_W_TOKENS")
                .ok()
                .map(|s| s.parse())
                .transpose()?
                .unwrap_or(16 * BLOCK);
            let cue = tok.encode("\nSummary:")?;
            let mut ids = document_ids(tok, 2, n - cue.len())?;
            ids.extend(cue);
            completion(ids, 8, None)
        }
        _ => bail!("unknown case {case}"),
    })
}

/// The chain hashes (first 8 bytes, hex) of the prefilled context's (`ids[..n-1]`) full blocks: hash k covers
/// `ids[..(k+1)·BLOCK]`.
fn block_chain(ids: &[u32]) -> Vec<String> {
    let ctx = &ids[..ids.len().saturating_sub(1)];
    let mut prev = [0u8; 32];
    ctx.as_chunks::<BLOCK>()
        .0
        .iter()
        .map(|b| {
            let mut h = Sha256::new();
            h.update(prev);
            for t in b {
                h.update(t.to_le_bytes());
            }
            prev = h.finalize().into();
            hex::encode(&prev[..8])
        })
        .collect()
}

// ------------------------------------------------------------------------------------------------ the client

/// What a streamed response carried.
#[derive(Debug, Default)]
struct Response {
    text: String,
    /// `[token, logprob f32 bits as hex]`.
    tokens: Vec<Value>,
    finish: Option<String>,
    usage: Value,
    /// `[ms since the send, tokens]` per event carrying tokens.
    events: Vec<(f64, usize)>,
}

/// Sends `body` (streamed, logprobs and usage on) to `endpoint` and reads the SSE stream to `[DONE]`.
fn stream(addr: SocketAddr, endpoint: &str, body: &Value, start: Instant) -> Result<Response> {
    let mut body = body.clone();
    body["model"] = json!(MODEL);
    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage": true});
    let mut stream = Client::new(addr, Duration::from_secs(5), TIMEOUT).stream(endpoint, &body)?;
    let mut out = Response::default();
    let mut done = false;
    while let Some((at, data)) = stream.next()? {
        if data == "[DONE]" {
            done = true;
            break;
        }
        let v: Value = serde_json::from_str(&data).with_context(|| format!("event {data}"))?;
        ensure!(v.get("error").is_none(), "server error: {v}");
        if v["usage"].is_object() {
            out.usage = v["usage"].clone();
        }
        let Some(c) = v["choices"].as_array().and_then(|a| a.first()) else {
            continue;
        };
        if let Some(t) = c["text"].as_str().or(c["delta"]["content"].as_str()) {
            out.text.push_str(t);
        }
        if let Some(f) = c["finish_reason"].as_str() {
            out.finish = Some(f.to_owned());
        }
        let lp = &c["logprobs"];
        let mut pairs = Vec::new();
        if let Some(content) = lp["content"].as_array() {
            for e in content {
                pairs.push((e["token"].clone(), e["logprob"].as_f64()));
            }
        } else if let Some(ts) = lp["tokens"].as_array() {
            let ps = lp["token_logprobs"].as_array().context("token_logprobs")?;
            ensure!(ts.len() == ps.len(), "logprob count");
            pairs.extend(ts.iter().cloned().zip(ps.iter().map(Value::as_f64)));
        }
        if !pairs.is_empty() {
            out.events
                .push((at.duration_since(start).as_secs_f64() * 1e3, pairs.len()));
        }
        for (t, p) in pairs {
            let bits = (p.context("a logprob")? as f32).to_bits();
            out.tokens.push(json!([t, format!("{bits:08x}")]));
        }
    }
    ensure!(done, "the stream ended without [DONE]");
    ensure!(out.usage.is_object(), "no usage chunk");
    ensure!(!out.tokens.is_empty(), "no token");
    Ok(out)
}

/// The median per-token interval (ms) after the first event: each later event's gap over its tokens.
fn decode_p50(events: &[(f64, usize)]) -> Option<f64> {
    let mut per: Vec<f64> = events
        .windows(2)
        .flat_map(|w| std::iter::repeat_n((w[1].0 - w[0].0) / w[1].1 as f64, w[1].1))
        .collect();
    per.sort_by(f64::total_cmp);
    per.get(per.len() / 2).copied()
}

/// Runs one request and returns its record (an `error` record on failure).
fn run(addr: SocketAddr, phase: &str, case: &str, req: &Request) -> Value {
    let sent = unix_ms();
    let start = Instant::now();
    let mut rec = json!({
        "phase": phase, "case": case, "endpoint": req.endpoint, "prompt_len": req.ids.len(),
        "blocks": block_chain(&req.ids), "sent_ms": sent,
        "temperature": req.body["temperature"], "max_tokens": req.body["max_tokens"],
    });
    match stream(addr, req.endpoint, &req.body, start) {
        Ok(r) => {
            rec["end_ms"] = json!(sent + start.elapsed().as_secs_f64() * 1e3);
            rec["text"] = json!(r.text);
            rec["finish"] = json!(r.finish);
            rec["ttft_ms"] = json!(r.events[0].0);
            rec["decode_p50_ms"] = json!(decode_p50(&r.events));
            rec["events"] = json!(r.events);
            rec["tokens"] = json!(r.tokens);
            if r.usage["prompt_tokens"].as_u64() != Some(req.ids.len() as u64) {
                rec["warning"] = json!(format!(
                    "the server counted {} prompt tokens, the client {}",
                    r.usage["prompt_tokens"],
                    req.ids.len()
                ));
            }
            rec["usage"] = r.usage;
        }
        Err(e) => rec["error"] = json!(format!("{e:#}")),
    }
    rec
}

fn append(v: &Value) -> Result<()> {
    println!("{v}");
    let path = env_path("PREFIX_OUT")?;
    writeln!(
        OpenOptions::new().create(true).append(true).open(&path)?,
        "{v}"
    )?;
    Ok(())
}

fn live_addr() -> Result<SocketAddr> {
    // The prefix sweep also accepts a trailing slash.
    server_addr(server_url().trim_end_matches('/'))
}

#[test]
#[ignore = "live two-Mac prefix sweep: tools/prefix-cache-sweep.sh under leoctl acquire"]
fn prefix_cases() -> Result<()> {
    let tok = &Tok::load()?;
    let phase = std::env::var("PREFIX_PHASE").context("PREFIX_PHASE")?;
    let cases = std::env::var("PREFIX_CASES").context("PREFIX_CASES")?;
    let addr = live_addr()?;
    let mut failed = Vec::new();
    for case in cases.split(',').filter(|c| !c.is_empty()) {
        let recs = if case == "WY" {
            match (build(tok, "W"), build(tok, "Y")) {
                (Ok(w), Ok(y)) => {
                    let p = phase.clone();
                    let wt = thread::spawn(move || run(addr, &p, "W", &w));
                    thread::sleep(Duration::from_secs(2));
                    let yr = run(addr, &phase, "Y", &y);
                    let wr = wt.join().unwrap_or_else(
                        |_| json!({"phase": phase, "case": "W", "error": "panicked"}),
                    );
                    vec![wr, yr]
                }
                (Err(e), _) | (_, Err(e)) => {
                    vec![json!({"phase": phase, "case": case, "error": format!("{e:#}")})]
                }
            }
        } else {
            vec![match build(tok, case) {
                Ok(req) => run(addr, &phase, case, &req),
                Err(e) => json!({"phase": phase, "case": case, "error": format!("{e:#}")}),
            }]
        };
        for r in recs {
            if !r["error"].is_null() {
                failed.push(format!("{}: {}", r["case"], r["error"]));
            }
            append(&r)?;
        }
    }
    ensure!(failed.is_empty(), "failed cases: {failed:?}");
    Ok(())
}

// ------------------------------------------------------------------------------------------------ offline tests

/// A one-connection server: reads the whole request (so closing never resets an unread body), then `reply` writes
/// the response for its JSON body.
fn serve_once(reply: impl FnOnce(&mut TcpStream, Value) + Send + 'static) -> Result<SocketAddr> {
    let l = TcpListener::bind("127.0.0.1:0")?;
    let addr = l.local_addr()?;
    thread::spawn(move || {
        let (mut s, _) = l.accept().unwrap();
        let mut r = BufReader::new(s.try_clone().unwrap());
        let mut len = 0;
        loop {
            let mut h = String::new();
            r.read_line(&mut h).unwrap();
            if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
                len = v.trim().parse().unwrap();
            }
            if h == "\r\n" {
                break;
            }
        }
        let mut body = vec![0; len];
        r.read_exact(&mut body).unwrap();
        reply(&mut s, serde_json::from_slice(&body).unwrap());
    });
    Ok(addr)
}

/// A one-connection server answering with `events` as a close-delimited SSE stream.
fn canned(events: Vec<String>) -> Result<SocketAddr> {
    serve_once(move |s, req| {
        assert_eq!(req["stream"], true);
        assert_eq!(req["stream_options"]["include_usage"], true);
        write!(
            s,
            "HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\n"
        )
        .unwrap();
        write!(s, ":keepalive\n\n").unwrap();
        for e in events {
            write!(s, "data: {e}\n\n").unwrap();
            thread::sleep(Duration::from_millis(5));
        }
        write!(s, "data: [DONE]\n\n").unwrap();
    })
}

fn usage(cached: u32) -> String {
    json!({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6,
        "prompt_tokens_details": {"cached_tokens": cached}}})
    .to_string()
}

#[test]
fn reads_a_completion_stream() -> Result<()> {
    let ev = |text: &str, toks: Vec<&str>, lps: Vec<f64>, fin: Value| {
        json!({"choices": [{"index": 0, "text": text, "finish_reason": fin,
            "logprobs": {"tokens": toks, "token_logprobs": lps}}]})
        .to_string()
    };
    let addr = canned(vec![
        ev("Hel", vec!["Hel"], vec![-0.5], Value::Null),
        ev("lo!", vec!["lo", "!"], vec![-0.25, -1.0], json!("length")),
        usage(4096),
    ])?;
    let req = completion(vec![1, 2, 3], 3, None);
    let r = stream(addr, req.endpoint, &req.body, Instant::now())?;
    assert_eq!(r.text, "Hello!");
    assert_eq!(r.finish.as_deref(), Some("length"));
    assert_eq!(
        r.tokens,
        vec![
            json!(["Hel", format!("{:08x}", (-0.5f32).to_bits())]),
            json!(["lo", format!("{:08x}", (-0.25f32).to_bits())]),
            json!(["!", format!("{:08x}", (-1.0f32).to_bits())]),
        ]
    );
    assert_eq!(r.usage["prompt_tokens_details"]["cached_tokens"], 4096);
    assert_eq!(r.events.iter().map(|e| e.1).collect::<Vec<_>>(), [1, 2]);
    assert!(decode_p50(&r.events).is_some());
    Ok(())
}

#[test]
fn reads_a_chat_stream() -> Result<()> {
    let role = json!({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
        "logprobs": null, "finish_reason": null}]})
    .to_string();
    let ev = |text: &str, lp: f64, fin: Value| {
        json!({"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": fin,
            "logprobs": {"content": [{"token": text, "logprob": lp, "bytes": []}]}}]})
        .to_string()
    };
    let addr = canned(vec![
        role,
        ev("A", -0.125, Value::Null),
        ev("B", -2.0, json!("stop")),
        usage(0),
    ])?;
    let r = stream(addr, "/v1/chat/completions", &json!({}), Instant::now())?;
    assert_eq!(r.text, "AB");
    assert_eq!(r.tokens.len(), 2);
    assert_eq!(r.finish.as_deref(), Some("stop"));
    // the role-only chunk carries no token, so the TTFT is the first token's event
    assert_eq!(r.events.len(), 2);
    Ok(())
}

#[test]
fn an_error_status_is_reported() -> Result<()> {
    let addr = serve_once(|s, _| {
        write!(
            s,
            "HTTP/1.0 413 Payload Too Large\r\n\r\n{{\"error\":{{\"message\":\"too long\"}}}}"
        )
        .unwrap();
    })?;
    let e = stream(addr, "/v1/completions", &json!({}), Instant::now()).unwrap_err();
    assert!(format!("{e:#}").contains("HTTP 413"), "{e:#}");
    assert!(format!("{e:#}").contains("too long"), "{e:#}");
    Ok(())
}

#[test]
fn block_chain_covers_full_blocks_of_the_context() {
    let ids: Vec<u32> = (0..(2 * BLOCK + 1) as u32).collect();
    // ctx = ids[..2·BLOCK]: two full blocks
    let c = block_chain(&ids);
    assert_eq!(c.len(), 2);
    assert_eq!(block_chain(&ids[..2 * BLOCK]).len(), 1);
    // a chain: block 1's hash depends on block 0
    let mut other = ids.clone();
    other[0] = 99;
    let o = block_chain(&other);
    assert_ne!(c[0], o[0]);
    assert_ne!(c[1], o[1]);
}

#[test]
fn decode_p50_splits_events_over_their_tokens() {
    // gaps: 10 ms for 1 token, 30 ms for 3 tokens (10 each), 40 ms for 1
    let ev = [(100.0, 1), (110.0, 1), (140.0, 3), (180.0, 1)];
    assert_eq!(decode_p50(&ev), Some(10.0));
    assert_eq!(decode_p50(&ev[..1]), None);
}

#[test]
fn the_cases_build_with_their_shapes() -> Result<()> {
    assert_eq!(BLOCK, leo_model::PREFIX_BLOCK);
    let tok = &Tok::load()?;
    let p1 = build(tok, "P1")?;
    let p2 = build(tok, "P2")?;
    assert_eq!(p1.ids.len(), D_TOKENS + SUFFIX_TOKENS);
    assert_eq!(p1.ids[..D_TOKENS], p2.ids[..D_TOKENS]);
    assert_ne!(p1.ids[D_TOKENS..], p2.ids[D_TOKENS..]);
    let c1 = block_chain(&p1.ids);
    assert_eq!(c1, block_chain(&p2.ids));
    assert_eq!(c1.len(), 4);
    let s = build(tok, "S")?;
    // ctx = 60 tokens past 3 blocks; S shares D's first 3 blocks
    assert_eq!(s.ids.len() - 1, 3 * BLOCK + 60);
    assert_eq!(block_chain(&s.ids), c1[..3]);
    let c = build(tok, "C")?;
    let cc = block_chain(&c.ids);
    assert_eq!(cc.len(), 2);
    assert!(
        cc.iter().all(|k| !c1.contains(k)),
        "C shares no block with D"
    );
    // C's context leaves the 128-token window past its two blocks: both are plannable
    assert!(c.ids.len() > 2 * BLOCK + 128);
    let (msgs, n) = t_messages(tok)?;
    assert!(n > 3 * BLOCK + 20 && n < 3 * BLOCK + 40, "T1 is {n} tokens");
    // the third block's end lies inside q1: the rendered prompt up to q1 is shorter than 3 blocks
    let sys = tok.chat_ids(&json!({ "messages": msgs[..1] }))?;
    assert!(sys.len() < 3 * BLOCK, "system part is {} tokens", sys.len());
    let mut t2 = msgs.clone();
    t2.push(json!({"role": "assistant", "content": "Entry 3, entry 40 and entry 77."}));
    t2.push(json!({"role": "user", "content": q2()}));
    let t1 = tok.chat_ids(&json!({ "messages": msgs }))?;
    let t2 = tok.chat_ids(&json!({ "messages": t2 }))?;
    assert_eq!(t1[..3 * BLOCK], t2[..3 * BLOCK]);
    assert!(t2.len() > 3 * BLOCK + 128, "T2's ctx is {}", t2.len() - 1);
    let w = build(tok, "W")?;
    assert_eq!(w.ids.len(), 16 * BLOCK);
    assert_eq!(block_chain(&w.ids).len(), 15);
    assert!(
        block_chain(&w.ids).iter().all(|k| !c1.contains(k)),
        "W shares no block with D"
    );
    let y = build(tok, "Y")?;
    assert!(y.ids.len() < BLOCK);
    Ok(())
}
