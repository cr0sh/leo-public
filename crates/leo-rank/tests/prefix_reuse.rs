//! Offline study: how many prompt tokens could a prefix cache restore for scripted multi-turn, agent and short-chat
//! workloads, under different cache designs? No hardware: the workloads (`tools/prefix-subblock-workloads.py gen DIR`)
//! are rendered through the server's chat format ([`DeepseekV41Chat::render`]) with the real tokenizer, and for every
//! request the true longest common prefix (LCP) with each earlier request of its workload is compared with what each
//! design restores. The same request files drive the live sweep, so the hardware run sees these token sequences.
//!
//! Environment:
//! - `PREFIX_REUSE_WORKLOADS`: the directory of `<workload>.jsonl` files (required);
//! - `PREFIX_REUSE_ONLY`: comma-separated workload names (default: every file);
//! - `PREFIX_REUSE_OUT`: a directory for `reference.jsonl`, one line per request (the live report joins on it);
//! - `LEO_TOKENIZER_JSON` (default: the metadata dir's tokenizer.json).
//!
//! Run: `cargo test -p leo-rank --test prefix_reuse -- --ignored --nocapture`.
//!
//! The model: the engine prefills `ctx = prompt[..len-1]` and inserts it at the end of the request. A request's cache
//! rows are `prompt` followed by its decoded tokens but the last (decode writes the rows of its input tokens), so the
//! "decoded" columns store that longer context. Designs, with U the unit and every store unbounded:
//! - `blocks`: today's 4096-token blocks (a hit is `floor(LCP / 4096)` blocks);
//! - `uniform U`: every entry is U tokens (a hit is `floor(LCP / U) * U`); the entries are the distinct prefixes at
//!   every multiple of U;
//! - `C U`: payload stays 4096-token blocks plus one tail segment per request; a checkpoint key exists every U tokens
//!   inside every segment, so a hit is `floor(LCP / U) * U` too, with the entries of `blocks` plus the tails no later
//!   request covers, and one alias per distinct checkpoint;
//! - `C+dec`: design C (U = 128) when the decoded tokens are stored as well (an estimate: the reply is the script's);
//! - `exact`: the live cache cut at the exact LCP (an upper bound, decoded tokens included).

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use leo_rank::chat::DeepseekV41Chat;
use leo_rank::codec::Tokenizer;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

#[allow(dead_code)]
mod common;

use common::tokenizer_path;
const BLOCK: usize = 4096;
const WINDOW: usize = 128;
const EOS: u32 = 1;
/// Packed global KV and index rows per token (docs/design.md).
const ROW_BYTES: usize = 890;
const UNIFORM: [usize; 4] = [128, 256, 512, 1024];
const CHECKPOINTED: [usize; 3] = [64, 128, 256];
const MIN_HITS: [usize; 5] = [128, 256, 512, 1024, 2048];

struct Req {
    session: String,
    turn: u64,
    body: Value,
    prompt: String,
    ids: Vec<u32>,
}

impl Req {
    /// The tokens the engine prefills.
    fn ctx(&self) -> &[u32] {
        &self.ids[..self.ids.len() - 1]
    }
}

fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn load(chat: &DeepseekV41Chat, path: &std::path::Path) -> Result<Vec<Req>> {
    let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
    text.lines()
        .map(|l| {
            let v: Value = serde_json::from_str(l)?;
            let (prompt, ids) = chat.render(&v["body"])?;
            Ok(Req {
                session: v["session"].as_str().context("session")?.to_owned(),
                turn: v["turn"].as_u64().context("turn")?,
                body: v["body"].clone(),
                prompt,
                ids,
            })
        })
        .collect()
}

/// The reasoning texts of the assistant messages of `body`.
fn reasonings(body: &Value) -> Vec<&str> {
    body["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| m["reasoning_content"].as_str())
        .collect()
}

/// An estimate of the tokens request `i` decodes: the script's next assistant message of its session, as the model
/// would emit it (reasoning, `</think>`, content, EOS). When the next prompt keeps the reply (it starts with this
/// prompt), the reply is read off it up to the next user-side turn.
fn decoded(tok: &Tokenizer, reqs: &[Req], i: usize) -> Result<Vec<u32>> {
    let r = &reqs[i];
    let Some(next) = reqs[i + 1..]
        .iter()
        .find(|n| n.session == r.session && n.turn == r.turn + 1)
    else {
        return Ok(vec![]);
    };
    let user = tok.encode("<｜User｜>")?;
    let think_end = tok.encode("</think>")?;
    let (user, think_end) = (user[0], think_end[0]);
    let upto = |from: usize| {
        next.ids[from..]
            .iter()
            .position(|&t| t == user)
            .map_or(next.ids.len(), |p| from + p)
    };
    if next.ids.starts_with(&r.ids) {
        return Ok(next.ids[r.ids.len()..upto(r.ids.len())].to_vec());
    }
    let msg = &next.body["messages"][r.body["messages"].as_array().map_or(0, Vec::len)];
    let mut gen_ids = tok.encode(msg["reasoning_content"].as_str().unwrap_or(""))?;
    gen_ids.push(think_end);
    gen_ids.extend(tok.encode(msg["content"].as_str().unwrap_or(""))?);
    gen_ids.push(EOS);
    Ok(gen_ids)
}

/// Hashes of `ctx[..k * unit]` for every k >= 1 (a chain over unit-sized pieces, like the cache's keys).
fn chain(ctx: &[u32], unit: usize) -> Vec<[u8; 32]> {
    let mut prev = [0u8; 32];
    ctx.chunks_exact(unit)
        .map(|c| {
            let mut h = Sha256::new();
            h.update(prev);
            for t in c {
                h.update(t.to_le_bytes());
            }
            prev = h.finalize().into();
            prev
        })
        .collect()
}

#[derive(Default)]
struct Sums {
    ctx: usize,
    /// per label: (tokens restored, hits, hits per MIN_HITS threshold: (count, tokens))
    got: HashMap<String, (usize, usize, usize)>,
    by_min: HashMap<(String, usize), (usize, usize)>,
}

impl Sums {
    fn add(&mut self, label: &str, p: usize) {
        let e = self.got.entry(label.to_owned()).or_default();
        e.0 += p;
        e.1 += usize::from(p > 0);
        e.2 += p.min(WINDOW);
        for m in MIN_HITS {
            if p >= m {
                let e = self.by_min.entry((label.to_owned(), m)).or_default();
                e.0 += 1;
                e.1 += p;
            }
        }
    }
}

struct Counts {
    entries: usize,
    aliases: usize,
    tokens: usize,
}

/// Entries of a design over all stored contexts of the workload (unbounded stores).
fn counts(stored: &[&[u32]]) -> Vec<(String, Counts)> {
    let mut out = vec![];
    let distinct = |unit: usize| -> usize {
        let mut s = HashSet::new();
        for c in stored {
            s.extend(chain(c, unit));
        }
        s.len()
    };
    let blocks = distinct(BLOCK);
    out.push((
        "blocks".to_owned(),
        Counts {
            entries: blocks,
            aliases: 0,
            tokens: blocks * BLOCK,
        },
    ));
    for u in UNIFORM {
        let n = distinct(u);
        out.push((
            format!("uniform {u}"),
            Counts {
                entries: n,
                aliases: 0,
                tokens: n * u,
            },
        ));
    }
    for u in CHECKPOINTED {
        // A tail [nB, t) with t the last multiple of u survives unless a later context shares ctx[..t].
        let mut tails = 0;
        let mut tail_tokens = 0;
        for (i, c) in stored.iter().enumerate() {
            let t = c.len() / u * u;
            let start = c.len() / BLOCK * BLOCK;
            if t > start && !stored[i + 1..].iter().any(|d| lcp(c, d) >= t) {
                tails += 1;
                tail_tokens += t - start;
            }
        }
        let units = distinct(u);
        out.push((
            format!("C {u}"),
            Counts {
                entries: blocks + tails,
                aliases: units,
                tokens: blocks * BLOCK + tail_tokens,
            },
        ));
    }
    out
}

fn pct(a: usize, b: usize) -> String {
    if b == 0 {
        "-".to_owned()
    } else {
        format!("{:.1}%", 100.0 * a as f64 / b as f64)
    }
}

fn analyze(tok: &Tokenizer, name: &str, reqs: &[Req], out: &mut String) -> Result<Vec<Value>> {
    let mut sums = Sums::default();
    let mut rows = vec![];
    let mut table = String::new();
    // stored contexts: the prompt's ctx, and with the decoded tokens
    let gens: Vec<Vec<u32>> = (0..reqs.len())
        .map(|i| decoded(tok, reqs, i))
        .collect::<Result<_>>()?;
    let with_dec: Vec<Vec<u32>> = reqs
        .iter()
        .zip(&gens)
        .map(|(r, g)| {
            let mut c = r.ids.clone();
            c.extend(&g[..g.len().saturating_sub(1)]);
            c
        })
        .collect();
    writeln!(
        table,
        "{:>8} {:>4} {:>7} {:>7} | {:>7} {:>7} {:>7} {:>7} | {:>7} {:>7} {:>7} | {:>7} {:>7}",
        "session",
        "turn",
        "ctx",
        "lcp",
        "blocks",
        "u128",
        "u1024",
        "C64",
        "C128",
        "C256",
        "C+dec",
        "exact",
        "lost128"
    )?;
    for (i, r) in reqs.iter().enumerate() {
        let c = r.ctx();
        let l = (0..i).map(|j| lcp(c, reqs[j].ctx())).max().unwrap_or(0);
        let ld = (0..i).map(|j| lcp(c, &with_dec[j])).max().unwrap_or(0);
        sums.ctx += c.len();
        let mut put = |label: &str, p: usize| sums.add(label, p);
        put("exact", ld);
        put("lcp", l);
        put("blocks", l / BLOCK * BLOCK);
        for u in UNIFORM {
            put(&format!("uniform {u}"), l / u * u);
        }
        for u in CHECKPOINTED {
            put(&format!("C {u}"), l / u * u);
        }
        put("C+dec", ld / WINDOW * WINDOW);
        writeln!(
            table,
            "{:>8} {:>4} {:>7} {:>7} | {:>7} {:>7} {:>7} {:>7} | {:>7} {:>7} {:>7} | {:>7} {:>7}",
            r.session,
            r.turn,
            c.len(),
            l,
            l / BLOCK * BLOCK,
            l / 128 * 128,
            l / 1024 * 1024,
            l / 64 * 64,
            l / 128 * 128,
            l / 256 * 256,
            ld / 128 * 128,
            ld,
            l - l / 128 * 128,
        )?;
        rows.push(json!({
            "workload": name, "session": r.session, "turn": r.turn, "prompt_tokens": r.ids.len(),
            "ctx": c.len(), "lcp": l, "lcp_decoded": ld,
            "blocks": l / BLOCK * BLOCK, "c128": l / 128 * 128, "c128_decoded": ld / 128 * 128,
        }));
    }
    writeln!(
        out,
        "\n=== {name}: {} requests, ctx {}..{} tokens",
        reqs.len(),
        reqs.iter().map(|r| r.ctx().len()).min().unwrap_or(0),
        reqs.iter().map(|r| r.ctx().len()).max().unwrap_or(0)
    )?;
    out.push_str(&table);
    writeln!(
        out,
        "-- restorable tokens over the workload (sum of ctx = {}):",
        sums.ctx
    )?;
    let mut labels = vec!["lcp".to_owned(), "blocks".to_owned()];
    labels.extend(UNIFORM.map(|u| format!("uniform {u}")));
    labels.extend(CHECKPOINTED.map(|u| format!("C {u}")));
    labels.extend(["C+dec".to_owned(), "exact".to_owned()]);
    let stored: Vec<&[u32]> = reqs.iter().map(Req::ctx).collect();
    let counted = counts(&stored);
    for l in &labels {
        let (tokens, hits, replay) = sums.got.get(l).copied().unwrap_or_default();
        let c = counted.iter().find(|(n, _)| n == l);
        let extra = c.map_or(String::new(), |(_, c)| {
            format!(
                "  entries {:>5} aliases {:>5} stored {:>7.1} MiB",
                c.entries,
                c.aliases,
                (c.tokens * ROW_BYTES) as f64 / (1024.0 * 1024.0)
            )
        });
        writeln!(
            out,
            "{l:>12}: {tokens:>8} ({:>6}) hits {hits:>3}/{}  prefill left {:>6}{extra}",
            pct(tokens, sums.ctx),
            reqs.len(),
            pct(sums.ctx - tokens + replay, sums.ctx)
        )?;
    }
    writeln!(
        out,
        "-- MIN_HIT sweep for C 128 (hits kept, tokens kept, tokens saved net of one {WINDOW}-token replay each):"
    )?;
    for m in MIN_HITS {
        let (n, t) = sums
            .by_min
            .get(&("C 128".to_owned(), m))
            .copied()
            .unwrap_or_default();
        writeln!(
            out,
            "  P >= {m:>4}: hits {n:>3}, tokens {t:>8} ({:>6}), net {:>8}",
            pct(t, sums.ctx),
            t.saturating_sub(n * WINDOW)
        )?;
    }
    // does the template keep earlier reasoning?
    let (mut present, mut total) = (0, 0);
    for r in reqs {
        for text in reasonings(&r.body) {
            total += 1;
            let probe: String = text.chars().take(40).collect();
            present += usize::from(r.prompt.contains(&probe));
        }
    }
    writeln!(
        out,
        "-- reasoning_content of earlier assistant messages found in the rendered prompts: {present} of {total}"
    )?;
    Ok(rows)
}

/// What the template does with `reasoning_content` in history: three shapes.
fn template_probes(chat: &DeepseekV41Chat, out: &mut String) -> Result<()> {
    let tools = json!([{"type": "function", "function": {"name": "f", "description": "d",
        "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}}]);
    let call = json!({"role": "assistant", "content": null, "reasoning_content": "REASONING-TOOLCALL-xyzzy",
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"x\":\"1\"}"}}]});
    let tool = json!({"role": "tool", "tool_call_id": "c1", "content": "result"});
    let cases = [
        (
            "plain: user, answer(reasoning), user",
            json!([
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "REASONING-PLAIN-xyzzy"},
            {"role": "user", "content": "q2"}]),
            "REASONING-PLAIN-xyzzy",
        ),
        (
            "tools, same user turn: user, call(reasoning), result",
            json!([
            {"role": "user", "content": "q1"}, call, tool]),
            "REASONING-TOOLCALL-xyzzy",
        ),
        (
            "tools, then a new user turn: user, call, result, answer, user",
            json!([
            {"role": "user", "content": "q1"}, call, tool,
            {"role": "assistant", "content": "a1", "reasoning_content": "REASONING-FINAL-xyzzy"},
            {"role": "user", "content": "q2"}]),
            "REASONING-TOOLCALL-xyzzy",
        ),
    ];
    writeln!(
        out,
        "=== template probes (thinking mode): is the earlier reasoning rendered into the next prompt?"
    )?;
    for (name, messages, marker) in cases {
        // the tool-call shapes need tools; the plain one is rendered both ways
        for with_tools in [true, false] {
            if !with_tools && messages.to_string().contains("tool_call") {
                continue;
            }
            let mut body = json!({"messages": messages, "reasoning_effort": "high"});
            if with_tools {
                body["tools"] = tools.clone();
            }
            let (prompt, _) = chat.render(&body)?;
            writeln!(
                out,
                "  {name} [{}]: {}",
                if with_tools { "tools" } else { "no tools" },
                if prompt.contains(marker) {
                    "kept"
                } else {
                    "dropped"
                }
            )?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "offline study: needs PREFIX_REUSE_WORKLOADS (tools/prefix-subblock-workloads.py gen) and the tokenizer"]
fn prefix_reuse() -> Result<()> {
    let Some(dir) = std::env::var_os("PREFIX_REUSE_WORKLOADS").map(PathBuf::from) else {
        bail!(
            "set PREFIX_REUSE_WORKLOADS to a directory written by tools/prefix-subblock-workloads.py gen"
        );
    };
    let only: Option<Vec<String>> = std::env::var("PREFIX_REUSE_ONLY")
        .ok()
        .map(|s| s.split(',').map(str::to_owned).collect());
    let chat = DeepseekV41Chat::from_file(&tokenizer_path(), EOS)?;
    let tok = Tokenizer::from_file(&tokenizer_path())?;
    let mut files: Vec<_> = std::fs::read_dir(&dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().is_some_and(|x| x == "jsonl")
                && p.file_stem().is_some_and(|s| s != "reference")
        })
        .collect();
    files.sort();
    let mut out = String::new();
    template_probes(&chat, &mut out)?;
    let mut reference = String::new();
    for path in files {
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("?")
            .to_owned();
        if only.as_ref().is_some_and(|o| !o.contains(&name)) {
            continue;
        }
        let reqs = load(&chat, &path)?;
        for row in analyze(&tok, &name, &reqs, &mut out)? {
            reference.push_str(&row.to_string());
            reference.push('\n');
        }
    }
    println!("{out}");
    if let Some(d) = std::env::var_os("PREFIX_REUSE_OUT").map(PathBuf::from) {
        std::fs::create_dir_all(&d)?;
        std::fs::write(d.join("reference.jsonl"), reference)?;
        std::fs::write(d.join("report.txt"), out)?;
    }
    Ok(())
}
