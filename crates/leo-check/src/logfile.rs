//! libtest's `--logfile`: one record per test that finished, written and flushed as it finishes:
//! `ok NAME`, `failed NAME`, `failed: MSG NAME`, `ignored NAME`, `ignored: MSG NAME`, where MSG may span lines.
//! A record is parsed whole: it ends with ` NAME` for a name of the manifest (doctest names hold spaces, so only a
//! known name delimits it), at the end of a line that is the file's last or followed by the start of a record.
//! Anything that does not parse is an error, never skipped.

use std::collections::BTreeSet;

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum Outcome {
    Ok,
    Failed,
    Ignored,
    /// Only synthesized by the runner from a verified memory refusal, never parsed from test output.
    Refused,
}

impl Outcome {
    pub fn word(self) -> &'static str {
        match self {
            Outcome::Ok => "ok",
            Outcome::Failed => "failed",
            Outcome::Ignored => "ignored",
            Outcome::Refused => "refused",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Record {
    pub name: String,
    pub outcome: Outcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msg: Option<String>,
}

const PLAIN: [(&str, Outcome); 3] = [
    ("ok ", Outcome::Ok),
    ("failed ", Outcome::Failed),
    ("ignored ", Outcome::Ignored),
];
const WITH_MSG: [(&str, Outcome); 2] = [
    ("failed: ", Outcome::Failed),
    ("ignored: ", Outcome::Ignored),
];

fn starts_record(line: &str) -> bool {
    PLAIN
        .iter()
        .chain(&WITH_MSG)
        .any(|(p, _)| line.starts_with(p))
}

/// The records of a logfile, against the names of the tests the process was given (`names`).
/// A plain record whose name is not in `names` is returned as it is (reconciliation reports it as unexpected).
pub fn parse(text: &str, names: &BTreeSet<String>) -> Result<Vec<Record>, String> {
    let lines: Vec<&str> = text
        .strip_suffix('\n')
        .unwrap_or(text)
        .split('\n')
        .collect();
    if text.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        if let Some((p, o)) = WITH_MSG.iter().find(|(p, _)| line.starts_with(p)) {
            let mut buf = line[p.len()..].to_string();
            let mut j = i;
            loop {
                let next_starts = j + 1 == lines.len() || starts_record(lines[j + 1]);
                if next_starts && let Some(name) = ends_with_name(&buf, names) {
                    let msg = buf[..buf.len() - name.len() - 1].to_string();
                    out.push(Record {
                        name: name.to_string(),
                        outcome: *o,
                        msg: Some(msg),
                    });
                    break;
                }
                j += 1;
                if j == lines.len() {
                    return Err(format!(
                        "line {}: a record that ends with no known test name: {line:?}",
                        i + 1
                    ));
                }
                buf.push('\n');
                buf.push_str(lines[j]);
            }
            i = j + 1;
            continue;
        }
        if let Some((p, o)) = PLAIN.iter().find(|(p, _)| line.starts_with(p)) {
            let name = &line[p.len()..];
            if name.is_empty() {
                return Err(format!("line {}: a record without a test name", i + 1));
            }
            out.push(Record {
                name: name.to_string(),
                outcome: *o,
                msg: None,
            });
            i += 1;
            continue;
        }
        return Err(format!("line {}: not a test record: {line:?}", i + 1));
    }
    Ok(out)
}

/// The longest name of `names` that `buf` ends with, after a space.
fn ends_with_name<'a>(buf: &str, names: &'a BTreeSet<String>) -> Option<&'a str> {
    names
        .iter()
        .filter(|n| {
            buf.len() > n.len()
                && buf.ends_with(n.as_str())
                && buf.as_bytes()[buf.len() - n.len() - 1] == b' '
        })
        .max_by_key(|n| n.len())
        .map(String::as_str)
}

/// The results in libtest's human output (`test NAME ... ok|FAILED|ignored[, MSG]`), for rustdoc, which runs a crate's
/// doctests in several harnesses (merged, and standalone ones such as `compile_fail`): one `--logfile` would be
/// truncated by each harness in turn, while every harness prints its lines. A harness may add a qualifier to the name
/// (`NAME - compile fail`, `NAME - should panic`): the longest known name that the reported one equals or starts with
/// followed by ` - ` is taken. A line whose name is not known is returned as it is (reported as unexpected).
pub fn parse_pretty(text: &str, names: &BTreeSet<String>) -> Vec<Record> {
    let mut out = Vec::new();
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("test ") else {
            continue;
        };
        let Some((name, result)) = rest.rsplit_once(" ... ") else {
            continue;
        };
        let (outcome, msg) = match result {
            "ok" => (Outcome::Ok, None),
            "FAILED" => (Outcome::Failed, None),
            "ignored" => (Outcome::Ignored, None),
            r => match r.strip_prefix("ignored, ") {
                Some(m) => (Outcome::Ignored, Some(m.to_string())),
                None => continue,
            },
        };
        let known = if names.contains(name) {
            Some(name)
        } else {
            names
                .iter()
                .filter(|n| {
                    name.len() > n.len() + 3
                        && name.starts_with(n.as_str())
                        && name[n.len()..].starts_with(" - ")
                })
                .max_by_key(|n| n.len())
                .map(String::as_str)
        };
        out.push(Record {
            name: known.unwrap_or(name).to_string(),
            outcome,
            msg,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(v: &[&str]) -> BTreeSet<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn every_record_form() {
        let n = names(&[
            "a::ok",
            "a::bad",
            "a::msg",
            "a::ig",
            "a::igm",
            "src/lib.rs - f (line 3)",
        ]);
        let text = "ok a::ok\nfailed a::bad\nfailed: assertion\nleft: 1\nright: 2 a::msg\nignored a::ig\n\
                    ignored: check-long: slow a::igm\nok src/lib.rs - f (line 3)\n";
        let r = parse(text, &n).unwrap();
        let got: Vec<_> = r.iter().map(|r| (r.name.as_str(), r.outcome)).collect();
        assert_eq!(
            got,
            [
                ("a::ok", Outcome::Ok),
                ("a::bad", Outcome::Failed),
                ("a::msg", Outcome::Failed),
                ("a::ig", Outcome::Ignored),
                ("a::igm", Outcome::Ignored),
                ("src/lib.rs - f (line 3)", Outcome::Ok),
            ]
        );
        assert_eq!(r[2].msg.as_deref(), Some("assertion\nleft: 1\nright: 2"));
        assert_eq!(r[4].msg.as_deref(), Some("check-long: slow"));
    }

    #[test]
    fn a_message_line_that_ends_with_a_name_does_not_cut_the_record() {
        let n = names(&["m::t", "m::u"]);
        let text = "failed: panicked in m::t\nwhile running m::t\nok m::u\n";
        let r = parse(text, &n).unwrap();
        assert_eq!(r[0].msg.as_deref(), Some("panicked in m::t\nwhile running"));
        assert_eq!(r.len(), 2);
        // longest name wins
        let n = names(&["t", "x t"]);
        let r = parse("failed: boom x t\n", &n).unwrap();
        assert_eq!(
            (r[0].name.as_str(), r[0].msg.as_deref()),
            ("x t", Some("boom"))
        );
    }

    #[test]
    fn duplicates_and_unknown_plain_names_pass_through() {
        let n = names(&["a"]);
        let r = parse("ok a\nok a\nok zzz\n", &n).unwrap();
        assert_eq!(r.len(), 3);
        assert_eq!(r[2].name, "zzz");
    }

    #[test]
    fn what_does_not_parse_is_an_error() {
        let n = names(&["a"]);
        assert!(parse("garbage\n", &n).is_err());
        assert!(parse("failed: msg without name\n", &n).is_err());
        assert!(parse("ok \n", &n).is_err());
        assert!(parse("ok a\nfail", &n).is_err());
        assert_eq!(parse("", &n).unwrap(), vec![]);
    }
}
