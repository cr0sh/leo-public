//! The sync record, `install.txt` in each host's state dir ([`crate::Paths::install_record`]), written by
//! `leoctl sync` on every host of the config. It names that host's paths (all absolute, as that host resolves them):
//! where its `leo` is, its config file, and its data and state dirs.
//!
//! ```text
//! format: 3
//! synced: 2026-12-03T12:00:00Z
//! by: host-b
//! data: /Users/u/.local/share/leo
//! state: /Users/u/.local/state/leo
//! file leo <sha256> <size> <mtime> /Users/u/.cargo/bin/leo
//! file config <sha256> <size> <mtime> /Users/u/.config/leo/leo.toml
//! ```
//!
//! `by` is the host that ran the sync; `size` (bytes) and `mtime` (Unix seconds) are the file's on that host
//! after the copy. The path is the rest of its line. The sha256 of the whole `leo` is the build ID.
//!
//! Two shell scripts read the `file` lines too, on a host whose record this process has not seen: leoctl's
//! `install::read_script` and leo-check's staging probe. A change to the layout changes them.

use std::fmt;
use std::path::{Path, PathBuf};

const FORMAT: &str = "format: 3";
const OLD_RECORD: &str = "old three-binary install record format";
/// The symlink names next to `leo`.
pub const ALIASES: [&str; 3] = ["leo-rank", "leo-shmd", "leoctl"];
pub const LEO: &str = "leo";
pub const CONFIG: &str = "config";
/// The keys of a complete record, in order.
pub const KEYS: [&str; 2] = [LEO, CONFIG];

/// One recorded file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct File {
    pub key: String,
    /// 64 lower-case hex digits.
    pub sha256: String,
    pub size: u64,
    pub mtime: i64,
    pub path: PathBuf,
}

/// A host's `install.txt`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Install {
    pub synced: String,
    pub by: String,
    pub data: PathBuf,
    pub state: PathBuf,
    /// One per [`KEYS`] entry, in that order.
    pub files: Vec<File>,
}

/// Why a text is not a record this build reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecordError {
    /// Another record format: the hosts are certainly not in step.
    Format(String),
    /// Not a record.
    Malformed(String),
}

impl fmt::Display for RecordError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecordError::Format(s) | RecordError::Malformed(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for RecordError {}

impl Install {
    pub fn render(&self) -> String {
        let mut s = format!(
            "{FORMAT}\nsynced: {}\nby: {}\ndata: {}\nstate: {}\n",
            self.synced,
            self.by,
            self.data.display(),
            self.state.display()
        );
        for f in &self.files {
            s += &format!(
                "file {} {} {} {} {}\n",
                f.key,
                f.sha256,
                f.size,
                f.mtime,
                f.path.display()
            );
        }
        s
    }

    /// A complete record (every key once, absolute paths), else why not.
    pub fn parse(text: &str) -> Result<Install, RecordError> {
        let mut lines = text.lines();
        let first = lines.next().unwrap_or("");
        if first != FORMAT {
            let expected = format!("expected `{FORMAT}` first");
            return Err(if first.starts_with("format: ") {
                RecordError::Format(expected)
            } else if !first.starts_with("synced: ") {
                RecordError::Malformed(expected)
            } else if lines.any(|l| l.starts_with("format:")) {
                RecordError::Format(expected)
            } else {
                RecordError::Format(OLD_RECORD.into())
            });
        }
        Install::parse_body(lines).map_err(RecordError::Malformed)
    }

    /// The lines after the format line.
    fn parse_body<'a>(mut lines: impl Iterator<Item = &'a str>) -> Result<Install, String> {
        let mut field = |k: &str| {
            lines
                .next()
                .and_then(|l| l.strip_prefix(&format!("{k}: ")))
                .filter(|v| !v.trim().is_empty() && !v.contains('\0'))
                .map(String::from)
                .ok_or_else(|| format!("expected a `{k}:` line"))
        };
        let abs = |k: &str, value: String| -> Result<PathBuf, String> {
            let p = PathBuf::from(value);
            if p.is_absolute() {
                Ok(p)
            } else {
                Err(format!("{k} {} is not absolute", p.display()))
            }
        };
        let (synced, by, data, state) = (
            field("synced")?,
            field("by")?,
            abs("data", field("data")?)?,
            abs("state", field("state")?)?,
        );
        let mut files = Vec::new();
        for line in lines {
            let l = line
                .strip_prefix("file ")
                .ok_or_else(|| format!("unexpected line `{line}`"))?;
            let mut w = l.splitn(5, ' ');
            let mut next = || w.next().ok_or_else(|| format!("short line `file {l}`"));
            let (key, sha256, size, mtime, path) = (next()?, next()?, next()?, next()?, next()?);
            if ALIASES.contains(&key) {
                return Err(OLD_RECORD.into());
            }
            let bad = || format!("bad line `file {l}`");
            if path.contains('\0') {
                return Err(bad());
            }
            let path = PathBuf::from(path);
            if sha256.len() != 64
                || !sha256
                    .bytes()
                    .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
                || !path.is_absolute()
                || (key == LEO && path.file_name().is_none_or(|name| name != LEO))
            {
                return Err(bad());
            }
            files.push(File {
                key: key.into(),
                sha256: sha256.into(),
                size: size.parse().map_err(|_| bad())?,
                mtime: mtime.parse().map_err(|_| bad())?,
                path,
            });
        }
        let keys: Vec<&str> = files.iter().map(|f| f.key.as_str()).collect();
        if keys != KEYS {
            return Err(format!("files {keys:?}, want {KEYS:?}"));
        }
        Ok(Install {
            synced,
            by,
            data,
            state,
            files,
        })
    }

    pub fn file(&self, key: &str) -> &File {
        self.files
            .iter()
            .find(|f| f.key == key)
            .unwrap_or_else(|| panic!("a parsed record has {key}"))
    }

    /// The path to invoke, derived from the recorded `leo` path without resolving the symlink.
    pub fn alias(&self, name: &str) -> PathBuf {
        debug_assert!(ALIASES.contains(&name));
        self.file(LEO).path.with_file_name(name)
    }

    pub fn config(&self) -> &Path {
        &self.file(CONFIG).path
    }

    /// SHA-256 of the whole multicall binary.
    pub fn build_id(&self) -> &str {
        &self.file(LEO).sha256
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sha(c: char) -> String {
        c.to_string().repeat(64)
    }

    fn record() -> Install {
        let file = |key: &str, sha256: String, path: &str| File {
            key: key.into(),
            sha256,
            size: 10,
            mtime: 1_796_040_000,
            path: path.into(),
        };
        Install {
            synced: "2026-11-30T12:00:00Z".into(),
            by: "host-b".into(),
            data: "/h/.local/share/leo".into(),
            state: "/h/.local/state/leo".into(),
            files: vec![
                file(LEO, sha('0'), "/h/my bin/leo"),
                file(CONFIG, sha('a'), "/h/.config/leo/leo.toml"),
            ],
        }
    }

    #[test]
    fn record_round_trips() {
        let r = record();
        let text = r.render();
        assert_eq!(
            text,
            format!(
                "format: 3\nsynced: 2026-11-30T12:00:00Z\nby: host-b\ndata: /h/.local/share/leo\nstate: /h/.local/state/leo\n\
             file leo {} 10 1796040000 /h/my bin/leo\nfile config {} 10 1796040000 /h/.config/leo/leo.toml\n",
                sha('0'),
                sha('a')
            )
        );
        let p = Install::parse(&text).unwrap();
        assert_eq!(p, r);
        assert_eq!(p.build_id(), sha('0'));
        for name in ALIASES {
            assert_eq!(p.alias(name), Path::new("/h/my bin").join(name));
        }
        assert_eq!(p.config(), Path::new("/h/.config/leo/leo.toml"));
    }

    #[test]
    fn other_formats_are_refused_as_such() {
        let text = record().render();
        for (other, why) in [
            (
                text.replace("format: 3", "format: 1"),
                "expected `format: 3` first",
            ),
            (
                text.replace("format: 3", "format: 2"),
                "expected `format: 3` first",
            ),
            (
                text.replace("format: 3", "format: 4"),
                "expected `format: 3` first",
            ),
            (
                text.replace("format: 3\n", ""),
                "old three-binary install record format",
            ),
            (
                "synced: x\n".into(),
                "old three-binary install record format",
            ),
            (
                "synced: x\nformat: 3\n".into(),
                "expected `format: 3` first",
            ),
        ] {
            assert_eq!(
                Install::parse(&other),
                Err(RecordError::Format(why.into())),
                "{other}"
            );
        }
    }

    #[test]
    fn bad_records_are_refused() {
        let text = record().render();
        let (header, config) = text.split_once("file config").unwrap();
        let (fields, leo) = header.split_once("file leo").unwrap();
        for (bad, why) in [
            (String::new(), "expected `format: 3` first"),
            (format!("x\n{text}"), "expected `format: 3` first"),
            (
                text.replace("file leo ", "file leo-rank "),
                "old three-binary",
            ),
            (text.replace("synced:", "x:"), "synced:"),
            (
                text.replace("by: host-b\n", "by: host-b\nby: twice\n"),
                "data:",
            ),
            (text.replace("state: /h", "state: h"), "not absolute"),
            (format!("{text}unknown\n"), "unexpected line"),
            (format!("{text}file config{config}"), "want"),
            (format!("{fields}file config{config}file leo{leo}"), "want"),
            (text.replace("file leo ", "file other "), "want"),
            (text.replace("file config ", "file other "), "want"),
            (header.to_owned(), "want"),
            (text.replace(" 10 ", " x "), "bad line"),
            (text.replace(" 1796040000 ", " x "), "bad line"),
            (text.replace(&sha('0'), "00"), "bad line"),
            (text.replace(&sha('a'), &sha('A')), "bad line"),
            (text.replace("/h/my bin/leo", "rel/leo"), "bad line"),
            (
                text.replace("/h/my bin/leo", "/h/my bin/not-leo"),
                "bad line",
            ),
        ] {
            match Install::parse(&bad) {
                Err(RecordError::Malformed(e)) => assert!(e.contains(why), "{why:?}: {e}"),
                r => panic!("{bad}: {r:?}"),
            }
        }
    }
}
