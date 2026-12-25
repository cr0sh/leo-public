//! `leo-shmd repack`: plans a segment layout (manifest TSV v1) from a rank's model dir, reading safetensors headers
//! only.
//!
//! The files are the values of the dir's `model.safetensors.index.json` `weight_map`, minus `engram/*` (the Engram
//! tables are read from SSD, not held): `model-*` first (sorted), then the rest (sorted), so a tp2-dspark segment
//! holds the tp2 layout as its prefix. Paths are kept as given (absolute, symlinks not resolved); clients match
//! files by realpath. Within a file tensors go in data-offset order; each starts at a 16 KiB aligned offset of the
//! data region and is padded to a 16 KiB multiple. The header line carries `layout_sha256` over the
//! `layout_line`s (no paths, rank or model dir), so two ranks of one sharding compare equal.

use std::collections::BTreeSet;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::format::{PAGE, layout_line, rup};

/// `leo-shmd repack` options (repack.py's, without its development filters).
#[derive(clap::Args, Clone, Debug)]
pub struct RepackArgs {
    /// A rank's model dir (with model.safetensors.index.json)
    #[arg(long)]
    pub shard: PathBuf,
    /// The manifest to write (atomically)
    #[arg(long)]
    pub out: PathBuf,
}

/// A planned manifest.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// The manifest file's bytes.
    pub text: String,
    pub files: usize,
    pub tensors: usize,
    /// Sum of the tensors' sizes.
    pub raw_bytes: u64,
    /// The padded data region.
    pub data_bytes: u64,
    pub layout_sha: [u8; 32],
    pub rank: String,
    pub tp: String,
}

/// Runs `leo-shmd repack`: writes the manifest and logs repack.py's summary line.
pub fn repack(a: &RepackArgs) -> Result<()> {
    let shard = absolute(&a.shard)?;
    let p = plan(&shard)?;
    crate::hf::write_atomic(&a.out, p.text.as_bytes())?;
    let lay = hex::encode(p.layout_sha);
    tracing::info!(
        "{}: {} tensors from {} files, {:.3} GB data, {:.3} GB padded, rank {}/{}, layout {}",
        a.out.display(),
        p.tensors,
        p.files,
        p.raw_bytes as f64 / 1e9,
        p.data_bytes as f64 / 1e9,
        p.rank,
        p.tp,
        &lay[..16]
    );
    Ok(())
}

/// The shard's files in segment order (repack.py `files_of`).
pub fn files_of(shard: &Path) -> Result<Vec<PathBuf>> {
    let idx = shard.join("model.safetensors.index.json");
    let v: Value = serde_json::from_slice(
        &std::fs::read(&idx).with_context(|| format!("read {}", idx.display()))?,
    )
    .with_context(|| format!("parse {}", idx.display()))?;
    let wm = v["weight_map"]
        .as_object()
        .with_context(|| format!("{}: no weight_map", idx.display()))?;
    let mut names = BTreeSet::new();
    for f in wm.values() {
        let f = f
            .as_str()
            .with_context(|| format!("{}: weight_map value {f} is not a string", idx.display()))?;
        if !f.starts_with("engram/") {
            names.insert(f.to_string());
        }
    }
    let is_model = |n: &String| {
        Path::new(n)
            .file_name()
            .is_some_and(|b| b.to_string_lossy().starts_with("model-"))
    };
    let (model, rest): (Vec<String>, Vec<String>) = names.into_iter().partition(is_model);
    Ok(model.iter().chain(&rest).map(|n| shard.join(n)).collect())
}

/// Plans the manifest of `shard` (an absolute path, kept as given).
pub fn plan(shard: &Path) -> Result<Plan> {
    let files = files_of(shard)?;
    let mut meta: Option<serde_json::Map<String, Value>> = None;
    let (mut off, mut raw_bytes, mut n) = (0u64, 0u64, 0usize);
    let mut lines = String::new();
    let mut lay = Sha256::new();
    for f in &files {
        let (base, header) = read_header(f)?;
        let mut items = Vec::new();
        for (name, v) in header.0 {
            if name == "__metadata__" {
                if meta.is_none()
                    && let Value::Object(m) = v
                    && !m.is_empty()
                {
                    meta = Some(m); // the first model-* file's (they come first)
                }
                continue;
            }
            let ctx = || format!("{}: tensor {name}", f.display());
            let dtype = v["dtype"].as_str().with_context(ctx)?.to_string();
            let shape = v["shape"]
                .as_array()
                .with_context(ctx)?
                .iter()
                .map(|d| d.as_u64().map(|d| d.to_string()).with_context(ctx))
                .collect::<Result<Vec<_>>>()?
                .join(",");
            let offs = v["data_offsets"].as_array().with_context(ctx)?;
            ensure!(offs.len() == 2, "{}: data_offsets", ctx());
            let (s, e) = (
                offs[0].as_u64().with_context(ctx)?,
                offs[1].as_u64().with_context(ctx)?,
            );
            ensure!(e >= s, "{}: data_offsets end before start", ctx());
            items.push((name, dtype, shape, s, e - s));
        }
        items.sort_by_key(|it| it.3); // stable: ties keep the header's order, as Python's sorted does
        for (name, dtype, shape, s, nb) in items {
            lay.update(layout_line(&name, &dtype, &shape, off, nb));
            lines.push_str(&format!(
                "{name}\t{dtype}\t{shape}\t{off}\t{nb}\t{}\t{}\n",
                f.display(),
                base + s
            ));
            off += rup(nb, PAGE);
            raw_bytes += nb;
            n += 1;
        }
    }
    let layout_sha: [u8; 32] = lay.finalize().into();
    let field = |k: &str| match meta.as_ref().and_then(|m| m.get(k)) {
        None => "?".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(v) => v.to_string(),
    };
    let (rank, tp) = (field("omlx_tensor_rank"), field("omlx_tensor_size"));
    let model_dir = shard
        .file_name()
        .map(|b| b.to_string_lossy().into_owned())
        .unwrap_or_default();
    let text = format!(
        "# shmw-manifest v1 page={PAGE} data_bytes={off} n={n} layout_sha256={} rank={rank} tp={tp} \
         model_dir={model_dir}\n{lines}",
        hex::encode(layout_sha)
    );
    Ok(Plan {
        text,
        files: files.len(),
        tensors: n,
        raw_bytes,
        data_bytes: off,
        layout_sha,
        rank,
        tp,
    })
}

/// A safetensors header: (the data's file offset, its JSON object in file order).
fn read_header(f: &Path) -> Result<(u64, Ordered)> {
    let mut file = File::open(f).with_context(|| format!("open {}", f.display()))?;
    let mut len = [0u8; 8];
    file.read_exact(&mut len)
        .with_context(|| format!("{}: header length", f.display()))?;
    let n = u64::from_le_bytes(len);
    ensure!(n <= 100 << 20, "{}: header of {n} bytes", f.display());
    let mut h = vec![0u8; n as usize];
    file.read_exact(&mut h)
        .with_context(|| format!("{}: header", f.display()))?;
    let o: Ordered =
        serde_json::from_slice(&h).with_context(|| format!("{}: header JSON", f.display()))?;
    Ok((8 + n, o))
}

/// A JSON object's entries in file order (repack.py's dict order; the tie order of its sort).
struct Ordered(Vec<(String, Value)>);

impl<'de> serde::Deserialize<'de> for Ordered {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = Ordered;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut m: A,
            ) -> std::result::Result<Ordered, A::Error> {
                let mut v = Vec::new();
                while let Some(e) = m.next_entry::<String, Value>()? {
                    v.push(e);
                }
                Ok(Ordered(v))
            }
        }
        d.deserialize_map(V)
    }
}

/// `os.path.abspath`: absolute and lexically normalized; symlinks not resolved.
fn absolute(p: &Path) -> Result<PathBuf> {
    let a = std::path::absolute(p).with_context(|| format!("absolute path of {}", p.display()))?;
    let mut out = PathBuf::new();
    for c in a.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            c => out.push(c),
        }
    }
    if out.as_os_str().is_empty() {
        bail!("empty path {}", p.display());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::Manifest;

    /// Writes a safetensors file with these (name, dtype, shape, bytes) in this header order; data in reverse
    /// order so data-offset order differs from header order.
    fn write_st(p: &Path, tensors: &[(&str, &str, &[u64], usize)], meta: Option<&str>) {
        let mut off = 0usize;
        let mut ents = Vec::new();
        let mut data = Vec::new();
        for (name, dt, shape, nb) in tensors.iter().rev() {
            ents.push(format!(
                "\"{name}\":{{\"dtype\":\"{dt}\",\"shape\":{shape:?},\"data_offsets\":[{off},{}]}}",
                off + nb
            ));
            data.extend((0..*nb).map(|i| (i + off) as u8));
            off += nb;
        }
        ents.reverse();
        if let Some(m) = meta {
            ents.insert(0, format!("\"__metadata__\":{m}"));
        }
        let h = format!("{{{}}}", ents.join(","));
        let mut b = (h.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(h.as_bytes());
        b.extend_from_slice(&data);
        std::fs::write(p, b).unwrap();
    }

    #[test]
    fn plan_matches_repack_py() {
        let d = tempfile::tempdir().unwrap();
        let shard = d.path().join("tp2");
        std::fs::create_dir_all(shard.join("engram")).unwrap();
        let meta = r#"{"omlx_tensor_rank":"1","omlx_tensor_size":"2"}"#;
        write_st(
            &shard.join("model-00002-of-00002.safetensors"),
            &[("z.w", "U8", &[3], 3)],
            None,
        );
        write_st(
            &shard.join("model-00001-of-00002.safetensors"),
            &[
                ("b.w", "BF16", &[2, 3], 12),
                ("a.w", "F32", &[], 4),
                ("c.w", "U32", &[4096, 2], 32768),
            ],
            Some(meta),
        );
        write_st(
            &shard.join("dspark-00001.safetensors"),
            &[("d.w", "U8", &[1], 1)],
            None,
        );
        let idx = r#"{"metadata":{},"weight_map":{"z.w":"model-00002-of-00002.safetensors",
            "a.w":"model-00001-of-00002.safetensors","b.w":"model-00001-of-00002.safetensors",
            "c.w":"model-00001-of-00002.safetensors","d.w":"dspark-00001.safetensors",
            "e.w":"engram/engram-00001.safetensors"}}"#;
        std::fs::write(shard.join("model.safetensors.index.json"), idx).unwrap();

        let files = files_of(&shard).unwrap();
        let names: Vec<_> = files
            .iter()
            .map(|f| f.file_name().unwrap().to_str().unwrap())
            .collect();
        assert_eq!(
            names,
            [
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
                "dspark-00001.safetensors"
            ]
        );

        let p = plan(&shard).unwrap();
        // write_st lays data out in reverse header order: c.w, a.w, b.w
        let f1 = shard.join("model-00001-of-00002.safetensors");
        let f1h = 8 + std::fs::read(&f1).unwrap()[..8]
            .iter()
            .rev()
            .fold(0u64, |a, &b| a << 8 | b as u64);
        let f2 = shard.join("model-00002-of-00002.safetensors");
        let f2h = 8 + std::fs::read(&f2).unwrap()[..8]
            .iter()
            .rev()
            .fold(0u64, |a, &b| a << 8 | b as u64);
        let f3 = shard.join("dspark-00001.safetensors");
        let f3h = 8 + std::fs::read(&f3).unwrap()[..8]
            .iter()
            .rev()
            .fold(0u64, |a, &b| a << 8 | b as u64);
        let rows = [
            ("c.w", "U32", "4096,2", 0, 32768, &f1, f1h),
            ("a.w", "F32", "", 32768, 4, &f1, f1h + 32768),
            ("b.w", "BF16", "2,3", 49152, 12, &f1, f1h + 32772),
            ("z.w", "U8", "3", 65536, 3, &f2, f2h),
            ("d.w", "U8", "1", 81920, 1, &f3, f3h),
        ];
        let mut lay = Sha256::new();
        let mut body = String::new();
        for (n, dt, sh, off, nb, f, so) in rows {
            lay.update(format!("{n}\t{dt}\t{sh}\t{off}\t{nb}\n"));
            body.push_str(&format!(
                "{n}\t{dt}\t{sh}\t{off}\t{nb}\t{}\t{so}\n",
                f.display()
            ));
        }
        let lay = hex::encode(lay.finalize());
        let want = format!(
            "# shmw-manifest v1 page=16384 data_bytes=98304 n=5 layout_sha256={lay} rank=1 tp=2 model_dir=tp2\n{body}"
        );
        assert_eq!(p.text, want);
        assert_eq!(
            (p.files, p.tensors, p.raw_bytes, p.data_bytes),
            (3, 5, 32768 + 4 + 12 + 3 + 1, 98304)
        );
        assert_eq!((p.rank.as_str(), p.tp.as_str()), ("1", "2"));

        // the holder's parser accepts it and agrees
        let m = Manifest::parse(p.text.as_bytes()).unwrap();
        assert_eq!(m.layout_sha, p.layout_sha);
        assert_eq!(m.data_bytes, 98304);
        assert_eq!(m.sources().len(), 3);

        // repack writes it (no temporary file left behind)
        let out = d.path().join("out/m.tsv");
        repack(&RepackArgs {
            shard: shard.join("../tp2/."),
            out: out.clone(),
        })
        .unwrap();
        assert_eq!(std::fs::read_to_string(&out).unwrap(), want);
        let names: Vec<_> = std::fs::read_dir(d.path().join("out"))
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, ["m.tsv"]);
    }

    #[test]
    fn no_metadata_gives_question_marks() {
        let d = tempfile::tempdir().unwrap();
        write_st(
            &d.path().join("model-1.safetensors"),
            &[("x", "U8", &[1], 1)],
            None,
        );
        std::fs::write(
            d.path().join("model.safetensors.index.json"),
            r#"{"weight_map":{"x":"model-1.safetensors"}}"#,
        )
        .unwrap();
        let p = plan(d.path()).unwrap();
        assert!(
            p.text
                .lines()
                .next()
                .unwrap()
                .contains(" rank=? tp=? model_dir="),
            "{}",
            p.text
        );
    }

    #[test]
    fn absolute_is_lexical() {
        assert_eq!(
            absolute(Path::new("/a/b/../c/./d")).unwrap(),
            PathBuf::from("/a/c/d")
        );
    }
}
