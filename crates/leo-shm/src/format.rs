//! Segment format v1 (`KSHMW01`) and its manifest TSV v1, shared by
//! the holder (`holder`), the planner (`repack`) and the client (`client`).

use std::mem::size_of;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, ensure};
use sha2::{Digest, Sha256};

// ================================================================================================================
// Segment format v1 (magic `KSHMW01`).
//
//   [0, 4096)              Header (fixed, little endian)
//   [4096, data_offset)    the manifest TSV, verbatim (manifest_bytes long)
//   [data_offset, total)   tensor data; tensor i lives at data_offset + manifest offset_i,
//                          every offset 16 KiB aligned, every extent padded to 16 KiB
// ================================================================================================================

const _: () = assert!(cfg!(target_endian = "little"), "KSHMW01 is little endian");

/// "KSHMW01" and its NUL.
pub const MAGIC: [u8; 8] = *b"KSHMW01\0";
pub const LAYOUT_VERSION: u32 = 1;
/// Tensor alignment and padding in the data region, and the fill's read granularity.
pub const PAGE: u64 = 16384;
/// Bytes reserved for the header; the manifest starts here.
pub const HDR_FIXED: u64 = 4096;
pub const STATE_FILLING: u32 = 0;
pub const STATE_READY: u32 = 1;
/// `Header::flags` bit 0: the name was unlinked at once (fd-passing mode).
pub const FLAG_UNLINKED: u32 = 1;
/// The holder's greeting magic ("KSHMWFD" and its NUL).
pub const HELLO_MAGIC: [u8; 8] = *b"KSHMWFD\0";
/// The first line of a manifest starts with this.
pub const MANIFEST_PREFIX: &str = "# shmw-manifest v1 ";

/// `shmw_hdr`: the segment's first bytes. Python clients unpack it as `<8sIIQQQQQ32s32s32sqiIdd`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Header {
    pub magic: [u8; 8],
    pub layout_version: u32,
    /// Written last, after the data and hashes (release store).
    pub state: u32,
    /// Segment size (the ftruncate size).
    pub total_bytes: u64,
    /// 16 KiB aligned.
    pub data_offset: u64,
    /// Padded data region size.
    pub data_bytes: u64,
    pub n_tensors: u64,
    pub manifest_bytes: u64,
    /// SHA-256 of the manifest file's bytes.
    pub manifest_sha: [u8; 32],
    /// SHA-256 of the `layout_line`s (rank independent).
    pub layout_sha: [u8; 32],
    /// SHA-256 over the per-tensor SHA-256 digests, in manifest order.
    pub content_sha: [u8; 32],
    pub created_unix: i64,
    pub holder_pid: i32,
    pub flags: u32,
    /// The fill (copy) phase.
    pub fill_ms: f64,
    /// The content hash phase.
    pub hash_ms: f64,
}

/// `shmw_hello`: the holder's greeting; the segment fd rides on it (SCM_RIGHTS).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hello {
    pub magic: [u8; 8],
    pub total_bytes: u64,
    pub holder_pid: i32,
    pub pad: u32,
}

impl Hello {
    pub const SIZE: usize = size_of::<Hello>();

    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut b = [0u8; Self::SIZE];
        b[0..8].copy_from_slice(&self.magic);
        b[8..16].copy_from_slice(&self.total_bytes.to_le_bytes());
        b[16..20].copy_from_slice(&self.holder_pid.to_le_bytes());
        b[20..24].copy_from_slice(&self.pad.to_le_bytes());
        b
    }

    pub fn from_bytes(b: &[u8; Self::SIZE]) -> Hello {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&b[0..8]);
        Hello {
            magic,
            total_bytes: u64::from_le_bytes(b[8..16].try_into().expect("8 bytes")),
            holder_pid: i32::from_le_bytes(b[16..20].try_into().expect("4 bytes")),
            pad: u32::from_le_bytes(b[20..24].try_into().expect("4 bytes")),
        }
    }
}

/// `x` rounded up to a multiple of `a`.
pub fn rup(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

/// The line a tensor contributes to the layout hash: no paths, so two ranks of one sharding compare equal.
pub fn layout_line(name: &str, dtype: &str, shape: &str, offset: u64, nbytes: u64) -> String {
    format!("{name}\t{dtype}\t{shape}\t{offset}\t{nbytes}\n")
}

/// One manifest row: `name \t dtype \t shape \t offset \t nbytes \t src_path \t src_offset`.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub name: String,
    pub dtype: String,
    /// Comma separated, verbatim (it is hashed as written).
    pub shape: String,
    /// Relative to the data region; 16 KiB aligned.
    pub offset: u64,
    pub nbytes: u64,
    pub src: PathBuf,
    pub src_offset: u64,
}

/// A parsed manifest TSV v1.
#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    /// SHA-256 of the raw bytes.
    pub sha: [u8; 32],
    /// From the header line, checked against the rows.
    pub layout_sha: [u8; 32],
    pub data_bytes: u64,
    pub tensors: Vec<Tensor>,
}

impl Manifest {
    pub fn parse(raw: &[u8]) -> Result<Self> {
        let sha: [u8; 32] = Sha256::digest(raw).into();
        let text = std::str::from_utf8(raw).context("manifest is not UTF-8")?;
        let (head, mut rest) = text
            .split_once('\n')
            .ok_or_else(|| anyhow!("not a v1 manifest"))?;
        ensure!(head.starts_with(MANIFEST_PREFIX), "not a v1 manifest");
        let field = |k: &str| {
            head.split_whitespace()
                .find_map(|t| t.strip_prefix(k).and_then(|v| v.strip_prefix('=')))
                .ok_or_else(|| anyhow!("bad manifest header: no {k}="))
        };
        let data_bytes: u64 = field("data_bytes")?
            .parse()
            .context("bad manifest header: data_bytes")?;
        let n: usize = field("n")?.parse().context("bad manifest header: n")?;
        let mut layout_sha = [0u8; 32];
        hex::decode_to_slice(field("layout_sha256")?, &mut layout_sha)
            .context("bad manifest header: layout_sha256")?;

        let mut tensors = Vec::with_capacity(n);
        let mut lay = Sha256::new();
        for i in 0..n {
            let (line, r) = rest
                .split_once('\n')
                .ok_or_else(|| anyhow!("short line {i}"))?;
            rest = r;
            let f: Vec<&str> = line.split('\t').collect();
            ensure!(f.len() == 7, "line {i}: {} fields, not 7", f.len());
            let num = |s: &str, what: &str| {
                s.parse::<u64>()
                    .with_context(|| format!("line {i}: bad {what} {s:?}"))
            };
            let t = Tensor {
                name: f[0].to_string(),
                dtype: f[1].to_string(),
                shape: f[2].to_string(),
                offset: num(f[3], "offset")?,
                nbytes: num(f[4], "nbytes")?,
                src: PathBuf::from(f[5]),
                src_offset: num(f[6], "src_offset")?,
            };
            let end = t.offset.checked_add(rup(t.nbytes, PAGE));
            ensure!(
                t.offset.is_multiple_of(PAGE) && end.is_some_and(|e| e <= data_bytes),
                "bad offset for {}",
                t.name
            );
            lay.update(layout_line(&t.name, &t.dtype, &t.shape, t.offset, t.nbytes));
            tensors.push(t);
        }
        ensure!(
            <[u8; 32]>::from(lay.finalize()) == layout_sha,
            "layout hash mismatch"
        );
        Ok(Manifest {
            sha,
            layout_sha,
            data_bytes,
            tensors,
        })
    }

    /// The distinct source files, in first-use order.
    pub fn sources(&self) -> Vec<&Path> {
        let mut v: Vec<&Path> = Vec::new();
        for t in &self.tensors {
            if !v.contains(&t.src.as_path()) {
                v.push(&t.src);
            }
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use std::mem::offset_of;

    use super::*;

    fn manifest_text(rows: &[(&str, &str, &str, u64, u64)], data_bytes: u64) -> String {
        let mut lay = Sha256::new();
        let mut body = String::new();
        for (name, dt, shape, off, nb) in rows {
            lay.update(layout_line(name, dt, shape, *off, *nb));
            body.push_str(&format!(
                "{name}\t{dt}\t{shape}\t{off}\t{nb}\t/x/model-00001.safetensors\t{}\n",
                off + 8
            ));
        }
        format!(
            "# shmw-manifest v1 page=16384 data_bytes={data_bytes} n={} layout_sha256={} rank=0 tp=2 model_dir=x\n{body}",
            rows.len(),
            hex::encode(lay.finalize())
        )
    }

    #[test]
    fn header_layout_is_v1() {
        // the v1 header; Python: struct "<8sIIQQQQQ32s32s32sqiIdd" (184 bytes)
        assert_eq!(size_of::<Header>(), 184);
        assert_eq!(offset_of!(Header, magic), 0);
        assert_eq!(offset_of!(Header, layout_version), 8);
        assert_eq!(offset_of!(Header, state), 12);
        assert_eq!(offset_of!(Header, total_bytes), 16);
        assert_eq!(offset_of!(Header, data_offset), 24);
        assert_eq!(offset_of!(Header, data_bytes), 32);
        assert_eq!(offset_of!(Header, n_tensors), 40);
        assert_eq!(offset_of!(Header, manifest_bytes), 48);
        assert_eq!(offset_of!(Header, manifest_sha), 56);
        assert_eq!(offset_of!(Header, layout_sha), 88);
        assert_eq!(offset_of!(Header, content_sha), 120);
        assert_eq!(offset_of!(Header, created_unix), 152);
        assert_eq!(offset_of!(Header, holder_pid), 160);
        assert_eq!(offset_of!(Header, flags), 164);
        assert_eq!(offset_of!(Header, fill_ms), 168);
        assert_eq!(offset_of!(Header, hash_ms), 176);
        assert!(size_of::<Header>() as u64 <= HDR_FIXED);
        assert_eq!(&MAGIC[..7], b"KSHMW01");
        // shmw_hello: "<8sQiI"
        assert_eq!(Hello::SIZE, 24);
        let hello = Hello {
            magic: HELLO_MAGIC,
            total_bytes: 0x0102030405060708,
            holder_pid: -2,
            pad: 0,
        };
        let b = hello.to_bytes();
        assert_eq!(&b[..8], b"KSHMWFD\0");
        assert_eq!(&b[8..16], &[8, 7, 6, 5, 4, 3, 2, 1]);
        assert_eq!(&b[16..20], &(-2i32).to_le_bytes());
        assert_eq!(Hello::from_bytes(&b), hello);
    }

    #[test]
    fn manifest_parses_and_checks_layout() {
        let text = manifest_text(
            &[("a", "BF16", "2,3", 0, 12), ("b", "U8", "", 16384, 16385)],
            3 * 16384,
        );
        let m = Manifest::parse(text.as_bytes()).unwrap();
        assert_eq!(m.data_bytes, 3 * 16384);
        assert_eq!(m.tensors.len(), 2);
        assert_eq!(m.tensors[1].shape, "");
        assert_eq!(m.tensors[1].src_offset, 16392);
        assert_eq!(m.sha, <[u8; 32]>::from(Sha256::digest(text.as_bytes())));
        assert_eq!(m.sources(), vec![Path::new("/x/model-00001.safetensors")]);

        // a changed row no longer matches the header's layout hash
        let bad = text.replace("\t2,3\t", "\t3,2\t");
        assert!(
            format!("{:#}", Manifest::parse(bad.as_bytes()).unwrap_err())
                .contains("layout hash mismatch")
        );
        // unaligned offset, extent past data_bytes, short manifest, not a manifest
        let t = manifest_text(&[("a", "U8", "1", 8, 1)], 16384);
        assert!(Manifest::parse(t.as_bytes()).is_err());
        let t = manifest_text(&[("a", "U8", "16385", 0, 16385)], 16384);
        assert!(Manifest::parse(t.as_bytes()).is_err());
        let t = text.replace("n=2", "n=3");
        assert!(
            format!("{:#}", Manifest::parse(t.as_bytes()).unwrap_err()).contains("short line 2")
        );
        assert!(Manifest::parse(b"hello\n").is_err());
    }

    #[test]
    fn rup_pads_to_page() {
        assert_eq!(rup(0, PAGE), 0);
        assert_eq!(rup(1, PAGE), PAGE);
        assert_eq!(rup(PAGE, PAGE), PAGE);
        assert_eq!(rup(4096 + 900, PAGE), PAGE);
    }
}
