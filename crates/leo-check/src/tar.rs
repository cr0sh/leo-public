//! A minimal tar (ustar, with pax `path`/`linkpath` records for long names) for staging over ssh: the writer streams
//! files, byte strings and symlinks; the reader extracts regular files and symlinks into a fresh directory, hashing
//! each file as it is written. Names must be plain relative paths; an entry that would write through a symlink, over
//! an existing path, or outside the directory is refused.

use sha2::{Digest, Sha256};
use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Component, Path, PathBuf};

const BLOCK: usize = 512;

pub struct Writer<W: Write> {
    w: W,
    /// Bytes written so far.
    pub written: u64,
}

fn octal(buf: &mut [u8], v: u64, field: &str) -> io::Result<()> {
    let s = format!("{:0width$o}\0", v, width = buf.len() - 1);
    if s.len() > buf.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "ustar {field} {v} exceeds the {}-digit octal field",
                buf.len() - 1
            ),
        ));
    }
    buf.copy_from_slice(s.as_bytes());
    Ok(())
}

fn header(name: &[u8], size: u64, mode: u32, kind: u8, link: &[u8]) -> io::Result<[u8; BLOCK]> {
    let mut h = [0u8; BLOCK];
    h[..name.len()].copy_from_slice(name);
    octal(&mut h[100..108], mode as u64, "mode")?;
    octal(&mut h[108..116], 0, "uid")?;
    octal(&mut h[116..124], 0, "gid")?;
    octal(&mut h[124..136], size, "size")?;
    octal(&mut h[136..148], 0, "mtime")?;
    h[156] = kind;
    h[157..157 + link.len()].copy_from_slice(link);
    h[257..263].copy_from_slice(b"ustar\0");
    h[263..265].copy_from_slice(b"00");
    h[148..156].copy_from_slice(b"        ");
    let sum: u64 = h.iter().map(|&b| u64::from(b)).sum();
    octal(&mut h[148..155], sum, "checksum")?;
    Ok(h)
}

/// One pax record, `LEN key=value\n`, where LEN counts the whole record.
fn pax_record(key: &str, value: &[u8]) -> Vec<u8> {
    let body = key.len() + value.len() + 3;
    let mut n = body + 1;
    while n != body + n.to_string().len() {
        n = body + n.to_string().len();
    }
    let mut v = format!("{n} {key}=").into_bytes();
    v.extend_from_slice(value);
    v.push(b'\n');
    v
}

impl<W: Write> Writer<W> {
    pub fn new(w: W) -> Self {
        Writer { w, written: 0 }
    }

    fn put(&mut self, b: &[u8]) -> io::Result<()> {
        self.w.write_all(b)?;
        self.written += b.len() as u64;
        Ok(())
    }

    fn pad(&mut self, size: u64) -> io::Result<()> {
        let rem = (size % BLOCK as u64) as usize;
        if rem != 0 {
            self.put(&vec![0u8; BLOCK - rem])?;
        }
        Ok(())
    }

    fn head(&mut self, name: &str, size: u64, mode: u32, kind: u8, link: &str) -> io::Result<()> {
        check_name(name)?;
        let (mut n, mut l) = (name.as_bytes(), link.as_bytes());
        let mut pax = Vec::new();
        if n.len() > 99 || l.len() > 99 {
            if n.len() > 99 {
                pax.extend(pax_record("path", n));
                n = b"././@long";
            }
            if l.len() > 99 {
                pax.extend(pax_record("linkpath", l));
                l = b"././@long";
            }
        }
        let h = header(n, size, mode, kind, l)
            .map_err(|e| io::Error::new(e.kind(), format!("tar entry {name:?}: {e}")))?;
        if !pax.is_empty() {
            let pax_header = header(b"././@PaxHeader", pax.len() as u64, 0o644, b'x', b"")?;
            self.put(&pax_header)?;
            self.put(&pax)?;
            self.pad(pax.len() as u64)?;
        }
        self.put(&h)
    }

    /// The file at `path` as `name` (mode 0755 when it is executable, else 0644).
    pub fn file(&mut self, name: &str, path: &Path) -> io::Result<()> {
        let at_path = |e: io::Error| io::Error::new(e.kind(), format!("{}: {e}", path.display()));
        let mut f = fs::File::open(path).map_err(at_path)?;
        let m = f.metadata().map_err(at_path)?;
        let mode = if m.permissions().mode() & 0o111 != 0 {
            0o755
        } else {
            0o644
        };
        self.head(name, m.len(), mode, b'0', "")?;
        let n = io::copy(&mut (&mut f).take(m.len()), &mut self.w).map_err(at_path)?;
        if n != m.len() {
            return Err(io::Error::other(format!(
                "{} changed while it was sent",
                path.display()
            )));
        }
        self.written += n;
        self.pad(n)
    }

    pub fn bytes(&mut self, name: &str, data: &[u8], mode: u32) -> io::Result<()> {
        self.head(name, data.len() as u64, mode, b'0', "")?;
        self.put(data)?;
        self.pad(data.len() as u64)
    }

    pub fn symlink(&mut self, name: &str, target: &str) -> io::Result<()> {
        self.head(name, 0, 0o777, b'2', target)
    }

    /// The end-of-archive blocks; returns the writer.
    pub fn finish(mut self) -> io::Result<W> {
        self.put(&[0u8; 2 * BLOCK])?;
        self.w.flush()?;
        Ok(self.w)
    }
}

fn check_name(name: &str) -> io::Result<()> {
    let p = Path::new(name);
    if name.is_empty()
        || name.contains('\0')
        || name.ends_with('/')
        || p.components().any(|c| !matches!(c, Component::Normal(_)))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("not a plain relative name: {name:?}"),
        ));
    }
    Ok(())
}

/// One extracted entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Entry {
    File {
        name: String,
        sha256: String,
        exec: bool,
    },
    Symlink {
        name: String,
        target: String,
    },
}

impl Entry {
    pub fn name(&self) -> &str {
        match self {
            Entry::File { name, .. } | Entry::Symlink { name, .. } => name,
        }
    }
}

fn field_str(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).into_owned()
}

fn field_octal(b: &[u8]) -> io::Result<u64> {
    let s = field_str(b);
    u64::from_str_radix(s.trim(), 8).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("a bad number field {s:?}"),
        )
    })
}

/// Whether some ancestor of `p` below `root` is not a plain directory.
fn crosses_link(root: &Path, p: &Path) -> bool {
    let mut cur = PathBuf::from(root);
    let rel = p.strip_prefix(root).unwrap_or(p);
    let n = rel.components().count();
    for (i, c) in rel.components().enumerate() {
        if i + 1 == n {
            break;
        }
        cur.push(c);
        match fs::symlink_metadata(&cur) {
            Ok(m) if !m.is_dir() => return true,
            _ => {}
        }
    }
    false
}

/// Extracts the archive `r` into `dest` (which must exist), returning its entries in order.
pub fn extract(mut r: impl Read, dest: &Path) -> io::Result<Vec<Entry>> {
    let bad = |s: String| io::Error::new(io::ErrorKind::InvalidData, s);
    let mut out = Vec::new();
    let mut pax_path: Option<String> = None;
    let mut pax_link: Option<String> = None;
    loop {
        let mut h = [0u8; BLOCK];
        r.read_exact(&mut h)?;
        if h.iter().all(|&b| b == 0) {
            return Ok(out);
        }
        let stored = field_octal(&h[148..156])? as u32;
        let mut copy = h;
        copy[148..156].copy_from_slice(b"        ");
        if copy.iter().map(|&b| b as u32).sum::<u32>() != stored {
            return Err(bad("a header checksum mismatch".into()));
        }
        let size = field_octal(&h[124..136])?;
        let padded = size.div_ceil(BLOCK as u64) * BLOCK as u64;
        match h[156] {
            b'x' => {
                if size > 1 << 20 {
                    return Err(bad("a pax header too long".into()));
                }
                let mut body = vec![0u8; padded as usize];
                r.read_exact(&mut body)?;
                body.truncate(size as usize);
                let mut rest = &body[..];
                while !rest.is_empty() {
                    let sp = rest
                        .iter()
                        .position(|&c| c == b' ')
                        .ok_or_else(|| bad("a bad pax record".into()))?;
                    let len: usize = std::str::from_utf8(&rest[..sp])
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .filter(|&l| l > sp + 1 && l <= rest.len())
                        .ok_or_else(|| bad("a bad pax record length".into()))?;
                    let rec = &rest[sp + 1..len - 1];
                    let eq = rec
                        .iter()
                        .position(|&c| c == b'=')
                        .ok_or_else(|| bad("a bad pax record".into()))?;
                    let v = String::from_utf8_lossy(&rec[eq + 1..]).into_owned();
                    match &rec[..eq] {
                        b"path" => pax_path = Some(v),
                        b"linkpath" => pax_link = Some(v),
                        _ => {}
                    }
                    rest = &rest[len..];
                }
            }
            kind @ (b'0' | b'\0' | b'2') => {
                let name = pax_path.take().unwrap_or_else(|| field_str(&h[..100]));
                let link = pax_link.take().unwrap_or_else(|| field_str(&h[157..257]));
                check_name(&name)?;
                let p = dest.join(&name);
                if let Some(parent) = p.parent() {
                    if crosses_link(dest, &p) {
                        return Err(bad(format!("{name} would be written through a link")));
                    }
                    fs::create_dir_all(parent)?;
                }
                if fs::symlink_metadata(&p).is_ok() {
                    return Err(bad(format!("{name} twice in the archive")));
                }
                if kind == b'2' {
                    if size != 0 {
                        return Err(bad(format!("a link {name} with data")));
                    }
                    std::os::unix::fs::symlink(&link, &p)?;
                    out.push(Entry::Symlink { name, target: link });
                    continue;
                }
                let mode = field_octal(&h[100..108])? as u32;
                let mut f = fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&p)?;
                let mut hasher = Sha256::new();
                let mut left = size;
                let mut buf = vec![0u8; 1 << 20];
                while left > 0 {
                    let n = (left as usize).min(buf.len());
                    r.read_exact(&mut buf[..n])?;
                    hasher.update(&buf[..n]);
                    f.write_all(&buf[..n])?;
                    left -= n as u64;
                }
                let exec = mode & 0o111 != 0;
                f.set_permissions(fs::Permissions::from_mode(if exec { 0o755 } else { 0o644 }))?;
                f.sync_all()?;
                let mut skip = vec![0u8; (padded - size) as usize];
                r.read_exact(&mut skip)?;
                out.push(Entry::File {
                    name,
                    sha256: hex::encode(hasher.finalize()),
                    exec,
                });
            }
            k => return Err(bad(format!("an entry of type {:?}", k as char))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opening_a_missing_file_names_its_path() {
        let d = tempfile::tempdir().unwrap();
        let missing = d.path().join("missing.txt");
        let mut writer = Writer::new(Vec::new());
        let err = writer.file("input", &missing).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert!(err.to_string().contains(missing.to_str().unwrap()));
    }

    #[test]
    fn ustar_numeric_boundaries() {
        let max_size = (1 << 33) - 1;
        let max_mode = (1 << 21) - 1;
        let mut w = Writer::new(Vec::new());
        w.head("f", max_size, max_mode, b'0', "").unwrap();
        assert_eq!(&w.w[124..136], b"77777777777\0");
        assert_eq!(&w.w[100..108], b"7777777\0");

        let name = "f".repeat(110);
        for (size, mode, field) in [
            (max_size + 1, max_mode, "size 8589934592"),
            (u64::MAX, max_mode, "size 18446744073709551615"),
            (0, max_mode + 1, "mode 2097152"),
        ] {
            let mut w = Writer::new(Vec::new());
            let e = w.head(&name, size, mode, b'0', "").unwrap_err();
            assert_eq!(e.kind(), io::ErrorKind::InvalidInput);
            assert!(e.to_string().contains(&name), "{e}");
            assert!(e.to_string().contains(field), "{e}");
            assert!(w.w.is_empty(), "even a pax prelude must not be sent");
        }
    }

    #[test]
    fn round_trip_with_long_names_and_system_tar() {
        let d = tempfile::tempdir().unwrap();
        let src = d.path().join("src");
        fs::write(&src, b"hello").unwrap();
        fs::set_permissions(&src, fs::Permissions::from_mode(0o755)).unwrap();
        let long = format!("tree/{}/f.txt", "d".repeat(150));
        let mut w = Writer::new(Vec::new());
        w.file("bin/x", &src).unwrap();
        w.bytes(&long, &vec![7u8; 1000], 0o644).unwrap();
        w.symlink("tree/link", &"../t".repeat(40)).unwrap();
        let ar = w.finish().unwrap();
        assert_eq!(ar.len() % BLOCK, 0);
        let out = d.path().join("out");
        fs::create_dir(&out).unwrap();
        let e = extract(&ar[..], &out).unwrap();
        assert_eq!(
            e[0],
            Entry::File {
                name: "bin/x".into(),
                sha256: crate::util::sha256_hex(b"hello"),
                exec: true
            }
        );
        assert_eq!(e[1].name(), long);
        assert_eq!(fs::read(out.join(&long)).unwrap(), vec![7u8; 1000]);
        assert_eq!(
            fs::read_link(out.join("tree/link")).unwrap(),
            PathBuf::from("../t".repeat(40))
        );
        // the system tar reads it too
        let sys = d.path().join("sys");
        fs::create_dir(&sys).unwrap();
        let ar_path = d.path().join("a.tar");
        fs::write(&ar_path, &ar).unwrap();
        let st = std::process::Command::new("tar")
            .arg("-xf")
            .arg(&ar_path)
            .arg("-C")
            .arg(&sys)
            .status()
            .unwrap();
        assert!(st.success());
        assert_eq!(fs::read(sys.join(&long)).unwrap(), vec![7u8; 1000]);
    }

    #[test]
    fn unsafe_entries_are_refused() {
        let mut w = Writer::new(Vec::new());
        assert!(w.bytes("../x", b"", 0o644).is_err());
        assert!(w.bytes("/x", b"", 0o644).is_err());
        assert!(w.bytes("a/./b", b"", 0o644).is_ok());
        w.symlink("l", "/etc").unwrap();
        w.bytes("l/passwd", b"x", 0o644).unwrap();
        let ar = w.finish().unwrap();
        let d = tempfile::tempdir().unwrap();
        let err = extract(&ar[..], d.path()).unwrap_err();
        assert!(err.to_string().contains("through a link"), "{err}");
        let mut w = Writer::new(Vec::new());
        w.bytes("a", b"1", 0o644).unwrap();
        w.bytes("a", b"2", 0o644).unwrap();
        let ar = w.finish().unwrap();
        let d = tempfile::tempdir().unwrap();
        assert!(
            extract(&ar[..], d.path())
                .unwrap_err()
                .to_string()
                .contains("twice")
        );
        // a corrupt header
        let mut w = Writer::new(Vec::new());
        w.bytes("a", b"1", 0o644).unwrap();
        let mut ar = w.finish().unwrap();
        ar[0] = b'b';
        let d = tempfile::tempdir().unwrap();
        assert!(
            extract(&ar[..], d.path())
                .unwrap_err()
                .to_string()
                .contains("checksum")
        );
        // a truncated archive
        let mut w = Writer::new(Vec::new());
        w.bytes("a", &[1u8; 2000], 0o644).unwrap();
        let ar = w.finish().unwrap();
        let d = tempfile::tempdir().unwrap();
        assert!(extract(&ar[..1024], d.path()).is_err());
    }
}
