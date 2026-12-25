//! The audit of a test executable before it may run on another host (a hand-written Mach-O reader):
//! - a thin arm64 Mach-O (`MH_MAGIC_64`, `CPU_TYPE_ARM64`);
//! - every loaded dylib under `/usr/lib/` or `/System/Library/`, and no `LC_RPATH`;
//! - no occurrence of the workspace path in any section's bytes (string literals are not NUL-terminated, so this
//!   matches the prefix wherever it occurs, not C strings), except leo-paths' compile-time source root
//!   (`<workspace>/crates/leo-paths/../..`), which the staged run overrides with `LEO_SOURCE_ROOT`. Zero-fill
//!   sections have no bytes, and `__LINKEDIT` (symbol table, debug map) has no sections.
//!
//! Any finding keeps the executable on this host, with the finding as the reason.

use std::path::{Path, PathBuf};

const MH_MAGIC_64: u32 = 0xfeed_facf;
const FAT_MAGIC: u32 = 0xcafe_babe;
const FAT_MAGIC_64: u32 = 0xcafe_babf;
const CPU_TYPE_ARM64: u32 = 0x0100_000c;
const LC_SEGMENT_64: u32 = 0x19;
const LC_LOAD_DYLIB: u32 = 0xc;
const LC_LOAD_WEAK_DYLIB: u32 = 0x8000_0018;
const LC_REEXPORT_DYLIB: u32 = 0x8000_001f;
const LC_LAZY_LOAD_DYLIB: u32 = 0x20;
const LC_LOAD_UPWARD_DYLIB: u32 = 0x8000_0023;
const LC_RPATH: u32 = 0x8000_001c;
const SECTION_TYPE: u32 = 0xff;
const ZEROFILL: [u32; 3] = [0x1, 0xc, 0x12];

/// The one workspace-path occurrence allowed: leo-paths' compile-time source root.
pub fn allowed_literal(ws: &Path) -> String {
    format!("{}/crates/leo-paths/../..", ws.display())
}

fn u32_at(b: &[u8], off: usize) -> Option<u32> {
    b.get(off..off.checked_add(4)?)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
}

fn u64_at(b: &[u8], off: usize) -> Option<u64> {
    b.get(off..off.checked_add(8)?)
        .map(|s| u64::from_le_bytes(s.try_into().unwrap()))
}

fn cstr_at(b: &[u8], off: usize) -> Option<String> {
    let s = b.get(off..)?;
    let end = s.iter().position(|&c| c == 0)?;
    Some(String::from_utf8_lossy(&s[..end]).into_owned())
}

fn name16(b: &[u8], off: usize) -> Option<String> {
    let s = b.get(off..off + 16)?;
    let end = s.iter().position(|&c| c == 0).unwrap_or(16);
    Some(String::from_utf8_lossy(&s[..end]).into_owned())
}

/// Findings for the executable `bytes`, whose workspace may appear as any of `roots` (the path as given and its
/// canonical form). Empty: it may run elsewhere.
pub fn audit(bytes: &[u8], roots: &[PathBuf]) -> Vec<String> {
    match audit_inner(bytes, roots) {
        Ok(v) => v,
        Err(e) => vec![format!("not a readable Mach-O: {e}")],
    }
}

fn audit_inner(b: &[u8], roots: &[PathBuf]) -> Result<Vec<String>, String> {
    let bad = |what: &str| what.to_string();
    let magic = u32_at(b, 0).ok_or_else(|| bad("too short"))?;
    if magic.swap_bytes() == FAT_MAGIC || magic.swap_bytes() == FAT_MAGIC_64 || magic == FAT_MAGIC {
        return Ok(vec!["a universal binary, not a thin arm64 Mach-O".into()]);
    }
    if magic != MH_MAGIC_64 {
        return Ok(vec![format!("not a 64-bit Mach-O (magic {magic:#x})")]);
    }
    let mut findings = Vec::new();
    let cpu = u32_at(b, 4).ok_or_else(|| bad("short header"))?;
    if cpu != CPU_TYPE_ARM64 {
        findings.push(format!("not arm64 (cputype {cpu:#x})"));
    }
    let ncmds = u32_at(b, 16).ok_or_else(|| bad("short header"))? as usize;
    let mut off = 32usize;
    let mut sections: Vec<(String, String, usize, usize)> = Vec::new();
    for _ in 0..ncmds {
        let cmd = u32_at(b, off).ok_or_else(|| bad("a load command past the end"))?;
        let size = u32_at(b, off + 4).ok_or_else(|| bad("a load command past the end"))? as usize;
        if size < 8 || off.checked_add(size).is_none_or(|e| e > b.len()) {
            return Err(format!("a load command of size {size} at {off}"));
        }
        match cmd {
            LC_SEGMENT_64 => {
                let nsects = u32_at(b, off + 64).ok_or_else(|| bad("a short segment"))? as usize;
                if 72 + nsects * 80 > size {
                    return Err("a segment's sections past its command".into());
                }
                for s in 0..nsects {
                    let so = off + 72 + s * 80;
                    let sect = name16(b, so).ok_or_else(|| bad("a short section"))?;
                    let seg = name16(b, so + 16).ok_or_else(|| bad("a short section"))?;
                    let ssize = u64_at(b, so + 40).ok_or_else(|| bad("a short section"))? as usize;
                    let soff = u32_at(b, so + 48).ok_or_else(|| bad("a short section"))? as usize;
                    let flags = u32_at(b, so + 64).ok_or_else(|| bad("a short section"))?;
                    if ZEROFILL.contains(&(flags & SECTION_TYPE)) || ssize == 0 {
                        continue;
                    }
                    if soff.checked_add(ssize).is_none_or(|e| e > b.len()) {
                        return Err(format!("section {seg},{sect} past the end of the file"));
                    }
                    sections.push((seg, sect, soff, ssize));
                }
            }
            LC_LOAD_DYLIB | LC_LOAD_WEAK_DYLIB | LC_REEXPORT_DYLIB | LC_LAZY_LOAD_DYLIB
            | LC_LOAD_UPWARD_DYLIB => {
                let at = u32_at(b, off + 8).ok_or_else(|| bad("a short dylib command"))? as usize;
                let name =
                    cstr_at(&b[..off + size], off + at).ok_or_else(|| bad("a dylib name"))?;
                if !(name.starts_with("/usr/lib/") || name.starts_with("/System/Library/")) {
                    findings.push(format!(
                        "loads {name}, outside /usr/lib and /System/Library"
                    ));
                }
            }
            LC_RPATH => {
                let at = u32_at(b, off + 8).ok_or_else(|| bad("a short rpath command"))? as usize;
                let p = cstr_at(&b[..off + size], off + at).ok_or_else(|| bad("an rpath"))?;
                findings.push(format!("has the run path {p}"));
            }
            _ => {}
        }
        off += size;
    }
    for root in roots {
        let needle = root.to_string_lossy();
        let allowed = allowed_literal(root);
        for (seg, sect, soff, ssize) in &sections {
            let data = &b[*soff..*soff + *ssize];
            let mut from = 0;
            while let Some(i) = find(&data[from..], needle.as_bytes()) {
                let at = from + i;
                if !data[at..].starts_with(allowed.as_bytes()) {
                    let end = data[at..]
                        .iter()
                        .position(|&c| !(0x20..0x7f).contains(&c))
                        .map_or(data.len(), |e| at + e)
                        .min(at + 160);
                    findings.push(format!(
                        "{seg},{sect} holds the workspace path: {}",
                        String::from_utf8_lossy(&data[at..end])
                    ));
                }
                from = at + 1;
            }
        }
    }
    findings.dedup();
    Ok(findings)
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

/// [`audit`] of the file at `p`.
pub fn audit_file(p: &Path, roots: &[PathBuf]) -> Vec<String> {
    match std::fs::read(p) {
        Ok(b) => audit(&b, roots),
        Err(e) => vec![format!("cannot read {}: {e}", p.display())],
    }
}

/// The forms the workspace path may take in binaries: as given and canonical (deduplicated).
pub fn roots(ws: &Path) -> Vec<PathBuf> {
    let mut v = vec![ws.to_path_buf()];
    if let Ok(c) = ws.canonicalize()
        && c != ws
    {
        v.push(c);
    }
    v
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A minimal thin Mach-O: one segment with one section holding `data`, and the dylibs and rpaths given.
    pub(crate) fn macho(
        cpu: u32,
        data: &[u8],
        dylibs: &[&str],
        rpaths: &[&str],
        zerofill: bool,
    ) -> Vec<u8> {
        let mut cmds: Vec<Vec<u8>> = Vec::new();
        let str_cmd = |cmd: u32, s: &str| {
            let mut c = Vec::new();
            let len = (12 + s.len() + 1).div_ceil(8) * 8;
            c.extend(cmd.to_le_bytes());
            c.extend((len as u32).to_le_bytes());
            c.extend(12u32.to_le_bytes());
            c.extend(s.as_bytes());
            c.resize(len, 0);
            c
        };
        for d in dylibs {
            cmds.push(str_cmd(LC_LOAD_DYLIB, d));
        }
        for r in rpaths {
            cmds.push(str_cmd(LC_RPATH, r));
        }
        let seg_size = 72 + 80;
        let head = 32 + seg_size + cmds.iter().map(Vec::len).sum::<usize>();
        let mut seg = Vec::new();
        seg.extend(LC_SEGMENT_64.to_le_bytes());
        seg.extend((seg_size as u32).to_le_bytes());
        let mut n = [0u8; 16];
        n[..6].copy_from_slice(b"__TEXT");
        seg.extend(n);
        seg.resize(64, 0);
        seg.extend(1u32.to_le_bytes());
        seg.extend(0u32.to_le_bytes());
        let mut s = [0u8; 16];
        s[..7].copy_from_slice(b"__const");
        seg.extend(s);
        seg.extend(n);
        seg.extend(0u64.to_le_bytes());
        seg.extend((data.len() as u64).to_le_bytes());
        seg.extend((head as u32).to_le_bytes());
        seg.extend([0u8; 12]);
        seg.extend((if zerofill { 1u32 } else { 0 }).to_le_bytes());
        seg.resize(seg_size, 0);
        let mut b = Vec::new();
        b.extend(MH_MAGIC_64.to_le_bytes());
        b.extend(cpu.to_le_bytes());
        b.extend(0u32.to_le_bytes());
        b.extend(2u32.to_le_bytes());
        b.extend(((1 + cmds.len()) as u32).to_le_bytes());
        b.extend(((head - 32) as u32).to_le_bytes());
        b.extend([0u8; 8]);
        b.extend(seg);
        for c in cmds {
            b.extend(c);
        }
        assert_eq!(b.len(), head);
        b.extend(data);
        b
    }

    const SYS: &[&str] = &[
        "/usr/lib/libSystem.B.dylib",
        "/System/Library/Frameworks/Metal.framework/Metal",
    ];

    #[test]
    fn a_clean_binary_and_the_allowed_source_root() {
        let ws = PathBuf::from("/w/leo");
        let data = b"xx/w/leo/crates/leo-paths/../..yy";
        assert_eq!(
            audit(
                &macho(CPU_TYPE_ARM64, data, SYS, &[], false),
                std::slice::from_ref(&ws)
            ),
            Vec::<String>::new()
        );
        assert_eq!(allowed_literal(&ws), "/w/leo/crates/leo-paths/../..");
    }

    #[test]
    fn workspace_paths_dylibs_rpaths_and_arch_are_findings() {
        let ws = PathBuf::from("/w/leo");
        let f = audit(
            &macho(
                CPU_TYPE_ARM64,
                b"read /w/leo/tests/refs.lock now",
                SYS,
                &[],
                false,
            ),
            std::slice::from_ref(&ws),
        );
        assert_eq!(
            f,
            ["__TEXT,__const holds the workspace path: /w/leo/tests/refs.lock now"]
        );
        // a compiled-source name is no exception
        let f = audit(
            &macho(CPU_TYPE_ARM64, b"/w/leo/cpp/x.cpp\0", SYS, &[], false),
            std::slice::from_ref(&ws),
        );
        assert_eq!(f.len(), 1);
        // an allowed occurrence next to a bad one still finds the bad one
        let f = audit(
            &macho(
                CPU_TYPE_ARM64,
                b"/w/leo/crates/leo-paths/../../w/leo/x",
                SYS,
                &[],
                false,
            ),
            std::slice::from_ref(&ws),
        );
        assert_eq!(f.len(), 1, "{f:?}");
        let f = audit(
            &macho(
                CPU_TYPE_ARM64,
                b"",
                &["/opt/homebrew/lib/libz.dylib"],
                &["@loader_path"],
                false,
            ),
            std::slice::from_ref(&ws),
        );
        assert_eq!(f.len(), 2, "{f:?}");
        let f = audit(
            &macho(0x0100_0007, b"", SYS, &[], false),
            std::slice::from_ref(&ws),
        );
        assert_eq!(f, ["not arm64 (cputype 0x1000007)"]);
        // a zero-fill section has no bytes in the file
        let f = audit(
            &macho(CPU_TYPE_ARM64, b"/w/leo/x", SYS, &[], true),
            std::slice::from_ref(&ws),
        );
        assert!(f.is_empty(), "{f:?}");
    }

    #[test]
    fn malformed_and_foreign_files() {
        let ws = [PathBuf::from("/w")];
        assert!(audit(b"#!/bin/sh\n", &ws)[0].starts_with("not a 64-bit Mach-O"));
        assert!(audit(&[0xca, 0xfe, 0xba, 0xbe, 0, 0, 0, 2], &ws)[0].contains("universal"));
        let mut b = macho(CPU_TYPE_ARM64, b"abc", SYS, &[], false);
        b.truncate(40);
        assert!(audit(&b, &ws)[0].starts_with("not a readable Mach-O"));
        assert!(audit(&[], &ws)[0].contains("too short"));
    }

    #[test]
    fn this_test_executable_is_a_clean_arm64_binary() {
        let me = std::env::current_exe().unwrap();
        // the test executable itself, against a workspace path it cannot contain
        // (built at run time: a literal of it would be in the binary)
        let absent: String = "sw-kcehc-oel/tnetsixenon/".chars().rev().collect();
        let f = audit_file(&me, &[PathBuf::from(absent)]);
        assert!(f.is_empty(), "{f:?}");
        // against its real workspace: at most leo-paths' allowed source root
        let roots = roots(&leo_paths::source_root().canonicalize().unwrap());
        let f = audit_file(&me, &roots);
        assert!(f.is_empty(), "{f:?}");
    }
}
