//! The test manifest, from cargo itself: which test executables the stage runs (`cargo test --no-run
//! --message-format=json`: the artifacts with `profile.test` and an `executable`), how cargo runs each (the
//! capture records [`capture`] writes as cargo's runner during `cargo test -- --list`: argv, cwd and the whole
//! environment), and which tests each holds (`--list --format terse`, and again with `--ignored`), plus each
//! library's doctests (`cargo test --doc -p P -- --list --format terse`). The set of executables cargo ran must equal
//! the artifacts': a missing or duplicate executable is an error.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The environment variable that names the directory [`capture`] writes its records to.
pub const CAPTURE_ENV: &str = "LEO_CHECK_CAPTURE";

/// One test executable cargo builds for the stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Artifact {
    pub package: String,
    /// The target's first kind (`lib`, `test`, `bin`, ...).
    pub kind: String,
    pub target: String,
    pub executable: PathBuf,
}

impl Artifact {
    /// `package/kind/target`: the binary key everything else names it by.
    pub fn key(&self) -> String {
        format!("{}/{}/{}", self.package, self.kind, self.target)
    }
}

/// The package name of a cargo package id: `path+file:///…/dir#name@1.0` or `…/dir#1.0` (the name is then the
/// last path segment), or the older `name 1.0 (path+file://…)`.
pub fn package_name(id: &str) -> Option<String> {
    if let Some((url, frag)) = id.rsplit_once('#') {
        if let Some((name, _)) = frag.split_once('@') {
            return Some(name.to_string()).filter(|n| !n.is_empty());
        }
        let path = url.split_once("://").map_or(url, |(_, p)| p);
        return path
            .trim_end_matches('/')
            .rsplit('/')
            .next()
            .filter(|n| !n.is_empty())
            .map(String::from);
    }
    id.split_once(' ').map(|(n, _)| n.to_string())
}

/// The test executables in cargo's `--message-format=json` output (other lines and messages are skipped).
pub fn parse_artifacts(json_lines: &str) -> Result<Vec<Artifact>, String> {
    let mut v = Vec::new();
    for line in json_lines.lines().filter(|l| l.starts_with('{')) {
        let m: serde_json::Value =
            serde_json::from_str(line).map_err(|e| format!("cargo's JSON output: {e}: {line}"))?;
        if m["reason"] != "compiler-artifact" || m["profile"]["test"] != true {
            continue;
        }
        let Some(exe) = m["executable"].as_str() else {
            continue;
        };
        let id = m["package_id"].as_str().unwrap_or_default();
        let package =
            package_name(id).ok_or_else(|| format!("a package id without a name: {id:?}"))?;
        let kind = m["target"]["kind"][0]
            .as_str()
            .ok_or_else(|| format!("an artifact without a target kind: {line}"))?;
        let target = m["target"]["name"]
            .as_str()
            .ok_or_else(|| format!("an artifact without a target name: {line}"))?;
        v.push(Artifact {
            package,
            kind: kind.into(),
            target: target.into(),
            executable: PathBuf::from(exe),
        });
    }
    let mut keys = BTreeSet::new();
    for a in &v {
        if !keys.insert(a.key()) {
            return Err(format!("cargo lists the test executable {} twice", a.key()));
        }
    }
    Ok(v)
}

/// Paths in the workspace that Cargo may have used to build the test executables.
pub(crate) struct BuildScope {
    pub dirs: BTreeSet<PathBuf>,
    pub whole: bool,
}

impl BuildScope {
    fn add(&mut self, path: &Path) {
        match path.canonicalize() {
            Ok(p) => {
                // Keep the name of a symlink input too, not just its current referent.
                if let Some((parent, name)) = path.parent().zip(path.file_name())
                    && let Ok(parent) = parent.canonicalize()
                {
                    self.dirs.insert(parent.join(name));
                }
                self.dirs.insert(p);
            }
            Err(_) => self.whole = true,
        }
    }

    pub fn includes(&self, canonical_ws: &Path, rel: &str) -> bool {
        self.whole
            || matches!(rel, "Cargo.toml" | "Cargo.lock")
            || Path::new(rel).starts_with(".cargo")
            || rel
                .split('/')
                .next()
                .is_some_and(|p| p.starts_with("rust-toolchain"))
            || self
                .dirs
                .iter()
                .any(|dir| canonical_ws.join(rel).starts_with(dir))
    }
}

// A path package id names its directory as a file URL (possibly escaped), not a manifest file.
fn package_dir(id: &str) -> Option<PathBuf> {
    let url = id.strip_prefix("path+file://").or_else(|| {
        id.strip_suffix(')')?
            .split_once(" (path+file://")
            .map(|(_, url)| url)
    })?;
    let path = url.split('#').next()?.as_bytes();
    let mut bytes = Vec::with_capacity(path.len());
    let mut i = 0;
    while i < path.len() {
        if path[i] == b'%' {
            let [value] = hex::decode(path.get(i + 1..i + 3)?).ok()?.try_into().ok()?;
            bytes.push(value);
            i += 3;
        } else {
            bytes.push(path[i]);
            i += 1;
        }
    }
    use std::os::unix::ffi::OsStringExt;
    let path = PathBuf::from(std::ffi::OsString::from_vec(bytes));
    path.is_absolute().then_some(path)
}

/// Includes normal dependency artifacts, not just tests. Build-script output adds inputs outside package dirs,
/// such as the kernels; an unreadable output or unresolvable path is conservatively the whole tracked tree.
pub(crate) fn parse_build_scope(json_lines: &str) -> BuildScope {
    let mut scope = BuildScope {
        dirs: BTreeSet::new(),
        whole: false,
    };
    let mut packages = BTreeSet::new();
    for line in json_lines.lines().filter(|l| l.starts_with('{')) {
        let Ok(m) = serde_json::from_str::<serde_json::Value>(line) else {
            scope.whole = true;
            break;
        };
        let id = m["package_id"].as_str().unwrap_or_default();
        if !id.contains("path+file://") {
            continue;
        }
        let Some(dir) = package_dir(id) else {
            scope.whole = true;
            break;
        };
        if m["reason"] == "compiler-artifact" && packages.insert(dir.clone()) {
            scope.add(&dir);
        }
        if m["reason"] == "build-script-executed" {
            let output = m["out_dir"]
                .as_str()
                .and_then(|p| Path::new(p).parent())
                .and_then(|p| std::fs::read_to_string(p.join("output")).ok());
            let Some(output) = output else {
                scope.whole = true;
                break;
            };
            for path in output.lines().filter_map(|l| {
                l.strip_prefix("cargo:rerun-if-changed=")
                    .or_else(|| l.strip_prefix("cargo::rerun-if-changed="))
            }) {
                scope.add(&dir.join(path));
            }
        }
    }
    scope
}
/// The test names of a `--list --format terse` output (`NAME: test` lines). Any other non-empty line is an error.
pub fn parse_terse(text: &str) -> Result<Vec<String>, String> {
    let mut v = Vec::new();
    for line in text.lines().filter(|l| !l.is_empty()) {
        let name = line
            .strip_suffix(": test")
            .ok_or_else(|| format!("an unexpected line in a test list: {line:?}"))?;
        v.push(name.to_string());
    }
    Ok(v)
}

/// [`parse_terse`] of rustdoc's list of a library's doctests, which ends with a line of its own on the merged
/// doctests (`all doctests ran in ...`).
pub fn parse_terse_doc(text: &str) -> Result<Vec<String>, String> {
    let kept: Vec<&str> = text
        .lines()
        .filter(|l| !l.starts_with("all doctests ran in "))
        .collect();
    parse_terse(&kept.join("\n"))
}

/// What [`capture`] records for one executable cargo ran.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Capture {
    pub exe: PathBuf,
    /// The arguments cargo gave it (without the executable).
    pub args: Vec<String>,
    pub cwd: PathBuf,
    pub env: BTreeMap<String, String>,
    pub tests: Vec<String>,
    pub ignored: Vec<String>,
}

/// One test of the manifest.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Test {
    pub name: String,
    pub ignored: bool,
}

/// A test executable of the manifest, with how cargo runs it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Binary {
    pub key: String,
    pub package: String,
    pub exe: PathBuf,
    pub cwd: PathBuf,
    pub env: BTreeMap<String, String>,
    pub tests: Vec<Test>,
}

/// One library's doctests (run on the build host only: they need rustdoc).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocSet {
    pub package: String,
    pub tests: Vec<Test>,
}

impl DocSet {
    pub fn key(&self) -> String {
        doc_key(&self.package)
    }
}

/// The binary key of a package's doctests.
pub fn doc_key(package: &str) -> String {
    format!("{package}/doc")
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub binaries: Vec<Binary>,
    pub doctests: Vec<DocSet>,
}

/// The tests of a full list and its `--ignored` list: every ignored one must be in the full list, no name twice.
pub fn tests_of(all: &[String], ignored: &[String], what: &str) -> Result<Vec<Test>, String> {
    let mut seen = BTreeSet::new();
    for n in all {
        if !seen.insert(n.as_str()) {
            return Err(format!("{what}: the test {n} is listed twice"));
        }
    }
    let ig: BTreeSet<&str> = ignored.iter().map(String::as_str).collect();
    if ig.len() != ignored.len() {
        return Err(format!("{what}: an ignored test is listed twice"));
    }
    if let Some(n) = ig.iter().find(|n| !seen.contains(*n)) {
        return Err(format!(
            "{what}: the ignored test {n} is not in the full list"
        ));
    }
    Ok(all
        .iter()
        .map(|n| Test {
            name: n.clone(),
            ignored: ig.contains(n.as_str()),
        })
        .collect())
}

impl Manifest {
    /// The manifest of `artifacts`, each matched to exactly one capture record by its executable path.
    pub fn build(
        artifacts: &[Artifact],
        captures: &[Capture],
        doctests: Vec<DocSet>,
    ) -> Result<Manifest, String> {
        let mut by_exe: BTreeMap<&Path, &Capture> = BTreeMap::new();
        for c in captures {
            if by_exe.insert(c.exe.as_path(), c).is_some() {
                return Err(format!(
                    "cargo ran the test executable {} twice",
                    c.exe.display()
                ));
            }
        }
        let mut binaries = Vec::new();
        for a in artifacts {
            let c = by_exe.remove(a.executable.as_path()).ok_or_else(|| {
                format!(
                    "cargo did not run the test executable {} ({})",
                    a.key(),
                    a.executable.display()
                )
            })?;
            binaries.push(Binary {
                key: a.key(),
                package: a.package.clone(),
                exe: a.executable.clone(),
                cwd: c.cwd.clone(),
                env: c.env.clone(),
                tests: tests_of(&c.tests, &c.ignored, &a.key())?,
            });
        }
        if let Some(exe) = by_exe.keys().next() {
            return Err(format!(
                "cargo ran {}, which its build did not list",
                exe.display()
            ));
        }
        binaries.sort_by(|a, b| a.key.cmp(&b.key));
        let mut doctests = doctests;
        doctests.retain(|d| !d.tests.is_empty());
        doctests.sort_by(|a, b| a.package.cmp(&b.package));
        Ok(Manifest { binaries, doctests })
    }

    /// Restrict the manifest to exactly the marked libtest cases. They must all
    /// have been listed as ignored, but now each is expected to run.
    pub fn select_long(
        mut self,
        selection: &BTreeMap<String, Vec<String>>,
    ) -> Result<Self, String> {
        self.doctests.clear();
        self.binaries.retain(|b| selection.contains_key(&b.key));
        for (key, names) in selection {
            let mut matches = self.binaries.iter_mut().filter(|b| b.key == *key);
            let b = matches
                .next()
                .ok_or_else(|| format!("{key}: selected executable not found"))?;
            if matches.next().is_some() {
                return Err(format!("{key}: selected executable is ambiguous"));
            }
            let want: BTreeSet<&str> = names.iter().map(String::as_str).collect();
            if want.len() != names.len() || want.is_empty() {
                return Err(format!("{key}: duplicate or empty check-long selection"));
            }
            for n in &want {
                if !b.tests.iter().any(|t| t.name == *n && t.ignored) {
                    return Err(format!("{key}: {n} was not listed as an ignored test"));
                }
            }
            b.tests.retain(|t| want.contains(t.name.as_str()));
            for t in &mut b.tests {
                t.ignored = false;
            }
        }
        Ok(self)
    }

    /// (tests, ignored, doctests) counts.
    pub fn counts(&self) -> (usize, usize, usize) {
        let all = self
            .binaries
            .iter()
            .flat_map(|b| &b.tests)
            .chain(self.doctests.iter().flat_map(|d| &d.tests));
        let (mut n, mut ig) = (0, 0);
        for t in all {
            n += 1;
            ig += t.ignored as usize;
        }
        let docs = self.doctests.iter().map(|d| d.tests.len()).sum();
        (n, ig, docs)
    }

    pub fn binary(&self, key: &str) -> Option<&Binary> {
        self.binaries.iter().find(|b| b.key == key)
    }
}

/// `leo-check capture`, cargo's runner during the listing: records how cargo runs `exe` (its arguments, cwd and
/// environment, without [`CAPTURE_ENV`]) and the executable's test lists into `<$LEO_CHECK_CAPTURE>/<n>.json`.
/// Exit 0 when the record is written, else 1 (cargo then stops and the manifest fails).
pub fn capture(argv: &[String]) -> i32 {
    match capture_inner(argv) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("leo-check capture: {e}");
            1
        }
    }
}

fn capture_inner(argv: &[String]) -> Result<(), String> {
    let (exe, args) = argv.split_first().ok_or("capture: no executable")?;
    let dir = std::env::var_os(CAPTURE_ENV).ok_or(format!("capture: {CAPTURE_ENV} is not set"))?;
    let exe = PathBuf::from(exe);
    let list = |ignored: bool| -> Result<Vec<String>, String> {
        let mut c = std::process::Command::new(&exe);
        c.args(["--list", "--format", "terse"]);
        if ignored {
            c.arg("--ignored");
        }
        let o = c
            .env_remove(CAPTURE_ENV)
            .output()
            .map_err(|e| format!("{}: {e}", exe.display()))?;
        if !o.status.success() {
            return Err(format!(
                "{} --list exited {:?}: {}",
                exe.display(),
                o.status.code(),
                String::from_utf8_lossy(&o.stderr)
            ));
        }
        parse_terse(&String::from_utf8_lossy(&o.stdout))
            .map_err(|e| format!("{}: {e}", exe.display()))
    };
    let mut env: BTreeMap<String, String> = std::env::vars().collect();
    env.remove(CAPTURE_ENV);
    let rec = Capture {
        exe: exe.clone(),
        args: args.to_vec(),
        cwd: std::env::current_dir().map_err(|e| e.to_string())?,
        env,
        tests: list(false)?,
        ignored: list(true)?,
    };
    let name = crate::util::sha256_hex(exe.as_os_str().as_encoded_bytes());
    let path = Path::new(&dir).join(format!("{name}.json"));
    if path.exists() {
        return Err(format!("{} was run twice", exe.display()));
    }
    leo_paths::host::write_atomic_synced(
        &path,
        &serde_json::to_vec(&rec).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())
}

/// Every capture record in `dir`.
pub fn read_captures(dir: &Path) -> Result<Vec<Capture>, String> {
    let mut v = Vec::new();
    let rd = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for e in rd {
        let p = e.map_err(|e| e.to_string())?.path();
        if p.extension().is_some_and(|x| x == "json") {
            let b = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            v.push(serde_json::from_slice(&b).map_err(|e| format!("{}: {e}", p.display()))?);
        }
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ARTIFACTS: &str = r#"{"reason":"compiler-artifact","package_id":"path+file:///w/crates/leo-model#0.1.0","target":{"kind":["lib"],"name":"leo_model"},"profile":{"test":true},"executable":"/w/target/debug/deps/leo_model-1"}
{"reason":"compiler-artifact","package_id":"path+file:///w/crates/leo-model#0.1.0","target":{"kind":["lib"],"name":"leo_model"},"profile":{"test":false},"executable":null}
{"reason":"compiler-artifact","package_id":"path+file:///w/crates/rank#leo-rank@0.1.0","target":{"kind":["test"],"name":"prefix"},"profile":{"test":true},"executable":"/w/target/debug/deps/prefix-2"}
{"reason":"compiler-artifact","package_id":"path+file:///w/crates/rank#leo-rank@0.1.0","target":{"kind":["example"],"name":"x"},"profile":{"test":false},"executable":"/w/target/debug/examples/x"}
{"reason":"build-finished","success":true}
not json
"#;

    #[test]
    fn package_ids_and_artifacts() {
        assert_eq!(
            package_name("path+file:///a/b/leo-x#0.1.0").unwrap(),
            "leo-x"
        );
        assert_eq!(
            package_name("path+file:///a/b/dir#leo-y@0.1.0").unwrap(),
            "leo-y"
        );
        assert_eq!(package_name("serde 1.0.0 (registry+x)").unwrap(), "serde");
        let a = parse_artifacts(ARTIFACTS).unwrap();
        let keys: Vec<_> = a.iter().map(Artifact::key).collect();
        assert_eq!(keys, ["leo-model/lib/leo_model", "leo-rank/test/prefix"]);
        let twice = format!("{}{}", ARTIFACTS.lines().next().unwrap(), "\n").repeat(2);
        assert!(parse_artifacts(&twice).unwrap_err().contains("twice"));
    }

    #[test]
    fn build_scope_follows_path_packages_and_build_script_inputs() {
        let d = tempfile::tempdir().unwrap();
        let ws = d.path().canonicalize().unwrap();
        let pkg = ws.join("crates/with space");
        let kernels = ws.join("kernels");
        let out = ws.join("target/build/dependency/out");
        for dir in [&pkg, &kernels, &out] {
            std::fs::create_dir_all(dir).unwrap();
        }
        std::fs::write(kernels.join("one.metal"), "").unwrap();
        std::fs::write(kernels.join("two.metal"), "").unwrap();
        std::fs::write(out.parent().unwrap().join("output"),
            "cargo:rerun-if-changed=../../kernels/one.metal\ncargo::rerun-if-changed=../../kernels/two.metal\n").unwrap();
        let id = format!(
            "path+file://{}#dep@1.0.0",
            pkg.display().to_string().replace(' ', "%20")
        );
        let stream = format!(
            "{}\n{}",
            serde_json::json!({
                "reason": "compiler-artifact", "package_id": id, "profile": {"test": false},
            }),
            serde_json::json!({
                "reason": "build-script-executed", "package_id": id, "out_dir": out,
            })
        );
        let scope = parse_build_scope(&stream);
        assert!(!scope.whole);
        for rel in [
            "crates/with space/a.rs",
            "kernels/one.metal",
            "kernels/two.metal",
            "Cargo.toml",
            "Cargo.lock",
            ".cargo/config.toml",
            "rust-toolchain.toml",
        ] {
            assert!(scope.includes(&ws, rel), "{rel}");
        }
        assert!(!scope.includes(&ws, "crates/other/a.rs"));
        std::fs::remove_file(out.parent().unwrap().join("output")).unwrap();
        assert!(parse_build_scope(&stream).whole);
    }

    #[test]
    fn terse_lists() {
        let t = parse_terse("a::b: test\nsrc/lib.rs - f (line 3): test\n\n").unwrap();
        assert_eq!(t, ["a::b", "src/lib.rs - f (line 3)"]);
        assert!(parse_terse("a: bench\n").is_err());
        assert!(parse_terse("2 tests, 0 benchmarks\n").is_err());
        let doc = "src/lib.rs - add (line 2): test\nall doctests ran in 0.12s; merged doctests compilation took 0.12s\n";
        assert_eq!(parse_terse_doc(doc).unwrap(), ["src/lib.rs - add (line 2)"]);
        assert!(parse_terse(doc).is_err());
        let tests = tests_of(&["a".into(), "b".into()], &["b".into()], "x").unwrap();
        assert_eq!(
            tests[1],
            Test {
                name: "b".into(),
                ignored: true
            }
        );
        assert!(tests_of(&["a".into(), "a".into()], &[], "x").is_err());
        assert!(tests_of(&["a".into()], &["c".into()], "x").is_err());
    }

    fn cap(exe: &str, tests: &[&str]) -> Capture {
        Capture {
            exe: exe.into(),
            args: vec!["--list".into()],
            cwd: "/w/crates/x".into(),
            env: BTreeMap::from([("CARGO_MANIFEST_DIR".into(), "/w/crates/x".into())]),
            tests: tests.iter().map(|s| s.to_string()).collect(),
            ignored: vec![],
        }
    }

    #[test]
    fn the_executed_set_must_equal_the_built_set() {
        let a = parse_artifacts(ARTIFACTS).unwrap();
        let c1 = cap("/w/target/debug/deps/leo_model-1", &["m::a", "m::b"]);
        let c2 = cap("/w/target/debug/deps/prefix-2", &["p"]);
        let docs = vec![
            DocSet {
                package: "leo-model".into(),
                tests: vec![Test {
                    name: "src/lib.rs - f (line 1)".into(),
                    ignored: false,
                }],
            },
            DocSet {
                package: "leo-rank".into(),
                tests: vec![],
            },
        ];
        let m = Manifest::build(&a, &[c2.clone(), c1.clone()], docs).unwrap();
        assert_eq!(m.binaries[0].key, "leo-model/lib/leo_model");
        assert_eq!(m.counts(), (4, 0, 1));
        assert_eq!(m.doctests.len(), 1);
        assert!(
            Manifest::build(&a, std::slice::from_ref(&c1), vec![])
                .unwrap_err()
                .contains("did not run")
        );
        assert!(
            Manifest::build(&a, &[c1.clone(), c1.clone(), c2.clone()], vec![])
                .unwrap_err()
                .contains("twice")
        );
        let extra = cap("/w/other", &[]);
        assert!(
            Manifest::build(&a, &[c1, c2, extra], vec![])
                .unwrap_err()
                .contains("did not list")
        );
    }

    #[test]
    fn long_selection_is_exact_and_requires_the_ignored_list() {
        let a = parse_artifacts(ARTIFACTS).unwrap();
        let mut c1 = cap(
            "/w/target/debug/deps/leo_model-1",
            &["m::long", "m::longer", "m::quick"],
        );
        c1.ignored = vec!["m::long".into(), "m::longer".into()];
        let c2 = cap("/w/target/debug/deps/prefix-2", &["p"]);
        let m = Manifest::build(&a, &[c1, c2], vec![]).unwrap();
        let key = "leo-model/lib/leo_model";
        let select = |k: &str, names: &[&str]| {
            m.clone().select_long(&BTreeMap::from([(
                k.into(),
                names.iter().map(|s| s.to_string()).collect(),
            )]))
        };
        let picked = select(key, &["m::long"]).unwrap();
        assert_eq!(picked.counts(), (1, 0, 0));
        assert_eq!(picked.binaries[0].tests[0].name, "m::long");
        assert!(
            select(key, &["m::quick"])
                .unwrap_err()
                .contains("not listed as an ignored test")
        );
        assert!(select(key, &["m::lon"]).is_err());
        assert!(select(key, &["m::long", "m::long"]).is_err());
        assert!(select("wrong/test/target", &["m::long"]).is_err());
    }
}
