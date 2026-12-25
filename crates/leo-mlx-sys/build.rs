//! Builds MLX 0.33.0 from its pinned source as static libraries (libmlx.a, libjaccl.a) with the mlx-metal wheel's
//! options and links them; embeds MLX's mlx.metallib in every executable that links leo-mlx-sys (cpp/metallib.S,
//! loaded from memory by mlx-patches/0001-embedded-metallib.patch). Other patches add opt-in trace and stage hooks,
//! retain the prefill router's FP32 matmul dispatch, bound JACCL stalls and lower the size from which JACCL takes both
//! links. It also compiles the C++ shim, the RDMA transport (cpp/tp) and oMLX's native quant_matmul kernels
//! (cpp/omlx/quant_matmul) against that MLX, links librdma, and builds TpAllSum's tpc_kernels.metallib and oMLX's
//! omlx_quant_matmul_kernels.metallib into OUT_DIR (src/tp.rs and src/omlx_qmm.rs embed them). It flattens MLX's NAX
//! tile and FP4/FP8 headers into OUT_DIR/mlx_nax.h for the JIT kernels of kernels/leo/moe_nax (src/lib.rs,
//! MLX_NAX_HEADER).
//!
//! The MLX build is cached, shared by every worktree and both cargo profiles, in
//! `${XDG_CACHE_HOME:-~/.cache}/leo/mlx/0.33.0-<key>`; the key covers the source and dependency sha256s, the
//! patches, the CMake arguments and the SDK, Metal and clang versions. Downloads are cached by sha256 in
//! `…/leo/downloads/`; offline, put the files there under the names the error gives.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use sha2::{Digest, Sha256};

const MLX_VERSION: &str = "0.33.0";

/// A pinned download: the cached file name, its URL and sha256.
struct Pinned {
    file: &'static str,
    url: &'static str,
    sha256: &'static str,
}

/// The GitHub archive of tag v0.33.0 (commit e3bfb83227c593f289824ee011d1e13e1f44ceb7); PyPI has no sdist.
const MLX_SOURCE: Pinned = Pinned {
    file: "mlx-v0.33.0.tar.gz",
    url: "https://github.com/ml-explore/mlx/archive/refs/tags/v0.33.0.tar.gz",
    sha256: "b554c53c568487047f1bb69b00b06921d11678aec0a8b8069981293760ad9498",
};

/// MLX's FetchContent dependencies (its CMakeLists.txt and mlx/io/CMakeLists.txt), by FetchContent name.
const DEPS: [(&str, Pinned); 4] = [
    (
        "METAL_CPP",
        Pinned {
            file: "metal-cpp_26.zip",
            url: "https://developer.apple.com/metal/cpp/files/metal-cpp_26.zip",
            sha256: "4df3c078b9aadcb516212e9cb03004cbc5ce9a3e9c068fa3144d021db585a3a4",
        },
    ),
    (
        "JSON",
        Pinned {
            file: "json-3.11.3.tar.xz",
            url: "https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz",
            sha256: "d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d",
        },
    ),
    (
        "FMT",
        Pinned {
            file: "fmt-12.1.0.tar.gz",
            url: "https://github.com/fmtlib/fmt/archive/refs/tags/12.1.0.tar.gz",
            sha256: "ea7de4299689e12b6dddd392f9896f08fb0777ac7168897a244a6d6085043fea",
        },
    ),
    (
        "GGUFLIB",
        Pinned {
            file: "gguf-tools-8fa6eb65236618e28fd7710a0fba565f7faa1848.tar.gz",
            url: "https://github.com/antirez/gguf-tools/archive/8fa6eb65236618e28fd7710a0fba565f7faa1848.tar.gz",
            sha256: "9e30bc1eb82cc2231150d39ce37dcdd6f844d6994fba18da83fc537a487ba86f",
        },
    ),
];

/// The macOS 27 mlx-metal 0.33.0 wheel's configuration (release.yml, setup and build-wheel actions, setup.py),
/// static instead of shared. Python, tests, examples, benchmarks and ccache are off; the generator does not change
/// the build.
const CMAKE_ARGS: [&str; 11] = [
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBUILD_SHARED_LIBS=OFF",
    "-DCMAKE_OSX_DEPLOYMENT_TARGET=27.0",
    "-DMLX_BUILD_METAL=ON",
    "-DMLX_VERSION=0.33.0",
    "-DMLX_BUILD_PYTHON_BINDINGS=OFF",
    "-DMLX_BUILD_TESTS=OFF",
    "-DMLX_BUILD_EXAMPLES=OFF",
    "-DMLX_BUILD_BENCHMARKS=OFF",
    "-DMLX_USE_CCACHE=OFF",
    "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
];

const PATCHES: [&str; 6] = [
    "mlx-patches/0001-embedded-metallib.patch",
    "mlx-patches/0002-trace-hooks.patch",
    "mlx-patches/0003-fp32-matmul.patch",
    "mlx-patches/0004-jaccl-progress-timeout.patch",
    "mlx-patches/0005-stage-hook.patch",
    "mlx-patches/0006-jaccl-two-wire-logits.patch",
];

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR is not set"));
    let mlx = mlx_build();
    // Copies (clones on APFS) in OUT_DIR: links keep working when the cache is purged.
    for f in ["libmlx.a", "libjaccl.a", "mlx.metallib"] {
        fs::copy(mlx.join("lib").join(f), out.join(f))
            .unwrap_or_else(|e| panic!("copy {f} from {}: {e}", mlx.display()));
    }
    embed_metallib(&out);

    let bridges = [
        "src/shim.rs",
        "src/ops_ext.rs",
        "src/stage.rs",
        "src/tp.rs",
        "src/omlx_qmm.rs",
        "src/pipelines.rs",
    ];
    // cpp/tp/engram.cpp is compiled inside cpp/tp.cc (cpp/tp/PROVENANCE.md).
    let sources = [
        "cpp/shim.cc",
        "cpp/ops_ext.cc",
        "cpp/pipelines.cc",
        "cpp/stage.cc",
        "cpp/tp.cc",
        "cpp/tp/all_sum.cpp",
        "cpp/tp/compute_pass.cpp",
        "cpp/tp/gpu_capture.cpp",
        "cpp/tp/rdma_common.cpp",
        "cpp/tp/signpost.cpp",
        "cpp/tp/timeline.cpp",
        "cpp/tp/transport.cpp",
        "cpp/tp/window_kernel.cpp",
        "cpp/omlx_qmm.cc",
        "cpp/omlx/quant_matmul/gather_qmm.cpp",
        "cpp/omlx/quant_matmul/grouped_expert.cpp",
        // Separate archive member: only the jaccl_stall integration test references it.
        "tests/jaccl_stall.cpp",
    ];
    cxx_build::bridges(bridges)
        .files(sources)
        // gather_qmm.cpp's "omlx/binary_dir.h"
        .include("cpp/omlx/quant_matmul/include")
        // System includes: MLX's own headers trip -Wdeprecated-copy (bf16.h) and are not ours to fix.
        .flag("-isystem")
        .flag(mlx.join("include").to_str().unwrap())
        .flag("-isystem")
        .flag(mlx.join("include/metal_cpp").to_str().unwrap())
        // cpp/tp has unused parameters (binding signatures).
        .flag("-Wno-unused-parameter")
        .std("c++20")
        // MLX is a release build: NDEBUG changes the layout of MLX classes (allocator, metal device).
        .define("NDEBUG", None)
        .define("ACCELERATE_NEW_LAPACK", None)
        .define("_METAL_", None)
        .compile("leo_mlx_shim");

    println!("cargo::rustc-link-search=native={}", out.display());
    println!("cargo::rustc-link-lib=static=mlx");
    println!("cargo::rustc-link-lib=static=jaccl");
    // libmlx's own link dependencies (MLXTargets.cmake; IOKit is private to it).
    for f in ["Metal", "Foundation", "QuartzCore", "Accelerate", "IOKit"] {
        println!("cargo::rustc-link-lib=framework={f}");
    }
    // ibverbs for Apple RDMA over Thunderbolt (the macOS SDK's librdma.tbd).
    println!("cargo::rustc-link-lib=dylib=rdma");
    // metal-cpp's inline calls in MLX's encoder (all_sum.cpp, window_kernel.cpp).
    println!("cargo::rustc-link-lib=dylib=objc");
    for f in bridges.iter().chain(&sources).chain(&PATCHES) {
        println!("cargo::rerun-if-changed={f}");
    }
    for h in [
        "cpp/shim.h",
        "cpp/ops_ext.h",
        "cpp/pipelines.h",
        "cpp/stage.h",
        "cpp/tp.h",
        "cpp/omlx_qmm.h",
        "cpp/metallib.S",
        "cpp/tp",
        "cpp/omlx",
    ] {
        println!("cargo::rerun-if-changed={h}");
    }
    println!("cargo::rerun-if-env-changed=HOME");
    println!("cargo::rerun-if-env-changed=XDG_CACHE_HOME");

    // MLX's mlx_build_metallib, release, deployment target 27.0
    metallib(&mlx, "cpp/tp", "tpc", "tpc_kernels", "27.0");
    // oMLX's setup.py: mlx.extension's MetalLibrary at its default deployment target 15.0 (gather_qmm.metal is the
    // one source of its omlx_quant_matmul_kernels the prefill uses)
    metallib(
        &mlx,
        "cpp/omlx/quant_matmul",
        "gather_qmm",
        "omlx_quant_matmul_kernels",
        "15.0",
    );
    flatten_mlx_headers(&mlx);
}

/// `${XDG_CACHE_HOME:-~/.cache}/leo` (an XDG variable counts only when set, non-empty and absolute).
fn cache_root() -> PathBuf {
    match std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from) {
        Some(p) if p.is_absolute() => p.join("leo"),
        _ => PathBuf::from(std::env::var("HOME").expect("HOME is not set")).join(".cache/leo"),
    }
}

fn sha256_file(path: &Path) -> String {
    use std::io::Read;
    let mut f = fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f
            .read(&mut buf)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    hex::encode(h.finalize())
}

/// The cached download of `p`, fetched and sha256-checked when missing.
fn download(p: &Pinned) -> PathBuf {
    let dir = cache_root().join("downloads");
    fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let path = dir.join(p.file);
    if path.is_file() {
        let sha = sha256_file(&path);
        assert!(
            sha == p.sha256,
            "{} has sha256 {sha}, not the pinned {}: remove it and rebuild",
            path.display(),
            p.sha256
        );
        return path;
    }
    let tmp = dir.join(format!("{}.tmp.{}", p.file, std::process::id()));
    let status = Command::new("curl")
        .args(["-fsSL", "--retry", "3", "-o"])
        .arg(&tmp)
        .arg(p.url)
        .status();
    if !matches!(status, Ok(s) if s.success()) {
        let _ = fs::remove_file(&tmp);
        panic!(
            "download of {} failed ({status:?}); offline, put the file (sha256 {}) at {}",
            p.url,
            p.sha256,
            path.display()
        );
    }
    let sha = sha256_file(&tmp);
    if sha != p.sha256 {
        let _ = fs::remove_file(&tmp);
        panic!("{} has sha256 {sha}, not the pinned {}", p.url, p.sha256);
    }
    fs::rename(&tmp, &path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    path
}

/// The first line of a tool's output (`--version`s print install paths on later lines).
fn first_line(c: &mut Command) -> String {
    let o = c.output().unwrap_or_else(|e| panic!("{c:?}: {e}"));
    assert!(o.status.success(), "{c:?}: {}", o.status);
    let s = String::from_utf8_lossy(if o.stdout.is_empty() {
        &o.stderr
    } else {
        &o.stdout
    })
    .to_string();
    s.lines().next().unwrap_or_default().trim().to_string()
}

fn xcrun_find(tool: &str) -> String {
    first_line(Command::new("xcrun").args(["-f", tool]))
}

/// The installed static MLX (`include/`, `lib/{libmlx.a,libjaccl.a,mlx.metallib}`), built into the cache when
/// its entry is missing.
fn mlx_build() -> PathBuf {
    let clang = xcrun_find("clang");
    let clangxx = xcrun_find("clang++");
    let mut key = Sha256::new();
    let mut add = |s: &str| {
        key.update(s.as_bytes());
        key.update(b"\n");
    };
    add(MLX_VERSION);
    add(MLX_SOURCE.sha256);
    for (name, d) in &DEPS {
        add(name);
        add(d.sha256);
    }
    for p in PATCHES {
        add(p);
        add(&String::from_utf8_lossy(
            &fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}")),
        ));
    }
    for a in CMAKE_ARGS {
        add(a);
    }
    add(&first_line(
        Command::new("xcrun").args(["--show-sdk-version"]),
    ));
    add(&first_line(Command::new("xcrun").args([
        "-sdk",
        "macosx",
        "metal",
        "--version",
    ])));
    add(&first_line(Command::new(&clangxx).arg("--version")));
    add(&first_line(Command::new("cmake").arg("--version")));
    let key = hex::encode(key.finalize());
    let root = cache_root().join("mlx");
    fs::create_dir_all(&root).unwrap_or_else(|e| panic!("{}: {e}", root.display()));
    let entry = root.join(format!("{MLX_VERSION}-{}", &key[..16]));
    // Concurrent builds (several worktrees) share the entry: one builds, the others wait.
    let lock = fs::File::create(root.join(format!("{MLX_VERSION}-{}.lock", &key[..16])))
        .expect("create the MLX build lock");
    lock.lock().expect("lock the MLX build");
    if !entry.join("lib/libmlx.a").is_file() {
        build_into(&entry, &clang, &clangxx);
    }
    entry
}

fn build_into(entry: &Path, clang: &str, clangxx: &str) {
    // `<entry>.tmp`, per key like the lock (with_extension would cut the version's ".0-<key>").
    let mut tmp = entry.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    if tmp.exists() {
        fs::remove_dir_all(&tmp).unwrap_or_else(|e| panic!("{}: {e}", tmp.display()));
    }
    let src = tmp.join("src");
    let build = tmp.join("build");
    let prefix = tmp.join("prefix");
    fs::create_dir_all(&build).unwrap_or_else(|e| panic!("{}: {e}", build.display()));
    let log_path = tmp.join("build.log");
    let log = fs::File::create(&log_path).expect("create build.log");
    let run_logged = |c: &mut Command| {
        let status = c
            .stdout(log.try_clone().unwrap())
            .stderr(log.try_clone().unwrap())
            .stdin(Stdio::null())
            .status()
            .unwrap_or_else(|e| panic!("{c:?}: {e}"));
        assert!(
            status.success(),
            "{c:?}: {status}; see {}",
            log_path.display()
        );
    };

    let mlx_src = extract(&download(&MLX_SOURCE), &src.join("mlx"));
    for p in PATCHES {
        let patch = fs::canonicalize(p).unwrap_or_else(|e| panic!("{p}: {e}"));
        run_logged(
            Command::new("patch")
                .args(["-p1", "-F0", "--forward", "-i"])
                .arg(&patch)
                .current_dir(&mlx_src),
        );
    }
    let mut cmake = Command::new("cmake");
    cmake
        .arg(&mlx_src)
        .args(["-G", "Unix Makefiles"])
        .arg(format!("-DCMAKE_C_COMPILER={clang}"))
        .arg(format!("-DCMAKE_CXX_COMPILER={clangxx}"))
        .arg(format!("-DCMAKE_INSTALL_PREFIX={}", prefix.display()))
        .args(CMAKE_ARGS)
        .current_dir(&build);
    for (name, d) in &DEPS {
        let dir = extract(&download(d), &src.join(name.to_lowercase()));
        cmake.arg(format!(
            "-DFETCHCONTENT_SOURCE_DIR_{name}={}",
            dir.display()
        ));
    }
    // Nothing from the cargo environment reaches the MLX build: the compilers are set above and the flags are
    // MLX's own.
    for v in [
        "CC",
        "CXX",
        "CFLAGS",
        "CXXFLAGS",
        "CPPFLAGS",
        "LDFLAGS",
        "MACOSX_DEPLOYMENT_TARGET",
        "SDKROOT",
        "MAKEFLAGS",
        "MFLAGS",
        "CMAKE_GENERATOR",
        "CMAKE_BUILD_PARALLEL_LEVEL",
    ] {
        cmake.env_remove(v);
    }
    let jobs = std::env::var("NUM_JOBS").unwrap_or_else(|_| "6".into());
    let started = std::time::Instant::now();
    run_logged(&mut cmake);
    let mut b = Command::new("cmake");
    b.args(["--build", ".", "--target", "install", "-j", &jobs])
        .current_dir(&build);
    for v in ["MAKEFLAGS", "MFLAGS", "CMAKE_BUILD_PARALLEL_LEVEL"] {
        b.env_remove(v);
    }
    run_logged(&mut b);
    println!(
        "cargo::warning=built MLX {MLX_VERSION} into {} in {:.0} s",
        entry.display(),
        started.elapsed().as_secs_f64()
    );
    // Keep only the install and its log.
    fs::rename(&log_path, prefix.join("build.log")).expect("keep build.log");
    fs::rename(&prefix, entry).unwrap_or_else(|e| panic!("{}: {e}", entry.display()));
    fs::remove_dir_all(&tmp).unwrap_or_else(|e| panic!("{}: {e}", tmp.display()));
}

/// Extracts an archive (tar.gz, tar.xz or zip; bsdtar reads all three) into `dir` and returns its one top-level
/// directory.
fn extract(archive: &Path, dir: &Path) -> PathBuf {
    fs::create_dir_all(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    run(Command::new("tar")
        .arg("-xf")
        .arg(archive)
        .arg("-C")
        .arg(dir));
    let tops: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| !p.file_name().unwrap().to_string_lossy().starts_with('.'))
        .collect();
    assert!(
        tops.len() == 1 && tops[0].is_dir(),
        "{} does not hold one top-level directory: {tops:?}",
        archive.display()
    );
    tops.into_iter().next().unwrap()
}

/// Assembles cpp/metallib.S around OUT_DIR/mlx.metallib into OUT_DIR/libleo_mlx_metallib.a, links it and sets
/// LEO_MLX_METALLIB_SHA256 for src/lib.rs.
fn embed_metallib(out: &Path) {
    let metallib = out.join("mlx.metallib");
    let obj = out.join("metallib.o");
    run(Command::new("xcrun")
        .args(["clang", "-c", "cpp/metallib.S", "-o"])
        .arg(&obj)
        .arg(format!("-DLEO_MLX_METALLIB=\"{}\"", metallib.display())));
    let lib = out.join("libleo_mlx_metallib.a");
    let _ = fs::remove_file(&lib);
    run(Command::new("xcrun")
        .args(["ar", "crs"])
        .arg(&lib)
        .arg(&obj));
    println!("cargo::rustc-link-lib=static=leo_mlx_metallib");
    println!(
        "cargo::rustc-env=LEO_MLX_METALLIB_SHA256={}",
        sha256_file(&metallib)
    );
}

/// Writes OUT_DIR/mlx_nax.h: MLX's steel/gemm/nax.h, fp4.h and fp8.h with their quoted `mlx/` includes inlined
/// once and `#pragma once` dropped, as oMLX's m5_gather_qmm_nax._read_mlx_headers flattens them for
/// `mx.fast.metal_kernel`. utils.h and what it includes are skipped: the JIT preamble already has them.
fn flatten_mlx_headers(mlx: &Path) {
    let root = mlx.join("include");
    let k = "mlx/backend/metal/kernels";
    let mut seen: std::collections::HashSet<PathBuf> = [
        "utils.h",
        "bf16.h",
        "bf16_math.h",
        "complex.h",
        "defines.h",
        "logging.h",
    ]
    .iter()
    .map(|h| root.join(format!("{k}/{h}")))
    .collect();
    fn expand(root: &Path, rel: &str, seen: &mut std::collections::HashSet<PathBuf>) -> String {
        let path = root.join(rel);
        if !seen.insert(path.clone()) {
            return String::new();
        }
        println!("cargo::rerun-if-changed={}", path.display());
        let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let mut out = Vec::new();
        for line in text.lines() {
            let s = line.trim();
            if let Some(inc) = s
                .strip_prefix("#include \"")
                .and_then(|r| r.strip_suffix('"'))
                .filter(|r| r.starts_with("mlx/"))
            {
                out.push(expand(root, inc, seen));
            } else if s != "#pragma once" {
                out.push(line.to_string());
            }
        }
        out.join("\n")
    }
    let text: Vec<String> = ["steel/gemm/nax.h", "fp4.h", "fp8.h"]
        .iter()
        .map(|h| expand(&root, &format!("{k}/{h}"), &mut seen))
        .collect();
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR is not set"));
    fs::write(out.join("mlx_nax.h"), text.join("\n")).expect("write mlx_nax.h");
}

/// Builds `dir`/`source`.metal into `lib`.metallib in OUT_DIR with the commands and flags of MLX's
/// mlx_build_metallib (release) at deployment target `target`.
fn metallib(mlx: &Path, dir: &str, source: &str, lib: &str, target: &str) {
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR is not set"));
    let air = out.join(format!("{source}.air"));
    let built = out.join(format!("{lib}.metallib"));
    let inc = |p: &Path| format!("-I{}", p.display());
    let min = format!("-mmacosx-version-min={target}");
    run(Command::new("xcrun")
        .args(["-sdk", "macosx", "metal"])
        .arg(inc(Path::new(dir)))
        .arg(inc(&mlx.join("include")))
        .arg(inc(&mlx.join("include/metal_cpp")))
        .args([
            "-Wall",
            "-Wextra",
            "-fno-fast-math",
            "-Wno-c++17-extensions",
            "-Wno-c++20-extensions",
            "-Wmetal-addr-spaces",
        ])
        .arg(&min)
        .arg("-c")
        .arg(format!("{dir}/{source}.metal"))
        .arg("-o")
        .arg(&air));
    run(Command::new("xcrun")
        .args(["-sdk", "macosx", "metal"])
        .arg(&min)
        .arg(&air)
        .arg("-o")
        .arg(&built));
}

fn run(c: &mut Command) {
    let status = c.status().unwrap_or_else(|e| panic!("{c:?}: {e}"));
    assert!(status.success(), "{c:?}: {status}");
}
