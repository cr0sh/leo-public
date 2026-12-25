//! The one-Mac launcher harness of `tests/launch.rs` and `tests/lease_serve*.rs`: a temp `HOME` with no XDG variables
//! (so the config `~/.config/leo/leo.toml`, the state dir `~/.local/state/leo` with the run dirs, launch.json, the
//! sync record and the default locks are all inside it), and fake `ssh`/`ifconfig`/`sysctl` in
//! `PATH`. Rank 1 is 127.0.0.1 (lo0: local), rank 0 is 192.0.2.1 (TEST-NET: remote, reached through the fake ssh,
//! which runs the command here). The installed applets are relative symlinks to a fake multicall `leo`
//! (fake rank, real leoctl); [`Env::write_record`] records its path and the config (both hosts
//! share the record unless `FAKE_REMOTE_HOME`).
//! The fake ssh's forward (`-N -L 127.0.0.1:P:...`) only sleeps, unless `FAKE_RANK0_SOCK` is set: then it is a
//! perl forwarder from TCP port P to that Unix socket (one fork per connection), like `ssh -L` to rank 0's HTTP
//! server. With `FAKE_REMOTE_HOME`, the remote command runs in that home with `PATH` = its `rbin` and `bin`, the fake
//! tools and the system dirs (not `$t/bin`).
//! Like ssh, the fake forwards neither the client's lease environment (`LEO_LEASE`, `LEO_LEASE_OFFER`, the lock
//! markers) nor its descriptors above the standard streams. With `FAKE_SSH_PIDS` it records each session's pid there
//! (`<dir>/<pid>`, holding the remote command). A `lease-exec` or `lease-hold` session runs through a relay
//! (`relay.pl`): the remote command is the relay's child, its standard input a pipe the relay feeds, so the client's
//! death is the end of the remote command's input, as with ssh without a pty. The fake multicall `leo` passes
//! `lease-anchor`, `lease-exec`, `lease-hold` and `lease-segment` to the real one, and so does its `leoctl` alias; its
//! `leo-shmd` alias runs the real `leo-shmd` only with `FAKE_REAL_SHMD` set (the scoped hold's manifests). Its rank
//! modes `verify` and `verify-hold` print `leoctl lease verify --json` for their host (then exit 0, or run on).

#![allow(dead_code)]

use std::fs;
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output};
use std::sync::OnceLock;
use std::thread::sleep;
use std::time::{Duration, Instant};

/// The `leo` executable of this build.
pub const LEO: &str = env!("CARGO_BIN_EXE_leo");

/// `<dir of leo>/leo-aliases/<name>`: a symlink to `leo` named like an applet (`leoctl`, `leo-rank`, `leo-shmd`),
/// so a process started through it dispatches as that tool. Created once per process, atomically (rename), so
/// parallel test processes share it.
pub fn alias(name: &str) -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    let dir = DIR.get_or_init(|| {
        let dir = PathBuf::from(format!("{LEO}-aliases"));
        fs::create_dir_all(&dir).unwrap();
        for n in ["leoctl", "leo-rank", "leo-shmd"] {
            let tmp = dir.join(format!(".{n}.{}", std::process::id()));
            let _ = fs::remove_file(&tmp);
            std::os::unix::fs::symlink(LEO, &tmp).unwrap();
            fs::rename(&tmp, dir.join(n)).unwrap();
        }
        dir
    });
    Box::leak(dir.join(name).into_boxed_path())
}

/// [`alias`]`("leoctl")` as a string.
pub fn leoctl() -> &'static str {
    alias("leoctl").to_str().unwrap()
}

pub const FAKE_SSH: &str = r#"#!/bin/bash
# fake ssh: skip the options, drop the host, run the command here in $HOME (FAKE_REMOTE_HOME: another home)
fwd=0
spec=
while [ $# -gt 0 ]; do
  case "$1" in
    -N) fwd=1; shift;;
    -L) spec="$2"; shift 2;;
    -o|-l|-p|-e|-R) shift 2;;
    -*) shift;;
    *) break;;
  esac
done
shift
if [ "$fwd" = 1 ]; then
  if [ -n "$FAKE_RANK0_SOCK" ]; then exec perl "$(dirname "$0")/fwd.pl" "$spec" "$FAKE_RANK0_SOCK"; fi
  exec sleep 100000
fi
if [ -n "$FAKE_REMOTE_HOME" ]; then
  export HOME="$FAKE_REMOTE_HOME"
  export PATH="$FAKE_REMOTE_HOME/rbin:$FAKE_REMOTE_HOME/space bin:$FAKE_REMOTE_HOME/bin:$(dirname "$0"):/usr/bin:/bin:/usr/sbin:/sbin"
  mkdir -p "$HOME"
fi
# ssh does not forward the client's environment
unset LEO_CONFIG LEO_LEASE LEO_LEASE_OFFER LEO_TIMED_LOCK LEO_GPU_LOCK
# nor its descriptors: only the standard streams cross
for fd in $(cd /dev/fd && ls); do
  if [ "$fd" -gt 2 ] 2>/dev/null; then eval "exec $fd>&-" 2>/dev/null; fi
done
if [ -n "$FAKE_SSH_PIDS" ]; then printf '%s\n' "$*" > "$FAKE_SSH_PIDS/$$"; fi
case "$*" in
  *" lease-exec "*|*" lease-hold "*) cd "$HOME"; exec perl "$(dirname "$0")/relay.pl" "$*";;
esac
cd "$HOME"
exec /bin/bash -c "$*"
"#;

/// The fake forward: `fwd.pl 127.0.0.1:P:127.0.0.1:R SOCK` listens on TCP port P and splices each connection to
/// the Unix socket SOCK (a refused connect is logged on stderr and closes the client's connection).
pub const FAKE_FWD: &str = r#"#!/usr/bin/perl
use strict; use warnings; use IO::Socket::INET; use IO::Socket::UNIX; use IO::Select; use Socket qw(SOCK_STREAM);
my ($spec, $to) = @ARGV;
my (undef, $port) = split /:/, $spec;
$SIG{CHLD} = 'IGNORE';
my $l = IO::Socket::INET->new(LocalAddr => '127.0.0.1', LocalPort => $port, Listen => 64, ReuseAddr => 1)
  or die "fwd: bind $port: $!";
while (1) {
  my $c = $l->accept or next;
  my $pid = fork;
  if (defined $pid && $pid == 0) {
    close $l;
    my $u = IO::Socket::UNIX->new(Peer => $to, Type => SOCK_STREAM)
      or do { warn "fwd: connect $to: $!\n"; exit 0 };
    my $s = IO::Select->new($c, $u);
    while (1) {
      for my $h ($s->can_read) {
        my $n = sysread($h, my $b, 65536);
        exit 0 unless $n;
        my $o = $h == $c ? $u : $c;
        my $off = 0;
        while ($off < $n) { my $w = syswrite($o, $b, $n - $off, $off); exit 0 unless defined $w; $off += $w }
      }
    }
  }
  close $c;
}
"#;

pub const FAKE_IFCONFIG: &str = "#!/bin/bash\n\
printf 'en4: flags=8863<UP,BROADCAST,RUNNING> mtu 1500\\n\\tinet 192.0.2.1 netmask 0xffffff00 broadcast 192.0.2.255\\n'\n";

/// fake sysctl: `iogpu.disable_wired_collector` reads `$FAKE_COLLECTOR` (default 1: the collector is off). With
/// `$FAKE_SYSCTL_MARK` it touches that file, then takes 3 s (a slow launch preflight step).
pub const FAKE_SYSCTL: &str = "#!/bin/bash\n\
[ \"$*\" = \"-n iogpu.disable_wired_collector\" ] || exit 1\n\
if [ -n \"$FAKE_SYSCTL_MARK\" ]; then touch \"$FAKE_SYSCTL_MARK\"; sleep 3; fi\n\
echo \"${FAKE_COLLECTOR:-1}\"\n";

pub const FAKE_RANK: &str = r#"#!/bin/bash
if [ "${0##*/}" = leoctl ]; then exec -a "$0" "$LEO_TEST_EXE" "$@"; fi
if [ "${0##*/}" = leo-shmd ] && [ -n "$FAKE_REAL_SHMD" ]; then exec -a "$0" "$LEO_TEST_EXE" "$@"; fi
case "$1" in lease-anchor|lease-exec|lease-hold|lease-segment) exec "$LEO_TEST_EXE" "$@";; esac
echo "args: $*"
env | grep -E '^(MLX_|JACCL_|LEO_|TZ=)' | sort
case "$1" in
  --help|ok) exit 0;;
  fail3) exit 3;;
  fail6-0) if [ "$MLX_RANK" = 0 ]; then exit 6; fi;;
  verify|verify-hold)
    case "$MLX_RANK" in 0) h=host-a;; *) h=host-b;; esac
    "$(dirname "$0")/leoctl" --json lease verify --host "$h"
    echo "verify exit $?"
    if [ "$1" = verify ]; then exit 0; fi;;
  detach)
    perl -e 'setpgrp(0, 0); $SIG{TERM} = $SIG{HUP} = "IGNORE"; sleep 600' < /dev/null > /dev/null 2>&1 &
    echo $! > "$LEO_RUN_DIR/detached.pid"
    exit 0;;
esac
trap 'kill $! 2>/dev/null; exit 143' TERM INT HUP
sleep 600 &
wait
"#;

/// The fake ssh's relay for a `lease-exec` or `lease-hold` session: `relay.pl CMD` runs `/bin/bash -c CMD` as its child with standard
/// input a pipe it feeds from its own, and exits with the child's status. Killing the relay closes the pipe: the
/// child reads the end of its input, as a remote command does when its ssh client dies.
pub const FAKE_RELAY: &str = r#"#!/usr/bin/perl
use strict; use warnings; use IO::Select; use POSIX qw(:sys_wait_h);
my ($cmd) = @ARGV;
pipe(my $r, my $w) or die "relay: pipe: $!";
my $pid = fork // die "relay: fork: $!";
if ($pid == 0) {
  close $w;
  open(STDIN, '<&', $r) or die "relay: stdin: $!";
  close $r;
  exec '/bin/bash', '-c', $cmd or die "relay: exec: $!";
}
close $r;
$w->autoflush(1);
my $in = IO::Select->new(\*STDIN);
my $open = 1;
while (1) {
  my $done = waitpid($pid, WNOHANG);
  if ($done == $pid) { exit($? & 127 ? 128 + ($? & 127) : $? >> 8) }
  if ($open && $in->can_read(0.05)) {
    my $n = sysread(STDIN, my $b, 4096);
    if (!$n) { close $w; $open = 0; next }
    syswrite($w, $b);
  } elsif (!$open) {
    select(undef, undef, undef, 0.05);
  }
}
"#;

/// The system dirs after the harness's own in every `PATH` it builds: never the ambient `PATH`, whose
/// `~/.cargo/bin` may hold real Leo binaries (sync must find only `$t/bin`'s).
pub const SYS_PATH: &str = "/usr/bin:/bin:/usr/sbin:/sbin";
/// The sync record's keys, in order (`crates/leoctl/src/install.rs`).
pub const KEYS: [&str; 2] = ["leo", "config"];
pub const ALIASES: [&str; 3] = ["leo-rank", "leo-shmd", "leoctl"];

/// The XDG variables a test must not inherit.
pub const XDG: [&str; 4] = [
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "XDG_CACHE_HOME",
];

/// sha256 (hex), size and mtime (Unix seconds) of a file, as sync records it.
pub fn file_stat(p: &Path) -> (String, u64, i64) {
    use sha2::{Digest, Sha256};
    let hash = || {
        let data = fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        hex::encode(Sha256::digest(&data))
    };
    static REAL_BUILD_ID: OnceLock<String> = OnceLock::new();
    let sha = if fs::read_link(p).is_ok_and(|to| to == Path::new(LEO)) {
        REAL_BUILD_ID.get_or_init(hash).clone()
    } else {
        hash()
    };
    let m = fs::metadata(p).unwrap();
    let mtime = m
        .modified()
        .unwrap()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;
    (sha, m.len(), mtime)
}

/// A sync record of `files` (([`KEYS`] order) paths) with `home`'s XDG data and state dirs.
pub fn record(home: &Path, files: &[PathBuf]) -> String {
    let mut s = format!(
        "format: 3\nsynced: 2026-11-30T12:00:00Z\nby: host-b\ndata: {}/.local/share/leo\nstate: {}/.local/state/leo\n",
        home.display(),
        home.display()
    );
    assert_eq!(files.len(), KEYS.len());
    for (k, p) in KEYS.iter().zip(files) {
        let (sha, size, mtime) = file_stat(p);
        s += &format!("file {k} {sha} {size} {mtime} {}\n", p.display());
    }
    s
}

pub fn link_applets(dir: &Path) {
    use std::os::unix::fs::symlink;
    for name in ALIASES {
        symlink("leo", dir.join(name)).unwrap();
    }
}
pub fn write_exe(p: &Path, text: &str) {
    fs::create_dir_all(p.parent().unwrap()).unwrap();
    fs::write(p, text).unwrap();
    fs::set_permissions(p, fs::Permissions::from_mode(0o755)).unwrap();
}

pub fn leo_toml(rank0_addr: &str, http: u16) -> String {
    format!(
        "rdma_dev = \"rdma_en4\"\nlock_host = \"host-b\"\nmodel_dir = \"~/m\"\n\
         [[hosts]]\nname = \"host-a\"\nrank = 0\naddr = \"{rank0_addr}\"\nssh = \"host-a\"\n\
         [[hosts]]\nname = \"host-b\"\nrank = 1\naddr = \"127.0.0.1\"\nssh = \"host-b\"\n\
         [ports]\nhttp = {http}\ncontrol = 1\njaccl = 18082\n\
         [hold]\nserve_ttl_s = 4321\n"
    )
}

pub struct Env {
    _d: tempfile::TempDir,
    pub t: PathBuf,
}

impl Env {
    pub fn new(rank0_addr: &str, http: u16) -> Env {
        Env::new_in(tempfile::tempdir().unwrap(), rank0_addr, http)
    }

    /// [`Env::new`] in a short directory in `/tmp`, so the Unix socket paths of a lease directory under it fit
    /// (103 bytes; `$TMPDIR` may be long).
    pub fn new_short(rank0_addr: &str, http: u16) -> Env {
        let d = tempfile::Builder::new()
            .prefix("lt")
            .tempdir_in("/tmp")
            .unwrap();
        Env::new_in(d, rank0_addr, http)
    }

    fn new_in(d: tempfile::TempDir, rank0_addr: &str, http: u16) -> Env {
        let t = d.path().canonicalize().unwrap();
        write_exe(&t.join("fakebin/ssh"), FAKE_SSH);
        write_exe(&t.join("fakebin/fwd.pl"), FAKE_FWD);
        write_exe(&t.join("fakebin/relay.pl"), FAKE_RELAY);
        write_exe(&t.join("fakebin/ifconfig"), FAKE_IFCONFIG);
        write_exe(&t.join("fakebin/sysctl"), FAKE_SYSCTL);
        write_exe(&t.join("bin/leo"), FAKE_RANK);
        link_applets(&t.join("bin"));
        let e = Env { _d: d, t };
        fs::create_dir_all(e.config_path().parent().unwrap()).unwrap();
        fs::write(e.config_path(), leo_toml(rank0_addr, http)).unwrap();
        e.write_record();
        e
    }

    /// `~/.config/leo/leo.toml`.
    pub fn config_path(&self) -> PathBuf {
        self.t.join(".config/leo/leo.toml")
    }

    /// `~/.local/state/leo`.
    pub fn state(&self) -> PathBuf {
        self.t.join(".local/state/leo")
    }

    /// `~/.local/share/leo`.
    pub fn data(&self) -> PathBuf {
        self.t.join(".local/share/leo")
    }

    /// The installed binary `name` (`$t/bin/<name>`).
    pub fn bin(&self, name: &str) -> PathBuf {
        self.t.join("bin").join(name)
    }

    /// The files the record names ([`KEYS`] order): `$t/bin/*` and the config.
    pub fn files(&self) -> Vec<PathBuf> {
        vec![self.bin("leo"), self.config_path()]
    }

    /// (Re)writes the sync record of this home's files (after a test replaces a binary or edits the config).
    pub fn write_record(&self) {
        self.write_record_in(&self.t);
    }

    /// Writes the same files' record as `home`'s (a `FAKE_REMOTE_HOME`): data and state dirs under `home`.
    pub fn write_record_in(&self, home: &Path) {
        let p = home.join(".local/state/leo/install.txt");
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, record(home, &self.files())).unwrap();
    }

    /// `$t/.local/state/leo/install.txt`.
    pub fn record_text(&self) -> String {
        fs::read_to_string(self.state().join("install.txt")).unwrap()
    }

    pub fn cmd(&self, args: &[&str]) -> Command {
        let path = format!(
            "{}:{}:{}",
            self.t.join("fakebin").display(),
            self.t.join("bin").display(),
            SYS_PATH
        );
        let mut c = Command::new(leoctl());
        c.env("HOME", &self.t)
            .env_remove("LOCK")
            .env_remove("LEO_LEASE")
            .env_remove("LEO_LEASE_OFFER")
            .env("PATH", path)
            .env("LEO_TEST_EXE", LEO)
            .env_remove("FAKE_REMOTE_HOME")
            .env_remove("FAKE_RANK0_SOCK")
            .env_remove("LEO_CONFIG")
            // run by tools/check.sh (which holds the real timed.lock shared) or under acquire: not this test's locks
            .env_remove("LEO_TIMED_LOCK")
            .env_remove("LEO_GPU_LOCK");
        for v in XDG {
            c.env_remove(v);
        }
        c
            // the human lines the tests read on stderr are info level
            .env_remove("RUST_LOG")
            .current_dir(&self.t)
            .args(args);
        c
    }

    pub fn runs(&self) -> Vec<PathBuf> {
        let Ok(rd) = fs::read_dir(self.state().join("runs")) else {
            return Vec::new();
        };
        let mut v: Vec<PathBuf> = rd.map(|e| e.unwrap().path()).collect();
        v.sort();
        v
    }

    pub fn status(&self) -> serde_json::Value {
        let text = fs::read_to_string(self.state().join("launch.json")).unwrap_or_default();
        serde_json::from_str(&text).unwrap_or(serde_json::Value::Null)
    }

    /// Waits up to 20 s for launch.json's phase.
    pub fn wait_phase(&self, phase: &str) {
        let t0 = Instant::now();
        while self.status()["phase"] != phase {
            assert!(t0.elapsed() < Duration::from_secs(20), "{}", self.status());
            sleep(Duration::from_millis(100));
        }
    }

    /// Pids of fake ranks of this home (`$t/bin/leo-rank`).
    pub fn ranks_left(&self) -> String {
        let o = Command::new("pgrep")
            .arg("-lf")
            .arg(format!("{}/bin/[l]eo-rank", self.t.display()))
            .output()
            .unwrap();
        String::from_utf8_lossy(&o.stdout).into_owned()
    }
}

pub fn text(o: &Output) -> String {
    format!(
        "exit {:?}\n--- stdout\n{}--- stderr\n{}",
        o.status.code(),
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

/// The `--json` events of `stdout`: every line must be one schema-1 JSON object with an `event`, and nothing else.
pub fn events_of(stdout: &[u8]) -> Vec<serde_json::Value> {
    let s = String::from_utf8(stdout.to_vec()).unwrap();
    assert!(
        s.is_empty() || s.ends_with('\n'),
        "unterminated stdout: {s:?}"
    );
    s.lines()
        .map(|l| {
            let v: serde_json::Value =
                serde_json::from_str(l).unwrap_or_else(|e| panic!("not JSON ({e}): {l:?}"));
            assert_eq!(v["schema"], 1, "{l}");
            assert!(v["event"].is_string(), "{l}");
            v
        })
        .collect()
}

/// [`events_of`] the output's stdout, and their names.
pub fn events(o: &Output) -> (Vec<serde_json::Value>, Vec<String>) {
    let v = events_of(&o.stdout);
    let names = v
        .iter()
        .map(|e| e["event"].as_str().unwrap().to_string())
        .collect();
    (v, names)
}

pub fn wait_child(c: &mut Child, limit: Duration) -> Option<i32> {
    let t0 = Instant::now();
    loop {
        if let Some(s) = c.try_wait().unwrap() {
            return s.code();
        }
        if t0.elapsed() > limit {
            let _ = c.kill();
            panic!("still running after {limit:?}");
        }
        sleep(Duration::from_millis(100));
    }
}

/// Whether the child ended (by an exit or a signal) within `limit`.
pub fn wait_ended(c: &mut Child, limit: Duration) -> bool {
    let t0 = Instant::now();
    while c.try_wait().unwrap().is_none() {
        if t0.elapsed() > limit {
            return false;
        }
        sleep(Duration::from_millis(100));
    }
    true
}

pub fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}
