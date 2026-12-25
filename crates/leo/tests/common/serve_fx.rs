//! The fixture of the service tests (`tests/lease_serve*.rs`), on top of `lease_fx`: an HF-fill fixture whose
//! ranks are a perl `leo-rank` ([`PERL_RANK`]), a fake `leoctl hold` ([`Sx::fake_hold`]), children with their
//! `--json` events ([`Proc`]), the front's HTTP client, and the records of a service's `events.jsonl`. Included after
//! `common` and `lease_fx` with `#[path = "common/serve_fx.rs"] mod serve_fx;`.

#![allow(dead_code)]

use crate::common::*;
use crate::lease_fx::*;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::{Duration, Instant};

use serde_json::Value;

/// Rank 0 listens on `__SOCK__` and serves HTTP (`GET /v1/models` 200; `POST /v1/completions` streams `max_tokens`
/// events 100 ms apart); SIGUSR1 stops accepting, lets the streams run for `--drain-grace` seconds (then an error
/// event) and touches `__T__/drained-<run>`, which rank 1 waits for. SIGTERM: 143. Each rank verifies its host's
/// lease (`verify exit N` in its log) and exits 3 when it stops verifying. `leoctl` is the real one, except `hold`
/// when `__T__/fakehold` exists.
/// The log's first line is `args: <argv>`. With `__T__/rank.fail` a rank then exits 3 at once (a launch that ends
/// before ready). With `__T__/drain.gate` a stream waits after its first event until the drain starts, and rank 0
/// touches `__T__/drain.acked` when the drain starts and, once the streams ended, waits (at most 60 s, else it fails)
/// for `__T__/drain.open`.
pub const PERL_RANK: &str = r#"#!/usr/bin/perl
use strict; use warnings;
use Time::HiRes qw(time sleep);
my ($name) = $0 =~ m{([^/]+)$};
my $dir = $0; $dir =~ s{/[^/]+$}{};
if ($name eq 'leoctl') {
  my $hold = "__T__/fakehold";
  if (-x $hold && ($ARGV[1] // '') eq 'hold') { exec {$hold} $hold, @ARGV or die "exec $hold: $!" }
  exec {$ENV{LEO_TEST_EXE}} $0, @ARGV or die "exec leoctl: $!";
}
if ($name eq 'leo-shmd' || (($ARGV[0] // '') =~ /^lease-(anchor|exec|hold|segment)$/)) {
  exec {$ENV{LEO_TEST_EXE}} $name eq 'leo-shmd' ? $0 : $ENV{LEO_TEST_EXE}, @ARGV or die "exec: $!";
}
if (($ARGV[0] // '') eq '--help') {
  exec {$ENV{LEO_TEST_EXE}} $0, @ARGV or die "exec rank help: $!";
}
use IO::Socket::UNIX; use IO::Select; use POSIX ":sys_wait_h"; use Socket qw(SOCK_STREAM);
$| = 1;
print "args: @ARGV\n";
exit 3 if -e "__T__/rank.fail";
my $rank = $ENV{MLX_RANK} // '';
my $host = $rank eq '0' ? 'host-a' : 'host-b';
sub verified { system("$dir/leoctl --json lease verify --host $host") == 0 }
my $ok = verified();
print "verify exit ", ($ok ? 0 : 1), "\n";
exit 75 unless $ok;
my $next = time + 0.5;
sub watch_segment {
  return if time < $next;
  $next = time + 0.5;
  system("$dir/leoctl --json lease verify --host $host >/dev/null 2>&1") == 0 or do { print "segment gone\n"; exit 3 };
}
my $grace = 30;
for my $i (0 .. $#ARGV - 1) { $grace = $ARGV[$i + 1] if $ARGV[$i] eq '--drain-grace' }
my ($run) = $ENV{LEO_RUN_DIR} =~ m{/([^/]+)/rank\d+$};
my $marker = "__T__/drained-$run";
$SIG{TERM} = sub { exit 143 };
if ($rank ne '0') {
  until (-e $marker) { watch_segment(); sleep 0.05 }
  exit 0;
}
my $sock = "__SOCK__";
unlink $sock;
my $l = IO::Socket::UNIX->new(Local => $sock, Type => SOCK_STREAM, Listen => 64)
  or die "rank 0: bind $sock: $!";
my %kids;
my $drain = 0;
$SIG{USR1} = sub { $drain = 1 };
$SIG{TERM} = sub { kill 'TERM', keys %kids; exit 143 };
my $sel = IO::Select->new($l);
until ($drain) {
  watch_segment();
  if ($sel->can_read(0.05)) {
    my $c = $l->accept or next;
    my $pid = fork;
    if (!defined $pid) { close $c; next }
    if ($pid == 0) { close $l; $SIG{TERM} = 'DEFAULT'; serve($c); exit 0 }
    $kids{$pid} = 1;
    close $c;
  }
  while ((my $k = waitpid(-1, WNOHANG)) > 0) { delete $kids{$k} }
}
close $l;
unlink $sock;
my $gate = -e "__T__/drain.gate";
if ($gate) { open my $a, '>', "__T__/drain.acked" or die "rank 0: drain.acked: $!"; close $a }
kill 'USR1', keys %kids;
while (%kids) { my $k = waitpid(-1, 0); last if $k < 0; delete $kids{$k} }
if ($gate) {
  my $end = time + 60;
  until (-e "__T__/drain.open") {
    if (time > $end) { print STDERR "rank 0: the drain gate was not opened within 60 s\n"; exit 1 }
    sleep 0.05;
  }
}
open my $m, '>', $marker or die "rank 0: $marker: $!"; close $m;
exit 0;

sub serve {
  my $c = shift;
  $c->autoflush(1);
  my $s = IO::Select->new($c);
  my $buf = '';
  while (1) {
    while ($buf !~ /\r\n\r\n/) {
      return if $drain && $buf eq '';
      next unless $s->can_read(0.05);
      my $n = sysread($c, $buf, 65536, length $buf);
      return unless $n;
    }
    my ($head, $rest) = split /\r\n\r\n/, $buf, 2;
    my ($len) = $head =~ /content-length:\s*(\d+)/i;
    $len //= 0;
    while (length($rest) < $len) { my $n = sysread($c, $rest, 65536, length $rest); return unless $n }
    my $body = substr($rest, 0, $len);
    $buf = substr($rest, $len);
    if ($head =~ m{^GET /v1/models }) {
      my $b = '{"object":"list","data":[{"id":"fake"}]}';
      print $c "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " . length($b) . "\r\n\r\n$b";
      return if $head =~ /^connection:\s*close/im;
      next;
    }
    if ($head =~ m{^POST /v1/completions }) {
      my ($n) = $body =~ /"max_tokens"\s*:\s*(\d+)/;
      $n //= 5;
      print $c "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
      my $deadline;
      for my $i (1 .. $n) {
        $deadline //= time + $grace if $drain;
        if (defined $deadline && time >= $deadline) {
          print $c "data: {\"error\":{\"message\":\"server shutting down (preempted by a timed run); retry later\"}}\n\n";
          last;
        }
        print $c "data: {\"choices\":[{\"text\":\"t$i\"}]}\n\n";
        sleep 0.1;
        # with the drain gate, the stream is in flight when the drain starts, however late that is
        if ($i == 1 && -e "__T__/drain.gate") {
          my $end = time + 60;
          until ($drain) {
            if (time > $end) { print STDERR "rank 0: no drain within 60 s of the stream\n"; exit 1 }
            sleep 0.05;
          }
        }
      }
      print $c "data: [DONE]\n\n";
      return;
    }
    print $c "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n";
  }
}
"#;

/// The fake `leoctl hold` of [`Sx::fake_hold`]. It logs its argv, pid, pgid, the lock markers it got and its open
/// descriptors above 2 to `__T__/fakehold.log`, its pid to `__T__/fakehold.pid`, and counts its starts in
/// `__T__/fakehold.count` (after the log). Then: with `__T__/fakehold.fail` it fails (75) saying `no luck`; with
/// `__T__/fakehold.hang` it stays for ever and never fills; else it becomes the real `leoctl hold` (same pid).
pub const FAKE_HOLD: &str = r#"#!/bin/bash
T='__T__'
fds=
for fd in $(seq 3 254); do [ -e /dev/fd/$fd ] && fds="$fds $fd"; done
{
  echo "argv: $*"
  echo "pid: $$"
  echo "pgid: $(ps -o pgid= -p $$ | tr -d ' ')"
  echo "markers: ${LEO_TIMED_LOCK-unset} ${LEO_GPU_LOCK-unset}"
  echo "fds:$fds"
} > "$T/fakehold.log.tmp" && mv "$T/fakehold.log.tmp" "$T/fakehold.log"
echo $$ > "$T/fakehold.pid"
echo x >> "$T/fakehold.count"
if [ -e "$T/fakehold.fail" ]; then echo "[hold] no luck" >&2; exit 75; fi
if [ -e "$T/fakehold.hang" ]; then exec -a "$T/fakehold" sleep 600; fi
exec -a "$T/bin/leoctl" "$LEO_TEST_EXE" "$@"
"#;

/// The fixture: an HF-fill fixture whose ranks are [`PERL_RANK`], and rank 0's socket directory (under `/tmp`: a Unix
/// socket path has at most 103 bytes).
pub struct Sx {
    pub x: Lx,
    pub sock: tempfile::TempDir,
}

impl Sx {
    /// `[ports] http = http`: 0 for the cooperative serve (its front takes a free port once), a free port for the
    /// exclusive one (its forward binds it).
    pub fn new(http: u16) -> Sx {
        let x = hf_lx(http);
        let sock = tempfile::Builder::new()
            .prefix("leo-sv")
            .tempdir_in("/tmp")
            .unwrap();
        let rank = PERL_RANK
            .replace("__T__", &x.e.t.display().to_string())
            .replace(
                "__SOCK__",
                &sock.path().join("r0.sock").display().to_string(),
            );
        write_exe(&x.e.bin("leo"), &rank);
        x.e.write_record();
        x.e.write_record_in(&x.a);
        Sx { x, sock }
    }

    pub fn rank0_sock(&self) -> PathBuf {
        self.sock.path().join("r0.sock")
    }

    /// `leoctl <args>` with the fill's hooks and the service's (rank 0's socket for the forward, a short backoff).
    pub fn ctl(&self, args: &[&str]) -> Command {
        let mut c = ctl_hf(&self.x, args);
        c.env("FAKE_RANK0_SOCK", self.rank0_sock())
            .env("LEO_SERVE_BACKOFF_S", "0.2");
        c
    }

    /// A scoped `leoctl hold`, ready: its generation.
    pub fn hold(&self, ttl: &str) -> Held {
        let mut c = self.ctl(&["--json", "hold", "--ttl", ttl]);
        let p = spawn_events(&mut c);
        let mut h = Held(p, String::new());
        let g = h.0.event("ready").unwrap_or_else(|| {
            panic!("the hold did not get ready:\n{}", h.0.stderr());
        })["generation"]
            .as_str()
            .unwrap()
            .to_string();
        h.1 = g;
        h
    }

    /// Installs [`FAKE_HOLD`]: every `hold` through the installed leoctl runs it, so every hold the supervisor
    /// starts; [`Sx::hold`] stays the real one.
    pub fn fake_hold(&self) {
        let t = &self.x.e.t;
        write_exe(
            &t.join("fakehold"),
            &FAKE_HOLD.replace("__T__", &t.display().to_string()),
        );
    }

    /// The latest fake hold's log.
    pub fn fake_hold_log(&self) -> String {
        fs::read_to_string(self.x.e.t.join("fakehold.log")).unwrap_or_default()
    }

    pub fn fake_hold_starts(&self) -> usize {
        fs::read_to_string(self.x.e.t.join("fakehold.count"))
            .unwrap_or_default()
            .lines()
            .count()
    }

    /// The latest fake hold's pid, while it runs.
    pub fn fake_hold_pid(&self) -> Option<i32> {
        let pid = fs::read_to_string(self.x.e.t.join("fakehold.pid"))
            .ok()?
            .trim()
            .parse()
            .ok()?;
        pid_exists(pid).then_some(pid)
    }

    /// `service.json`'s `reason`, or "".
    pub fn reason(&self) -> String {
        self.service()["reason"]
            .as_str()
            .unwrap_or_default()
            .to_string()
    }

    /// Waits up to [`LIMIT`] until `f` holds for the complete records of the current service's `events.jsonl` (the
    /// supervisor saves service.json and only then appends the record); returns them.
    pub fn wait_events(&self, what: &str, f: impl Fn(&[Value]) -> bool) -> Vec<Value> {
        let svc = self.service();
        let t0 = Instant::now();
        loop {
            let ev = service_events(&svc);
            if f(&ev) {
                return ev;
            }
            assert!(t0.elapsed() < LIMIT, "timed out waiting for {what}: {ev:?}");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Waits for the `serving` record of launch `launches` in `events.jsonl`.
    pub fn wait_serving_event(&self, launches: u64) -> Vec<Value> {
        self.wait_events(&format!("launch {launches} serving"), |ev| {
            ev.iter()
                .any(|e| e["state"] == "serving" && e["launches"] == launches)
        })
    }

    /// The script a requester runs in its lease: the fake ranks it sees at once into `<t>/<name>-ranks` (the service
    /// drops its grant only once no rank is left), then `leoctl --json status` into `<t>/<name>-status` once it shows
    /// the service `preempted` (it says that just after its release, so the lease may be granted first); exit 9 if
    /// that takes over 20 s.
    pub fn in_lease_script(&self, name: &str) -> String {
        format!(
            "pgrep -lf '{t}/bin/[l]eo-rank' > '{t}/{name}-ranks'; \
             for i in $(seq 400); do '{ctl}' --json status > '{t}/{name}-status' && \
             grep -q '\"state\":\"preempted\"' '{t}/{name}-status' && exit 0; sleep 0.05; done; exit 9",
            t = self.x.e.t.display(),
            ctl = leoctl()
        )
    }

    /// What [`Sx::in_lease_script`] recorded: no rank, and the service preempted without a grant while the requester
    /// held its lease. The status.
    pub fn assert_in_lease(&self, name: &str) -> Value {
        let read = |what: &str| {
            fs::read_to_string(self.x.e.t.join(format!("{name}-{what}"))).unwrap_or_default()
        };
        assert_eq!(read("ranks"), "", "{name}");
        let st: Value = serde_json::from_str(&read("status"))
            .unwrap_or_else(|e| panic!("{name}: {e}: {:?}", read("status")));
        assert_eq!(st["service"]["state"], "preempted", "{name}: {st}");
        assert!(st["service"]["lease"]["grant"].is_null(), "{name}: {st}");
        st
    }

    pub fn service(&self) -> Value {
        fs::read_to_string(self.x.e.state().join("service.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or(Value::Null)
    }

    /// Waits for the service's state (`service.json`), within [`LIMIT`].
    pub fn state(&self, want: &str) {
        let t0 = Instant::now();
        while self.service()["state"] != want {
            assert!(
                t0.elapsed() < LIMIT,
                "the service never got {want}: {}",
                self.service()
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// The front's port.
    pub fn port(&self) -> u16 {
        self.service()["front_port"].as_u64().unwrap() as u16
    }

    /// The live leases' ids.
    pub fn live_grants(&self) -> Vec<String> {
        self.x
            .adm()
            .grants_snapshot()
            .unwrap()
            .into_iter()
            .filter(|g| g.live)
            .map(|g| g.id)
            .collect()
    }

    /// The grant ids' owner files of live services.
    pub fn service_owners(&self) -> Vec<Value> {
        let dir = self.x.layout.leases_dir();
        let mut v = Vec::new();
        for e in fs::read_dir(dir).into_iter().flatten().flatten() {
            if let Ok(t) = fs::read_to_string(e.path())
                && let Ok(o) = serde_json::from_str::<Value>(&t)
                && o.get("service").is_some()
            {
                v.push(o);
            }
        }
        v
    }

    /// No ranks, no grants, and only the epoch guard remains at the lock name.
    pub fn nothing_left(&self) {
        eventually("no rank left", || self.x.e.ranks_left().trim().is_empty());
        eventually("no lease left", || self.live_grants().is_empty());
        // the epoch's guard (`owner`) is all that stands there: no run lock, no hold's lock
        let lock = self.x.e.state().join("lock");
        let names: Vec<_> = fs::read_dir(&lock)
            .unwrap()
            .flatten()
            .map(|e| e.file_name())
            .collect();
        assert_eq!(
            names,
            [std::ffi::OsString::from("owner")],
            "unexpected files at the epoch guard"
        );
    }

    /// The pids of the holds a supervisor started (their `hold.out` events), for a failed test's cleanup.
    pub fn started_holds(&self) -> Vec<i32> {
        let mut v = Vec::new();
        for r in fs::read_dir(self.x.e.state().join("runs"))
            .into_iter()
            .flatten()
            .flatten()
        {
            if let Ok(t) = fs::read_to_string(r.path().join("hold.out")) {
                for l in t.lines() {
                    if let Ok(e) = serde_json::from_str::<Value>(l)
                        && let Some(p) = e["segment"]["holder_pid"].as_i64()
                    {
                        v.push(p as i32);
                    }
                }
            }
        }
        v
    }
}

impl Drop for Sx {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let t = self.x.e.t.display().to_string();
            let _ = self.x.cmd(&["stop", "--service"]).output();
            for p in self.started_holds() {
                kill_if(p, &t);
            }
            // the fake hold, in any of its forms, names this fixture's root in its command line
            if let Some(p) = self.fake_hold_pid() {
                kill_if(p, &t);
            }
        }
    }
}

/// A child with its `--json` stdout read line by line and its stderr in a file.
pub struct Proc {
    pub child: Child,
    pub lines: Receiver<String>,
    pub seen: Vec<Value>,
    /// The stdout lines that are not JSON.
    pub other: Vec<String>,
    pub err: PathBuf,
}

impl Drop for Proc {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            // a polite stop first (the supervisor stops its ranks on SIGTERM)
            signal(&self.child, libc::SIGTERM);
            let t0 = Instant::now();
            while self.child.try_wait().ok().flatten().is_none()
                && t0.elapsed() < Duration::from_secs(25)
            {
                std::thread::sleep(Duration::from_millis(50));
            }
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

pub fn spawn_events(c: &mut Command) -> Proc {
    let n = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let err = std::env::temp_dir().join(format!("lease-serve-{}-{n}.err", std::process::id()));
    let mut child = c
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(fs::File::create(&err).unwrap())
        .spawn()
        .unwrap();
    let out = child.stdout.take().unwrap();
    let (tx, lines) = channel();
    std::thread::spawn(move || {
        for l in BufReader::new(out).lines().map_while(Result::ok) {
            let _ = tx.send(l);
        }
    });
    Proc {
        child,
        lines,
        seen: Vec::new(),
        other: Vec::new(),
        err,
    }
}

impl Proc {
    pub fn stderr(&self) -> String {
        fs::read_to_string(&self.err).unwrap_or_default()
    }

    /// The next `--json` event named `name`, within [`LIMIT`]; None when the process ended first.
    pub fn event(&mut self, name: &str) -> Option<Value> {
        let t0 = Instant::now();
        loop {
            while let Ok(l) = self.lines.try_recv() {
                self.take(l);
            }
            if let Some(i) = self.seen.iter().position(|v| v["event"] == name) {
                return Some(self.seen.remove(i));
            }
            if self.child.try_wait().unwrap().is_some() {
                return None;
            }
            assert!(t0.elapsed() < LIMIT, "no {name} event:\n{}", self.stderr());
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn take(&mut self, line: String) {
        match serde_json::from_str::<Value>(&line) {
            Ok(v) => self.seen.push(v),
            Err(_) => self.other.push(line),
        }
    }

    /// The next `--json` event of its stdout, whatever it is (a schema-1 object), within [`LIMIT`].
    pub fn next(&mut self) -> Value {
        if self.seen.is_empty() {
            let t0 = Instant::now();
            while self.seen.is_empty() {
                match self.lines.recv_timeout(LIMIT.saturating_sub(t0.elapsed())) {
                    Ok(l) => self.take(l),
                    Err(e) => panic!("no event ({e}):\n{}", self.stderr()),
                }
            }
        }
        let v = self.seen.remove(0);
        assert_eq!(v["schema"], 1, "{v}");
        v
    }

    /// Once the process has ended ([`Proc::wait`]): the events no [`Proc::event`] took, in order, to the end of its
    /// stdout.
    pub fn rest(&mut self) -> Vec<Value> {
        assert!(!self.running(), "still running:\n{}", self.stderr());
        loop {
            match self.lines.recv_timeout(LIMIT) {
                Ok(l) => self.take(l),
                Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => panic!("its stdout is still open"),
            }
        }
        std::mem::take(&mut self.seen)
    }

    pub fn running(&mut self) -> bool {
        self.child.try_wait().unwrap().is_none()
    }

    /// Its exit code (None: a signal), within [`LIMIT`].
    pub fn wait(&mut self) -> Option<i32> {
        let t0 = Instant::now();
        loop {
            if let Some(s) = self.child.try_wait().unwrap() {
                return std::os::unix::process::ExitStatusExt::signal(&s)
                    .map(|_| None)
                    .unwrap_or(s.code());
            }
            assert!(t0.elapsed() < LIMIT, "still running:\n{}", self.stderr());
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    pub fn pid(&self) -> i32 {
        self.child.id() as i32
    }
}

/// The `lease` event a rank's `verify` wrote in the newest run dir under `state` that has a rank `rank` log.
pub fn verified_last(state: &Path, rank: usize) -> Value {
    let mut runs: Vec<PathBuf> = fs::read_dir(state.join("runs"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.join(format!("rank{rank}/log")).exists())
        .collect();
    runs.sort();
    let log = fs::read_to_string(runs.last().unwrap().join(format!("rank{rank}/log"))).unwrap();
    assert!(log.contains("verify exit 0"), "{log}");
    let line = log
        .lines()
        .find(|l| l.contains("\"event\":\"lease\""))
        .unwrap_or_else(|| panic!("no lease event:\n{log}"));
    serde_json::from_str(line).unwrap()
}

/// A scoped hold: ends with the test (killed; its stale segment is reclaimed or fenced by the epoch's end).
pub struct Held(pub Proc, pub String);

/// `GET path` on `127.0.0.1:port`: (status, whole response), None when nothing answers.
pub fn http_get(port: u16, path: &str) -> Option<(u16, String)> {
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(2)).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    s.write_all(format!("GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").as_bytes())
        .ok()?;
    let mut b = String::new();
    let _ = s.read_to_string(&mut b);
    let status = b.split_whitespace().nth(1)?.parse().ok()?;
    Some((status, b))
}

/// One response: (status, Retry-After, body), or the error kind of the exchange.
pub type Reply = Result<(u16, Option<u64>, String), std::io::ErrorKind>;

/// `GET path` on a fresh connection, `Connection: close`, read to EOF.
pub fn http_reply(port: u16, path: &str) -> Reply {
    let mut s = TcpStream::connect(("127.0.0.1", port)).map_err(|e| e.kind())?;
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    write!(
        s,
        "GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"
    )
    .map_err(|e| e.kind())?;
    let mut out = String::new();
    s.read_to_string(&mut out).map_err(|e| e.kind())?;
    let Some((head, body)) = out.split_once("\r\n\r\n") else {
        return Err(std::io::ErrorKind::UnexpectedEof);
    };
    let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    let retry = head.lines().find_map(|l| {
        l.to_ascii_lowercase()
            .strip_prefix("retry-after:")
            .map(|v| v.trim().parse().unwrap())
    });
    Ok((status, retry, body.to_string()))
}

/// A `POST /v1/completions` of `tokens` events through the front, read up to its first event: the connection and what
/// it read. With `<t>/drain.gate` it stays in flight there until the drain.
pub fn open_stream(port: u16, tokens: u32) -> (TcpStream, Vec<u8>) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(LIMIT)).unwrap();
    let body = format!("{{\"prompt\":\"x\",\"max_tokens\":{tokens},\"stream\":true}}");
    write!(
        s,
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut got = Vec::new();
    let mut buf = [0u8; 4096];
    while !String::from_utf8_lossy(&got).contains("\"t1\"") {
        let n = s.read(&mut buf).unwrap();
        assert!(n > 0, "{}", String::from_utf8_lossy(&got));
        got.extend_from_slice(&buf[..n]);
    }
    (s, got)
}

pub fn pid_exists(pid: i32) -> bool {
    // SAFETY: signal 0 only probes the pid.
    unsafe { libc::kill(pid, 0) == 0 }
}

/// The complete records of `events.jsonl`, in order: a last line still being appended (no newline yet) is left out;
/// every complete line must be a JSON record.
pub fn service_events(svc: &Value) -> Vec<Value> {
    let dir = svc["service_dir"]
        .as_str()
        .unwrap_or_else(|| panic!("no service_dir: {svc}"));
    let text = fs::read_to_string(Path::new(dir).join("events.jsonl")).unwrap_or_default();
    let complete = text.rfind('\n').map_or("", |i| &text[..=i]);
    complete
        .lines()
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("events.jsonl ({e}): {l:?}")))
        .collect()
}

/// The non-null `reason`s of `events.jsonl`, in order.
pub fn event_reasons(svc: &Value) -> Vec<String> {
    service_events(svc)
        .iter()
        .filter_map(|v| Some(v["reason"].as_str()?.to_string()))
        .collect()
}

/// The states of `events.jsonl`, in order, one per change: a record that only gives a new reason for waiting repeats
/// its state.
pub fn event_states(svc: &Value) -> Vec<String> {
    let mut v: Vec<String> = service_events(svc)
        .iter()
        .map(|v| v["state"].as_str().unwrap().to_string())
        .collect();
    v.dedup();
    v
}

/// Waits until `GET /v1/models` on the front answers `want`, within [`LIMIT`].
pub fn front_answers(port: u16, want: u16) -> String {
    let t0 = Instant::now();
    loop {
        let got = http_get(port, "/v1/models");
        if let Some((s, b)) = &got
            && *s == want
        {
            return b.clone();
        }
        assert!(
            t0.elapsed() < LIMIT,
            "the front never answered {want}: {got:?}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// `leoctl --json serve --grace 1 [flags] -- ok`: the cooperative supervisor.
pub fn coop(sx: &Sx, flags: &[&str]) -> Proc {
    let mut a = vec!["--json", "serve", "--grace", "1"];
    a.extend(flags);
    a.extend(["--", "ok"]);
    spawn_events(&mut sx.ctl(&a))
}

/// A lease that holds every host (timed exclusive) until `go` exists: `acquire ... -- sh -c 'touch got; wait go'`.
pub fn blocker(sx: &Sx, name: &str, flags: &[&str]) -> (Proc, PathBuf, PathBuf) {
    let (got, go) = (
        sx.x.e.t.join(format!("{name}.got")),
        sx.x.e.t.join(format!("{name}.go")),
    );
    let script = format!("touch '{}'; {}", got.display(), wait_for(&go));
    let mut args = vec!["acquire", "--timeout", "60", "--duration", "120"];
    args.extend(flags);
    args.extend(["--", "/bin/sh", "-c", &script]);
    (spawn_events(&mut sx.ctl(&args)), got, go)
}

pub fn coop_grace(sx: &Sx, grace: &str) -> Proc {
    spawn_events(&mut sx.ctl(&["--json", "serve", "--grace", grace, "--", "ok"]))
}

/// Waits for a new generation `!= old` advertised on both hosts and the service serving again on it.
pub fn replaced(sx: &Sx, old: &str) -> String {
    let t0 = Instant::now();
    loop {
        let g = advert_b(&sx.x);
        if let Some(g) = g
            && g != old
            && advert_a(&sx.x).as_deref() == Some(g.as_str())
            && sx.service()["state"] == "serving"
            && sx.service()["scoped"]["generation"] == g.as_str()
        {
            return g;
        }
        assert!(
            t0.elapsed() < LIMIT,
            "no replacement of {old}: {}",
            sx.service()
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}
