//! The scoped holder (`leo_shm::scoped`) under a scratch lease epoch built through leo-lock's public API: fill,
//! publish, attach with the users-lock proof, attach without it, release, BYE, a drain that waits for a held users
//! lock, a holder that dies. One host, a tiny model, real flocks and real processes for the attachers; tests take
//! turns (a fork in another test must not hold a copy of a lock meanwhile).

use std::fs;
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use leo_lock::{
    AdmissionError, HostSet, Scope, SegmentRequest, SegmentRoots, Shm, Timed, end_epoch,
    read_advert, request_release,
};
use leo_shm::client::Client;
use leo_shm::scoped::{KeySource, ScopedHold, Source, hold_part, segment_key};

mod common;

use common::{KEY, Scratch};

const LIMIT: Duration = Duration::from_secs(20);
const ROLE: &str = "LEO_SHM_SCOPED_ROLE";

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// `f`'s first `Some`, polled every 10 ms for at most [`LIMIT`].
fn soon<T>(what: &str, mut f: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + LIMIT;
    loop {
        if let Some(v) = f() {
            return v;
        }
        assert!(Instant::now() < deadline, "not in time: {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn write_st(p: &Path, tensors: &[(&str, &str, &[u64], Vec<u8>)]) {
    let mut ents = Vec::new();
    let mut data = Vec::new();
    for (name, dt, shape, bytes) in tensors {
        ents.push(format!(
            "\"{name}\":{{\"dtype\":\"{dt}\",\"shape\":{shape:?},\"data_offsets\":[{},{}]}}",
            data.len(),
            data.len() + bytes.len()
        ));
        data.extend_from_slice(bytes);
    }
    let h = format!("{{{}}}", ents.join(","));
    let mut b = (h.len() as u64).to_le_bytes().to_vec();
    b.extend_from_slice(h.as_bytes());
    b.extend_from_slice(&data);
    fs::write(p, b).unwrap();
}

/// A scratch directory with a committed epoch over one host, a tiny model dir and its planned manifest.
struct Fx {
    dir: common::TempDir,
    epoch: Scratch,
    manifest: PathBuf,
}

impl Fx {
    fn new() -> Fx {
        let dir = common::tempdir();
        let root = dir.path();
        let epoch = Scratch::begin(root);
        let md = root.join("model/tp1");
        fs::create_dir_all(&md).unwrap();
        write_st(
            &md.join("model-00001.safetensors"),
            &[
                ("a", "BF16", &[2, 3], (0..12).collect()),
                (
                    "b",
                    "U8",
                    &[20000],
                    (0..20000).map(|i| (i * 7) as u8).collect(),
                ),
            ],
        );
        write_st(
            &md.join("model-00002.safetensors"),
            &[("c", "F32", &[], vec![1, 2, 3, 4])],
        );
        fs::write(
            md.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"model-00001.safetensors","b":"model-00001.safetensors","c":"model-00002.safetensors"}}"#,
        )
        .unwrap();
        let text = leo_shm::repack::plan(&md).unwrap().text;
        let manifest = root.join("model/m.tsv");
        fs::write(&manifest, text).unwrap();
        Fx {
            dir,
            epoch,
            manifest,
        }
    }

    fn root(&self) -> &Path {
        self.dir.path()
    }

    fn roots(&self) -> SegmentRoots {
        self.epoch.segment()
    }

    fn events(&self) -> PathBuf {
        self.root().join("events.jsonl")
    }

    fn attach_scope() -> Scope {
        Scope {
            hosts: HostSet::new(1).unwrap(),
            timed: Timed::None,
            shm: Shm::Attach,
        }
    }

    /// A fill (waiting at most `within`): the new generation's part.
    fn fill(&self, within: Duration) -> Result<(String, leo_lock::ResidentPart), AdmissionError> {
        let g = self.epoch.fill(KEY, within)?;
        let generation = g.generation().unwrap().to_owned();
        let mut parts = g.into_residents().unwrap();
        Ok((generation, parts.remove(0)))
    }

    fn hold_args(&self, ttl: f64) -> ScopedHold {
        ScopedHold {
            manifest: self.manifest.clone(),
            ttl,
            threads: 2,
            free_wait: 5.0,
            min_free_gb: 0.0,
            fill_floor_gb: 0.0,
            source: Source::Files,
            events: Some(self.events()),
        }
    }

    /// Fills and holds on a thread; `stop` ends it.
    fn hold(&self, ttl: f64) -> Holding {
        let (generation, part) = self.fill(LIMIT).unwrap();
        let args = self.hold_args(ttl);
        let stop = Arc::new(AtomicBool::new(false));
        let s = stop.clone();
        let thread =
            std::thread::spawn(move || hold_part(part, &args, &|| s.load(Ordering::SeqCst)));
        let roots = self.roots();
        let g = generation.clone();
        soon("the advertisement", || {
            read_advert(&roots).unwrap().filter(|a| a.generation == g)
        });
        Holding {
            generation,
            stop,
            thread: Some(thread),
        }
    }

    fn attach_grant(&self, generation: &str) -> leo_lock::Grant {
        self.epoch
            .adm
            .admit_segment(
                Fx::attach_scope(),
                &SegmentRequest::Attach {
                    generation: generation.into(),
                },
                Instant::now() + LIMIT,
                || false,
            )
            .unwrap()
    }

    /// A child holding an attach grant (the users lock at 142), running `role`.
    fn child(&self, generation: &str, role: &str) -> Kid {
        let grant = self.attach_grant(generation);
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "child_role", "--nocapture", "--test-threads=1"])
            .env(ROLE, role)
            .env("LEO_SCOPED_SOCK", self.roots().fd_sock_path(generation))
            .env("LEO_SCOPED_MANIFEST", &self.manifest)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        grant.inherit_into(&mut cmd).unwrap();
        // own session: a kill of the test's group must not matter; reaped by the test
        // SAFETY: setsid is async-signal-safe and allocates nothing.
        unsafe {
            cmd.pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }
        let child = cmd.spawn().unwrap();
        drop(grant);
        Kid(child)
    }

    /// Ends the epoch (a fenced end).
    fn end(&self) {
        end_epoch(&self.epoch.adm, Instant::now() + LIMIT, || false, vec![]).unwrap();
    }
}

/// A child process, killed and reaped when the test ends (a leftover child would keep the test's pipes open).
struct Kid(Child);

impl std::ops::Deref for Kid {
    type Target = Child;
    fn deref(&self) -> &Child {
        &self.0
    }
}

impl std::ops::DerefMut for Kid {
    fn deref_mut(&mut self) -> &mut Child {
        &mut self.0
    }
}

impl Drop for Kid {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Holding {
    generation: String,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<i32>>,
}

impl Holding {
    /// Waits for the holder's exit code.
    fn exit_code(&mut self) -> i32 {
        let t = self.thread.take().expect("joined once");
        soon("the holder to end", || t.is_finished().then_some(()));
        t.join().expect("hold_part panicked")
    }

    fn stopped(mut self) -> i32 {
        self.stop.store(true, Ordering::SeqCst);
        self.exit_code()
    }
}

/// Reads one line of a child's stdout.
fn line(child: &mut Child) -> String {
    use std::io::Read;
    // the test harness prints its own lines first; the child's are marked
    loop {
        let mut s = Vec::new();
        let mut b = [0u8; 1];
        while child.stdout.as_mut().unwrap().read(&mut b).unwrap() == 1 {
            if b[0] == b'\n' {
                break;
            }
            s.push(b[0]);
        }
        let text = String::from_utf8(s).unwrap();
        if let Some((_, rest)) = text.split_once("@@ ") {
            return rest.to_owned();
        }
        assert!(
            !text.is_empty() || child.try_wait().unwrap().is_none(),
            "the child ended without a line: {:?}",
            child.try_wait()
        );
    }
}

fn events(fx: &Fx) -> Vec<serde_json::Value> {
    fs::read_to_string(fx.events())
        .unwrap_or_default()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn has_event(fx: &Fx, name: &str) -> bool {
    events(fx).iter().any(|e| e["event"] == name)
}

fn exit_of(child: &mut Child) -> Option<i32> {
    soon("the child to end", || child.try_wait().unwrap()).code()
}

/// The child half of the process tests: not a test unless a role is set.
#[test]
fn child_role() {
    let Ok(role) = std::env::var(ROLE) else {
        return;
    };
    let sock = PathBuf::from(std::env::var_os("LEO_SCOPED_SOCK").unwrap());
    let manifest = PathBuf::from(std::env::var_os("LEO_SCOPED_MANIFEST").unwrap());
    match role.as_str() {
        "attach" => {
            // the users lock is the descriptor the grant gave this process (slot 142 + host 0)
            let c = Client::attach_leased(&sock, &manifest, 142).unwrap();
            let t = c.tensor("c").unwrap();
            // SAFETY: inside the read-only mapping the client keeps.
            let bytes = unsafe { std::slice::from_raw_parts(t.ptr, t.nbytes) }.to_vec();
            c.exit_on_bye();
            println!("@@ attached {bytes:?}");
            std::io::stdout().flush().unwrap();
            std::thread::sleep(Duration::from_secs(60));
            std::process::exit(9);
        }
        "hold-lock" => {
            // keeps the users lock without ever attaching, and ignores BYE (it never hears one)
            println!("@@ holding");
            std::io::stdout().flush().unwrap();
            std::thread::sleep(Duration::from_secs(60));
            std::process::exit(9);
        }
        other => panic!("unknown role {other}"),
    }
}

#[test]
fn fill_publish_attach_release_bye_reclaim() {
    let _t = serial();
    let fx = Fx::new();
    let mut h = fx.hold(3600.0);
    let roots = fx.roots();
    let ad = read_advert(&roots).unwrap().unwrap();
    assert_eq!(ad.key, KEY);
    // Publication precedes writing the event; the advert alone is not a readiness barrier for the log.
    let ready = soon("the ready event", || {
        events(&fx).into_iter().find(|e| e["event"] == "ready")
    });
    assert_eq!(ready["generation"], h.generation.as_str());

    // an attach with the proof: the child maps the segment and reads tensor c
    let mut child = fx.child(&h.generation, "attach");
    assert_eq!(line(&mut child), "attached [1, 2, 3, 4]");
    soon("the attach event", || {
        has_event(&fx, "attach").then_some(())
    });

    // release: the holder tells BYE, the client exits 3 (holder gone), the drain completes, the files go
    assert_eq!(
        request_release(&roots, &h.generation).unwrap(),
        leo_lock::ReleaseOutcome::Requested
    );
    assert_eq!(exit_of(&mut child), Some(3));
    assert_eq!(h.exit_code(), 0);
    assert!(read_advert(&roots).unwrap().is_none());
    assert!(!roots.fd_sock_path(&h.generation).exists());
    assert!(!roots.sock_path(&h.generation).exists());
    assert!(has_event(&fx, "reclaimed"));

    // the segment is free: the next fill and hold work, a new generation
    let mut h2 = fx.hold(3600.0);
    assert_ne!(h2.generation, h.generation);
    assert_eq!(
        request_release(&roots, &h2.generation).unwrap(),
        leo_lock::ReleaseOutcome::Requested
    );
    assert_eq!(h2.exit_code(), 0);
    fx.end();
}

#[test]
fn attach_without_the_users_lock_gets_nothing() {
    let _t = serial();
    let fx = Fx::new();
    let h = fx.hold(3600.0);
    let roots = fx.roots();
    let sock = roots.fd_sock_path(&h.generation);

    // a client that sends nothing: the holder gives up on it (its 2 s bound) and closes, no greeting, no descriptor
    let mut silent = UnixStream::connect(&sock).unwrap();
    silent.set_read_timeout(Some(LIMIT)).unwrap();
    let mut greeting = Vec::new();
    silent.read_to_end(&mut greeting).unwrap();
    assert!(greeting.is_empty(), "{greeting:?}");
    assert!(
        events(&fx).iter().any(|e| e["event"] == "attach_refused"
            && e["reason"].as_str().unwrap().contains("no proof")),
        "{:?}",
        events(&fx)
    );

    // the users lock file, but held by nobody: no proof
    let open = fs::File::open(roots.users_lock()).unwrap();
    let e = Client::attach_leased(&sock, &fx.manifest, open.as_raw_fd())
        .err()
        .expect("attached");
    assert!(format!("{e:#}").contains("attach"), "{e:#}");
    assert!(
        events(&fx).iter().any(|e| e["event"] == "attach_refused"
            && e["reason"].as_str().unwrap().contains("users lock")),
        "{:?}",
        events(&fx)
    );

    // another file entirely
    let other = fs::File::open(&fx.manifest).unwrap();
    assert!(Client::attach_leased(&sock, &fx.manifest, other.as_raw_fd()).is_err());

    // a stream that sends no descriptor at all is dropped within the bound
    let s = UnixStream::connect(&sock).unwrap();
    (&s).write_all(b"hello").unwrap();
    drop(s);

    assert!(!has_event(&fx, "attach"));
    assert_eq!(h.stopped(), 0);
    fx.end();
}

#[test]
fn a_user_that_never_attached_keeps_the_drain_waiting() {
    let _t = serial();
    let fx = Fx::new();
    let mut h = fx.hold(3600.0);
    let roots = fx.roots();
    let mut lockholder = fx.child(&h.generation, "hold-lock");
    assert_eq!(line(&mut lockholder), "holding");

    request_release(&roots, &h.generation).unwrap();
    // the advertisement goes first; the holder keeps waiting for the users lock
    soon("the advertisement to go", || {
        read_advert(&roots).unwrap().is_none().then_some(())
    });
    soon("the drain", || {
        has_event(&fx, "release_start").then_some(())
    });
    std::thread::sleep(Duration::from_millis(500));
    assert!(
        !h.thread.as_ref().unwrap().is_finished(),
        "drained under a user"
    );
    // a fill finds the segment busy (the holder's state lock) and times out
    assert!(matches!(
        fx.fill(Duration::from_millis(200)),
        Err(AdmissionError::Timeout { .. })
    ));
    // the user ends: the drain completes
    lockholder.kill().unwrap();
    let _ = lockholder.wait();
    assert_eq!(h.exit_code(), 0);
    assert!(has_event(&fx, "reclaimed"));
    fx.end();
}

/// A TTL expiry enters the same users-lock drain as an explicit release. The two-host long test also observes
/// the live drain past the production stop grace, which does not apply to expiry.
#[test]
#[ignore = "check-long: attaches a user before the real TTL expires and verifies the drain"]
fn an_expired_holder_waits_for_its_users_long() {
    let _t = serial();
    let fx = Fx::new();
    let mut h = fx.hold(5.0);
    let users = fx.attach_grant(&h.generation);
    let released = soon("the TTL drain", || {
        events(&fx)
            .into_iter()
            .find(|e| e["event"] == "release_start")
    });
    assert_eq!(released["reason"], "ttl", "{released}");
    assert!(read_advert(&fx.roots()).unwrap().is_none());
    // A replacement still cannot take the state lock: the expired holder retains it until its last user goes.
    assert!(matches!(
        fx.fill(Duration::from_millis(200)),
        Err(AdmissionError::Timeout { .. })
    ));
    assert!(!h.thread.as_ref().unwrap().is_finished());
    drop(users);
    assert_eq!(h.exit_code(), 0);
    assert!(has_event(&fx, "reclaimed"));
    fx.end();
}
#[test]
fn a_holder_that_dies_leaves_a_stale_advertisement_the_next_fill_reclaims() {
    let _t = serial();
    let fx = Fx::new();
    // the holder process: this test binary again, in the hold role
    let mut holder = Kid(Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "holder_role", "--nocapture", "--test-threads=1"])
        .env(ROLE, "holder")
        .env("LEO_SCOPED_ROOT", fx.root())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap());
    let generation = line(&mut holder);
    let roots = fx.roots();
    assert_eq!(read_advert(&roots).unwrap().unwrap().generation, generation);
    // killed while serving
    holder.kill().unwrap();
    let _ = holder.wait();
    // stale: the advertisement stays, nobody answers
    assert!(read_advert(&roots).unwrap().is_some());
    assert!(matches!(
        fx.epoch.adm.admit_segment(
            Fx::attach_scope(),
            &SegmentRequest::Attach {
                generation: generation.clone()
            },
            Instant::now() + Duration::from_millis(500),
            || false,
        ),
        Err(AdmissionError::SegmentGone { .. })
    ));
    // the next fill reclaims it and a new holder runs
    let mut h = fx.hold(3600.0);
    assert_ne!(h.generation, generation);
    request_release(&roots, &h.generation).unwrap();
    assert_eq!(h.exit_code(), 0);
    fx.end();
}

/// The holder half of the death test.
#[test]
fn holder_role() {
    if std::env::var(ROLE).as_deref() != Ok("holder") {
        return;
    }
    let root = PathBuf::from(std::env::var_os("LEO_SCOPED_ROOT").unwrap());
    let epoch = Scratch::open(&root);
    let g = epoch.fill(KEY, LIMIT).unwrap();
    let generation = g.generation().unwrap().to_owned();
    let part = g.into_residents().unwrap().remove(0);
    let args = ScopedHold {
        manifest: root.join("model/m.tsv"),
        ttl: 3600.0,
        threads: 2,
        free_wait: 5.0,
        min_free_gb: 0.0,
        fill_floor_gb: 0.0,
        source: Source::Files,
        events: Some(root.join("holder-events.jsonl")),
    };
    let roots = epoch.segment();
    let g = generation.clone();
    std::thread::spawn(move || {
        soon("the advertisement", || {
            read_advert(&roots).unwrap().filter(|a| a.generation == g)
        });
        println!("@@ {g}");
        std::io::stdout().flush().unwrap();
    });
    let code = hold_part(part, &args, &|| false);
    std::process::exit(code);
}

#[test]
fn keys_follow_what_a_rank_can_recompute() {
    let _t = serial();
    let d = tempfile::tempdir().unwrap();
    let prov = |rev: &str, sha: &str| {
        serde_json::json!({
            "hf_repo": "org/name", "hf_revision": rev, "leo_conversion": 1,
            "files": {"model-00001.safetensors": sha},
        })
    };
    let rev = "a".repeat(40);
    let sha = "b".repeat(64);
    let p1 = d.path().join("p1.json");
    fs::write(&p1, prov(&rev, &sha).to_string()).unwrap();
    // the same content, another file name: the same key
    let p1b = d.path().join("p1b.json");
    fs::write(
        &p1b,
        serde_json::to_string_pretty(&prov(&rev, &sha)).unwrap(),
    )
    .unwrap();
    let p2 = d.path().join("p2.json");
    fs::write(&p2, prov(&"c".repeat(40), &sha).to_string()).unwrap();
    let k1 = segment_key(KeySource::Hf { provenance: &p1 }).unwrap();
    assert_eq!(k1.len(), 64);
    assert_eq!(k1, segment_key(KeySource::Hf { provenance: &p1b }).unwrap());
    assert_ne!(k1, segment_key(KeySource::Hf { provenance: &p2 }).unwrap());
    // not provenance, not there
    let junk = d.path().join("junk.json");
    fs::write(&junk, "{}").unwrap();
    assert!(segment_key(KeySource::Hf { provenance: &junk }).is_err());
    assert!(
        segment_key(KeySource::Hf {
            provenance: &d.path().join("none")
        })
        .is_err()
    );

    let sha = "d".repeat(64);
    let kf = segment_key(KeySource::Files { layout_sha: &sha }).unwrap();
    assert_ne!(kf, k1);
    assert_ne!(
        kf,
        segment_key(KeySource::Files {
            layout_sha: &"e".repeat(64)
        })
        .unwrap()
    );
    assert!(segment_key(KeySource::Files { layout_sha: "xyz" }).is_err());
    assert!(
        segment_key(KeySource::Files {
            layout_sha: &"D".repeat(64)
        })
        .is_err()
    );
}
