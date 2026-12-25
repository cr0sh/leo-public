//! The lock-path audit of docs/leases.md section 15. Every entry point that can touch a lock, a segment
//! or a rank is either explicitly allowed or refuses without changing state.
//!
//! - Every command listed by `leoctl --help` is classified and exercised. With no epoch, only bootstrap
//!   and observation commands run. The other states check the admission rules and which operations need a
//!   verified grant, including invocations with a forged `LEO_LEASE`.
//! - The rank entry point is checked on the lock host and on host-a.
//! - The four applets (`leo lease-anchor`, `lease-exec`, `lease-hold`, `lease-segment`) run directly with a forged
//!   lease and a forged capability: nothing runs, nothing is held, nothing changes.
//!
//! One Mac, the fake ssh of `tests/common`. Every wait is bounded by `lease_fx::LIMIT`.
mod common;

use common::*;
use std::fs;
use std::ops::ControlFlow;
use std::os::unix::fs::DirBuilderExt;
use std::process::{Command, Stdio};

#[path = "common/lease_fx.rs"]
mod lease_fx;

use lease_fx::*;

/// How a `leoctl` subcommand meets the epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    /// Reads state or config without consulting the lease route.
    Open,
    /// Bootstraps with no epoch, but also takes the gated path when one exists.
    Bootstrap(ClassUnderEpoch),
    /// Can run without a grant under a committed epoch only.
    Wired,
    /// Under a committed epoch it requires a verified grant.
    Gated,
    /// Checks a lease, and says it is missing when invoked without one under an epoch.
    Verify,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClassUnderEpoch {
    Wired,
    Gated,
    Open,
}

use Class::*;

/// Every subcommand of `leoctl` and one invocation of it that parses. The first word is the name `--help` lists.
const COMMANDS: &[(Class, &[&str])] = &[
    (Open, &["status"]),
    (Open, &["quiet", "on"]), // no configured target; reaches quiet without sampling power
    (Open, &["thermal", "--every", "0"]), // exercise its own validation, not the machine sampler
    (Verify, &["lease", "verify"]),
    (Bootstrap(ClassUnderEpoch::Open), &["epoch", "status"]),
    (
        Wired,
        &["acquire", "--timeout", "1", "--duration", "1", "--", "true"],
    ),
    (Wired, &["hold"]),
    (Wired, &["hold", "--replace"]),
    (Wired, &["request-release", "1"]),
    (Wired, &["segment"]),
    (Wired, &["serve"]),
    (Bootstrap(ClassUnderEpoch::Wired), &["stop", "--service"]),
    (Gated, &["run", "--", "ok"]),
    (Bootstrap(ClassUnderEpoch::Gated), &["stop"]),
    (Bootstrap(ClassUnderEpoch::Gated), &["sync"]),
];

/// `epoch begin` is the one `epoch` subcommand the committed and every uncertain state refuse; the others act on
/// the epoch (they are the way out of a state) and are decided by the library's status, not by the gate.
const EPOCH_BEGIN: &[&str] = &["epoch", "begin", "--frozen", "--timeout", "1"];

/// A grant id that no record has.
const FORGED: &str = "0123456789abcdef0123456789abcdef";

/// The names `leoctl --help` lists under `Commands:`, without `help`.
fn help_commands(x: &Lx) -> Vec<String> {
    let o = run(x.cmd(&["--help"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let help = String::from_utf8_lossy(&o.stdout).into_owned();
    let mut names = Vec::new();
    let mut inside = false;
    for line in help.lines() {
        if line.starts_with("Commands:") {
            inside = true;
        } else if inside {
            // a command line is indented by two spaces; a wrapped description is indented deeper
            if let Some(rest) = line.strip_prefix("  ")
                && !rest.starts_with(' ')
                && let Some(name) = rest.split_whitespace().next()
            {
                if name != "help" {
                    names.push(name.to_owned());
                }
            } else if line.trim().is_empty() || !line.starts_with(' ') {
                break;
            }
        }
    }
    names.sort();
    names
}

#[test]
fn every_leoctl_subcommand_is_classified() {
    let x = Lx::new();
    let mut listed: Vec<String> = COMMANDS.iter().map(|(_, a)| a[0].to_owned()).collect();
    listed.sort();
    listed.dedup();
    // a command added to leoctl fails here until it is classified (and its refusals are then run below)
    assert_eq!(
        help_commands(&x),
        listed,
        "classify every leoctl subcommand in COMMANDS (docs/leases.md section 15)"
    );
}

/// What a fabricated state needs torn down again.
type Undo = Box<dyn FnOnce(&mut Lx)>;

/// Runs `f` once in every state of the epoch (its name as `status` reports it), then ends the epoch it began.
/// `committed` is the state with a committed managed epoch; the others are the uncertain ones.
fn in_states(x: &mut Lx, mut f: impl FnMut(&mut Lx, &str)) {
    let step = |x: &mut Lx, name: &str, f: &mut dyn FnMut(&mut Lx, &str), undo: Undo| {
        f(x, name);
        undo(x);
    };
    let f: &mut dyn FnMut(&mut Lx, &str) = &mut f;
    // No epoch and no witness on either host.
    step(x, "none", f, Box::new(|_| {}));
    // an orphan guard-looking link at the lock name
    std::os::unix::fs::symlink("/nonexistent", x.layout.lock()).unwrap();
    step(
        x,
        "orphan",
        f,
        Box::new(|x| fs::remove_file(x.layout.lock()).unwrap()),
    );
    // this host's lease directory with no journal (a remote host's witness stands)
    fs::DirBuilder::new()
        .mode(0o700)
        .create(x.e.state().join("lease"))
        .unwrap();
    step(
        x,
        "lease_host",
        f,
        Box::new(|x| fs::remove_dir(x.e.state().join("lease")).unwrap()),
    );
    // one of the two epoch directories alone
    fs::create_dir(x.layout.journal_dir()).unwrap();
    step(
        x,
        "unreadable",
        f,
        Box::new(|x| fs::remove_dir(x.layout.journal_dir()).unwrap()),
    );
    // a begin stopped at Intent, then one stopped at Planned (as a crash would)
    for stop in ["AfterIntent", "AfterPlanned"] {
        let r = x.begin_hooked(|s| {
            if s == stop {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        });
        assert!(r.is_err());
        step(
            x,
            "pending",
            f,
            Box::new(|x| {
                let adm = x.adm();
                let mut locked = adm.epoch().lock().unwrap();
                assert!(locked.recover().is_ok());
                drop(locked);
                x.journal_settles();
                for d in [
                    x.layout.journal_dir(),
                    x.layout.private_dir(),
                    x.layout.admission_dir(),
                ] {
                    fs::remove_dir_all(d).unwrap();
                }
            }),
        );
    }
    // a corrupt journal
    for d in [x.layout.journal_dir(), x.layout.private_dir()] {
        fs::create_dir(d).unwrap();
    }
    fs::write(x.layout.journal_dir().join("journal"), "nonsense\n").unwrap();
    step(
        x,
        "corrupt",
        f,
        Box::new(|x| {
            fs::remove_file(x.layout.journal_dir().join("journal")).unwrap();
            for d in [x.layout.journal_dir(), x.layout.private_dir()] {
                fs::remove_dir(d).unwrap();
            }
        }),
    );
    // a committed managed epoch of an earlier boot of this host (the lock host rebooted since begin)
    x.begin_as(Some("11111111-2222-3333-4444-555555555555"), None, |_| {
        ControlFlow::Continue(())
    })
    .unwrap();
    step(
        x,
        "boot_changed",
        f,
        Box::new(|x| {
            let adm = x.adm();
            let mut locked = adm.epoch().lock().unwrap();
            assert_eq!(locked.rebind().unwrap().phase, leo_lock::Phase::Ending);
            drop(locked);
            x.journal_settles();
            x.end();
        }),
    );
    // a committed managed epoch
    x.begin();
    step(x, "committed", f, Box::new(|x| x.end()));
}

/// Runs `leoctl <args>` (with `LEO_LEASE` forged when asked), returning its exit code and output; nothing may have
/// changed in either state dir afterwards.
fn changes_nothing(x: &Lx, args: &[&str], forged: bool, what: &str) -> (Option<i32>, String) {
    let before = x.trees();
    let mut c = x.cmd(args);
    if forged {
        c.env("LEO_LEASE", FORGED);
    }
    let o = run(c);
    assert_eq!(x.trees(), before, "{what}: {args:?} changed the state");
    (o.status.code(), text(&o))
}

fn assert_no_epoch_refusal(x: &Lx, args: &[&str], forged: bool, advice: &str) {
    let installs = [
        x.e.state().join("install.txt"),
        x.a_state().join("install.txt"),
    ];
    let records = installs.each_ref().map(|p| fs::read(p).unwrap());
    let (code, out) = changes_nothing(x, args, forged, "none");
    assert_eq!(code, Some(75), "{args:?} (forged={forged}): {out}");
    assert!(
        out.contains("refused") && out.contains(advice),
        "{args:?} (forged={forged}): {out}"
    );
    assert_eq!(installs.each_ref().map(|p| fs::read(p).unwrap()), records);
}

#[test]
fn gated_leoctl_commands_none() {
    let x = Lx::new();
    assert_eq!(x.status()["epoch"]["state"], "none");
    for (class, args) in COMMANDS {
        if matches!(class, Wired | Gated | Verify) {
            for forged in [false, true] {
                assert_no_epoch_refusal(&x, args, forged, "leoctl epoch begin --frozen");
            }
        }
    }
    assert_no_whole_flag(&x, "none");
}

#[test]
fn bootstrap_leoctl_commands_none() {
    let x = Lx::new();
    assert_eq!(x.status()["epoch"]["state"], "none");
    let advice =
        "LEO_LEASE is set with no lease epoch; unset LEO_LEASE and try again; nothing was started";
    for (class, args) in COMMANDS {
        match class {
            Open => {
                for forged in [false, true] {
                    let mut c = x.cmd(args);
                    if forged {
                        c.env("LEO_LEASE", FORGED);
                    }
                    let o = run(c);
                    match args[0] {
                        "thermal" | "quiet" => {
                            assert_eq!(o.status.code(), Some(1), "{args:?}: {}", text(&o));
                            let why = if args[0] == "thermal" {
                                "want seconds >= 0.1"
                            } else {
                                "no quiet target"
                            };
                            assert!(text(&o).contains(why), "{args:?}: {}", text(&o));
                        }
                        _ => assert_eq!(o.status.code(), Some(0), "{args:?}: {}", text(&o)),
                    }
                }
            }
            Bootstrap(_) => {
                let o = run(x.cmd(args));
                assert_eq!(o.status.code(), Some(0), "{args:?}: {}", text(&o));
                assert_no_epoch_refusal(&x, args, true, advice);
            }
            Wired | Gated | Verify => {}
        }
    }
    for args in [
        EPOCH_BEGIN,
        &["epoch", "recover"],
        &["epoch", "end", "--frozen", "--timeout", "1"],
    ] {
        assert_no_epoch_refusal(&x, args, true, advice);
    }
}

#[test]
#[ignore = "check-long: audits the CLI and applets across process boundaries"]
fn gated_leoctl_commands_orphan_long() {
    gated_leoctl_commands_in("orphan");
}

#[test]
#[ignore = "check-long: audits the CLI and applets across process boundaries"]
fn gated_leoctl_commands_lease_host_long() {
    gated_leoctl_commands_in("lease_host");
}

#[test]
#[ignore = "check-long: audits the CLI and applets across process boundaries"]
fn gated_leoctl_commands_unreadable_long() {
    gated_leoctl_commands_in("unreadable");
}

#[test]
#[ignore = "check-long: audits the CLI and applets across process boundaries"]
fn gated_leoctl_commands_pending_long() {
    gated_leoctl_commands_in("pending");
}

#[test]
#[ignore = "check-long: audits the CLI and applets across process boundaries"]
fn gated_leoctl_commands_corrupt_long() {
    gated_leoctl_commands_in("corrupt");
}

#[test]
#[ignore = "check-long: audits the CLI and applets across process boundaries"]
fn gated_leoctl_commands_boot_changed_long() {
    gated_leoctl_commands_in("boot_changed");
}

#[test]
#[ignore = "check-long: audits the CLI and applets across process boundaries"]
fn gated_leoctl_commands_committed_long() {
    gated_leoctl_commands_in("committed");
}
fn gated_leoctl_commands_in(state_under_test: &str) {
    let mut x = Lx::new();
    let mut tested = 0;
    in_states(&mut x, |x, state| {
        if state != state_under_test {
            return;
        }
        tested += 1;
        assert_eq!(
            x.status()["epoch"]["state"],
            state,
            "the fabricated state is not the one named"
        );
        for (class, args) in COMMANDS {
            let what = state;
            let class = match class {
                Bootstrap(ClassUnderEpoch::Open) => Open,
                Bootstrap(ClassUnderEpoch::Wired) => Wired,
                Bootstrap(ClassUnderEpoch::Gated) => Gated,
                other => *other,
            };
            if matches!(class, Wired | Gated) {
                let want = if matches!(args[0], "acquire") { 1 } else { 75 };
                let (code, out) = changes_nothing(x, args, true, what);
                assert_eq!(code, Some(want), "{what} forged {args:?}: {out}");
            }
            match (class, state) {
                (Open | Verify, _) | (Wired, "committed") => {}
                _ => {
                    let (code, out) = changes_nothing(x, args, false, what);
                    assert_eq!(code, Some(75), "{what} {args:?}: {out}");
                    assert!(out.contains("refused"), "{what} {args:?}: {out}");
                }
            }
        }
        assert_no_whole_flag(x, state);
        // Begin refuses an existing epoch. With a forged lease, epoch commands refuse nesting.
        if state != "none" {
            let (code, out) = changes_nothing(x, EPOCH_BEGIN, false, state);
            assert_eq!(code, Some(75), "{state} {EPOCH_BEGIN:?}: {out}");
        }
        for args in [
            EPOCH_BEGIN,
            &["epoch", "recover"][..],
            &["epoch", "end", "--frozen", "--timeout", "1"],
        ] {
            let (code, out) = changes_nothing(x, args, true, state);
            assert_eq!(code, Some(1), "{state} forged {args:?}: {out}");
        }
        // the open commands that act on a lease say so without one
        let (code, out) = changes_nothing(x, &["lease", "verify"], false, state);
        assert_eq!(code, Some(1), "{state} lease verify: {out}");
    });
    // Both partial journal phases intentionally report the same pending status.
    let expected = if state_under_test == "pending" { 2 } else { 1 };
    assert_eq!(
        tested, expected,
        "state {state_under_test:?} was not exercised as intended"
    );
}

fn assert_no_whole_flag(x: &Lx, state: &str) {
    let (code, out) = changes_nothing(
        x,
        &[
            "acquire",
            "--timeout",
            "1",
            "--duration",
            "1",
            "--whole",
            "--",
            "true",
        ],
        false,
        state,
    );
    assert_eq!(code, Some(2), "{state} --whole: {out}");
    assert!(
        out.contains("unexpected argument '--whole'"),
        "{state}: {out}"
    );
}

#[test]
fn rank_applet_needs_an_epoch_but_help_works() {
    let x = Lx::new();
    let rank = |args: &[&str]| {
        let mut c = x.plain(alias("leo-rank"));
        c.env("MLX_RANK", "1")
            .env("LEO_CONFIG", x.e.config_path())
            .args(args);
        run(c)
    };
    let before = x.trees();
    // Invalid rows also keep this safe if the rank entry gate is bypassed.
    let o = rank(&["failtest", "--case", "ok", "--rows", "0"]);
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert!(
        text(&o).contains("leoctl epoch begin --frozen"),
        "{}",
        text(&o)
    );
    let o = rank(&["--help"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(
        String::from_utf8_lossy(&o.stdout).contains("Usage:"),
        "{}",
        text(&o)
    );
    assert_eq!(x.trees(), before, "refusal or help changed the state");
}
/// An invocation that reaches the binary gate but cannot initialize a real rank even if it gets past the gate.
fn rank(x: &Lx, home: &std::path::Path, rank: usize, lease: bool) -> Command {
    let mut c = x.leo_on(
        home,
        rank,
        &["rank", "failtest", "--case", "ok", "--rows", "0"],
    );
    if lease {
        c.env("LEO_LEASE", FORGED);
    }
    c
}

#[test]
#[ignore = "check-long: audits the CLI and applets across process boundaries"]
fn the_rank_refuses_without_a_verified_lease_long() {
    let mut x = Lx::new();
    in_states(&mut x, |x, state| {
        let a_home = x.a.clone();
        let b_home = x.e.t.clone();
        // host-b (the lock host, rank 1): every state that is an epoch in any form, and a forged lease anywhere
        for forged in [false, true] {
            let before = x.trees();
            let o = run(rank(x, &b_home, 1, forged));
            assert_eq!(
                o.status.code(),
                Some(75),
                "rank {state} {forged}: {}",
                text(&o)
            );
            assert!(text(&o).contains("refused before any work"), "{}", text(&o));
            assert_eq!(
                x.trees(),
                before,
                "{state} {forged}: the refused rank changed the state"
            );
        }
        // Host-a has no journal. It needs a lease whether its witness stands or not.
        for forged in [false, true] {
            let before = x.trees();
            let o = run(rank(x, &a_home, 0, forged));
            assert_eq!(
                o.status.code(),
                Some(75),
                "host-a rank {state} {forged}: {}",
                text(&o)
            );
            assert_eq!(
                x.trees(),
                before,
                "host-a {state} {forged}: the refused rank changed the state"
            );
        }
    });
    // A witness on host-a alone refuses host-a's unleased rank.
    fs::DirBuilder::new()
        .mode(0o700)
        .create(x.a_state().join("lease"))
        .unwrap();
    let o = run(rank(&x, &x.a.clone(), 0, false));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    fs::remove_dir(x.a_state().join("lease")).unwrap();
}

/// Runs `leo <applet args>` as host-a runs it (its home, no lease but a forged one when asked), with `input` on its
/// standard input.
fn applet(x: &Lx, args: &[&str], input: &str, forged: bool) -> (Option<i32>, String) {
    let mut c = x.on_a(args);
    if forged {
        c.env("LEO_LEASE", FORGED);
    }
    c.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = c.spawn().unwrap();
    {
        use std::io::Write;
        let mut stdin = child.stdin.take().unwrap();
        let _ = stdin.write_all(input.as_bytes());
        // dropped: the end of standard input
    }
    let o = finish(child);
    (o.status.code(), text(&o))
}

/// A well-formed capability for a lease no anchor knows.
fn forged_capability(host: u32) -> String {
    format!(
        "{{\"lease\":\"{FORGED}\",\"epoch\":\"{FORGED}\",\"host\":{host},\"token\":\"{}\"}}\n",
        "ab".repeat(32)
    )
}

#[test]
#[ignore = "check-long: audits the CLI and applets across process boundaries"]
fn the_applets_run_directly_hold_nothing_and_run_nothing_long() {
    let mut x = Lx::new();
    let marker = x.e.t.join("ran");
    let marker_arg = marker.to_str().unwrap().to_owned();
    // with no epoch at all, then under a committed one (host-a's lease directory stands)
    for committed in [false, true] {
        if committed {
            x.begin();
        }
        let before = x.trees();
        let cap = forged_capability(0);
        for forged in [false, true] {
            // no capability, a malformed one, the wrong host's, a forged one for an unknown lease
            for input in [
                String::new(),
                "nonsense\n".into(),
                forged_capability(1),
                cap.clone(),
            ] {
                let (code, out) = applet(
                    &x,
                    &["lease-exec", "--host", "0", "--", "touch", &marker_arg],
                    &input,
                    forged,
                );
                assert_eq!(
                    code,
                    Some(75),
                    "lease-exec {committed} {forged} {input:?}: {out}"
                );
                assert!(!marker.exists(), "lease-exec ran a command without a lease");
                let (code, out) = applet(
                    &x,
                    &[
                        "lease-hold",
                        "--host",
                        "0",
                        "--manifest",
                        "/nonexistent",
                        "--ttl",
                        "5",
                    ],
                    &input,
                    forged,
                );
                assert_eq!(
                    code,
                    Some(75),
                    "lease-hold {committed} {forged} {input:?}: {out}"
                );
            }
            // an anchor serves a broker on its standard streams: with nothing on them it ends (orderly, 0, where
            // its lease directory stands; refused, 75, where it does not), holding nothing
            let (code, out) = applet(&x, &["lease-anchor", "--host", "0"], "", forged);
            assert_eq!(
                code,
                Some(if committed { 0 } else { 75 }),
                "lease-anchor {committed} {forged}: {out}"
            );
            // `lease-segment` needs no authority: it reads (status) or asks the holder of a generation to release
            let (code, out) = applet(&x, &["lease-segment", "--host", "0", "status"], "", forged);
            assert_eq!(
                code,
                Some(0),
                "lease-segment status {committed} {forged}: {out}"
            );
            assert!(out.contains("\"advert\":null"), "{out}");
            let (code, out) = applet(
                &x,
                &[
                    "lease-segment",
                    "--host",
                    "0",
                    "release",
                    "--generation",
                    FORGED,
                ],
                "",
                forged,
            );
            assert!(
                matches!(code, Some(0) | Some(75)),
                "lease-segment release {committed} {forged}: {out}"
            );
        }
        // every run above left the state dirs as they were
        assert_eq!(
            x.trees(),
            before,
            "an applet changed the state (committed: {committed})"
        );
        if committed {
            x.end();
        }
    }
}
