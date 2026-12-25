//! `leo`: the one Leo executable. It holds three tools, called applets:
//!
//! | applet | name | what |
//! |--------|------|------|
//! | `rank` | `leo-rank` | one rank of a launch |
//! | `shmd` | `leo-shmd` | weight manifests, the HF conversion's checks and metadata |
//! | `ctl`  | `leoctl`   | locks, launcher, sync, hold, quiet hours |
//!
//! The applet is chosen by the basename of argv[0]: a process started as `leoctl` (an alias of this file, or
//! `exec -a leoctl`) is leoctl, and sees exactly the usage, help and errors the standalone tool had. Only a
//! process named `leo` takes the applet from its first argument (`leo ctl status`). Any other name is refused,
//! whatever the arguments. Everything that starts a Leo process (leoctl's launches, the cooperative service)
//! names the applet explicitly, so nothing depends on how the OS reports the executable's path.
//!
//! Four more applets serve a remote host's part of a lease (docs/leases.md sections 11–13): `leo lease-anchor`,
//! `leo lease-exec`, `leo lease-hold` (the weight-segment holder there) and `leo lease-segment`. They are reachable
//! only in the `leo <word>` form: no alias names them, so installing and syncing are unchanged.

use std::ffi::OsString;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Applet {
    Rank,
    Shmd,
    Ctl,
}

impl Applet {
    const ALL: [Applet; 3] = [Applet::Rank, Applet::Shmd, Applet::Ctl];

    /// The tool's own name: argv[0] of its alias, and the program name its clap usage shows.
    fn tool(self) -> &'static str {
        match self {
            Applet::Rank => "leo-rank",
            Applet::Shmd => "leo-shmd",
            Applet::Ctl => "leoctl",
        }
    }

    /// The word after `leo` that selects it.
    fn word(self) -> &'static str {
        match self {
            Applet::Rank => "rank",
            Applet::Shmd => "shmd",
            Applet::Ctl => "ctl",
        }
    }

    fn run(self, args: Vec<OsString>) -> i32 {
        match self {
            Applet::Rank => leo_rank::run(args),
            Applet::Shmd => leo_shm::run(args),
            Applet::Ctl => leoctl::run(args),
        }
    }
}

/// The lease applets: only `leo <word>` reaches them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LeaseApplet {
    Anchor,
    Exec,
    Hold,
    Segment,
}

impl LeaseApplet {
    const ALL: [LeaseApplet; 4] = [
        LeaseApplet::Anchor,
        LeaseApplet::Exec,
        LeaseApplet::Hold,
        LeaseApplet::Segment,
    ];

    fn word(self) -> &'static str {
        match self {
            LeaseApplet::Anchor => "lease-anchor",
            LeaseApplet::Exec => "lease-exec",
            LeaseApplet::Hold => "lease-hold",
            LeaseApplet::Segment => "lease-segment",
        }
    }

    fn run(self, args: Vec<OsString>) -> i32 {
        match self {
            LeaseApplet::Anchor => leoctl::lease_anchor(args),
            LeaseApplet::Exec => leoctl::lease_exec(args),
            LeaseApplet::Hold => leoctl::lease_hold(args),
            LeaseApplet::Segment => leoctl::lease_segment(args),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Plan {
    /// Run `applet` with these arguments (`args[0]` is the tool's own name).
    Run(Applet, Vec<OsString>),
    /// Run a lease applet with these arguments (`args[0]` is `leo <word>`).
    Lease(LeaseApplet, Vec<OsString>),
    /// Usage on stdout, exit 0.
    Help,
    /// This message and the usage on stderr, exit 2.
    Refuse(String),
}

fn usage() -> String {
    let mut s =
        String::from("usage: leo <applet> [args...]\n       <applet-name> [args...]\n\napplets:\n");
    for a in Applet::ALL {
        s += &format!("  {:<5} (as `{}`)\n", a.word(), a.tool());
    }
    s += "\nthe remote host's part of a lease (as `leo <word>` only):\n";
    for a in LeaseApplet::ALL {
        s += &format!("  {}\n", a.word());
    }
    s
}

fn plan(mut args: Vec<OsString>) -> Plan {
    let Some(argv0) = args.first() else {
        return Plan::Refuse("no program name (argv[0] is empty)".into());
    };
    let base = Path::new(argv0)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    if let Some(a) = Applet::ALL.into_iter().find(|a| a.tool() == base) {
        let mut v = args;
        v[0] = a.tool().into();
        return Plan::Run(a, v);
    }
    if base != "leo" {
        return Plan::Refuse(format!(
            "unknown program name {:?}: run as leo, leo-rank, leo-shmd or leoctl",
            argv0
        ));
    }
    let Some(word) = args.get(1).and_then(|w| w.to_str()) else {
        return Plan::Refuse("missing applet".into());
    };
    if matches!(word, "--help" | "-h" | "help") {
        return Plan::Help;
    }
    match Applet::ALL.into_iter().find(|a| a.word() == word) {
        Some(a) => {
            let mut v = args.split_off(1);
            v[0] = a.tool().into();
            Plan::Run(a, v)
        }
        None => match LeaseApplet::ALL.into_iter().find(|a| a.word() == word) {
            Some(a) => {
                let mut v = args.split_off(1);
                v[0] = format!("leo {}", a.word()).into();
                Plan::Lease(a, v)
            }
            None => Plan::Refuse(format!("unknown applet {word:?}")),
        },
    }
}

#[allow(clippy::print_stdout, clippy::print_stderr)]
fn main() {
    match plan(std::env::args_os().collect()) {
        Plan::Run(applet, args) => {
            leo_lock::set_holder_name(applet.tool());
            std::process::exit(applet.run(args));
        }
        Plan::Lease(applet, args) => {
            leo_lock::set_holder_name(applet.word());
            std::process::exit(applet.run(args));
        }
        Plan::Help => print!("{}", usage()),
        Plan::Refuse(why) => {
            eprint!("leo: {why}\n{}", usage());
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn os(v: &[&str]) -> Vec<OsString> {
        v.iter().map(OsString::from).collect()
    }

    #[test]
    fn the_name_selects_the_applet() {
        for (argv0, a) in [
            ("leoctl", Applet::Ctl),
            ("/opt/leo/bin/leo-rank", Applet::Rank),
            ("./leo-shmd", Applet::Shmd),
        ] {
            assert_eq!(
                plan(os(&[argv0, "--help", "x"])),
                Plan::Run(a, os(&[a.tool(), "--help", "x"])),
                "{argv0}"
            );
        }
    }

    #[test]
    fn leo_takes_the_applet_from_its_first_argument() {
        for a in Applet::ALL {
            assert_eq!(
                plan(os(&["/bin/leo", a.word(), "-x", "y"])),
                Plan::Run(a, os(&[a.tool(), "-x", "y"]))
            );
        }
    }

    #[test]
    fn the_name_wins_over_the_subcommand_form() {
        // `leoctl ctl status` is leoctl with an unknown command, not a nested form
        assert_eq!(
            plan(os(&["leoctl", "ctl", "status"])),
            Plan::Run(Applet::Ctl, os(&["leoctl", "ctl", "status"]))
        );
        assert_eq!(
            plan(os(&["leo-rank", "shmd"])),
            Plan::Run(Applet::Rank, os(&["leo-rank", "shmd"]))
        );
    }

    #[test]
    fn other_names_are_refused_even_with_a_valid_applet_argument() {
        for argv0 in ["foo", "leo-ctl", "leoctl2", "/x/leo.real", ""] {
            assert!(
                matches!(plan(os(&[argv0, "ctl", "status"])), Plan::Refuse(_)),
                "{argv0}"
            );
        }
        assert!(matches!(plan(vec![]), Plan::Refuse(_)));
    }

    #[test]
    fn leo_alone_or_with_an_unknown_word_is_refused_and_help_is_not() {
        assert!(matches!(plan(os(&["leo"])), Plan::Refuse(_)));
        assert!(matches!(plan(os(&["leo", "bogus"])), Plan::Refuse(_)));
        for h in ["--help", "-h", "help"] {
            assert_eq!(plan(os(&["leo", h])), Plan::Help);
        }
    }

    #[test]
    fn the_lease_applets_are_reached_only_as_words_of_leo() {
        assert_eq!(
            plan(os(&["/bin/leo", "lease-anchor", "--host", "0"])),
            Plan::Lease(
                LeaseApplet::Anchor,
                os(&["leo lease-anchor", "--host", "0"])
            )
        );
        assert_eq!(
            plan(os(&["leo", "lease-exec", "--host", "0", "--", "true"])),
            Plan::Lease(
                LeaseApplet::Exec,
                os(&["leo lease-exec", "--host", "0", "--", "true"])
            )
        );
        // no name selects them, and no other applet's name passes them on
        for argv0 in ["lease-anchor", "/x/lease-exec"] {
            assert!(
                matches!(plan(os(&[argv0, "--host", "0"])), Plan::Refuse(_)),
                "{argv0}"
            );
        }
        assert_eq!(
            plan(os(&["leoctl", "lease-exec"])),
            Plan::Run(Applet::Ctl, os(&["leoctl", "lease-exec"]))
        );
        for word in ["lease-hold", "lease-segment"] {
            assert_eq!(
                plan(os(&["leo", word, "--host", "0"])),
                Plan::Lease(
                    LeaseApplet::ALL
                        .into_iter()
                        .find(|a| a.word() == word)
                        .unwrap(),
                    os(&[&format!("leo {word}"), "--host", "0"])
                )
            );
            assert!(matches!(plan(os(&[word, "--host", "0"])), Plan::Refuse(_)));
        }
        for word in ["lease-anchor", "lease-exec", "lease-hold", "lease-segment"] {
            assert!(usage().contains(word), "{word}");
        }
    }
}
