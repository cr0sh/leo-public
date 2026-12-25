//! The `leo` executable's dispatch, end to end: the subcommand form and the alias form give the same bytes, the
//! tools keep their clap output (a `--version` is an error, exit 2), and a foreign name is refused.

mod common;

use std::os::unix::process::CommandExt;
use std::process::{Command, Output};

fn leo(args: &[&str]) -> Output {
    Command::new(common::LEO).args(args).output().unwrap()
}

fn named(name: &str, args: &[&str]) -> Output {
    Command::new(common::LEO)
        .arg0(name)
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn subcommand_and_name_forms_print_the_same_help() {
    for (word, tool) in [
        ("shmd", "leo-shmd"),
        ("ctl", "leoctl"),
        ("rank", "leo-rank"),
    ] {
        let by_word = leo(&[word, "--help"]);
        let by_name = named(tool, &["--help"]);
        let by_alias = Command::new(common::alias(tool))
            .arg("--help")
            .output()
            .unwrap();
        assert!(by_word.status.success(), "{word}");
        assert!(!by_word.stdout.is_empty(), "{word}");
        assert_eq!(by_word.stdout, by_name.stdout, "{word}");
        assert_eq!(by_word.stdout, by_alias.stdout, "{word}");
        // the usage line names the tool, not `leo`
        assert!(
            String::from_utf8_lossy(&by_word.stdout).contains(tool),
            "{word}"
        );
    }
}

#[test]
fn leoctl_version_is_a_usage_error() {
    let o = named("leoctl", &["--version"]);
    assert_eq!(o.status.code(), Some(2));
    assert_eq!(
        String::from_utf8_lossy(&o.stderr),
        "error: unexpected argument '--version' found\n\nUsage: leoctl [OPTIONS] <COMMAND>\n\nFor more information, try '--help'.\n"
    );
    assert!(o.stdout.is_empty());
    assert_eq!(leo(&["ctl", "--version"]).stderr, o.stderr);
}

#[test]
fn the_name_beats_the_subcommand_form() {
    let o = named("leoctl", &["ctl", "status"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("unrecognized subcommand 'ctl'"));
}

#[test]
fn unknown_names_and_applets_are_refused() {
    let o = named("leo-other", &["ctl", "--help"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(o.stdout.is_empty());
    assert!(String::from_utf8_lossy(&o.stderr).contains("unknown program name"));
    for args in [&["bogus"][..], &[][..]] {
        let o = leo(args);
        assert_eq!(o.status.code(), Some(2), "{args:?}");
        assert!(String::from_utf8_lossy(&o.stderr).contains("usage: leo"));
    }
    let o = leo(&["--help"]);
    assert!(o.status.success());
    assert!(String::from_utf8_lossy(&o.stdout).contains("usage: leo"));
}
