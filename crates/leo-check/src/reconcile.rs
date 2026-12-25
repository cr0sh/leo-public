//! Coverage reconciliation: every test of the manifest occurs exactly once in the results, ignored in a result iff
//! ignored in the manifest, nothing outside the manifest. A non-zero exit needs a failed, missing or refused test.
//! A refusal explains an exit but never counts as coverage.

use crate::logfile::Outcome;
use std::collections::{BTreeMap, BTreeSet};

/// One test the manifest expects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Expected {
    pub key: String,
    pub name: String,
    pub ignored: bool,
    pub doc: bool,
}

/// One result: which host ran it, the binary key, the test and its outcome.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Result {
    pub host: String,
    pub key: String,
    pub name: String,
    pub outcome: Outcome,
}

/// One test process's end.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Exit {
    pub host: String,
    pub key: String,
    pub unit: String,
    /// The tests it was given.
    pub names: Vec<String>,
    pub code: i32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Coverage {
    pub total: usize,
    pub ignored: usize,
    pub doctests: usize,
    pub passed: usize,
    pub failed: Vec<(String, String, String)>,
    pub refused: Vec<(String, String)>,
    pub missing: Vec<(String, String)>,
    pub duplicate: Vec<(String, String)>,
    pub unexpected: Vec<(String, String)>,
    pub mismatched: Vec<(String, String, String)>,
    /// Processes that exited non-zero with no failed, missing or refused test.
    pub unexplained: Vec<String>,
    /// Tests not run because of a named failure (e.g. a remote share whose stop is unconfirmed), taken out of
    /// `missing` by [`Coverage::withhold`]: (why, tests).
    pub withheld: Option<(String, Vec<(String, String)>)>,
    /// For a missing test whose process ran: that process (`<unit> on <host> exited <code>`).
    pub missing_from: BTreeMap<(String, String), String>,
}

pub fn reconcile(expected: &[Expected], results: &[Result], exits: &[Exit]) -> Coverage {
    let mut c = Coverage {
        total: expected.len(),
        ignored: expected.iter().filter(|e| e.ignored).count(),
        doctests: expected.iter().filter(|e| e.doc).count(),
        ..Coverage::default()
    };
    let mut seen: BTreeMap<(&str, &str), Vec<&Result>> = BTreeMap::new();
    for r in results {
        seen.entry((&r.key, &r.name)).or_default().push(r);
    }
    let mut want: BTreeSet<(&str, &str)> = BTreeSet::new();
    for e in expected {
        want.insert((&e.key, &e.name));
        match seen
            .get(&(e.key.as_str(), e.name.as_str()))
            .map(Vec::as_slice)
        {
            None | Some([]) => c.missing.push((e.key.clone(), e.name.clone())),
            Some([r]) => {
                if (r.outcome == Outcome::Ignored) != e.ignored {
                    c.mismatched
                        .push((e.key.clone(), e.name.clone(), r.outcome.word().into()));
                } else if r.outcome == Outcome::Failed {
                    c.failed
                        .push((r.host.clone(), e.key.clone(), e.name.clone()));
                } else if r.outcome == Outcome::Refused {
                    c.refused.push((e.key.clone(), e.name.clone()));
                } else if r.outcome == Outcome::Ok {
                    c.passed += 1;
                }
            }
            Some(_) => c.duplicate.push((e.key.clone(), e.name.clone())),
        }
    }
    for (k, _) in seen.iter().filter(|(k, _)| !want.contains(*k)) {
        c.unexpected.push((k.0.to_string(), k.1.to_string()));
    }
    let failed: BTreeSet<(&str, &str)> = results
        .iter()
        .filter(|r| r.outcome == Outcome::Failed)
        .map(|r| (r.key.as_str(), r.name.as_str()))
        .collect();
    let missing: BTreeSet<(&str, &str)> = c
        .missing
        .iter()
        .map(|(k, n)| (k.as_str(), n.as_str()))
        .collect();
    for x in exits.iter().filter(|x| x.code != 0) {
        let explained = x.names.iter().any(|n| {
            failed.contains(&(x.key.as_str(), n.as_str()))
                || missing.contains(&(x.key.as_str(), n.as_str()))
                || (x.code == leo_lock::test_gpu::REFUSED
                    && matches!(seen.get(&(x.key.as_str(), n.as_str())).map(Vec::as_slice),
                        Some([r]) if r.outcome == Outcome::Refused && r.host == x.host))
        });
        if !explained {
            c.unexplained.push(format!(
                "{} on {} exited {} with no failed or missing test",
                x.unit, x.host, x.code
            ));
        }
    }
    for x in exits {
        for n in &x.names {
            let k = (x.key.clone(), n.clone());
            if missing.contains(&(k.0.as_str(), k.1.as_str())) {
                c.missing_from
                    .insert(k, format!("{} on {} exited {}", x.unit, x.host, x.code));
            }
        }
    }
    c
}

impl Coverage {
    /// Attributes the missing tests among `tests` to `why`: they are listed as not run for that reason instead of as
    /// missing. The coverage stays incomplete.
    pub fn withhold(&mut self, tests: &BTreeSet<(String, String)>, why: &str) {
        let (gone, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut self.missing)
            .into_iter()
            .partition(|t| tests.contains(t));
        self.missing = rest;
        self.withheld = Some((why.to_string(), gone));
    }

    /// Whether every test ran once with the expected status, none failed, and every exit is explained.
    pub fn ok(&self) -> bool {
        self.failed.is_empty() && self.complete()
    }

    /// Whether the results cover the manifest exactly (failures aside).
    pub fn complete(&self) -> bool {
        self.refused.is_empty() && self.accounted_for()
    }

    /// Every result accounted for, including explicit memory refusals.
    pub(crate) fn accounted_for(&self) -> bool {
        self.missing.is_empty()
            && self.withheld.is_none()
            && self.duplicate.is_empty()
            && self.unexpected.is_empty()
            && self.mismatched.is_empty()
            && self.unexplained.is_empty()
    }

    /// The coverage line, then one line per problem (at most 20 of each kind).
    pub fn lines(&self) -> Vec<String> {
        let head = format!(
            "coverage: {} tests ({} ignored, {} doctests) in the manifest",
            self.total, self.ignored, self.doctests
        );
        let counts = format!("{} passed, {} failed", self.passed, self.failed.len());
        let mut v = Vec::new();
        if self.complete() {
            v.push(format!("{head}, each run once: {counts}"));
        } else {
            let mut withheld = match &self.withheld {
                Some((why, t)) => format!("{} not run ({why}), ", t.len()),
                None => String::new(),
            };
            if !self.refused.is_empty() {
                withheld.push_str(&format!(
                    "{} not run (insufficient memory), ",
                    self.refused.len()
                ));
            }
            v.push(format!(
                "{head}, NOT each run once: {counts}; {withheld}{} missing, {} duplicate, {} unexpected, {} status \
                 mismatches, {} unexplained exits",
                self.missing.len(),
                self.duplicate.len(),
                self.unexpected.len(),
                self.mismatched.len(),
                self.unexplained.len()
            ));
        }
        let cap = |v: &mut Vec<String>, items: Vec<String>| {
            let n = items.len();
            v.extend(items.into_iter().take(20));
            if n > 20 {
                v.push(format!("  ... and {} more", n - 20));
            }
        };
        cap(
            &mut v,
            self.failed
                .iter()
                .map(|(h, k, n)| format!("  failed on {h}: {k} {n}"))
                .collect(),
        );
        cap(
            &mut v,
            self.refused
                .iter()
                .map(|(k, n)| format!("  not run (insufficient memory): {k} {n}"))
                .collect(),
        );
        if let Some((why, t)) = &self.withheld {
            cap(
                &mut v,
                t.iter()
                    .map(|(k, n)| format!("  not run ({why}): {k} {n}"))
                    .collect(),
            );
        }
        cap(
            &mut v,
            self.missing
                .iter()
                .map(
                    |(k, n)| match self.missing_from.get(&(k.clone(), n.clone())) {
                        Some(p) => format!("  missing: {k} {n} ({p})"),
                        None => format!("  missing: {k} {n}"),
                    },
                )
                .collect(),
        );
        cap(
            &mut v,
            self.duplicate
                .iter()
                .map(|(k, n)| format!("  run more than once: {k} {n}"))
                .collect(),
        );
        cap(
            &mut v,
            self.unexpected
                .iter()
                .map(|(k, n)| format!("  not in the manifest: {k} {n}"))
                .collect(),
        );
        cap(
            &mut v,
            self.mismatched
                .iter()
                .map(|(k, n, o)| format!("  status mismatch: {k} {n} was {o}"))
                .collect(),
        );
        cap(
            &mut v,
            self.unexplained.iter().map(|s| format!("  {s}")).collect(),
        );
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exp(name: &str, ignored: bool) -> Expected {
        Expected {
            key: "p/lib/p".into(),
            name: name.into(),
            ignored,
            doc: false,
        }
    }
    fn res(name: &str, o: Outcome) -> Result {
        Result {
            host: "host-b".into(),
            key: "p/lib/p".into(),
            name: name.into(),
            outcome: o,
        }
    }

    #[test]
    fn a_complete_run() {
        let e = [
            exp("a", false),
            exp("b", true),
            Expected {
                doc: true,
                ..exp("d", false)
            },
        ];
        let r = [
            res("a", Outcome::Ok),
            res("b", Outcome::Ignored),
            res("d", Outcome::Ok),
        ];
        let c = reconcile(&e, &r, &[]);
        assert!(c.ok(), "{c:?}");
        assert_eq!(
            c.lines(),
            [
                "coverage: 3 tests (1 ignored, 1 doctests) in the manifest, each run once: 2 passed, 0 failed"
            ]
        );
    }

    #[test]
    fn every_kind_of_problem_fails() {
        let e = [
            exp("miss", false),
            exp("dup", false),
            exp("ig", true),
            exp("bad", false),
            exp("not-ig", false),
        ];
        let r = [
            res("dup", Outcome::Ok),
            res("dup", Outcome::Ok),
            res("ig", Outcome::Ok),
            res("bad", Outcome::Failed),
            res("not-ig", Outcome::Ignored),
            res("extra", Outcome::Ok),
        ];
        let c = reconcile(&e, &r, &[]);
        assert!(!c.ok() && !c.complete());
        assert_eq!(c.missing.len(), 1);
        assert_eq!(c.duplicate.len(), 1);
        assert_eq!(c.mismatched.len(), 2);
        assert_eq!(c.unexpected, [("p/lib/p".to_string(), "extra".to_string())]);
        assert_eq!(c.failed.len(), 1);
        let l = c.lines();
        assert!(l[0].contains("NOT each run once"), "{l:?}");
        assert!(
            l.iter().any(|x| x == "  failed on host-b: p/lib/p bad"),
            "{l:?}"
        );
    }

    #[test]
    fn withheld_tests_are_attributed_not_just_missing() {
        let e = [exp("a", false), exp("b", false), exp("c", false)];
        let mut c = reconcile(&e, &[res("a", Outcome::Ok)], &[]);
        let t: BTreeSet<(String, String)> = [("p/lib/p".to_string(), "b".to_string())].into();
        c.withhold(&t, "host-a's stop is unconfirmed");
        assert!(!c.complete());
        let l = c.lines();
        assert!(
            l[0].contains("1 not run (host-a's stop is unconfirmed), 1 missing"),
            "{l:?}"
        );
        assert!(
            l.contains(&"  not run (host-a's stop is unconfirmed): p/lib/p b".to_string()),
            "{l:?}"
        );
        assert!(l.contains(&"  missing: p/lib/p c".to_string()), "{l:?}");
    }
    #[test]
    fn a_failure_alone_is_complete_but_not_ok() {
        let c = reconcile(&[exp("a", false)], &[res("a", Outcome::Failed)], &[]);
        assert!(c.complete() && !c.ok());
    }

    #[test]
    fn a_non_zero_exit_needs_a_reason() {
        let e = [exp("a", false)];
        let x = |code| Exit {
            host: "host-a".into(),
            key: "p/lib/p".into(),
            unit: "u".into(),
            names: vec!["a".into()],
            code,
        };
        assert!(reconcile(&e, &[res("a", Outcome::Ok)], &[x(0)]).ok());
        let c = reconcile(&e, &[res("a", Outcome::Ok)], &[x(101)]);
        assert_eq!(c.unexplained.len(), 1);
        assert!(!c.complete());
        let c = reconcile(&e, &[res("a", Outcome::Failed)], &[x(101)]);
        assert!(c.unexplained.is_empty());
        let c = reconcile(&e, &[], &[x(134)]);
        assert!(c.unexplained.is_empty() && c.missing.len() == 1);
        // a missing test names the process that should have run it
        assert!(
            c.lines()
                .contains(&"  missing: p/lib/p a (u on host-a exited 134)".to_string()),
            "{:?}",
            c.lines()
        );
    }
}
