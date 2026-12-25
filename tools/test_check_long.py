"""Unit tests for check-long's source selection and runner-list verification."""

import os
import pathlib
import runpy
import subprocess
import tempfile
import unittest

api = runpy.run_path(str(pathlib.Path(__file__).with_name("check-long-filter.py")))
scan = api["scan"]
filterset = api["filterset"]
by_executable = api["by_executable"]
check_list = api["check_list"]


class CheckLong(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)

    def put(self, rel, source):
        file = self.root / "crates" / rel
        file.parent.mkdir(parents=True, exist_ok=True)
        package = pathlib.Path(rel).parts[0]
        manifest = self.root / "crates" / package / "Cargo.toml"
        if not manifest.exists() and file != manifest:
            manifest.write_text(f'[package]\nname = "{package}"\n')
        file.write_text(source)

    def test_library_and_integration_names_are_exact_and_target_scoped(self):
        self.put("leo-model/src/blocks/tests.rs", '''
mod more {
    #[ignore = "check-long: larger model"]
    /// A doc comment after the marker.
    #[cfg(target_os = "macos")]
    #[test]
    fn big_case() {}
}
''')
        self.put("cpu-lib/tests/round_trip.rs", '''
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = r#"check-long: a long session"#]
async fn big_case() {}
''')
        self.put("cpu-lib/tests/round_trip/vision.rs", '''
#[test]
#[ignore = "check-long: takes longer with a larger input"]
fn big_case() {}
''')
        sel = scan(self.root)
        self.assertEqual(by_executable(sel), {
            "cpu-lib/test/round_trip": ["big_case", "vision::big_case"],
            "leo-model/lib/leo_model": ["blocks::tests::more::big_case"],
        })
        self.assertEqual(filterset(sel),
                         "(binary_id(=cpu-lib::round_trip) & (test(=big_case) | test(=vision::big_case)))"
                         " | (binary_id(=leo-model) & (test(=blocks::tests::more::big_case)))")

    def test_integration_root_owns_a_module_beside_it(self):
        self.put("rank/tests/dspark.rs", "mod replays;\n")
        self.put("rank/tests/replays/mod.rs", '#[test]\n#[ignore = "check-long: full replay"]\nfn replay() {}')
        self.assertEqual(by_executable(scan(self.root)), {"rank/test/dspark": ["replays::replay"]})
        self.put("rank/tests/alternate.rs", '#[path = "replays/mod.rs"]\nmod aliased;\n')
        with self.assertRaisesRegex(ValueError, "ambiguous integration targets"):
            scan(self.root)
    def test_crate_directory_and_package_name_need_not_match(self):
        self.put("dir/Cargo.toml", '[package]\nname = "other"\n[lib]\nname = "other_lib"\n')
        self.put("dir/src/lib.rs", '#[test]\n#[ignore = "check-long: fixture"]\nfn test() {}')
        self.assertEqual(by_executable(scan(self.root)), {"other/lib/other_lib": ["test"]})

    def test_wrapper_reports_missing_nextest_before_taking_locks(self):
        cargo = self.root / "cargo"
        cargo.write_text("#!/bin/sh\nexit 1\n")
        cargo.chmod(0o700)
        script = pathlib.Path(__file__).resolve().with_name("check-long.sh")
        p = subprocess.run(
            ["/bin/bash", str(script)],
            env={**os.environ, "PATH": f"{self.root}:/usr/bin:/bin"},
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(p.returncode, 1)
        self.assertIn("cargo-nextest is required", p.stderr)

    def test_other_ignored_cases_and_documentation_never_select(self):
        self.put("gpu/src/lib.rs", '''
// #[ignore = "check-long: commented out"]
static STRING: &str = r##"#[ignore = "check-long: in a string"]"##;
/* /* nested comment */
#[ignore = "check-long: still commented out"]
*/
#[test]
#[ignore = "hardware only"]
fn two_ranks() {}
#[test]
#[ignore]
fn ignored_without_reason() {}
#[test]
fn quick() {}
''')
        self.assertEqual(scan(self.root), [])
        self.assertEqual(filterset([]), "none()")

    def test_orphan_invalid_and_conditional_markers_fail_closed(self):
        bad = [
            '#[test]\n#[ignore = "check-long: no function"]\nconst A: usize = 1;',
            '#[test]\n#[ignore = "check-long:"]\nfn empty_reason() {}',
            '#[test]\n#[cfg_attr(x, ignore = "check-long: conditional")]\nfn unknown() {}',
            '#[test]\n#[ignore = "check-long: dangling marker"]',
        ]
        for source in bad:
            with self.subTest(source=source):
                self.put("p/src/lib.rs", source)
                with self.assertRaisesRegex(ValueError, "check-long"):
                    scan(self.root)

    def test_same_libtest_name_with_another_ignore_is_ambiguous(self):
        self.put("p/src/lib.rs", '''
#[cfg(a)] mod tests {
    #[test]
    #[ignore = "check-long: exhaustive"]
    fn replay() {}
}
#[cfg(not(a))] mod tests {
    #[test]
    #[ignore = "hardware only"]
    fn replay() {}
}
''')
        with self.assertRaisesRegex(ValueError, "ambiguous check-long test p/lib/p/tests::replay"):
            scan(self.root)

    def test_list_verification_checks_identity_and_ignored_status_not_only_count(self):
        selected = [("p", "lib", "p", "tests::long")]

        def listing(name, ignored=True):
            return {"test-count": 1, "rust-suites": {"p": {"testcases": {
                name: {"ignored": ignored, "filter-match": {"status": "matches"}},
            }}}}

        check_list(selected, listing("tests::long"))
        with self.assertRaisesRegex(ValueError, "selection mismatch"):
            check_list(selected, listing("tests::hardware"))
        with self.assertRaisesRegex(ValueError, "selection mismatch"):
            check_list(selected, listing("tests::long", ignored=False))
        # Nextest includes unselected cases in the top-level count, not in the matches.
        more = listing("tests::long")
        more["test-count"] = 2
        more["rust-suites"]["p"]["testcases"]["tests::other"] = {
            "ignored": True, "filter-match": {"status": "mismatch"},
        }
        check_list(selected, more)


if __name__ == "__main__":
    unittest.main()
