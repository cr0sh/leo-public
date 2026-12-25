//! `leo-check`: GPU test dispatch for the routine and long checks and focused runs.
//! Internal only: tools/install.sh installs `--bin leo`. The integration tests in crates/leo/tests
//! reach it as `CARGO_BIN_EXE_leo-check`. Its `leoctl` applet admits the routine peer share and
//! focused runs with this build's code; the installed tools verify the grant.

fn main() {
    leo_check::main_with(leoctl::run_check)
}
