//! Populate immutable derived test inputs outside per-test time limits. No GPU work.
fn main() -> anyhow::Result<()> {
    leo_model::fixtures::prepare()
}
