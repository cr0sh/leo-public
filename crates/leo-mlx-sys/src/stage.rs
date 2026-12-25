//! The bridge of the prefill operator probe's stage marks (cpp/stage.{h,cc}, mlx-patches/0005-stage-hook.patch).

#[cxx::bridge(namespace = "leo")]
pub mod ffi {
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct StageCount {
        name: String,
        count: usize,
    }

    /// What was encoded since the last `stage_finish`.
    #[derive(Debug, Clone)]
    struct StageCounts {
        /// Dispatches issued once more.
        repeated: usize,
        /// Dispatches to repeat that were not, for a raw buffer or an accumulating scatter: "label primitive".
        skipped: Vec<StageCount>,
        /// Dispatches that no mark reached, by primitive.
        unmarked: Vec<StageCount>,
    }

    unsafe extern "C++" {
        include!("leo-mlx-sys/cpp/stage.h");

        type ArrayList = crate::shim::ArrayList;

        /// Installs the hook for this thread's evaluations; `split`: a new encoder wherever the stage changes.
        fn stage_arm(split: bool) -> Result<()>;
        fn stage_disarm();
        /// The next dispatch starts an encoder that waits for every earlier one.
        fn stage_serial() -> Result<()>;
        /// Tags the unscheduled, unmarked GPU primitives that lead to `outputs` as `label`, their dispatches to be
        /// issued `repeats` more times. Returns how many there were.
        fn stage_mark(outputs: &ArrayList, label: &str, repeats: i32) -> Result<usize>;
        /// Before the mark of the stage with these `outputs`: the arrays it reads (scheduled, leaves, the CPU stream's or an
        /// earlier stage's), and in `labels` the stage each comes from ("": none that is known).
        fn stage_inputs(
            outputs: &ArrayList,
            labels: &mut Vec<String>,
        ) -> Result<UniquePtr<ArrayList>>;
        /// Forgets the tags, after a pass, and returns its counts.
        fn stage_finish() -> Result<StageCounts>;
    }
}

pub use ffi::*;
