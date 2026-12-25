//! Shared fixtures and engine channels for integration tests.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use leo_engine::control::{Conn, MemoryReport, Recv, Report};
use leo_engine::{Control, EngineHandle, Inbox, Ledger, MemoryGuard};
use leo_model::dspark::draft::Draft;
use leo_model::fixtures::Weights;
use leo_model::{Config, Model};
use leo_weights::{FileWeights, WeightSource};

/// Rank 0's channel for up to `cap` requests at once, whose ledger prices every request at 0 bytes with no floor. The
/// model needs `RankModel::with_idle_memory(0, None, 0)`: the engine samples it when idle.
pub fn open_channel(cap: usize) -> (EngineHandle, Inbox) {
    let ledger = Ledger {
        guard: MemoryGuard {
            available: u64::MAX,
            steady: 0,
            floor: 0,
            fixed: 0,
            per_token: 0,
            calibration: None,
            cache: 0,
            prefix_free: 0,
        },
        kv_per_token: 0,
        context_tokens: usize::MAX,
    };
    leo_engine::channel(NonZeroUsize::new(cap).unwrap(), ledger)
}

/// The next message from rank 0 that is not an idle memory sample; those are answered as rank 1's report thread does.
pub fn recv(conn: &mut Conn) -> Recv<Control> {
    loop {
        match conn.recv().unwrap() {
            Recv::Msg(Control::SampleMemory { id, .. }) => conn
                .send(&Report::Memory(MemoryReport {
                    id,
                    available: u64::MAX,
                    steady: 0,
                    cache: 0,
                    prefix_free: 0,
                }))
                .unwrap(),
            other => return other,
        }
    }
}

pub fn tokenizer_path() -> PathBuf {
    std::env::var_os("LEO_TOKENIZER_JSON")
        .map(PathBuf::from)
        .unwrap_or_else(|| leo_paths::model_meta().join("tokenizer.json"))
}

/// Rank 1 of the reduced target, a draft using the full head, and the two heads.
/// The target starts with the full head; use `half` for decode on `Identity(1, 2)`.
pub struct Fixture {
    pub m: Model,
    pub d: Draft,
    pub half: leo_mlx::Array,
    pub whole: leo_mlx::Array,
}

/// Load both models on the calling thread. Take `gpu_lock()` first.
pub fn target_and_draft(ddir: &Path) -> Fixture {
    let shards = Weights::reduced().unwrap();
    let mut m = shards.model(1).unwrap();
    let half = m.head_half.clone();
    let whole =
        leo_model::load::head_half(&shards.get("language_model.head.weight").unwrap(), 0, 1)
            .unwrap();
    leo_mlx::eval(&[&whole]).unwrap();
    m.head_half = whole.clone();

    let dcfg = Config::from_dir(ddir).unwrap();
    let w = FileWeights::open(ddir).unwrap();
    let d = Draft::load_parts(&w, &dcfg, m.embed.clone(), whole.clone(), 1, 2).unwrap();
    Fixture { m, d, half, whole }
}
