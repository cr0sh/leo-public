//! Model fixtures shared by the lib tests: the reduced model's plain (`Model::load`) variant, loaded once per
//! test binary. The reference variant (full head, whole-wkv Engram) is `dspark::verify::tests::model()`; a test
//! uses the one its references were recorded with and never swaps them.
//!
//! Lock order: take `leo_mlx::test::gpu_lock()` first, then [`plain`].
//!
//! The reduced model holds no vision router bias (`ffn.gate.bias_vl`), so image row spans are refused on it; a test
//! that prefills spans sets a synthetic one for its duration with [`with_bias_vl`].

use std::ops::{Deref, DerefMut};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};

use leo_mlx::Array;

use crate::{Model, fixtures::Weights};

/// The reduced model's directory ([`leo_paths::reduced_model`]).
pub(crate) fn reduced_dir() -> PathBuf {
    leo_paths::reduced_model()
}

/// Both model variants share the mapping. Each MLX array keeps its own reference to it.
pub(crate) fn shards() -> &'static Weights {
    static ALL: OnceLock<Weights> = OnceLock::new();
    ALL.get_or_init(|| Weights::reduced().unwrap())
}

/// The reduced model as rank `rank` of 2, for the two-rank tests, which run each rank in its own process: both ranks
/// hold the same shard (rank 1's) and their own half of the head. The layers repeat the weights of layers 0 and 1
/// ([`Weights::reduced_repeated`]). Loaded on the calling thread (MLX streams are per thread), every weight evaluated.
pub(crate) fn plain_rank(rank: usize) -> Model {
    let m = Weights::reduced_repeated().unwrap().model(rank).unwrap();
    leo_mlx::eval(&crate::dspark::verify::tests::model_arrays(&m)).unwrap();
    m
}

/// The reduced model, rank 1 of 2, as `Model::load` builds it (split head and Engram). Loaded once per test
/// binary; take `gpu_lock()` before it.
pub(crate) fn plain() -> MutexGuard<'static, Model> {
    static MODEL: OnceLock<Mutex<Model>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let m = shards().model(1).unwrap();
            // MLX streams are per thread: an array left lazy here evaluates only on the loading thread, and the
            // tests that use the model run on others. So every weight is evaluated now.
            leo_mlx::eval(&crate::dspark::verify::tests::model_arrays(&m)).unwrap();
            Mutex::new(m)
        })
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// The synthetic vision router bias [`with_bias_vl`] sets on every layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum BiasVl {
    /// The layer's own `gate_bias`: image rows select their experts as text rows do, so a prefill with spans keeps
    /// the bytes it had before image rows had their own bias.
    Same,
    /// `gate_bias` + 1e3 on these experts (top-k many, distinct): every image row selects exactly them, in every
    /// layer (their order within the row follows the scores).
    Forced(Vec<u32>),
}

/// The model with a synthetic `ffn.gate.bias_vl` on every layer, until it drops: then every layer has none again
/// (also when a test panics, as drop runs on unwind). Derefs to the model.
pub(crate) struct BiasVlGuard<'a>(&'a mut Model);

impl Deref for BiasVlGuard<'_> {
    type Target = Model;
    fn deref(&self) -> &Model {
        self.0
    }
}

impl DerefMut for BiasVlGuard<'_> {
    fn deref_mut(&mut self) -> &mut Model {
        self.0
    }
}

impl Drop for BiasVlGuard<'_> {
    fn drop(&mut self) {
        for l in &mut self.0.layers {
            l.ffn.gate_bias_vl = None;
        }
    }
}

/// Sets every layer's `ffn.gate.bias_vl` of `m` (a model without one: [`plain`], `dspark::verify::tests::model`)
/// to `kind`'s, evaluated, for as long as the guard lives:
/// `let mut g = plain(); let m = with_bias_vl(&mut g, &BiasVl::Same);` and then `&*m` is the `&Model`.
pub(crate) fn with_bias_vl<'a>(m: &'a mut Model, kind: &BiasVl) -> BiasVlGuard<'a> {
    let (ne, k) = (
        m.cfg.text_config.n_routed_experts,
        m.cfg.text_config.num_experts_per_tok,
    );
    if let BiasVl::Forced(s) = kind {
        let mut sorted = s.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert!(
            sorted.len() == k && s.len() == k && sorted.iter().all(|&e| (e as usize) < ne),
            "forced experts {s:?}: {k} distinct ids below {ne}"
        );
    }
    for l in &mut m.layers {
        assert!(
            l.ffn.gate_bias_vl.is_none(),
            "the model already has a bias_vl"
        );
        let b = match kind {
            BiasVl::Same => l.ffn.gate_bias.clone(),
            BiasVl::Forced(s) => {
                let mut v = l.ffn.gate_bias.to_vec::<f32>().unwrap();
                for &e in s {
                    v[e as usize] += 1e3;
                }
                Array::from_slice(&v, &[ne as i32])
            }
        };
        leo_mlx::eval(&[&b]).unwrap();
        l.ffn.gate_bias_vl = Some(b);
    }
    BiasVlGuard(m)
}
