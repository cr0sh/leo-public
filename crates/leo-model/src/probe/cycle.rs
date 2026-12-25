//! The inputs of a live DSpark cycle's next block, for `probe decode-ops`.

use anyhow::Result;
use leo_mlx::eval;

use crate::{
    Cache, Model,
    dspark::{Cycle, ProbeInputs},
};

/// The inputs of one verify and of the draft it prepares.
pub struct Snapshot {
    pub depth: usize,
    pub rows: usize,
    pub draft_rows: usize,
    pub pos: u32,
    pub ids: Vec<u32>,
    pub(crate) inputs: ProbeInputs,
    pub(crate) cache: Cache,
}

/// (Depth of the block verified, verify rows, next draft rows) of the next cycle, without copying the cache.
pub fn next_class(cycle: &Cycle, model: &Model, cache: &Cache) -> Result<(usize, usize, usize)> {
    let input = cycle.probe_inputs(model, cache, 1)?;
    Ok((input.depth(), input.rows(), input.draft_rows()))
}

/// The next block, without advancing the request.
pub fn next_block(cycle: &Cycle, model: &Model, cache: &Cache) -> Result<Snapshot> {
    let inputs = cycle.probe_inputs(model, cache, 1)?;
    Ok(Snapshot {
        depth: inputs.depth(),
        rows: inputs.rows(),
        draft_rows: inputs.draft_rows(),
        pos: crate::decode::position(cache)?.try_into()?,
        ids: inputs.ids()?,
        inputs,
        cache: fork_cache(cache, true)?,
    })
}

/// A cache whose next append runs as the live one's: `Cache::clone` drops the growth chains, and the first append would
/// then copy the whole prefix (`Grown::probe_fork`).
pub(crate) fn fork_cache(cache: &Cache, own_current: bool) -> Result<Cache> {
    let mut fork = cache.clone();
    for (dst, src) in fork.layers.iter_mut().zip(&cache.layers) {
        dst.kv = src.kv.probe_fork(own_current)?;
        dst.index_k = src.index_k.probe_fork(own_current)?;
    }
    let buffers: Vec<_> = fork
        .layers
        .iter()
        .flat_map(|l| l.kv.probe_buffers().chain(l.index_k.probe_buffers()))
        .collect();
    eval(&buffers)?;
    Ok(fork)
}
