//! The Engram rows of B streams at once, for the batched decode step (R_i = 1) and the ragged verify.
//!
//! Each stream's ids are hashed after its own history, never across streams. Then every table reads the N = Σ R_i
//! rows' entries in one row op on the streams' joined ids. That op advises the pages of the entries it takes from the
//! file, so the hash here (`Engram::hash_only`) advises nothing.
//!
//! Hash, join and row reads all run on MLX's CPU stream, and the GPU waits for them only where it uses their output:
//! at the decoding of a table's rows, which stays lazy until that table's layer. MLX signals one event per evaluation
//! and stream, after the evaluation's last task, so each table is an evaluation of its own: the first Engram layer
//! waits for its own rows, not for the later tables'.

use anyhow::{Result, ensure};
use leo_mlx::{Array, async_eval, ops};

use crate::decode::engram::decode_rows;
use crate::dspark::verify::engram::EngramBlock;
use crate::{Cache, Model};

/// The hash of stream i's ids `ids[i]` (u32 [R_i], R_i >= 1, lazy) after the history of `caches[i]` (layer 0's slot 6,
/// [1, 0] in a fresh cache) for every stream -> (the new histories i64 [1, D], the rows of the N = Σ R_i ids in stream
/// order). The caches are only read. Each stream's history and rows are those of `dspark::verify::engram::prepare`
/// alone. Submitted to evaluation; nothing waits.
pub(crate) fn prepare(
    m: &Model,
    ids: &[Array],
    caches: &[&mut Cache],
) -> Result<(Vec<Array>, EngramBlock)> {
    let e = &m.engram;
    ensure!(
        !ids.is_empty() && ids.len() == caches.len(),
        "Engram rows of {} streams on {} caches",
        ids.len(),
        caches.len()
    );
    let fresh = Array::from_slice(&vec![-1i64; e.depth], &[1, i32::try_from(e.depth)?]);
    let mut histories = Vec::with_capacity(ids.len());
    let mut hashed: Vec<Vec<Array>> = vec![Vec::with_capacity(ids.len()); e.tables.len()];
    let mut n = 0;
    for (ids, c) in ids.iter().zip(caches) {
        let s = ids.shape();
        ensure!(
            s.len() == 1 && s[0] >= 1,
            "Engram block ids {s:?}, expected [R]"
        );
        n += s[0];
        let history = &c.layers[0].history;
        let history = if history.shape().last() == Some(&0) {
            &fresh
        } else {
            history
        };
        let (next, entries) = e.hash_only.call(&ops::reshape(ids, &[1, s[0]])?, history)?;
        histories.push(next);
        for (all, entries) in hashed.iter_mut().zip(entries) {
            all.push(entries);
        }
    }
    let mut rows = Vec::with_capacity(hashed.len());
    for (i, (entries, table)) in hashed.iter().zip(e.tables.iter()).enumerate() {
        let (w, s) = table.call_joined(&entries.iter().collect::<Vec<_>>())?;
        let mut submit = vec![&w, &s];
        if i == 0 {
            submit.extend(&histories);
        }
        async_eval(&submit)?;
        rows.push(ops::reshape(&decode_rows(&w, &s)?, &[n, -1])?);
    }
    Ok((histories, EngramBlock { rows, ahead: None }))
}

#[cfg(test)]
mod tests;
