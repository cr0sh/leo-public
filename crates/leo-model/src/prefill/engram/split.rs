//! Every standalone chunk, including tails. The complete hash and common config determine both
//! gather shapes. Staging (including carry) is strictly a local optimization.
use super::*;

#[cfg(test)]
mod tests;

pub(in crate::prefill) fn enabled(solo: Option<&dyn Collective>) -> bool {
    solo.is_some_and(|comm| comm.size() == 2 && comm.exchanges())
}

#[derive(Clone, Copy)]
pub(super) struct Stripe {
    pub rows: i64,
    pub depth: usize,
}

impl Stripe {
    // Cut each n-gram order approximately in half. Long contiguous ranges keep
    // page sharing low even when the tensors have different file offsets.
    fn owner(self, id: i64, size: usize) -> usize {
        ((id as u128 * (self.depth * size) as u128 / self.rows as u128) % size as u128) as usize
    }

    /// The ids this rank reads itself: with `split`, (its rank, the ranks), the ones it owns, else all.
    pub(super) fn stage_ids<'a>(
        self,
        ids: &'a [i64],
        split: Option<(usize, usize)>,
    ) -> std::borrow::Cow<'a, [i64]> {
        let Some((rank, size)) = split else {
            return ids.into();
        };
        ids.iter()
            .copied()
            .filter(|&id| (0..self.rows).contains(&id) && self.owner(id, size) == rank)
            .collect::<Vec<_>>()
            .into()
    }

    fn plan(self, ids: &[i64], rank: usize, size: usize) -> Result<Plan> {
        ensure!(
            !ids.is_empty() && ids.iter().all(|id| (0..self.rows).contains(id)),
            "invalid Engram row ids"
        );
        // Bound both the take indices and axis 0 of the gathered buffers.
        i32::try_from(ids.len().checked_mul(size).context("Engram gather size")?)?;
        let mut order: Vec<_> = (0..ids.len()).collect();
        order.sort_unstable_by_key(|&i| ids[i]);
        let mut counts = vec![0; size];
        let mut local = Vec::new();
        let mut peer = Vec::new();
        let mut inverse = vec![0; ids.len()];
        for group in order.chunk_by(|&a, &b| ids[a] == ids[b]) {
            let id = ids[group[0]];
            let owner = self.owner(id, size);
            if owner == rank {
                local.push(id);
            } else {
                peer.push(id);
            }
            for &i in group {
                inverse[i] = counts[owner];
            }
            counts[owner] += 1;
        }
        let m = counts.into_iter().max().context("empty Engram group")?;
        for (i, &id) in inverse.iter_mut().zip(ids) {
            *i += self.owner(id, size) as i32 * m;
        }
        Ok(Plan {
            local,
            peer,
            m,
            inverse,
        })
    }

    pub(super) fn read(
        self,
        ids: &[i64],
        comm: &dyn Collective,
        head_dim: i32,
        table: &EngramRows,
        read: impl FnOnce(&[i64]) -> Result<(Array, Array)>,
    ) -> Result<Rows> {
        let Plan {
            mut local,
            peer,
            m,
            inverse,
        } = self.plan(ids, comm.rank(), comm.size())?;
        let (w, s) = if let Some(&last) = local.last() {
            // Padding is ignored by take. Repeat a local row, never a peer's.
            local.resize(m as usize, last);
            read(&local)?
        } else {
            (
                Array::from_slice(&vec![0u8; m as usize * head_dim as usize], &[m, head_dim]),
                Array::from_slice(
                    &vec![0f32; m as usize * (head_dim / 32) as usize],
                    &[m, head_dim / 32],
                ),
            )
        };
        // Submit separately with the row op, before the half's other
        // collectives. Lazy siblings alone do not define CPU FIFO issue order.
        let w = comm.all_gather(&w)?;
        async_eval(&[&w])?;
        let s = comm.all_gather(&s)?;
        async_eval(&[&s])?;
        // Peer rows are in rank order, sorted by id within this two-rank group.
        // Retention is a separate submission, not a dependency of the takes.
        table.retain(&peer, (1 - comm.rank()) * m as usize, &w, &s)?;
        Ok(Rows {
            w,
            s,
            index: Some(Array::from_slice(&inverse, &[ids.len() as i32])),
        })
    }
}

struct Plan {
    local: Vec<i64>,
    peer: Vec<i64>,
    m: i32,
    inverse: Vec<i32>,
}

pub(super) struct Rows {
    pub w: Array,
    pub s: Array,
    pub index: Option<Array>,
}

impl Rows {
    // Defer GPU work until the layer actually needs the rows.
    pub(super) fn ordered(&self) -> Result<(Array, Array)> {
        match &self.index {
            Some(i) => Ok((ops::take(&self.w, i, 0)?, ops::take(&self.s, i, 0)?)),
            None => Ok((self.w.clone(), self.s.clone())),
        }
    }
}
