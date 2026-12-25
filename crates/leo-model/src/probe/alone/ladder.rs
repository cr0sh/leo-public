//! What a dispatch and a boundary cost at the prefill's own launches: a chain of K dispatches in one repetition.

use std::collections::HashSet;
use std::rc::Rc;

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, async_eval, ops};
use serde_json::json;

use super::traffic::{Traffic, total};
use super::{Case, bytes, launches};
use crate::Config;

/// Between two dispatches of a chain.
#[derive(Clone, Copy, PartialEq)]
enum Link {
    /// Nothing: they do not depend on each other.
    None,
    /// The second reads the first's output: MLX's barrier.
    Barrier,
    /// The first's encoder ends.
    Encoder,
    /// Its command buffer is committed.
    Buffer,
}

impl Link {
    const ALL: [(Link, &'static str); 4] = [
        (Link::None, "independent"),
        (Link::Barrier, "barrier"),
        (Link::Encoder, "encoder"),
        (Link::Buffer, "buffer"),
    ];

    /// Encoders of a chain of `k`.
    fn encoders(self, k: usize) -> usize {
        match self {
            Link::None | Link::Barrier => 1,
            Link::Encoder | Link::Buffer => k,
        }
    }

    /// `last` for the next dispatch to read.
    fn cut(self, last: Array) -> Result<Array> {
        match self {
            Link::Encoder => ops::encoder_split(&last),
            Link::Buffer => {
                async_eval(&[&last])?;
                Ok(last)
            }
            _ => Ok(last),
        }
    }
}

/// The most a chain reads.
const BYTES: usize = 512 << 20;

/// For every launch of [`launches::launches`]: a dispatch of its grid that does nothing, alone and in chains of 8
/// with every link (`empty`), and a read of the bytes the kernel itself binds, at most 512 MiB, whole and cut into
/// dependent pieces (`read`). The pieces' folds add up to the whole's (checked here). The outputs are a few words: what
/// an intermediate costs is `transit`'s.
pub fn ladder(cfg: &Config, pool: &Array, rows: &[usize]) -> Result<Vec<Case>> {
    let empty = Rc::new(MetalKernel::new(
        "leo_probe_empty",
        &["prev"],
        &["next"],
        "if (all(thread_position_in_grid == uint3(0))) next[0] = prev[0];",
        "",
        true,
        false,
    )?);
    let traffic = Rc::new(Traffic::new()?);
    let mut cases = Vec::new();
    let mut names = HashSet::new();
    for l in launches::launches(cfg, rows)? {
        let (grid, group) = (l.grid, l.threadgroup);
        let mut name = format!("{}@{}", l.kernel, l.rows);
        if !names.insert(name.clone()) {
            // the kernel's second shape
            name = format!("{} {grid:?}@{}", l.kernel, l.rows);
        }
        let meta = |work: &str, link: &str, k: usize, bytes: usize| {
            json!({"launch": name, "kernel": l.kernel, "rows": l.rows, "grid": grid, "group": group, "work": work,
                   "link": link, "k": k, "read_bytes": bytes})
        };
        let seed = Array::from_slice(&[7u32; 16], &[16]);
        for (link, label) in Link::ALL {
            // The dependent chain says whether the cost is linear.
            let lengths: &[usize] = if link == Link::Barrier {
                &[1, 4, 8]
            } else {
                &[8]
            };
            for &k in lengths {
                let empty = empty.clone();
                let mut c = Case::new(
                    format!("{name}/empty/{label}/{k}"),
                    "control",
                    meta("empty", label, k, 0),
                    vec![vec![seed.clone()]],
                    move |_, x, _| {
                        let mut outs: Vec<Array> = Vec::new();
                        for _ in 0..k {
                            let prev = match outs.last() {
                                Some(last) if link != Link::None => link.cut(last.clone())?,
                                _ => x[0].clone(),
                            };
                            outs.extend(empty.call(&KernelCall {
                                inputs: &[&prev],
                                template: &[],
                                grid,
                                threadgroup: group,
                                out_shapes: &[&[16]],
                                out_dtypes: &[Dtype::U32],
                                init_value: None,
                            })?);
                        }
                        // The tag behind the repetition waits for the first of these: the last encoder's.
                        outs.reverse();
                        Ok(outs)
                    },
                )?;
                c.encoders = link.encoders(k);
                cases.push(c);
            }
        }
        let size = l.read_bytes.min(BYTES).next_multiple_of(16 * 8);
        ensure!(size <= bytes(pool), "ladder: a pool of {size} bytes");
        let mut want = None;
        for k in [1, 4, 8] {
            let traffic = traffic.clone();
            let piece = size / 16 / k;
            let case = Case::new(
                format!("{name}/read/barrier/{k}"),
                "control",
                meta("read", "barrier", k, size),
                vec![vec![pool.clone()]],
                move |_, x, tag| {
                    let mut folds: Vec<Array> = Vec::new();
                    for i in 0..k {
                        let dep = folds.last().unwrap_or(tag);
                        let fold = traffic.read_on((grid, group), &x[0], i * piece, piece, dep)?;
                        folds.push(fold);
                    }
                    Ok(folds)
                },
            )?;
            let mut sum = 0u32;
            for fold in case.outputs(0)? {
                sum = sum.wrapping_add(total(&fold)?);
            }
            ensure!(
                *want.get_or_insert(sum) == sum,
                "{}: the pieces' fold is not the whole's",
                case.key
            );
            cases.push(case);
        }
    }
    Ok(cases)
}

#[cfg(test)]
mod tests {
    use super::super::Chain;
    use super::super::tests::check;
    use super::*;

    #[test]
    fn ladders_read_the_same_bytes() -> Result<()> {
        let _g = leo_mlx::test::gpu_lock();
        let cfg = Config::from_dir(&leo_paths::reduced_model())?;
        let chain = Chain::new()?;
        let c = ladder(&cfg, chain.pool(), &[45])?;
        assert_eq!(c.len(), 19 * (3 + 3 + 3));
        let keys: HashSet<_> = c.iter().map(|c| &c.key).collect();
        assert_eq!(keys.len(), c.len(), "a name twice");
        check(&c[..18])
    }
}
