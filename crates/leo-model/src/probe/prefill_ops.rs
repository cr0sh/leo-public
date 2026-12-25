//! `probe prefill-ops`: whole prefill passes with their stages marked (`leo_mlx::tap::stage`). A [`Pass`] says what a
//! run does with the marks: label them in the native timeline, give every stage an encoder of its own, run the halves one
//! after another, or issue a stage's dispatches again. Every pass computes production's bytes. Measurement only; never
//! called by serving.
//!
//! A label is "chunk/half/stage": half `2 i` is layer i's attention (Engram first), `2 i + 1` its MoE.

mod describe;

use std::cell::RefCell;
use std::rc::Rc;

use anyhow::{Result, ensure};
use leo_mlx::stage::{Marks, StageCounts};
use leo_mlx::tap::{self, Build, Tap};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, graph, ops};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::cache::{Grown, empty};
use crate::{Cache, Config};
use describe::Describe;
pub use describe::{Described, Weights};

/// What a pass does with the marks.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Pass {
    /// A new encoder wherever the stage changes.
    pub split: bool,
    /// Every half starts when all the GPU work before it has ended: no two chunks run at the same time.
    pub serial: bool,
    /// A stage whose dispatches are issued this many more times, in every layer.
    pub repeat: Option<(String, i32)>,
}

/// What a pass left besides its cache.
pub struct Seen {
    pub counts: StageCounts,
    /// The labels marked, in build order.
    pub labels: Vec<String>,
    /// Every chunk's final residual, bf16 [1, rows, hc, dim].
    pub residuals: Vec<Array>,
    /// What every stage reads and writes, when asked for.
    pub described: Vec<Described>,
}

#[derive(Default)]
struct Log {
    labels: Vec<String>,
    residuals: Vec<Array>,
}

struct StageTap {
    marks: Rc<Marks>,
    pass: Pass,
    describe: Option<Rc<RefCell<Describe>>>,
    at: (usize, usize),
    log: Rc<RefCell<Log>>,
}

impl Tap for StageTap {
    fn kernel(
        &mut self,
        kernel: &MetalKernel,
        args: &KernelCall<'_>,
        build: &mut Build<'_>,
    ) -> Result<Vec<Array>> {
        // A second run of such a kernel adds to the first one's result.
        ensure!(
            !kernel.atomic_outputs(),
            "{}: atomic outputs in a marked prefill",
            kernel.name()
        );
        build(args)
    }

    fn half(&mut self, chunk: usize, half: usize) {
        self.at = (chunk, half);
        if self.pass.serial {
            // Armed as long as this tap is, so it cannot fail.
            let _ = self.marks.serial();
        }
    }

    fn stage(&mut self, name: &'static str, outputs: &[&Array]) -> Result<()> {
        let (chunk, half) = self.at;
        let label = format!("{chunk}/{half}/{name}");
        if let Some(d) = &self.describe {
            d.borrow_mut().stage(&self.marks, self.at, name, outputs)?;
        }
        let repeats = match &self.pass.repeat {
            Some((stage, n)) if stage == name => *n,
            _ => 0,
        };
        self.marks.mark(outputs, &label, repeats)?;
        self.log.borrow_mut().labels.push(label);
        Ok(())
    }

    fn root(&mut self, name: &str, value: &mut Array) -> Result<()> {
        if name == "residual" {
            self.log.borrow_mut().residuals.push(value.clone());
        }
        Ok(())
    }
}

/// Runs one prefill `f` under `pass`. `describe` also takes what every stage reads and writes from the graph; it keeps
/// some arrays alive that production frees.
pub fn run_marked<T>(
    pass: &Pass,
    describe: Option<&Weights>,
    f: impl FnOnce() -> Result<T>,
) -> Result<(T, Seen)> {
    let marks = Rc::new(Marks::arm(pass.split)?);
    let log = Rc::new(RefCell::new(Log::default()));
    let describe = describe.map(|w| Rc::new(RefCell::new(Describe::new(w))));
    let guard = tap::arm(StageTap {
        marks: marks.clone(),
        pass: pass.clone(),
        describe: describe.clone(),
        at: (0, 0),
        log: log.clone(),
    })?;
    let out = f();
    drop(guard);
    let out = out?;
    leo_mlx::synchronize()?;
    let log = log.take();
    if let Some((stage, _)) = &pass.repeat {
        ensure!(marked(&log.labels, stage), "no stage {stage} in this pass");
    }
    let seen = Seen {
        counts: marks.finish()?,
        labels: log.labels,
        residuals: log.residuals,
        described: describe.map_or(Ok(Vec::new()), |d| d.borrow_mut().finish())?,
    };
    Ok((out, seen))
}

/// Whether one of `labels` is of `stage`.
pub fn marked(labels: &[String], stage: &str) -> bool {
    let of = |l: &String| l.rsplit('/').next() == Some(stage);
    labels.iter().any(of)
}

/// `cache` as a prefix-cache hit restores it: the compressed rows and index keys only. Its position must lie on every
/// layer's compress ratio.
pub fn global_only(cache: &Cache) -> Result<Cache> {
    let mut out = cache.clone();
    for (i, l) in out.layers.iter_mut().enumerate() {
        ensure!(
            l.pend_kv.shape()[1] == 0 && l.pend_gate.shape()[1] == 0,
            "layer {i}: pending compressor rows at {}",
            l.offset
        );
        let mut window = l.window.shape();
        window[1] = 0;
        l.window = empty(&window, l.window.dtype());
        l.history = empty(&[1, 0], l.history.dtype());
        l.kv = Grown::new(l.kv.view().clone());
        l.index_k = Grown::new(l.index_k.view().clone());
    }
    Ok(out)
}

/// sha256 of the arrays' shapes and bytes, in order. Evaluates them.
pub fn digest<'a>(arrays: impl IntoIterator<Item = &'a Array>) -> Result<[u8; 32]> {
    let mut h = Sha256::new();
    for a in arrays {
        h.update(format!("{:?}{:?}", a.dtype(), a.shape()));
        if !a.shape().contains(&0) {
            h.update(graph::read_bytes(a)?);
        }
    }
    Ok(h.finalize().into())
}

/// Whether two lists of arrays have the same shapes, types and bits. Compared on the GPU.
pub fn same_bits(a: &[Array], b: &[Array]) -> Result<bool> {
    let alike = |(a, b): (&Array, &Array)| a.shape() == b.shape() && a.dtype() == b.dtype();
    if a.len() != b.len() || !a.iter().zip(b).all(alike) {
        return Ok(false);
    }
    let mut equal = Vec::new();
    for (a, b) in a.iter().zip(b) {
        let (shape, size) = (a.shape(), a.dtype().size() as i32);
        if shape.contains(&0) {
            continue;
        }
        let words = shape.last().is_some_and(|d| d * size % 4 == 0);
        let bits = if words { Dtype::U32 } else { Dtype::U8 };
        let axes: Vec<i32> = (0..shape.len() as i32).collect();
        let same = ops::equal(&ops::view(a, bits)?, &ops::view(b, bits)?)?;
        equal.push(ops::all(&same, &axes, false)?);
    }
    leo_mlx::eval(&equal.iter().collect::<Vec<_>>())?;
    for e in &equal {
        if !e.to_vec::<bool>()?[0] {
            return Ok(false);
        }
    }
    Ok(true)
}

/// All of a cache's slots.
pub fn slots(cache: &Cache) -> Vec<Array> {
    cache.layers.iter().flat_map(|l| l.slots()).collect()
}

/// Each layer's kind, for the report: its compress ratio and what else its attention half does.
pub fn layer_types(cfg: &Config) -> Vec<Value> {
    let candidate = cfg.candidate_source_layer();
    (0..cfg.n_layers())
        .map(|l| {
            json!({
                "layer": l,
                "ratio": cfg.compress_ratio(l),
                "kv_source": cfg.kv_source_layers().contains(&l),
                "index_source": cfg.index_source_layers().contains(&l),
                "candidate_source": candidate == Some(l),
                "engram": cfg.engram_layers().contains(&l),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests;
