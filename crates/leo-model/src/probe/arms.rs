//! Arms of `probe decode-ops` and `batch-ops`: one verify or draft graph recorded once, then replayed with operators
//! replaced.

mod lean;
mod names;
mod relaunch;
mod skeleton;

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    rc::Rc,
    time::Instant,
};

use anyhow::{Context, Result, bail, ensure};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, TArg, eval, graph, ops, tap};
use leo_tp::{Collective, UnitWindow, all_sum_unit, all_sum_unit_striped, tpc};
use serde::Serialize;
use sha2::{Digest, Sha256};

pub use relaunch::Form;

use super::{
    controls_batch::{Variant, replaced, variant},
    cycle::{Snapshot, fork_cache},
    cycle_batch::BatchBlock,
    step_batch::StepBlock,
    touch::{LOOKAHEAD, touch},
};
use crate::{
    Cache, Model,
    dspark::{ProbeVerify, draft::Draft},
};

/// What the arms run: the block of one request, or of a batched call's streams, or a plain step of several.
#[derive(Clone, Copy)]
pub enum Block<'a> {
    One(&'a Snapshot),
    Batch(&'a BatchBlock<'a>),
    Step(&'a StepBlock<'a>),
}

impl<'a> From<&'a Snapshot> for Block<'a> {
    fn from(s: &'a Snapshot) -> Self {
        Self::One(s)
    }
}

impl<'a> From<&'a BatchBlock<'a>> for Block<'a> {
    fn from(b: &'a BatchBlock<'a>) -> Self {
        Self::Batch(b)
    }
}

impl<'a> From<&'a StepBlock<'a>> for Block<'a> {
    fn from(b: &'a StepBlock<'a>) -> Self {
        Self::Step(b)
    }
}

impl<'a> Block<'a> {
    pub fn one(self) -> Option<&'a Snapshot> {
        match self {
            Self::One(s) => Some(s),
            Self::Batch(_) | Self::Step(_) => None,
        }
    }

    /// Caches for one verify or step.
    pub(super) fn fork(self) -> Result<Vec<Cache>> {
        match self {
            Self::One(s) => Ok(vec![fork_cache(&s.cache, false)?]),
            Self::Batch(b) => b.fork(),
            Self::Step(b) => b.fork(),
        }
    }

    /// Build and queue the verify.
    pub(super) fn verify(
        self,
        m: &Model,
        caches: &mut [Cache],
        comm: &dyn Collective,
    ) -> Result<Vec<ProbeVerify>> {
        match self {
            Self::One(s) => Ok(vec![s.inputs.verify(m, &mut caches[0], comm)?]),
            Self::Batch(b) => b.batch.verify(m, caches, comm),
            Self::Step(_) => bail!("a plain step has no verify"),
        }
    }

    /// Build and queue the draft pass after `verify`.
    pub(super) fn draft(
        self,
        d: &Draft,
        verify: &[ProbeVerify],
        comm: &dyn Collective,
    ) -> Result<Vec<Array>> {
        match self {
            Self::One(s) => s.inputs.draft(d, &verify[0], comm),
            Self::Batch(b) => b.batch.draft(d, verify, comm),
            Self::Step(_) => bail!("a plain step has no draft"),
        }
    }

    /// The cache slots to compare after a verify or step.
    fn slots(self, caches: &[Cache]) -> Result<Vec<Array>> {
        match self {
            Self::One(_) => {
                let layers = caches.iter().flat_map(|c| &c.layers);
                Ok(layers.flat_map(|l| l.slots()).collect())
            }
            Self::Batch(b) => b.written(caches),
            Self::Step(b) => b.written(caches),
        }
    }
}

/// The sampled verify or the draft pass of the same cycle, or a plain step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    Verify,
    Draft,
    Step,
}

/// A boundary to add after a selected operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Insert {
    Empty,
    Encoder,
    Commit,
}

/// A weight that a look-ahead touches, with its scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dense {
    WqB,
    WoA,
    WoB,
}

/// Where a look-ahead is submitted.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Place {
    /// In a command buffer of its own, at the start of layer l for layer l + 1, waiting for nothing.
    Ahead,
    /// In one behind the operator `key` of layer l, whose output it waits for, for layer l + `ahead`.
    After { key: String, ahead: usize },
    /// In the block's, beside the operator `key` of layer l: it waits for what that waits for, for layer l + `ahead`.
    Beside { key: String, ahead: usize },
}

/// What is left of the attention's mix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttentionMix {
    Whole,
    /// No work that only the coefficients need.
    Lean,
    /// Nor the partial sums and the mixed row: the pair reads the recorded ones, and still waits for the layer's input.
    Gone,
    /// No dispatch of its own: every threadgroup of the pair makes the mixed rows and their norms from the layer's input.
    Folded,
}

/// What a look-ahead reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lines {
    /// The weights that the layer will read.
    Next,
    /// The same weights of the layer half the trunk away.
    Other,
    Nothing,
}

/// An intervention on a freshly built block, or a chain of one operator alone on the recorded inputs. A key is
/// `KERNEL#N`, the N-th call of a kernel in its layer, and stands for that call in every layer that has it; or it is the
/// name of an operator ([`Dispatch::op`]) and stands for all its calls.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Arm {
    /// Tapped, nothing replaced.
    Full,
    /// Not tapped.
    Null,
    /// The operators and groups of MLX primitives (`native:KEY#INPUT`) replaced together, each by a copy of its
    /// recorded output. `LAYER:KEY` takes one layer only.
    Loo {
        keys: Vec<String>,
    },
    /// `Loo` with an empty dispatch for every copy besides: it reads nothing and writes a word. It waits for what the copy
    /// waits for; `beside`: the copy does not wait for it, else the copy does, which makes every stubbed call a step longer.
    Twice {
        keys: Vec<String>,
        beside: bool,
    },
    /// A run of dependent operators as one copy; `separate`: as one copy each.
    Merge {
        keys: Vec<String>,
        separate: bool,
    },
    /// `Merge` as one copy, and in place of every other operator an empty dispatch beside it: it waits for what the copy
    /// waits for and needs no barrier. The block then has as many dispatches as with one copy each, and MLX, which ends a
    /// command buffer after a number of dispatches, ends its buffers at the same ones.
    MergePad {
        keys: Vec<String>,
    },
    Insert {
        kind: Insert,
        key: String,
    },
    AllStub,
    /// The weight kernels that have a skeleton (every one when `key` is None; the folded pair and gate have none) with
    /// their launch but only the first weight step, or without `touch` no weight read at all.
    Skeleton {
        key: Option<String>,
        touch: bool,
    },
    /// The same arithmetic at another launch.
    Relaunch {
        key: String,
        form: Form,
    },
    /// Nothing replaced; one touch of the `weights` per layer.
    Lookahead {
        weights: Vec<Dense>,
        place: Place,
        lines: Lines,
    },
    /// The two-row mixes without the work that only their hyper-connection coefficients need; those are the recorded
    /// ones. The attention's as given.
    Lean(AttentionMix),
    /// Every group of MLX primitives that copies or computes something (not only views) replaced at once.
    Natives,
    /// Submit the verify trunk every `every` layers and at its end.
    Cadence {
        every: usize,
    },
    /// The operator alone over its layers' inputs; `form` as in `Relaunch`.
    Iso {
        key: String,
        form: Option<Form>,
    },
    /// As many calls as `Iso`, all on the first layer's inputs.
    Hot {
        key: String,
    },
    /// The copies that order `Iso`'s calls, alone: one less than calls.
    Links {
        key: String,
    },
    /// The operator's copies alone; `count`: that many of the first one; `tiny`: with outputs of one element.
    StubChain {
        key: String,
        count: Option<usize>,
        tiny: bool,
    },
    /// A TP sum with the peer's partial already in place; `sums`: all of them.
    SumUnit {
        key: String,
    },
    /// A kernel of the same bits in place of every call of `key` ([`super::controls_batch::variants`]).
    Variant {
        key: String,
        name: String,
    },
    /// It alone, as `Iso`.
    VariantAlone {
        key: String,
        name: String,
    },
}

/// One array binding (logical bytes, not memory traffic).
#[derive(Clone, Debug, Serialize)]
pub struct Binding {
    pub name: String,
    pub shape: Vec<i32>,
    pub dtype: String,
    pub bytes: usize,
    /// `op:N` or `sum:N` (the call that wrote it), `native:KEY#INPUT`, `earlier` (primitives before an earlier call or
    /// layer gave it), or `leaf`: a weight, a cache slot or a constant.
    pub from: String,
}

/// The primitives behind one native input, as graph nodes: a view has no dispatch, a copy may have several.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Group {
    pub key: String,
    /// `native:OPERATOR#INPUT`: with the row's `op`, one name for the same input of every chunk and stream.
    pub op: String,
    /// By name: nodes, the bytes of their outputs, and how many of the nodes an earlier group has too.
    pub ops: BTreeMap<String, (usize, usize, usize)>,
    /// Only views: nothing is dispatched for the group.
    pub views: bool,
}

/// A recorded call, in build order. Synthetic layers follow the trunk: the head, the prologue, the draft. In a batched
/// block every part of a stage (a stream's sampling, a draft stage, a drawn row) is a layer of its own after these, so
/// that a key stands for the same call in every part.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Dispatch {
    pub layer: usize,
    /// The stage and which of its parts (`tap::stage`), empty in the trunk; the work the call belongs to (`tap::role`).
    pub stage: String,
    pub part: usize,
    pub role: String,
    pub ord: usize,
    pub key: String,
    /// The operator's name, the same at every row count.
    pub op: String,
    /// `native` for an output that MLX primitives alone compute.
    pub kernel: String,
    pub grid: [u32; 3],
    pub threadgroup: [u32; 3],
    /// The kernel's template arguments.
    #[serde(skip)]
    pub template: Vec<(String, TArg)>,
    pub inputs: Vec<Binding>,
    pub outputs: Vec<Binding>,
    pub native: Vec<String>,
    pub native_members: Vec<String>,
    pub groups: Vec<Group>,
    /// The calls whose outputs it needs, through any native primitives and over layers. What an earlier cycle computed
    /// has none.
    pub after: Vec<usize>,
    /// The call before it that it can be merged with.
    pub merge_from: Option<usize>,
    /// Dummy outputs that the kernel does not write and nothing consumes.
    pub ignored_outputs: Vec<String>,
}

impl Dispatch {
    /// Whether it is a call that `key` stands for.
    fn is(&self, key: &str) -> bool {
        (self.key == key || self.op == key) && self.kernel != "native"
    }
}

/// One repetition, excluding cache preparation and the byte comparison.
#[derive(Clone, Copy, Debug)]
pub struct Measurement {
    pub wall_us: f64,
    pub build_us: f64,
    pub digest_ok: bool,
    pub occurrences: usize,
}

/// Whether a TP sum's preloaded unit gives the real sum's bytes, checked before any unit arm is timed.
#[derive(Debug, Serialize)]
pub struct UnitCheck {
    pub ord: usize,
    pub layer: usize,
    pub key: String,
    pub error: Option<String>,
}

/// Captured inputs, outputs, and replay state for interleaved runs.
pub struct Arms<'a> {
    model: &'a Model,
    draft: &'a Draft,
    block: Block<'a>,
    comm: &'a dyn Collective,
    /// The verify whose outputs the draft pass takes.
    seed: Option<Vec<ProbeVerify>>,
    records: Rc<Records>,
    expected: Vec<Vec<u8>>,
    digest: String,
    /// Arms whose outputs were compared.
    checked: HashSet<Arm>,
    unavailable: HashMap<Arm, String>,
    units: HashMap<usize, Rc<UnitSum>>,
    unit_checks: Option<Vec<UnitCheck>>,
    /// By name and call.
    variants: HashMap<(String, usize), Rc<Variant>>,
}

impl<'a> Arms<'a> {
    /// Capture the block and check it against an unarmed pass.
    pub fn record(
        model: &'a Model,
        draft: &'a Draft,
        block: impl Into<Block<'a>>,
        comm: &'a dyn Collective,
        pass: Pass,
    ) -> Result<Self> {
        let block = block.into();
        ensure!(
            matches!(block, Block::Step(_)) == (pass == Pass::Step),
            "a plain step is a pass of its own"
        );
        let seed = if pass == Pass::Draft {
            let out = block.verify(model, &mut block.fork()?, comm)?;
            let outputs = out.iter().flat_map(ProbeVerify::outputs);
            eval(&outputs.collect::<Vec<_>>())?;
            Some(out)
        } else {
            None
        };
        let mut arms = Self {
            model,
            draft,
            block,
            comm,
            seed,
            records: Rc::new(Records::default()),
            expected: Vec::new(),
            digest: String::new(),
            checked: HashSet::new(),
            unavailable: HashMap::new(),
            units: HashMap::new(),
            unit_checks: None,
            variants: HashMap::new(),
        };
        let (_, plain) = arms.measure(true, None::<RecordTap>, &|| Ok(()))?;
        let trunk = model.cfg.n_layers();
        let records = Rc::new(RefCell::new(Recorder {
            parts_from: block.one().is_none().then_some(trunk + 2),
            ..Recorder::default()
        }));
        let tap = RecordTap(Rc::clone(&records));
        let (_, recorded) = arms.measure(true, Some(tap), &|| Ok(()))?;
        ensure!(recorded == plain, "the recording changed the block's bytes");
        let mut records = Rc::try_unwrap(records)
            .ok()
            .expect("record tap dropped")
            .into_inner()
            .records;
        records.prepare(trunk)?;
        arms.digest = digest(&plain);
        arms.expected = plain;
        arms.records = Rc::new(records);
        Ok(arms)
    }

    pub fn block(&self) -> Block<'a> {
        self.block
    }

    /// The recorded dispatch and native group keys.
    pub fn census(&self) -> &[Dispatch] {
        &self.records.rows
    }

    /// Why an arm cannot be formed, if so; some reasons only show at its first run.
    pub fn unsupported_reason(&self, arm: &Arm) -> Option<String> {
        self.unavailable
            .get(arm)
            .cloned()
            .or_else(|| self.plan(arm).err().map(|err| err.to_string()))
    }

    /// Build and check a variant of every call of `key`.
    fn build_variants(&mut self, key: &str, name: &str) -> Result<()> {
        for row in self.records.rows.iter().filter(|r| r.is(key)) {
            let (inputs, outputs) = self.captured(row.ord).context("not captured")?;
            let made = variant(name, row, inputs, outputs)?;
            let made = made.with_context(|| format!("no {name} of {}", row.kernel))?;
            made.validate()?;
            self.variants.insert((name.into(), row.ord), Rc::new(made));
        }
        Ok(())
    }

    /// Compile what the arm adds by running it alone. In the block, a rank that still compiles would keep
    /// the other's GPU waiting in a sum.
    pub fn compile(&mut self, arm: &Arm) -> Result<()> {
        if let Arm::Variant { key, name } | Arm::VariantAlone { key, name } = arm
            && let Err(e) = self.build_variants(key, name)
        {
            self.unavailable.insert(arm.clone(), format!("{e:#}"));
            return Ok(());
        }
        let Ok(plan) = self.plan(arm) else {
            return Ok(());
        };
        let mut plan: Vec<_> = plan.into_iter().collect();
        plan.sort_by_key(|(i, _)| *i);
        for part in plan.chunks(64) {
            let mut copies = Vec::new();
            for (i, change) in part {
                for (leaves, values) in self.copies(*i, change) {
                    let leaves: Vec<_> = leaves.iter().collect();
                    copies.extend(second(arm).stub(&leaves, values)?);
                }
            }
            eval(&copies.iter().collect::<Vec<_>>())?;
        }
        Ok(())
    }

    /// The copies that a change puts in call `i`'s place, or its inputs': what they depend on and the values.
    fn copies(&self, i: usize, change: &Change) -> Vec<(&[Array], &[Array])> {
        let outputs = |i: usize| {
            let call = &self.records.calls[i];
            (&call.inputs[..], &call.outputs[..])
        };
        let mut out = Vec::new();
        match change {
            Change::Copy => out.push(outputs(i)),
            Change::Merge(seq) => out.extend(seq.iter().map(|&i| outputs(i))),
            Change::Native { keys, copy } => {
                out.extend(copy.then(|| outputs(i)));
                let row = &self.census()[i];
                for (j, s) in &self.records.saved[i] {
                    let from = row.inputs.get(*j).map_or(&row.key, |b| &b.from);
                    let works = |g: &Group| g.key == *from && !g.views;
                    let wanted =
                        keys.contains(from) || keys.is_empty() && row.groups.iter().any(works);
                    if wanted && !s.in_place && element_count(&s.value) > 0 {
                        out.push((&s.leaves[..], std::slice::from_ref(&s.value)));
                    }
                }
            }
            _ => (),
        }
        out
    }

    /// The bytes that the arm's stubs copy.
    pub fn copied(&self, arm: &Arm) -> Result<usize> {
        let bytes = |values: &[Array]| {
            let sizes = values.iter().map(|a| element_count(a) * a.dtype().size());
            sizes.sum::<usize>()
        };
        let plan = self.plan(arm)?;
        let each = plan.iter().map(|(&i, change)| match change {
            Change::Chain if matches!(arm, Arm::StubChain { tiny: false, .. }) => {
                bytes(&self.records.calls[i].outputs)
            }
            _ => self.copies(i, change).iter().map(|c| bytes(c.1)).sum(),
        });
        Ok(each.sum())
    }

    /// Recorded real inputs and outputs, for matched control kernels.
    pub fn captured(&self, ord: usize) -> Option<(&[Array], &[Array])> {
        let call = self.records.calls.get(ord)?;
        Some((&call.inputs, &call.outputs))
    }

    /// Build and check the unit of every recorded sum, in graph order: each check gathers the peer's partial, so both
    /// ranks must take the same sums in the same order.
    pub fn calibrate_units(&mut self) -> Result<&[UnitCheck]> {
        ensure!(
            self.comm.exchanges() && self.comm.size() == 2,
            "a TP unit needs two real ranks"
        );
        if self.unit_checks.is_none() {
            let links = unit_links(self.comm)?;
            let mut checks = Vec::new();
            for row in self
                .records
                .rows
                .iter()
                .filter(|r| r.kernel == "sum_partial")
            {
                let call = &self.records.calls[row.ord];
                let error = match check_unit(
                    self.comm,
                    row.ord,
                    links,
                    &call.inputs[0],
                    &call.outputs[0],
                ) {
                    Ok(unit) => {
                        self.units.insert(row.ord, Rc::new(unit));
                        None
                    }
                    Err(e) => Some(format!("{e:#}")),
                };
                checks.push(UnitCheck {
                    ord: row.ord,
                    layer: row.layer,
                    key: row.key.clone(),
                    error,
                });
            }
            self.comm.check()?;
            self.unit_checks = Some(checks);
        }
        Ok(self.unit_checks.as_deref().unwrap_or_default())
    }

    /// The byte digest of the plain result.
    pub fn digest(&self) -> &str {
        &self.digest
    }

    /// Run one repetition, checking the first result for every distinct arm against the reference.
    pub fn run(&mut self, arm: &Arm) -> Result<Measurement> {
        self.run_after(arm, &|| Ok(()))
    }

    /// [`Arms::run`] with `lead` run untapped right before the measurement.
    pub fn run_after(&mut self, arm: &Arm, lead: &dyn Fn() -> Result<()>) -> Result<Measurement> {
        if matches!(arm, Arm::SumUnit { .. }) {
            self.calibrate_units()?;
        }
        let plan = self.plan(arm)?;
        if matches!(
            arm,
            Arm::Iso { .. }
                | Arm::Hot { .. }
                | Arm::Links { .. }
                | Arm::StubChain { .. }
                | Arm::VariantAlone { .. }
        ) {
            return self.chain(arm, &plan, lead);
        }
        let compare = !self.checked.contains(arm);
        let occurrences = if let Arm::Merge { keys, .. } | Arm::MergePad { keys } = arm {
            plan.len() / keys.len() * (keys.len() - 1)
        } else {
            plan.len()
        };
        let mut cursor = None;
        let replay = if *arm == Arm::Null {
            None
        } else {
            let required = plan
                .values()
                .filter_map(|c| match c {
                    Change::Merge(seq) => Some(seq),
                    _ => None,
                })
                .flat_map(|seq| seq.iter().skip(1))
                .flat_map(|&i| &self.records.sources[i])
                .filter(|src| src.producer.is_some())
                .map(|src| graph::id(&src.value))
                .collect();
            let natives = *arm == Arm::Natives;
            let group = plan.values().any(|c| matches!(c, Change::Native { .. }));
            let replay = Rc::new(RefCell::new(Replay {
                records: Rc::clone(&self.records),
                ord: 0,
                units: self.units.clone(),
                plan,
                seen: HashSet::new(),
                merged: HashMap::new(),
                beside: HashMap::new(),
                cadence: if let Arm::Cadence { every } = arm {
                    *every
                } else {
                    1
                },
                group,
                second: second(arm),
                natives,
                swapped: HashMap::new(),
                held: Vec::new(),
                unavailable: None,
                live: HashMap::new(),
                required,
                behind: None,
                submitted: false,
            }));
            cursor = Some(Rc::clone(&replay));
            Some(ReplayTap(replay))
        };
        let (measured, actual) = self.measure(compare, replay, lead)?;
        if let Some(cursor) = cursor {
            let cursor = cursor.borrow();
            if let Some(reason) = &cursor.unavailable {
                self.unavailable.insert(arm.clone(), reason.clone());
            }
            ensure!(
                cursor.ord == self.records.rows.len(),
                "recording had {} calls but replay had {}",
                self.records.rows.len(),
                cursor.ord
            );
        }
        if compare {
            ensure!(
                actual.len() == self.expected.len(),
                "{arm:?} changed the number of output slots"
            );
            if let Some(i) = self.expected.iter().zip(&actual).position(|(x, y)| x != y) {
                if matches!(arm, Arm::SumUnit { .. } | Arm::Relaunch { .. }) {
                    self.unavailable.insert(
                        arm.clone(),
                        format!("the replacement changed block output slot {i}"),
                    );
                    return Ok(Measurement {
                        digest_ok: false,
                        occurrences,
                        ..measured
                    });
                }
                bail!("{arm:?} changed output slot {i}");
            }
            self.checked.insert(arm.clone());
        }
        Ok(Measurement {
            occurrences,
            ..measured
        })
    }

    fn measure(
        &self,
        compare: bool,
        tap: Option<impl tap::Tap + 'static>,
        lead: &dyn Fn() -> Result<()>,
    ) -> Result<(Measurement, Vec<Vec<u8>>)> {
        let mut caches = if self.seed.is_none() {
            self.block.fork()?
        } else {
            Vec::new()
        };
        lead()?;
        let _guard = tap.map(tap::arm).transpose()?;
        let start = Instant::now();
        // The outputs of a draft pass or a step.
        let (mut verify, mut arrays) = (Vec::new(), Vec::new());
        if let Some(seed) = &self.seed {
            tap::layer(self.model.cfg.n_layers() + 2);
            arrays = self.block.draft(self.draft, seed, self.comm)?;
        } else if let Block::Step(b) = self.block {
            arrays = b.step(self.model, &mut caches, self.comm)?;
        } else {
            verify = self.block.verify(self.model, &mut caches, self.comm)?;
        }
        let built = start.elapsed().as_secs_f64() * 1e6;
        let packets = verify.iter().flat_map(ProbeVerify::packet);
        eval(&packets.chain(&arrays).collect::<Vec<_>>())?;
        let wall = start.elapsed().as_secs_f64() * 1e6;
        // The index keys are queued beside the packet: they must not run into the next arm.
        leo_mlx::synchronize()?;
        self.comm.check()?;
        let mut bits = Vec::new();
        if compare {
            let outputs = verify.iter().flat_map(ProbeVerify::outputs);
            for a in outputs.chain(&arrays).chain(&self.block.slots(&caches)?) {
                bits.push(graph::read_bytes(a)?);
            }
        }
        Ok((
            Measurement {
                wall_us: wall,
                build_us: built,
                digest_ok: true,
                occurrences: 0,
            },
            bits,
        ))
    }
}

fn digest(bits: &[Vec<u8>]) -> String {
    let mut h = Sha256::new();
    for b in bits {
        h.update((b.len() as u64).to_le_bytes());
        h.update(b);
    }
    hex::encode(h.finalize())
}

struct Captured {
    inputs: Vec<Array>,
    outputs: Vec<Array>,
    again: Again,
}

/// The input to order a call by, in a chain: the smallest that is not in `replaced`.
fn link(inputs: &[Array], replaced: &[usize]) -> Result<(usize, Array)> {
    let sizes = inputs.iter().enumerate();
    let sizes = sizes.filter(|(i, _)| !replaced.contains(i));
    let sizes = sizes.map(|(i, a)| (element_count(a) * a.dtype().size(), i));
    let (_, i) = sizes
        .filter(|s| s.0 > 0)
        .min()
        .context("a call without inputs")?;
    Ok((i, ops::contiguous(&inputs[i])?))
}

/// `inputs`, the one that `link` names (and its value) through a copy that depends on `deps`.
fn linked(inputs: &[Array], deps: &[Array], link: &(usize, Vec<Array>)) -> Result<Vec<Array>> {
    let mut out = inputs.to_vec();
    if !deps.is_empty() {
        out[link.0] = copy_stub(&deps.iter().collect::<Vec<_>>(), &link.1)?.remove(0);
    }
    Ok(out)
}

/// Whether `calls` (their outputs, not yet scheduled) form a chain: all work of a call waits for the call before, and needs every
/// output of that. Otherwise calls would run at once, or not at all.
pub fn chained(calls: &[Vec<Array>]) -> Result<()> {
    /// Whether `a` waits for an output in `before` (true once it is needed); the work that does not goes to `free`.
    fn waits(
        a: &Array,
        before: &mut HashMap<usize, bool>,
        seen: &mut HashMap<usize, bool>,
        free: &mut BTreeSet<String>,
    ) -> Result<bool> {
        let id = graph::id(a);
        if let Some(needed) = before.get_mut(&id) {
            *needed = true;
            return Ok(true);
        }
        if let Some(&known) = seen.get(&id) {
            return Ok(known);
        }
        let mut any = false;
        for x in graph::inputs(a)? {
            any |= waits(&x, before, seen, free)?;
        }
        let name = graph::name(a);
        // Views dispatch nothing, and a fill (of padding) reads nothing.
        let view = VIEWS.contains(&name.as_str()) || name.starts_with("View ");
        if !any && !name.is_empty() && name != "Full" && !view {
            free.insert(name);
        }
        seen.insert(id, any);
        Ok(any)
    }
    for (n, pair) in calls.windows(2).enumerate() {
        let mut before = pair[0].iter().map(|a| (graph::id(a), false)).collect();
        let (mut seen, mut free) = (HashMap::new(), BTreeSet::new());
        let mut linked = true;
        for a in &pair[1] {
            linked &= waits(a, &mut before, &mut seen, &mut free)?;
        }
        ensure!(
            linked && free.is_empty(),
            "in the chain, call {} does not wait for the one before: {free:?}",
            n + 1
        );
        ensure!(
            before.values().all(|needed| *needed),
            "in the chain, call {} drops an output of the one before",
            n + 1
        );
    }
    Ok(())
}

/// How to run a recorded call once more.
enum Again {
    Kernel {
        kernel: Rc<MetalKernel>,
        template: Vec<(String, TArg)>,
        init_value: Option<f32>,
    },
    Primitive(tap::Primitive),
    /// Not a call, or one with a peer.
    No,
}

struct Source {
    value: Array,
    producer: Option<usize>,
}

/// By call: `sources` its inputs, or the leaves of the primitives that compute them; `output_ids` its outputs' ids
/// in the recorded graph; `computed` the inputs that MLX primitives gave it, or an earlier call (true: in place), with what
/// those started from; `saved` their values (a root's own at 0).
#[derive(Default)]
struct Records {
    rows: Vec<Dispatch>,
    calls: Vec<Captured>,
    sources: Vec<Vec<Source>>,
    output_ids: Vec<Vec<usize>>,
    computed: Vec<HashMap<usize, (bool, Vec<Array>)>>,
    saved: Vec<HashMap<usize, Saved>>,
}

/// The value to put in a native group's place.
struct Saved {
    value: Array,
    leaves: Vec<Array>,
    /// The group wrote a few rows into a long-lived buffer. Its value is then bound as it is: copying the whole slot would
    /// be far more work than the group.
    in_place: bool,
}

/// MLX's primitives without a dispatch.
pub(super) const VIEWS: [&str; 12] = [
    "AsStrided",
    "Broadcast",
    "BroadcastAxes",
    "Depends",
    "ExpandDims",
    "Flatten",
    "Reshape",
    "Slice",
    "Split",
    "Squeeze",
    "Transpose",
    "Unflatten",
];

impl Records {
    /// `trunk`: the layers that are committed one by one.
    fn prepare(&mut self, trunk: usize) -> Result<()> {
        self.output_ids = self
            .calls
            .iter()
            .map(|c| c.outputs.iter().map(graph::id).collect())
            .collect();
        for i in 1..self.rows.len() {
            if self.rows[i].kernel == "native" {
                continue;
            }
            // The last of its producers: its other inputs then exist when the merged call runs. Every trunk layer is
            // committed by itself, so a merge across them would also remove a commit.
            let last = self.sources[i].iter().filter_map(|s| s.producer).max();
            let layer = self.rows[i].layer;
            self.rows[i].merge_from = last.filter(|&a| {
                let from = self.rows[a].layer;
                from == layer || from.min(layer) >= trunk
            });
        }
        let consumed: HashSet<_> = self
            .sources
            .iter()
            .flatten()
            .map(|s| graph::id(&s.value))
            .collect();
        for (i, row) in self.rows.iter_mut().enumerate() {
            let Again::Kernel { template, .. } = &self.calls[i].again else {
                continue;
            };
            let has = |arg| template.iter().any(|(n, t)| (n.as_str(), *t) == arg);
            let unwritten = match row.kernel.as_str() {
                "v41_decode_gemv_fp8_nb_m8g32_m8g32" | "leo_tile_pair"
                    if has(("NB_ROWS", TArg::Int(0))) =>
                {
                    "yb"
                }
                "leo_native_sums" if has(("NB", TArg::Int(0))) => "yb",
                "leo_verify_fold_pair" if has(("WRITE_XN", TArg::Bool(false))) => "xn",
                "leo_fold_attn_in_m8g32_m8g32" if has(("WRITE_XN", TArg::Bool(false))) => "xn",
                "v41_decode_mix_partial_b" if has(("POST", TArg::Bool(false))) => "hout_all",
                "leo_batch_project" if has(("GATED", TArg::Bool(false))) => "gate",
                _ => continue,
            };
            for (b, id) in row.outputs.iter().zip(&self.output_ids[i]) {
                if b.name == unwritten && !consumed.contains(id) {
                    row.ignored_outputs.push(b.name.clone());
                }
            }
        }
        for call in &mut self.calls {
            // The copies index their sources linearly. The ids above are the recorded graph's, not these copies'.
            for a in &mut call.outputs {
                *a = ops::contiguous(a)?;
            }
        }
        let mut copies = HashMap::<usize, Array>::new();
        for (call, computed) in self.calls.iter().zip(std::mem::take(&mut self.computed)) {
            let mut saved = HashMap::new();
            for (i, (in_place, leaves)) in computed {
                let x = call.inputs.get(i).unwrap_or(&call.outputs[0]);
                let value = if in_place {
                    x.clone()
                } else if let Some(copy) = copies.get(&graph::id(x)) {
                    copy.clone()
                } else {
                    let copy = ops::contiguous(x)?;
                    copies.insert(graph::id(x), copy.clone());
                    copy
                };
                let one = Saved {
                    value,
                    leaves,
                    in_place,
                };
                saved.insert(i, one);
            }
            self.saved.push(saved);
        }
        let outputs = self.calls.iter().flat_map(|c| &c.outputs);
        let saved = self.saved.iter().flat_map(HashMap::values);
        eval(&outputs.chain(saved.map(|s| &s.value)).collect::<Vec<_>>())
    }
}

#[derive(Default)]
struct Recorder {
    records: Records,
    layer: usize,
    stage: (&'static str, usize),
    role: &'static str,
    /// The layer number of the first part of a stage, when parts are layers; the parts so far.
    parts_from: Option<usize>,
    parts: Vec<(&'static str, usize)>,
    /// Calls so far by layer and kernel.
    counts: HashMap<(usize, String), usize>,
    /// Array id -> the call that wrote it, as in [`Binding::from`].
    produced: HashMap<usize, String>,
    /// The native arrays seen before they were scheduled, by id, which the array here keeps from being used again.
    nodes: HashMap<usize, Node>,
    counted: HashSet<usize>,
    kernels: HashMap<String, Rc<MetalKernel>>,
}

struct Node {
    _array: Array,
    after: Rc<BTreeSet<usize>>,
    /// A view of a buffer that a slice update wrote to.
    in_place: bool,
}

/// One input of a call.
struct Input {
    binding: Binding,
    /// What it is computed from: tapped outputs, constants, caches.
    leaves: Vec<Array>,
    members: Vec<String>,
    group: Option<Group>,
    /// As in [`Records::computed`].
    computed: Option<bool>,
    after: Rc<BTreeSet<usize>>,
}

/// The call of an origin `op:N` or `sum:N`.
fn ord_of(origin: &str) -> Option<usize> {
    origin.split_once(':')?.1.parse().ok()
}

impl Recorder {
    fn key(&mut self, name: &str) -> String {
        let count = self
            .counts
            .entry((self.layer, name.to_owned()))
            .or_default();
        let key = format!("{name}#{count}");
        *count += 1;
        key
    }

    fn op(&self, name: &str) -> String {
        if name.starts_with("root:") {
            return name.to_owned();
        }
        let role = if self.role.is_empty() {
            self.stage.0
        } else {
            self.role
        };
        names::operator(role, name)
    }

    /// The calls that `a` needs, through native arrays.
    fn needs(&mut self, a: &Array) -> Result<Rc<BTreeSet<usize>>> {
        let id = graph::id(a);
        if let Some(origin) = self.produced.get(&id) {
            return Ok(Rc::new(ord_of(origin).into_iter().collect()));
        }
        if let Some(node) = self.nodes.get(&id) {
            return Ok(Rc::clone(&node.after));
        }
        let name = graph::name(a);
        if name.is_empty() {
            return Ok(Rc::default());
        }
        let inputs = graph::inputs(a)?;
        let mut after = BTreeSet::new();
        for x in &inputs {
            after.extend(self.needs(x)?.iter().copied());
        }
        let base = inputs.first().and_then(|x| self.nodes.get(&graph::id(x)));
        let node = Node {
            _array: a.clone(),
            after: Rc::new(after),
            in_place: name == "SliceUpdate"
                || VIEWS.contains(&name.as_str()) && base.is_some_and(|n| n.in_place),
        };
        let after = Rc::clone(&node.after);
        self.nodes.insert(id, node);
        Ok(after)
    }

    fn input(&mut self, key: &str, name: &str, x: &Array) -> Result<Input> {
        let id = graph::id(x);
        let after = self.needs(x)?;
        let (leaves, nodes) = native_graph(x, |i| self.produced.contains_key(&i))?;
        let from = if let Some(origin) = self.produced.get(&id) {
            origin.clone()
        } else if nodes.is_empty() {
            let earlier = self.nodes.contains_key(&id);
            if earlier { "earlier" } else { "leaf" }.into()
        } else {
            format!("native:{key}#{name}")
        };
        let op = self.op(kernel_of(key));
        let mut group = Group {
            key: from.clone(),
            op: format!("native:{op}#{}", names::input(name)),
            views: true,
            ..Group::default()
        };
        let mut members = Vec::new();
        for node in &nodes {
            let name = graph::name(node);
            group.views &= VIEWS.contains(&name.as_str());
            let known = !self.counted.insert(graph::id(node));
            let op = group.ops.entry(name.clone()).or_default();
            *op = (
                op.0 + 1,
                op.1 + element_count(node) * node.dtype().size(),
                op.2 + usize::from(known),
            );
            members.push(name);
        }
        Ok(Input {
            binding: binding(name, x, from),
            leaves,
            members,
            group: (!nodes.is_empty()).then_some(group),
            computed: self.nodes.get(&id).map(|n| n.in_place),
            after,
        })
    }

    fn call(
        &mut self,
        key: String,
        kernel: &str,
        launch: ([u32; 3], [u32; 3]),
        mut inputs: Vec<Input>,
        out_names: &[String],
        call: Captured,
    ) -> Result<()> {
        let computed = inputs.iter().enumerate();
        let computed = computed.filter_map(|(i, x)| Some((i, (x.computed?, x.leaves.clone()))));
        self.records.computed.push(computed.collect());
        let mut sources = Vec::new();
        for (_, input) in call.inputs.iter().zip(&mut inputs) {
            sources.extend(input.leaves.drain(..).map(|value| {
                let origin = self.produced.get(&graph::id(&value));
                let producer = origin.and_then(|s| ord_of(s));
                Source { value, producer }
            }));
        }
        let ord = self.records.rows.len();
        let origin = format!(
            "{}:{ord}",
            if kernel == "sum_partial" { "sum" } else { "op" }
        );
        let outputs = call
            .outputs
            .iter()
            .zip(out_names)
            .map(|(a, name)| {
                if kernel != "native" {
                    self.produced.insert(graph::id(a), origin.clone());
                }
                binding(name, a, origin.clone())
            })
            .collect();
        let after: BTreeSet<_> = inputs
            .iter()
            .flat_map(|x| x.after.iter().copied())
            .collect();
        let groups: Vec<_> = inputs.iter_mut().filter_map(|x| x.group.take()).collect();
        let native = groups.iter().map(|g| g.key.clone()).collect();
        let native_members = inputs
            .iter_mut()
            .flat_map(|x| x.members.drain(..))
            .collect();
        let op = self.op(kernel_of(&key));
        self.records.rows.push(Dispatch {
            op,
            layer: self.layer,
            stage: self.stage.0.into(),
            part: self.stage.1,
            role: self.role.into(),
            ord,
            key,
            kernel: kernel.to_owned(),
            grid: launch.0,
            threadgroup: launch.1,
            template: match &call.again {
                Again::Kernel { template, .. } => template.clone(),
                _ => Vec::new(),
            },
            inputs: inputs.into_iter().map(|x| x.binding).collect(),
            outputs,
            native,
            native_members,
            groups,
            after: after.into_iter().collect(),
            merge_from: None,
            ignored_outputs: Vec::new(),
        });
        self.records.calls.push(call);
        self.records.sources.push(sources);
        Ok(())
    }
}

fn binding(name: &str, a: &Array, from: String) -> Binding {
    Binding {
        name: name.into(),
        shape: a.shape(),
        dtype: format!("{:?}", a.dtype()),
        bytes: element_count(a) * a.dtype().size(),
        from,
    }
}

/// (leaves, primitives) of the graph not yet scheduled above `value`, down to the arrays `stop` takes.
pub(super) fn native_graph(
    value: &Array,
    stop: impl Fn(usize) -> bool,
) -> Result<(Vec<Array>, Vec<Array>)> {
    let mut stack = vec![value.clone()];
    let mut seen = HashSet::new();
    let mut leaves = Vec::new();
    let mut nodes = Vec::new();
    while let Some(a) = stack.pop() {
        let id = graph::id(&a);
        if !seen.insert(id) {
            continue;
        }
        if stop(id) || graph::name(&a).is_empty() {
            leaves.push(a);
        } else {
            stack.extend(graph::inputs(&a)?.into_iter().rev());
            nodes.push(a);
        }
    }
    Ok((leaves, nodes))
}

struct RecordTap(Rc<RefCell<Recorder>>);

impl tap::Tap for RecordTap {
    fn layer(&mut self, layer: usize) {
        let mut r = self.0.borrow_mut();
        (r.layer, r.stage, r.role) = (layer, ("", 0), "");
    }

    fn part(&mut self, name: &'static str, index: usize) {
        let mut r = self.0.borrow_mut();
        (r.stage, r.role) = ((name, index), "");
        if let Some(first) = r.parts_from {
            let known = r.parts.iter().position(|p| *p == (name, index));
            let part = known.unwrap_or(r.parts.len());
            if known.is_none() {
                r.parts.push((name, index));
            }
            r.layer = first + part;
        }
    }

    fn role(&mut self, name: &'static str) {
        self.0.borrow_mut().role = name;
    }

    fn kernel(
        &mut self,
        k: &MetalKernel,
        c: &KernelCall<'_>,
        build: &mut tap::Build<'_>,
    ) -> Result<Vec<Array>> {
        let mut r = self.0.borrow_mut();
        let key = r.key(k.name());
        let ins = c
            .inputs
            .iter()
            .zip(k.inputs())
            .map(|(x, n)| r.input(&key, n, x))
            .collect::<Result<_>>()?;
        let out = build(c)?;
        let kernel = if let Some(replay) = r.kernels.get(k.name()) {
            Rc::clone(replay)
        } else {
            fn names(ns: &[String]) -> Vec<&str> {
                ns.iter().map(String::as_str).collect()
            }
            let replay = Rc::new(MetalKernel::new(
                k.name(),
                &names(k.inputs()),
                &names(k.outputs()),
                k.source(),
                k.header(),
                k.row_contiguous(),
                k.atomic_outputs(),
            )?);
            r.kernels.insert(k.name().into(), Rc::clone(&replay));
            replay
        };
        r.call(
            key,
            k.name(),
            (c.grid, c.threadgroup),
            ins,
            k.outputs(),
            Captured {
                inputs: c.inputs.iter().map(|a| (*a).clone()).collect(),
                outputs: out.clone(),
                again: Again::Kernel {
                    kernel,
                    template: c.template.iter().map(|(n, t)| ((*n).into(), *t)).collect(),
                    init_value: c.init_value,
                },
            },
        )?;
        Ok(out)
    }

    fn primitive(&mut self, name: &str, inputs: &[&Array], build: tap::Primitive) -> Result<Array> {
        let mut r = self.0.borrow_mut();
        let key = r.key(name);
        let ins = inputs
            .iter()
            .enumerate()
            .map(|(i, x)| r.input(&key, &format!("in{i}"), x))
            .collect::<Result<_>>()?;
        let out = build(inputs)?;
        r.call(
            key,
            name,
            ([0; 3], [0; 3]),
            ins,
            &["out".into()],
            Captured {
                inputs: inputs.iter().map(|a| (*a).clone()).collect(),
                outputs: vec![out.clone()],
                again: Again::Primitive(build),
            },
        )?;
        Ok(out)
    }

    fn collective(
        &mut self,
        name: &str,
        input: &Array,
        build: &mut dyn FnMut(&Array) -> Result<Array>,
    ) -> Result<Array> {
        let mut r = self.0.borrow_mut();
        let key = r.key(name);
        let ins = vec![r.input(&key, "partial", input)?];
        let out = build(input)?;
        let grid = if name == "sum_partial" {
            let msgs = message_count(input)?;
            let nbytes =
                input.shape().last().copied().unwrap_or_default() as usize * input.dtype().size();
            let frames = nbytes.div_ceil(8 * tpc::TG) as u32;
            (
                [msgs * frames * tpc::TG as u32, 1, 1],
                [tpc::TG as u32, 1, 1],
            )
        } else {
            ([0; 3], [0; 3])
        };
        r.call(
            key,
            name,
            grid,
            ins,
            &["sum".into()],
            Captured {
                inputs: vec![input.clone()],
                outputs: vec![out.clone()],
                again: Again::No,
            },
        )?;
        Ok(out)
    }

    fn root(&mut self, name: &str, value: &mut Array) -> Result<()> {
        let mut r = self.0.borrow_mut();
        let key = r.key(&format!("root:{name}"));
        let ins = vec![r.input(&key, "value", value)?];
        // A later native group may walk through the value: `call` does not count a root as produced.
        r.call(
            key,
            "native",
            ([0; 3], [0; 3]),
            ins,
            &[name.into()],
            Captured {
                inputs: Vec::new(),
                outputs: vec![value.clone()],
                again: Again::No,
            },
        )
    }
}

#[derive(Clone)]
enum Change {
    Copy,
    Skeleton {
        touch: bool,
    },
    Relaunch(Form),
    Lean,
    /// The recorded outputs as they are; the residual and its weights are kept for the pair.
    Gone,
    /// `Lean`, waiting for the residual that `Gone` kept.
    LeanBehind,
    /// The pair on what `Gone` kept.
    LeanFolded,
    Touch(Rc<Touch>),
    /// Replace the inputs computed by these groups of primitives; `copy`: and the call itself.
    Native {
        keys: Vec<String>,
        copy: bool,
    },
    Merge(Vec<usize>),
    /// Its outputs come from the merge's copy; `pad`: after an empty dispatch.
    Merged {
        pad: bool,
    },
    Insert(Insert),
    Unit,
    Chain,
    Variant(Rc<Variant>),
}

/// Where a look-ahead goes at the call it is planned for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Before,
    Behind,
    Beside,
}

/// A look-ahead of one layer.
struct Touch {
    side: Side,
    weights: Vec<Array>,
    load: bool,
}

impl Touch {
    fn build(&self, deps: &[&Array]) -> Result<Array> {
        touch(&self.weights, LOOKAHEAD, deps, self.load)
    }
}

type Plan = HashMap<usize, Change>;

/// Whether the operator `key` has a skeleton.
pub fn has_skeleton(key: &str) -> bool {
    skeleton::supported(kernel_of(key))
}

/// The other launches of the operator `key`.
pub fn relaunches(key: &str) -> &'static [Form] {
    relaunch::forms(kernel_of(key))
}

fn kernel_of(key: &str) -> &str {
    key.split('#').next().unwrap_or(key)
}

impl Arms<'_> {
    /// Compare every arm's outputs again, after an outside change (MLX's commit limits).
    pub fn recheck(&mut self) {
        self.checked.clear();
    }

    fn plan(&self, arm: &Arm) -> Result<Plan> {
        let rows = self.census();
        let selected = |key: &str| {
            rows.iter()
                .filter(|r| r.is(key))
                .map(|r| r.ord)
                .collect::<Vec<_>>()
        };
        let mut plan = Plan::new();
        match arm {
            Arm::Full | Arm::Null => return Ok(plan),
            Arm::Natives => {
                let works = |r: &&Dispatch| r.groups.iter().any(|g| !g.views);
                plan.extend(rows.iter().filter(works).map(|r| {
                    let (keys, copy) = (Vec::new(), false);
                    (r.ord, Change::Native { keys, copy })
                }));
            }
            Arm::Cadence { .. } => {
                ensure!(self.seed.is_none(), "the draft pass has no layer cadence");
                return Ok(plan);
            }
            Arm::Loo { keys } | Arm::Twice { keys, .. } => {
                for member in keys {
                    let (layer, key) = select(member);
                    let mut found = false;
                    for row in rows.iter().filter(|r| layer.is_none_or(|l| r.layer == l)) {
                        let groups = row.groups.iter().filter(|g| g.key == key || g.op == key);
                        let native: Vec<_> = groups.map(|g| g.key.clone()).collect();
                        let stub = (row.key == key || row.op == key) && row.kernel != "native";
                        if native.is_empty() && !stub {
                            continue;
                        }
                        found = true;
                        let change = plan.entry(row.ord).or_insert(Change::Native {
                            keys: Vec::new(),
                            copy: false,
                        });
                        if let Change::Native { keys, copy } = change {
                            keys.extend(native);
                            *copy |= stub;
                        }
                    }
                    ensure!(found, "no occurrence of {member:?}");
                }
                for change in plan.values_mut() {
                    if matches!(change, Change::Native { keys, .. } if keys.is_empty()) {
                        *change = Change::Copy;
                    }
                }
            }
            Arm::Skeleton { key, touch } => {
                ensure!(
                    self.seed.is_none() && self.block.one().is_some_and(|s| s.rows == 2),
                    "the skeletons follow the R = 2 verify's kernels"
                );
                let trunk = self.model.cfg.n_layers();
                plan.extend(
                    rows.iter()
                        .filter(|r| {
                            r.layer < trunk
                                && key.as_ref().is_none_or(|k| *k == r.key)
                                && skeleton::supported(&r.kernel)
                        })
                        .map(|r| (r.ord, Change::Skeleton { touch: *touch })),
                );
            }
            Arm::Relaunch { key, form } => plan.extend(
                selected(key)
                    .into_iter()
                    .filter(|&i| relaunch::forms(&rows[i].kernel).contains(form))
                    .map(|i| (i, Change::Relaunch(*form))),
            ),
            Arm::Lookahead {
                weights,
                place,
                lines,
            } => {
                ensure!(self.seed.is_none(), "the draft pass has no layers");
                let trunk = self.model.cfg.n_layers();
                let (side, key, ahead) = match place {
                    Place::Ahead => (Side::Before, None, 1),
                    Place::After { key, ahead } => (Side::Behind, Some(key), *ahead),
                    Place::Beside { key, ahead } => (Side::Beside, Some(key), *ahead),
                };
                for layer in 0..trunk.saturating_sub(ahead) {
                    let at = rows
                        .iter()
                        .filter(|r| r.layer == layer && r.kernel != "native")
                        .find(|r| key.is_none_or(|k| r.key == *k))
                        .with_context(|| format!("no {key:?} in layer {layer}"))?;
                    let from = match lines {
                        Lines::Other => (layer + ahead + trunk / 2) % trunk,
                        _ => layer + ahead,
                    };
                    let mut arrays = Vec::new();
                    for &w in weights {
                        arrays.extend(self.dense(w, from)?.iter().cloned());
                    }
                    let touch = Touch {
                        side,
                        weights: arrays,
                        load: *lines != Lines::Nothing,
                    };
                    plan.insert(at.ord, Change::Touch(Rc::new(touch)));
                }
            }
            Arm::Lean(attention) => {
                ensure!(
                    self.seed.is_none() && matches!(self.block, Block::One(s) if s.rows == 2),
                    "only the two-row verify folds its mixes"
                );
                let trunk = self.model.cfg.n_layers();
                for r in rows.iter().filter(|r| r.layer < trunk) {
                    let Again::Kernel { template, .. } = &self.records.calls[r.ord].again else {
                        continue;
                    };
                    let part = lean::attention(&r.kernel, template);
                    let change = match (part, attention) {
                        (Some(false), _) | (Some(true), AttentionMix::Lean) => Change::Lean,
                        (Some(true), AttentionMix::Gone | AttentionMix::Folded)
                            if lean::is_partial(&r.kernel) =>
                        {
                            Change::Gone
                        }
                        (Some(true), AttentionMix::Gone) => Change::LeanBehind,
                        (Some(true), AttentionMix::Folded) => Change::LeanFolded,
                        _ => continue,
                    };
                    plan.insert(r.ord, change);
                }
            }
            Arm::AllStub => plan.extend(
                rows.iter()
                    .filter(|r| r.kernel != "native")
                    .map(|r| (r.ord, Change::Copy)),
            ),
            Arm::Merge { keys, .. } | Arm::MergePad { keys } => {
                let separate = matches!(arm, Arm::Merge { separate: true, .. });
                let pad = matches!(arm, Arm::MergePad { .. });
                ensure!(keys.len() >= 2, "a merge needs two or more operators");
                for start in selected(&keys[0]) {
                    let mut seq = vec![start];
                    for key in &keys[1..] {
                        let prev = seq[seq.len() - 1];
                        let Some(next) = rows[prev + 1..].iter().find(|r| {
                            (r.key == *key || r.op == *key) && r.merge_from == Some(prev)
                        }) else {
                            break;
                        };
                        seq.push(next.ord);
                    }
                    if seq.len() == keys.len() && seq.iter().all(|i| !plan.contains_key(i)) {
                        let outputs: usize = seq.iter().map(|&i| rows[i].outputs.len()).sum();
                        ensure!(
                            2 * outputs < BUFFERS,
                            "one stub cannot bind {outputs} outputs"
                        );
                        if separate {
                            plan.extend(seq.into_iter().map(|i| (i, Change::Copy)));
                        } else {
                            let rest = seq.iter().skip(1);
                            plan.extend(rest.map(|&i| (i, Change::Merged { pad })));
                            plan.insert(start, Change::Merge(seq));
                        }
                    }
                }
            }
            Arm::Insert { kind, key } => {
                plan.extend(
                    selected(key)
                        .into_iter()
                        .map(|i| (i, Change::Insert(*kind))),
                );
            }
            Arm::SumUnit { key } => {
                let sums = rows.iter().filter(|r| r.kernel == "sum_partial");
                let ords = match key.as_str() {
                    "sums" => sums.map(|r| r.ord).collect(),
                    _ => selected(key),
                };
                for i in ords {
                    if let Some(checks) = &self.unit_checks
                        && !self.units.contains_key(&i)
                    {
                        let check = checks.iter().find(|c| c.ord == i);
                        let why = check.and_then(|c| c.error.as_deref());
                        bail!("call {i}: {}", why.unwrap_or("not a TP sum"));
                    }
                    plan.insert(i, Change::Unit);
                }
            }
            Arm::Variant { key, name } | Arm::VariantAlone { key, name } => {
                for i in selected(key) {
                    let made = self.variants.get(&(name.clone(), i));
                    let made =
                        made.with_context(|| format!("{name} was not built for call {i}"))?;
                    plan.insert(i, Change::Variant(Rc::clone(made)));
                }
            }
            Arm::Iso { key, .. }
            | Arm::Hot { key }
            | Arm::Links { key }
            | Arm::StubChain { key, .. } => {
                let usable = |i: usize| match arm {
                    Arm::StubChain { .. } => true,
                    Arm::Iso { form: Some(f), .. } => relaunch::forms(&rows[i].kernel).contains(f),
                    _ => !matches!(self.records.calls[i].again, Again::No),
                };
                let ords = selected(key).into_iter().filter(|&i| usable(i));
                plan.extend(ords.map(|i| (i, Change::Chain)));
            }
        }
        ensure!(!plan.is_empty(), "no supported occurrence for {arm:?}");
        Ok(plan)
    }

    /// A layer's dense weight and its scales.
    fn dense(&self, w: Dense, layer: usize) -> Result<&[Array]> {
        let mut calls = self.census().iter().filter(|r| r.layer == layer);
        let mut find = |kernel: &str| calls.find(|r| r.kernel == kernel);
        let row = match w {
            Dense::WqB => find("v41_decode_wqb_rope_nb_m8g32"),
            Dense::WoA => find("v41_decode_woa_nb"),
            // The one that follows wo_a.
            Dense::WoB => {
                find("v41_decode_woa_nb").and_then(|_| find("v41_decode_gemv_fp8_nb_m8g32_m8g32"))
            }
        };
        let row = row.with_context(|| format!("layer {layer} has no {w:?} in rows kernels"))?;
        Ok(&self.records.calls[row.ord].inputs[1..3])
    }

    /// One call after the other on the recorded inputs, each made to depend on the one before.
    fn chain(
        &mut self,
        arm: &Arm,
        plan: &Plan,
        lead: &dyn Fn() -> Result<()>,
    ) -> Result<Measurement> {
        let mut ords: Vec<_> = plan.keys().copied().collect();
        ords.sort_unstable();
        match arm {
            Arm::Hot { .. } => ords = vec![ords[0]; ords.len()],
            Arm::StubChain { count: Some(n), .. } => ords = vec![ords[0]; *n],
            _ => {}
        }
        let links = matches!(arm, Arm::Links { .. });
        ensure!(!links || ords.len() > 1, "a chain of one call has no links");
        let changed = links || matches!(arm, Arm::StubChain { tiny: true, .. });
        let first = !self.checked.contains(arm);
        let compare = first && !changed;
        // Values that the chain copies, computed before it starts.
        let small = |&i: &usize| -> Result<(usize, Vec<Array>)> {
            let call = &self.records.calls[i];
            if matches!(arm, Arm::StubChain { .. }) {
                let one = |a: &Array| ops::zeros(&[1], a.dtype());
                return Ok((0, call.outputs.iter().map(one).collect::<Result<_>>()?));
            }
            if matches!(call.again, Again::Primitive(_)) {
                // MLX may make several nodes of it (an attention): only the activations reach all work.
                return Ok((0, vec![ops::contiguous(&call.inputs[0])?]));
            }
            let (j, input) = link(&call.inputs, &replaced(&self.census()[i]))?;
            Ok((j, vec![input]))
        };
        let small = ords.iter().map(small).collect::<Result<Vec<_>>>()?;
        eval(&small.iter().flat_map(|(_, v)| v).collect::<Vec<_>>())?;
        let mut last = Vec::new();
        let (mut checks, mut calls) = (Vec::new(), Vec::new());
        lead()?;
        let start = Instant::now();
        for (n, &i) in ords.iter().enumerate() {
            let call = &self.records.calls[i];
            let mut out = match arm {
                Arm::Links { .. } if n == 0 => continue,
                Arm::Links { .. } => {
                    let before = &self.records.calls[ords[n - 1]].outputs;
                    let deps = before.iter().chain(&last).collect::<Vec<_>>();
                    copy_stub(&deps, &small[n].1)?
                }
                Arm::StubChain { tiny, .. } => {
                    let inputs = call.inputs.iter().chain(&last).collect::<Vec<_>>();
                    copy_stub(&inputs, if *tiny { &small[n].1 } else { &call.outputs })?
                }
                Arm::Iso { form, .. } => self.alone(i, &last, &small[n], *form, None)?,
                Arm::VariantAlone { .. } => {
                    let Some(Change::Variant(variant)) = plan.get(&i) else {
                        bail!("call {i} has no variant");
                    };
                    self.alone(i, &last, &small[n], None, Some(variant))?
                }
                _ => self.alone(i, &last, &small[n], None, None)?,
            };
            if compare {
                checks.push((i, out.clone()));
            }
            if !links {
                let mut names = self.census()[i].outputs.iter();
                let ignored = &self.census()[i].ignored_outputs;
                out.retain(|_| names.next().is_none_or(|b| !ignored.contains(&b.name)));
            }
            if first {
                calls.push(out.clone());
            }
            last = out;
        }
        let build_us = start.elapsed().as_secs_f64() * 1e6;
        if let Err(e) = chained(&calls) {
            self.unavailable.insert(arm.clone(), e.to_string());
            return Ok(Measurement {
                wall_us: 0.0,
                build_us,
                digest_ok: false,
                occurrences: 0,
            });
        }
        drop(calls);
        eval(&last.iter().collect::<Vec<_>>())?;
        let mut measured = Measurement {
            wall_us: start.elapsed().as_secs_f64() * 1e6,
            build_us,
            digest_ok: true,
            occurrences: ords.len() - usize::from(links),
        };
        self.comm.check()?;
        for (i, actual) in checks {
            let row = &self.census()[i];
            for ((a, e), b) in actual
                .iter()
                .zip(&self.records.calls[i].outputs)
                .zip(&row.outputs)
            {
                if !row.ignored_outputs.contains(&b.name)
                    && graph::read_bytes(a)? != graph::read_bytes(e)?
                {
                    let why = format!("{} differs at call {i} (layer {})", b.name, row.layer);
                    self.unavailable.insert(arm.clone(), why);
                    measured.digest_ok = false;
                    return Ok(measured);
                }
            }
        }
        self.checked.insert(arm.clone());
        Ok(measured)
    }

    /// Call `i` on its recorded inputs, linked to `deps` as [`linked`] does.
    fn alone(
        &self,
        i: usize,
        deps: &[Array],
        link: &(usize, Vec<Array>),
        form: Option<Form>,
        variant: Option<&Variant>,
    ) -> Result<Vec<Array>> {
        let (call, row) = (&self.records.calls[i], &self.census()[i]);
        let inputs = linked(&call.inputs, deps, link)?;
        let inputs: Vec<_> = inputs.iter().collect();
        if let Some(variant) = variant {
            return variant.call(&inputs);
        }
        let (kernel, template, init_value) = match &call.again {
            Again::Kernel {
                kernel,
                template,
                init_value,
            } => (kernel, template, *init_value),
            Again::Primitive(build) => return Ok(vec![build(&inputs)?]),
            Again::No => bail!("not a kernel"),
        };
        let shapes: Vec<_> = call.outputs.iter().map(Array::shape).collect();
        let template: Vec<_> = template.iter().map(|(n, t)| (n.as_str(), *t)).collect();
        let c = KernelCall {
            inputs: &inputs,
            template: &template,
            grid: row.grid,
            threadgroup: row.threadgroup,
            out_shapes: &shapes.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            out_dtypes: &call.outputs.iter().map(Array::dtype).collect::<Vec<_>>(),
            init_value,
        };
        match form {
            Some(form) => relaunch::call(kernel, &c, form),
            None => kernel.build_untapped(&c),
        }
    }
}

/// `LAYER:KEY` or `KEY`.
pub fn select(member: &str) -> (Option<usize>, &str) {
    member
        .split_once(':')
        .and_then(|(layer, key)| Some((Some(layer.parse().ok()?), key)))
        .unwrap_or((None, member))
}

thread_local! {
    /// By dependency count and, per copied value, whether it is a scalar.
    static COPIERS: RefCell<HashMap<(usize, Vec<bool>), MetalKernel>> = RefCell::new(HashMap::new());
    static EMPTIES: RefCell<HashMap<usize, MetalKernel>> = RefCell::new(HashMap::new());
}

fn element_count(a: &Array) -> usize {
    a.shape().into_iter().map(|d| d as usize).product()
}

/// Buffers that Metal binds per dispatch.
const BUFFERS: usize = 31;

/// Bind the original dependencies as well as the saved outputs. Row-contiguous conversion of the
/// dependencies is deliberately off: they are not read by the copy. The saved sources are contiguous. Dependencies past
/// Metal's buffer count are only ordered in the graph, those with nothing left to compute first.
pub(super) fn copy_stub(deps: &[&Array], values: &[Array]) -> Result<Vec<Array>> {
    ensure!(!values.is_empty(), "a copy needs outputs");
    let room = BUFFERS.saturating_sub(2 * values.len());
    ensure!(room > 0, "a copy of {} outputs", values.len());
    if deps.len() > room {
        let (mut bound, done): (Vec<&Array>, Vec<&Array>) =
            deps.iter().partition(|a| !graph::name(a).is_empty());
        bound.extend(done);
        let rest = bound.split_off(room);
        let mut out = copy_stub(&bound, values)?;
        for dep in rest {
            out = graph::after(&out, dep)?;
        }
        return Ok(out);
    }
    let sizes: Vec<_> = values.iter().map(element_count).collect();
    let shapes: Vec<_> = values.iter().map(Array::shape).collect();
    let types: Vec<_> = values.iter().map(Array::dtype).collect();
    let args = deps.iter().copied().chain(values).collect::<Vec<_>>();
    COPIERS.with(|cache| {
        let mut cache = cache.borrow_mut();
        let kind = (deps.len(), shapes.iter().map(Vec::is_empty).collect());
        if let std::collections::hash_map::Entry::Vacant(entry) = cache.entry(kind.clone()) {
            let inputs = (0..deps.len())
                .map(|i| format!("dep{i}"))
                .chain((0..values.len()).map(|i| format!("src{i}")))
                .collect::<Vec<_>>();
            let outputs = (0..values.len())
                .map(|i| format!("dst{i}"))
                .collect::<Vec<_>>();
            let mut source = "uint i = thread_position_in_grid.x;\n".to_owned();
            for (j, &scalar) in kind.1.iter().enumerate() {
                // MLX binds a 0-d input as a reference, any other as a pointer.
                let index = if scalar { "" } else { "[i]" };
                source.push_str(&format!("if (i < N{j}) dst{j}[i] = src{j}{index};\n"));
            }
            entry.insert(MetalKernel::new(
                &format!("probe_copy_{}_{}", kind.0, values.len()),
                &inputs.iter().map(String::as_str).collect::<Vec<_>>(),
                &outputs.iter().map(String::as_str).collect::<Vec<_>>(),
                &source,
                "",
                false,
                false,
            )?);
        }
        let names: Vec<_> = (0..values.len()).map(|i| format!("N{i}")).collect();
        let tmpl: Vec<_> = names
            .iter()
            .zip(&sizes)
            .map(|(n, &s)| Ok((n.as_str(), TArg::Int(i32::try_from(s)?))))
            .collect::<Result<_>>()?;
        let threads = u32::try_from(*sizes.iter().max().unwrap())?.max(1);
        cache[&kind].build_untapped(&KernelCall {
            inputs: &args,
            template: &tmpl,
            grid: [threads, 1, 1],
            threadgroup: [threads.min(256), 1, 1],
            out_shapes: &shapes.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            out_dtypes: &types,
            init_value: None,
        })
    })
}

/// The empty dispatch that `Arm::Twice` adds to every copy.
#[derive(Clone, Copy)]
enum Second {
    No,
    Before,
    Beside,
}

fn second(arm: &Arm) -> Second {
    match arm {
        Arm::Twice { beside: true, .. } => Second::Beside,
        Arm::Twice { beside: false, .. } => Second::Before,
        _ => Second::No,
    }
}

impl Second {
    /// [`copy_stub`] with it.
    fn stub(self, deps: &[&Array], values: &[Array]) -> Result<Vec<Array>> {
        if matches!(self, Self::No) {
            return copy_stub(deps, values);
        }
        // As the copy, it binds first what is still to be computed.
        let (mut reads, done): (Vec<&Array>, Vec<&Array>) =
            bindable(deps).partition(|a| !graph::name(a).is_empty());
        reads.extend(done);
        reads.truncate(BUFFERS - 1);
        let marker = empty_marker(&reads.into_iter().cloned().collect::<Vec<_>>())?;
        if matches!(self, Self::Beside) {
            return graph::after(&copy_stub(deps, values)?, &marker);
        }
        let deps = std::iter::once(&marker).chain(deps.iter().copied());
        copy_stub(&deps.collect::<Vec<_>>(), values)
    }
}

struct Replay {
    records: Rc<Records>,
    /// The next call.
    ord: usize,
    units: HashMap<usize, Rc<UnitSum>>,
    plan: Plan,
    cadence: usize,
    /// The plan replaces native groups, so `seen` collects the calls' outputs, where such a group ends.
    group: bool,
    second: Second,
    seen: HashSet<usize>,
    /// The calls' outputs behind `seen` while they are still to be computed: a freed array's id may come back.
    held: Vec<Array>,
    /// Replace every computed native input, also of calls whose group an earlier call was recorded with.
    natives: bool,
    /// By id, the inputs replaced so far and what replaced them.
    swapped: HashMap<usize, (Array, Array)>,
    unavailable: Option<String>,
    /// Outputs of merged calls, until their turn.
    merged: HashMap<usize, Vec<Array>>,
    /// By merged call, what the first call of its merge reads.
    beside: HashMap<usize, Vec<Array>>,
    /// The recorded ids that merges bind besides their first call's inputs, and this run's arrays for them.
    required: HashSet<usize>,
    live: HashMap<usize, Array>,
    /// What `Change::Gone` kept.
    behind: Option<[Array; 2]>,
    /// Everything built so far is submitted.
    submitted: bool,
}

impl Replay {
    fn step(&mut self, name: &str) -> Result<usize> {
        let i = self.ord;
        self.ord += 1;
        ensure!(
            self.records.rows.get(i).is_some_and(|r| r.kernel == name),
            "replay call {i} ({name}) differs from the recording"
        );
        Ok(i)
    }

    /// What replaces input `j` of call `i` (a root's value: 0). `named`: the plan names its group.
    fn native(&mut self, i: usize, j: usize, value: &Array, named: bool) -> Result<Option<Array>> {
        let id = graph::id(value);
        if let Some((_, new)) = self.swapped.get(&id) {
            return Ok(Some(new.clone()));
        }
        if !named && !self.natives {
            return Ok(None);
        }
        let (leaves, nodes) = native_graph(value, |i| self.seen.contains(&i))?;
        if named && nodes.is_empty() {
            let why = "the group is already scheduled or aliases a recorded output";
            self.unavailable.get_or_insert_with(|| why.into());
        }
        let views = |a: &Array| VIEWS.contains(&graph::name(a).as_str());
        if nodes.is_empty() || element_count(value) == 0 || !named && nodes.iter().all(views) {
            return Ok(None);
        }
        let records = Rc::clone(&self.records);
        let saved = records.saved[i]
            .get(&j)
            .context("the input was not computed when recorded")?;
        let new = if saved.in_place {
            let mut value = vec![saved.value.clone()];
            for leaf in leaves.iter().filter(|a| !graph::name(a).is_empty()) {
                value = graph::after(&value, leaf)?;
            }
            value.remove(0)
        } else {
            let leaves = leaves.iter().collect::<Vec<_>>();
            let value = std::slice::from_ref(&saved.value);
            self.second.stub(&leaves, value)?.remove(0)
        };
        self.seen.insert(graph::id(&new));
        self.swapped.insert(id, (value.clone(), new.clone()));
        Ok(Some(new))
    }

    /// Forget the calls' outputs that are scheduled by now.
    fn settle(&mut self) {
        self.held.retain(|a| !graph::name(a).is_empty());
        let new = self.swapped.values().map(|(_, new)| new);
        self.seen = self.held.iter().chain(new).map(graph::id).collect();
    }

    fn merge(&mut self, seq: &[usize], args: &[&Array]) -> Result<Vec<Array>> {
        let first = seq[0];
        for &i in &seq[1..] {
            let reads = bindable(args).cloned().collect();
            self.beside.insert(i, reads);
        }
        let mut removed = HashSet::<usize>::new();
        let mut deps = Vec::new();
        let mut bound = HashSet::new();
        let mut values = Vec::new();
        let mut live_merge_inputs = HashMap::new();
        for (recorded, live) in self.records.calls[first].inputs.iter().zip(args) {
            live_merge_inputs.insert(graph::id(recorded), *live);
        }
        for &i in seq {
            let call = &self.records.calls[i];
            if i == first {
                deps.extend(args.iter().copied().filter(|a| bound.insert(graph::id(a))));
            } else {
                for src in &self.records.sources[i] {
                    let id = graph::id(&src.value);
                    if removed.contains(&id) {
                        continue;
                    }
                    let live = live_merge_inputs
                        .get(&id)
                        .copied()
                        .or_else(|| self.live.get(&id))
                        .or_else(|| src.producer.is_none().then_some(&src.value))
                        .context("merge source is not live")?;
                    if bound.insert(graph::id(live)) {
                        deps.push(live);
                    }
                }
            }
            removed.extend(self.records.output_ids[i].iter().copied());
            values.extend(call.outputs.iter().cloned());
        }
        let mut outs = copy_stub(&deps, &values)?.into_iter();
        for &i in seq {
            self.merged.insert(
                i,
                outs.by_ref()
                    .take(self.records.calls[i].outputs.len())
                    .collect(),
            );
        }
        Ok(self.merged.remove(&first).expect("first merged output"))
    }

    fn merged_outputs(&mut self, i: usize, inputs: &[&Array], pad: bool) -> Result<Vec<Array>> {
        let mut out = self.merged.remove(&i).context("merge output not built")?;
        let reads = self.beside.remove(&i).unwrap_or_default();
        if pad {
            out = graph::after(&out, &empty_marker(&reads)?)?;
        }
        // Keep each native predecessor in the eval graph at its original call. Its source buffers
        // were bound at the first dispatch, and its value isn't read by the copy.
        for (x, b) in inputs.iter().zip(&self.records.rows[i].inputs) {
            if b.from.starts_with("native:") {
                out = graph::after(&out, x)?;
            }
        }
        Ok(out)
    }

    /// Call `i` on `inputs` as the plan has it. `build` makes the kernel or sum itself, or its skeleton or relaunch.
    fn apply(
        &mut self,
        i: usize,
        inputs: &[&Array],
        build: &mut Rebuild<'_>,
    ) -> Result<Vec<Array>> {
        let records = Rc::clone(&self.records);
        let saved = &records.calls[i].outputs;
        let change = self.plan.get(&i).cloned();
        let mut inputs = inputs.to_vec();
        let ordered;
        match &change {
            Some(Change::Touch(t)) if t.side == Side::Before => {
                leo_mlx::async_eval(&[&t.build(&[])?])?;
            }
            Some(Change::Touch(t)) if t.side == Side::Beside => {
                // It binds what the call reads, so the call's barrier comes before it, and the call follows it in the
                // encoder without waiting for it.
                let deps = bindable(&inputs).collect::<Vec<_>>();
                let first = inputs.iter().position(|a| element_count(a) >= 8);
                let first = first.context("nothing to wait for")?;
                ordered = graph::after(&[inputs[first].clone()], &t.build(&deps)?)?;
                inputs[first] = &ordered[0];
            }
            _ => (),
        }
        self.submitted = false;
        let mut replaced = Vec::new();
        if self.group {
            for (j, x) in inputs.iter().enumerate() {
                let from = &records.rows[i].inputs[j].from;
                let named =
                    matches!(&change, Some(Change::Native { keys, .. }) if keys.contains(from));
                replaced.push(self.native(i, j, x, named)?);
            }
        }
        let inputs = inputs.iter().enumerate();
        let inputs = inputs.map(|(j, x)| replaced.get(j).and_then(Option::as_ref).unwrap_or(x));
        let inputs = &inputs.collect::<Vec<_>>()[..];
        let mut out = match &change {
            Some(Change::Copy | Change::Native { copy: true, .. }) => {
                self.second.stub(inputs, saved)?
            }
            Some(Change::Merge(seq)) => self.merge(seq, inputs)?,
            Some(Change::Merged { pad }) => self.merged_outputs(i, inputs, *pad)?,
            Some(Change::Unit) => vec![self.units[&i].sum(inputs[0])?],
            Some(Change::Gone) => {
                self.behind = Some([inputs[0].clone(), inputs[5].clone()]);
                saved.clone()
            }
            Some(Change::LeanBehind | Change::LeanFolded) => {
                let kept = self.behind.take().context("nothing to wait for")?;
                let inputs = inputs.iter().copied().chain(&kept).collect::<Vec<_>>();
                build(change.as_ref(), &inputs, saved)?
            }
            Some(Change::Variant(variant)) => variant.call(inputs)?,
            _ => build(change.as_ref(), inputs, saved)?,
        };
        match &change {
            Some(Change::Insert(kind)) => inserted(*kind, &mut out)?,
            Some(Change::Touch(t)) if t.side == Side::Behind => {
                inserted(Insert::Commit, &mut out)?;
                leo_mlx::async_eval(&[&t.build(&[&out[0]])?])?;
                self.submitted = true;
            }
            _ => (),
        }
        if self.group {
            self.seen.extend(out.iter().map(graph::id));
            self.held.extend(out.iter().cloned());
        }
        if !self.required.is_empty() {
            for (id, a) in records.output_ids[i].iter().zip(&out) {
                if self.required.contains(id) {
                    self.live.insert(*id, a.clone());
                }
            }
        }
        Ok(out)
    }
}

/// (the change if `build` makes it, the inputs, the recorded outputs).
type Rebuild<'a> = dyn FnMut(Option<&Change>, &[&Array], &[Array]) -> Result<Vec<Array>> + 'a;

struct ReplayTap(Rc<RefCell<Replay>>);

impl tap::Tap for ReplayTap {
    fn layer(&mut self, _layer: usize) {
        self.0.borrow_mut().settle();
    }

    fn eval_layer(&mut self, layer: usize, layers: usize) -> bool {
        let r = self.0.borrow();
        !r.submitted && (layer + 1 == layers || (layer + 1).is_multiple_of(r.cadence))
    }

    fn kernel(
        &mut self,
        k: &MetalKernel,
        c: &KernelCall<'_>,
        build: &mut tap::Build<'_>,
    ) -> Result<Vec<Array>> {
        let mut r = self.0.borrow_mut();
        let i = r.step(k.name())?;
        r.apply(i, c.inputs, &mut |change, inputs, saved| {
            let c = KernelCall { inputs, ..*c };
            match change {
                Some(Change::Skeleton { touch }) => skeleton::call(k, &c, saved, *touch),
                Some(Change::Relaunch(form)) => relaunch::call(k, &c, *form),
                Some(Change::Lean) => lean::call(k, &c, saved, lean::Pair::Own),
                Some(Change::LeanBehind) => lean::call(k, &c, saved, lean::Pair::Behind),
                Some(Change::LeanFolded) => lean::call(k, &c, saved, lean::Pair::Folded),
                _ => build(&c),
            }
        })
    }

    fn collective(
        &mut self,
        name: &str,
        input: &Array,
        build: &mut dyn FnMut(&Array) -> Result<Array>,
    ) -> Result<Array> {
        let mut r = self.0.borrow_mut();
        let i = r.step(name)?;
        let out = r.apply(i, &[input], &mut |_, x, _| Ok(vec![build(x[0])?]))?;
        out.into_iter().next().context("no collective output")
    }

    fn primitive(&mut self, name: &str, inputs: &[&Array], build: tap::Primitive) -> Result<Array> {
        let mut r = self.0.borrow_mut();
        let i = r.step(name)?;
        let out = r.apply(i, inputs, &mut |_, x, _| Ok(vec![build(x)?]))?;
        out.into_iter().next().context("no primitive output")
    }

    fn root(&mut self, _name: &str, value: &mut Array) -> Result<()> {
        let mut r = self.0.borrow_mut();
        let i = r.step("native")?;
        if r.group {
            let named = !r.natives && r.plan.contains_key(&i);
            if let Some(replacement) = r.native(i, 0, value, named)? {
                *value = replacement;
            }
        }
        Ok(())
    }
}

/// The arrays that any kernel can bind: MLX binds those shorter than eight elements in the constant space.
fn bindable<'a>(inputs: &[&'a Array]) -> impl Iterator<Item = &'a Array> {
    inputs.iter().copied().filter(|a| element_count(a) >= 8)
}

fn inserted(kind: Insert, out: &mut [Array]) -> Result<()> {
    match kind {
        Insert::Commit => leo_mlx::async_eval(&out.iter().collect::<Vec<_>>())?,
        Insert::Encoder => {
            let split = ops::encoder_split(&out[0])?;
            let ordered = graph::after(out, &split)?;
            for (a, b) in out.iter_mut().zip(ordered) {
                *a = b;
            }
        }
        Insert::Empty => {
            // The marker reads what the call wrote, so a barrier precedes it. Later consumers keep the original
            // buffers: they follow the marker in the encoder but do not wait for it.
            let marker = empty_marker(out)?;
            let ordered = graph::after(out, &marker)?;
            for (a, b) in out.iter_mut().zip(ordered) {
                *a = b;
            }
        }
    }
    Ok(())
}

fn empty_marker(deps: &[Array]) -> Result<Array> {
    EMPTIES.with(|cache| {
        let mut cache = cache.borrow_mut();
        let n = deps.len();
        if let std::collections::hash_map::Entry::Vacant(entry) = cache.entry(n) {
            let names = (0..n).map(|i| format!("dep{i}")).collect::<Vec<_>>();
            entry.insert(MetalKernel::new(
                &format!("probe_empty_{n}"),
                &names.iter().map(String::as_str).collect::<Vec<_>>(),
                &["tag"],
                "tag[0] = 0;",
                "",
                false,
                false,
            )?);
        }
        Ok(cache[&n]
            .build_untapped(&KernelCall {
                inputs: &deps.iter().collect::<Vec<_>>(),
                template: &[],
                grid: [1; 3],
                threadgroup: [1; 3],
                out_shapes: &[&[1]],
                out_dtypes: &[Dtype::U32],
                init_value: None,
            })?
            .remove(0))
    })
}

fn message_count(a: &Array) -> Result<u32> {
    let shape = a.shape();
    ensure!(!shape.is_empty(), "scalar TP partial");
    Ok(u32::try_from(
        shape[..shape.len() - 1].iter().product::<i32>(),
    )?)
}

pub(super) struct UnitSum {
    ll: UnitWindow,
    dense: Option<UnitWindow>,
}

impl UnitSum {
    pub(super) fn sum(&self, input: &Array) -> Result<Array> {
        let rows = message_count(input)?;
        let input = ops::contiguous(input)?;
        match &self.dense {
            Some(dense) => all_sum_unit_striped(&input, &self.ll, dense, rows),
            None => all_sum_unit(&input, &self.ll, rows),
        }
    }
}

fn unit_links(comm: &dyn Collective) -> Result<u32> {
    let rank = comm.rank();
    let path =
        std::env::var("MLX_IBV_DEVICES").context("TP sum unit requires the launch's device map")?;
    Ok(leo_tp::ibv_devices(&std::fs::read_to_string(path)?, rank, 1 - rank)?.len() as u32)
}

/// The unit of sum `ord` with the peer's partial of `x` in place, after comparing what it gives with the real sum. The
/// partial is gathered under its ordinal and shape: a mix-up between the ranks must not pass as a peer message.
fn check_unit(
    comm: &dyn Collective,
    ord: usize,
    links: u32,
    x: &Array,
    expected: &Array,
) -> Result<UnitSum> {
    use half::bf16;
    let rows = message_count(x)?;
    let cols = x.shape().last().copied().unwrap_or_default() as usize;
    ensure!(
        x.dtype() == Dtype::BF16
            && (1..=tpc::MAX_MSGS).contains(&rows)
            && cols > 0
            && cols.is_multiple_of(4),
        "unsupported TP sum geometry"
    );
    let header = [u32::try_from(ord)?, rows, u32::try_from(cols)?];
    let mut tagged = header.to_vec();
    tagged.extend(x.to_vec::<bf16>()?.iter().map(|v| u32::from(v.to_bits())));
    let n = tagged.len();
    let gathered = comm
        .all_gather(&Array::from_slice(&tagged, &[i32::try_from(n)?]))?
        .to_vec::<u32>()?;
    ensure!(gathered.len() == 2 * n, "TP sum peer gather shape");
    let (peer_header, peer) = gathered[(1 - comm.rank()) * n..][..n].split_at(header.len());
    ensure!(
        peer_header == header,
        "TP sum gather paired different call ordinals or geometries"
    );
    let peer: Vec<_> = peer.iter().map(|&v| bf16::from_bits(v as u16)).collect();
    let unit = pack_peer(&peer, rows as usize, cols, links);
    let (real, got) = (expected.to_vec::<bf16>()?, unit.sum(x)?.to_vec::<bf16>()?);
    ensure!(real.len() == got.len(), "TP sum unit output shape");
    if let Some(i) = (0..real.len()).find(|&i| real[i].to_bits() != got[i].to_bits()) {
        bail!(
            "the unit gives {} for the sum's {} at row {} col {}",
            got[i],
            real[i],
            i / cols,
            i % cols
        );
    }
    Ok(unit)
}

pub(super) fn pack_peer(bits: &[half::bf16], rows: usize, cols: usize, links: u32) -> UnitSum {
    let n_ll = leo_tp::split(rows as u32, links) as usize;
    let ll = pack_window(&bits[..n_ll * cols], rows, cols, false);
    let dense = (n_ll < rows).then(|| pack_window(&bits[n_ll * cols..], rows, cols, true));
    UnitSum { ll, dense }
}

/// Private short rings have no cross-sum hazards or RDMA. The wire packing, workgroups and split match production.
fn pack_window(bits: &[half::bf16], slots: usize, cols: usize, dense: bool) -> UnitWindow {
    let line_bytes = cols / 4 * tpc::LINE;
    let slot_bytes = line_bytes.next_multiple_of(tpc::PAGE);
    let send_off = tpc::OFF_RINGS;
    let recv_off = send_off + slots * slot_bytes;
    let mut words = vec![0u32; (recv_off + slots * slot_bytes) / 4];
    words[tpc::I_STATS + tpc::ST_TIMEOUT_FIRST] = u32::MAX;
    let pair = |q: &[half::bf16], i: usize| {
        u32::from(q[i].to_bits()) | (u32::from(q[i + 1].to_bits()) << 16)
    };
    for (row, x) in bits.chunks_exact(cols).enumerate() {
        let seq = row as u32 + 1;
        let base = (recv_off + row * slot_bytes) / 4;
        if dense {
            for (j, q) in x.as_chunks::<2>().0.iter().enumerate() {
                words[base + j] = pair(q, 0);
            }
            words[base + cols / 2..base + cols / 2 + 2].fill(seq);
            words[tpc::I_ARR + row] = seq;
        } else {
            for (j, q) in x.as_chunks::<4>().0.iter().enumerate() {
                words[base + 4 * j..base + 4 * j + 4].copy_from_slice(&[
                    pair(q, 0),
                    seq,
                    pair(q, 2),
                    seq,
                ]);
            }
        }
    }
    UnitWindow {
        window: Array::from_slice(&words, &[words.len() as i32]),
        seq: 1,
        send_off: send_off as u64,
        recv_off: recv_off as u64,
        maxpolls: 1024,
        stride: (slot_bytes / tpc::LINE) as u32,
        slots: slots as u32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use leo_tp::Identity;

    use crate::dspark::{
        ProbeInputs,
        tests::draft,
        verify::tests::{Case, model},
    };

    #[test]
    fn broken_chains_are_refused() {
        let _gpu = leo_mlx::test::gpu_lock();
        let weight = ops::zeros(&[4], Dtype::F32).unwrap();
        let work = |x: &Array| ops::add(&ops::exp(x).unwrap(), &weight).unwrap();
        let first = vec![work(&weight), work(&weight)];
        let both = ops::add(&first[0], &first[1]).unwrap();
        chained(&[first.clone(), vec![work(&both)]]).unwrap();
        let why = |calls: &[Vec<Array>]| chained(calls).unwrap_err().to_string();
        // The second call does not take the link.
        let got = why(&[first.clone(), vec![work(&weight)]]);
        assert!(got.contains("call 1 does not wait"), "{got}");
        // It takes the link last: its product may run beside the first call.
        let late = ops::add(&ops::exp(&weight).unwrap(), &both).unwrap();
        let got = why(&[first.clone(), vec![late]]);
        assert!(
            got.contains("does not wait") && got.contains("Exp"),
            "{got}"
        );
        let got = why(&[first.clone(), vec![work(&first[0])]]);
        assert!(got.contains("drops an output"), "{got}");
    }

    #[test]
    fn unit_sums_ll_and_dense_bits() {
        let _gpu = leo_mlx::test::gpu_lock();
        for rows in [1, 2, 8, 9, 12, 17, 32] {
            unit_sum_of(rows);
        }
    }

    fn unit_sum_of(rows: usize) {
        const COLS: usize = 5120;
        let a = (0..rows * COLS)
            .map(|i| half::bf16::from_f32((i % 127) as f32 * 0.03125))
            .collect::<Vec<_>>();
        let b = (0..rows * COLS)
            .map(|i| half::bf16::from_f32((i % 89) as f32 * -0.0625))
            .collect::<Vec<_>>();
        let expect = a
            .iter()
            .zip(&b)
            .map(|(x, y)| half::bf16::from_f32(x.to_f32() + y.to_f32()).to_bits())
            .collect::<Vec<_>>();
        let x = Array::from_slice(&a, &[rows as i32, COLS as i32]);
        for links in [1, 2] {
            let unit = pack_peer(&b, rows, COLS, links);
            let striped = links == 2 && rows >= leo_tp::dense_min() as usize;
            assert_eq!(unit.dense.is_some(), striped);
            let got = unit.sum(&x).unwrap().to_vec::<half::bf16>().unwrap();
            assert_eq!(
                got.into_iter().map(half::bf16::to_bits).collect::<Vec<_>>(),
                expect
            );
        }
    }
    #[test]
    fn unit_calibration_rejects_another_occurrence() {
        use half::bf16;
        struct Peer {
            rank: usize,
            ord: u32,
        }
        impl Collective for Peer {
            fn rank(&self) -> usize {
                self.rank
            }
            fn size(&self) -> usize {
                2
            }
            fn sum_partial(&self, _: &Array) -> Result<Array> {
                unreachable!()
            }
            fn all_sum(&self, _: &Array) -> Result<Array> {
                unreachable!()
            }
            fn all_gather(&self, x: &Array) -> Result<Array> {
                let local = x.to_vec::<u32>()?;
                let mut peer = vec![u32::from(bf16::from_f32(2.0).to_bits()); local.len()];
                peer[..3].copy_from_slice(&[self.ord, 2, 8]);
                let duplex = if self.rank == 0 {
                    [local, peer]
                } else {
                    [peer, local]
                }
                .concat();
                Ok(Array::from_slice(&duplex, &[duplex.len() as i32]))
            }
            fn window(&self) -> leo_tp::WindowCtx {
                unreachable!()
            }
            fn check(&self) -> Result<()> {
                Ok(())
            }
        }
        let _gpu = leo_mlx::test::gpu_lock();
        let x = Array::from_slice(&[bf16::from_f32(1.0); 16], &[2, 8]);
        let mut expected = [bf16::from_f32(3.0); 16];
        let y = Array::from_slice(&expected, &[2, 8]);
        for rank in [0, 1] {
            check_unit(&Peer { rank, ord: 5 }, 5, 2, &x, &y).unwrap();
            let e = check_unit(&Peer { rank, ord: 6 }, 5, 2, &x, &y)
                .err()
                .unwrap();
            assert!(e.to_string().contains("different call ordinals"), "{e}");
        }
        expected[11] = bf16::from_f32(4.0);
        let y = Array::from_slice(&expected, &[2, 8]);
        let e = check_unit(&Peer { rank: 0, ord: 5 }, 5, 2, &x, &y)
            .err()
            .unwrap();
        assert!(
            e.to_string().ends_with("3 for the sum's 4 at row 1 col 3"),
            "{e}"
        );
    }

    fn fixture(name: &'static str, rows: usize, test: impl FnOnce(&mut Arms<'_>)) {
        let _guard = leo_mlx::test::gpu_lock();
        let m = model();
        let d = draft(&m);
        let case = Case::open(name);
        let ids = case.ids(rows);
        let cache = case.prefill(&m.cfg);
        let inputs = ProbeInputs::fixture(&m, &d, &ids).unwrap();
        let snap = Snapshot {
            depth: rows - 1,
            rows,
            draft_rows: 1,
            pos: case.before() as u32,
            ids,
            inputs,
            cache,
        };
        let comm = Identity::new(0, 1);
        let mut arms = Arms::record(&m, &d, &snap, &comm, Pass::Verify).unwrap();
        test(&mut arms);
    }

    /// A running sampled request at `depth`: the activation and one verify are done, so its grow slots are chained.
    fn live(
        depth: usize,
        test: impl FnOnce(&Model, &Draft, &Identity, crate::dspark::Cycle, crate::Cache),
    ) {
        use crate::dspark::{
            Cycle, Sampling,
            tests::{prompt_taps, refs_sequence, u32s},
        };
        use rand_core::SeedableRng;

        let _gpu = leo_mlx::test::gpu_lock();
        let m = model();
        let d = draft(&m);
        let comm = Identity::new(0, 1);
        let (mut cache, doc) = refs_sequence("s2", &m.cfg);
        let mut cycle = Cycle::start(
            &m,
            &d,
            &mut cache,
            &u32s(&doc["prompt_ids"]),
            &prompt_taps("s2"),
            depth,
            &[],
            Sampling::Sampled {
                temperature: 1.0,
                top_p: 0.95,
                rng: rand_chacha::ChaCha20Rng::seed_from_u64(7),
            },
            &comm,
        )
        .unwrap();
        for _ in 0..2 {
            cycle.step(&m, &d, &mut cache, &LIMITS, &comm).unwrap();
        }
        test(&m, &d, &comm, cycle, cache);
    }

    const LIMITS: crate::dspark::Limits<'static> = crate::dspark::Limits {
        max_emit: 8,
        stop: &|_| false,
    };

    #[test]
    fn scalar_native_group_keeps_bits() {
        // From depth 2 the draft's outputs hold its keep count, a 0-d array no tapped kernel consumes.
        live(2, |m, d, comm, cycle, cache| {
            let snap = super::super::cycle::next_block(&cycle, m, &cache).unwrap();
            let mut arms = Arms::record(m, d, &snap, comm, Pass::Draft).unwrap();
            let row = arms
                .census()
                .iter()
                .find(|r| r.kernel == "native" && r.outputs[0].shape.is_empty())
                .expect("a scalar output of the draft");
            let arm = Arm::Loo {
                keys: vec![row.native[0].clone()],
            };
            assert!(arms.run(&arm).unwrap().digest_ok);
            assert!(arms.unsupported_reason(&arm).is_none());
        });
    }

    #[test]
    fn copies_of_mixed_ranks() {
        let _gpu = leo_mlx::test::gpu_lock();
        let long = Array::from_slice(&(0..300).collect::<Vec<i32>>(), &[3, 100]);
        let values = [
            ops::reshape(&Array::from_slice(&[7i32], &[1]), &[]).unwrap(),
            long.clone(),
            Array::from_slice(&[1.5f32, -2.0], &[2]),
        ];
        let copies = copy_stub(&[&long, &values[0]], &values).unwrap();
        for (copy, value) in copies.iter().zip(&values) {
            assert_eq!(copy.shape(), value.shape());
            assert_eq!(
                graph::read_bytes(copy).unwrap(),
                graph::read_bytes(value).unwrap()
            );
        }
    }

    #[test]
    fn live_sampled_packet_and_draft() {
        live(1, live_packet_and_draft);
    }

    fn live_packet_and_draft(
        m: &Model,
        d: &Draft,
        comm: &Identity,
        mut cycle: crate::dspark::Cycle,
        mut cache: crate::Cache,
    ) {
        let snap = super::super::cycle::next_block(&cycle, m, &cache).unwrap();
        assert_eq!(snap.rows, 2);
        let out = snap
            .inputs
            .verify(m, &mut fork_cache(&snap.cache, false).unwrap(), comm)
            .unwrap();
        let [packet, lps] = out.packet();
        let packet = packet.to_vec::<i32>().unwrap();
        let got = cycle.step(m, d, &mut cache, &LIMITS, comm).unwrap();
        let n = got.tokens.len();
        assert_eq!(packet[0] as usize + 1, n);
        assert_eq!(
            packet[1..1 + n],
            got.tokens.iter().map(|&id| id as i32).collect::<Vec<_>>()
        );
        assert_eq!(
            lps.to_vec::<f32>().unwrap()[..n]
                .iter()
                .map(|p| p.to_bits())
                .collect::<Vec<_>>(),
            got.logprobs.iter().map(|p| p.to_bits()).collect::<Vec<_>>()
        );
        let mut arms = Arms::record(m, d, &snap, comm, Pass::Draft).unwrap();
        assert!(arms.run(&Arm::Full).unwrap().digest_ok);
        let row = arms
            .census()
            .iter()
            .find(|r| r.kernel != "native" && r.kernel != "sum_partial")
            .unwrap();
        let group = Arm::Loo {
            keys: vec![format!("{}:{}", row.layer, row.key), "all_gather#0".into()],
        };
        assert!(arms.run(&group).unwrap().digest_ok);
        assert!(arms.unsupported_reason(&group).is_none());
    }

    #[test]
    fn isolation_skips_unwritten_outputs() {
        fixture("300-random", 2, |a| {
            for fold in ["pair", "pv_merge", "gate"] {
                let name = format!("leo_verify_fold_{fold}");
                let calls = a.census().iter().filter(|r| r.kernel == name).count();
                assert_eq!(calls, a.model.cfg.n_layers(), "{name}");
            }
            for (kernel, output) in [
                ("v41_decode_gemv_fp8_nb_m8g32_m8g32", "yb"),
                ("leo_verify_fold_pair", "xn"),
            ] {
                let mut rows = a.census().iter().filter(|r| r.kernel == kernel);
                let row = rows.next().unwrap();
                assert_eq!(
                    (row.layer, &row.ignored_outputs[..]),
                    (0, &[output.to_owned()][..])
                );
                // Layer 2 compresses: it reads the normed rows.
                let source = rows.find(|r| r.layer == 2).unwrap();
                assert_eq!(source.ignored_outputs.is_empty(), output == "xn");
                let key = row.key.clone();
                for arm in [
                    Arm::Iso {
                        key: key.clone(),
                        form: None,
                    },
                    Arm::Hot { key },
                ] {
                    assert!(a.run(&arm).unwrap().digest_ok);
                }
            }
        });
    }

    /// The folded P·V reads the KV rows that the scores read, not the whole compressed cache.
    #[test]
    fn folded_pv_roof_reads_the_selected_rows() {
        use super::super::controls::control;
        fixture("1101-random", 2, |a| {
            let kv = |kernel: &str| {
                let row = a
                    .census()
                    .iter()
                    .find(|r| r.layer == 2 && r.kernel == kernel);
                let row = row.unwrap();
                let (inputs, outputs) = a.captured(row.ord).unwrap();
                let read = control("roof", row, inputs, outputs).unwrap().unwrap();
                read.validate().unwrap();
                let others = row
                    .inputs
                    .iter()
                    .filter(|b| !matches!(b.name.as_str(), "window_all" | "pooled_all"));
                read.bytes() - others.map(|b| b.bytes).sum::<usize>()
            };
            let rows = kv("leo_verify_fold_pv_merge");
            assert_eq!(rows, kv("v41_decode_attn_scores_bq"));
            assert!(rows > 2 * 128 * 528);
        });
    }

    #[test]
    fn relaunches_keep_bits() {
        fixture("300-random", 2, |a| {
            let keys: std::collections::BTreeSet<_> = a
                .census()
                .iter()
                .filter(|r| !relaunch::forms(&r.kernel).is_empty())
                .map(|r| r.key.clone())
                .collect();
            assert_eq!(keys.len(), 3, "{keys:?}");
            for key in keys {
                for &form in relaunches(&key) {
                    let arms = [
                        Arm::Relaunch {
                            key: key.clone(),
                            form,
                        },
                        Arm::Iso {
                            key: key.clone(),
                            form: Some(form),
                        },
                    ];
                    for arm in arms {
                        let got = a.run(&arm).unwrap();
                        assert!(
                            got.digest_ok && got.occurrences > 1,
                            "{arm:?}: {:?}",
                            a.unsupported_reason(&arm)
                        );
                    }
                }
            }
        });
    }

    fn lookahead(weights: &[Dense], place: Place, lines: Lines) -> Arm {
        Arm::Lookahead {
            weights: weights.to_vec(),
            place,
            lines,
        }
    }

    #[test]
    fn lookahead_keeps_bits() {
        fixture("300-random", 2, |a| {
            let layers = a.model.cfg.n_layers();
            let all = [Dense::WqB, Dense::WoA, Dense::WoB];
            for lines in [Lines::Next, Lines::Other, Lines::Nothing] {
                let got = a.run(&lookahead(&all, Place::Ahead, lines)).unwrap();
                assert_eq!(got.occurrences, layers - 1);
            }
            let after = |key: &str, ahead| {
                let key = key.into();
                Place::After { key, ahead }
            };
            let beside = |key: &str, ahead| {
                let key = key.into();
                Place::Beside { key, ahead }
            };
            for (place, ahead) in [
                (after("leo_moe_rows_up#0", 1), 1),
                (after("v41_decode_hc_post_b#0", 1), 1),
                (beside("v41_decode_attn_scores_bq#0", 0), 0),
                (beside("leo_verify_fold_pv_merge#0", 0), 0),
            ] {
                let got = a.run(&lookahead(&all[1..], place, Lines::Next)).unwrap();
                assert_eq!(got.occurrences, layers - ahead);
            }
            // wo_b is the product of wo_a's rows, [dim, 4 groups of 1024].
            let wo_b = a.dense(Dense::WoB, 1).unwrap()[0].shape();
            assert_eq!(wo_b, [5120, 1024]);
            let absent = lookahead(&all, after("none#0", 0), Lines::Next);
            assert!(a.unsupported_reason(&absent).is_some());
        });
    }

    #[test]
    fn lean_mixes_keep_bits() {
        fixture("1101-random", 2, |a| {
            let layers = a.model.cfg.n_layers();
            for (attention, halves) in [
                (AttentionMix::Whole, 1),
                (AttentionMix::Lean, 2),
                (AttentionMix::Gone, 2),
                (AttentionMix::Folded, 2),
            ] {
                let got = a.run(&Arm::Lean(attention)).unwrap();
                assert_eq!(got.occurrences, 2 * layers * halves);
            }
        });
    }

    #[test]
    fn tap_off_and_recording_keep_bits_r2() {
        tap_off_and_recording(2);
    }

    #[test]
    fn tap_off_and_recording_keep_bits_r5() {
        tap_off_and_recording(5);
    }

    fn tap_off_and_recording(rows: usize) {
        fixture("300-random", rows, |a| {
            a.run(&Arm::Null).unwrap();
            a.run(&Arm::Full).unwrap();
        });
    }

    #[test]
    fn loo_keeps_bits() {
        fixture("1101-random", 2, |a| {
            let keys: Vec<_> = a
                .census()
                .iter()
                .filter(|r| r.layer == 2 && r.kernel != "native")
                .map(|r| format!("2:{}", r.key))
                .collect();
            assert!(keys.len() > 3);
            // Every key once, in three runs, never beside its neighbour.
            for first in 0..3 {
                let keys = keys.iter().skip(first).step_by(3).cloned().collect();
                a.run(&Arm::Loo { keys }).unwrap();
            }
            a.run(&Arm::AllStub).unwrap();
        });
    }

    #[test]
    fn insertions_and_cadence_keep_bits() {
        fixture("300-random", 2, |a| {
            let keys: Vec<_> = a
                .census()
                .iter()
                .filter(|r| r.layer == 0 && r.kernel != "native" && r.kernel != "sum_partial")
                .take(3)
                .map(|r| r.key.clone())
                .collect();
            for (key, kind) in
                keys.into_iter()
                    .zip([Insert::Empty, Insert::Encoder, Insert::Commit])
            {
                a.run(&Arm::Insert { kind, key }).unwrap();
            }
            for every in [1, 4, 8] {
                a.run(&Arm::Cadence { every }).unwrap();
            }
        });
    }

    #[test]
    fn merge_keeps_bits() {
        fixture("300-random", 2, |a| {
            let b = a
                .census()
                .iter()
                .find(|r| r.merge_from.is_some())
                .expect("merge candidate");
            let first = &a.census()[b.merge_from.unwrap()];
            let keys = vec![first.key.clone(), b.key.clone()];
            for separate in [true, false] {
                assert!(
                    a.run(&Arm::Merge {
                        keys: keys.clone(),
                        separate
                    })
                    .unwrap()
                    .digest_ok
                );
            }
        });
    }

    #[test]
    fn native_group_keeps_bits() {
        fixture("300-random", 2, |a| {
            let row = a
                .census()
                .iter()
                .find(|r| !r.native.is_empty() && r.kernel != "native")
                .unwrap();
            let arm = Arm::Loo {
                keys: vec![format!("{}:{}", row.layer, row.native[0])],
            };
            assert!(a.run(&arm).unwrap().digest_ok);
        });
    }

    #[test]
    fn census_is_the_graph() {
        fixture("300-random", 2, |a| {
            let r = a.census();
            assert_eq!(
                r.iter()
                    .filter(|row| row.layer == 0 && row.kernel == "sum_partial")
                    .count(),
                2
            );
            for (i, row) in r.iter().enumerate() {
                assert_eq!(row.ord, i);
                for b in &row.inputs {
                    if let Some(ord) = b
                        .from
                        .strip_prefix("op:")
                        .or_else(|| b.from.strip_prefix("sum:"))
                    {
                        assert!(ord.parse::<usize>().unwrap() < i, "{}: {}", row.key, b.from);
                    }
                }
            }
        });
    }

    #[test]
    fn stub_keeps_boundaries() {
        use leo_mlx_sys::tp;
        fixture("300-random", 2, |a| {
            let row = a
                .census()
                .iter()
                .find(|r| r.layer == 0 && r.kernel.contains("wqb_rope"))
                .unwrap();
            let loo = Arm::Loo {
                keys: vec![row.key.clone()],
            };
            let [skeleton, zero] = [true, false].map(|touch| Arm::Skeleton { key: None, touch });
            let thinned = a.run(&skeleton).unwrap().occurrences;
            assert!(thinned > 100);
            assert_eq!(a.run(&zero).unwrap().occurrences, thinned);
            a.run(&Arm::Full).unwrap();
            a.run(&loo).unwrap();
            let siblings = [
                (Dense::WoA, "v41_decode_attn_scores_bq#0"),
                (Dense::WoA, "leo_verify_fold_pv_merge#0"),
                (Dense::WoB, "leo_verify_fold_pv_merge#0"),
            ]
            .map(|(w, key)| {
                let place = Place::Beside {
                    key: key.into(),
                    ahead: 0,
                };
                lookahead(&[w], place, Lines::Next)
            });
            let place = Place::After {
                key: "v41_decode_hc_post_b#0".into(),
                ahead: 1,
            };
            let behind = lookahead(&[Dense::WoA], place, Lines::Next);
            for arm in siblings.iter().chain([&behind]) {
                a.run(arm).unwrap();
            }
            let layers = a.model.cfg.n_layers() as u32;
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("timeline.jsonl");
            tp::timeline_start(path.to_str().unwrap(), 100_000).unwrap();
            let start_full = tp::timeline_now_ns();
            a.run(&Arm::Full).unwrap();
            let start_loo = tp::timeline_now_ns();
            a.run(&loo).unwrap();
            let start_skeleton = tp::timeline_now_ns();
            a.run(&skeleton).unwrap();
            let start_zero = tp::timeline_now_ns();
            a.run(&zero).unwrap();
            let start_sibling = siblings.each_ref().map(|arm| {
                let start = tp::timeline_now_ns();
                a.run(arm).unwrap();
                start
            });
            let start_behind = tp::timeline_now_ns();
            a.run(&behind).unwrap();
            let done = tp::timeline_now_ns();
            tp::timeline_flush();
            ops::timeline_set_recording(false);
            let mut full = [0u32; 4];
            let mut stub = [0u32; 4];
            let mut thin = [0u32; 4];
            let mut bare = [0u32; 4];
            let mut beside = [[0u32; 4]; 3];
            let mut own = [0u32; 4];
            for line in std::fs::read_to_string(path).unwrap().lines() {
                let row: serde_json::Value = serde_json::from_str(line).unwrap();
                let ns = row["start_ns"].as_u64().unwrap_or_default();
                let counts = if (start_full..start_loo).contains(&ns) {
                    &mut full
                } else if (start_loo..start_skeleton).contains(&ns) {
                    &mut stub
                } else if (start_skeleton..start_zero).contains(&ns) {
                    &mut thin
                } else if (start_zero..start_sibling[0]).contains(&ns) {
                    &mut bare
                } else if (start_sibling[0]..start_behind).contains(&ns) {
                    &mut beside[start_sibling.partition_point(|&start| start <= ns) - 1]
                } else if (start_behind..done).contains(&ns) {
                    &mut own
                } else {
                    continue;
                };
                match row["name"].as_str() {
                    Some("gpu_dispatch") => {
                        counts[0] += 1;
                        counts[1] += row["aux"].as_u64().unwrap() as u32;
                    }
                    Some("gpu_encoder_end") => counts[2] += 1,
                    Some("gpu_commit") if row["aux"].as_u64().unwrap() > 0 => counts[3] += 1,
                    _ => {}
                }
            }
            assert!(
                full.into_iter().all(|count| count > 0),
                "empty boundary counts: {full:?}"
            );
            assert_eq!(
                full, stub,
                "dispatches, barriers, encoders, command buffers"
            );
            assert_eq!(
                full, thin,
                "skeleton dispatches, barriers, encoders, command buffers"
            );
            assert_eq!(full, bare, "the same without weight reads");
            let [dispatches, barriers, encoders, buffers] = full;
            assert_eq!(
                beside,
                [[dispatches + layers, barriers, encoders, buffers]; 3],
                "a touch beside an operator adds its dispatch only"
            );
            let more = layers - 1;
            assert_eq!(
                own,
                [dispatches + more, barriers, encoders + more, buffers + more],
                "a touch behind a layer adds one command buffer"
            );
        });
    }
}
