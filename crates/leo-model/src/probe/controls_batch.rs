//! Controls beside the weight kernels of a batched block, and variants of the grouped MoE that keep its bytes. Each is
//! built from a captured dispatch: its template, launch and bindings.
//!
//! - `loads` (`up` and `down`): the kernel's loads, lane by lane, added up instead of multiplied
//!   (`kernels/leo/probe/batch/`). It has no reduction over SIMD groups, no epilogue and no writes but the sums.
//! - `incache` (`up` and `down`): the kernel itself with every weight address wrapped into the first 64 KiB of its buffer.
//!   Same instructions and one more mask; other outputs.
//! - `hollow`: the launch without its work: same grid, groups and bindings, one byte written.
//! - [`Variant`]: `up` with up to 4 routes per weight pass, `down` with 8.

use std::num::Wrapping;

use anyhow::{Context, Result, bail, ensure};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, TArg, eval, ops};

use super::{
    arms::{Binding, Dispatch},
    controls::{Spans, compare},
    products::{int, template},
};
use crate::kernels::{
    def::{KernelDef, with_call},
    dspark_verify::proj,
    moe_grouped,
};

const UP: &str = moe_grouped::UP.name;
const DOWN: &str = moe_grouped::DOWN.name;
const PAIR: &str = proj::TILE_PAIR.name;
const QMM: &str = "mlx_quantized_matmul";

/// The kernels that have `loads`, `incache` and variants.
fn grouped(kernel: &str) -> Option<&'static KernelDef> {
    match kernel {
        UP => Some(&moe_grouped::UP),
        DOWN => Some(&moe_grouped::DOWN),
        _ => None,
    }
}

fn is_shared(kernel: &str) -> bool {
    kernel.starts_with("leo_moe_grouped_shared") || kernel.starts_with("leo_native_shared")
}

/// The bindings of a kernel's weights, each matrix with its scales (none: `controls`' own rules hold).
fn matrices(kernel: &str) -> &'static [&'static str] {
    match kernel {
        UP => &["w1", "s1p", "w3", "s3p"],
        DOWN => &["w2", "s2p"],
        PAIR | "leo_native_sums" => &["wa", "sa", "wb", "sb"],
        "leo_native_wqb_rope" | "leo_native_woa" => &["w", "s"],
        _ if is_shared(kernel) && kernel.contains("_up") => &["sw1", "ss1", "sw3", "ss3"],
        _ if is_shared(kernel) => &["sw2", "ss2"],
        _ => &[],
    }
}

fn arg(row: &Dispatch, name: &str) -> Result<usize> {
    match row.template.iter().find(|(n, _)| n == name) {
        Some((_, TArg::Int(v))) => Ok(usize::try_from(*v)?),
        _ => bail!("{} has no template argument {name}", row.kernel),
    }
}

fn position(row: &Dispatch, name: &str) -> Result<usize> {
    let at = row.inputs.iter().position(|b| b.name == name);
    at.with_context(|| format!("{} binds no {name}", row.kernel))
}

/// A kernel's call as the controls need it: its launch, template and binding names.
pub(super) fn dispatch(k: &MetalKernel, c: &KernelCall<'_>) -> Dispatch {
    let none = String::new;
    let bind = |n: &String| Binding {
        name: n.clone(),
        shape: vec![],
        dtype: none(),
        bytes: 0,
        from: none(),
    };
    Dispatch {
        kernel: k.name().into(),
        grid: c.grid,
        threadgroup: c.threadgroup,
        inputs: k.inputs().iter().map(bind).collect(),
        outputs: k.outputs().iter().map(bind).collect(),
        template: c.template.iter().map(|(n, t)| ((*n).into(), *t)).collect(),
        ..Dispatch::default()
    }
}

/// The input bound as `name`.
fn input<'a>(row: &Dispatch, inputs: &'a [Array], name: &str) -> Result<&'a Array> {
    inputs.get(position(row, name)?).context("too few inputs")
}

/// The work items (expert, start in the order, routes) that `plan` counted for this kernel, in expert order.
fn items(row: &Dispatch, inputs: &[Array]) -> Result<Vec<[i32; 3]>> {
    let counts = input(row, inputs, "counts")?.to_vec::<i32>()?;
    let live = usize::try_from(counts[usize::from(row.kernel == DOWN)])?;
    let items = input(row, inputs, "items")?.to_vec::<i32>()?;
    let items = items.as_chunks::<3>().0;
    ensure!(live <= items.len(), "{live} work items");
    Ok(items[..live].to_vec())
}

/// Whether a kernel of two matrices runs one alone (wo_b).
fn no_b(row: &Dispatch) -> Result<bool> {
    let rows = match row.kernel.as_str() {
        PAIR => "NB_ROWS",
        "leo_native_sums" => "NB",
        _ => return Ok(false),
    };
    Ok(arg(row, rows)? == 0)
}

/// How often a kernel of the shared expert or a projection on the tensor unit streams its matrices: once per block of
/// activation rows.
fn row_blocks(row: &Dispatch) -> usize {
    let axis = usize::from(!row.kernel.starts_with("leo_moe_grouped_shared_up"));
    row.grid[axis].div_ceil(row.threadgroup[axis]) as usize
}

/// The weight reads of a batched kernel (None: `controls`' own rules hold). `once`: every weight a single time instead of
/// once per pass.
pub(super) fn reads<'a>(
    row: &Dispatch,
    inputs: &'a [Array],
    once: bool,
) -> Result<Option<Vec<Spans<'a>>>> {
    let grouped = matches!(row.kernel.as_str(), UP | DOWN);
    let shared = is_shared(&row.kernel);
    let tiled = shared || row.kernel.starts_with("leo_native_");
    if matrices(&row.kernel).is_empty() {
        return Ok(None);
    }
    let mut experts = Vec::new();
    if grouped {
        experts = items(row, inputs)?.iter().map(|i| i[0]).collect();
        if once {
            experts.dedup();
        }
    }
    let passes = if tiled && !once { row_blocks(row) } else { 1 };
    let no_b = no_b(row)?;
    let mut spans = Vec::new();
    for (binding, data) in row.inputs.iter().zip(inputs) {
        let name = binding.name.as_str();
        let weight = matrices(&row.kernel).contains(&name);
        let mut span = Spans::whole(data);
        if weight && grouped {
            span.width /= data.shape()[0] as usize;
            let offset = |&e: &i32| Ok(usize::try_from(e)? * span.width);
            span.offsets = experts.iter().map(offset).collect::<Result<_>>()?;
        } else if weight {
            span.offsets = vec![0; passes];
        }
        // Bound and never read.
        let unread = match name {
            "wb" | "sb" => no_b,
            "sb1" | "sb2" | "sb3" | "counts" => shared,
            _ => false,
        };
        if !unread {
            spans.push(span);
        }
    }
    Ok(Some(spans))
}

/// The launch that a read of this dispatch takes: its own, without the threadgroups past the work items; for MLX's
/// `quantized_matmul` the launch of its matrix kernel (`quantized.cpp`, `qmm_splitk_nax`: 64 columns by 64 rows per
/// threadgroup of 128 threads, K split by 2 or 4 while at most 256 threadgroups run). None: a call whose kernel MLX
/// chooses otherwise, or one that reads a few rows of the cache slots that it binds.
pub(super) fn launch(row: &Dispatch, inputs: &[Array]) -> Result<Option<([u32; 3], [u32; 3])>> {
    let mut grid = row.grid;
    match row.kernel.as_str() {
        UP | DOWN => {
            let axis = usize::from(row.kernel == DOWN);
            grid[axis] = u32::try_from(items(row, inputs)?.len())? * row.threadgroup[axis];
        }
        QMM => {
            let (x, n) = (inputs[0].shape(), inputs[1].shape()[0]);
            let [m, k] = x[..] else { return Ok(None) };
            if m <= 16 || n % 64 != 0 || k % 64 != 0 {
                return Ok(None);
            }
            let tiles = n / 64 * ((m + 63) / 64);
            let mut split = 1;
            while split < 4
                && tiles * split * 2 <= 256
                && k % (split * 128) == 0
                && k / (split * 2) >= 256
            {
                split *= 2;
            }
            return Ok(Some(([(tiles * split * 128) as u32, 1, 1], [128, 1, 1])));
        }
        "leo_batch_project" | "leo_batch_row" | "leo_batch_key" | "leo_batch_gather" => {
            return Ok(None);
        }
        _ if grid.contains(&0) => return Ok(None),
        _ => (),
    }
    Ok(Some((grid, row.threadgroup)))
}

/// The control `kind` of `row`'s kernel; it also binds the previous result of its chain.
fn probe(
    kind: &str,
    row: &Dispatch,
    inputs: &[&str],
    outputs: &[&str],
    (source, header): (&str, &str),
) -> Result<MetalKernel> {
    let name = format!("leo_probe_{kind}_{}", row.kernel);
    let inputs = [inputs, &["previous"]].concat();
    // `hollow` reads no input: nothing to make contiguous.
    MetalKernel::new(
        &name,
        &inputs,
        outputs,
        source,
        header,
        kind != "hollow",
        false,
    )
}

/// A kernel with its launch, past an armed tap.
struct Call {
    kernel: MetalKernel,
    template: Vec<(String, TArg)>,
    grid: [u32; 3],
    threadgroup: [u32; 3],
    outputs: Vec<(Vec<i32>, Dtype)>,
}

impl Call {
    /// `kernel` at `row`'s launch, with its template and outputs.
    fn like(kernel: MetalKernel, row: &Dispatch, outputs: &[Array]) -> Self {
        let outputs = outputs.iter().map(|a| (a.shape(), a.dtype())).collect();
        let (template, grid, threadgroup) = (row.template.clone(), row.grid, row.threadgroup);
        Self {
            kernel,
            template,
            grid,
            threadgroup,
            outputs,
        }
    }

    fn run(&self, inputs: &[&Array]) -> Result<Vec<Array>> {
        let template: Vec<_> = self
            .template
            .iter()
            .map(|(n, t)| (n.as_str(), *t))
            .collect();
        with_call(
            inputs,
            &template,
            self.grid,
            self.threadgroup,
            &self.outputs,
            |c| self.kernel.build_untapped(c),
        )
    }
}

type Sums = [Wrapping<u32>; 3];

enum Check {
    /// The totals of the weight words, scale bytes and activation words.
    Sums(Sums),
    /// The same bytes twice.
    Repeats,
    /// It writes nothing to compare.
    Runs,
}

/// A control kernel on a dispatch's inputs.
pub struct Batch {
    call: Call,
    inputs: Vec<Array>,
    /// Bound where a chain binds the previous result, which orders the calls.
    seed: Array,
    check: Check,
    pub(super) bytes: usize,
}

impl Batch {
    fn new(call: Call, inputs: Vec<Array>, check: Check, bytes: usize) -> Self {
        let seed = Array::from_slice(&[0u32; 8], &[8]);
        Self {
            call,
            inputs,
            seed,
            check,
            bytes,
        }
    }

    fn run(&self, dep: Option<&Array>) -> Result<Vec<Array>> {
        let inputs = self.inputs.iter().chain([dep.unwrap_or(&self.seed)]);
        self.call.run(&inputs.collect::<Vec<_>>())
    }

    pub(super) fn call(&self, dep: Option<&Array>) -> Result<Array> {
        Ok(self.run(dep)?.remove(0))
    }

    pub(super) fn validate(&self) -> Result<()> {
        match self.check {
            Check::Sums(want) => {
                let mut got = Sums::default();
                for group in self.call(None)?.to_vec::<u32>()?.as_chunks::<4>().0 {
                    got.iter_mut().zip(group).for_each(|(g, v)| *g += v);
                }
                let name = self.call.kernel.name();
                ensure!(
                    got == want,
                    "{name} loads {got:x?}, the inputs hold {want:x?}"
                );
                Ok(())
            }
            Check::Runs => eval(&[&self.call(None)?]),
            Check::Repeats => compare(&self.run(None)?, &self.run(None)?),
        }
    }
}

/// The control `kind` of a batched kernel; None when it has none.
pub(super) fn control(
    kind: &str,
    row: &Dispatch,
    inputs: &[Array],
    outputs: &[Array],
) -> Result<Option<Batch>> {
    match kind {
        "loads" => loads(row, inputs),
        "incache" => incache(row, inputs, outputs),
        "hollow" => hollow(row, inputs, outputs),
        _ => Ok(None),
    }
}

fn hollow(row: &Dispatch, inputs: &[Array], outputs: &[Array]) -> Result<Option<Batch>> {
    if row.kernel == "native" || outputs.is_empty() {
        return Ok(None);
    }
    let names: Vec<_> = row.inputs.iter().map(|b| b.name.as_str()).collect();
    let results: Vec<_> = row.outputs.iter().map(|b| b.name.as_str()).collect();
    let source = format!(
        "if (all(thread_position_in_grid == uint3(0))) \
             ((device uchar*){})[0] = uchar(previous[0] != 0);",
        results[0]
    );
    let kernel = probe("hollow", row, &names, &results, (&source, ""))?;
    // All the bindings and threadgroups, those past the work items too.
    let mut call = Call {
        template: Vec::new(),
        ..Call::like(kernel, row, outputs)
    };
    if row.grid.contains(&0) {
        let Some(launch) = launch(row, inputs)? else {
            return Ok(None);
        };
        (call.grid, call.threadgroup) = launch;
    }
    Ok(Some(Batch::new(call, inputs.to_vec(), Check::Runs, 0)))
}

/// The sum of `a`'s little-endian words, on the host.
fn words(a: &Array) -> Result<Wrapping<u32>> {
    let words = ops::view(&ops::contiguous(a)?, Dtype::U32)?.to_vec::<u32>()?;
    Ok(words.into_iter().map(Wrapping).sum())
}

fn byte_sum(a: &Array) -> Result<Wrapping<u32>> {
    let bytes = ops::contiguous(a)?.to_vec::<u8>()?;
    Ok(bytes.into_iter().map(|b| Wrapping(b.into())).sum())
}

fn entry(a: &Array, i: i32) -> Result<Array> {
    ops::take(a, &Array::from_slice(&[i], &[1]), 0)
}

macro_rules! probe_source {
    ($file:literal) => {
        include_str!(concat!("../../../../kernels/leo/probe/batch/", $file))
    };
}

fn loads(row: &Dispatch, inputs: &[Array]) -> Result<Option<Batch>> {
    if grouped(&row.kernel).is_none() {
        return Ok(None);
    }
    let get = |name| arg(row, name);
    let times = |n: usize| Wrapping(n as u32);
    let (x, up) = (&inputs[0], row.kernel == UP);
    let (dim, inter) = (get("DIM")?, get("INTER")?);
    let (k, last, per, rows, sgs) = if up {
        (dim, inter, get("TOPK")?, get("UR")?, 32 / get("UR")?)
    } else {
        (inter, dim, 1, get("ROWS")?, get("SG")?)
    };
    let mut names = matrices(&row.kernel).to_vec();
    let mut sum = Sums::default();
    let flat = ops::reshape(x, &[-1, int(k)?])?;
    let x_sums = (0..flat.shape()[0]).map(|r| words(&entry(&flat, r)?));
    let x_sums = x_sums.collect::<Result<Vec<_>>>()?;
    let order = input(row, inputs, "order")?.to_vec::<i32>()?;
    // Lanes that share a scale read it once each.
    let lanes = times(if k % 512 == 0 { 2 } else { 4 });
    for passes in items(row, inputs)?.chunk_by(|a, b| a[0] == b[0]) {
        let (e, n) = (passes[0][0], times(passes.len()));
        for m in names.chunks(2) {
            sum[0] += words(&entry(input(row, inputs, m[0])?, e)?)? * n;
            sum[1] += byte_sum(&entry(input(row, inputs, m[1])?, e)?)? * n * lanes;
        }
        for &[_, start, n] in passes {
            for &o in &order[start as usize..(start + n) as usize] {
                sum[2] += x_sums[o as usize / per] * times(last / rows);
            }
        }
    }
    if !up {
        // The first matrix stands in for the second, unread.
        names.extend_from_within(..);
    }
    let mut bound = vec![x.clone()];
    for name in names.into_iter().chain(["order", "items", "counts"]) {
        bound.push(input(row, inputs, name)?.clone());
    }
    let source = (
        probe_source!("loads_grouped.metal"),
        probe_source!("loads.h"),
    );
    let names = ["x", "wa", "sa", "wb", "sb", "order", "items", "counts"];
    let mut call = Call::like(probe("loads", row, &names, &["sums"], source)?, row, &[]);
    let values = [k, last, per, get("CH")?, sgs, rows, up.into()];
    let args = template("K LAST PER CH SG ROWS UPS", &values)?.into_iter();
    call.template = args.map(|(n, v)| (n.into(), v)).collect();
    let groups = row.grid.iter().product::<u32>() as usize / 32;
    call.outputs = vec![(vec![int(4 * groups)?], Dtype::U32)];
    let bytes = read_bytes(row, inputs)?;
    Ok(Some(Batch::new(call, bound, Check::Sums(sum), bytes)))
}

fn incache(row: &Dispatch, inputs: &[Array], outputs: &[Array]) -> Result<Option<Batch>> {
    const WINDOW: &str = include_str!("../../../../kernels/leo/probe/moe/control.h");
    let Some(def) = grouped(&row.kernel) else {
        return Ok(None);
    };
    // The weights are declared under another name; the text finds windows of them under their own.
    let weights = matrices(def.name);
    let window = |n: &&str| format!("    const auto {n} = window({n}_all);\n");
    let source = weights.iter().map(window).collect::<String>() + def.source.1;
    let header = format!("{}\n{WINDOW}", def.header.map_or("", |h| h.1));
    let all = |n: &&str| {
        if weights.contains(n) {
            format!("{n}_all")
        } else {
            (*n).to_owned()
        }
    };
    let names: Vec<_> = def.inputs.iter().map(all).collect();
    let names: Vec<_> = names.iter().map(String::as_str).collect();
    let kernel = probe("incache", row, &names, def.outputs, (&source, &header))?;
    let (call, bytes) = (Call::like(kernel, row, outputs), read_bytes(row, inputs)?);
    Ok(Some(Batch::new(
        call,
        inputs.to_vec(),
        Check::Repeats,
        bytes,
    )))
}

/// The bytes that the kernel reads, repeats included.
fn read_bytes(row: &Dispatch, inputs: &[Array]) -> Result<usize> {
    let spans = reads(row, inputs, false)?.context("a grouped kernel's reads")?;
    Ok(spans.iter().map(|s| s.offsets.len() * s.width).sum())
}

/// The replacements that keep `kernel`'s bytes: `up` with H routes per weight pass and R rows per SIMD group (`up-HrR`),
/// `down` with 8 routes.
pub fn variants(kernel: &str) -> &'static [&'static str] {
    match kernel {
        UP => &["up-2r1", "up-2r2", "up-4r1", "up-4r2"],
        DOWN => &["down-8"],
        _ => &[],
    }
}

/// The inputs that a variant has its own values for.
const REPLACED: [&str; 2] = ["items", "counts"];

/// Where a call binds what a variant of its kernel replaces: a chain must not be linked through these.
pub(super) fn replaced(row: &Dispatch) -> Vec<usize> {
    let mine = !variants(&row.kernel).is_empty();
    let inputs = row.inputs.iter().enumerate();
    let own = inputs.filter(|(_, b)| mine && REPLACED.contains(&b.name.as_str()));
    own.map(|(i, _)| i).collect()
}

/// The grouped `up` or `down` on work items of another size, cut from the captured call's. It takes the call's live
/// inputs, so `plan` stays as it is in the block; only `items` and `counts` are its own.
pub struct Variant {
    call: Call,
    /// Index and value of the replaced inputs.
    own: [(usize, Array); 2],
    captured: (Vec<Array>, Vec<Array>),
}

/// Variant `name` of a captured call; None when its kernel has no such variant.
pub fn variant(
    name: &str,
    row: &Dispatch,
    inputs: &[Array],
    outputs: &[Array],
) -> Result<Option<Variant>> {
    if !variants(&row.kernel).contains(&name) {
        return Ok(None);
    }
    let (most, rows) = match name {
        "up-2r1" => (2, 1),
        "up-2r2" => (2, 2),
        "up-4r1" => (4, 1),
        "up-4r2" => (4, 2),
        _ => (8, 0),
    };
    let cut = recut(&items(row, inputs)?, most);
    // The production bound: an expert with c routes has at most 1 + (c - 1) / most items.
    let routes = input(row, inputs, "order")?.shape()[0];
    let experts = inputs[1].shape()[0].min(routes);
    let slots = experts + (routes - experts) / most;
    ensure!(cut.len() <= slots as usize, "{} work items", cut.len());
    let mut flat = cut.concat();
    flat.resize(3 * slots as usize, 0);
    let live = int(cut.len())?;

    let kernel = grouped(&row.kernel).expect("a grouped kernel").build()?;
    let mut call = Call::like(kernel, row, outputs);
    let mut set = |name: &str, v: i32| -> Result<()> {
        let at = call.template.iter_mut().find(|(n, _)| n == name);
        at.with_context(|| format!("no template argument {name}"))?
            .1 = TArg::Int(v);
        Ok(())
    };
    set("CH", most)?;
    if row.kernel == UP {
        set("UR", rows)?;
        call.threadgroup[0] = 32 * 32 / rows as u32;
        call.grid[0] = slots as u32 * call.threadgroup[0];
    } else {
        call.grid[1] = slots as u32;
    }
    let own = [
        (
            position(row, REPLACED[0])?,
            Array::from_slice(&flat, &[3 * slots]),
        ),
        (
            position(row, REPLACED[1])?,
            Array::from_slice(&[live, live], &[2]),
        ),
    ];
    eval(&[&own[0].1, &own[1].1])?;
    Ok(Some(Variant {
        call,
        own,
        captured: (inputs.to_vec(), outputs.to_vec()),
    }))
}

/// Every expert's routes in items of at most `most`.
fn recut(items: &[[i32; 3]], most: i32) -> Vec<[i32; 3]> {
    let mut out: Vec<[i32; 3]> = Vec::new();
    for group in items.chunk_by(|a, b| a[0] == b[0]) {
        let (e, start) = (group[0][0], group[0][1]);
        let routes: i32 = group.iter().map(|i| i[2]).sum();
        let starts = (0..routes).step_by(most as usize);
        out.extend(starts.map(|i| [e, start + i, most.min(routes - i)]));
    }
    out
}

impl Variant {
    /// The call's outputs from its inputs, both in binding order.
    pub fn call(&self, inputs: &[&Array]) -> Result<Vec<Array>> {
        let mut inputs = inputs.to_vec();
        for (at, own) in &self.own {
            *inputs.get_mut(*at).context("too few inputs")? = own;
        }
        self.call.run(&inputs)
    }

    /// The captured call's bytes.
    pub fn validate(&self) -> Result<()> {
        compare(
            &self.call(&self.captured.0.iter().collect::<Vec<_>>())?,
            &self.captured.1,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::RefCell, rc::Rc};

    use leo_mlx::tap;

    use super::*;
    use crate::{
        Config,
        probe::{
            controls::{self, Control},
            moe::{MoeProbe, Path, Routes},
            products::{Arm, Op, Pool, Products},
        },
    };

    /// Checks every control and variant of the kernels `only`, and lists those it saw, with the passes over a weight.
    #[derive(Clone)]
    struct Checked {
        only: Vec<String>,
        seen: Rc<RefCell<Vec<(String, usize)>>>,
    }

    /// Runs `calls` with the controls of `kernels` checked; each of them must come up. The passes over the first weight,
    /// call by call.
    fn checked(kernels: &[&str], calls: impl FnOnce() -> Result<()>) -> Result<Vec<usize>> {
        let only: Vec<_> = kernels.iter().map(|k| (*k).to_owned()).collect();
        let checked = Checked {
            only,
            seen: Rc::default(),
        };
        let _tap = tap::arm(checked.clone())?;
        calls()?;
        let seen = checked.seen.borrow();
        for k in &checked.only {
            assert!(seen.iter().any(|(n, _)| n == k), "{k} not in {seen:?}");
        }
        Ok(seen.iter().map(|&(_, passes)| passes).collect())
    }

    impl tap::Tap for Checked {
        fn kernel(
            &mut self,
            k: &MetalKernel,
            c: &KernelCall<'_>,
            build: &mut tap::Build<'_>,
        ) -> Result<Vec<Array>> {
            let out = build(c)?;
            if !self.only.iter().any(|n| n == k.name()) {
                return Ok(out);
            }
            let inputs: Vec<_> = c.inputs.iter().copied().cloned().collect();
            eval(&inputs.iter().chain(&out).collect::<Vec<_>>())?;
            let row = dispatch(k, c);
            check(&row, &inputs, &out, build, c).with_context(|| k.name().to_owned())?;
            let spans = reads(&row, &inputs, false)?.context("no reads")?;
            let passes = spans.iter().map(|s| s.offsets.len()).max().unwrap_or(0);
            self.seen.borrow_mut().push((k.name().to_owned(), passes));
            Ok(out)
        }
    }

    fn held(kind: &str, row: &Dispatch, inputs: &[Array], out: &[Array]) -> Result<Control> {
        let c = controls::control(kind, row, inputs, out)?.context("no control")?;
        c.validate()?;
        eval(&[&c.call(Some(&c.call(None)?))?])?;
        Ok(c)
    }

    fn check(
        row: &Dispatch,
        inputs: &[Array],
        out: &[Array],
        build: &mut tap::Build<'_>,
        call: &KernelCall<'_>,
    ) -> Result<()> {
        for kind in ["roof", "roof-best", "roof-once", "hollow"] {
            held(kind, row, inputs, out).context(kind)?;
        }
        if grouped(&row.kernel).is_none() {
            for kind in ["loads", "incache"] {
                assert!(controls::control(kind, row, inputs, out)?.is_none());
            }
            return Ok(());
        }
        held("loads", row, inputs, out)?;
        let Control::Batch(c) = held("incache", row, inputs, out)? else {
            bail!("not a batched control");
        };
        // Production on weights that really repeat their first bytes.
        let tiled = inputs.iter().map(repeat).collect::<Result<Vec<_>>>()?;
        let want = build(&KernelCall {
            inputs: &tiled.iter().collect::<Vec<_>>(),
            ..*call
        })?;
        compare(&c.run(None)?, &want).context("tiled")?;
        for name in variants(&row.kernel) {
            variant(name, row, inputs, out)?
                .context(*name)?
                .validate()
                .context(*name)?;
        }
        Ok(())
    }

    /// `a` with its first 64 KiB over and over, when it is a weight or its scales.
    fn repeat(a: &Array) -> Result<Array> {
        if !matches!(a.dtype(), Dtype::U8 | Dtype::U32) {
            return Ok(a.clone());
        }
        let flat = ops::reshape(a, &[-1])?;
        let (n, width) = (flat.shape()[0], int(65536 / a.dtype().size())?);
        if n <= width {
            return Ok(a.clone());
        }
        let head = ops::slice(&flat, &[0], &[width], &[1])?;
        let all = ops::broadcast_to(&head, &[n / width + 1, width])?;
        let all = ops::slice(&ops::reshape(&all, &[-1])?, &[0], &[n], &[1])?;
        ops::contiguous(&ops::reshape(&all, &a.shape())?)
    }

    /// The pair with both matrices and with one.
    #[test]
    fn pair_controls_hold() -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let cfg = Config::from_dir(&leo_paths::reduced_model())?;
        let p = Products::new(&cfg, 2, Pool::new(24 << 20, 1)?)?;
        for op in [Op::Pair, Op::WoB] {
            let case = p.case(op, 5, true)?;
            checked(&[PAIR], || eval(&[&case.call(Arm::Production, 0, &[])?[0]]))?;
        }
        Ok(())
    }

    /// The projections on the tensor unit, on the last row count with one block of their 16-row tiles and the first with
    /// two.
    fn native_controls(op: Op, kernel: &str, passes: [usize; 2]) -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let cfg = Config::from_dir(&leo_paths::reduced_model())?;
        let p = Products::new(&cfg, 2, Pool::new(24 << 20, 1)?)?;
        for (rows, passes) in [16, 17].into_iter().zip(passes) {
            let case = p.case(op, rows, true)?;
            let blocks = checked(&[kernel], || {
                eval(&[&case.call(Arm::Production, 0, &[])?[0]])
            })?;
            assert_eq!(blocks, [passes], "{rows} rows");
        }
        Ok(())
    }

    #[test]
    fn native_pair_controls_hold() -> Result<()> {
        native_controls(Op::Pair, "leo_native_sums", [1, 2])
    }

    #[test]
    fn native_wq_b_controls_hold() -> Result<()> {
        native_controls(Op::WqB, "leo_native_wqb_rope", [1, 1])
    }

    #[test]
    fn native_wo_a_controls_hold() -> Result<()> {
        native_controls(Op::WoA, "leo_native_woa", [1, 2])
    }

    #[test]
    fn native_wo_b_controls_hold() -> Result<()> {
        native_controls(Op::WoB, "leo_native_sums", [1, 1])
    }

    #[test]
    fn native_shared_up_controls_hold() -> Result<()> {
        native_controls(Op::SharedUp, "leo_native_shared_up", [1, 1])
    }

    #[test]
    fn native_shared_down_controls_hold() -> Result<()> {
        native_controls(Op::SharedDown, "leo_native_shared_down", [1, 1])
    }

    // Several tests: with a cold shader cache, the controls and variants of one kernel take a second or two to compile.
    fn grouped_controls(rows: &[usize], kernels: &[&str]) -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let cfg = Config::from_dir(&leo_paths::reduced_model())?;
        let probe = MoeProbe::synthetic(&cfg, 2, 1, 7)?;
        let (topk, experts) = probe.routing();
        // Row r takes the experts 0, .. topk - 2 and one that few rows share.
        let own = |r: usize| (0..topk - 1).chain([topk - 1 + r % (experts - topk)]);
        for &rows in rows {
            let ids = (0..rows).flat_map(own);
            let bytes: Vec<u8> = ids.flat_map(|e| (e as u16).to_le_bytes()).collect();
            let prepared = probe.prepare(&Routes::from_bytes(&bytes, rows, 1, topk)?, 3)?;
            checked(kernels, || {
                let out = probe.build(&prepared, 0, Path::Grouped)?;
                eval(&out.iter().collect::<Vec<_>>())
            })?;
        }
        Ok(())
    }

    const SHARED: [&str; 2] = [moe_grouped::SHARED_UP.name, moe_grouped::SHARED_DOWN.name];

    #[test]
    fn up_controls_hold_at_9_rows() -> Result<()> {
        grouped_controls(&[9], &[UP])
    }

    #[test]
    fn up_controls_hold_at_20_rows() -> Result<()> {
        grouped_controls(&[20], &[UP])
    }

    #[test]
    fn down_controls_hold_at_9_rows() -> Result<()> {
        grouped_controls(&[9], &[DOWN])
    }

    #[test]
    fn down_controls_hold_at_20_rows() -> Result<()> {
        grouped_controls(&[20], &[DOWN])
    }

    #[test]
    fn shared_controls_hold() -> Result<()> {
        grouped_controls(&[9, 20], &SHARED)
    }

    #[test]
    fn work_items_are_cut_again() {
        let items = [[3, 0, 2], [3, 2, 2], [3, 4, 1], [7, 5, 1], [9, 6, 2]];
        assert_eq!(
            recut(&items, 4),
            [[3, 0, 4], [3, 4, 1], [7, 5, 1], [9, 6, 2]]
        );
        assert_eq!(recut(&items, 3)[1], [3, 3, 2]);
        assert_eq!(recut(&items, 8)[0], [3, 0, 5]);
    }
}
