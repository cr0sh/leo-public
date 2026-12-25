//! Controls beside an isolated operator: plain reads of what it reads, and variants of the rows MoE kernels. Bytes are
//! logical, not cache lines or DRAM traffic.

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, eval, ops};

use super::{
    arms::Dispatch,
    controls_batch::{self, Batch},
    moe_subsets::Stage,
};

/// Equal-sized byte ranges of one binding, in access order. Duplicate offsets count twice.
pub struct Spans<'a> {
    pub data: &'a Array,
    pub offsets: Vec<usize>,
    pub width: usize,
}

fn bytes(a: &Array) -> usize {
    a.shape()
        .iter()
        .fold(a.dtype().size(), |n, &d| n * d as usize)
}

impl<'a> Spans<'a> {
    pub fn whole(data: &'a Array) -> Self {
        Self {
            data,
            offsets: vec![0],
            width: bytes(data),
        }
    }
}

/// Reusable launch. Views, span descriptors and any necessary layout copies are prepared once.
pub struct ReadSpans {
    kernel: Box<MetalKernel>,
    buffers: Vec<Array>,
    layout: Vec<(Vec<usize>, usize)>,
    table: Array,
    seed: Array,
    grid: [u32; 3],
    threadgroup: [u32; 3],
    groups: i32,
}

// Each thread reads one 16-byte vector per iteration. The four byte-aligned words also work
// for sliced arrays. The final partial vector is zero-padded in registers, never overread.
const READ: &str = r"
    {
        uint start = desc[3 * I], count = desc[3 * I + 1], width = desc[3 * I + 2];
        uint stride = (width + 15) / 16;
        for (uint i = tid; i < stride * count; i += nthreads) {
            uint row = count == 1 ? 0 : i / stride;
            uint j = (i - row * stride) * 16;
            auto p = srcI + desc[start + row] + j;
            if (j + 16 <= width) {
                auto v = reinterpret_cast<const SPACE packed_uchar4*>(p);
                acc += uint4(as_type<uint>(v[0]), as_type<uint>(v[1]),
                             as_type<uint>(v[2]), as_type<uint>(v[3]));
            } else {
                for (uint k = 0; k < width - j; ++k) acc.x += uint(p[k]) << (8 * (k % 4));
            }
        }
    }
";

/// A read of `spans` at this launch (grid in threads).
pub fn read_spans(
    spans: Vec<Spans<'_>>,
    grid: [u32; 3],
    threadgroup: [u32; 3],
) -> Result<ReadSpans> {
    ensure!(
        !grid.contains(&0) && !threadgroup.contains(&0),
        "empty read grid"
    );
    let groups = (0..3)
        .map(|i| u64::from(grid[i].div_ceil(threadgroup[i])))
        .product::<u64>()
        .try_into()?;
    let mut source = String::from(
        r"
        uint3 pos = thread_position_in_grid, dims = threads_per_grid;
        uint tid = pos.x + dims.x * (pos.y + dims.y * pos.z);
        uint nthreads = dims.x * dims.y * dims.z;
        uint4 acc = uint4(0);
    ",
    );
    let mut names = vec!["desc".to_owned(), "dep".to_owned()];
    let mut buffers = Vec::new();
    let mut layout = Vec::new();

    for (
        i,
        Spans {
            data,
            offsets,
            width,
        },
    ) in spans.into_iter().enumerate()
    {
        let size = bytes(data);
        ensure!(
            width <= size && offsets.iter().all(|&o| o <= size - width),
            "read outside binding {i}"
        );
        ensure!(
            width.div_ceil(16) * offsets.len() <= i32::MAX as usize,
            "span too large"
        );
        ensure!(
            i32::try_from(size).is_ok(),
            "read binding exceeds flat MLX dimension"
        );
        let flat = ops::reshape(data, &[-1])?;
        let view = ops::view(&ops::contiguous(&flat)?, Dtype::U8)?;
        names.push(format!("src{i}"));
        // Pinned MLX generates constant pointers for arrays shorter than eight elements.
        source.push_str(
            &READ
                .replace('I', &i.to_string())
                .replace("SPACE", if size < 8 { "constant" } else { "device" }),
        );

        buffers.push(view);
        layout.push((offsets, width));
    }
    source.push_str(r"
        uint sum = simd_sum(acc.x + acc.y + acc.z + acc.w);
        threadgroup uint partial[32];
        if (thread_index_in_simdgroup == 0) partial[simdgroup_index_in_threadgroup] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simdgroup_index_in_threadgroup == 0) {
            sum = simd_sum(thread_index_in_simdgroup < simdgroups_per_threadgroup ? partial[thread_index_in_simdgroup] : 0u);
            uint3 g = threadgroup_position_in_grid, s = threadgroups_per_grid;
            uint id = g.x + s.x * (g.y + s.y * g.z);
            if (thread_index_in_simdgroup == 0) out[id] = sum + (id == 0 ? dep[0] : 0u);
        }
    ");
    let table = descriptors(&layout)?;
    let seed = Array::from_slice(&[0u32], &[1]);
    eval(&buffers.iter().chain([&seed, &table]).collect::<Vec<_>>())?;
    let kernel = MetalKernel::new(
        "leo_probe_read_spans",
        &names.iter().map(String::as_str).collect::<Vec<_>>(),
        &["out"],
        &source,
        "",
        true,
        false,
    )?;
    Ok(ReadSpans {
        kernel: Box::new(kernel),
        buffers,
        layout,
        table,
        seed,
        grid,
        threadgroup,
        groups,
    })
}

/// Per binding (index of its first offset, spans, width), then the offsets.
fn descriptors(layout: &[(Vec<usize>, usize)]) -> Result<Array> {
    let mut desc = vec![0u32; layout.len() * 3];
    for (i, (offsets, width)) in layout.iter().enumerate() {
        desc[3 * i] = desc.len().try_into()?;
        desc[3 * i + 1] = offsets.len().try_into()?;
        desc[3 * i + 2] = (*width).try_into()?;
        desc.extend(offsets.iter().map(|&o| o as u32));
    }
    desc.resize(desc.len().max(8), 0);
    Ok(Array::from_slice(&desc, &[desc.len().try_into()?]))
}

impl ReadSpans {
    pub fn bytes(&self) -> usize {
        self.layout
            .iter()
            .map(|(offsets, width)| offsets.len() * width)
            .sum()
    }

    /// One checksum word per group. Bind the preceding output to make a dependent chain.
    pub fn call(&self, dependency: Option<&Array>) -> Result<Array> {
        let dep = dependency.unwrap_or(&self.seed);
        ensure!(
            dep.dtype() == Dtype::U32 && !dep.shape().is_empty() && bytes(dep) >= 4,
            "invalid read dependency"
        );
        let mut inputs = vec![&self.table, dep];
        inputs.extend(&self.buffers);
        self.kernel
            .call(&KernelCall {
                inputs: &inputs,
                template: &[],
                grid: self.grid,
                threadgroup: self.threadgroup,
                out_shapes: &[&[self.groups]],
                out_dtypes: &[Dtype::U32],
                init_value: None,
            })?
            .pop()
            .context("no read checksum")
    }

    /// CPU sum of little-endian words, restarting at each span. Slice first for expert
    /// stacks: do not copy all the experts for the sake of the twelve selected slots.
    pub fn checksum(&self) -> Result<u32> {
        let mut sum = 0u32;
        for (a, (offsets, width)) in self.buffers.iter().zip(&self.layout) {
            let all = (bytes(a) <= 8 << 20)
                .then(|| a.to_vec::<u8>())
                .transpose()?;
            for &start in offsets {
                let end = start + width;
                let part;
                let data = if let Some(all) = &all {
                    &all[start..end]
                } else {
                    part = ops::slice(a, &[start as i32], &[end as i32], &[1])?.to_vec::<u8>()?;
                    &part[..]
                };
                let (words, tail) = data.as_chunks::<4>();
                for &word in words {
                    sum = sum.wrapping_add(u32::from_le_bytes(word));
                }
                for (i, &b) in tail.iter().enumerate() {
                    sum = sum.wrapping_add(u32::from(b) << (8 * i));
                }
            }
        }
        Ok(sum)
    }

    pub fn check(&self, expected: u32) -> Result<()> {
        let groups = self.call(None)?.to_vec::<u32>()?;
        let got = groups.into_iter().fold(0u32, u32::wrapping_add);
        ensure!(
            got == expected,
            "read checksum {got:#x}, expected {expected:#x}"
        );
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        self.check(self.checksum()?)
    }
}

/// One link of a control chain.
pub enum Control {
    Read(ReadSpans),
    Moe(Box<Moe>),
    Batch(Box<Batch>),
    Stage(Box<Stage>),
}

impl Control {
    pub fn bytes(&self) -> usize {
        match self {
            Self::Read(r) => r.bytes(),
            Self::Moe(m) => m.logical_bytes,
            Self::Batch(b) => b.bytes,
            Self::Stage(s) => s.bytes,
        }
    }
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Read(r) => r.validate(),
            Self::Moe(m) => m.validate(),
            Self::Batch(b) => b.validate(),
            Self::Stage(s) => s.validate(),
        }
    }
    pub fn call(&self, dep: Option<&Array>) -> Result<Array> {
        match self {
            Self::Read(r) => r.call(dep),
            Self::Moe(m) => Ok(m.run(dep)?.remove(0)),
            Self::Batch(b) => b.call(dep),
            Self::Stage(s) => s.call(dep),
        }
    }
}

/// The control `kind` of a recorded call; None when the operator has none.
pub fn control(
    kind: &str,
    row: &Dispatch,
    inputs: &[Array],
    outputs: &[Array],
) -> Result<Option<Control>> {
    let (once, best) = (kind == "roof-once", kind == "roof-best");
    Ok(match kind {
        "roof" | "roof-best" | "roof-once" => {
            roof(row, inputs, outputs, once, best)?.map(Control::Read)
        }
        "loads" | "incache" | "selector-given" | "given"
            if row.kernel == "leo_moe_rows_up"
                || (row.kernel == "leo_moe_rows_down" && !kind.ends_with("given")) =>
        {
            Some(Control::Moe(Box::new(Moe::new(
                kind, row, inputs, outputs,
            )?)))
        }
        _ => controls_batch::control(kind, row, inputs, outputs)?
            .map(|b| Control::Batch(Box::new(b))),
    })
}

const MOE_HEADER: &str = concat!(
    include_str!("../../../../kernels/omlx/headers/decode_moe_fp4_fp8.h"),
    include_str!("../../../../kernels/leo/moe_rows/moe_rows.h"),
    include_str!("../../../../kernels/leo/probe/moe/control.h")
);

pub struct Moe {
    kernel: MetalKernel,
    selector: Option<MetalKernel>,
    given: bool,
    loads: bool,
    up: bool,
    grid: [u32; 3],
    tg: [u32; 3],
    template: Vec<(&'static str, leo_mlx::TArg)>,
    inputs: Vec<Array>,
    outputs: Vec<Array>,
    logical_bytes: usize,
    rows: i32,
    top: i32,
    dim: i32,
    inter: i32,
}

impl Moe {
    fn new(kind: &str, row: &Dispatch, inputs: &[Array], outputs: &[Array]) -> Result<Self> {
        use leo_mlx::TArg::Int;
        let up = row.kernel.ends_with("up");
        let given = kind.ends_with("given");
        let loads = kind == "loads";
        let (ne, dim, inter, rows, top) = if up {
            let w = inputs[5].shape();
            let rows = inputs[0].shape()[0] / w[0];
            (w[0], w[2] * 8, w[1], rows, outputs[2].shape()[0] / rows)
        } else {
            let w = inputs[2].shape();
            let rows = inputs[5].shape()[0] / (w[2] * 8);
            (w[0], w[1], w[2] * 8, rows, inputs[1].shape()[0] / rows)
        };
        ensure!(
            up || row.grid[1] == 1,
            "down control requires one row group"
        );
        let mut template = vec![
            ("TOPK", Int(top)),
            ("DIM", Int(dim)),
            ("INTER", Int(inter)),
            ("NB", Int(rows)),
        ];
        template.push(if up {
            ("NE", Int(ne))
        } else {
            ("G", Int(rows))
        });
        let mut names: Vec<_> = row.inputs.iter().map(|b| b.name.as_str()).collect();
        let mut results: Vec<_> = row.outputs.iter().map(|b| b.name.as_str()).collect();
        if given {
            names.extend(["selected", "routing"]);
            results.truncate(2);
        } else if loads {
            results = vec!["fold"];
        } else {
            for &i in if up {
                &[5, 6, 8, 9, 11, 12, 14, 15][..]
            } else {
                &[2, 3, 6, 7][..]
            } {
                ensure!(
                    bytes(&inputs[i]) >= 65536,
                    "weight too small for cache control"
                );
            }
        }
        // Binding the previous result is a graph dependency, not an extra arithmetic operation.
        names.push("previous");
        let source = match (up, given, loads) {
            (true, true, _) => include_str!("../../../../kernels/leo/probe/moe/given.metal"),
            (true, _, true) => include_str!("../../../../kernels/leo/probe/moe/loads_up.metal"),
            (false, _, true) => include_str!("../../../../kernels/leo/probe/moe/loads_down.metal"),
            (true, _, _) => include_str!("../../../../kernels/leo/probe/moe/up.metal"),
            (false, _, _) => include_str!("../../../../kernels/leo/probe/moe/down.metal"),
        };
        let name = format!(
            "leo_probe_{}_{}",
            if given { "given" } else { kind },
            if up { "up" } else { "down" }
        );
        let kernel = MetalKernel::new(&name, &names, &results, source, MOE_HEADER, true, false)?;
        let selector = given
            .then(|| {
                MetalKernel::new(
                    "leo_probe_select",
                    &["scores", "bias", "route_scale", "previous"],
                    &["selected", "routing"],
                    include_str!("../../../../kernels/leo/probe/moe/select.metal"),
                    MOE_HEADER,
                    true,
                    false,
                )
            })
            .transpose()?;
        let mut m = Self {
            kernel,
            selector,
            given,
            loads,
            up,
            grid: row.grid,
            tg: row.threadgroup,
            template,
            inputs: inputs.to_vec(),
            outputs: outputs.to_vec(),
            logical_bytes: roof(row, inputs, outputs, false, false)?
                .context("a kernel's read")?
                .bytes(),
            rows,
            top,
            dim,
            inter,
        };
        if given {
            let selected = m.select(&inputs[0])?;
            compare(&selected, &outputs[2..])?;
            if kind == "given" {
                m.selector = None;
                m.inputs.extend(selected);
            }
        }
        Ok(m)
    }

    fn select(&self, prev: &Array) -> Result<Vec<Array>> {
        let shape = [self.rows * self.top];
        self.selector
            .as_ref()
            .context("missing route selector")?
            .call(&KernelCall {
                inputs: &[&self.inputs[0], &self.inputs[1], &self.inputs[2], prev],
                template: &self.template,
                grid: [32 * self.rows as u32, 1, 1],
                threadgroup: [32, 1, 1],
                out_shapes: &[&shape, &shape],
                out_dtypes: &[Dtype::I32, Dtype::F32],
                init_value: None,
            })
    }

    fn run(&self, dep: Option<&Array>) -> Result<Vec<Array>> {
        let prev = dep.unwrap_or(&self.outputs[0]);
        let mut inputs: Vec<_> = self.inputs.iter().collect();
        let sel;
        if self.selector.is_some() {
            sel = self.select(prev)?;
            inputs.extend(&sel);
        }
        inputs.push(prev);
        let results = if self.given {
            &self.outputs[..2]
        } else {
            &self.outputs
        };
        let (shapes, dtypes): (Vec<_>, Vec<_>) = if self.loads {
            let words = if self.up {
                (self.rows * self.top + 1) * self.inter * 2
            } else {
                (self.rows * self.top + 2) * self.dim
            };
            (vec![vec![words]], vec![Dtype::U32])
        } else {
            results.iter().map(|a| (a.shape(), a.dtype())).unzip()
        };
        self.kernel.call(&KernelCall {
            inputs: &inputs,
            template: &self.template,
            grid: self.grid,
            threadgroup: self.tg,
            out_shapes: &shapes.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            out_dtypes: &dtypes,
            init_value: None,
        })
    }

    fn validate(&self) -> Result<()> {
        let result = self.run(None)?;
        if self.given {
            return compare(&result, &self.outputs[..2]);
        }
        if self.loads {
            return self.check_folds(&result[0].to_vec::<u32>()?);
        }
        // Only the routes are independent of the wrapped weights. Require deterministic
        // outputs too, without equating the wrapped dot products to the original ones.
        if self.up {
            compare(&result[2..], &self.outputs[2..])?;
        }
        compare(&result, &self.run(None)?)
    }

    fn check_folds(&self, got: &[u32]) -> Result<()> {
        let a = &self.inputs;
        let ids = if self.up { &self.outputs[2] } else { &a[1] }.to_vec::<i32>()?;
        let limit = if self.up {
            a[3].to_vec::<f32>()?[0].to_bits()
        } else {
            0
        };
        let rw = if self.up {
            self.outputs[3].to_vec::<f32>()?
        } else {
            vec![0.; ids.len()]
        };
        let mut at = 0;
        for slot in 0..=ids.len() {
            let shared = slot == ids.len();
            let e = ids.get(slot).copied().unwrap_or(0);
            let route = limit ^ e as u32 ^ rw.get(slot).copied().unwrap_or(0.).to_bits();
            let (first, k, n) = if self.up {
                (if shared { 11 } else { 5 }, self.dim, self.inter)
            } else {
                (if shared { 6 } else { 2 }, self.inter, self.dim)
            };
            let group = if !self.up && shared { 2 } else { 4 };
            let x = if self.up {
                &a[4]
            } else if shared {
                &a[5]
            } else {
                &a[0]
            };
            let x = x.to_vec::<f32>()?;
            let base = if self.up {
                slot / self.top as usize
            } else {
                slot
            };
            let x = if shared {
                &x[..]
            } else {
                &x[base * k as usize..(base + 1) * k as usize]
            };
            let activation = x.iter().fold(0u32, |sum, f| sum.wrapping_add(f.to_bits()));
            let mut matrices = Vec::new();
            for i in (first..=first + if self.up { 3 } else { 0 }).step_by(3) {
                let matrix = |a: &Array| {
                    if shared {
                        Ok(a.clone())
                    } else {
                        let s = a.shape();
                        ops::slice(a, &[e, 0, 0], &[e + 1, s[1], s[2]], &[1, 1, 1])
                    }
                };
                matrices.push((
                    matrix(&a[i])?.to_vec::<u32>()?,
                    matrix(&a[i + 1])?.to_vec::<u8>()?,
                ));
            }
            for r in (0..n as usize).step_by(group) {
                for (w, s) in &matrices {
                    let wpr = k as usize / if shared { 4 } else { 8 };
                    let spr = k as usize / 32;
                    let word = w[r * wpr..(r + group) * wpr]
                        .iter()
                        .fold(0u32, |v, b| v ^ b);
                    let copies = if !shared && k % 512 == 0 { 2 } else { 4 };
                    let scales = s[r * spr..(r + group) * spr]
                        .iter()
                        .map(|&b| u32::from(b) * copies)
                        .sum::<u32>();
                    ensure!(
                        got[at..at + 4] == [word, scales, activation, route],
                        "loads fold at {at}: {:?} expected {:?}",
                        &got[at..at + 4],
                        [word, scales, activation, route]
                    );
                    at += 4;
                }
            }
        }
        ensure!(at == got.len(), "fold length");
        Ok(())
    }
}

pub(super) fn compare(got: &[Array], expected: &[Array]) -> Result<()> {
    ensure!(got.len() == expected.len(), "MoE result count");
    for (i, (a, b)) in got.iter().zip(expected).enumerate() {
        ensure!(
            a.dtype() == b.dtype()
                && a.shape() == b.shape()
                && ops::view(a, Dtype::U8)?.to_vec::<u8>()?
                    == ops::view(b, Dtype::U8)?.to_vec::<u8>()?,
            "MoE result {i} differs"
        );
    }
    Ok(())
}

/// A fixed 64 MiB read, to compare launches by.
pub fn fingerprint() -> Result<ReadSpans> {
    let data = Array::from_slice(
        &(0..1u32 << 24)
            .map(|i| i.wrapping_mul(1664525) ^ 0x12345678)
            .collect::<Vec<_>>(),
        &[1 << 24],
    );
    read_spans(vec![Spans::whole(&data)], [256 * 4096, 1, 1], [256, 1, 1])
}

/// Read what the operator reads (`once`: a weight that it reads in several passes a single time), at its own launch or, with
/// `best`, at the fastest that `leo-rank probe ceilings` measured for the size. None for a call without a launch of its own.
fn roof(
    row: &Dispatch,
    inputs: &[Array],
    outputs: &[Array],
    once: bool,
    best: bool,
) -> Result<Option<ReadSpans>> {
    let Some((mut grid, mut threadgroup)) = controls_batch::launch(row, inputs)? else {
        return Ok(None);
    };
    let spans = operator_spans(row, inputs, outputs, once)?;
    if best {
        let (threads, group) = best_launch(spans.iter().map(|s| s.offsets.len() * s.width).sum());
        (grid, threadgroup) = ([threads, 1, 1], [group, 1, 1]);
    }
    Ok(Some(read_spans(spans, grid, threadgroup)?))
}

/// (threads, threads per group) of the fastest plain read of this many bytes. From `probe ceilings` on both Macs,
/// 2026-12-23: the best median time of seven launches per weight class, 14 rounds each, reading four layers' resident
/// weights in turn. The classes: routed experts 38 and 75 MB; wq_b, wo_a and wo_b 17 to 22; shared experts and
/// wq_a / wkv 6 to 12; the gate 4.
pub(super) fn best_launch(bytes: usize) -> (u32, u32) {
    match bytes {
        32_000_000.. => (1 << 21, 512),
        16_000_000.. => (1 << 19, 128),
        6_000_000.. => (1 << 18, 256),
        // Not more threads than 16-byte vectors.
        _ => (
            (bytes as u32 / 16).next_multiple_of(256).clamp(256, 49_152),
            256,
        ),
    }
}

/// One logical read per bound input, except for routed/indirect reads and unused placeholders.
fn operator_spans<'a>(
    row: &Dispatch,
    inputs: &'a [Array],
    outputs: &[Array],
    once: bool,
) -> Result<Vec<Spans<'a>>> {
    ensure!(
        row.inputs.len() == inputs.len(),
        "binding count for {}",
        row.key
    );
    if let Some(spans) = controls_batch::reads(row, inputs, once)? {
        return Ok(spans);
    }
    let mut spans: Vec<_> = inputs.iter().map(Spans::whole).collect();
    let name = row.kernel.as_str();
    if name == "leo_moe_rows_up" || name == "leo_moe_rows_down" {
        let ids = if name.ends_with("up") {
            outputs.get(2)
        } else {
            inputs.get(1)
        }
        .context("missing routed indices")?
        .to_vec::<i32>()?;
        for (binding, span) in row.inputs.iter().zip(&mut spans) {
            match binding.name.as_str() {
                "w1" | "w2" | "w3" | "s1p" | "s2p" | "s3p" => {
                    span.width /= span.data.shape()[0] as usize;
                    span.offsets = ids
                        .iter()
                        .map(|&i| Ok(usize::try_from(i)? * span.width))
                        .collect::<Result<_>>()?;
                }
                "b1p" | "b2p" | "b3p" | "sb1" | "sb2" | "sb3" => span.offsets.clear(),
                _ => (),
            }
        }
    } else if matches!(
        name,
        "v41_decode_attn_scores_bq" | "v41_decode_attn_pv_bq" | "leo_verify_fold_pv_merge"
    ) {
        let w = usize::from(name.contains("scores"));
        let wi = inputs[w + 2].to_vec::<i32>()?;
        let ci = inputs[w + 3].to_vec::<i32>()?;
        let meta = inputs[w + 4].to_vec::<i32>()?;
        for j in 0..2 {
            let s = &mut spans[w + j];
            s.offsets.clear();
            s.width = *s.data.shape().last().context("KV shape")? as usize;
            for (r, m) in meta.as_chunks::<8>().0.iter().enumerate() {
                let (base, ids) = if j == 1 {
                    (m[5] as usize, &ci[r * m[6] as usize..])
                } else if inputs[w].shape()[0] == 1 {
                    (r, &wi[..])
                } else {
                    (r * inputs[w].shape()[1] as usize, &wi[r * m[0] as usize..])
                };
                for &id in &ids[..m[j] as usize] {
                    if (0..m[2 + j]).contains(&id) {
                        s.offsets.push((base + id as usize) * s.width);
                    }
                }
            }
        }
        if meta.as_chunks::<8>().0.iter().all(|m| m[1] == 0) {
            spans[w + 3].offsets.clear();
        }
    } else if matches!(
        name,
        "leo_packed_index_nax_cand" | "deepseek_v41_packed_index_mma"
    ) {
        let m = inputs[4].to_vec::<i32>()?;
        // The verify's NAX candidate layers are all 1:1. The generic scorer passes its ratio explicitly.
        let (n, cols, start, ratio, base) = match *m.as_slice() {
            [n, cols, start, base] => (n, cols, start, 1, base),
            [_, n, cols, start, ratio, base] => (n, cols, start, ratio, base),
            _ => anyhow::bail!("packed index metadata"),
        };
        let candidates = inputs[3].to_vec::<i32>()?;
        if candidates.len() == 1 {
            spans[3].offsets.clear();
        }
        let keys = &mut spans[1];
        keys.width = *keys.data.shape().last().context("packed keys")? as usize;
        keys.offsets.clear();
        for query in 0..row.grid[1] as i32 {
            let visible = (start + query + 1) / ratio;
            for col in 0..cols {
                let id = if candidates.len() == 1 {
                    col
                } else {
                    candidates[(query * cols + col) as usize]
                };
                if (0..n).contains(&id) && id + base < visible {
                    keys.offsets.push(id as usize * keys.width);
                }
            }
        }
    } else if name.contains("gemv_fp8_nb") || name.contains("wqb_rope_nb") {
        for (binding, span) in row.inputs.iter().zip(&mut spans) {
            if matches!(binding.name.as_str(), "ba" | "bb" | "bi")
                || (matches!(binding.name.as_str(), "wb" | "sb") && span.width <= 32)
            {
                span.offsets.clear();
            }
        }
    }
    spans.retain(|s| !s.offsets.is_empty());
    Ok(spans)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe::arms::Binding;

    #[test]
    fn read_spans_checksum() -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let a = Array::from_slice(&(0..243u8).collect::<Vec<_>>(), &[243]);
        let b = Array::from_slice(&[7i32], &[1]);
        for n in [0, 1, 2, 4] {
            let read = read_spans(
                vec![
                    Spans {
                        data: &a,
                        offsets: vec![3; n],
                        width: 219,
                    },
                    Spans::whole(&b),
                ],
                [37, 2, 3],
                [32, 1, 1],
            )?;
            read.validate()?;
            assert_eq!(read.bytes(), n * 219 + 4);
            let first = read.call(None)?;
            eval(&[&read.call(Some(&first))?])?;
        }
        Ok(())
    }

    #[test]
    fn control_launch_matches_production() -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let data = Array::from_slice(&(0..128u32).collect::<Vec<_>>(), &[4, 4, 8]);
        let idx = Array::from_slice(&[3i32, 0, 3], &[1, 3]);
        let row = Dispatch {
            layer: 0,
            ord: 0,
            key: String::new(),
            kernel: "leo_moe_rows_down".into(),
            grid: [448 * 5, 2, 1],
            threadgroup: [448, 1, 1],
            inputs: [("w2", &data), ("idx", &idx)]
                .iter()
                .map(|&(name, a)| Binding {
                    name: name.into(),
                    shape: a.shape(),
                    dtype: format!("{:?}", a.dtype()),
                    bytes: bytes(a),
                    from: String::new(),
                })
                .collect(),
            outputs: vec![],
            native: vec![],
            native_members: vec![],
            merge_from: None,
            ..Dispatch::default()
        };
        let read = roof(&row, &[data, idx], &[], false, false)?.unwrap();
        assert_eq!((read.grid, read.threadgroup), (row.grid, row.threadgroup));
        assert_eq!(read.bytes(), 3 * 128 + 12);
        read.validate()
    }

    #[test]
    fn loads_only_fold_matches_cpu() -> Result<()> {
        use crate::kernels::{
            dspark_verify::ffn::MoeWeights,
            ffn::tests::{Rng, random_down_weights, random_up_weights, reduced_dims},
            moe_rows::MoeRows,
        };
        use leo_mlx::tap;
        let _guard = leo_mlx::test::gpu_lock();
        struct Check;
        impl tap::Tap for Check {
            fn kernel(
                &mut self,
                k: &MetalKernel,
                c: &KernelCall<'_>,
                build: &mut tap::Build<'_>,
            ) -> Result<Vec<Array>> {
                let out = build(c)?;
                let inputs: Vec<_> = c.inputs.iter().copied().cloned().collect();
                let bindings = |names: &[String], xs: &[Array]| {
                    names
                        .iter()
                        .zip(xs)
                        .map(|(name, a)| Binding {
                            name: name.clone(),
                            shape: a.shape(),
                            dtype: format!("{:?}", a.dtype()),
                            bytes: bytes(a),
                            from: String::new(),
                        })
                        .collect()
                };
                let row = Dispatch {
                    layer: 0,
                    ord: 0,
                    key: String::new(),
                    kernel: k.name().into(),
                    grid: c.grid,
                    threadgroup: c.threadgroup,
                    inputs: bindings(k.inputs(), &inputs),
                    outputs: bindings(k.outputs(), &out),
                    native: vec![],
                    native_members: vec![],
                    merge_from: None,
                    ..Dispatch::default()
                };
                for kind in [
                    "roof",
                    "roof-best",
                    "loads",
                    "incache",
                    "given",
                    "selector-given",
                ] {
                    if kind.ends_with("given") && k.name().ends_with("down") {
                        continue;
                    }
                    let m = control(kind, &row, &inputs, &out)?.context("unsupported")?;
                    m.validate()
                        .with_context(|| format!("{kind} {}", k.name()))?;
                    let root = m.call(None)?;
                    if kind == "incache" {
                        // Independent oracle: the production kernel on physically repeated
                        // 64 KiB prefixes instead of a masked address calculation.
                        let mut tiled = inputs.clone();
                        for a in &mut tiled {
                            if !matches!(a.dtype(), Dtype::U8 | Dtype::U32) {
                                continue;
                            }
                            let len = (65536 / a.dtype().size()) as i32;
                            let prefix = ops::slice(&ops::reshape(a, &[-1])?, &[0], &[len], &[1])?;
                            let repeat =
                                ops::broadcast_to(&prefix, &[(bytes(a) / 65536) as i32, len])?;
                            *a = ops::reshape(&ops::contiguous(&repeat)?, &a.shape())?;
                        }
                        let refs: Vec<_> = tiled.iter().collect();
                        let expected = build(&KernelCall {
                            inputs: &refs,
                            ..*c
                        })?;
                        let Control::Moe(masked) = &m else {
                            unreachable!()
                        };
                        compare(&masked.run(None)?, &expected)?;
                    }
                    eval(&[&m.call(Some(&root))?])?;
                }
                Ok(out)
            }
        }
        let mut d = reduced_dims();
        d.dim = 2048;
        d.inter = 1024;
        d.n_experts = 8;
        d.topk = 4;
        let mut r = Rng::new(41);
        let up = random_up_weights(&d, &mut r);
        let (w2, sw2) = random_down_weights(&d, &mut r);
        let w = MoeWeights {
            gate_w: &up.gate_w,
            gate_bias: &up.bias,
            w1: (&up.w1).into(),
            w3: (&up.w3).into(),
            w2: (&w2).into(),
            sw1: (&up.sw1).into(),
            sw3: (&up.sw3).into(),
            sw2: (&sw2).into(),
        };
        let scores = Array::from_slice(&r.f32s(16, 1.), &[16]);
        let xq = Array::from_slice(&r.f32s(4096, 1.), &[4096]);
        let scalar = Array::from_slice(&[1.25f32], &[1]);
        let zero = Array::from_slice(&[0f32; 8], &[8]);
        let rows = MoeRows::new()?;
        let _tap = tap::arm(Check)?;
        let result = rows.up(&d, 2, &scores, &w, &scalar, &scalar, &xq, &zero)?;
        rows.down(&d, 2, &result, &w, &zero)?;
        Ok(())
    }
}
