//! Opt-in capture of the routed experts of DSpark target-verify blocks, and their weight-traffic accounting
//! (`leo-rank serve --verify-moe-trace`).
//!
//! **Capture.** Only the verify blocks [`crate::dspark::Cycle::step`] and [`crate::dspark::Cycle::step_batch`] run
//! are captured: no draft pass, activation, plain decode or prefill. Each actual block is opened with
//! its streams (call slot, verified width, width before the batch cap, context) before it is built, every layer's FFN
//! keeps a handle on the router's lazy `idx` (i32 [N · topk], already part of the graph: no new node, no eval), and
//! the block is closed when built (discarded when the build failed). After the cycle's existing host read (the
//! packets, of which every layer's `idx` is an ancestor) the routes of each block one of whose streams was read are
//! copied to the host, only when already available (never a wait; otherwise the block counts as unread). The caller
//! drains one [`CallRoutes`] per model invocation with [`take_verify_traffic`].
//!
//! Collection is per thread and off by default ([`set_verify_traffic`]). Off, the cycle and the layer loop only check
//! a thread-local flag: no allocation, graph node, eval or I/O. The outputs are the same bits on or off (the routes
//! are read only after the read the cycle makes anyway).
//!
//! **Accounting** ([`layer_stats`]): per block and layer the route histogram c_e of the row-major ids, S = Σ c_e =
//! N · topk slots, U = |{e : c_e > 0}|, and the routed weight passes of the block's actual MoE path: rows and tiles
//! read an expert's w1/w3 and w2 once per (row, slot) (P_up = P_down = S); the grouped path once per work item of at
//! most [`UP_ROUTES`] / [`DOWN_ROUTES`] routes of one expert (P_up = Σ ⌈c_e / 2⌉, P_down = Σ ⌈c_e / 4⌉), on either
//! shared-expert arithmetic. The shared expert is read once per block on rows and tiles, and on the grouped path once per
//! [`SHARED_ROWS`] rows on the tiles' arithmetic, per [`SHARED_ROWS_ROWS`] rows on the rows' and per block on the tensor
//! unit. The byte sizes of one pass ([`PassBytes`]) are this rank's: logical weight + scale bytes, not DRAM traffic.

use std::cell::{Cell, RefCell};

use anyhow::{Result, ensure};
use leo_mlx::Array;

use crate::Model;
use crate::kernels::dspark_verify::ffn::{
    GROUPED_ROWS_ROWS as GROUPED_ROWS_FROM, GROUPED_ROWS_TILES as GROUPED_TILES_FROM, MMA_MAX_ROWS,
    MoeOn, MoePath,
};
use crate::kernels::moe_grouped::{
    DOWN_ROUTES as DOWN_CAP, SHARED_ROWS_CHUNK, UP_ROUTES as UP_CAP,
};

/// The most routes of one expert a grouped `up` work item takes (one w1 + w3 pass).
pub const UP_ROUTES: usize = UP_CAP as usize;
/// The most routes of one expert a grouped `down` work item takes (one w2 pass).
pub const DOWN_ROUTES: usize = DOWN_CAP as usize;
/// Rows per shared-expert pass on the grouped path (its tiles' column block).
pub const SHARED_ROWS: usize = MMA_MAX_ROWS as usize;
/// Rows per shared-expert pass on the grouped path with the rows arithmetic (its column chunk).
pub const SHARED_ROWS_ROWS: usize = SHARED_ROWS_CHUNK as usize;
/// From this many rows a verify MoE on the tiles' band runs the grouped path.
pub const GROUPED_ROWS_TILES: usize = GROUPED_TILES_FROM as usize;
/// From this many rows a verify MoE on the rows kernels' band runs the grouped path.
pub const GROUPED_ROWS_ROWS: usize = GROUPED_ROWS_FROM as usize;

/// The routed-MoE kernels a verify block ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    /// `moe_up_nb` / `moe_down_routed_nb`: one routed weight pass per (row, slot).
    Rows,
    /// `moe_up_nb_mma` / `moe_down_routed_nb`: the routed experts as rows, the shared expert on the tiles.
    Tiles,
    /// `kernels::moe_grouped`: one routed pass per work item of one expert, the shared expert on the tiles.
    Grouped,
    /// `kernels::moe_grouped` with the shared expert on the rows kernels' arithmetic.
    GroupedRows,
    /// `kernels::moe_grouped` with the shared expert on the tensor unit.
    GroupedNative,
}

impl From<MoeOn<'_>> for Path {
    /// The path of a call that ran these kernels, the dispatch's own decision.
    fn from(on: MoeOn<'_>) -> Self {
        match on {
            MoeOn::Path(MoePath::Rows) => Path::Rows,
            MoeOn::Path(MoePath::Tiles) => Path::Tiles,
            MoeOn::Path(MoePath::Grouped) => Path::Grouped,
            MoeOn::Path(MoePath::GroupedRows) => Path::GroupedRows,
            MoeOn::Native(_) => Path::GroupedNative,
        }
    }
}

impl Path {
    pub fn as_str(self) -> &'static str {
        match self {
            Path::Rows => "rows",
            Path::Tiles => "tiles",
            Path::Grouped => "grouped",
            Path::GroupedRows => "grouped-rows",
            Path::GroupedNative => "grouped-native",
        }
    }
}

/// The MoE dims of a model, this rank's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeDims {
    pub layers: usize,
    pub n_experts: usize,
    pub topk: usize,
    pub dim: usize,
    /// This rank's expert neurons.
    pub inter: usize,
}

impl MoeDims {
    pub fn of(m: &Model) -> Self {
        let t = &m.cfg.text_config;
        Self {
            layers: m.cfg.n_layers(),
            n_experts: t.n_routed_experts,
            topk: t.num_experts_per_tok,
            dim: m.cfg.dim(),
            inter: m.cfg.moe_inter_local(m.size),
        }
    }
}

/// The bytes of one weight pass, this rank's (weights and their e8m0 scales; the MX kernels' zero bias inputs and
/// the gate bias are not counted).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassBytes {
    /// One routed expert's w1 + w3 (MXFP4): one up pass.
    pub up_item: u64,
    /// One routed expert's w2 (MXFP4): one down pass.
    pub down_item: u64,
    /// The shared expert's sw1 + sw3 (MXFP8): one shared up pass.
    pub shared_up: u64,
    /// The shared expert's sw2 (MXFP8): one shared down pass.
    pub shared_down: u64,
    /// The router's bf16 gate matrix [n_experts, dim], read once per layer and block.
    pub router: u64,
}

impl PassBytes {
    /// From the dims: MXFP4 `dim · inter · (1/2 + 1/32)` per projection, MXFP8 `dim · inter · (1 + 1/32)`, bf16
    /// router `2 · dim · n_experts`.
    pub fn of_dims(d: &MoeDims) -> Self {
        let (dim, inter, ne) = (d.dim as u64, d.inter as u64, d.n_experts as u64);
        let fp4 = dim * inter / 2 + dim * inter / 32;
        let fp8 = dim * inter + dim * inter / 32;
        Self {
            up_item: 2 * fp4,
            down_item: fp4,
            shared_up: 2 * fp8,
            shared_down: fp8,
            router: 2 * dim * ne,
        }
    }

    /// From layer 0's loaded arrays (every layer has the same shapes).
    pub fn of_model(m: &Model) -> Self {
        fn bytes(a: &Array) -> u64 {
            a.shape().iter().map(|&d| d.max(0) as u64).product::<u64>() * a.dtype().size() as u64
        }
        let p = |x: &crate::load::Proj| bytes(&x.weight) + bytes(&x.scales);
        let f = &m.layers[0].ffn;
        let ne = (m.cfg.text_config.n_routed_experts as u64).max(1);
        Self {
            up_item: (p(&f.experts_w1) + p(&f.experts_w3)) / ne,
            down_item: p(&f.experts_w2) / ne,
            shared_up: p(&f.shared_experts_w1) + p(&f.shared_experts_w3),
            shared_down: p(&f.shared_experts_w2),
            router: bytes(&f.gate_weight),
        }
    }

    /// One routed expert's w1, w3 and w2.
    pub fn expert(&self) -> u64 {
        self.up_item + self.down_item
    }
}

/// One layer's routes of one block, accounted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerStats {
    /// (expert, routes) of every routed expert, by expert id.
    pub counts: Vec<(u32, u32)>,
    /// S = N · topk.
    pub slots: u64,
    /// U, the distinct experts.
    pub unique: u64,
    /// Routed up passes (w1 + w3) of the path.
    pub up: u64,
    /// Routed down passes (w2) of the path.
    pub down: u64,
    /// Shared-expert up and down passes of the path (each).
    pub shared: u64,
    /// `unique`, `up`, `down` over the first j + 1 rows, at the same path (length N).
    pub prefix_unique: Vec<u64>,
    pub prefix_up: Vec<u64>,
    pub prefix_down: Vec<u64>,
}

/// Accounts one layer's routes `ids` (row-major i32 [rows · topk], each in 0..n_experts) on `path`.
pub fn layer_stats(
    ids: &[i32],
    rows: usize,
    topk: usize,
    n_experts: usize,
    path: Path,
) -> Result<LayerStats> {
    ensure!(rows >= 1 && topk >= 1, "routes of {rows} rows, topk {topk}");
    ensure!(
        ids.len() == rows * topk,
        "{} route ids for {rows} rows of topk {topk}",
        ids.len()
    );
    let mut c = vec![0u32; n_experts];
    let (mut unique, mut up, mut down) = (0u64, 0u64, 0u64);
    let mut prefix_unique = Vec::with_capacity(rows);
    let mut prefix_up = Vec::with_capacity(rows);
    let mut prefix_down = Vec::with_capacity(rows);
    for row in ids.chunks_exact(topk) {
        for &e in row {
            let e = usize::try_from(e)
                .ok()
                .filter(|&e| e < n_experts)
                .ok_or_else(|| anyhow::anyhow!("route to expert {e} of {n_experts}"))?;
            c[e] += 1;
            let n = u64::from(c[e]);
            unique += u64::from(n == 1);
            match path {
                Path::Rows | Path::Tiles => {
                    up += 1;
                    down += 1;
                }
                // the n-th route of an expert opens a new work item when n - 1 is a multiple of the cap
                Path::Grouped | Path::GroupedRows | Path::GroupedNative => {
                    up += u64::from((n - 1) % UP_ROUTES as u64 == 0);
                    down += u64::from((n - 1) % DOWN_ROUTES as u64 == 0);
                }
            }
        }
        prefix_unique.push(unique);
        prefix_up.push(up);
        prefix_down.push(down);
    }
    let shared = match path {
        Path::Rows | Path::Tiles | Path::GroupedNative => 1,
        Path::Grouped => rows.div_ceil(SHARED_ROWS) as u64,
        Path::GroupedRows => rows.div_ceil(SHARED_ROWS_ROWS) as u64,
    };
    Ok(LayerStats {
        counts: c
            .iter()
            .enumerate()
            .filter(|&(_, &n)| n > 0)
            .map(|(e, &n)| (e as u32, n))
            .collect(),
        slots: ids.len() as u64,
        unique,
        up,
        down,
        shared,
        prefix_unique,
        prefix_up,
        prefix_down,
    })
}

/// The grouped path's work items for route counts `counts` with at most `cap` routes per item: Σ ⌈c / cap⌉.
pub fn grouped_items(counts: &[u32], cap: usize) -> u64 {
    counts
        .iter()
        .map(|&c| (c as u64).div_ceil(cap as u64))
        .sum()
}

/// One stream of a captured verify block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamSlot {
    /// The stream's position in the call's streams.
    pub slot: usize,
    /// Its verified rows R = K + 1 (after the batch cap).
    pub width: usize,
    /// Its rows before the batch cap (`capped_widths`).
    pub uncapped: usize,
    /// The cache position before the verify (None when the cache's layers disagree).
    pub context: Option<usize>,
    /// A sampled (not greedy) request.
    pub sampled: bool,
}

/// One layer's routes of a block, on the host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerRoutes {
    pub layer: usize,
    pub path: Path,
    /// Row-major i32 [rows · topk].
    pub ids: Vec<i32>,
}

/// One captured verify block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockRoutes {
    /// The block's index in the call.
    pub block: usize,
    /// Its streams, in row order.
    pub streams: Vec<StreamSlot>,
    /// Σ width.
    pub rows: usize,
    /// Every layer's routes, in layer order.
    pub layers: Vec<LayerRoutes>,
}

/// What one model invocation captured.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CallRoutes {
    /// The blocks read, in order.
    pub blocks: Vec<BlockRoutes>,
    /// Blocks built but never read (no stream of theirs reached the host read, or routes not available then).
    pub unread: usize,
    /// Blocks whose build failed.
    pub failed: usize,
}

struct Open {
    block: usize,
    streams: Vec<StreamSlot>,
    layers: Vec<(usize, Path, Array)>,
}

#[derive(Default)]
struct State {
    open: Option<Open>,
    built: Vec<Open>,
    call: CallRoutes,
}

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static STATE: RefCell<State> = RefCell::new(State::default());
}

/// Turns the calling thread's capture on or off. Off drops whatever it holds.
pub fn set_verify_traffic(on: bool) {
    ON.with(|c| c.set(on));
    if !on {
        ARMED.with(|c| c.set(false));
        STATE.with(|s| *s.borrow_mut() = State::default());
    }
}

/// Whether the calling thread captures.
pub(crate) fn enabled() -> bool {
    ON.with(Cell::get)
}

/// Whether a block is open (the layers record their routes).
pub(crate) fn armed() -> bool {
    ARMED.with(Cell::get)
}

/// Opens block `block` of the call with its `streams` (call only when [`enabled`]). A block still open (its build
/// never closed) is dropped as failed.
pub(crate) fn open(block: usize, streams: Vec<StreamSlot>) {
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        if s.open.take().is_some() {
            s.call.failed += 1;
        }
        s.open = Some(Open {
            block,
            streams,
            layers: vec![],
        });
    });
    ARMED.with(|c| c.set(true));
}

/// One layer's lazy routes of the open block (call only when [`armed`]), on `path`.
pub(crate) fn record(layer: usize, path: Path, idx: &Array) {
    STATE.with(|s| {
        if let Some(o) = s.borrow_mut().open.as_mut() {
            o.layers.push((layer, path, idx.clone()));
        }
    });
}

/// Closes the open block: kept for [`read`] when its build succeeded, else dropped as failed. Nothing when off.
pub(crate) fn close(ok: bool) {
    if !armed() {
        return;
    }
    ARMED.with(|c| c.set(false));
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        if let Some(o) = s.open.take() {
            if ok {
                s.built.push(o);
            } else {
                s.call.failed += 1;
            }
        }
    });
}

/// After the host read: copies the routes of every built block `read(block)` says was read and whose routes are
/// available (never waits), else counts it unread. Nothing when off.
pub(crate) fn read(was_read: impl Fn(usize) -> bool) {
    if !enabled() {
        return;
    }
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        for o in std::mem::take(&mut s.built) {
            let ready = was_read(o.block) && o.layers.iter().all(|(.., a)| a.is_available());
            let layers: Option<Vec<LayerRoutes>> = ready
                .then(|| {
                    o.layers
                        .iter()
                        .map(|(layer, path, a)| {
                            Some(LayerRoutes {
                                layer: *layer,
                                path: *path,
                                ids: a.to_vec::<i32>().ok()?,
                            })
                        })
                        .collect()
                })
                .flatten();
            match layers {
                Some(layers) => {
                    let rows = o.streams.iter().map(|x| x.width).sum();
                    s.call.blocks.push(BlockRoutes {
                        block: o.block,
                        streams: o.streams,
                        rows,
                        layers,
                    });
                }
                None => s.call.unread += 1,
            }
        }
    });
}

/// Drains what the calling thread captured since the last take: blocks left open or built but not read count as
/// failed and unread.
pub fn take_verify_traffic() -> CallRoutes {
    ARMED.with(|c| c.set(false));
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let mut call = std::mem::take(&mut s.call);
        call.failed += usize::from(s.open.take().is_some());
        call.unread += std::mem::take(&mut s.built).len();
        call
    })
}

#[cfg(test)]
mod tests;
