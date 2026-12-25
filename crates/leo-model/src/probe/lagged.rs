//! `probe lagged`: two tokens through plain decode's one-row trunk, their layers submitted in turn, against the two-row
//! verify trunk on the same tokens. Both run under a one-Mac collective.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, async_eval, eval, graph};
use leo_tp::{Collective, Identity, WindowCtx};
use leo_weights::WeightSource;

use super::arms::{Measurement, UnitSum, copy_stub, pack_peer};
use super::cycle::fork_cache;
use super::verify::Kernels;
use crate::decode::{self, attn_block, embed, ffn_block, hc::Carry};
use crate::route_trace::{set_route_trace, take_routes};
use crate::{Cache, Model, head};

/// How chain 1 runs beside chain 0. Layer l of chain 0 is always submitted before layer l of chain 1, each in a command
/// buffer of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Order {
    /// Neither waits for the other.
    Free,
    /// Every layer waits for the other chain's layer before it.
    Serial,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pass {
    /// The first token alone.
    One,
    /// Both tokens; `other`: chain 1 reads the dense weights and experts of other layers.
    Two { other: bool, order: Order },
    /// The two-row verify trunk; `sums`: with the staging and the add of every TP sum, which one Mac leaves out.
    Merged { sums: bool },
}

/// Hands out one array per tensor, so that two models read the weights through the same Metal buffers. A second mapping of
/// the segment would count twice against the GPU's memory limit, and every pass would wait for its pages.
pub struct Shared<'a> {
    source: &'a dyn WeightSource,
    arrays: Mutex<HashMap<String, Array>>,
}

impl<'a> Shared<'a> {
    pub fn new(source: &'a dyn WeightSource) -> Self {
        Self {
            source,
            arrays: Mutex::default(),
        }
    }
}

impl WeightSource for Shared<'_> {
    fn get(&self, name: &str) -> Result<Array> {
        let mut arrays = self.arrays.lock().expect("no panic while held");
        if let Some(a) = arrays.get(name) {
            return Ok(a.clone());
        }
        let a = self.source.get(name)?;
        arrays.insert(name.to_owned(), a.clone());
        Ok(a)
    }
    fn layout_sha(&self) -> [u8; 32] {
        self.source.layout_sha()
    }
    fn names(&self) -> Option<Vec<String>> {
        self.source.names()
    }
    fn segment_bytes(&self) -> Option<u64> {
        self.source.segment_bytes()
    }
}

/// Names each layer's projections, gate and experts as those of the layer half the trunk away.
pub struct Shifted<'a> {
    pub source: &'a dyn WeightSource,
    pub layers: usize,
}

const DENSE: [&str; 8] = [
    "attn.wq_a.",
    "attn.wkv.",
    "attn.wq_b.",
    "attn.wo_a.",
    "attn.wo_b.",
    "ffn.gate.",
    "ffn.experts.",
    "ffn.shared_experts.",
];

impl Shifted<'_> {
    fn name(&self, name: &str) -> Option<String> {
        let (layer, rest) = name
            .strip_prefix("language_model.layers.")?
            .split_once('.')?;
        let layer: usize = layer.parse().ok()?;
        let to = (layer + self.layers / 2) % self.layers;
        DENSE
            .iter()
            .any(|d| rest.starts_with(d))
            .then(|| format!("language_model.layers.{to}.{rest}"))
    }
}

impl WeightSource for Shifted<'_> {
    fn get(&self, name: &str) -> Result<Array> {
        self.source.get(self.name(name).as_deref().unwrap_or(name))
    }
    fn layout_sha(&self) -> [u8; 32] {
        self.source.layout_sha()
    }
    fn names(&self) -> Option<Vec<String>> {
        self.source.names()
    }
    fn segment_bytes(&self) -> Option<u64> {
        self.source.segment_bytes()
    }
}

/// One Mac's collective whose sums stage this rank's rows and add a peer's of -0.0, as two linked Macs' do, without an
/// exchange.
struct Staged {
    identity: Identity,
    /// One per sum of a pass, in their order, with its rows and columns.
    units: RefCell<Vec<([usize; 2], UnitSum)>>,
    next: Cell<usize>,
}

impl Collective for Staged {
    fn rank(&self) -> usize {
        self.identity.rank()
    }
    fn size(&self) -> usize {
        self.identity.size()
    }
    fn sum_partial(&self, x: &Array) -> Result<Array> {
        let shape = x.shape();
        let [rows, cols] = shape[..] else {
            anyhow::bail!("a sum of {shape:?}");
        };
        let (rows, cols) = (rows as usize, cols as usize);
        let at = self.next.replace(self.next.get() + 1);
        let mut units = self.units.borrow_mut();
        if at == units.len() {
            let peer = vec![half::bf16::NEG_ZERO; rows * cols];
            units.push(([rows, cols], pack_peer(&peer, rows, cols, 2)));
        }
        let (shape, unit) = &units[at];
        ensure!(*shape == [rows, cols], "sum {at} was of {shape:?}");
        unit.sum(x)
    }
    fn all_sum(&self, x: &Array) -> Result<Array> {
        self.identity.all_sum(x)
    }
    fn all_gather(&self, x: &Array) -> Result<Array> {
        self.identity.all_gather(x)
    }
    fn window(&self) -> WindowCtx {
        self.identity.window()
    }
    fn check(&self) -> Result<()> {
        Ok(())
    }
    fn exchanges(&self) -> bool {
        false
    }
}

/// Plain decode's step, a layer at a time: `decode::hidden` without its own submissions.
struct Chain<'a> {
    model: &'a Model,
    comm: &'a dyn Collective,
    cache: Cache,
    state: decode::State,
    carry: Carry,
}

impl<'a> Chain<'a> {
    fn start(
        model: &'a Model,
        comm: &'a dyn Collective,
        token: u32,
        mut cache: Cache,
    ) -> Result<Self> {
        let pos = u32::try_from(decode::position(&cache)?)?;
        let state = embed(model, &Array::from_slice(&[token], &[1]), pos, &mut cache)?;
        Ok(Self {
            model,
            comm,
            cache,
            state,
            carry: Carry::default(),
        })
    }

    /// Let the next layer start only behind `dep`.
    fn wait(&mut self, dep: &Array) -> Result<()> {
        self.state.h = copy_stub(&[dep], std::slice::from_ref(&self.state.h))?.remove(0);
        Ok(())
    }

    /// Layer `l`, not submitted: what decides that it ran.
    fn layer(&mut self, l: usize) -> Result<Vec<Array>> {
        let (m, st) = (self.model, &mut self.state);
        if m.cfg.engram_layers().contains(&l) {
            st.h = m.engram.run(l, &st.h, &st.engram, self.comm)?;
        }
        let c = &mut self.cache.layers[l];
        attn_block(m, l, st, c, self.comm, &mut self.carry)?;
        ffn_block(m, l, st, c, self.comm, &mut self.carry)?;
        c.offset = st.pos as i32 + 1;
        Ok(vec![st.h.clone(), st.pre.clone()])
    }

    fn hidden(&self) -> Result<Array> {
        let m = self.model;
        head::final_norm(&self.state.h, &self.state.pre, &m.norm, m.cfg.norm_eps())
    }
}

/// The model, the two tokens and the cache before them.
pub struct Lagged<'a> {
    model: &'a Model,
    other: Option<&'a Model>,
    ids: [u32; 2],
    cache: Cache,
    identity: Identity,
    staged: Staged,
    /// The hidden state and the cache that plain decode gives each token, and the verify trunk both.
    expected: [Vec<Vec<u8>>; 3],
}

fn bits(hidden: &Array, cache: &Cache) -> Result<Vec<Vec<u8>>> {
    let mut out = vec![graph::read_bytes(hidden)?];
    for l in &cache.layers {
        for a in l.slots() {
            out.push(graph::read_bytes(&a)?);
        }
    }
    Ok(out)
}

impl<'a> Lagged<'a> {
    /// Prefills `prompt` on this rank's weights alone, so the activations and the routes are not the served ones. Its last
    /// two tokens are the two chains', both at the position behind the others.
    pub fn new(model: &'a Model, other: Option<&'a Model>, prompt: &[u32]) -> Result<Self> {
        let (prefix, ids) = prompt.split_last_chunk::<2>().context("a longer prompt")?;
        let collective = || Identity::new(model.rank, model.size);
        let (identity, mut cache) = (collective(), model.new_cache());
        model.prefill(prefix, &mut cache, &identity)?;
        let slots = cache.layers.iter().flat_map(|l| l.slots());
        eval(&slots.collect::<Vec<_>>().iter().collect::<Vec<_>>())?;
        let mut lagged = Self {
            model,
            other,
            ids: *ids,
            cache,
            identity,
            staged: Staged {
                identity: collective(),
                units: RefCell::default(),
                next: Cell::new(0),
            },
            expected: Default::default(),
        };
        for (i, &token) in ids.iter().enumerate() {
            let mut cache = fork_cache(&lagged.cache, true)?;
            let token = Array::from_slice(&[token], &[1]);
            let (x, _) = decode::hidden(model, &token, &mut cache, &lagged.identity, false)?;
            lagged.expected[i] = bits(&x, &cache)?;
        }
        let (x, cache) = lagged.merged(false)?;
        lagged.expected[2] = bits(&x, &cache)?;
        Ok(lagged)
    }

    fn merged(&self, sums: bool) -> Result<(Array, Cache)> {
        let mut cache = fork_cache(&self.cache, true)?;
        let x = self.trunk(sums, &mut cache)?;
        Ok((x, cache))
    }

    fn trunk(&self, sums: bool, cache: &mut Cache) -> Result<Array> {
        let comm: &dyn Collective = if sums { &self.staged } else { &self.identity };
        self.staged.next.set(0);
        let ids = Array::from_slice(&self.ids, &[2]);
        Ok(self
            .model
            .hidden(&ids, cache, comm, Kernels::Rows.tile_rows())?
            .0)
    }

    /// The chains of a pass, built and not submitted, and what to submit one after the other.
    fn chains(
        &self,
        other: bool,
        order: Option<Order>,
    ) -> Result<(Vec<Chain<'_>>, Vec<Vec<Array>>)> {
        let second = if other {
            self.other.context("no other weights")?
        } else {
            self.model
        };
        let start =
            |m, token| Chain::start(m, &self.identity, token, fork_cache(&self.cache, true)?);
        let mut a = start(self.model, self.ids[0])?;
        let mut b = order.map(|_| start(second, self.ids[1])).transpose()?;
        let mut submit = Vec::new();
        for l in 0..self.model.cfg.n_layers() {
            if let (Some(b), Some(Order::Serial), true) = (&b, order, l > 0) {
                a.wait(&b.state.h)?;
            }
            submit.push(a.layer(l)?);
            if let Some(b) = &mut b {
                if order == Some(Order::Serial) {
                    b.wait(&a.state.h)?;
                }
                submit.push(b.layer(l)?);
            }
        }
        Ok(([Some(a), b].into_iter().flatten().collect(), submit))
    }

    /// One pass right after `lead`. The chains are built before it, so their wall time holds the submissions only; the
    /// trunk builds and submits a layer at a time. `check`: compare the bytes with each token's own pass and the plain
    /// two-row one.
    pub fn run(
        &self,
        pass: Pass,
        check: bool,
        lead: &dyn Fn() -> Result<()>,
    ) -> Result<Measurement> {
        let (wall_us, build_us, results) = match pass {
            Pass::Merged { sums } => {
                let mut cache = fork_cache(&self.cache, true)?;
                lead()?;
                let start = Instant::now();
                let x = self.trunk(sums, &mut cache)?;
                let build = start.elapsed().as_secs_f64() * 1e6;
                eval(&[&x])?;
                (start.elapsed(), build, vec![(2, x, cache)])
            }
            Pass::One | Pass::Two { .. } => {
                let (other, order) = match pass {
                    Pass::Two { other, order } => (other, Some(order)),
                    _ => (false, None),
                };
                let (chains, submit) = self.chains(other, order)?;
                let ends = chains
                    .iter()
                    .map(Chain::hidden)
                    .collect::<Result<Vec<_>>>()?;
                lead()?;
                let start = Instant::now();
                for part in &submit {
                    async_eval(&part.iter().collect::<Vec<_>>())?;
                }
                eval(&ends.iter().collect::<Vec<_>>())?;
                let wall = start.elapsed();
                let of = chains.into_iter().zip(ends).enumerate();
                let results = of
                    .filter(|(i, _)| *i == 0 || !other)
                    .map(|(i, (c, x))| (i, x, c.cache));
                (wall, 0.0, results.collect())
            }
        };
        leo_mlx::synchronize()?;
        if check {
            for (i, x, cache) in &results {
                let got = bits(x, cache)?;
                let differs = got.iter().zip(&self.expected[*i]).position(|(a, b)| a != b);
                ensure!(
                    differs.is_none() && got.len() == self.expected[*i].len(),
                    "{pass:?}: result {i} differs in array {differs:?}"
                );
            }
        }
        Ok(Measurement {
            wall_us: wall_us.as_secs_f64() * 1e6,
            build_us,
            digest_ok: true,
            occurrences: 1,
        })
    }

    /// Distinct experts that a layer of the pass reads, of the two tokens' choices, averaged over the layers.
    pub fn distinct_experts(&self, pass: Pass) -> Result<f64> {
        take_routes();
        set_route_trace(true);
        let ran = self.run(pass, false, &|| Ok(()));
        set_route_trace(false);
        let routes = take_routes();
        ran?;
        let mut layers = HashMap::<usize, HashSet<i32>>::new();
        for r in &routes {
            layers
                .entry(r.layer)
                .or_default()
                .extend(r.idx.to_vec::<i32>()?);
        }
        ensure!(!layers.is_empty(), "no routes recorded");
        Ok(layers.values().map(HashSet::len).sum::<usize>() as f64 / layers.len() as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_models::plain;

    #[test]
    fn chains_keep_plain_decodes_bits() {
        let _gpu = leo_mlx::test::gpu_lock();
        let m = plain();
        // A full window, and an odd position as in the served cycle.
        let prompt = (0..133).map(|i| 100 + 37 * i).collect::<Vec<u32>>();
        let lagged = Lagged::new(&m, Some(&m), &prompt).unwrap();
        assert_ne!(lagged.expected[0], lagged.expected[1]);
        let two = |order| Pass::Two {
            other: false,
            order,
        };
        for pass in [
            Pass::One,
            two(Order::Free),
            two(Order::Serial),
            Pass::Two {
                other: true,
                order: Order::Free,
            },
            Pass::Merged { sums: false },
            Pass::Merged { sums: true },
        ] {
            assert!(lagged.run(pass, true, &|| Ok(())).unwrap().wall_us > 0.0);
        }
        // One per TP sum of the pass: two a layer and one per Engram layer.
        assert_eq!(lagged.staged.next.get(), 2 * m.cfg.n_layers() + 2);
        // The two-row pass has its second token behind the first, the chains have both at one position: other routes.
        let top = m.cfg.text_config.num_experts_per_tok as f64;
        for pass in [two(Order::Free), Pass::Merged { sums: false }] {
            let distinct = lagged.distinct_experts(pass).unwrap();
            assert!(
                (top..=2.0 * top).contains(&distinct),
                "{pass:?}: {distinct}"
            );
        }
        assert_eq!(lagged.distinct_experts(Pass::One).unwrap(), top);
    }

    #[test]
    fn shared_arrays_and_shifted_names() {
        struct Names(Mutex<Vec<String>>);
        impl WeightSource for Names {
            fn get(&self, name: &str) -> Result<Array> {
                self.0.lock().unwrap().push(name.into());
                Ok(Array::from_slice(&[0u32], &[1]))
            }
            fn layout_sha(&self) -> [u8; 32] {
                [0; 32]
            }
        }
        let names = Names(Mutex::default());
        let shifted = Shifted {
            source: &names,
            layers: 40,
        };
        for (from, to) in [
            ("layers.3.attn.wo_b.scales", "layers.23.attn.wo_b.scales"),
            (
                "layers.30.ffn.experts.w2.weight",
                "layers.10.ffn.experts.w2.weight",
            ),
            (
                "layers.3.attn.compressor.wkv.weight",
                "layers.3.attn.compressor.wkv.weight",
            ),
            ("layers.3.attn.q_norm.weight", "layers.3.attn.q_norm.weight"),
            ("embed.weight", "embed.weight"),
        ] {
            shifted.get(&format!("language_model.{from}")).unwrap();
            let got = names.0.lock().unwrap().pop().unwrap();
            assert_eq!(got, format!("language_model.{to}"));
        }
        let shared = Shared::new(&names);
        let [a, b] = [0, 1].map(|_| shared.get("x").unwrap());
        assert_eq!(graph::id(&a), graph::id(&b));
        assert_eq!(names.0.lock().unwrap().len(), 1);
    }
}
