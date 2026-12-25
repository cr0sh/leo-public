//! The grouped MoE's `up` and `down` alone on replayed served routes, over synthetic weights: what limits them. Production's
//! kernels run once on the routes, so `plan`'s work items and the launches are the served ones; every arm of a stage then
//! chains over the same layers.

use std::{cell::RefCell, collections::BTreeMap, rc::Rc};

use anyhow::{Context, Result};
use leo_mlx::{Array, KernelCall, MetalKernel, eval, tap};

use super::{
    arms::Dispatch,
    controls::{Control, control, read_spans},
    controls_batch::{dispatch, reads},
    moe::{MoeProbe, Path, Routes},
    moe_subsets::{LINK, cases},
};
use crate::kernels::moe_grouped::{DOWN, PLAN, UP};

/// Threads per group and groups of the plain reads: the best of them bounds a read of the same bytes.
const LAUNCHES: [(u32, u32); 6] = [
    (128, 1024),
    (128, 4096),
    (256, 1024),
    (256, 4096),
    (512, 1024),
    (512, 4096),
];

/// One stage at the routes' row count.
pub struct Stage {
    /// `up` or `down`.
    pub name: &'static str,
    /// By name, a call per layer:
    /// - `kernel`: production's, ordered through a copy of a small input; `link` is that copy alone;
    /// - `loads`, `incache`, `hollow`, `roof`, `roof-once`: the controls of `controls_batch`;
    /// - `read-TxG`: `roof`'s bytes read by G groups of T threads.
    pub arms: Vec<(String, Vec<Control>)>,
    /// Per layer: distinct experts, and weight passes over them.
    pub distinct: Vec<usize>,
    pub passes: Vec<usize>,
    /// Weights and scales that one pass reads.
    pub pass_bytes: usize,
}

type Record = (Dispatch, Vec<Array>, Vec<Array>);

/// Keeps the grouped kernels' calls; a plan starts a layer.
struct Keep(Rc<RefCell<Vec<Record>>>);

impl tap::Tap for Keep {
    fn kernel(
        &mut self,
        k: &MetalKernel,
        c: &KernelCall<'_>,
        build: &mut tap::Build<'_>,
    ) -> Result<Vec<Array>> {
        let out = build(c)?;
        let mut all = self.0.borrow_mut();
        if [PLAN.name, UP.name, DOWN.name].contains(&k.name()) {
            let last = all.last().map_or(0, |r| r.0.layer);
            let layer = last + usize::from(k.name() == PLAN.name);
            let row = Dispatch {
                layer,
                ord: all.len(),
                ..dispatch(k, c)
            };
            all.push((
                row,
                c.inputs.iter().copied().cloned().collect(),
                out.clone(),
            ));
        }
        Ok(out)
    }
}

/// The stages by name.
pub const STAGES: [&str; 2] = ["up", "down"];

/// Stage `name` on sample 0 of `routes`. Every arm is validated on its first two layers.
pub fn stage(name: &'static str, probe: &MoeProbe<'_>, routes: &Routes) -> Result<Stage> {
    let kernel = if name == STAGES[0] {
        UP.name
    } else {
        DOWN.name
    };
    let prepared = probe.prepare(routes, 0x726f7574)?;
    let kept = Rc::<RefCell<Vec<Record>>>::default();
    let outs = {
        let _tap = tap::arm(Keep(kept.clone()))?;
        probe.build(&prepared, 0, Path::Grouped)?
    };
    eval(&outs.iter().collect::<Vec<_>>())?;
    let kept = kept.borrow();
    for r in kept.iter() {
        eval(&r.1.iter().chain(&r.2).collect::<Vec<_>>())?;
    }
    let census: Vec<_> = kept.iter().map(|r| r.0.clone()).collect();
    let captured = |i: usize| kept.get(i).map(|r| (&r.1[..], &r.2[..]));
    let mut all = cases(&census, captured, &BTreeMap::new())?;
    let mut take = |name: &str, key: &str| {
        let at = all.iter().position(|c| c.name == name && c.key == key);
        at.map(|i| all.remove(i))
            .with_context(|| format!("no {name} {key}"))
    };
    let own = take(&format!("moe-{name}"), &format!("n{}:all", routes.rows))?;
    let pass_bytes = own.chain[0].bytes() / own.passes[0];
    let calls = || kept.iter().filter(|r| r.0.kernel == kernel);
    let mut arms = vec![
        ("kernel".to_owned(), own.chain),
        ("link".into(), take(LINK, name)?.chain),
    ];
    for kind in ["loads", "incache", "hollow", "roof", "roof-once"] {
        let of =
            |r: &Record| control(kind, &r.0, &r.1, &r.2)?.with_context(|| format!("no {kind}"));
        arms.push((kind.into(), calls().map(of).collect::<Result<_>>()?));
    }
    for (threads, groups) in LAUNCHES {
        let of = |r: &Record| {
            let spans = reads(&r.0, &r.1, false)?.context("a grouped kernel's reads")?;
            Ok(Control::Read(read_spans(
                spans,
                [threads * groups, 1, 1],
                [threads, 1, 1],
            )?))
        };
        arms.push((
            format!("read-{threads}x{groups}"),
            calls().map(of).collect::<Result<_>>()?,
        ));
    }
    for (arm, chain) in &arms {
        for c in chain.iter().take(2) {
            c.validate().with_context(|| format!("{name} {arm}"))?;
        }
    }
    Ok(Stage {
        name,
        arms,
        distinct: own.distinct,
        passes: own.passes,
        pass_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Config;

    /// Every arm holds, has a call per layer and chains; the counts and bytes are those of the routes.
    fn arms_hold(name: &'static str, passes: [usize; 2], matrices: usize) -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let cfg = Config::from_dir(&leo_paths::reduced_model())?;
        let probe = MoeProbe::synthetic(&cfg, 2, 1, 7)?;
        let (topk, _) = probe.routing();
        // Three rows a layer: in layer 0 all on the same experts, in layer 1 the last on others.
        let ids = [0, 0, 0, 0, 0, 1]
            .into_iter()
            .flat_map(|set| set * topk..(set + 1) * topk);
        let ids: Vec<u8> = ids.flat_map(|e| (e as u16).to_le_bytes()).collect();
        let s = stage(name, &probe, &Routes::from_bytes(&ids, 3, 2, topk)?)?;
        assert_eq!(s.distinct, [topk, 2 * topk]);
        assert_eq!(s.passes, passes.map(|p| p * topk));
        assert_eq!(s.pass_bytes, matrices * probe.expert_bytes().0 as usize / 3);
        let arm = |name: &str| &s.arms.iter().find(|a| a.0 == name).unwrap().1;
        for (l, passes) in s.passes.iter().enumerate() {
            let (all, once) = (arm("roof")[l].bytes(), arm("roof-once")[l].bytes());
            assert_eq!(all, arm("read-256x1024")[l].bytes());
            assert_eq!(all - once, (passes - s.distinct[l]) * s.pass_bytes);
        }
        for (name, chain) in &s.arms {
            assert_eq!(chain.len(), 2, "{name}");
            eval(&[&chain[1].call(Some(&chain[0].call(None)?))?])?;
        }
        Ok(())
    }

    #[test]
    fn up_on_replayed_routes() -> Result<()> {
        arms_hold("up", [2, 2], 2)
    }

    #[test]
    fn down_on_replayed_routes() -> Result<()> {
        arms_hold("down", [1, 2], 1)
    }
}
