//! The launches of a prefill chunk's own kernels, for the boundary ladder.

use std::cell::RefCell;
use std::rc::Rc;

use anyhow::Result;
use leo_mlx::moe_nax::Plan;
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, ops, tap};

use super::{bytes, mxfp};
use crate::Config;
use crate::kernels::prefill_attn::attn::{HEAD_DIM, POOLED_WIDTH, Pack, WINDOW_WIDTH};
use crate::kernels::prefill_attn::turn::Update;
use crate::prefill::{PrefillAttn, PrefillFfn};

/// How production launches a kernel at one row count.
#[derive(Clone, Debug)]
pub(super) struct Launch {
    pub kernel: String,
    pub rows: usize,
    pub grid: [u32; 3],
    pub threadgroup: [u32; 3],
    /// Bytes of everything it binds.
    pub read_bytes: usize,
}

struct Recorder {
    rows: usize,
    seen: Rc<RefCell<Vec<Launch>>>,
}

impl tap::Tap for Recorder {
    fn kernel(
        &mut self,
        kernel: &MetalKernel,
        c: &KernelCall<'_>,
        build: &mut tap::Build<'_>,
    ) -> Result<Vec<Array>> {
        let out = build(c)?;
        self.seen.borrow_mut().push(Launch {
            kernel: kernel.name().into(),
            rows: self.rows,
            grid: c.grid,
            threadgroup: c.threadgroup,
            read_bytes: c.inputs.iter().map(|a| bytes(a)).sum(),
        });
        Ok(out)
    }
}

/// Compressed rows the attention sees here (its grid does not depend on them).
const POOLED: i32 = 8192;

/// The custom kernels of an ordinary layer at each of `rows`, and those that start an Engram layer's attention:
/// production's calls on lazy zeros under a kernel tap, never evaluated. A kernel launched twice alike is listed once.
/// MLX's own primitives are not in it.
pub(super) fn launches(cfg: &Config, rows: &[usize]) -> Result<Vec<Launch>> {
    let size = cfg.omlx_deepseek_v41.tensor_shard.size;
    let a = PrefillAttn::new(cfg)?;
    let f = PrefillFfn::new(crate::decode::ffn_dims(cfg, size)?)?;
    let d = &f.dims;
    let (dim, inter, k, experts) = (d.dim, d.inter, d.topk, d.n_experts);
    let heads = cfg.heads_local(size) as i32;
    let bf16 = |shape: &[i32]| ops::zeros(shape, Dtype::BF16);
    let f32 = |shape: &[i32]| ops::zeros(shape, Dtype::F32);
    let matrix = |n: i32, k: i32| -> Result<[Array; 2]> {
        Ok([
            ops::zeros(&[experts, n, k / 8], Dtype::U32)?,
            ops::zeros(&[experts, n, k / 32], Dtype::U8)?,
        ])
    };
    let (up, down) = (matrix(inter, dim)?, matrix(dim, inter)?);
    let seen = Rc::new(RefCell::new(Vec::new()));
    for &rows in rows {
        let _tap = tap::arm(Recorder {
            rows,
            seen: seen.clone(),
        })?;
        let (l, n) = (rows as i32, rows as i32 * k);
        let (x, h) = (bf16(&[1, l, dim])?, bf16(&[1, l, 4, dim])?);
        let (post, comb) = (f32(&[1, l, 4])?, f32(&[1, l, 4, 4])?);
        let (fn_, norm, eps) = (f32(&[24, 4 * dim])?, bf16(&[dim])?, a.hcd.norm_eps);
        let update = Update {
            sum: &x,
            h: &h,
            post: &post,
            comb: &comb,
        };
        let turn = a.turn.project(update, &post, &fn_, eps)?;
        a.turn.norm(&turn.mix, &norm, eps, true)?;
        a.hc.projection(&h, &fn_, eps)?;
        a.hc.sinkhorn(&comb, a.hcd.hc_eps, a.hcd.sinkhorn_iters)?;
        a.hc.hc_pre_norm(&h, &post, &norm, eps)?;
        a.hc.hc_post(&x, &h, &post, &comb)?;
        a.round.call(&x)?;
        let t = &cfg.text_config;
        for d in [t.q_lora_rank as i32, HEAD_DIM] {
            a.norm
                .call(&bf16(&[1, l, d])?, &bf16(&[d])?, cfg.norm_eps())?;
        }
        let groups = cfg.o_groups_local(size) as i32;
        a.round
            .group_major(&bf16(&[1, groups, l, t.o_lora_rank as i32])?)?;
        let table = f32(&[l, cfg.rope_head_dim() as i32 / 2])?;
        let q = bf16(&[1, l, heads, HEAD_DIM])?;
        let kv = bf16(&[1, l, HEAD_DIM])?;
        a.ak.rope(&kv, &table, &table, false, false)?;
        a.ak.pack(&kv, Pack::Window)?;
        a.ak.nax_attention(
            &q,
            &table,
            &table,
            &ops::zeros(&[1, l + 128, WINDOW_WIDTH], Dtype::U8)?,
            &ops::zeros(&[1, POOLED, POOLED_WIDTH], Dtype::U8)?,
            &mut None,
            &ops::zeros(&[1, l, 512], Dtype::I32)?,
            &f32(&[heads])?,
            1.0,
            POOLED,
            1,
            128,
        )?;
        let ids = ops::zeros(&[n], Dtype::U32)?;
        let plan = Plan::pick(n, experts, dim, 2 * inter);
        let routing = f.nax.routing(&ids, experts, plan)?;
        let tokens = bf16(&[l, 1, dim])?;
        f.nax
            .gate_up(&routing, &tokens, &ids, &mxfp(&up, 4), &mxfp(&up, 4))?;
        let y = bf16(&[n, 1, inter])?;
        f.kernels.swiglu(&y, &y, Some(&f32(&[n])?), &f.limit)?;
        f.nax.down(&routing, &y, &mxfp(&down, 4))?;
        f.kernels
            .unpermute_reduce(&bf16(&[n, 1, dim])?, &ids, &x, k)?;
    }
    let mut all = seen.take();
    all.dedup_by(|a, b| (&a.kernel, a.rows, a.grid) == (&b.kernel, b.rows, b.grid));
    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launches_are_productions() -> Result<()> {
        let _g = leo_mlx::test::gpu_lock();
        let cfg = Config::from_dir(&leo_paths::reduced_model())?;
        let all = launches(&cfg, &[4096, 128])?;
        let grid = |kernel: &str, rows| {
            let v: Vec<_> = all
                .iter()
                .filter(|l| l.kernel == kernel && l.rows == rows)
                .collect();
            assert_eq!(v.len(), 1, "{kernel}: {v:?}");
            (v[0].grid, v[0].threadgroup)
        };
        assert_eq!(
            grid("deepseek_v41_hc_post", 128),
            ([128 * 5120, 1, 1], [256, 1, 1])
        );
        assert_eq!(
            grid("leo_prefill_attention", 4096),
            ([4096 * 256, 1, 1], [256, 1, 1])
        );
        // 768 routes over 16 experts: 12 + 16 tiles of 64 rows at most, in one group of 32 per column of 64 of the
        // 2,304 outputs.
        assert_eq!(
            grid("leo_moe_nax_mxfp4_gate_up", 128),
            ([1024, 36 * 2, 2], [32, 2, 2])
        );
        assert_eq!(
            grid("leo_prefill_turn_project", 128),
            ([128 / 8 * 128, 1, 1], [128, 1, 1])
        );
        assert_eq!(all.len(), 2 * 19);
        Ok(())
    }
}
