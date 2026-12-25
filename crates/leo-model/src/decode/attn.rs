//! Decode attention stage: oMLX's `decode_attention` / `attention_core` for one token, split into a
//! front (attn_mid, wqb_rope, window KV append) and a back (split attention, woa, the wo_b producer), so the
//! compressor and indexer (`compress_index(xn, qr, ..) -> (pooled, ci)`) run between them. The attn_in front of
//! attn_mid and the FFN's consumer of the producer's message are hc.rs's.

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, ops};

use super::rope::Rope;
use crate::kernels::attn::AttnKernels;
use leo_tp::WindowCtx;

/// One layer's attention weights as the kernels read them (this rank's shard). Field names follow load.rs
/// (`wq_b`/`wo_a_mx` are its `Proj { weight, scales }`); the glue takes them from load.rs's struct.
pub(crate) struct AttnWeights {
    /// bf16 [q_lora]
    pub q_norm: Array,
    /// bf16 [head_dim]
    pub kv_norm: Array,
    /// MXFP8 wq_b rows of this rank's heads: u32 [heads·head_dim, q_lora/4], e8m0 scales u8 [.., q_lora/32].
    pub wq_b: Array,
    pub wq_b_scales: Array,
    /// f32 [heads]
    pub attn_sink: Array,
    /// wo_a as MXFP8 (the loader's lossless derived copy, `DF._woa_mxfp8`): u32 [o_groups·o_lora, K/4], scales
    /// u8 [.., K/32], K = heads·head_dim/o_groups.
    pub wo_a_mx: Array,
    pub wo_a_mx_scales: Array,
    /// MXFP8 wo_b: u32 [dim, o_groups·o_lora/4], e8m0 scales u8 [dim, o_groups·o_lora/32].
    pub wo_b: Array,
    pub wo_b_scales: Array,
}

/// The window KV update of one step (`attention_core`'s first lines).
pub(crate) struct WindowAppend {
    /// The rows attention reads: up to `window` old rows and the new one, u8 [1, old_len + 1, row].
    pub kv: Array,
    /// The cache's new slot 1: the last `window` rows of `kv`.
    pub slot: Array,
    /// i32 [window]: the window indices into `kv` (`DF._window_idx`).
    pub wi: Array,
}

/// `DF._window_idx`: old_len − window + 1 + i for i < window, −1 where negative. The last index is the new row.
pub(crate) fn window_idx(window: usize, old_len: usize) -> Vec<i32> {
    (0..window)
        .map(|i| {
            let idx = old_len as i64 - window as i64 + 1 + i as i64;
            if idx >= 0 { idx as i32 } else { -1 }
        })
        .collect()
}

/// Appends the new packed row (u8, `row` bytes) to the cached window `old` (u8 [1, rows, row], or None) at
/// position `start`: old_len = min(start, window, rows); attention reads all old_len + 1 rows (window + 1 once the
/// window is full), the cache keeps the last `window`.
pub(crate) fn window_append(
    old: Option<&Array>,
    packed: &Array,
    start: usize,
    window: usize,
) -> Result<WindowAppend> {
    ensure!(window > 0, "window size 0");
    let row = packed.shape().iter().product::<i32>();
    ensure!(
        packed.dtype() == Dtype::U8,
        "packed row is {:?}",
        packed.dtype()
    );
    let new = ops::reshape(packed, &[1, 1, row])?;
    let held = match old {
        Some(o) => {
            let s = o.shape();
            ensure!(
                s.len() == 3 && s[0] == 1 && s[2] == row && o.dtype() == Dtype::U8,
                "window slot is {s:?} {:?}, expected [1, n, {row}] u8",
                o.dtype()
            );
            s[1] as usize
        }
        None => 0,
    };
    let old_len = start.min(window).min(held);
    let kv = match old {
        Some(o) if old_len > 0 => {
            let kept = ops::slice(o, &[0, 0, 0], &[1, old_len as i32, row], &[1, 1, 1])?;
            ops::concatenate(&[&kept, &new], 1)?
        }
        _ => new,
    };
    let n = old_len + 1;
    let slot = if n > window {
        ops::slice(
            &kv,
            &[0, (n - window) as i32, 0],
            &[1, n as i32, row],
            &[1, 1, 1],
        )?
    } else {
        kv.clone()
    };
    let wi = Array::from_slice(&window_idx(window, old_len), &[window as i32]);
    Ok(WindowAppend { kv, slot, wi })
}

/// What the front hands to compress_index and to the back.
pub(crate) struct Front {
    /// bf16 [q_lora]: q_norm(qa), the indexer's query input.
    pub qr: Array,
    /// bf16 [heads·head_dim], RoPE'd.
    pub q: Array,
    pub window: WindowAppend,
    /// f32 [rope_dim/2] at this step's position (the layer's RoPE variant).
    pub cos: Array,
    pub sin: Array,
}

/// attn_mid + wqb_rope + window append. qa bf16 [q_lora] and kv_in bf16 [head_dim] are attn_in's outputs (hc.rs);
/// `rope` is the layer's variant (plain, or compressed for ratio > 0); `slot` is the cache's window (slot 1).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attn_front(
    k: &AttnKernels,
    w: &AttnWeights,
    rope: &Rope,
    qa: &Array,
    kv_in: &Array,
    start: usize,
    slot: Option<&Array>,
    window: usize,
) -> Result<Front> {
    let (cos, sin) = rope.cos_sin(start);
    let (qr, qrq, packed) = k.attn_mid(qa, kv_in, &w.q_norm, &w.kv_norm, &cos, &sin)?;
    let q = k.wqb_rope(&qrq, &w.wq_b, &w.wq_b_scales, &cos, &sin)?;
    let window = window_append(slot, &packed, start, window)?;
    Ok(Front {
        qr,
        q,
        window,
        cos,
        sin,
    })
}

/// Split attention over the window (+ compress_index's pooled rows u8 [1, nc, pooled_row] and indices ci i32, for
/// compressed layers), woa, and the wo_b producer on `window` (the window the FFN's consumer shares; one per
/// layer, `comm.window()`). Returns a_own bf16 [dim], this rank's partial of the attention output, which the
/// consumer names as its producer.
pub(crate) fn attn_back(
    k: &AttnKernels,
    w: &AttnWeights,
    f: &Front,
    pooled: Option<&Array>,
    ci: Option<&Array>,
    window: &WindowCtx,
) -> Result<Array> {
    let oq = k.split_attention(
        &f.q,
        &f.window.kv,
        pooled,
        &f.window.wi,
        ci,
        &w.attn_sink,
        &f.cos,
        &f.sin,
    )?;
    let yq = k.woa(&oq, &w.wo_a_mx, &w.wo_a_mx_scales)?;
    k.produce_attn(window, &yq, &w.wo_b, &w.wo_b_scales)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_idx_cases() {
        assert_eq!(window_idx(4, 0), [-1, -1, -1, 0]);
        assert_eq!(window_idx(4, 2), [-1, 0, 1, 2]);
        assert_eq!(window_idx(4, 4), [1, 2, 3, 4]);
        let w = window_idx(128, 6);
        assert_eq!(&w[..121], &[-1; 121][..]);
        assert_eq!(&w[121..], &[0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(window_idx(128, 128), (1..=128).collect::<Vec<i32>>());
    }

    /// Rows of `n` bytes with row r filled with `tag + r`.
    fn rows(tag: u8, count: usize, n: usize) -> (Vec<u8>, Array) {
        let v: Vec<u8> = (0..count)
            .flat_map(|r| std::iter::repeat_n(tag.wrapping_add(r as u8), n))
            .collect();
        let a = Array::from_slice(&v, &[1, count as i32, n as i32]);
        (v, a)
    }

    fn bytes(a: &Array) -> Vec<u8> {
        a.to_vec::<u8>().unwrap()
    }

    const N: usize = 4;

    fn check(
        old_rows: usize,
        start: usize,
        window: usize,
        kv_rows: std::ops::Range<usize>,
        slot_rows: std::ops::Range<usize>,
    ) {
        let (old_bytes, old) = rows(10, old_rows, N);
        let packed = Array::from_slice(&[200u8; N], &[N as i32]);
        let a = window_append((old_rows > 0).then_some(&old), &packed, start, window).unwrap();
        let expect = |r: std::ops::Range<usize>| -> Vec<u8> {
            let old_len = start.min(window).min(old_rows);
            let mut all = old_bytes[..old_len * N].to_vec();
            all.extend([200u8; N]);
            all[r.start * N..r.end * N].to_vec()
        };
        assert_eq!(a.kv.shape(), [1, kv_rows.len() as i32, N as i32]);
        assert_eq!(bytes(&a.kv), expect(kv_rows.clone()), "kv");
        assert_eq!(a.slot.shape(), [1, slot_rows.len() as i32, N as i32]);
        assert_eq!(bytes(&a.slot), expect(slot_rows), "slot");
        let old_len = start.min(window).min(old_rows);
        assert_eq!(a.wi.to_vec::<i32>().unwrap(), window_idx(window, old_len));
        assert_eq!(a.wi.dtype(), Dtype::I32);
    }

    #[test]
    fn window_append_cases() {
        let _g = leo_mlx::test::gpu_lock();
        // start 0: no old rows.
        check(0, 0, 8, 0..1, 0..1);
        // start < window: the old rows past `start` (a reused slot) are not read.
        check(5, 3, 8, 0..4, 0..4);
        // start = window: all old rows, slot = kv[1..] once kv holds window + 1.
        check(8, 8, 8, 0..9, 1..9);
        // start > window: kv has window + 1 rows (129 for 128), the slot the last window.
        check(128, 1100, 128, 0..129, 1..129);
        // A short slot (fewer rows held than start): old_len is the rows held.
        check(3, 6, 8, 0..4, 0..4);
    }

    fn raw(a: &Array) -> Vec<u32> {
        match a.dtype() {
            Dtype::BF16 => a
                .to_vec::<half::bf16>()
                .unwrap()
                .iter()
                .map(|x| u32::from(x.to_bits()))
                .collect(),
            Dtype::F32 => a
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect(),
            Dtype::I32 => a
                .to_vec::<i32>()
                .unwrap()
                .iter()
                .map(|&x| x as u32)
                .collect(),
            Dtype::U8 => bytes(a).into_iter().map(u32::from).collect(),
            dt => panic!("raw of {dt:?}"),
        }
    }

    /// The whole front/back chain of a compressed layer past the window wrap (position 1100: 129 window rows,
    /// 512 of 600 compressed rows, nb 10), and of a plain layer, gives the same bits on every run and with a
    /// newly built kernel set.
    #[test]
    fn front_back_deterministic() {
        use super::super::rope::RopeParams;
        use crate::kernels::attn::tests::*;
        use leo_tp::{Collective, Identity};
        let _g = leo_mlx::test::gpu_lock();
        let d = REDUCED_TP2;
        let mut rng = Rng(0x5eed_0010);
        let rope = Rope::new(RopeParams {
            dim: d.rope_dim,
            base: 160000.0,
            original_seq_len: 65536,
            factor: 16.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        });
        let near_one = |rng: &mut Rng, n: usize| -> Vec<f32> {
            (0..n).map(|_| 1.0 + rng.uniform() * 0.5).collect()
        };
        let wq_b = Mx::random(&mut rng, d.heads * d.head_dim, d.q_lora);
        let wo_a = Mx::random(&mut rng, d.o_groups * d.o_lora, d.woa_k());
        let wo_b = Mx::random(&mut rng, d.dim, d.wo_b_k());
        let w = AttnWeights {
            q_norm: bf16_array(&near_one(&mut rng, d.q_lora), &[d.q_lora as i32]),
            kv_norm: bf16_array(&near_one(&mut rng, d.head_dim), &[d.head_dim as i32]),
            wq_b: wq_b.w,
            wq_b_scales: wq_b.sc,
            attn_sink: Array::from_slice(&rng.uniforms(d.heads, 2.0), &[d.heads as i32]),
            wo_a_mx: wo_a.w,
            wo_a_mx_scales: wo_a.sc,
            wo_b: wo_b.w,
            wo_b_scales: wo_b.sc,
        };
        let qa = bf16_array(&rng.uniforms(d.q_lora, 3.0), &[d.q_lora as i32]);
        let kv_in = bf16_array(&rng.uniforms(d.head_dim, 3.0), &[d.head_dim as i32]);
        let (wb, _) = window_rows(&mut rng, &d, 128);
        let slot = Array::from_slice(&wb, &[1, 128, d.window_row() as i32]);
        let (pb, _) = pooled_rows(&mut rng, &d, 600);
        let pooled = Array::from_slice(&pb, &[1, 600, d.pooled_row() as i32]);
        let ci: Vec<i32> = (0..512).map(|_| rng.below(600) as i32).collect();
        let ci = Array::from_slice(&ci, &[1, 1, 512]);
        let run = |k: &AttnKernels| -> Vec<Vec<u32>> {
            let f = attn_front(k, &w, &rope, &qa, &kv_in, 1100, Some(&slot), 128).unwrap();
            assert_eq!(f.window.kv.shape(), [1, 129, d.window_row() as i32]);
            assert_eq!(f.window.slot.shape(), [1, 128, d.window_row() as i32]);
            // a fresh loopback window per producer call, as the driver takes one per layer
            let comm = Identity::new(0, 2);
            let compressed =
                attn_back(k, &w, &f, Some(&pooled), Some(&ci), &comm.window()).unwrap();
            let plain = attn_back(k, &w, &f, None, None, &comm.window()).unwrap();
            assert_eq!(compressed.shape(), [d.dim as i32]);
            assert_eq!(compressed.dtype(), Dtype::BF16);
            [
                &f.qr,
                &f.q,
                &f.window.kv,
                &f.window.slot,
                &f.window.wi,
                &compressed,
                &plain,
            ]
            .iter()
            .map(|a| raw(a))
            .collect()
        };
        let k = AttnKernels::new(d, REDUCED_NORM_EPS).unwrap();
        let first = run(&k);
        assert!(
            first[5].iter().any(|&x| x != 0) && first[5] != first[6],
            "degenerate outputs"
        );
        assert_eq!(first, run(&k), "second run");
        let fresh = AttnKernels::new(d, REDUCED_NORM_EPS).unwrap();
        assert_eq!(first, run(&fresh), "new kernel set");
    }

    // ---- layer-0 window KV against the reduced-model references (tests/refs.lock) ----

    /// Layer 0's new window row depends only on the token and its position (h = the embedding row × hc, pre =
    /// one-hot, the plain RoPE; no Engram before layer 0's attention), so hc.rs's attn_mix (mix_partial + attn_in)
    /// and attn_front's attn_mid + window append, teacher-forced with each sequence's decode inputs from its
    /// post-prefill layer-0 window (slot 1), must give slot 1 byte for byte after steps 1, 8 and 130 (s1: a
    /// 15-row window that fills and passes the 128-row wrap; s2, s3: full windows at positions 159.. and
    /// 1099..). The references are the reference runtime's unfused reference decode on rank 1's shard with identity
    /// sums.
    #[test]
    fn layer0_window_matches_refs() {
        use super::super::hc::{AttnInWeights, HcKernels, attn_mix};
        use super::super::rope::RopeParams;
        use crate::fixtures::{bundle, json};
        use crate::kernels::attn::AttnDims;
        use crate::kernels::hc::HcDims;
        use leo_mlx::safetensors;
        let _g = leo_mlx::test::gpu_lock();
        let refs = bundle("refs");
        let model = leo_paths::reduced_model();
        let cfg = json(&model.join("config.json"));
        let cfg = cfg.get("text_config").unwrap_or(&cfg);
        let num = |k: &str| cfg[k].as_f64().unwrap_or_else(|| panic!("config {k}"));
        let size = |k: &str| num(k) as usize;
        let tp = 2; // the recorded shard: rank 1 of 2
        assert_eq!(
            cfg["compress_ratios"][0], 0,
            "layer 0 is a plain (window-only) layer"
        );
        let window = size("sliding_window");
        let dims = AttnDims {
            q_lora: size("q_lora_rank"),
            head_dim: size("head_dim"),
            rope_dim: size("qk_rope_head_dim"),
            heads: size("num_attention_heads") / tp,
            o_lora: size("o_lora_rank"),
            o_groups: size("o_groups") / tp,
            dim: size("hidden_size"),
        };
        let hc = size("hc_mult");
        let hk = HcKernels::new(HcDims {
            hc,
            dim: dims.dim,
            sinkhorn_iters: size("hc_sinkhorn_iters"),
            norm_eps: num("rms_norm_eps") as f32,
            hc_eps: num("hc_eps") as f32,
        })
        .unwrap();
        let ak = AttnKernels::new(dims, num("rms_norm_eps")).unwrap();
        let rs = &cfg["rope_scaling"];
        let rope = Rope::new(RopeParams {
            dim: dims.rope_dim,
            base: num("rope_theta"),
            original_seq_len: 0, // plain layers: no YaRN
            factor: rs["factor"].as_f64().unwrap() as f32,
            beta_fast: rs["beta_fast"].as_f64().unwrap(),
            beta_slow: rs["beta_slow"].as_f64().unwrap(),
        });
        use leo_weights::WeightSource;
        let shards = crate::test_models::shards();
        let tensor = |name: &str| shards.get(&format!("language_model.{name}")).unwrap();
        let embed = tensor("embed.weight");
        let hc_attn_fn = tensor("layers.0.hc_attn_fn");
        let (attn_norm, hc_attn_scale, hc_attn_base) = (
            tensor("layers.0.attn_norm.weight"),
            tensor("layers.0.hc_attn_scale"),
            tensor("layers.0.hc_attn_base"),
        );
        let (wq_a, wq_a_scales, wkv, wkv_scales) = (
            tensor("layers.0.attn.wq_a.weight"),
            tensor("layers.0.attn.wq_a.scales"),
            tensor("layers.0.attn.wkv.weight"),
            tensor("layers.0.attn.wkv.scales"),
        );
        let aw = AttnInWeights {
            attn_norm: &attn_norm,
            hc_attn_scale: &hc_attn_scale,
            hc_attn_base: &hc_attn_base,
            wq_a: &wq_a,
            wq_a_scales: &wq_a_scales,
            wkv: &wkv,
            wkv_scales: &wkv_scales,
        };
        // attn_front reads q/kv norms and wq_b; the back half's weights are not used here
        let unused = Array::from_slice(&[0u32], &[1]);
        let w = AttnWeights {
            q_norm: tensor("layers.0.attn.q_norm.weight"),
            kv_norm: tensor("layers.0.attn.kv_norm.weight"),
            wq_b: tensor("layers.0.attn.wq_b.weight"),
            wq_b_scales: tensor("layers.0.attn.wq_b.scales"),
            attn_sink: tensor("layers.0.attn.attn_sink"),
            wo_a_mx: unused.clone(),
            wo_a_mx_scales: unused.clone(),
            wo_b: unused.clone(),
            wo_b_scales: unused,
        };
        let mut pre = vec![0.0f32; hc];
        pre[0] = 1.0;
        let pre = Array::from_slice(&pre, &[hc as i32]);
        let snapshot_slot = |rel: &str| -> Array {
            let snap = safetensors::load(&refs.file(rel)).unwrap();
            snap["0.1"].clone()
        };
        let mut checked = 0;
        for seq in ["s1", "s2", "s3"] {
            let tokens = json(&refs.file(&format!("{seq}/tokens.json")));
            let offset = |f: &str| tokens["snapshots"][f].as_u64().unwrap() as usize;
            let inputs: Vec<i32> = tokens["decode_input_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect();
            let start0 = offset("prefill.safetensors");
            let mut slot = snapshot_slot(&format!("{seq}/prefill.safetensors"));
            assert_eq!(
                slot.shape()[1] as usize,
                start0.min(window),
                "{seq}: prefill window rows"
            );
            for k in 1..=130usize {
                let row = ops::take(&embed, &Array::from_slice(&[inputs[k - 1]], &[1]), 0).unwrap();
                let h = ops::concatenate(&vec![&row; hc], 0).unwrap();
                let a = attn_mix(&hk, &h, &pre, &hc_attn_fn, &aw, false).unwrap();
                let start = start0 + k - 1;
                let f = attn_front(&ak, &w, &rope, &a.qa, &a.kv_in, start, Some(&slot), window)
                    .unwrap();
                slot = f.window.slot;
                leo_mlx::eval(&[&slot]).unwrap();
                if [1, 8, 130].contains(&k) {
                    let name = format!("step_{k:03}.safetensors");
                    assert_eq!(offset(&name), start + 1, "{seq}: {name} offset");
                    let want = snapshot_slot(&format!("{seq}/{name}"));
                    assert_eq!(slot.shape(), want.shape(), "{seq}: {name} slot 1 shape");
                    let (got, want) = (bytes(&slot), bytes(&want));
                    let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                    assert_eq!(
                        differ, 0,
                        "{seq}: {name}: {differ} bytes of layer 0's window differ"
                    );
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 9);
    }
}
