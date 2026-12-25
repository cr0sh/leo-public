//! Config parsing against the real tp2 `config.json` (no GPU).

use std::path::PathBuf;

use leo_model::config::{Config, QuantMode};

fn model_dir() -> PathBuf {
    leo_paths::model_meta()
}

fn real_json() -> String {
    let p = model_dir().join("config.json");
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

fn edited(f: impl FnOnce(&mut serde_json::Value)) -> String {
    let mut v: serde_json::Value = serde_json::from_str(&real_json()).unwrap();
    f(&mut v);
    v.to_string()
}

#[test]
fn real_config() {
    let c = Config::from_dir(&model_dir()).unwrap();
    assert_eq!(c.n_layers(), 40);
    assert_eq!(c.dim(), 5120);
    assert_eq!(c.vocab(), 129280);
    assert_eq!(c.window(), 128);
    assert_eq!(c.hc_mult(), 4);
    assert_eq!(c.head_dim(), 512);
    assert_eq!(c.index_head_dim(), 128);
    assert_eq!(c.norm_eps(), 1e-20f32);
    assert_eq!(c.text_config.compress_ratios.len(), 43);

    let ratios: Vec<usize> = (0..40).map(|l| c.ratio(l)).collect();
    for (l, r) in ratios.iter().enumerate() {
        let want = match l {
            2 | 8 | 14 => 2,
            20 => 1,
            _ => 0,
        };
        assert_eq!(*r, want, "ratio of layer {l}");
    }
    assert_eq!(c.compress_ratio(3), 2);
    assert_eq!(c.kv_source(5), Some(2));
    assert_eq!(c.kv_source(19), Some(14));
    assert_eq!(c.kv_source(39), Some(20));
    assert_eq!(c.kv_source(1), None);
    assert_eq!(c.index_source(30), Some(28));
    assert_eq!(c.kv_source_layers(), &[2, 8, 14, 20]);
    let last: Vec<usize> = (0..40).filter(|&l| c.last_kv_reader(l)).collect();
    assert_eq!(last, [7, 13, 19, 39]);
    assert_eq!(c.index_source_layers(), &[2, 8, 14, 20, 24, 28, 32, 36]);
    assert_eq!(c.engram_layers(), &[1, 14]);

    let q = &c.omlx_deepseek_v41.quantized_modules;
    assert_eq!(q.len(), 441);
    let wq_a = c.quant("language_model.layers.0.attn.wq_a").unwrap();
    assert_eq!(
        (wq_a.mode, wq_a.bits, wq_a.group_size),
        (QuantMode::Mxfp8, 8, 32)
    );
    let w1 = c.quant("language_model.layers.7.ffn.experts.w1").unwrap();
    assert_eq!((w1.mode, w1.bits, w1.group_size), (QuantMode::Mxfp4, 4, 32));
    assert!(c.quant("language_model.layers.0.attn.wo_a").is_none());

    let t = &c.omlx_deepseek_v41.engram_tables;
    let keys: Vec<&str> = t.keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        [
            "language_model.layers.1.engram.embed",
            "language_model.layers.14.engram.embed"
        ]
    );
    let e1 = &t["language_model.layers.1.engram.embed"];
    assert_eq!(e1.weight_key, "layers.1.engram.embed.weight");
    assert_eq!(e1.scale_file, "engram/model-00047-of-00048.safetensors");
    assert_eq!(e1.bias_key, None);

    assert_eq!(c.omlx_deepseek_v41.tensor_shard.size, 2);
    c.check_size(2).unwrap();
    assert_eq!(c.heads_local(2), 32);
    assert_eq!(c.o_groups_local(2), 4);
    assert_eq!(c.moe_inter_local(2), 1152);
    assert_eq!(c.half_rows(2), 64640);
}

#[test]
fn rejects_size_mismatch() {
    let c = Config::from_dir(&model_dir()).unwrap();
    let e = c.check_size(4).unwrap_err().to_string();
    assert!(e.contains("sliced for 2 ranks"), "{e}");
}

#[test]
fn rejects_bad_version() {
    let s = edited(|v| v["omlx_deepseek_v41"]["version"] = 2.into());
    let e = Config::from_json(&s).unwrap_err().to_string();
    assert!(e.contains("version 2"), "{e}");
}

#[test]
fn rejects_uneven_split() {
    let s = edited(|v| {
        v["omlx_deepseek_v41"]["tensor_shard"]["split"] =
            serde_json::json!({"attention": [3, 5], "experts": [4, 4]})
    });
    assert!(Config::from_json(&s).is_err());
}

#[test]
fn rejects_unknown_quant_mode_and_bits() {
    let s = edited(|v| {
        v["omlx_deepseek_v41"]["quantized_modules"]["language_model.layers.0.attn.wq_a"]["mode"] =
            "affine".into()
    });
    assert!(Config::from_json(&s).is_err());
    let s = edited(|v| {
        v["omlx_deepseek_v41"]["quantized_modules"]["language_model.layers.0.attn.wq_a"]["bits"] =
            4.into()
    });
    assert!(Config::from_json(&s).is_err());
}

#[test]
fn rejects_layer_without_source() {
    let s = edited(|v| v["text_config"]["kv_source_layer_ids"] = serde_json::json!([8, 14, 20]));
    let e = Config::from_json(&s).unwrap_err().to_string();
    assert!(e.contains("layer 2 has no compatible"), "{e}");
}

#[test]
fn sha_is_stable_and_sensitive() {
    let a = Config::from_json(&real_json()).unwrap();
    let b = Config::from_json(&real_json()).unwrap();
    assert_eq!(a.sha(), b.sha());
    let c = Config::from_json(&edited(|v| v["text_config"]["index_topk"] = 256.into())).unwrap();
    assert_ne!(a.sha(), c.sha());
    // Fields Leo does not read do not change it.
    let d = Config::from_json(&edited(|v| v["transformers_version"] = "0".into())).unwrap();
    assert_eq!(a.sha(), d.sha());
}
