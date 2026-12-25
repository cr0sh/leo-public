//! The HF -> segment conversion (leo_shm::hf) on a tiny synthetic snapshot with real naming: every recipe kind
//! against hand-built expected bytes for both ranks of TP=2, the dequant rule, the refusals, the manifest and its
//! provenance, and the committed layout.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use leo_shm::format::Manifest;
use leo_shm::hf::fixture::{FxTensor, REVISION, write_snapshot};
use leo_shm::hf::{self, Checkpoint, HashSink, Kind, LayoutRow, Provenance, SliceSink};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const REPO: &str = "deepseek-ai/Tiny-V41";

/// A fixture's (file name, tensors).
type Files = Vec<(&'static str, Vec<FxTensor>)>;

fn pat(n: usize, seed: usize) -> Vec<u8> {
    (0..n)
        .map(|i| ((i * seed + 3 * seed + 1) % 251) as u8)
        .collect()
}

fn t(name: &str, dtype: &str, shape: &[u64], data: Vec<u8>) -> FxTensor {
    FxTensor::new(name, dtype, shape, data)
}

/// BF16 bit patterns that a float round trip could disturb: ±0, ±subnormal, NaN payloads, ±inf, 1.0.
const BF16_SPECIAL: [u16; 8] = [
    0x0000, 0x8000, 0x0001, 0x8001, 0x7fc1, 0xff81, 0x7f80, 0x3f80,
];

fn bf16_special() -> Vec<u8> {
    BF16_SPECIAL.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn config() -> Value {
    json!({
        "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [32, 32]},
        "text_config": {"n_routed_experts": 2, "dspark_n_routed_experts": 1, "num_nextn_predict_layers": 1},
        "vision_config": {"hidden_size": 2},
    })
}

/// The fixture's source tensors, by file.
fn sources() -> Files {
    let mut m1 = vec![
        t("embed.weight", "BF16", &[2, 4], bf16_special()),
        t("layers.0.attn.attn_sink", "F32", &[4], pat(16, 3)),
        // FP8 with 40 rows: the scale's 2 rows repeat to 64 and are cut to 40; replicated
        t(
            "layers.0.attn.wq_a.weight",
            "F8_E4M3",
            &[40, 32],
            pat(40 * 32, 5),
        ),
        t(
            "layers.0.attn.wq_a.scale",
            "F8_E8M0",
            &[2, 1],
            vec![120, 121],
        ),
        // row split
        t(
            "layers.0.attn.wq_b.weight",
            "F8_E4M3",
            &[64, 32],
            pat(64 * 32, 7),
        ),
        t(
            "layers.0.attn.wq_b.scale",
            "F8_E8M0",
            &[2, 1],
            vec![122, 123],
        ),
        // not split: attn.indexer.wq_b does not end with attn.wq_b
        t(
            "layers.0.attn.indexer.wq_b.weight",
            "F8_E4M3",
            &[32, 32],
            pat(32 * 32, 11),
        ),
        t(
            "layers.0.attn.indexer.wq_b.scale",
            "F8_E8M0",
            &[1, 1],
            vec![124],
        ),
        // dequantized (every E4M3 code; the second block's tiny scale gives subnormal and zero results), row split
        t(
            "layers.0.attn.wo_a.weight",
            "F8_E4M3",
            &[64, 32],
            (0..64 * 32).map(|i| i as u8).collect(),
        ),
        t("layers.0.attn.wo_a.scale", "F8_E8M0", &[2, 1], vec![127, 3]),
        // column split
        t(
            "layers.0.attn.wo_b.weight",
            "F8_E4M3",
            &[32, 64],
            pat(32 * 64, 13),
        ),
        t(
            "layers.0.attn.wo_b.scale",
            "F8_E8M0",
            &[1, 2],
            vec![125, 126],
        ),
        t("layers.0.ffn.gate.weight", "BF16", &[2, 4], pat(16, 17)),
        t("layers.0.ffn.gate.bias", "F32", &[2], pat(8, 19)),
        t(
            "layers.0.ffn.shared_experts.w2.weight",
            "F8_E4M3",
            &[32, 64],
            pat(32 * 64, 23),
        ),
        t(
            "layers.0.ffn.shared_experts.w2.scale",
            "F8_E8M0",
            &[1, 2],
            vec![110, 111],
        ),
        // dropped
        t(
            "vision.blocks.0.attn.wo.weight",
            "BF16",
            &[2, 2],
            pat(8, 29),
        ),
        t("aligner.w1.weight", "BF16", &[2, 2], pat(8, 31)),
        t("aligner.w1.bias", "BF16", &[2], pat(4, 37)),
        t("image_start", "BF16", &[2], pat(4, 41)),
        // the draft: whole
        t(
            "mtp.0.attn.wo_a.weight",
            "F8_E4M3",
            &[64, 32],
            pat(64 * 32, 43),
        ),
        t(
            "mtp.0.attn.wo_a.scale",
            "F8_E8M0",
            &[2, 1],
            vec![118, 255 - 140],
        ),
        t(
            "mtp.0.ffn.experts.0.w2.weight",
            "I8",
            &[4, 32],
            pat(128, 47),
        ),
        t(
            "mtp.0.ffn.experts.0.w2.scale",
            "F8_E8M0",
            &[4, 2],
            pat(8, 53),
        ),
        t(
            "mtp.0.markov_head.embed.weight",
            "BF16",
            &[2, 4],
            pat(16, 59),
        ),
    ];
    // FP4 routed experts: w1/w3 row split, w2 column split
    for e in 0..2usize {
        for (w, cols, s) in [("w1", 16u64, 1u64), ("w2", 32, 2), ("w3", 16, 1)] {
            let seed = 61 + 10 * e + cols as usize + s as usize;
            m1.push(t(
                &format!("layers.0.ffn.experts.{e}.{w}.weight"),
                "I8",
                &[4, cols],
                pat(4 * cols as usize, seed),
            ));
            m1.push(t(
                &format!("layers.0.ffn.experts.{e}.{w}.scale"),
                "F8_E8M0",
                &[4, s],
                pat(4 * s as usize, seed + 1),
            ));
        }
    }
    let m2 = vec![
        t(
            "layers.0.engram.embed.weight",
            "F8_E4M3",
            &[10, 32],
            pat(320, 67),
        ),
        t(
            "layers.0.engram.embed.scale",
            "F8_E8M0",
            &[10, 1],
            pat(10, 71),
        ),
        t("layers.0.engram.q_weight", "BF16", &[2, 4], pat(16, 73)),
    ];
    vec![
        ("model-00001-of-00002.safetensors", m1),
        ("model-00002-of-00002.safetensors", m2),
    ]
}

fn src(files: &[(&str, Vec<FxTensor>)], name: &str) -> Vec<u8> {
    files
        .iter()
        .flat_map(|(_, ts)| ts)
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("no {name}"))
        .data
        .clone()
}

/// Rows [r0, r1) of rows of `rb` bytes.
fn rows(d: &[u8], rb: usize, r0: usize, r1: usize) -> Vec<u8> {
    d[r0 * rb..r1 * rb].to_vec()
}

/// Bytes [c0, c1) of every row of `rb` bytes.
fn cols(d: &[u8], rb: usize, c0: usize, c1: usize) -> Vec<u8> {
    d.chunks(rb).flat_map(|r| r[c0..c1].to_vec()).collect()
}

/// np.repeat(scale, 32, axis=0)[:n]
fn repeat(d: &[u8], rb: usize, n: usize) -> Vec<u8> {
    (0..n)
        .flat_map(|i| d[i / 32 * rb..(i / 32 + 1) * rb].to_vec())
        .collect()
}

/// The BF16 dequant of FP8 `w` [rows, c] with block scale `s` [*, c/32], rows [r0, r1).
fn dequant(w: &[u8], s: &[u8], c: usize, r0: usize, r1: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for i in r0..r1 {
        for j in 0..c {
            let v = hf::dequant_e4m3(w[i * c + j], s[i / 32 * (c / 32) + j / 32]);
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Every converted tensor of rank `r` of 2: (name, dtype, shape, bytes), in layout order (deliberately not sorted).
fn expected(
    files: &[(&str, Vec<FxTensor>)],
    r: usize,
) -> Vec<(String, &'static str, Vec<u64>, Vec<u8>)> {
    let s = |n: &str| src(files, n);
    let mut v: Vec<(String, &'static str, Vec<u64>, Vec<u8>)> = vec![
        (
            "language_model.layers.0.attn.wo_a.weight".into(),
            "BF16",
            vec![32, 32],
            dequant(
                &s("layers.0.attn.wo_a.weight"),
                &s("layers.0.attn.wo_a.scale"),
                32,
                32 * r,
                32 * r + 32,
            ),
        ),
        (
            "language_model.embed.weight".into(),
            "BF16",
            vec![2, 4],
            s("embed.weight"),
        ),
        (
            "language_model.layers.0.attn.attn_sink".into(),
            "F32",
            vec![2],
            rows(&s("layers.0.attn.attn_sink"), 4, 2 * r, 2 * r + 2),
        ),
        (
            "language_model.layers.0.attn.wq_a.weight".into(),
            "U32",
            vec![40, 8],
            s("layers.0.attn.wq_a.weight"),
        ),
        (
            "language_model.layers.0.attn.wq_a.scales".into(),
            "U8",
            vec![40, 1],
            repeat(&s("layers.0.attn.wq_a.scale"), 1, 40),
        ),
        (
            "language_model.layers.0.attn.wq_b.weight".into(),
            "U32",
            vec![32, 8],
            rows(&s("layers.0.attn.wq_b.weight"), 32, 32 * r, 32 * r + 32),
        ),
        (
            "language_model.layers.0.attn.wq_b.scales".into(),
            "U8",
            vec![32, 1],
            rows(
                &repeat(&s("layers.0.attn.wq_b.scale"), 1, 64),
                1,
                32 * r,
                32 * r + 32,
            ),
        ),
        (
            "language_model.layers.0.attn.indexer.wq_b.weight".into(),
            "U32",
            vec![32, 8],
            s("layers.0.attn.indexer.wq_b.weight"),
        ),
        (
            "language_model.layers.0.attn.indexer.wq_b.scales".into(),
            "U8",
            vec![32, 1],
            repeat(&s("layers.0.attn.indexer.wq_b.scale"), 1, 32),
        ),
        (
            "language_model.layers.0.attn.wo_b.weight".into(),
            "U32",
            vec![32, 8],
            cols(&s("layers.0.attn.wo_b.weight"), 64, 32 * r, 32 * r + 32),
        ),
        (
            "language_model.layers.0.attn.wo_b.scales".into(),
            "U8",
            vec![32, 1],
            cols(&repeat(&s("layers.0.attn.wo_b.scale"), 2, 32), 2, r, r + 1),
        ),
        (
            "language_model.layers.0.ffn.gate.weight".into(),
            "BF16",
            vec![2, 4],
            s("layers.0.ffn.gate.weight"),
        ),
        (
            "language_model.layers.0.ffn.gate.bias".into(),
            "F32",
            vec![2],
            s("layers.0.ffn.gate.bias"),
        ),
        (
            "language_model.layers.0.ffn.shared_experts.w2.weight".into(),
            "U32",
            vec![32, 8],
            cols(
                &s("layers.0.ffn.shared_experts.w2.weight"),
                64,
                32 * r,
                32 * r + 32,
            ),
        ),
        (
            "language_model.layers.0.ffn.shared_experts.w2.scales".into(),
            "U8",
            vec![32, 1],
            cols(
                &repeat(&s("layers.0.ffn.shared_experts.w2.scale"), 2, 32),
                2,
                r,
                r + 1,
            ),
        ),
        (
            "language_model.layers.0.engram.q_weight".into(),
            "BF16",
            vec![2, 4],
            s("layers.0.engram.q_weight"),
        ),
        (
            "language_model.mtp.0.attn.wo_a.weight".into(),
            "BF16",
            vec![64, 32],
            dequant(
                &s("mtp.0.attn.wo_a.weight"),
                &s("mtp.0.attn.wo_a.scale"),
                32,
                0,
                64,
            ),
        ),
        (
            "language_model.mtp.0.ffn.experts.w2.weight".into(),
            "U32",
            vec![1, 4, 8],
            s("mtp.0.ffn.experts.0.w2.weight"),
        ),
        (
            "language_model.mtp.0.ffn.experts.w2.scales".into(),
            "U8",
            vec![1, 4, 2],
            s("mtp.0.ffn.experts.0.w2.scale"),
        ),
        (
            "language_model.mtp.0.markov_head.embed.weight".into(),
            "BF16",
            vec![2, 4],
            s("mtp.0.markov_head.embed.weight"),
        ),
    ];
    let stack = |f: &dyn Fn(Vec<u8>) -> Vec<u8>, k: &str| -> Vec<u8> {
        (0..2)
            .flat_map(|e| f(s(&format!("layers.0.ffn.experts.{e}.{k}"))))
            .collect()
    };
    for w in ["w1", "w3"] {
        v.push((
            format!("language_model.layers.0.ffn.experts.{w}.weight"),
            "U32",
            vec![2, 2, 4],
            stack(&|d| rows(&d, 16, 2 * r, 2 * r + 2), &format!("{w}.weight")),
        ));
        v.push((
            format!("language_model.layers.0.ffn.experts.{w}.scales"),
            "U8",
            vec![2, 2, 1],
            stack(&|d| rows(&d, 1, 2 * r, 2 * r + 2), &format!("{w}.scale")),
        ));
    }
    v.push((
        "language_model.layers.0.ffn.experts.w2.weight".into(),
        "U32",
        vec![2, 4, 4],
        stack(&|d| cols(&d, 32, 16 * r, 16 * r + 16), "w2.weight"),
    ));
    v.push((
        "language_model.layers.0.ffn.experts.w2.scales".into(),
        "U8",
        vec![2, 4, 1],
        stack(&|d| cols(&d, 2, r, r + 1), "w2.scale"),
    ));
    v
}

fn layout_text(rows: &[(String, &str, Vec<u64>, Vec<u8>)]) -> String {
    let mut s = String::from("# fixture layout\n");
    for (n, d, sh, b) in rows {
        let sh: Vec<String> = sh.iter().map(|x| x.to_string()).collect();
        s.push_str(&format!("{n}\t{d}\t{}\t{}\n", sh.join(","), b.len()));
    }
    s
}

struct Fx {
    _dir: tempfile::TempDir,
    snap: PathBuf,
    layout: Vec<LayoutRow>,
}

fn fixture_with(files: &[(&str, Vec<FxTensor>)], cfg: &Value) -> Fx {
    let dir = tempfile::tempdir().unwrap();
    let snap = write_snapshot(dir.path(), REPO, cfg, files).unwrap();
    let layout = hf::layout_from(&layout_text(&expected(&sources(), 0))).unwrap();
    Fx {
        _dir: dir,
        snap,
        layout,
    }
}

fn fixture() -> Fx {
    fixture_with(&sources(), &config())
}

fn convert(ck: &Checkpoint, r: &hf::Recipe) -> anyhow::Result<Vec<u8>> {
    let mut buf = vec![0u8; r.nbytes as usize];
    let mut sink = SliceSink::new(&mut buf);
    r.write(ck, &mut sink)?;
    assert_eq!(sink.written(), buf.len());
    Ok(buf)
}

fn err_text<T>(r: anyhow::Result<T>) -> String {
    match r {
        Ok(_) => panic!("accepted"),
        Err(e) => format!("{e:#}"),
    }
}

#[test]
fn committed_layout_is_the_legacy_segments() {
    let l = hf::layout();
    assert_eq!(l.len(), 1566);
    assert_eq!(
        hex::encode(hf::layout_sha(l)),
        "fbba2b349b01294eb9159db654930c92ed7ed119e55bcafed081559b2c627f47"
    );
    assert_eq!(hf::data_bytes(l), 159_996_772_352);
    assert_eq!(hf::CONVERSION_VERSION, 1);
    assert_eq!(
        l[0].name,
        "language_model.layers.14.ffn.shared_experts.w2.weight"
    );
    assert_eq!(l[0].shape_str(), "5120,288");
}

#[test]
fn dequant_rule_on_hand_values() {
    let cases: [(u8, u8, u16, &str); 19] = [
        (0x38, 127, 0x3f80, "1.0"),
        (0xb8, 127, 0xbf80, "-1.0"),
        (0x40, 128, 0x4080, "2 * 2"),
        (0x7e, 127, 0x43e0, "448, the largest E4M3"),
        (0x00, 127, 0x0000, "+0"),
        (0x80, 127, 0x8000, "-0"),
        (0x01, 127, 0x3b00, "2^-9, the smallest E4M3 subnormal"),
        (0x05, 127, 0x3c20, "5 * 2^-9"),
        (0x7f, 127, 0x7fc0, "NaN"),
        (0xff, 127, 0xffc0, "-NaN"),
        (0xb8, 100, 0xb200, "-2^-27"),
        (0x38, 254, 0x7f00, "2^127"),
        (0x7e, 254, 0x7f80, "448 * 2^127 overflows to +inf"),
        (0xfe, 254, 0xff80, "-inf"),
        (0x38, 0, 0x0040, "E8M0 0 is 2^-127: a BF16 subnormal"),
        (0x08, 0, 0x0001, "2^-133, the smallest BF16 subnormal"),
        (0x0c, 0, 0x0002, "1.5 * 2^-133 ties to even (2)"),
        (0x04, 0, 0x0000, "2^-134 ties to even (0)"),
        (0x01, 0, 0x0000, "2^-136 rounds to +0"),
    ];
    for (w, s, want, what) in cases {
        assert_eq!(hf::dequant_e4m3(w, s), want, "{what}: w {w:#04x} s {s}");
    }
    // every finite code under the real wo_a scale range: exactly w * 2^(s-127) in BF16
    for s in [20u8, 114, 116, 119, 200] {
        for w in 0..=255u8 {
            if w & 0x7f == 0x7f {
                continue;
            }
            let (e, m) = (((w >> 3) & 15) as i32, (w & 7) as f64);
            let mag = if e == 0 {
                m / 8.0 * 2f64.powi(-6)
            } else {
                (1.0 + m / 8.0) * 2f64.powi(e - 7)
            };
            let v = if w & 0x80 != 0 { -mag } else { mag } * 2f64.powi(s as i32 - 127);
            let got = f32::from_bits((hf::dequant_e4m3(w, s) as u32) << 16) as f64;
            assert_eq!(got.to_bits(), v.to_bits(), "w {w:#04x} s {s}");
        }
    }
    assert_eq!(
        hf::f32_to_bf16(1.0 + 2f32.powi(-8)),
        0x3f80,
        "ties to even, down"
    );
    assert_eq!(
        hf::f32_to_bf16(1.0 + 3.0 * 2f32.powi(-8)),
        0x3f82,
        "ties to even, up"
    );
}

#[test]
fn converts_both_ranks_exactly() {
    let fx = fixture();
    let ck = Checkpoint::open(&fx.snap).unwrap();
    assert_eq!(ck.repo, REPO);
    assert_eq!(ck.revision, REVISION);
    for r in 0..2 {
        let want = expected(&sources(), r);
        let plan = hf::plan(&ck, &fx.layout, r, 2).unwrap();
        assert_eq!(plan.len(), want.len());
        for (rec, (name, dtype, shape, bytes)) in plan.iter().zip(&want) {
            assert_eq!(
                (&rec.name, rec.dtype.as_str(), &rec.shape),
                (name, *dtype, shape)
            );
            let got = convert(&ck, rec).unwrap();
            assert!(got == *bytes, "rank {r}: {name} differs");
            let mut h = HashSink::new();
            rec.write(&ck, &mut h).unwrap();
            assert_eq!(h.len(), bytes.len() as u64);
            assert_eq!(
                h.finish(),
                <[u8; 32]>::from(Sha256::digest(bytes)),
                "{name}"
            );
        }
        let kind = |n: &str| plan.iter().find(|p| p.name == n).unwrap().kind();
        assert_eq!(kind("language_model.embed.weight"), Kind::Copy);
        assert_eq!(kind("language_model.layers.0.attn.attn_sink"), Kind::Slice);
        assert_eq!(
            kind("language_model.layers.0.attn.wo_b.weight"),
            Kind::Slice
        );
        assert_eq!(
            kind("language_model.layers.0.attn.wq_a.scales"),
            Kind::RepeatScaleRows
        );
        assert_eq!(
            kind("language_model.layers.0.ffn.experts.w2.weight"),
            Kind::StackExperts
        );
        assert_eq!(
            kind("language_model.layers.0.attn.wo_a.weight"),
            Kind::DequantFp8Bf16
        );
        // the stacked draft expert (one) stays whole
        assert_eq!(
            kind("language_model.mtp.0.ffn.experts.w2.weight"),
            Kind::Copy
        );
    }
}

#[test]
fn bf16_bytes_travel_unchanged() {
    let fx = fixture();
    let ck = Checkpoint::open(&fx.snap).unwrap();
    let plan = hf::plan(&ck, &fx.layout, 1, 2).unwrap();
    let r = plan
        .iter()
        .find(|r| r.name == "language_model.embed.weight")
        .unwrap();
    let got = convert(&ck, r).unwrap();
    let vals: Vec<u16> = got
        .chunks(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    assert_eq!(vals, BF16_SPECIAL);
}

#[test]
fn dequant_reaches_subnormal_and_zero_results() {
    let fx = fixture();
    let ck = Checkpoint::open(&fx.snap).unwrap();
    // rank 1 holds rows 32..64 of wo_a: scale byte 3 (2^-124); its codes are (row * 32 + col) mod 256
    let plan = hf::plan(&ck, &fx.layout, 1, 2).unwrap();
    let r = plan
        .iter()
        .find(|r| r.name == "language_model.layers.0.attn.wo_a.weight")
        .unwrap();
    let got = convert(&ck, r).unwrap();
    let at = |row: usize, col: usize| {
        let i = 2 * ((row - 32) * 32 + col);
        u16::from_le_bytes([got[i], got[i + 1]])
    };
    // row 32: codes 0..32. 0x00 -> +0; 0x01 = 2^-9 -> 2^-133, the smallest BF16 subnormal; 0x08 = 2^-6 -> 2^-130
    assert_eq!(at(32, 0), 0x0000);
    assert_eq!(at(32, 1), 0x0001);
    assert_eq!(at(32, 8), 0x0008);
    // 0x38 = 1.0 -> 2^-124, normal
    assert_eq!(at(33, 0x38 - 32), 0x0180);
    // row 35: codes 0x60.. ; row 36 starts at 0x80 (-0)
    assert_eq!(at(36, 0), 0x8000);
    assert_eq!(at(36, 1), 0x8001);
}

#[test]
fn nan_scales_are_refused() {
    for key in [
        "layers.0.ffn.experts.1.w2.scale",
        "layers.0.attn.wq_b.scale",
        "layers.0.attn.wo_a.scale",
    ] {
        let mut files = sources();
        let t = files[0].1.iter_mut().find(|t| t.name == key).unwrap();
        let n = t.data.len();
        t.data[n - 1] = 255;
        let fx = fixture_with(&files, &config());
        let ck = Checkpoint::open(&fx.snap).unwrap();
        // the last scale row is rank 1's (row split) or column 1 (column split)
        let plan = hf::plan(&ck, &fx.layout, 1, 2).unwrap();
        let out = key.replace(".scale", "").replace(".1.", ".");
        let failing: Vec<String> = plan
            .iter()
            .filter(|r| convert(&ck, r).is_err())
            .map(|r| r.name.clone())
            .collect();
        assert!(!failing.is_empty(), "{key}: accepted");
        for f in &failing {
            assert!(
                f.starts_with(&format!("language_model.{out}")),
                "{key}: {f} failed"
            );
            let r = plan.iter().find(|r| &r.name == f).unwrap();
            assert!(err_text(convert(&ck, r)).contains("NaN E8M0 scale"));
        }
    }
}

#[test]
fn plan_refuses_mismatches() {
    let base = fixture();
    let ck = Checkpoint::open(&base.snap).unwrap();
    // a layout row the snapshot does not give, and one it gives that the layout lacks
    let mut l = base.layout.clone();
    l.push(LayoutRow {
        name: "language_model.extra".into(),
        dtype: "U8".into(),
        shape: vec![1],
        nbytes: 1,
    });
    assert!(
        err_text(hf::plan(&ck, &l, 0, 2))
            .contains("language_model.extra: in the layout but not converted")
    );
    let l: Vec<LayoutRow> = base.layout[1..].to_vec();
    assert!(err_text(hf::plan(&ck, &l, 0, 2)).contains("converted tensors not in the layout"));
    // a shape that differs from the converted one
    let mut l = base.layout.clone();
    l[1].shape = vec![4, 2];
    assert!(
        err_text(hf::plan(&ck, &l, 0, 2))
            .contains("language_model.embed.weight: converts to BF16 [2, 4]")
    );
    // a split that does not divide
    assert!(err_text(hf::plan(&ck, &base.layout, 0, 3)).contains("does not split in 3"));
    assert!(hf::plan(&ck, &base.layout, 2, 2).is_err());

    let with = |f: &dyn Fn(&mut Files)| {
        let mut files = sources();
        f(&mut files);
        let fx = fixture_with(&files, &config());
        let ck = Checkpoint::open(&fx.snap).unwrap();
        err_text(hf::plan(&ck, &fx.layout, 0, 2))
    };
    // an orphan scale, an expert past n_routed_experts, an unsupported plain dtype: convert.py's leftover check
    let e = with(&|f| {
        f[1].1
            .push(t("layers.0.foo.scale", "F8_E8M0", &[1, 1], vec![1]))
    });
    assert!(
        e.contains("unconverted target tensors") && e.contains("layers.0.foo.scale"),
        "{e}"
    );
    let e = with(&|f| {
        f[0].1.push(t(
            "layers.0.ffn.experts.2.w1.weight",
            "I8",
            &[4, 16],
            pat(64, 1),
        ));
        f[0].1.push(t(
            "layers.0.ffn.experts.2.w1.scale",
            "F8_E8M0",
            &[4, 1],
            pat(4, 1),
        ));
    });
    assert!(e.contains("layers.0.ffn.experts.2.w1.weight"), "{e}");
    let e = with(&|f| {
        f[0].1
            .retain(|t| !t.name.starts_with("layers.0.ffn.experts.1.w3."))
    });
    assert!(
        e.contains("layers.0.ffn.experts.1.w3.weight: missing"),
        "{e}"
    );
    let e = with(&|f| {
        f[0].1
            .push(t("mtp.0.hc_attn_scale", "I32", &[1], vec![0; 4]))
    });
    assert!(
        e.contains("mtp.0.hc_attn_scale: unsupported dtype I32"),
        "{e}"
    );
    // a quantized weight without its scale, a float weight with one, a scale of the wrong shape
    let e = with(&|f| f[0].1.retain(|t| t.name != "layers.0.attn.wq_a.scale"));
    assert!(
        e.contains("layers.0.attn.wq_a.weight: quantized weight without a .scale"),
        "{e}"
    );
    let e = with(&|f| {
        f[0].1
            .push(t("layers.0.ffn.gate.scale", "F8_E8M0", &[1, 1], vec![1]))
    });
    assert!(
        e.contains("unexpected scale attached to a BF16 weight"),
        "{e}"
    );
    let e = with(&|f| {
        let s = f[0]
            .1
            .iter_mut()
            .find(|t| t.name == "layers.0.attn.wq_b.scale")
            .unwrap();
        s.shape = vec![1, 2];
    });
    assert!(e.contains("unexpected block scale shape"), "{e}");
}

#[test]
fn snapshot_layout_and_files_are_checked() {
    let d = tempfile::tempdir().unwrap();
    assert!(err_text(Checkpoint::open(d.path())).contains("not an HF cache snapshot"));
    let fx = fixture();
    let ck = Checkpoint::open(&fx.snap).unwrap();
    let plan = hf::plan(&ck, &fx.layout, 0, 2).unwrap();
    hf::check_files(&ck, &hf::sources(&plan)).unwrap();
    // a partial download: the blob is shorter than its header says
    let f = "model-00002-of-00002.safetensors";
    let blob = fx.snap.join(f).canonicalize().unwrap();
    let len = std::fs::metadata(&blob).unwrap().len();
    let file = std::fs::OpenOptions::new().write(true).open(&blob).unwrap();
    file.set_len(len - 1).unwrap();
    assert!(
        err_text(hf::check_files(&ck, &hf::sources(&plan)))
            .contains(&format!("{f}: {} bytes", len - 1))
    );
    // a blob name that is not a sha256
    let other = tempfile::tempdir().unwrap();
    let snap = write_snapshot(other.path(), REPO, &config(), &sources()).unwrap();
    let link = snap.join(f);
    std::fs::remove_file(&link).unwrap();
    std::os::unix::fs::symlink("../../blobs/notasha", &link).unwrap();
    assert!(err_text(Checkpoint::open(&snap)).contains("is not an LFS blob"));
}

#[test]
fn manifest_carries_provenance() {
    let fx = fixture();
    let ck = Checkpoint::open(&fx.snap).unwrap();
    for r in 0..2 {
        let plan = hf::plan(&ck, &fx.layout, r, 2).unwrap();
        let prov = ck.provenance(hf::sources(&plan)).unwrap();
        assert_eq!(prov.conversion, hf::CONVERSION_VERSION);
        assert_eq!(
            prov.files.keys().collect::<Vec<_>>(),
            [
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors"
            ]
        );
        let blob = |f: &str| hex::encode(Sha256::digest(std::fs::read(fx.snap.join(f)).unwrap()));
        for (f, sha) in &prov.files {
            assert_eq!(*sha, blob(f));
        }
        let text = hf::manifest_text(&fx.layout, &plan, r, 2, "tiny-meta", &prov).unwrap();
        let m = Manifest::parse(text.as_bytes()).unwrap();
        assert_eq!(m.layout_sha, hf::layout_sha(&fx.layout));
        assert_eq!(m.data_bytes, hf::data_bytes(&fx.layout));
        assert_eq!(hf::layout_from_manifest(&m).unwrap(), fx.layout);
        let head = text.lines().next().unwrap();
        assert!(
            head.contains(&format!(
                " rank={r} tp=2 model_dir=tiny-meta hf_repo={REPO} hf_revision={REVISION} "
            )),
            "{head}"
        );
        // the provenance comes after every v1 field (a v1 parser may find fields with strstr)
        assert!(head.find("hf_").unwrap() > head.find("layout_sha256=").unwrap());
        assert_eq!(
            m.tensors[0].src,
            Path::new("hf:model-00001-of-00002.safetensors")
        );
        assert_eq!(
            Provenance::from_manifest(text.as_bytes()).unwrap(),
            Some(prov.clone())
        );

        // a file-mode manifest has none; a partial or malformed one is an error
        let legacy = text.replace(&format!(" {}", prov.header_tokens()), "");
        assert!(Manifest::parse(legacy.as_bytes()).is_ok());
        assert_eq!(Provenance::from_manifest(legacy.as_bytes()).unwrap(), None);
        let partial = text.replace(" leo_conversion=1", "");
        assert!(
            err_text(Provenance::from_manifest(partial.as_bytes())).contains("no leo_conversion=")
        );
        let bad = text.replace(&format!("hf_revision={REVISION}"), "hf_revision=main");
        assert!(err_text(Provenance::from_manifest(bad.as_bytes())).contains("bad revision"));
    }
}

#[test]
fn meta_dir_matches_the_export() {
    let fx = fixture();
    let ck = Checkpoint::open(&fx.snap).unwrap();
    let c = hf::meta_config(&ck, 2).unwrap();
    assert!(c.get("quantization_config").is_none());
    assert_eq!(
        c["text_config"],
        config()["text_config"],
        "draft fields as in HF"
    );
    let o = &c["omlx_deepseek_v41"];
    let q: BTreeMap<String, Value> =
        serde_json::from_value(o["quantized_modules"].clone()).unwrap();
    let mx8 = json!({"bits": 8, "mode": "mxfp8"});
    let mx4 = json!({"bits": 4, "mode": "mxfp4"});
    let want: BTreeMap<String, Value> = [
        ("layers.0.attn.wq_a", &mx8),
        ("layers.0.attn.wq_b", &mx8),
        ("layers.0.attn.indexer.wq_b", &mx8),
        ("layers.0.attn.wo_b", &mx8),
        ("layers.0.ffn.shared_experts.w2", &mx8),
        ("layers.0.ffn.experts.w1", &mx4),
        ("layers.0.ffn.experts.w2", &mx4),
        ("layers.0.ffn.experts.w3", &mx4),
        ("mtp.0.ffn.experts.w2", &mx4),
    ]
    .into_iter()
    .map(|(k, v)| (format!("language_model.{k}"), v.clone()))
    .collect();
    assert_eq!(q, want, "wo_a is dense, not quantized");
    assert_eq!(
        o["engram_tables"],
        json!({"language_model.layers.0.engram.embed": {
            "weight_key": "layers.0.engram.embed.weight",
            "weight_file": "engram/model-00002-of-00002.safetensors",
            "scale_key": "layers.0.engram.embed.scale",
            "scale_file": "engram/model-00002-of-00002.safetensors",
            "bias_key": null, "bits": null, "group_size": null}})
    );
    assert_eq!(o["excluded_vision_tensors"], 4);
    assert_eq!(o["preserve_mtp"], true);
    assert_eq!(o["tensor_shard"], json!({"size": 2, "split": null}));

    let out = tempfile::tempdir().unwrap();
    let expect = out.path().join("expect.json");
    std::fs::write(&expect, serde_json::to_vec(&c).unwrap()).unwrap();
    let meta = out.path().join("meta");
    hf::write_meta(&ck, 2, &meta, Some(&expect)).unwrap();
    let read: Value =
        serde_json::from_slice(&std::fs::read(meta.join("config.json")).unwrap()).unwrap();
    assert_eq!(read, c);
    assert_eq!(
        std::fs::read(meta.join("tokenizer.json")).unwrap(),
        b"{\"fixture\": true}\n"
    );
    assert!(meta.join("LICENSE").is_file());
    assert_eq!(
        Provenance::read_meta(&meta).unwrap(),
        Some(ck.snapshot_provenance().unwrap())
    );
    assert_eq!(Provenance::read_meta(out.path()).unwrap(), None);
    // --expect refuses a different config
    std::fs::write(&expect, b"{\"model_type\": \"other\"}").unwrap();
    assert!(err_text(hf::write_meta(&ck, 2, &meta, Some(&expect))).contains("config differs"));
}
