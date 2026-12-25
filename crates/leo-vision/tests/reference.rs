//! Against the reference oracle's recorded outputs (tests/fixtures, see its README): grid plans, bf16 patches of
//! the oracle's synthetic and `patch_inputs()` images, and the expanded token types of a two-image prompt; and
//! against Pillow 13.0.0's `ImageOps.pad` at sizes the reference inputs do not reach.

use base64::Engine;
use leo_vision::{
    GridPlan, Limits, PreparedImage, Recipe, RequestBudget, RgbImage, Slot, TokenType, VisionError,
    expand_placeholders, pad,
};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// The oracle's grid plans and patch digests, read where the oracle keeps them.
const PLAN: &str = include_str!("../../../tools/vision_reference/fixtures/plan.json");
const PATCHES: &str = include_str!("../../../tools/vision_reference/fixtures/patches.json");

fn fixture(name: &str) -> Value {
    let path = format!("tests/fixtures/{name}");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn u32_of(v: &Value) -> u32 {
    v.as_u64().unwrap() as u32
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// The oracle's `synth_image(w, h, seed=7)`: integer arithmetic only.
fn synth_image(w: u32, h: u32) -> RgbImage {
    let seed: u64 = 7;
    let (wu, hu) = (u64::from(w), u64::from(h));
    let mut px = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..hu {
        for x in 0..wu {
            let s = ((x * 73_856_093) ^ (y * 19_349_663) ^ (seed * 83_492_791)) & 0xFFFF_FFFF;
            px.push(((x * 255 / (wu - 1).max(1) + (s & 15)) & 255) as u8);
            px.push(((y * 255 / (hu - 1).max(1) + ((s >> 4) & 15)) & 255) as u8);
            px.push((((x + y) * 255 / (wu + hu - 2).max(1) + ((s >> 8) & 15)) & 255) as u8);
        }
    }
    RgbImage::new(w, h, px).unwrap()
}

#[test]
fn recipe_matches_the_reference_config() {
    let plans: Value = serde_json::from_str(PLAN).unwrap();
    let config = &plans["config"];
    let r = Recipe::FLASH_1214;
    assert_eq!(u32_of(&config["vision_patch_size"]), r.patch_size);
    assert_eq!(u32_of(&config["vision_downsample_ratio"]), r.downsample);
    assert_eq!(u32_of(&config["vision_max_n_token"]), r.max_tokens);
    assert_eq!(config["vision_min_pixels"].as_u64().unwrap(), r.min_pixels);
    assert!(config["vision_max_wh_ratio"].is_null());
    assert_eq!(u32_of(&config["image_token_id"]), r.image_token_id);
}

#[test]
fn grid_plans() {
    let plans: Value = serde_json::from_str(PLAN).unwrap();
    let rows = plans["plans"].as_array().unwrap();
    assert_eq!(rows.len(), 20);
    for row in rows {
        let plan = GridPlan::new(
            u32_of(&row["width"]),
            u32_of(&row["height"]),
            &Recipe::FLASH_1214,
        )
        .unwrap();
        let expect = GridPlan {
            n_llm_h: u32_of(&row["n_llm_h"]),
            n_llm_w: u32_of(&row["n_llm_w"]),
            padded_h: u32_of(&row["padded_height"]),
            padded_w: u32_of(&row["padded_width"]),
            n_vit_h: u32_of(&row["n_vit_h"]),
            n_vit_w: u32_of(&row["n_vit_w"]),
        };
        assert_eq!(plan, expect, "{row}");
        assert_eq!(plan.n_tokens(), u32_of(&row["n_tokens"]));
    }
    assert_eq!(
        GridPlan::new(0, 5, &Recipe::FLASH_1214),
        Err(VisionError::EmptyImage)
    );
}

#[test]
fn every_plan_fits_the_token_limit() {
    let recipe = Recipe::FLASH_1214;
    let sides = [
        1u32, 2, 3, 13, 14, 15, 41, 42, 43, 100, 543, 544, 545, 1000, 4095, 8192, 20_000, 65_535,
    ];
    for &w in &sides {
        for &h in &sides {
            let plan = GridPlan::new(w, h, &recipe).unwrap();
            assert!(plan.n_tokens() <= recipe.max_tokens, "{w}x{h}: {plan:?}");
            assert_eq!(plan.padded_w, plan.n_vit_w * 14);
            assert_eq!(plan.padded_h, plan.n_vit_h * 14);
            assert_eq!(plan.n_llm_w, plan.n_vit_w.div_ceil(3));
            assert_eq!(plan.n_llm_h, plan.n_vit_h.div_ceil(3));
            assert!(plan.n_patches() <= 9 * (recipe.max_tokens - 3));
        }
    }
}

/// Checks a prepared image against a fixture entry: grids, patch shape, first values and sha256.
fn check_patches(prepared: &PreparedImage, entry: &Value, name: &str) {
    let plan = prepared.plan;
    assert_eq!(
        [plan.n_vit_h, plan.n_vit_w],
        [u32_of(&entry["n_vit"][0]), u32_of(&entry["n_vit"][1])],
        "{name}"
    );
    assert_eq!(
        [plan.n_llm_h, plan.n_llm_w],
        [u32_of(&entry["n_llm"][0]), u32_of(&entry["n_llm"][1])],
        "{name}"
    );
    let reference = &entry["patches"];
    let shape: Vec<usize> = reference["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    assert_eq!(
        prepared.patches.shape(),
        [shape[0], shape[1] * shape[2] * shape[3]],
        "{name}"
    );
    for (i, v) in reference["head"].as_array().unwrap().iter().enumerate() {
        let got = f64::from(prepared.patches.get(i).to_f32());
        assert!(
            (got - v.as_f64().unwrap()).abs() < 1e-6,
            "{name} head[{i}]: {got} vs {v}"
        );
    }
    assert_eq!(
        sha256_hex(prepared.patches.as_bytes()),
        reference["sha256"].as_str().unwrap(),
        "{name}"
    );
}

#[test]
fn patches_of_synthetic_images() {
    let stages = fixture("stages_patches.json");
    for stage in stages["stages"].as_array().unwrap() {
        let (w, h) = (u32_of(&stage["width"]), u32_of(&stage["height"]));
        let prepared = PreparedImage::new(&synth_image(w, h), &Recipe::FLASH_1214).unwrap();
        check_patches(&prepared, stage, &format!("{w}x{h}"));
    }
}

/// A PNG of 8-bit samples from the png crate's encoder.
fn encode_png(w: u32, h: u32, color: png::ColorType, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, w, h);
    encoder.set_color(color);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(data).unwrap();
    writer.finish().unwrap();
    out
}

/// Decodes a PNG file through the data-URL path, as the server does.
fn load_png(file: &[u8]) -> RgbImage {
    let payload = base64::engine::general_purpose::STANDARD.encode(file);
    RequestBudget::new(Limits::default())
        .load(&format!("data:image/png;base64,{payload}"))
        .unwrap()
}

/// The oracle's `patch_inputs()`, as PNG files: the RGB, RGBA and gray ones re-encoded here (the pixels are what
/// matters, not Pillow's PNG bytes), the palette one as Pillow 13.0.0 made it (its quantizer is not reimplemented).
fn patch_input(name: &str, png_sha256: &str) -> Vec<u8> {
    let (w, h) = (120, 90);
    match name {
        "rgba_120x90" => {
            let rgb = synth_image(w, h);
            let rgba: Vec<u8> = rgb
                .pixels()
                .chunks(3)
                .enumerate()
                .flat_map(|(i, p)| {
                    let (x, y) = (i as u32 % w, i as u32 / w);
                    [p[0], p[1], p[2], ((x * 2 + y) & 255) as u8]
                })
                .collect();
            encode_png(w, h, png::ColorType::Rgba, &rgba)
        }
        "gray_120x90" => {
            // Pillow's convert("L"): ITU-R 601-2 luma in 16-bit fixed point (Convert.c, L24).
            let rgb = synth_image(w, h);
            let gray: Vec<u8> = rgb
                .pixels()
                .chunks(3)
                .map(|p| {
                    let [r, g, b] = [p[0], p[1], p[2]].map(u32::from);
                    ((r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16) as u8
                })
                .collect();
            encode_png(w, h, png::ColorType::Grayscale, &gray)
        }
        "palette_120x90" => {
            let file = std::fs::read("tests/fixtures/palette_120x90.png").unwrap();
            assert_eq!(sha256_hex(&file), png_sha256);
            file
        }
        _ => {
            let (w, h) = name
                .strip_prefix("rgb_")
                .and_then(|size| size.split_once('x'))
                .unwrap();
            let image = synth_image(w.parse().unwrap(), h.parse().unwrap());
            encode_png(
                image.width(),
                image.height(),
                png::ColorType::Rgb,
                image.pixels(),
            )
        }
    }
}

#[test]
fn patches_of_reference_inputs() {
    let inputs: Value = serde_json::from_str(PATCHES).unwrap();
    assert_eq!(inputs["pillow"], "13.0.0");
    let entries = inputs["images"].as_array().unwrap();
    assert_eq!(entries.len(), 10);
    for entry in entries {
        let name = entry["name"].as_str().unwrap();
        let file = patch_input(name, entry["png_sha256"].as_str().unwrap());
        let prepared = PreparedImage::new(&load_png(&file), &Recipe::FLASH_1214).unwrap();
        check_patches(&prepared, entry, name);
    }
}

#[test]
fn pad_matches_pillow() {
    // sha256 of `ImageOps.pad(synth_image(w, h), (padded_w, padded_h), color=(127, 127, 127)).tobytes()`, generated
    // locally with Pillow 13.0.0 (not reference outputs): a downscale whose vertical pass runs first, and a scale of
    // about 1.
    let pins = [
        (
            800,
            2200,
            "6e835f70186890c86dac7a90aa9f31c8a75681ac8831274e2e80092bfd21a4f7",
        ),
        (
            545,
            544,
            "fc2006b689c2a93591809b760af41f3e05e4c38edd3842dac7763cf346079707",
        ),
    ];
    let recipe = Recipe::FLASH_1214;
    for (w, h, sha) in pins {
        let plan = GridPlan::new(w, h, &recipe).unwrap();
        let padded = pad(
            &synth_image(w, h),
            plan.padded_w,
            plan.padded_h,
            recipe.pad_color,
        );
        assert_eq!(sha256_hex(padded.pixels()), sha, "{w}x{h}");
    }
}

/// Python's `json.dumps` of a list of ints.
fn json_list(values: impl Iterator<Item = i64>) -> String {
    let items: Vec<String> = values.map(|v| v.to_string()).collect();
    format!("[{}]", items.join(", "))
}

#[test]
fn expansion_of_a_two_image_prompt() {
    let case = &fixture("expand.json")["cases"][0];
    let recipe = Recipe::FLASH_1214;
    assert_eq!(u32_of(&case["placeholder_token_id"]), recipe.image_token_id);
    // The chat prompt's 15 tokens with the placeholders at 4 and 9; the other ids do not matter here.
    let head: Vec<u32> = case["first_tokens"].as_array().unwrap()[..4]
        .iter()
        .map(u32_of)
        .collect();
    let mut ids = head.clone();
    ids.extend([
        recipe.image_token_id,
        10,
        11,
        12,
        13,
        recipe.image_token_id,
        20,
        21,
        22,
        23,
        24,
    ]);
    assert_eq!(
        ids.len() as u64,
        case["prompt_tokens_before_expansion"].as_u64().unwrap()
    );
    let plans = [
        GridPlan::new(120, 90, &recipe).unwrap(),
        GridPlan::new(31, 77, &recipe).unwrap(),
    ];
    let expanded = expand_placeholders(&ids, &plans, &recipe).unwrap();

    assert_eq!(
        expanded.ids.len() as u64,
        case["n_tokens"].as_u64().unwrap()
    );
    assert_eq!(expanded.types.len(), expanded.ids.len());
    let first: Vec<u32> = case["first_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(u32_of)
        .collect();
    assert_eq!(expanded.ids[..first.len()], first);
    assert_eq!(
        sha256_hex(json_list(expanded.types.iter().map(|t| i64::from(t.as_i8()))).as_bytes()),
        case["token_types_sha256"].as_str().unwrap()
    );
    for (t, count) in case["type_counts"].as_object().unwrap() {
        let t: i8 = t.parse().unwrap();
        let n = expanded.types.iter().filter(|x| x.as_i8() == t).count();
        assert_eq!(n as u64, count.as_u64().unwrap(), "type {t}");
    }

    let spans = case["spans"].as_array().unwrap();
    assert_eq!(expanded.spans.len(), spans.len());
    for (span, reference) in expanded.spans.iter().zip(spans) {
        assert_eq!(span.start as u64, reference["start"].as_u64().unwrap());
        assert_eq!(span.rows() as u64, reference["rows"].as_u64().unwrap());
        assert_eq!(span.plan.n_vit_h, u32_of(&reference["n_vit_h"]));
        assert_eq!(span.plan.n_vit_w, u32_of(&reference["n_vit_w"]));
        let types = &expanded.types[span.start..span.start + span.rows()];
        assert_eq!(
            sha256_hex(json_list(types.iter().map(|t| i64::from(t.as_i8()))).as_bytes()),
            reference["types_sha256"].as_str().unwrap()
        );
        assert!(
            expanded.ids[span.start..span.start + span.rows()]
                .iter()
                .all(|&id| id == recipe.image_token_id)
        );
        // Every aligner row fills exactly one slot, in row-major order, with a newline after each row.
        let slots: Vec<Slot> = span.slots().collect();
        let image_rows: Vec<u32> = slots
            .iter()
            .filter_map(|s| match s {
                Slot::Image(n) => Some(*n),
                _ => None,
            })
            .collect();
        assert_eq!(
            image_rows,
            (0..span.plan.n_image_tokens()).collect::<Vec<_>>()
        );
        assert_eq!(slots[0], Slot::Start);
        assert_eq!(slots[slots.len() - 1], Slot::End);
        assert_eq!(slots[span.plan.n_llm_w as usize + 1], Slot::NewLine);
        assert_eq!(span.slot(span.rows()), None);
        assert!(slots.iter().zip(types).all(|(s, &t)| s.token_type() == t));
    }
    let mask = expanded.image_mask();
    assert_eq!(mask.iter().filter(|&&m| m).count(), 194 + 212);
    assert!(!mask[3] && mask[4] && mask[4 + 193] && !mask[4 + 194]);
    assert_eq!(expanded.types[0], TokenType::Text);

    assert_eq!(
        expand_placeholders(&ids, &plans[..1], &recipe).err(),
        Some(VisionError::PlaceholderCount {
            placeholders: 2,
            images: 1
        })
    );
    assert_eq!(
        expand_placeholders(&[1, 2], &plans[..1], &recipe).err(),
        Some(VisionError::PlaceholderCount {
            placeholders: 0,
            images: 1
        })
    );
}
