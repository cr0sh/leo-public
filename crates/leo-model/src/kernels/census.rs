//! Kernel census manifests and conformance checks.
use super::def::KernelDef;
use super::prefill_attn::{In, Spec};
use leo_mlx::{Dtype, TArg};
use serde_json::Value;
use std::sync::OnceLock;

fn load(file: &str) -> Value {
    let p = leo_paths::source_root().join("kernels").join(file);
    let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {}: {e}", p.display()))
}

/// `kernels/manifest-prefill.json`.
pub(crate) fn prefill() -> &'static Value {
    static M: OnceLock<Value> = OnceLock::new();
    M.get_or_init(|| load("manifest-prefill.json"))
}

/// `kernels/manifest.json` (the decode census).
pub(crate) fn decode() -> &'static Value {
    static M: OnceLock<Value> = OnceLock::new();
    M.get_or_init(|| load("manifest.json"))
}

/// DSpark records verify and draft calls in multiple parts.
pub(crate) fn dspark() -> &'static Value {
    static M: OnceLock<Value> = OnceLock::new();
    M.get_or_init(|| load("manifest-dspark.json"))
}

pub(crate) fn dspark_calls(kernel: &str) -> Vec<&'static Value> {
    let calls: Vec<_> = dspark()["parts"]
        .as_object()
        .unwrap()
        .values()
        .flat_map(|p| p["calls"].as_array().unwrap())
        .filter(|c| c["kernel"] == kernel)
        .collect();
    assert!(!calls.is_empty(), "no recorded call of {kernel}");
    calls
}

/// The distinct recorded calls of `kernel` in part `part` ("prefill" or "decode") of `m`; panics if none.
pub(crate) fn calls<'a>(m: &'a Value, part: &str, kernel: &str) -> Vec<&'a Value> {
    let v: Vec<&Value> = m["parts"][part]["calls"]
        .as_array()
        .expect("calls")
        .iter()
        .filter(|c| c["kernel"] == kernel)
        .collect();
    assert!(!v.is_empty(), "no recorded call of {kernel} in {part}");
    v
}

/// The prefill census's recorded calls of `kernel`.
pub(crate) fn prefill_calls(kernel: &str) -> Vec<&'static Value> {
    calls(prefill(), "prefill", kernel)
}

pub(crate) fn dtype_name(dt: Dtype) -> &'static str {
    match dt {
        Dtype::F32 => "float32",
        Dtype::F16 => "float16",
        Dtype::BF16 => "bfloat16",
        Dtype::U32 => "uint32",
        Dtype::U16 => "uint16",
        Dtype::U8 => "uint8",
        Dtype::I32 => "int32",
        Dtype::I64 => "int64",
        Dtype::Bool => "bool",
    }
}

pub(crate) fn names(v: &Value) -> Vec<&str> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect()
}

pub(crate) fn strs(v: &Value) -> Vec<&str> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|s| s.as_str().expect("string"))
        .collect()
}

pub(crate) fn int(v: &Value) -> i32 {
    i32::try_from(v.as_i64().expect("int")).expect("i32")
}

pub(crate) fn ints(v: &Value) -> Vec<i32> {
    v.as_array().expect("array").iter().map(int).collect()
}

/// The recorded buffers, source and header match the definition and the embedded text.
fn check_files(m: &Value, def: &KernelDef) {
    let e = &m["kernels"][def.name];
    assert!(e.is_object(), "{} is not in the manifest", def.name);
    assert_eq!(e["name"], def.name);
    assert_eq!(e["source"], def.source.0, "{} source", def.name);
    match def.header {
        Some((h, _)) => assert_eq!(e["header"], h, "{} header", def.name),
        None => assert!(e.get("header").is_none(), "{} has a header", def.name),
    }
    assert_eq!(strs(&e["input_names"]), def.inputs, "{} inputs", def.name);
    assert_eq!(
        strs(&e["output_names"]),
        def.outputs,
        "{} outputs",
        def.name
    );
    for (path, text) in [Some(def.source), def.header].into_iter().flatten() {
        let file =
            std::fs::read_to_string(leo_paths::source_root().join("kernels").join(path)).unwrap();
        assert!(file == text, "{}: {path} differs", def.name);
    }
}

pub(crate) fn check_window_def(m: &Value, def: &KernelDef) {
    check_files(m, def);
    assert_eq!(m["kernels"][def.name]["kind"], "window_kernel");
    assert!(def.header.is_none());
}

pub(crate) fn check_def(m: &Value, def: &KernelDef) {
    check_files(m, def);
    let e = &m["kernels"][def.name];
    assert_eq!(e["kind"], "metal_kernel", "{}", def.name);
    assert!(e["compile_options"].is_null(), "{}", def.name);
    assert_eq!(e["ensure_row_contiguous"], true, "{}", def.name);
    assert_eq!(e["atomic_outputs"], false, "{}", def.name);
}

pub(crate) fn input<'a>(call: &'a Value, name: &str) -> &'a Value {
    call["inputs"]
        .as_array()
        .expect("inputs")
        .iter()
        .find(|i| i["name"] == name)
        .unwrap_or_else(|| panic!("{}: no input {name}", call["kernel"]))
}

pub(crate) fn in_shape(call: &Value, name: &str) -> Vec<i32> {
    ints(&input(call, name)["shape"])
}

pub(crate) fn in_ints(call: &Value, name: &str) -> Vec<i32> {
    ints(&input(call, name)["value"])
}

/// The shape of the recorded call's output `i`.
pub(crate) fn out_shape(call: &Value, i: usize) -> Vec<i32> {
    ints(&call["outputs"][i]["shape"])
}

/// The template argument `name` of the recorded call.
pub(crate) fn targ(call: &Value, name: &str) -> TArg {
    let t = call["template"]
        .as_array()
        .expect("template")
        .iter()
        .find(|t| t[0] == name)
        .unwrap_or_else(|| panic!("{}: no template {name}", call["kernel"]));
    parse_targ(&t[1])
}

/// The template int `name` of the recorded call.
pub(crate) fn tint(call: &Value, name: &str) -> i32 {
    match targ(call, name) {
        TArg::Int(v) => v,
        other => panic!("{}: template {name} is {other:?}", call["kernel"]),
    }
}

/// The template bool `name` of the recorded call.
pub(crate) fn tbool(call: &Value, name: &str) -> bool {
    match targ(call, name) {
        TArg::Bool(v) => v,
        other => panic!("{}: template {name} is {other:?}", call["kernel"]),
    }
}

fn parse_dtype(s: &str) -> Dtype {
    [
        Dtype::F32,
        Dtype::F16,
        Dtype::BF16,
        Dtype::U32,
        Dtype::U16,
        Dtype::U8,
        Dtype::I32,
        Dtype::I64,
        Dtype::Bool,
    ]
    .into_iter()
    .find(|&d| dtype_name(d) == s)
    .unwrap_or_else(|| panic!("dtype {s}"))
}

fn parse_targ(v: &Value) -> TArg {
    if let Some(b) = v.as_bool() {
        TArg::Bool(b)
    } else if let Some(n) = v.as_i64() {
        TArg::Int(i32::try_from(n).expect("i32"))
    } else {
        TArg::Dtype(parse_dtype(v["dtype"].as_str().expect("dtype template")))
    }
}

/// Tensor dtypes of the decode and verify calls. In particular, replaying an index
/// call must not infer a new template dtype just because the manifest supplies it.
pub(crate) fn dtype(v: &Value) -> Dtype {
    let dt = parse_dtype(v.as_str().expect("dtype"));
    assert!(
        matches!(
            dt,
            Dtype::BF16 | Dtype::F32 | Dtype::U8 | Dtype::U32 | Dtype::I32
        ),
        "unexpected tensor dtype {dt:?}"
    );
    dt
}

pub(crate) fn tensors(v: &Value) -> Vec<(Vec<i32>, Dtype)> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|t| (ints(&t["shape"]), dtype(&t["dtype"])))
        .collect()
}

pub(crate) fn template(v: &Value) -> Vec<(&str, TArg)> {
    v.as_array()
        .expect("template")
        .iter()
        .map(|t| (t[0].as_str().expect("name"), parse_targ(&t[1])))
        .collect()
}

/// Borrow template names from a cached manifest. Window sources have their template baked in.
pub(crate) fn recorded(c: &'static Value) -> super::def::Spec {
    assert!(c["init_value"].is_null(), "{}: init_value", c["kernel"]);
    super::def::Spec {
        inputs: tensors(&c["inputs"]),
        template: if c["template"].is_null() && c.get("messages").is_some() {
            vec![]
        } else {
            template(&c["template"])
        },
        grid: ints3(&c["grid"]),
        threadgroup: ints3(&c["threadgroup"]),
        outputs: tensors(&c["outputs"]),
    }
}

pub(crate) fn ints3(v: &Value) -> [u32; 3] {
    let v: Vec<u32> = v
        .as_array()
        .expect("array")
        .iter()
        .map(|n| u32::try_from(n.as_u64().expect("int")).expect("u32"))
        .collect();
    v.try_into().expect("3 ints")
}

/// `spec` reproduces the recorded call exactly: template (names, order, values), grid, threadgroup, inputs
/// (names, shapes, dtypes; a recorded value of a spec constant equals it), outputs (shapes, dtypes), no init
/// value. The census also writes the value of any small input, so an array input (data the caller passes,
/// e.g. a 3-element `ci` of a short chunk) may carry one; it is not part of the launch.
pub(crate) fn check_call(def: &KernelDef, spec: &Spec, call: &Value) {
    let k = def.name;
    let at = call["at"].get(0).and_then(Value::as_str).unwrap_or("?");
    let what = format!("{k} (at {at})");
    assert_eq!(
        spec.template,
        template(&call["template"]),
        "{what}: template"
    );
    assert_eq!(spec.grid, ints3(&call["grid"]), "{what}: grid");
    assert_eq!(
        spec.threadgroup,
        ints3(&call["threadgroup"]),
        "{what}: threadgroup"
    );
    assert!(call["init_value"].is_null(), "{what}: init_value");
    let ins = call["inputs"].as_array().expect("inputs");
    assert_eq!(ins.len(), spec.inputs.len(), "{what}: inputs");
    for ((rec, si), name) in ins.iter().zip(&spec.inputs).zip(def.inputs) {
        assert_eq!(rec["name"], *name, "{what}: input name");
        assert_eq!(
            ints(&rec["shape"]),
            si.shape(),
            "{what}: input {name} shape"
        );
        assert_eq!(
            rec["dtype"],
            dtype_name(si.dtype()),
            "{what}: input {name} dtype"
        );
        if let Some(v) = rec.get("value") {
            let v = v.as_array().expect("value");
            match si {
                In::I32(c) => {
                    let got: Vec<i32> = v
                        .iter()
                        .map(|x| i32::try_from(x.as_i64().expect("int")).expect("i32"))
                        .collect();
                    assert_eq!(&got, c, "{what}: input {name} value");
                }
                In::U32(c) => {
                    let got: Vec<u32> = v
                        .iter()
                        .map(|x| u32::try_from(x.as_u64().expect("uint")).expect("u32"))
                        .collect();
                    assert_eq!(&got, c, "{what}: input {name} value");
                }
                // the census writes each f32 as its shortest f64 repr: compare as f32
                In::F32(c) => {
                    let got: Vec<f32> = v.iter().map(|x| x.as_f64().unwrap() as f32).collect();
                    assert_eq!(&got, c, "{what}: input {name} value");
                }
                In::Array(..) => {}
            }
        }
    }
    let outs = call["outputs"].as_array().expect("outputs");
    assert_eq!(outs.len(), spec.outputs.len(), "{what}: outputs");
    for (i, (rec, (shape, dt))) in outs.iter().zip(&spec.outputs).enumerate() {
        assert_eq!(&ints(&rec["shape"]), shape, "{what}: output {i} shape");
        assert_eq!(rec["dtype"], dtype_name(*dt), "{what}: output {i} dtype");
    }
}
