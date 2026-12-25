//! Safetensors load, through `mlx::core::load_safetensors`.
//!
//! The header is checked here first (dtypes Leo supports, shapes, offsets inside the file): MLX reads tensor
//! data lazily, on MLX's own threads during evaluation, where a short read could not become an Err. Loaded
//! arrays read the file when first evaluated, so the file must stay unchanged until then.

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use leo_mlx_sys::ops_ext as ffi;

use crate::{Array, Dtype};

/// The largest header accepted (the format's own limit is 100 MB).
const MAX_HEADER: u64 = 100 << 20;

/// The safetensors dtype names Leo supports. The one-byte fp8 formats (E4M3 values, E8M0 scales) load as
/// MLX uint8, i.e. `Dtype::U8` raw bytes (`ops::from_fp8` converts E4M3).
pub fn dtype(name: &str) -> Option<Dtype> {
    Some(match name {
        "BOOL" => Dtype::Bool,
        "U8" => Dtype::U8,
        "U16" => Dtype::U16,
        "U32" => Dtype::U32,
        "I32" => Dtype::I32,
        "I64" => Dtype::I64,
        "F16" => Dtype::F16,
        "BF16" => Dtype::BF16,
        "F32" => Dtype::F32,
        "F8_E4M3" | "F8_E8M0" => Dtype::U8,
        _ => return None,
    })
}

/// Loads every tensor of a safetensors file (lazily).
pub fn load(path: &Path) -> Result<HashMap<String, Array>> {
    Ok(load_with_metadata(path)?.0)
}

/// Loads every tensor (lazily) and the `__metadata__` strings.
pub fn load_with_metadata(
    path: &Path,
) -> Result<(HashMap<String, Array>, HashMap<String, String>)> {
    let ctx = || format!("load {}", path.display());
    let want = check_header(path).with_context(ctx)?;
    let p = path
        .to_str()
        .context("path is not UTF-8")
        .with_context(ctx)?;
    let st = ffi::safetensors_load(p).with_context(ctx)?;
    let mut arrays = HashMap::new();
    for name in ffi::safetensors_names(&st) {
        let a = Array::from_ffi(ffi::safetensors_get(&st, &name)?);
        let (dt, shape) = want
            .get(&name)
            .with_context(|| format!("{}: MLX found tensor {name} not in the header", ctx()))?;
        ensure!(
            a.dtype() == *dt && a.shape() == *shape,
            "{}: {name} loaded as {:?} {:?}, header says {dt:?} {shape:?}",
            ctx(),
            a.dtype(),
            a.shape()
        );
        arrays.insert(name, a);
    }
    ensure!(
        arrays.len() == want.len(),
        "{}: MLX loaded {} tensors of {}",
        ctx(),
        arrays.len(),
        want.len()
    );
    let md = ffi::safetensors_metadata(&st);
    let metadata = md
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[k, v]| (k.clone(), v.clone()))
        .collect();
    Ok((arrays, metadata))
}

/// Validates the header against the file: returns each tensor's dtype and shape.
fn check_header(path: &Path) -> Result<HashMap<String, (Dtype, Vec<i32>)>> {
    let mut f = std::fs::File::open(path)?;
    let file_len = f.metadata()?.len();
    let mut n = [0u8; 8];
    f.read_exact(&mut n)
        .context("shorter than the header length")?;
    let n = u64::from_le_bytes(n);
    ensure!(n <= MAX_HEADER, "header length {n} is over {MAX_HEADER}");
    ensure!(
        8 + n <= file_len,
        "header length {n} runs past the file ({file_len} bytes)"
    );
    let mut header = vec![0u8; n as usize];
    f.read_exact(&mut header)?;
    let header: serde_json::Value =
        serde_json::from_slice(&header).context("header is not JSON")?;
    let header = header.as_object().context("header is not a JSON object")?;
    let data_len = file_len - 8 - n;
    let mut out = HashMap::new();
    for (name, info) in header {
        if name == "__metadata__" {
            continue;
        }
        let bad = || format!("tensor {name}: bad header entry {info}");
        let dt_name = info["dtype"].as_str().with_context(bad)?;
        let Some(dt) = dtype(dt_name) else {
            bail!("tensor {name}: dtype {dt_name} is not supported by Leo");
        };
        let shape: Vec<i32> = info["shape"]
            .as_array()
            .with_context(bad)?
            .iter()
            .map(|d| d.as_u64().and_then(|d| i32::try_from(d).ok()))
            .collect::<Option<_>>()
            .with_context(bad)?;
        let offsets: Vec<u64> = info["data_offsets"]
            .as_array()
            .with_context(bad)?
            .iter()
            .map(|o| o.as_u64())
            .collect::<Option<_>>()
            .with_context(bad)?;
        let [begin, end] = offsets[..] else {
            bail!(bad());
        };
        let nbytes = shape
            .iter()
            .try_fold(dt.size() as u64, |b, &d| b.checked_mul(d as u64))
            .with_context(bad)?;
        ensure!(
            begin <= end && end - begin == nbytes,
            "tensor {name}: offsets {begin}..{end} do not hold {nbytes} bytes"
        );
        ensure!(
            end <= data_len,
            "tensor {name}: offsets {begin}..{end} run past the data ({data_len} bytes)"
        );
        out.insert(name.clone(), (dt, shape));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use half::{bf16, f16};

    use super::*;
    use crate::test::gpu_lock;

    /// A safetensors file from a header JSON and data bytes, written by hand.
    fn write_raw(path: &Path, header: &str, data: &[u8]) {
        let mut h = header.as_bytes().to_vec();
        while !h.len().is_multiple_of(8) {
            h.push(b' ');
        }
        let mut b = (h.len() as u64).to_le_bytes().to_vec();
        b.extend(h);
        b.extend(data);
        std::fs::write(path, b).unwrap();
    }

    #[test]
    fn load_hand_written() {
        let _g = gpu_lock();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.safetensors");
        let mut data = Vec::new();
        for v in [1.5f32, -2.0, 0.25] {
            data.extend(v.to_le_bytes());
        }
        for v in [bf16::from_f32(-3.5), bf16::from_f32(1024.0)] {
            data.extend(v.to_le_bytes());
        }
        data.extend([1u8, 0]);
        let header = r#"{"__metadata__":{"format":"pt","who":"leo"},
            "w":{"dtype":"F32","shape":[3],"data_offsets":[0,12]},
            "b":{"dtype":"BF16","shape":[1,2],"data_offsets":[12,16]},
            "m":{"dtype":"BOOL","shape":[2],"data_offsets":[16,18]}}"#;
        write_raw(&path, header, &data);
        let (t, md) = load_with_metadata(&path).unwrap();
        assert_eq!(t.len(), 3);
        assert_eq!(t["w"].to_vec::<f32>().unwrap(), [1.5, -2.0, 0.25]);
        assert_eq!(t["b"].shape(), [1, 2]);
        assert_eq!(
            t["b"].to_vec::<bf16>().unwrap(),
            [bf16::from_f32(-3.5), bf16::from_f32(1024.0)]
        );
        assert_eq!(t["m"].to_vec::<bool>().unwrap(), [true, false]);
        assert_eq!(md.len(), 2);
        assert_eq!(md["who"], "leo");
        assert_eq!(load(&path).unwrap().len(), 3);
    }

    #[test]
    fn load_fp8_as_bytes() {
        let _g = gpu_lock();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fp8.safetensors");
        let header = r#"{"w":{"dtype":"F8_E4M3","shape":[2,2],"data_offsets":[0,4]},
            "s":{"dtype":"F8_E8M0","shape":[2],"data_offsets":[4,6]}}"#;
        write_raw(&path, header, &[0x38, 0x40, 0xC0, 0x7E, 127, 130]);
        let t = load(&path).unwrap();
        assert_eq!(t["w"].dtype(), Dtype::U8);
        assert_eq!(t["w"].shape(), [2, 2]);
        assert_eq!(t["w"].to_vec::<u8>().unwrap(), [0x38, 0x40, 0xC0, 0x7E]);
        assert_eq!(t["s"].dtype(), Dtype::U8);
        assert_eq!(t["s"].to_vec::<u8>().unwrap(), [127, 130]);
        let wf = crate::ops::from_fp8(&t["w"], Dtype::F32).unwrap();
        assert_eq!(wf.to_vec::<f32>().unwrap(), [1.0, 2.0, -2.0, 448.0]);
    }

    #[test]
    fn load_every_dtype() {
        let _g = gpu_lock();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("every.safetensors");
        let h: Vec<f16> = [0.5f32, -65504.0].map(f16::from_f32).to_vec();
        let b: Vec<bf16> = [1.0f32, -0.007812, 3e38].map(bf16::from_f32).to_vec();
        let mut tensors = serde_json::Map::new();
        let mut data = Vec::new();
        let mut put = |name: &str, dtype: &str, shape: &[i32], bytes: Vec<u8>| {
            let begin = data.len();
            data.extend(bytes);
            let info = serde_json::json!(
                {"dtype": dtype, "shape": shape, "data_offsets": [begin, data.len()]}
            );
            tensors.insert(name.into(), info);
        };
        put(
            "i64",
            "I64",
            &[2],
            [i64::MAX, -9].map(i64::to_le_bytes).concat(),
        );
        put(
            "u32",
            "U32",
            &[2],
            [u32::MAX, 3].map(u32::to_le_bytes).concat(),
        );
        put(
            "i32",
            "I32",
            &[3],
            [i32::MIN, -1, 5].map(i32::to_le_bytes).concat(),
        );
        put(
            "f32",
            "F32",
            &[2],
            [f32::MIN_POSITIVE, -1.25].map(f32::to_le_bytes).concat(),
        );
        put(
            "u16",
            "U16",
            &[2, 1],
            [1u16, 65535].map(u16::to_le_bytes).concat(),
        );
        put(
            "f16",
            "F16",
            &[2],
            h.iter().flat_map(|x| x.to_le_bytes()).collect(),
        );
        put(
            "bf16",
            "BF16",
            &[1, 3],
            b.iter().flat_map(|x| x.to_le_bytes()).collect(),
        );
        put("bool", "BOOL", &[3], vec![1, 0, 1]);
        put("u8", "U8", &[3], vec![0, 7, 255]);
        let header = serde_json::Value::Object(tensors).to_string();
        write_raw(&path, &header, &data);
        let l = load(&path).unwrap();
        assert_eq!(l.len(), 9);
        for (k, dt, shape) in [
            ("bool", Dtype::Bool, &[3][..]),
            ("u8", Dtype::U8, &[3]),
            ("u16", Dtype::U16, &[2, 1]),
            ("u32", Dtype::U32, &[2]),
            ("i32", Dtype::I32, &[3]),
            ("i64", Dtype::I64, &[2]),
            ("f16", Dtype::F16, &[2]),
            ("bf16", Dtype::BF16, &[1, 3]),
            ("f32", Dtype::F32, &[2]),
        ] {
            assert_eq!(l[k].dtype(), dt, "{k}");
            assert_eq!(l[k].shape(), shape, "{k}");
        }
        assert_eq!(l["bool"].to_vec::<bool>().unwrap(), [true, false, true]);
        assert_eq!(l["u8"].to_vec::<u8>().unwrap(), [0, 7, 255]);
        assert_eq!(l["u16"].to_vec::<u16>().unwrap(), [1, 65535]);
        assert_eq!(l["u32"].to_vec::<u32>().unwrap(), [u32::MAX, 3]);
        assert_eq!(l["i32"].to_vec::<i32>().unwrap(), [i32::MIN, -1, 5]);
        assert_eq!(l["i64"].to_vec::<i64>().unwrap(), [i64::MAX, -9]);
        assert_eq!(l["f16"].to_vec::<f16>().unwrap(), h);
        assert_eq!(l["bf16"].to_vec::<bf16>().unwrap(), b);
        assert_eq!(
            l["f32"].to_vec::<f32>().unwrap(),
            [f32::MIN_POSITIVE, -1.25]
        );
    }

    #[test]
    fn bad_files_are_errors() {
        let _g = gpu_lock();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.safetensors");
        let err = |p: &Path| format!("{:#}", load(p).unwrap_err());

        assert!(err(&dir.path().join("missing")).contains("missing"));
        std::fs::write(&path, b"abc").unwrap();
        assert!(err(&path).contains("header length"), "{}", err(&path));
        std::fs::write(&path, 1u64.to_le_bytes()).unwrap();
        assert!(err(&path).contains("runs past the file"));
        write_raw(&path, "not json", &[]);
        assert!(err(&path).contains("JSON"));

        let f64_header = r#"{"d":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}}"#;
        write_raw(&path, f64_header, &[0; 8]);
        assert!(
            err(&path).contains("F64 is not supported"),
            "{}",
            err(&path)
        );
        let i8_header = r#"{"d":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}}"#;
        write_raw(&path, i8_header, &[0; 1]);
        assert!(err(&path).contains("I8 is not supported"));

        // Truncated data and inconsistent offsets.
        let h = r#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
        write_raw(&path, h, &[0; 12]);
        assert!(err(&path).contains("run past the data"), "{}", err(&path));
        let h = r#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,12]}}"#;
        write_raw(&path, h, &[0; 16]);
        assert!(err(&path).contains("do not hold 16 bytes"));
        let h = r#"{"w":{"dtype":"F32","shape":[-4],"data_offsets":[0,16]}}"#;
        write_raw(&path, h, &[0; 16]);
        assert!(err(&path).contains("bad header entry"));
    }
}
