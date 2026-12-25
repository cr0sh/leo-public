//! Dequantizers (hand-computed values) and `Cache::compare` / `digest` on known perturbations of a
//! reduced-model snapshot (`refs` in tests/refs.lock).

use leo_mlx::Array;
use leo_model::cache::{INDEX_PACKING, KV_PACKING, WINDOW_PACKING};
use leo_model::compare::{Thresholds, e4m3, e8m0, fp4};
use leo_model::fixtures::bundle;
use leo_model::{Cache, Config};

#[test]
fn e4m3_values() {
    assert_eq!(e4m3(0x38), 1.0);
    assert_eq!(e4m3(0xb8), -1.0);
    assert_eq!(e4m3(0x40), 2.0);
    assert_eq!(e4m3(0x3c), 1.5);
    assert_eq!(e4m3(0x7e), 448.0);
    assert_eq!(e4m3(0x08), 2f32.powi(-6)); // smallest normal
    assert_eq!(e4m3(0x01), 2f32.powi(-9)); // smallest subnormal
    assert_eq!(e4m3(0x07), 7.0 * 2f32.powi(-9));
    assert_eq!(e4m3(0x00), 0.0);
    assert!(e4m3(0x7f).is_nan() && e4m3(0xff).is_nan());
}

#[test]
fn e8m0_values() {
    assert_eq!(e8m0(127), 1.0);
    assert_eq!(e8m0(128), 2.0);
    assert_eq!(e8m0(120), 2f32.powi(-7));
    assert_eq!(e8m0(1), 2f32.powi(-126));
    assert_eq!(e8m0(254), 2f32.powi(127));
    assert_eq!(e8m0(0), 0.0);
    assert_eq!(e8m0(255), f32::INFINITY);
}

#[test]
fn fp4_values() {
    let levels = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    for (c, l) in levels.iter().enumerate() {
        assert_eq!(fp4(c as u8), *l);
        assert_eq!(fp4(c as u8 | 8), -l);
    }
    assert_eq!(fp4(0b1011), -1.5);
    assert_eq!(fp4(0b1101), -3.0);
}

#[test]
fn packed_rows() {
    assert_eq!(WINDOW_PACKING.row_bytes(512), 528);
    assert_eq!(KV_PACKING.row_bytes(512), 288);
    assert_eq!(INDEX_PACKING.row_bytes(128), 68);

    // KV: fp4, low nibble first, e4m3 scales per 16 values.
    let mut row = vec![0x21u8; 256]; // codes 1 (0.5) then 2 (1.0)
    row[8] = 0xb7; // values 16, 17: code 7 (6.0), code 0b1011 (-1.5)
    row.push(0x38); // group 0 scale 1.0
    row.extend(std::iter::repeat_n(0x40, 31)); // 2.0
    let v = KV_PACKING.dequantize(&row, 288);
    assert_eq!(v.len(), 512);
    assert_eq!(&v[..2], &[0.5, 1.0]);
    assert_eq!(&v[14..18], &[0.5, 1.0, 12.0, -3.0]);
    assert_eq!(v[511], 2.0);

    // Index: fp4, E8M0 scales per 32 values; two rows.
    let mut rows = vec![];
    for scale in [127u8, 125] {
        rows.extend(std::iter::repeat_n(0x9fu8, 64)); // codes 0xf (-6.0), 0x9 (-0.5)
        rows.extend([scale, 128, 129, 0]);
    }
    let v = INDEX_PACKING.dequantize(&rows, 68);
    assert_eq!(v.len(), 256);
    assert_eq!(&v[..2], &[-6.0, -0.5]);
    assert_eq!(&v[32..34], &[-12.0, -1.0]);
    assert_eq!(&v[64..66], &[-24.0, -2.0]);
    assert_eq!(&v[96..98], &[-0.0, -0.0]);
    assert_eq!(&v[128..130], &[-1.5, -0.125]);

    // Window: fp8 e4m3 values, E8M0 scales per 32 values.
    let mut row: Vec<u8> = (0..512)
        .map(|i| if i % 2 == 0 { 0x38 } else { 0xc0 })
        .collect();
    row.extend((0..16).map(|g| 120 + g as u8));
    let v = WINDOW_PACKING.dequantize(&row, 528);
    assert_eq!(&v[..2], &[2f32.powi(-7), -2.0 * 2f32.powi(-7)]);
    assert_eq!(&v[480..482], &[2f32.powi(8), -2f32.powi(9)]);
}

/// The bytes of `a` with `f` applied, as a new array of the same shape (U8, I32 or I64).
fn edit<T: leo_mlx::Element>(a: &Array, f: impl FnOnce(&mut Vec<T>)) -> Array {
    let mut v = a.to_vec::<T>().unwrap();
    f(&mut v);
    Array::from_slice(&v, &a.shape())
}

#[test]
fn compare_perturbations() {
    let _g = leo_mlx::test::gpu_lock();
    let cfg = Config::from_dir(&leo_paths::reduced_model()).unwrap();
    let base = Cache::load_with(&bundle("refs").file("s3/prefill.safetensors"), &cfg).unwrap();
    let digest = base.digest();
    let t = Thresholds::default();

    let same = base.compare(&base.clone());
    assert!(same.passes(t), "{same}");
    assert_eq!(same.slots.len(), 40 * 7);
    for s in &same.slots {
        assert!(
            s.shape_equal && s.bytes_equal_frac == 1.0 && s.rel_l2 == 0.0,
            "{s:?}"
        );
        assert_eq!(s.int_equal, matches!(s.slot, 0 | 6).then_some(true));
    }
    let report = |c: &Cache, layer: usize, slot: usize| {
        let r = c.compare(&base);
        let bad: Vec<_> = r
            .slots
            .iter()
            .filter(|s| s.rel_l2 != 0.0 || s.bytes_equal_frac != 1.0 || !s.shape_equal)
            .map(|s| (s.layer, s.slot))
            .collect();
        assert_eq!(bad, vec![(layer, slot)], "{r}");
        assert_ne!(c.digest(), digest);
        (r.clone(), r.slots[layer * 7 + slot].clone())
    };

    // One value byte of a compressed KV row: few bytes differ, a small error.
    let mut c = base.clone();
    let kv = edit::<u8>(c.layers[20].kv.view(), |v| v[5 * 288 + 3] ^= 0x01);
    c.layers[20].kv.set(kv);
    let (r, s) = report(&c, 20, 2);
    assert!(
        s.bytes_equal_frac < 1.0 && s.bytes_equal_frac > 0.9999,
        "{s:?}"
    );
    assert!(s.rel_l2 > 0.0 && s.rel_l2 < 1e-3, "{s:?}");
    assert!(r.passes(t), "{r}");

    // An E8M0 scale byte of an index key row: x256 on one group, a large error.
    let mut c = base.clone();
    let index_k = edit::<u8>(c.layers[20].index_k.view(), |v| v[64] += 8);
    c.layers[20].index_k.set(index_k);
    let (r, s) = report(&c, 20, 3);
    assert!(s.rel_l2 > 1e-2, "{s:?}");
    assert!(!r.passes(t));
    assert_eq!((r.worst().unwrap().layer, r.worst().unwrap().slot), (20, 3));
    assert!(r.to_string().contains("! layer 20 slot 3"), "{r}");

    // Offset + 1.
    let mut c = base.clone();
    c.layers[5].offset += 1;
    let (r, s) = report(&c, 5, 0);
    assert_eq!(s.int_equal, Some(false));
    assert!(!r.passes(t));
    assert!(r.to_string().contains("ints DIFFER"), "{r}");

    // Engram history changed.
    let mut c = base.clone();
    c.layers[0].history = edit::<i64>(&c.layers[0].history, |v| v[1] += 1);
    let (r, s) = report(&c, 0, 6);
    assert_eq!(s.int_equal, Some(false));
    assert!(!r.passes(t));

    // One row fewer: a shape mismatch.
    let mut c = base.clone();
    let rows = c.layers[8].kv.rows();
    c.layers[8].kv.truncate(rows - 1).unwrap();
    let (r, s) = report(&c, 8, 2);
    assert!(!s.shape_equal && s.rel_l2.is_infinite());
    assert!(!r.passes(t));
    assert!(r.to_string().contains("vs U8 [1, 549, 288]"), "{r}");

    // Fewer layers.
    let mut c = base.clone();
    c.layers.pop();
    let r = c.compare(&base);
    assert_eq!(r.layers, (39, 40));
    assert!(!r.passes(t));
}
