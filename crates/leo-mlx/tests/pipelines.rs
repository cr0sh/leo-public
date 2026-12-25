//! The pipeline recorder (`leo_mlx::test::pipelines_record`), in a process of its own: it takes MLX's encode hook.

use leo_mlx::pipelines::collect;
use leo_mlx::test::{gpu_lock, pipelines_new, pipelines_record};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, TArg, async_eval, eval, ops};

fn kernel(name: &str, header: &str) -> MetalKernel {
    let source = "uint i = thread_position_in_grid.x; y[i] = x[i] * BY;";
    MetalKernel::new(name, &["x"], &["y"], source, header, true, false).unwrap()
}

/// `n` values times `BY`, lazy.
fn scaled(k: &MetalKernel, x: &Array, by: i32) -> Array {
    let n = x.shape()[0];
    let call = KernelCall {
        inputs: &[x],
        template: &[("BY", TArg::Int(by))],
        grid: [n as u32, 1, 1],
        threadgroup: [1, 1, 1],
        out_shapes: &[&[n]],
        out_dtypes: &[Dtype::F32],
        init_value: None,
    };
    k.call(&call).unwrap().remove(0)
}

/// The kernels first selected by `n` values times `BY`, by the names MLX keeps them under.
fn run(k: &MetalKernel, n: i32, by: i32) -> Vec<String> {
    let x = Array::from_slice(&vec![2.0f32; n as usize], &[n]);
    let y = scaled(k, &x, by);
    eval(&[&y]).unwrap();
    assert_eq!(
        y.to_vec::<f32>().unwrap(),
        vec![2.0 * by as f32; n as usize]
    );
    let new = pipelines_new();
    assert!(
        new.iter()
            .all(|p| p.primitive == "CustomKernel" && p.ms > 0.0),
        "{new:?}"
    );
    new.into_iter().map(|p| p.name).collect()
}

/// A custom kernel's pipeline is new once per template value and per way an input is bound (fewer than 8 elements: as a
/// constant), whatever else its shapes are; MLX's own pipelines are recorded too.
#[test]
fn records_each_pipeline_once() {
    let _g = gpu_lock();
    pipelines_record().unwrap();
    pipelines_record().unwrap(); // its own hook is no conflict
    let k = kernel("leo_test_scale", "");
    let name = |by: i32, small: &str| {
        vec![format!(
            "custom_kernel_leo_test_scale_2_BY_{by}_float{small}_float"
        )]
    };
    assert_eq!(run(&k, 16, 3), name(3, ""));
    assert!(run(&k, 16, 3).is_empty());
    assert!(run(&k, 32, 3).is_empty());
    assert_eq!(run(&k, 16, 4), name(4, ""));
    assert_eq!(run(&k, 4, 3), name(3, "c"));

    let x = Array::from_slice(&[4.0f32; 16], &[16]);
    eval(&[&ops::sqrt(&x).unwrap()]).unwrap();
    let new = pipelines_new();
    assert_eq!(new.len(), 1, "{new:?}");
    assert_eq!(new[0].primitive, "Sqrt");
}

/// What [`collect`] takes from graphs that never run is what running them needs: after the build, by MLX or on
/// threads of its own, the same calls select nothing new and give their values. Were MLX's names for the library or
/// the function formed otherwise here than where it encodes a kernel, the calls would build a second pipeline and be
/// seen.
#[test]
fn a_built_pipeline_is_the_one_a_call_selects() {
    let _g = gpu_lock();
    pipelines_record().unwrap();
    for threads in [0, 3] {
        let k = kernel(&format!("leo_test_built_{threads}"), "");
        let list = collect(|| {
            for by in 2..6 {
                for n in [4, 16, 32] {
                    let y = scaled(&k, &ops::zeros(&[n], Dtype::F32)?, by);
                    // on the way as serving does it: neither runs anything
                    async_eval(&[&y])?;
                    eval(&[&y])?;
                    assert!(!y.is_available());
                    assert!(y.to_vec::<f32>().is_err());
                }
            }
            Ok(())
        })
        .unwrap();
        // 4 values, and an input of 4 elements bound otherwise than one of 16 or 32
        assert_eq!(list.len(), 8);
        pipelines_new();
        list.build(threads).unwrap();
        for by in 2..6 {
            for n in [4, 16, 32] {
                assert_eq!(run(&k, n, by), Vec::<String>::new(), "{threads} threads");
            }
        }
        assert_eq!(run(&k, 16, 6).len(), 1, "a value not collected");
    }
}

/// MLX's own operations are run by the build, on zeros in place of a kernel's output, so that the real call selects
/// nothing new; the collected graph itself stays as it was, and computes the real values.
#[test]
fn a_build_runs_the_operations_of_a_graph() {
    let _g = gpu_lock();
    pipelines_record().unwrap();
    let k = kernel("leo_test_operations", "");
    let weights = Array::from_slice(&[0.5f32; 24], &[3, 8]);
    let graph = || {
        let y = scaled(&k, &Array::from_slice(&[2.0f32; 8], &[8]), 5);
        // a view of a kernel's output, a product with a computed array, a reduction and a selection by index
        let part = ops::slice(&y, &[2], &[4], &[1]).unwrap();
        let product = ops::matmul(&weights, &y).unwrap();
        let sum = ops::logsumexp(&product, 0, false).unwrap();
        let first = ops::argmax(&product, 0, false).unwrap();
        let picked = ops::take(&product, &first, 0).unwrap();
        [ops::exp(&part).unwrap(), sum, picked]
    };
    let mut kept = None;
    let list = collect(|| {
        for _ in 0..2 {
            let out = graph();
            eval(&out.iter().collect::<Vec<_>>())?;
            kept = Some(out);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(list.len(), 1);
    assert!(
        (5..12).contains(&list.operations()),
        "{}",
        list.operations()
    );
    pipelines_new();
    list.build(0).unwrap();
    assert_eq!(pipelines_new(), vec![], "a build's own uses are not new");
    for out in [graph(), kept.unwrap()] {
        eval(&out.iter().collect::<Vec<_>>()).unwrap();
        let read = |a: &Array| a.to_vec::<f32>().unwrap();
        assert!((read(&out[0])[1] / 10f32.exp() - 1.0).abs() < 1e-6);
        assert_eq!(read(&out[2]), vec![40.0]);
        let new = pipelines_new();
        assert!(new.is_empty(), "{new:?}");
    }
}

/// The scope ends with its closure, also when that fails or panics, and does not nest.
#[test]
fn collecting_ends_with_its_closure() {
    let _g = gpu_lock();
    let runs = || {
        let y = ops::sqrt(&Array::from_slice(&[4.0f32; 8], &[8])).unwrap();
        eval(&[&y]).unwrap();
        y.is_available()
    };
    assert!(collect(|| anyhow::bail!("no")).is_err());
    assert!(runs());
    assert!(std::panic::catch_unwind(|| collect(|| panic!("no"))).is_err());
    assert!(runs());
    let nested = collect(|| collect(|| Ok(())).map(|_| ()));
    assert!(nested.is_err());
    assert!(runs());
    let list = collect(|| {
        // another thread computes as ever
        assert!(std::thread::scope(|s| s.spawn(runs).join().unwrap()));
        Ok(())
    })
    .unwrap();
    assert!(list.is_empty());
    assert!(runs());
}

/// A pipeline compiled on the device beside MLX is in the system's cache when MLX builds it, in the same process: MLX's
/// builds take a small part of the compile time. The source is new in every run.
#[test]
fn threads_leave_mlx_the_cached_compile() {
    let _g = gpu_lock();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();
    let header = format!(
        "// {}\nconstant int leo_salt = {};\n",
        now.as_nanos(),
        now.subsec_nanos()
    );
    let k = kernel("leo_test_threads", &header);
    let list = collect(|| {
        let x = ops::zeros(&[16], Dtype::F32)?;
        for by in 0..12 {
            scaled(&k, &x, by);
        }
        Ok(())
    })
    .unwrap();
    let took = list.build(4).unwrap();
    println!("12 kernels: {took:?}");
    assert!(took.mlx_ms * 3.0 < took.compile_ms, "{took:?}");
}
