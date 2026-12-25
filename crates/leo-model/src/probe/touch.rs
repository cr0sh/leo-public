//! A look-ahead read: one word of every `stride` bytes of some weights. It brings their cache lines in and computes
//! nothing.

use std::{cell::RefCell, collections::HashMap};

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, TArg};

/// `groups` threadgroups of `threads` threads, a word every `stride` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Launch {
    pub groups: u32,
    pub threads: u32,
    pub stride: u32,
}

/// The launch of `probe decode-ops --touch`.
pub const LOOKAHEAD: Launch = Launch {
    groups: 64,
    threads: 256,
    stride: 128,
};
thread_local! {
    /// By the numbers of arrays and of arrays only waited for.
    static KERNELS: RefCell<HashMap<(usize, usize), MetalKernel>> = RefCell::new(HashMap::new());
}

/// Words read of an array: the first of every `stride` bytes.
fn words(a: &Array, stride: u32) -> Result<u32> {
    let shape = a.shape();
    let bytes = shape.iter().fold(a.dtype().size(), |n, &d| n * d as usize);
    ensure!(bytes >= 4, "a touch of {bytes} bytes");
    Ok(u32::try_from((bytes - 4) / stride as usize + 1)?)
}

/// The touch of `arrays` (row-contiguous), after `deps`, which are only bound; without `load` the same dispatch reads nothing. The output, a
/// sum per SIMD group u32 [groups · threads / 32], depends on every word read.
pub fn touch(arrays: &[Array], at: Launch, deps: &[&Array], load: bool) -> Result<Array> {
    ensure!(
        at.threads.is_multiple_of(32) && at.stride.is_multiple_of(4) && at.stride > 0,
        "{at:?}"
    );
    let mut counts = arrays
        .iter()
        .map(|a| if load { words(a, at.stride) } else { Ok(0) })
        .collect::<Result<Vec<_>>>()?;
    // MLX binds arrays shorter than eight elements in the constant space.
    counts.resize(counts.len().max(8), 0);
    let counts = Array::from_slice(&counts, &[i32::try_from(counts.len())?]);
    KERNELS.with(|cache| {
        let mut cache = cache.borrow_mut();
        let n = arrays.len();
        let key = (n, deps.len());
        if let std::collections::hash_map::Entry::Vacant(entry) = cache.entry(key) {
            let names = (0..deps.len()).map(|i| format!("dep{i}"));
            let names = names.chain((0..n).map(|i| format!("src{i}"))).collect::<Vec<_>>();
            let inputs = ["counts"]
                .into_iter()
                .chain(names.iter().map(String::as_str))
                .collect::<Vec<_>>();
            let mut source =
                "uint tid = thread_position_in_grid.x, n = threads_per_grid.x, acc = 0;\n".to_owned();
            for i in 0..n {
                source.push_str(&format!(
                    "for (uint i = tid; i < counts[{i}]; i += n)
                        acc += *(const device uint*)((const device uchar*)src{i} + size_t(i) * STRIDE);\n"
                ));
            }
            source.push_str(
                "acc = simd_sum(acc);\nif (thread_index_in_simdgroup == 0) out[tid / 32] = acc;\n",
            );
            let name = format!("leo_probe_touch_{n}_{}", deps.len());
            // Not made row-contiguous: the `deps` are only bound.
            let kernel = MetalKernel::new(&name, &inputs, &["out"], &source, "", false, false)?;
            entry.insert(kernel);
        }
        let inputs = [&counts]
            .into_iter()
            .chain(deps.iter().copied())
            .chain(arrays)
            .collect::<Vec<_>>();
        let threads = at.groups * at.threads;
        cache[&key]
            .build_untapped(&KernelCall {
                inputs: &inputs,
                template: &[("STRIDE", TArg::Int(at.stride as i32))],
                grid: [threads, 1, 1],
                threadgroup: [at.threads, 1, 1],
                out_shapes: &[&[(threads / 32) as i32]],
                out_dtypes: &[Dtype::U32],
                init_value: None,
            })?
            .pop()
            .context("no touch output")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_word_per_stride() {
        let _gpu = leo_mlx::test::gpu_lock();
        let words = (0..5000u32)
            .map(|i| i.wrapping_mul(0x9e37_79b9))
            .collect::<Vec<_>>();
        let bytes = (0..700).map(|i| (i % 251) as u8).collect::<Vec<_>>();
        let arrays = [
            Array::from_slice(&words, &[50, 100]),
            Array::from_slice(&bytes, &[700]),
        ];
        let dep = Array::from_slice(&[1.0f32; 8], &[8]);
        for (stride, groups) in [(128, 1), (128, 5), (256, 3)] {
            let at = Launch {
                groups,
                threads: 64,
                stride,
            };
            let step = stride as usize;
            let want = words.iter().step_by(step / 4).copied().chain(
                (0..bytes.len() - 3)
                    .step_by(step)
                    .map(|i| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap())),
            );
            let want = want.fold(0, u32::wrapping_add);
            for (load, want) in [(true, want), (false, 0)] {
                let out = touch(&arrays, at, &[&dep], load).unwrap();
                let sums = out.to_vec::<u32>().unwrap();
                assert_eq!(sums.len() as u32, 2 * groups);
                assert_eq!(sums.into_iter().fold(0, u32::wrapping_add), want, "{at:?}");
            }
        }
    }
}
