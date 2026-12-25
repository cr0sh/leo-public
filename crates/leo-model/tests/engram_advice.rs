//! The page advice of whole steps on the reduced model (GPU), counted at the system call: a plain batched step, a verify
//! of one stream and a ragged verify advise the weight and the scale pages of each Engram table row they read once, one
//! table after the other, a rollback advises nothing, and refused advice changes no output and no cache slot.

use std::ffi::CStr;
use std::path::PathBuf;

#[path = "../../leo-tp/tests/common/madvise.rs"]
mod madvise;

use leo_mlx::test::gpu_lock;
use leo_mlx::{Array, eval};
use leo_model::dspark::verify::VerifyStream;
use leo_model::fixtures::Weights;
use leo_model::{Cache, Model};
use leo_tp::Identity;

fn u32s(v: &[u32]) -> Array {
    Array::from_slice(v, &[v.len() as i32])
}

fn raw(a: &Array) -> Vec<u8> {
    leo_mlx_sys::shim::array_to_bytes(a.as_ffi()).unwrap()
}

fn slots(caches: &[Cache]) -> Vec<Vec<u8>> {
    caches
        .iter()
        .flat_map(|c| &c.layers)
        .flat_map(|l| l.slots())
        .map(|a| raw(&a))
        .collect()
}

/// The file mapped at an address.
fn mapped(address: usize) -> PathBuf {
    let mut path = [0u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
    // SAFETY: the buffer and its length; the address is only looked up.
    let n = unsafe {
        libc::proc_regionfilename(
            libc::getpid(),
            address as u64,
            path.as_mut_ptr().cast(),
            path.len() as u32,
        )
    };
    assert!(n > 0, "no file is mapped at {address:#x}");
    CStr::from_bytes_until_nul(&path)
        .unwrap()
        .to_str()
        .unwrap()
        .into()
}

/// Two fresh streams: a plain batched step, a verify of 3 rows of the first alone, on a copy of its cache, the ragged
/// verify of the same 3 rows and 2 of the second, and a rollback of the first to one row. Returns every output and the
/// caches' slots; `rows` table rows are read, and advised twice (weights, scales), per token.
fn cycle(m: &Model, rows: usize) -> Vec<Vec<u8>> {
    let comm = Identity::new(1, 2);
    let mut caches = vec![m.new_cache(), m.new_cache()];
    let (a, b) = (u32s(&[41]), u32s(&[52]));
    madvise::take();

    let mut refs: Vec<&mut Cache> = caches.iter_mut().collect();
    let logits = m.decode_batch(&[&a, &b], &mut refs, &comm).unwrap();
    let mut out = vec![raw(&logits.0)];
    assert_eq!(madvise::take().len(), 2 * 2 * rows, "a batched step");

    let drafts = [u32s(&[63, 74]), u32s(&[85])];
    let mut verify = |caches: &mut [Cache]| {
        let mut streams: Vec<VerifyStream> = caches
            .iter_mut()
            .zip(&drafts)
            .map(|(cache, drafts)| VerifyStream {
                next_main: &a,
                drafts,
                biases: &[],
                sampled: None,
                cache,
            })
            .collect();
        let verified = m.verify_batch(&mut streams, &comm).unwrap();
        for (v, _) in &verified {
            out.extend([&v.packet, &v.logprobs, &v.taps].map(raw));
        }
        (verified, madvise::take())
    };
    let mut alone = [caches[0].clone()];
    let (_, one) = verify(&mut alone);
    let (verified, both) = verify(&mut caches);
    assert_eq!(both.len(), 2 * 5 * rows, "a ragged verify");
    // One table after the other, the first Engram layer's first; of each every row's weights, then every row's scales.
    let tables = leo_model::engram_tables(&m.cfg).unwrap();
    let per_table = 5 * rows / tables.len();
    for ((file, _), calls) in tables.iter().zip(both.chunks(2 * per_table)) {
        let file = file.canonicalize().unwrap();
        assert!(calls.iter().all(|&(at, _)| mapped(at) == file), "{file:?}");
    }
    // Alone, the first stream asks for exactly its own rows, in the same order.
    let own: Vec<_> = both
        .chunks(per_table)
        .flat_map(|calls| &calls[..3 * per_table / 5])
        .copied()
        .collect();
    assert_eq!(one.len(), own.len(), "a verify of one stream");
    assert!(one == own, "a verify of one stream: other rows or order");

    let (_, stash) = verified.into_iter().next().unwrap();
    m.rollback(&mut caches[0], stash, 0).unwrap();
    eval(&[&caches[0].layers[0].history]).unwrap();
    assert_eq!(madvise::take(), [], "a rollback");
    out.extend(slots(&caches));
    out.extend(slots(&alone));
    out
}

#[test]
fn steps_advise_each_row_once_and_rollbacks_none() {
    let _g = gpu_lock();
    let m = Weights::reduced().unwrap().model(1).unwrap();
    let t = &m.cfg.text_config;
    let rows = t.engram_layer_ids.len() * (t.engram_max_ngram_size - 1) * t.engram_n_heads;
    let want = cycle(&m, rows);
    madvise::refuse(true);
    let got = cycle(&m, rows);
    madvise::refuse(false);
    assert!(got == want, "refused advice changed an output");
}
