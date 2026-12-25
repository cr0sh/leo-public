//! The two-rank collective: JACCL for prefill-sized sums and gathers, TpAllSum (GPU-stream RDMA, one UC QP per link)
//! for decode partials and window kernels, and its link keep-alive. TpAllSum takes the launch's RDMA devices
//! (`MLX_IBV_DEVICES`, as JACCL): one link each, with JACCL's QP 3 QPs per device, all a device allows (one runtime
//! launch at a time).

use std::sync::OnceLock;

use anyhow::{Context, Result, anyhow, bail, ensure};
use cxx::UniquePtr;
use leo_mlx::{Array, ops, tap};
use leo_mlx_sys::tp as ffi;
use sha2::{Digest, Sha256};

use crate::{Collective, WindowCtx, tpc};

/// The transport's settings. Both ranks must agree on nbytes and keep-alive on/off.
#[derive(Clone, Debug)]
pub struct TpConfig {
    /// Rank 0's en4 IPv4 (leo.toml): rank 1 connects its TCP control connection there; rank 0 listens.
    pub rank0_addr: String,
    pub port: u16,
    /// Payload bytes of one decode partial (one message), e.g. dim * 2 for a bf16 [dim] partial.
    pub nbytes: u32,
    /// Poll bound of every GPU spin (about 3.7e6 polls/s, measured 2026-12-05).
    pub maxpolls: u32,
    /// Host watchdog: a pending sum with no progress this long aborts.
    pub watchdog_ms: f64,
    pub boot_timeout_s: f64,
    /// Link keep-alive period between sums (0 = off; it takes the third QP).
    pub keepalive_us: f64,
}

impl TpConfig {
    /// The defaults: port 18541, 6e6 polls (about 1.6 s), 5 s watchdog, 120 s boot timeout, 20 us keep-alive.
    pub fn new(rank0_addr: &str, nbytes: u32) -> Self {
        Self {
            rank0_addr: rank0_addr.to_string(),
            port: 18541,
            nbytes,
            maxpolls: 6_000_000,
            watchdog_ms: 5000.0,
            boot_timeout_s: 120.0,
            keepalive_us: 20.0,
        }
    }
}

/// One rank of the two-rank group. TpAllSum's transport is process-wide: one `Tp` per process (dropping it ends
/// the transport; a second `init` in the same process fails).
pub struct Tp {
    group: UniquePtr<ffi::Group>,
    rank: usize,
    size: usize,
    /// `TpConfig::nbytes`: bytes of one message.
    nbytes: u32,
    /// TpAllSum's RDMA devices to the peer (link 0 first).
    devices: Vec<String>,
}

// SAFETY: the group is an immutable handle; JACCL and the transport are thread-safe except evaluation order, which
// the caller keeps on one thread (cpp/tp/transport.h).
unsafe impl Send for Tp {}

impl Tp {
    /// JACCL from the launcher's environment (leoctl run sets it as mlx.launch does), then the transport (blocks
    /// until the peer is there; both ranks call it) on the devices `MLX_IBV_DEVICES` lists between this rank and its
    /// peer, one link each (`rdma_en4,rdma_en3`: two; one device: one). TpAllSum is point-to-point: the group must
    /// have 2 ranks.
    pub fn init(c: &TpConfig) -> Result<Self> {
        let group = ffi::jaccl_init()?;
        let rank = usize::try_from(ffi::group_rank(&group))?;
        let size = usize::try_from(ffi::group_size(&group))?;
        ensure!(
            size == 2,
            "TpAllSum is a 2-rank collective: JACCL group of {size}"
        );
        let path = std::env::var("MLX_IBV_DEVICES")
            .context("MLX_IBV_DEVICES is not set (leoctl run sets it)")?;
        let json = std::fs::read_to_string(&path).with_context(|| format!("reading {path}"))?;
        let devices = ibv_devices(&json, rank, 1 - rank)
            .with_context(|| format!("MLX_IBV_DEVICES {path}"))?;
        crate::window::jit_prefix_sha()?;
        load_metallib()?;
        ffi::tp_init(&ffi::TpInit {
            rank: rank as i32,
            peer: if rank == 0 {
                String::new()
            } else {
                c.rank0_addr.clone()
            },
            port: i32::from(c.port),
            nbytes: c.nbytes,
            maxpolls: c.maxpolls,
            watchdog_ms: c.watchdog_ms,
            boot_timeout_s: c.boot_timeout_s,
            keepalive_us: c.keepalive_us,
            devices: devices.clone(),
        })?;
        Ok(Self {
            group,
            rank,
            size,
            nbytes: c.nbytes,
            devices,
        })
    }

    /// Fails the transport now (`Context::abort`): every spin on this rank leaves, the reason is logged and the
    /// peer is told.
    pub fn abort(&self, why: &str) -> Result<()> {
        Ok(ffi::tp_abort(why)?)
    }

    /// The transport's counters and latency histograms (stats JSON).
    pub fn stats_json(&self) -> Result<String> {
        Ok(ffi::tp_stats_json()?)
    }

    /// TpAllSum's RDMA devices, one per link (link 0 first).
    pub fn devices(&self) -> &[String] {
        &self.devices
    }

    /// Messages encoded so far on `link` (its last seq).
    pub fn encoded(&self, link: u32) -> Result<u32> {
        Ok(ffi::tp_encoded(link)?)
    }

    /// Failure test: `link`'s proxy stops serving doorbells from `seq` on, as a hung peer would.
    pub fn inject_hang(&self, link: u32, seq: u32) -> Result<()> {
        Ok(ffi::tp_inject_hang(link, seq)?)
    }

    /// Failure test: `link`'s proxy serves doorbell `seq` but never posts it, as a message lost on the wire.
    pub fn inject_drop(&self, link: u32, seq: u32) -> Result<()> {
        Ok(ffi::tp_inject_drop(link, seq)?)
    }
}

impl Drop for Tp {
    /// The orderly end: the last sends complete (bounded), then the peer is told.
    fn drop(&mut self) {
        ffi::tp_shutdown();
    }
}

impl Collective for Tp {
    fn rank(&self) -> usize {
        self.rank
    }

    fn size(&self) -> usize {
        self.size
    }

    /// TpAllSum: x + the peer's x, x being messages of `TpConfig::nbytes` (bf16, f16 or f32 rows), a fresh
    /// row-contiguous kernel output up to 8 messages. Up to `tpc::MAX_MSGS` (32) messages go in one dispatch; more are
    /// summed in dispatches of at most that many (`sum_in_dispatches`). On two links a dispatch of at least
    /// [`dense_min`] rows sends its first [`split`] rows LL on link 0 and the others raw (dense) on link 1
    /// (cpp/tp/tpc_shared.h); otherwise every row goes LL on link 0.
    fn sum_partial(&self, x: &Array) -> Result<Array> {
        tap::collective("sum_partial", x, |x| {
            sum_in_dispatches(x, self.nbytes, |x| {
                Ok(Array::from_ffi(ffi::tp_all_sum(x.as_ffi())?))
            })
        })
    }

    fn all_sum(&self, x: &Array) -> Result<Array> {
        Ok(Array::from_ffi(ffi::group_all_sum(
            x.as_ffi(),
            &self.group,
        )?))
    }

    fn all_gather(&self, x: &Array) -> Result<Array> {
        tap::collective("all_gather", x, |x| {
            Ok(Array::from_ffi(ffi::group_all_gather(
                x.as_ffi(),
                &self.group,
            )?))
        })
    }

    fn window(&self) -> WindowCtx {
        WindowCtx::Transport
    }

    /// Fails with the abort reason once a spin timed out or the transport aborted.
    fn check(&self) -> Result<()> {
        Ok(ffi::tp_check()?)
    }
}

/// Loads TpAllSum's embedded metallib into MLX once per process (before any TpAllSum kernel): written
/// content-addressed to `$TMPDIR/leo-tpc-<sha256>/tpc_kernels.metallib` (MLX loads metallibs from files), then
/// handed to `tp_load_metallib`.
pub(crate) fn load_metallib() -> Result<()> {
    static LOADED: OnceLock<std::result::Result<(), String>> = OnceLock::new();
    LOADED
        .get_or_init(|| {
            let load = || -> Result<()> {
                let sha = hex::encode(Sha256::digest(ffi::TPC_METALLIB));
                let dir = std::env::temp_dir().join(format!("leo-tpc-{sha}"));
                let path = dir.join(ffi::METALLIB);
                if std::fs::read(&path).ok().as_deref() != Some(ffi::TPC_METALLIB) {
                    std::fs::create_dir_all(&dir)?;
                    // write, then rename: a concurrent process never loads half a file
                    let tmp = dir.join(format!("{}.{}", ffi::METALLIB, std::process::id()));
                    std::fs::write(&tmp, ffi::TPC_METALLIB)?;
                    std::fs::rename(&tmp, &path)?;
                }
                let dir = dir
                    .to_str()
                    .ok_or_else(|| anyhow!("temp dir is not UTF-8"))?;
                ffi::tp_load_metallib(dir).with_context(|| format!("loading {}", path.display()))
            };
            load().map_err(|e| format!("{e:#}"))
        })
        .clone()
        .map_err(|e| anyhow!("TpAllSum metallib: {e}"))
}

/// The rows from which a TpAllSum dispatch on two links is split: `TPC_DENSE_MIN`.
pub fn dense_min() -> u32 {
    ffi::tp_dense_min()
}

/// The rows of a `msgs`-row TpAllSum dispatch that go LL to link 0 with `links` links, the rest dense to link 1
/// (`tpc_split`): all of them below [`dense_min`] rows or with one link, else round(msgs * 2 / 5) (measured on two
/// Macs, docs/kernels.md "TpAllSum on two links").
pub fn split(msgs: u32, links: u32) -> u32 {
    ffi::tp_split(msgs, links)
}

/// TpAllSum's devices from the `MLX_IBV_DEVICES` file (JACCL's n×n matrix: null on the diagonal, a device or a list
/// of devices elsewhere): the cell from `rank` to `peer`, 1 or 2 distinct devices, link 0 first.
pub fn ibv_devices(json: &str, rank: usize, peer: usize) -> Result<Vec<String>> {
    let m: serde_json::Value = serde_json::from_str(json).context("not JSON")?;
    let rows = m.as_array().context("not an array of rows")?;
    ensure!(
        rows.iter()
            .all(|r| r.as_array().is_some_and(|r| r.len() == rows.len())),
        "not an n×n matrix"
    );
    let cell = m
        .get(rank)
        .and_then(|row| row.get(peer))
        .with_context(|| format!("no cell [{rank}][{peer}]"))?;
    let devices: Vec<String> = match cell {
        serde_json::Value::String(d) => vec![d.clone()],
        serde_json::Value::Array(ds) => ds
            .iter()
            .map(|d| {
                d.as_str()
                    .map(str::to_string)
                    .context("a device name is not a string")
            })
            .collect::<Result<_>>()?,
        other => bail!("cell [{rank}][{peer}] is {other}, not a device or a list of devices"),
    };
    ensure!(
        (1..=2).contains(&devices.len()) && devices.iter().all(|d| !d.is_empty()),
        "cell [{rank}][{peer}]: 1 or 2 devices, got {devices:?}"
    );
    ensure!(
        devices.len() == 1 || devices[0] != devices[1],
        "cell [{rank}][{peer}]: a device is listed twice"
    );
    Ok(devices)
}
/// Messages a payload may have to go to its dispatch as it is (a fresh row-contiguous kernel output, as decode's and
/// narrow verify blocks' partials are, which a copy node would only cost); a wider payload is made row-contiguous first.
const AS_IS_MSGS: usize = 8;

/// `sum` (one TpAllSum dispatch) over x of whole messages of `nbytes` bytes: x itself when it holds at most
/// [`AS_IS_MSGS`] messages (or is no whole number of them: `sum` refuses it); else x made row-contiguous (no copy when
/// it is) when it holds at most `tpc::MAX_MSGS`; else consecutive groups of `MAX_MSGS` messages (the last one shorter),
/// each a row-contiguous copy, summed one dispatch each in order and joined. The sum is elementwise, so this is exactly
/// the one sum of x. Each dispatch takes as many sequence numbers as it has messages, at most `MAX_MSGS`, so the send
/// ring holds 4 dispatches in flight (transport.h `ns`).
#[doc(hidden)]
pub fn sum_in_dispatches(
    x: &Array,
    nbytes: u32,
    mut sum: impl FnMut(&Array) -> Result<Array>,
) -> Result<Array> {
    let shape = x.shape();
    let elems: usize = shape.iter().map(|&d| d as usize).product();
    let bytes = elems * x.dtype().size();
    let per = nbytes as usize;
    let max = tpc::MAX_MSGS as usize;
    if per == 0 || !bytes.is_multiple_of(per) || bytes / per <= AS_IS_MSGS {
        return sum(x);
    }
    let msgs = bytes / per;
    if msgs <= max {
        return sum(&ops::contiguous(x)?);
    }
    let rows = ops::reshape(x, &[msgs as i32, -1])?;
    let cuts: Vec<i32> = (max..msgs).step_by(max).map(|c| c as i32).collect();
    let parts = ops::split_at(&rows, &cuts, 0)?
        .iter()
        .map(|p| sum(&ops::contiguous(p)?))
        .collect::<Result<Vec<_>>>()?;
    let parts: Vec<&Array> = parts.iter().collect();
    ops::reshape(&ops::concatenate(&parts, 0)?, &shape)
}

#[cfg(test)]
mod tests {
    use leo_mlx::{Array, Dtype, eval, ops};

    use super::{dense_min, ibv_devices, split, sum_in_dispatches};

    /// A recording collective's sum: counts each dispatch's messages and returns x + x (bf16, exact), which a
    /// split that moved or dropped a row would not reproduce.
    fn record(x: &Array, nbytes: u32, seen: &mut Vec<usize>) -> Array {
        sum_in_dispatches(x, nbytes, |p| {
            let n: usize = p.shape().iter().map(|&d| d as usize).product();
            seen.push(n * p.dtype().size() / nbytes as usize);
            ops::add(p, p)
        })
        .unwrap()
    }

    #[test]
    fn splits_sums_into_dispatches_of_at_most_32_messages() {
        let _gpu = leo_mlx::test::gpu_lock();
        let dim = 96usize;
        for (rows, want) in [
            (1, vec![1]),
            (5, vec![5]),
            (8, vec![8]),
            (9, vec![9]),
            (30, vec![30]),
            (32, vec![32]),
            (33, vec![32, 1]),
            (70, vec![32, 32, 6]),
        ] {
            let v: Vec<f32> = (0..rows * dim).map(|i| (i % 251) as f32 - 125.0).collect();
            let x = ops::astype(
                &Array::from_slice(&v, &[rows as i32, dim as i32]),
                Dtype::BF16,
            )
            .unwrap();
            let mut seen = Vec::new();
            let y = record(&x, (dim * 2) as u32, &mut seen);
            assert_eq!(seen, want, "{rows} rows");
            assert_eq!(y.shape(), x.shape());
            let want_y = ops::add(&x, &x).unwrap();
            let (y, want_y) = (
                ops::astype(&y, Dtype::F32).unwrap(),
                ops::astype(&want_y, Dtype::F32).unwrap(),
            );
            eval(&[&y, &want_y]).unwrap();
            assert_eq!(
                y.to_vec::<f32>().unwrap(),
                want_y.to_vec::<f32>().unwrap(),
                "{rows} rows"
            );
        }
        // A message of two rows (the payload counts messages, not rows): 12 rows are 6 messages, one dispatch.
        let x = ops::zeros(&[12, 4], Dtype::F32).unwrap();
        let mut seen = Vec::new();
        record(&x, 32, &mut seen);
        assert_eq!(seen, vec![6]);
        // A payload of no whole number of messages goes to the one dispatch as it is (the transport refuses it).
        let mut seen = Vec::new();
        record(&x, 36, &mut seen);
        assert_eq!(seen, vec![5]);
    }

    /// `tpc_split` (through cxx): every row on link 0 below `dense_min` rows and with one link; else round(R * 2 / 5)
    /// LL rows on link 0 and at least one row on each link.
    #[test]
    fn splits_rows_across_the_links() {
        let t = dense_min();
        assert!((2..=32).contains(&t), "TPC_DENSE_MIN {t}");
        for r in 1..t {
            assert_eq!(split(r, 1), r);
            assert_eq!(split(r, 2), r, "R = {r} < T stays on link 0");
        }
        for r in t..=32 {
            assert_eq!(split(r, 1), r, "one link, R = {r}");
            let h = split(r, 2);
            assert_eq!(h, (2 * r + 2) / 5, "two links, R = {r}");
            assert!(h >= 1 && h < r, "R = {r}: rows on both links");
        }
        assert_eq!(split(30, 2), 12);
        assert_eq!(split(32, 2), 13);
        assert_eq!(split(2, 2), 1);
    }

    /// The `MLX_IBV_DEVICES` cell between the two ranks, as leoctl writes it (launch.rs `ibv_devices_json`).
    #[test]
    fn reads_the_devices_from_the_jaccl_matrix() {
        let one = r#"[[null,"rdma_en4"],["rdma_en4",null]]"#;
        assert_eq!(ibv_devices(one, 0, 1).unwrap(), ["rdma_en4"]);
        assert_eq!(ibv_devices(one, 1, 0).unwrap(), ["rdma_en4"]);
        let two = r#"[[null,["rdma_en4","rdma_en3"]],[["rdma_en4","rdma_en3"],null]]"#;
        assert_eq!(ibv_devices(two, 1, 0).unwrap(), ["rdma_en4", "rdma_en3"]);
        let listed_one = r#"[[null,["rdma_en4"]],[["rdma_en4"],null]]"#;
        assert_eq!(ibv_devices(listed_one, 0, 1).unwrap(), ["rdma_en4"]);
        for bad in [
            "not json",
            r#"[[null,"rdma_en4"]]"#,
            r#"[[null,null],[null,null]]"#,
            r#"[[null,[]],[[],null]]"#,
            r#"[[null,["a","b","c"]],[["a","b","c"],null]]"#,
            r#"[[null,["a","a"]],[["a","a"],null]]"#,
            r#"[[null,["a",1]],[["a",1],null]]"#,
            r#"[[null,""],["",null]]"#,
        ] {
            assert!(ibv_devices(bad, 0, 1).is_err(), "{bad}");
        }
    }
}
