//! Partition the long GPU tests between hosts by measured cost. A target whose
//! estimate exceeds the chunk guideline is split by module, and an over-budget
//! module is split into exact individual cases. A single case may exceed the
//! guideline; it runs alone. Grants release when the chunk completes.
use crate::manifest::{Binary, Manifest, Test};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// The estimated length of one remote chunk at most: the 5-minute occupancy guideline.
pub const CHUNK_SECS: f64 = 300.0;
/// The cost of one test that runs, without a measurement (*estimate*).
pub const DEFAULT_TEST_SECS: f64 = 1.0;
/// A cold long test can include exhaustive replays, several times longer than
/// the routine suite's slowest cases. Give each a separate chunk until measured.
const COLD_LONG_SECS: f64 = 900.0;
/// The extra cost of a process per split group: start and fixture loading (*estimate*).
pub const PROC_OVERHEAD_SECS: f64 = 5.0;
/// The cost of one remote chunk on top of its tests: admission, ssh, lease checks (*estimate*).
pub const CHUNK_OVERHEAD_SECS: f64 = 15.0;
/// Transfer throughput without a measurement, bytes per second (*estimate*).
pub const DEFAULT_TRANSFER_BPS: f64 = 200e6;

/// The measured cost table (`<cache>/check/costs.json` on this host).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Costs {
    /// Historical whole-suite measurements; focused runs still use these.
    #[serde(default)]
    pub binaries: BTreeMap<String, BinCost>,
    /// Measurements of the selected long tests only. Never use these as whole-suite estimates.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    long_binaries: BTreeMap<String, LongCost>,
    /// Measured staging throughput, bytes per second.
    #[serde(default)]
    pub transfer_bps: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BinCost {
    /// The whole executable's wall seconds.
    pub secs: f64,
    /// Per group (when it ran split), wall seconds of its process.
    #[serde(default)]
    pub groups: BTreeMap<String, f64>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct LongCost {
    #[serde(default)]
    names: Vec<String>,
    #[serde(flatten)]
    timing: BinCost,
}

fn selection_names(binary: &Binary) -> Vec<String> {
    let mut names: Vec<_> = binary.tests.iter().map(|t| t.name.clone()).collect();
    names.sort();
    names
}

fn case_key(t: &Test) -> String {
    format!("case:{}", t.name)
}

impl Costs {
    pub fn load(p: &std::path::Path) -> Costs {
        std::fs::read(p)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    /// Start a new measurement after planning. Only this run's successful,
    /// complete selection replaces the previous one.
    pub fn begin_long_measurement(&mut self, m: &Manifest) {
        for b in &m.binaries {
            self.long_binaries.insert(
                b.key.clone(),
                LongCost {
                    names: selection_names(b),
                    timing: BinCost::default(),
                },
            );
        }
    }

    fn long_cost(&self, b: &Binary) -> Option<&BinCost> {
        self.long_binaries
            .get(&b.key)
            .filter(|c| c.names == selection_names(b) && c.timing.secs > 0.0)
            .map(|c| &c.timing)
    }

    /// Records a unit's measured wall seconds.
    pub fn record(&mut self, u: &Unit, secs: f64) {
        let b = &mut self.long_binaries.entry(u.key.clone()).or_default().timing;
        match &u.group {
            None => {
                b.secs = secs;
                b.groups.clear();
            }
            Some(g) => {
                b.groups.insert(g.clone(), secs);
            }
        }
    }

    /// After a run: a split executable's total is the sum of its groups' processes without their overheads.
    pub fn settle(&mut self) {
        for long in self.long_binaries.values_mut() {
            let b = &mut long.timing;
            if !b.groups.is_empty() {
                b.secs = (b.groups.values().sum::<f64>()
                    - PROC_OVERHEAD_SECS * b.groups.len() as f64)
                    .max(0.1);
            }
        }
    }

    pub fn bps(&self) -> f64 {
        self.transfer_bps
            .filter(|b| *b > 0.0)
            .unwrap_or(DEFAULT_TRANSFER_BPS)
    }

    pub fn record_transfer(&mut self, bytes: u64, secs: f64) {
        if bytes >= 10_000_000 && secs > 0.0 {
            self.transfer_bps = Some(bytes as f64 / secs);
        }
    }
}

/// A unit of work: one process.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Unit {
    /// `key` or `key#group`.
    pub id: String,
    pub key: String,
    /// The group of a split executable; None: the whole executable (run with no filter).
    pub group: Option<String>,
    pub tests: Vec<Test>,
    pub cost: f64,
    /// The executable's size, for the transfer estimate.
    pub bytes: u64,
    /// Why it must run here, if it must.
    pub pin: Option<String>,
    pub doc: bool,
}

impl Unit {
    /// The `--exact` filter of a split group (None for a whole executable).
    pub fn filter(&self) -> Option<Vec<String>> {
        self.group
            .as_ref()
            .map(|_| self.tests.iter().map(|t| t.name.clone()).collect())
    }

    pub fn names(&self) -> BTreeSet<String> {
        self.tests.iter().map(|t| t.name.clone()).collect()
    }
}

/// The group of a test: its first two `::` segments.
pub fn group_of(name: &str) -> String {
    name.split("::").take(2).collect::<Vec<_>>().join("::")
}

fn runnable(tests: &[Test]) -> usize {
    tests.iter().filter(|t| !t.ignored).count()
}

/// The units of `m`: `pins` maps binary keys that must stay here to the reason, `sizes` gives executables' bytes.
pub fn units(
    m: &Manifest,
    costs: &Costs,
    sizes: &BTreeMap<String, u64>,
    pins: &BTreeMap<String, String>,
) -> Vec<Unit> {
    let mut out = Vec::new();
    for b in &m.binaries {
        let measured = costs.long_cost(b);
        let whole = measured
            .map_or(COLD_LONG_SECS * runnable(&b.tests) as f64, |c| c.secs)
            .max(0.1);
        let pin = pins.get(&b.key).cloned();
        let base = Unit {
            id: b.key.clone(),
            key: b.key.clone(),
            group: None,
            tests: b.tests.clone(),
            cost: whole,
            bytes: sizes.get(&b.key).copied().unwrap_or(0),
            pin: pin.clone(),
            doc: false,
        };
        let mut groups: BTreeMap<String, Vec<Test>> = BTreeMap::new();
        for t in &b.tests {
            groups.entry(group_of(&t.name)).or_default().push(t.clone());
        }
        if whole <= CHUNK_SECS || b.tests.len() <= 1 {
            out.push(base);
            continue;
        }
        let n = runnable(&b.tests).max(1) as f64;
        let emit_group = |out: &mut Vec<Unit>, group: String, tests: Vec<Test>, cost: f64| {
            out.push(Unit {
                id: format!("{}#{group}", b.key),
                group: Some(group),
                tests,
                cost,
                ..base.clone()
            });
        };
        for (g, tests) in groups {
            let group_est = measured.and_then(|c| c.groups.get(&g).copied());
            let case_est = |test: &Test| {
                if test.ignored {
                    return 0.0;
                }
                measured
                    .and_then(|c| c.groups.get(&case_key(test)).copied())
                    .or(group_est)
                    .unwrap_or(whole / n + PROC_OVERHEAD_SECS)
            };
            let cost = group_est.unwrap_or_else(|| {
                let mut sum = PROC_OVERHEAD_SECS;
                for t in tests.iter().filter(|t| !t.ignored) {
                    sum += measured
                        .and_then(|c| c.groups.get(&case_key(t)).copied())
                        .unwrap_or(whole / n);
                }
                sum
            });
            if cost > CHUNK_SECS && tests.len() > 1 {
                for t in tests {
                    let secs = case_est(&t);
                    emit_group(&mut out, case_key(&t), vec![t], secs);
                }
            } else {
                emit_group(&mut out, g, tests, cost);
            }
        }
    }
    for d in &m.doctests {
        let key = d.key();
        out.push(Unit {
            id: key.clone(),
            key: key.clone(),
            group: None,
            tests: d.tests.clone(),
            cost: costs
                .binaries
                .get(&key)
                .map_or(DEFAULT_TEST_SECS * runnable(&d.tests) as f64, |c| c.secs),
            bytes: 0,
            pin: Some("doctests run here (rustdoc)".into()),
            doc: true,
        });
    }
    out
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Chunk {
    pub units: Vec<Unit>,
    /// Estimated seconds of its tests.
    pub est: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Lanes {
    pub local: Vec<Unit>,
    pub chunks: Vec<Chunk>,
    /// Projected finish of each lane, seconds (*estimates*).
    pub local_est: f64,
    pub remote_est: f64,
}

/// The remote lane's projected finish for `work` seconds of tests and `transfer` seconds of staging.
fn remote_finish(work: f64, transfer: f64) -> f64 {
    work + transfer + CHUNK_OVERHEAD_SECS * (work / CHUNK_SECS).ceil().max(1.0)
}

/// LPT over `units`; with `remote` false everything runs here. `have`: binary keys the remote host already holds
/// (no transfer).
pub fn partition(mut units: Vec<Unit>, remote: bool, bps: f64, have: &BTreeSet<String>) -> Lanes {
    units.sort_by(|a, b| b.cost.total_cmp(&a.cost).then_with(|| a.id.cmp(&b.id)));
    let (mut local, mut far) = (Vec::new(), Vec::new());
    let (mut lt, mut rw, mut rx) = (0.0f64, 0.0f64, 0.0f64);
    let mut sent: BTreeSet<String> = have.clone();
    for u in units {
        let transfer = if sent.contains(&u.key) {
            0.0
        } else {
            u.bytes as f64 / bps
        };
        if !remote || u.pin.is_some() || remote_finish(rw + u.cost, rx + transfer) >= lt + u.cost {
            lt += u.cost;
            local.push(u);
        } else {
            rw += u.cost;
            rx += transfer;
            sent.insert(u.key.clone());
            far.push(u);
        }
    }
    let mut chunks: Vec<Chunk> = Vec::new();
    for u in far {
        match chunks.iter_mut().find(|c| c.est + u.cost <= CHUNK_SECS) {
            Some(c) => {
                c.est += u.cost;
                c.units.push(u);
            }
            None => chunks.push(Chunk {
                est: u.cost,
                units: vec![u],
            }),
        }
    }
    Lanes {
        local,
        remote_est: if chunks.is_empty() {
            0.0
        } else {
            remote_finish(rw, rx)
        },
        chunks,
        local_est: lt,
    }
}

/// A chunk's `--duration`: clamp(2 x its estimate + 120, 600, 1800) seconds.
pub fn duration(est: f64) -> u64 {
    (2.0 * est + 120.0).clamp(600.0, 1800.0).ceil() as u64
}

/// A long chunk may be a single case larger than the occupancy guideline.
/// Size its grant from its estimate, not the focused runner's 30-minute cap.
pub fn long_duration(est: f64) -> u64 {
    ((2.0 * est + 120.0).ceil() as u64).clamp(600, u64::MAX - 120)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::{Binary, DocSet};

    fn bin(key: &str, names: &[&str]) -> Binary {
        Binary {
            key: key.into(),
            package: key.split('/').next().unwrap().into(),
            exe: format!("/w/{key}").into(),
            cwd: "/w".into(),
            env: BTreeMap::new(),
            tests: names
                .iter()
                .map(|n| Test {
                    name: n.to_string(),
                    ignored: n.ends_with("_ig"),
                })
                .collect(),
        }
    }

    fn manifest() -> Manifest {
        let mut model = Vec::new();
        for g in ["a", "b", "c", "d"] {
            for i in 0..5 {
                model.push(format!("kernels::{g}::tests::t{i}"));
            }
        }
        model.push("kernels::a::tests::slow_ig".into());
        let model: Vec<&str> = model.iter().map(String::as_str).collect();
        Manifest {
            binaries: vec![
                bin("m/lib/m", &model),
                bin("x/test/x", &["t1", "t2"]),
                bin("y/test/y", &["t"]),
            ],
            doctests: vec![DocSet {
                package: "m".into(),
                tests: vec![Test {
                    name: "src/lib.rs - f (line 1)".into(),
                    ignored: false,
                }],
            }],
        }
    }

    fn measured(m: &Manifest, seconds: &[f64]) -> Costs {
        let mut costs = Costs::default();
        costs.begin_long_measurement(m);
        for (binary, &secs) in m.binaries.iter().zip(seconds) {
            costs
                .long_binaries
                .get_mut(&binary.key)
                .unwrap()
                .timing
                .secs = secs;
        }
        costs
    }

    fn costs() -> Costs {
        measured(&manifest(), &[600.0, 100.0, 1.0])
    }

    #[test]
    fn groups_split_only_what_exceeds_a_chunk() {
        assert_eq!(group_of("kernels::ffn::tests::t"), "kernels::ffn");
        assert_eq!(group_of("t"), "t");
        let u = units(&manifest(), &costs(), &BTreeMap::new(), &BTreeMap::new());
        let ids: Vec<_> = u.iter().map(|u| u.id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "m/lib/m#kernels::a",
                "m/lib/m#kernels::b",
                "m/lib/m#kernels::c",
                "m/lib/m#kernels::d",
                "x/test/x",
                "y/test/y",
                "m/doc"
            ]
        );
        // the ignored test rides with its group and costs nothing
        assert_eq!(u[0].tests.len(), 6);
        assert!((u[0].cost - (150.0 + PROC_OVERHEAD_SECS)).abs() < 1e-9);
        assert_eq!(u[0].filter().unwrap().len(), 6);
        assert_eq!(u[4].filter(), None);
        assert_eq!(u[5].cost, DEFAULT_TEST_SECS);
        assert!(u[6].pin.is_some() && u[6].doc);
        // An audit pin changes placement, not the chunk budget.
        let pins = BTreeMap::from([("m/lib/m".to_string(), "audit".to_string())]);
        let u = units(&manifest(), &costs(), &BTreeMap::new(), &pins);
        assert_eq!(u[0].id, "m/lib/m#kernels::a");
        assert_eq!(u[0].pin.as_deref(), Some("audit"));
    }

    #[test]
    fn lpt_balances_both_lanes_and_chunks_are_bounded() {
        let u = units(&manifest(), &costs(), &BTreeMap::new(), &BTreeMap::new());
        let total: f64 = u.iter().map(|u| u.cost).sum();
        let l = partition(u.clone(), true, DEFAULT_TRANSFER_BPS, &BTreeSet::new());
        let n: usize = l.local.len() + l.chunks.iter().map(|c| c.units.len()).sum::<usize>();
        assert_eq!(n, u.len());
        assert!(l.chunks.iter().all(|c| c.est <= CHUNK_SECS));
        assert!(l.local.iter().any(|u| u.doc));
        // both lanes busy, and the longer one well under the single-host total
        assert!(!l.chunks.is_empty() && !l.local.is_empty());
        assert!(l.local_est.max(l.remote_est) < 0.7 * total, "{l:?}");
        // deterministic
        let mut rev = u.clone();
        rev.reverse();
        assert_eq!(
            partition(rev, true, DEFAULT_TRANSFER_BPS, &BTreeSet::new()),
            l
        );
        // no remote: everything here
        let l = partition(u.clone(), false, DEFAULT_TRANSFER_BPS, &BTreeSet::new());
        assert!(l.chunks.is_empty() && l.local.len() == u.len());
    }

    #[test]
    fn transfer_cost_counts_against_the_remote_lane() {
        let m = Manifest {
            binaries: vec![bin("x/test/x", &["a", "b"]), bin("y/test/y", &["a", "b"])],
            doctests: vec![],
        };
        let sizes = BTreeMap::from([
            ("x/test/x".to_string(), 10_000_000_000u64),
            ("y/test/y".to_string(), 10_000_000_000),
        ]);
        let u = units(&m, &measured(&m, &[2.0, 2.0]), &sizes, &BTreeMap::new());
        let l = partition(u.clone(), true, DEFAULT_TRANSFER_BPS, &BTreeSet::new());
        assert!(
            l.chunks.is_empty(),
            "50 s of transfer for 2 s of tests: {l:?}"
        );
        let have: BTreeSet<String> = ["y/test/y".to_string()].into();
        let l = partition(u, true, DEFAULT_TRANSFER_BPS, &have);
        assert_eq!(
            l.chunks.len(),
            0,
            "the overhead of a chunk still outweighs 2 s"
        );
    }

    #[test]
    fn cold_and_oversized_groups_split_into_exact_cases() {
        let mut m = Manifest {
            binaries: vec![bin("m/lib/m", &["a::b::one", "a::b::two", "a::b::three"])],
            doctests: vec![],
        };
        let warm = measured(&m, &[1200.0]);
        for (costs, expected_min) in [(&Costs::default(), COLD_LONG_SECS), (&warm, 400.0)] {
            let cases = units(&m, costs, &BTreeMap::new(), &BTreeMap::new());
            assert_eq!(cases.len(), 3);
            assert!(
                cases
                    .iter()
                    .all(|u| u.tests.len() == 1 && u.cost >= expected_min)
            );
            assert_eq!(
                cases.iter().flat_map(Unit::names).collect::<BTreeSet<_>>(),
                ["a::b::one", "a::b::two", "a::b::three"]
                    .map(str::to_string)
                    .into()
            );
            let lanes = partition(cases, true, DEFAULT_TRANSFER_BPS, &BTreeSet::new());
            assert!(!lanes.chunks.is_empty());
            assert!(
                lanes
                    .chunks
                    .iter()
                    .all(|c| c.units.len() == 1 && long_duration(c.est) as f64 > c.est)
            );
        }
        // Adding a selected case invalidates the previous timing.
        m.binaries[0].tests.push(Test {
            name: "a::b::four".into(),
            ignored: false,
        });
        let cases = units(&m, &warm, &BTreeMap::new(), &BTreeMap::new());
        assert_eq!(cases.len(), 4);
        assert!(cases.iter().all(|u| u.cost >= COLD_LONG_SECS));
    }

    #[test]
    fn durations_and_cost_records() {
        assert_eq!(duration(10.0), 600);
        assert_eq!(duration(300.0), 720);
        assert_eq!(duration(5000.0), 1800);
        assert_eq!(long_duration(1100.0), 2320);
        let mut c = costs();
        c.binaries.insert(
            "x/test/x".into(),
            BinCost {
                secs: 100.0,
                groups: BTreeMap::new(),
            },
        );
        let u = units(&manifest(), &c, &BTreeMap::new(), &BTreeMap::new());
        c.begin_long_measurement(&manifest());
        c.record(&u[0], 40.0);
        c.record(&u[4], 90.0);
        c.settle();
        assert_eq!(
            c.binaries["x/test/x"].secs, 100.0,
            "whole-suite estimate unchanged"
        );
        assert_eq!(c.long_binaries["x/test/x"].timing.secs, 90.0);
        assert_eq!(c.long_binaries["m/lib/m"].timing.groups["kernels::a"], 40.0);
        let updated = units(&manifest(), &c, &BTreeMap::new(), &BTreeMap::new());
        assert_eq!(
            updated.iter().find(|u| u.key == "x/test/x").unwrap().cost,
            90.0
        );
        c.record_transfer(100_000_000, 2.0);
        assert_eq!(c.bps(), 50e6);
    }
}
