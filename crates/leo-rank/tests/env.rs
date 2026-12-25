//! leo.toml parsing: the repo's leo.example.toml (what users copy to the config path) and bad files.

use std::path::{Path, PathBuf};

use leo_rank::env::RankEnv;

const EXAMPLE: &str = include_str!("../../../leo.example.toml");

/// The template's `[memory]` table with `entry` as its content.
fn memory(entry: &str) -> String {
    assert_eq!(EXAMPLE.matches("[memory]").count(), 1);
    assert_eq!(EXAMPLE.matches("floor_gb = 16\n").count(), 1);
    EXAMPLE.replace("floor_gb = 16\n", &format!("{entry}\n"))
}

#[test]
fn the_memory_floor_defaults_to_16_gb_and_can_be_set() {
    let floor = |text: &str| {
        RankEnv::parse(text, Path::new("/h"), None)
            .unwrap()
            .floor_bytes
    };
    assert_eq!(floor(EXAMPLE), 16_000_000_000);
    assert_eq!(floor(&memory("")), 16_000_000_000, "no entry");
    let no_table = memory("")
        .replace("[memory]", "")
        .replace("wait_s = 60\n", "");
    assert_eq!(floor(&no_table), 16_000_000_000, "no table");
    for gb in [8, 24, 64] {
        assert_eq!(
            floor(&memory(&format!("floor_gb = {gb}"))),
            gb * 1_000_000_000
        );
    }
}

#[test]
fn the_wait_for_memory_defaults_to_60_seconds_and_can_be_set() {
    let wait = |text: &str| {
        RankEnv::parse(text, Path::new("/h"), None)
            .unwrap()
            .memory_wait
            .as_secs()
    };
    let example = "wait_s = 60\n";
    assert_eq!(EXAMPLE.matches(example).count(), 1);
    assert_eq!(wait(EXAMPLE), 60);
    assert_eq!(wait(&EXAMPLE.replace(example, "")), 60, "no entry");
    for seconds in [0, 1, 600] {
        let text = EXAMPLE.replace(example, &format!("wait_s = {seconds}\n"));
        assert_eq!(wait(&text), seconds);
    }
    for value in ["\"60\"", "true", "[60]", "0.5", "60.0", "inf", "-1", "601"] {
        let text = EXAMPLE.replace(example, &format!("wait_s = {value}\n"));
        let e = RankEnv::parse(&text, Path::new("/h"), None).unwrap_err();
        assert_eq!(
            format!("{e:#}"),
            format!(
                "[memory] wait_s is {value}; it must be a whole number of seconds in 0..=600 (leo.example.toml)"
            )
        );
    }
}

#[test]
fn a_memory_floor_that_cannot_be_meant_is_refused() {
    let refused = |entry: &str| {
        let e = RankEnv::parse(&memory(entry), Path::new("/h"), None).unwrap_err();
        format!("{e:#}")
    };
    let max = i64::MAX.to_string();
    for value in [
        "\"16\"", "true", "[16]", "16.5", "16.0", "nan", "inf", "-16", "0", "7", "65", &max,
    ] {
        assert_eq!(
            refused(&format!("floor_gb = {value}")),
            format!(
                "[memory] floor_gb is {value}; it must be a whole number of GB in 8..=64 (leo.example.toml)"
            )
        );
    }
    // Not a TOML integer at all: the parser's own message shows the line.
    let e = refused(&format!("floor_gb = {max}0"));
    assert!(e.contains(&format!("floor_gb = {max}0")), "{e}");
    let e = refused("floor = 16");
    assert!(e.contains("unknown field `floor`"), "{e}");
}

#[test]
fn prefill_batch_limits_default_and_can_be_set_explicitly() {
    let h = Path::new("/h");
    let parse = |text: &str| RankEnv::parse(text, h, None);
    let missing = EXAMPLE
        .replace("prefill_batch_from = 2", "")
        .replace("prefill_batch_rows = 4096", "");
    for text in [EXAMPLE, &missing] {
        let env = parse(text).unwrap();
        assert_eq!(
            env.prefill_batch_from,
            leo_engine::DEFAULT_PREFILL_BATCH_FROM
        );
        assert_eq!(
            env.prefill_batch_rows,
            leo_engine::DEFAULT_PREFILL_BATCH_ROWS
        );
    }
    let custom = EXAMPLE
        .replace("prefill_batch_from = 2", "prefill_batch_from = 9")
        .replace("prefill_batch_rows = 4096", "prefill_batch_rows = 1024");
    let env = parse(&custom).unwrap();
    assert_eq!((env.prefill_batch_from, env.prefill_batch_rows), (9, 1024));
    for (key, def, invalid) in [
        ("prefill_batch_from", 2, [0, 1]),
        ("prefill_batch_rows", 4096, [0, 4097]),
    ] {
        let orig = format!("{key} = {def}");
        for value in invalid {
            let err = parse(&EXAMPLE.replace(&orig, &format!("{key} = {value}"))).unwrap_err();
            let err = format!("{err:#}");
            assert!(
                err.contains(key) && err.contains("leo.example.toml"),
                "{err}"
            );
        }
        let err = parse(&EXAMPLE.replace(&orig, &format!("{key}_typo = {def}"))).unwrap_err();
        assert!(format!("{err:#}").contains(&format!("{key}_typo")));
    }
}

#[test]
fn repo_leo_toml_parses() {
    let home = Path::new("/Users/someone");
    let run = PathBuf::from("/tmp/run/rank0");
    let env = RankEnv::parse(EXAMPLE, home, Some(run.clone())).unwrap();
    assert_eq!(env.model_dir, Path::new("/Users/someone/models/flash-1214"));
    assert_eq!(env.rank0_addr, "10.0.0.1");
    assert_eq!(env.http, 18080);
    assert_eq!(env.control, 18081);
    assert_eq!(env.run_dir, Some(run));
}

#[test]
fn absolute_paths_stay() {
    let text = EXAMPLE.replace("~/models", "/data/models");
    let env = RankEnv::parse(&text, Path::new("/h"), None).unwrap();
    assert_eq!(env.model_dir, Path::new("/data/models/flash-1214"));
    assert_eq!(env.run_dir, None);
}

#[test]
fn undeclared_top_level_keys_are_ignored() {
    let keys = r#"
dfly2_snapshot = "~/snapshots/draft"
dfly2_dir = "~/models/draft"
dfly2_prefilter = "~/models/prefilter"
dfly2_prefilter_k = 64
"#;
    let parse = |text: &str| RankEnv::parse(text, Path::new("/h"), None).unwrap();
    let base = parse(EXAMPLE);
    let extra = parse(&format!("{keys}\n{EXAMPLE}"));
    assert_eq!(extra.model_dir, base.model_dir);
    assert_eq!(extra.rank0_addr, base.rank0_addr);
    assert_eq!((extra.http, extra.control), (base.http, base.control));
    let settings = |e: &RankEnv| {
        (
            e.max_sequences,
            e.priority_slots,
            e.max_top_logprobs,
            e.dspark_batch_from,
            e.prefill_batch_from,
            e.prefill_batch_rows,
            e.floor_bytes,
            e.memory_wait,
        )
    };
    assert_eq!(settings(&extra), settings(&base));
}

/// `hf_snapshot` (where rank 0 loads the vision encoder from) is optional and read as `leoctl hold` reads it on the
/// lock host, whose home differs from rank 0's: `~/...`, an absolute path under the lock host's home and a path
/// relative to the launcher's directory are each taken under the parsing rank's own home; anything else is kept as
/// an error for the vision choice.
#[test]
fn vision_hf_snapshot_is_optional_and_expands_under_the_ranks_home() {
    const SNAP: &str = ".cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe";
    let line = format!("hf_snapshot = \"~/{SNAP}\"");
    assert!(EXAMPLE.contains(&line));
    let lock_dirs = (Path::new("/Users/b"), Path::new("/Users/b/.cache"));
    let rel = SNAP.strip_prefix(".cache/").unwrap();
    for text in [
        EXAMPLE.to_string(),
        EXAMPLE.replace(&line, &format!("hf_snapshot = \"/Users/b/{SNAP}\"")),
        EXAMPLE.replace(&line, &format!("hf_snapshot = \"{rel}\"")),
    ] {
        for home in ["/Users/a", "/home/other"] {
            let env = RankEnv::parse_on(&text, Path::new(home), lock_dirs, None).unwrap();
            assert_eq!(env.hf_snapshot, Some(Ok(Path::new(home).join(SNAP))));
        }
    }
    // Without the launcher's dirs (a rank started by hand): this rank's home for both.
    let env = RankEnv::parse(EXAMPLE, Path::new("/h"), None).unwrap();
    assert_eq!(env.hf_snapshot, Some(Ok(Path::new("/h").join(SNAP))));
    let outside = EXAMPLE.replace(&line, "hf_snapshot = \"/data/snap\"");
    let env = RankEnv::parse_on(&outside, Path::new("/Users/a"), lock_dirs, None).unwrap();
    let why = env.hf_snapshot.unwrap().unwrap_err();
    assert!(
        why.contains("hf_snapshot /data/snap is not under $HOME"),
        "{why}"
    );
    let none = EXAMPLE.replace(&line, "");
    let env = RankEnv::parse(&none, Path::new("/h"), None).unwrap();
    assert_eq!(env.hf_snapshot, None);
}
#[test]
fn needs_exactly_one_rank_zero() {
    let none = EXAMPLE.replace("rank = 0", "rank = 2");
    assert!(RankEnv::parse(&none, Path::new("/h"), None).is_err());
    let two = EXAMPLE.replace("rank = 1", "rank = 0");
    assert!(RankEnv::parse(&two, Path::new("/h"), None).is_err());
}

#[test]
fn needs_ports() {
    let text = EXAMPLE.replace("control = 18081", "");
    assert!(RankEnv::parse(&text, Path::new("/h"), None).is_err());
}

#[test]
fn priority_slots_default_and_can_be_set() {
    let h = Path::new("/h");
    let env = RankEnv::parse(EXAMPLE, h, None).unwrap();
    assert_eq!(env.priority_slots, leo_engine::DEFAULT_PRIORITY_SLOTS);
    let missing = EXAMPLE.replace("priority_slots = 1", "");
    let env = RankEnv::parse(&missing, h, None).unwrap();
    assert_eq!(env.priority_slots, leo_engine::DEFAULT_PRIORITY_SLOTS);
    for n in [0, 3] {
        let set = EXAMPLE.replace("priority_slots = 1", &format!("priority_slots = {n}"));
        let env = RankEnv::parse(&set, h, None).unwrap();
        assert_eq!(env.priority_slots, n);
    }
    let negative = EXAMPLE.replace("priority_slots = 1", "priority_slots = -1");
    assert!(RankEnv::parse(&negative, h, None).is_err());
}
#[test]
fn max_sequences_defaults_and_refuses_zero() {
    let h = Path::new("/h");
    let env = RankEnv::parse(EXAMPLE, h, None).unwrap();
    assert_eq!(env.max_sequences.get(), 4);
    let set = EXAMPLE.replace("max_sequences = 4", "max_sequences = 6");
    assert_eq!(
        RankEnv::parse(&set, h, None).unwrap().max_sequences.get(),
        6
    );
    let missing = EXAMPLE.replace("max_sequences = 4", "");
    let env = RankEnv::parse(&missing, h, None).unwrap();
    assert_eq!(env.max_sequences.get(), leo_engine::DEFAULT_MAX_SEQUENCES);
    let no_table = missing.replace("[serve]", "");
    assert_eq!(
        RankEnv::parse(&no_table, h, None)
            .unwrap()
            .max_sequences
            .get(),
        leo_engine::DEFAULT_MAX_SEQUENCES
    );
    let zero = EXAMPLE.replace("max_sequences = 4", "max_sequences = 0");
    let e = RankEnv::parse(&zero, h, None).unwrap_err();
    assert!(format!("{e:#}").contains("max_sequences"), "{e:#}");
    let typo = EXAMPLE.replace("max_sequences = 4", "max_sequence = 4");
    assert!(RankEnv::parse(&typo, h, None).is_err());
}

#[test]
fn max_top_logprobs_defaults_and_checks_range() {
    let h = Path::new("/h");
    let key = "max_top_logprobs = 20";
    let parse = |text: &str| RankEnv::parse(text, h, None);
    let missing = EXAMPLE.replace(key, "");
    assert_eq!(parse(&missing).unwrap().max_top_logprobs, 20);
    for cap in [1, 20, 256] {
        let text = EXAMPLE.replace(key, &format!("max_top_logprobs = {cap}"));
        assert_eq!(parse(&text).unwrap().max_top_logprobs, cap);
    }
    for cap in [0, 257] {
        let text = EXAMPLE.replace(key, &format!("max_top_logprobs = {cap}"));
        let err = parse(&text).unwrap_err();
        assert!(format!("{err:#}").contains("max_top_logprobs"), "{err:#}");
    }
    let typo = EXAMPLE.replace(key, "max_top_logprob = 20");
    assert!(parse(&typo).is_err());
}

#[test]
fn dspark_batch_from_defaults_and_refuses_below_two() {
    let h = Path::new("/h");
    let env = RankEnv::parse(EXAMPLE, h, None).unwrap();
    assert_eq!(env.dspark_batch_from, 2);
    let missing = EXAMPLE.replace("dspark_batch_from = 2", "");
    let env = RankEnv::parse(&missing, h, None).unwrap();
    assert_eq!(env.dspark_batch_from, leo_engine::DEFAULT_DSPARK_BATCH_FROM);
    let no_table = EXAMPLE
        .replace("dspark_batch_from = 2", "")
        .replace("prefill_batch_from = 2", "")
        .replace("prefill_batch_rows = 4096", "")
        .replace("max_sequences = 4", "")
        .replace("[serve]", "");
    let env = RankEnv::parse(&no_table, h, None).unwrap();
    assert_eq!(env.dspark_batch_from, leo_engine::DEFAULT_DSPARK_BATCH_FROM);
    // off: above max_sequences
    let off = EXAMPLE.replace("dspark_batch_from = 2", "dspark_batch_from = 9");
    assert_eq!(RankEnv::parse(&off, h, None).unwrap().dspark_batch_from, 9);
    for low in [0, 1] {
        let text = EXAMPLE.replace(
            "dspark_batch_from = 2",
            &format!("dspark_batch_from = {low}"),
        );
        let e = RankEnv::parse(&text, h, None).unwrap_err();
        assert!(format!("{e:#}").contains("dspark_batch_from"), "{e:#}");
    }
    let typo = EXAMPLE.replace("dspark_batch_from = 2", "dspark_batch = 2");
    let e = RankEnv::parse(&typo, h, None).unwrap_err();
    assert!(format!("{e:#}").contains("dspark_batch"), "{e:#}");
}
