//! cpp/omlx/quant_matmul holds oMLX's sources byte for byte: every file's sha256 is the one its PROVENANCE.md records
//! (the upstream files' at the oMLX commit it names), and no other file is there.

use sha2::{Digest, Sha256};
use std::path::Path;

fn files(dir: &Path, root: &Path, out: &mut Vec<String>) {
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            files(&p, root, out);
        } else {
            out.push(p.strip_prefix(root).unwrap().to_str().unwrap().to_string());
        }
    }
}

#[test]
fn omlx_quant_matmul_sources_are_verbatim() {
    let dir = leo_paths::source_root().join("crates/leo-mlx-sys/cpp/omlx/quant_matmul");
    let table = std::fs::read_to_string(dir.join("PROVENANCE.md")).unwrap();
    let mut recorded: Vec<(String, String)> = table
        .lines()
        .filter_map(|l| {
            let cells: Vec<&str> = l.split('|').map(str::trim).collect();
            (cells.len() == 4 && cells[2].len() == 64).then(|| (cells[1].into(), cells[2].into()))
        })
        .collect();
    recorded.sort();
    let mut present = vec![];
    files(&dir, &dir, &mut present);
    present.retain(|n| n != "PROVENANCE.md");
    present.sort();
    let names: Vec<String> = recorded.iter().map(|(n, _)| n.clone()).collect();
    assert_eq!(
        present, names,
        "files in cpp/omlx/quant_matmul vs PROVENANCE.md"
    );
    for (name, sha) in &recorded {
        let got = hex::encode(Sha256::digest(std::fs::read(dir.join(name)).unwrap()));
        assert_eq!(&got, sha, "{name} differs from its PROVENANCE.md sum");
    }
}
