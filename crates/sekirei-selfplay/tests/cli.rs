//! Runs both binaries end to end.

use std::path::{Path, PathBuf};
use std::process::Command;

use sekirei_core::halfkp::HalfKpNetwork;

const GENSFEN: &str = env!("CARGO_BIN_EXE_gensfen");
const PACK: &str = env!("CARGO_BIN_EXE_halfkp_pack");

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("sekirei-selfplay-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(exe: &str, args: &[&str]) -> std::process::Output {
    let output = Command::new(exe).args(args).output().unwrap();
    assert!(output.status.success(), "{args:?}: {output:?}");
    output
}

fn gensfen(out: &Path, extra: &[&str]) -> (String, String) {
    let mut args = vec!["--out", out.to_str().unwrap()];
    args.extend_from_slice(extra);
    let output = run(GENSFEN, &args);
    (
        std::fs::read_to_string(out).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

#[test]
fn same_seed_same_positions() {
    let dir = scratch("seed");
    let options = [
        "--games", "3", "--depth", "2", "--seed", "7", "--nodes", "2000",
    ];
    let (first, log) = gensfen(&dir.join("a.txt"), &options);
    let (second, _) = gensfen(&dir.join("b.txt"), &options);
    assert_eq!(first, second);
    assert!(log.contains("eval material"), "{log}");
    for line in first.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 6, "{line}");
        assert!(matches!(cols[2], "-1" | "0" | "1"), "{line}");
    }

    // Games cut at the ply limit are draws; random playouts end in mate.
    let short = ["--games", "1", "--depth", "1", "--max-ply", "20"];
    let (draws, _) = gensfen(&dir.join("draw.txt"), &short);
    assert!(draws.lines().all(|l| l.split('\t').nth(2) == Some("0")));
    let random = [
        "--games",
        "10",
        "--random-plies",
        "2000",
        "--max-ply",
        "2000",
    ];
    let (text, log) = gensfen(&dir.join("random.txt"), &random);
    assert_eq!(text, "");
    assert!(log.contains("games 10 positions 0"), "{log}");

    let stop = dir.join("stop");
    std::fs::write(&stop, "").unwrap();
    let stopped = ["--stop-file", stop.to_str().unwrap(), "--hash-mb", "1"];
    let (text, log) = gensfen(&dir.join("stopped.txt"), &stopped);
    assert_eq!(text, "");
    assert!(log.contains("stop file found after 0 games"), "{log}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn packs_and_checks_with_a_network() {
    let dir = scratch("pack");
    let weights = dir.join("nn.bin");
    std::fs::write(&weights, HalfKpNetwork::random(1).to_bytes()).unwrap();
    let weights = weights.to_str().unwrap();
    let text = dir.join("games.txt");
    let options = [
        "--games",
        "1",
        "--depth",
        "1",
        "--max-ply",
        "30",
        "--eval",
        weights,
        "--fv-scale",
        "24",
    ];
    let (positions, log) = gensfen(&text, &options);
    assert!(log.contains("HalfKp"), "{log}");
    assert!(!positions.is_empty());

    // Pieces in hand, then lines the packer has to skip.
    let mut input = positions.clone();
    input += "4k4/9/9/9/9/9/9/9/4K4 b RBGSNLP 1\t10\t1\t0\tP*5e\n";
    input += "4k4/9/9/9/9/9/9/9/4K4 w - 1\t40000\t-1\t0\t5a5b\n";
    input += "short\nbad\t0\t0\t0\t-\n4k4/9/9/9/9/9/9/9/4K4 b - 1\tx\t0\t0\t-\n";
    input += "4k4/9/9/9/9/9/9/9/4K4 b - 1\t0\t2\t0\t-\n";
    std::fs::write(&text, input).unwrap();
    let text = text.to_str().unwrap();
    let packed = dir.join("train.bin");
    let output = run(PACK, &["pack", packed.to_str().unwrap(), text]);
    let records = positions.lines().count() + 2;
    let log = String::from_utf8(output.stderr).unwrap();
    assert!(
        log.contains(&format!("{records} records, 4 lines skipped")),
        "{log}"
    );
    assert_eq!(
        std::fs::metadata(&packed).unwrap().len(),
        158 * records as u64
    );

    let output = run(PACK, &["check", weights, "24", text, "3"]);
    assert_eq!(String::from_utf8(output.stdout).unwrap().lines().count(), 3);

    let usage = Command::new(PACK).output().unwrap();
    assert!(!usage.status.success());
    let unknown = Command::new(GENSFEN).args(["--nope"]).output().unwrap();
    assert!(!unknown.status.success());
    std::fs::remove_dir_all(dir).unwrap();
}
