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
fn threads_and_resume_give_the_same_file() {
    let dir = scratch("resume");
    let options = [
        "--games", "6", "--depth", "2", "--nodes", "2000", "--seed", "9",
    ];
    let (whole, _) = gensfen(&dir.join("one.txt"), &options);
    let mut parallel = options.to_vec();
    parallel.extend(["--threads", "3"]);
    let (text, _) = gensfen(&dir.join("three.txt"), &parallel);
    assert_eq!(text, whole);

    // A run cut off in the middle of a line.
    let cut = dir.join("cut.txt");
    std::fs::write(&cut, &whole[..whole.len() / 2]).unwrap();
    std::fs::copy(dir.join("one.txt.args"), dir.join("cut.txt.args")).unwrap();
    parallel.push("--resume");
    let (text, log) = gensfen(&cut, &parallel);
    assert_eq!(text, whole);
    assert!(log.contains("resuming at game"), "{log}");

    let fails = |out: &Path, extra: &[&str]| {
        let mut args = vec!["--out", out.to_str().unwrap(), "--resume"];
        args.extend_from_slice(extra);
        !Command::new(GENSFEN)
            .args(args)
            .output()
            .unwrap()
            .status
            .success()
    };
    // Other options, another seed's lines, and a file without its note.
    assert!(fails(
        &cut,
        &["--games", "6", "--depth", "3", "--seed", "9"]
    ));
    std::fs::write(&cut, "x\ty\n").unwrap();
    assert!(fails(&cut, &options));
    std::fs::remove_file(dir.join("cut.txt.args")).unwrap();
    assert!(fails(&cut, &options));
    assert_eq!(std::fs::read_to_string(&cut).unwrap(), "x\ty\n");

    // Appending a second run drops the note.
    let (_, _) = gensfen(&dir.join("one.txt"), &options);
    assert!(!dir.join("one.txt.args").exists());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn diagnostics_keep_rows_and_resume_the_sidecar() {
    let dir = scratch("diagnostics");
    let options = [
        "--games",
        "3",
        "--depth",
        "3",
        "--nodes",
        "3000",
        "--max-ply",
        "50",
        "--hash-mb",
        "1",
    ];
    let (plain, _) = gensfen(&dir.join("plain.tsv"), &options);
    let mut diagnostic_options = options.to_vec();
    diagnostic_options.extend(["--diagnostics-every", "2", "--threads", "2"]);
    let full = dir.join("full.tsv");
    let (rows, _) = gensfen(&full, &diagnostic_options);
    assert!(!plain.is_empty());
    assert_eq!(plain, rows);
    let sidecar = dir.join("full.tsv.diagnostics.jsonl");
    let expected = std::fs::read_to_string(&sidecar).unwrap();
    assert_eq!(expected.lines().count(), 3);
    assert!(expected.lines().any(|line| {
        let game: serde_json::Value = serde_json::from_str(line).unwrap();
        game["positions"].as_array().unwrap().iter().any(|sample| {
            sample["quiescence_score"].is_i64()
                && sample["iterations"].as_array().unwrap().len() >= 2
        })
    }));

    // The sidecar is written first and may extend beyond the training rows.
    std::fs::write(&full, &rows[..rows.len() / 2]).unwrap();
    diagnostic_options.push("--resume");
    let (resumed, _) = gensfen(&full, &diagnostic_options);
    assert_eq!(resumed, rows);
    assert_eq!(std::fs::read_to_string(sidecar).unwrap(), expected);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn empty_training_rows_do_not_erase_an_existing_run_identity() {
    let dir = scratch("empty-diagnostic-resume");
    let out = dir.join("games.tsv");
    let note = dir.join("games.tsv.args");
    let diagnostics = dir.join("games.tsv.diagnostics.jsonl");
    let options = ["--games", "2", "--max-ply", "4", "--diagnostics-every", "1"];
    let (rows, _) = gensfen(&out, &options);
    assert!(rows.is_empty());
    let original_options = std::fs::read(&note).unwrap();
    let original_games = std::fs::read_to_string(&diagnostics).unwrap();
    assert_eq!(original_games.lines().count(), 2);

    for (extra, reason) in [
        (vec!["--resume", "--depth", "3"], "options differ"),
        (vec![], "new training file"),
    ] {
        let output = Command::new(GENSFEN)
            .args(["--out", out.to_str().unwrap()])
            .args(options)
            .args(extra)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(String::from_utf8(output.stderr).unwrap().contains(reason));
        assert_eq!(std::fs::read(&note).unwrap(), original_options);
        assert_eq!(
            std::fs::read_to_string(&diagnostics).unwrap(),
            original_games
        );
    }

    let mut resume = options.to_vec();
    resume.extend(["--resume", "--games", "3"]);
    let (rows, _) = gensfen(&out, &resume);
    assert!(rows.is_empty());
    let games = std::fs::read_to_string(diagnostics).unwrap();
    assert_eq!(games.lines().count(), 3);
    assert!(games.starts_with(&original_games));
    assert_eq!(std::fs::read(note).unwrap(), original_options);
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
        "4",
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
