//! `sekirei-match pairs` with a stand-in for the runner of single pairs.
#![cfg(unix)]

use serde_json::Value;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Command, Output};

/// Writes a result and a game record. Engine 1 wins `WINS` of the two games.
const FAKE: &str = r#"#!/bin/sh
while [ $# -gt 0 ]; do
  case "$1" in
    --json) json=$2 ;;
    --output) kifu=$2 ;;
  esac
  shift
done
mkdir -p "$kifu"
printf 'V2.2\n%%TORYO\n' > "$kifu/game.csa"
BODY
"#;

fn result(wins: u32) -> String {
    format!(
        r#"echo '{{"status":"complete","games":2,"engine1_wins":{wins},"draws":0,"engine2_wins":{},"invalid_games":[]}}' > "$json""#,
        2 - wins
    )
}

struct Bench {
    dir: tempfile::TempDir,
}

impl Bench {
    fn new(body: &str) -> Self {
        let bench = Self {
            dir: tempfile::tempdir().unwrap(),
        };
        let runner = bench.at("runner");
        fs::write(&runner, FAKE.replace("BODY", body)).unwrap();
        fs::set_permissions(&runner, fs::Permissions::from_mode(0o755)).unwrap();
        fs::write(bench.at("engine"), "").unwrap();
        fs::write(
            bench.at("positions"),
            "startpos\n# comment\nstartpos moves 7g7f\n",
        )
        .unwrap();
        bench
    }

    fn at(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn run(&self, extra: &[&str]) -> Output {
        let mut command = Command::new(env!("CARGO_BIN_EXE_sekirei-match"));
        command.arg("pairs");
        for (name, file) in [
            ("--engine1", "engine"),
            ("--engine2", "engine"),
            ("--positions", "positions"),
            ("--match-binary", "runner"),
            ("--out-dir", "out"),
        ] {
            command.arg(name).arg(self.at(file));
        }
        command
            .args(["--concurrency", "2"])
            .args(extra)
            .output()
            .unwrap()
    }

    fn code(&self, extra: &[&str]) -> i32 {
        self.run(extra).status.code().unwrap()
    }

    fn summary(&self) -> Value {
        serde_json::from_slice(&fs::read(self.at("out/summary.json")).unwrap()).unwrap()
    }

    fn records(&self) -> Vec<Value> {
        let text = fs::read_to_string(self.at("out/pairs.jsonl")).unwrap();
        text.lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn pairs(&self) -> Vec<u64> {
        let mut pairs: Vec<u64> = self
            .records()
            .iter()
            .map(|record| record["pair"].as_u64().unwrap())
            .collect();
        pairs.sort_unstable();
        pairs
    }

    /// Turns a finished run into one that died after `keep` pairs.
    fn cut_off(&self, keep: usize) {
        let ledger = self.at("out/pairs.jsonl");
        let text = fs::read_to_string(&ledger).unwrap();
        let kept: String = text.split_inclusive('\n').take(keep).collect();
        fs::write(ledger, kept + "{\"pair\": 9").unwrap();
        let mut summary = self.summary();
        summary["verdict"] = "running".into();
        fs::write(self.at("out/summary.json"), summary.to_string()).unwrap();
    }
}

#[test]
fn plays_a_fixed_number_of_pairs() {
    let bench = Bench::new(&result(1));
    assert_eq!(bench.code(&["--pairs", "4"]), 0);
    let summary = bench.summary();
    assert_eq!(summary["verdict"], "complete");
    assert_eq!(summary["pair_counts"]["draw"], 4);
    assert_eq!(summary["positions"]["count"], 2);
    assert_eq!(summary["time_control"]["byoyomi_ms"], 1000);
    assert_eq!(bench.pairs(), [0, 1, 2, 3]);
    assert!(
        bench
            .records()
            .iter()
            .all(|r| r["position_index"].as_u64() == Some(r["pair"].as_u64().unwrap() % 2))
    );
    // The output directory is no longer empty.
    assert_eq!(bench.code(&["--pairs", "4"]), 2);
}

#[test]
fn stops_at_the_first_verdict_and_ends_the_other_pair() {
    // Pair 1 never ends by itself.
    let body = format!(
        "case $json in *000001*) exec sleep 600 ;; esac\n{}",
        result(2)
    );
    let bench = Bench::new(&body);
    assert_eq!(bench.code(&["--pairs", "1000", "--sprt", "0,200"]), 0);
    let summary = bench.summary();
    assert_eq!(summary["verdict"], "H1_accepted");
    assert!(summary["pairs_completed"].as_u64().unwrap() < 100);
    assert!(summary["sprt"]["llr"].as_f64() >= summary["sprt"]["upper"].as_f64());
    assert_eq!(summary["errors"], 0);
    assert!(
        bench
            .records()
            .iter()
            .any(|r| r["pair"] == 1 && r["error"] == "cancelled")
    );
    let bench = Bench::new(&result(0));
    assert_eq!(bench.code(&["--pairs", "1000", "--sprt=-200,0"]), 0);
    assert_eq!(bench.summary()["verdict"], "H0_accepted");
}

#[test]
fn aborts_after_too_many_failed_pairs() {
    let bench = Bench::new("exit 3");
    assert_eq!(bench.code(&["--pairs", "50", "--max-errors", "1"]), 1);
    let summary = bench.summary();
    assert_eq!(summary["verdict"], "aborted_errors");
    assert_eq!(summary["pairs_completed"], 0);
    assert!(
        bench.records()[0]["error"]
            .as_str()
            .unwrap()
            .starts_with("exit 3")
    );
}

#[test]
fn resumes_only_the_missing_pairs_of_an_unchanged_run() {
    let bench = Bench::new(&result(2));
    fs::write(bench.at("net"), "one").unwrap();
    let weight = format!("EvalFile={}", bench.at("net").display());
    let run = |pairs: &str, resume: bool| {
        let mut extra = vec!["--pairs", pairs, "--option-both", &weight];
        extra.extend(resume.then_some("--resume"));
        bench.code(&extra)
    };
    assert_eq!(run("6", false), 0);
    assert_eq!(run("6", true), 2, "a finished run");
    let started = bench.summary()["started_at"].clone();
    bench.cut_off(2);
    fs::write(bench.at("net"), "two").unwrap();
    assert_eq!(run("6", true), 2, "another weight");
    fs::write(bench.at("net"), "one").unwrap();
    assert_eq!(run("7", true), 2, "another limit");
    assert_eq!(run("6", true), 0);
    let summary = bench.summary();
    assert_eq!(summary["pairs_completed"], 6);
    assert_eq!(summary["started_at"], started);
    assert_eq!(summary["resumed_at"].as_array().unwrap().len(), 1);
    assert_eq!(bench.pairs(), [0, 1, 2, 3, 4, 5]);
}

#[test]
fn archived_pairs_are_checked_before_a_resume() {
    let bench = Bench::new(&result(2));
    let archived = ["--pairs", "4", "--archive-pairs"];
    assert_eq!(bench.code(&archived), 0);
    assert!(!bench.at("out/pairs").exists());
    bench.cut_off(2);
    assert_eq!(bench.code(&["--pairs", "4", "--resume"]), 2);
    let archive = bench.at("out/pairs.zipdata");
    let original = fs::read(&archive).unwrap();
    let span = bench_span(&bench);
    let mut broken = original.clone();
    broken[span.0] ^= 1;
    fs::write(&archive, broken).unwrap();
    let resume = ["--pairs", "4", "--archive-pairs", "--resume"];
    assert_eq!(bench.code(&resume), 2);
    fs::write(&archive, &original).unwrap();
    assert_eq!(bench.code(&resume), 0);
    let zip = &original[span.0..span.0 + span.1];
    assert!(zip.starts_with(b"PK\x03\x04"));
    for part in [&b"kifu/game.csa"[..], b"V2.2\n%TORYO\n", b"PK\x05\x06"] {
        assert!(zip.windows(part.len()).any(|window| window == part));
    }
}

/// Offset and length of the first archived pair. The ledger's last line is cut.
fn bench_span(bench: &Bench) -> (usize, usize) {
    let text = fs::read_to_string(bench.at("out/pairs.jsonl")).unwrap();
    let record: Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
    let number = |key: &str| record["archive"][key].as_u64().unwrap() as usize;
    (number("offset"), number("length"))
}

#[test]
fn a_shard_plays_only_its_pairs() {
    let bench = Bench::new(&result(2));
    assert_eq!(bench.code(&["--pairs", "8", "--only", "1:8:3"]), 0);
    assert_eq!(bench.pairs(), [1, 4, 7]);
    assert_eq!(bench.summary()["pairs_limit"], 3);
}

#[test]
fn refuses_bad_arguments() {
    let bench = Bench::new(&result(2));
    for bad in [
        &["--pairs", "0"][..],
        &["--pairs", "x"],
        &["--pairs"],
        &["--pairs", "8", "--only", "0:8:2", "--sprt", "0,10"],
        &["--pairs", "8", "--only", "8:8:2"],
        &["--pairs", "8", "--only", "1:2"],
        &["--pairs", "8", "--sprt", "10,0"],
        &["--pairs", "8", "--sprt", "0,10", "--alpha", "2"],
        &[
            "--pairs",
            "8",
            "--time",
            "9",
            "--inc",
            "1",
            "--byoyomi",
            "9",
        ],
        &["--pairs", "8", "--concurrency", "0"],
        &["--pairs", "8", "--option1", "Threads"],
        &["--pairs", "8", "--engine1", "/nowhere"],
        &["--pairs", "8", "--resume"],
        &["--pairs", "8", "--unknown", "1"],
    ] {
        assert_eq!(bench.code(bad), 2, "{bad:?}");
    }
    assert!(!bench.at("out").exists());
    assert_eq!(bench.code(&["--help"]), 0);
}
