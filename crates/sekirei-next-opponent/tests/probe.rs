//! `opponent-probe` against a small fake USI engine.
#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// Plays `2g2f` below 100 nodes and `7g7f` from there. A position that
/// contains `resign` answers without a score, as a mated engine does.
const ENGINE: &str = r#"#!/bin/sh
while read -r command a b rest; do
  case "$command" in
    usi) echo usiok ;;
    isready) echo readyok ;;
    position) position="$a $b $rest" ;;
    go)
      case "$position" in
        *mated*) echo "bestmove resign" ;;
        *)
          if [ "$b" -lt 100 ]; then move=2g2f; else move=7g7f; fi
          case "$position" in
            *2g2f) echo "info depth 3 score cp 300" ;;
            *win) echo "info depth 3 score mate -2" ;;
            *) echo "info depth 3 score cp 0" ;;
          esac
          echo "bestmove $move" ;;
      esac ;;
    quit) exit 0 ;;
  esac
done
"#;

fn probe(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_opponent-probe"))
        .args(args)
        .output()
        .expect("opponent-probe runs")
}

fn text(path: &Path) -> &str {
    path.to_str().expect("UTF-8 path")
}

fn write(dir: &Path, name: &str, contents: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, contents).expect("fixture");
    path
}

#[test]
fn run_report_and_estimate() {
    let dir = std::env::temp_dir().join(format!("opponent-probe-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temporary directory");
    let engine = write(&dir, "engine.sh", ENGINE);
    std::fs::set_permissions(&engine, std::fs::Permissions::from_mode(0o755)).expect("executable");
    let suite = write(
        &dir,
        "suite.jsonl",
        concat!(
            r#"{"id":"a","position":"startpos","trap":"2g2f","source":"test"}"#,
            "\n",
            r#"{"id":"b","position":"sfen mated","source":"test"}"#,
            "\n",
        ),
    );
    let out = dir.join("out.jsonl");
    let _ = std::fs::remove_file(&out);
    let run = [
        "run",
        text(&suite),
        text(&out),
        "--engine",
        text(&engine),
        "--option",
        "Hash=1",
        "--budgets",
        "10,1000",
        "--repeats",
        "2",
        "--verify",
        "1000",
        "--jobs",
        "1",
    ];
    // The mated position has no score in its ladder: the run stops and says so.
    let failed = probe(&run);
    assert!(!failed.status.success());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("no move or score"));
    // An existing output is never overwritten.
    assert!(!probe(&run).status.success());

    let one = write(
        &dir,
        "one.jsonl",
        r#"{"id":"a","position":"startpos","trap":"2g2f","source":"test"}"#,
    );
    std::fs::remove_file(&out).expect("previous output");
    let mut run = run;
    run[1] = text(&one);
    assert!(probe(&run).status.success());

    let report = probe(&["report", text(&one), text(&out), "--threshold", "0.05"]);
    let report = String::from_utf8_lossy(&report.stdout).into_owned();
    assert!(
        report.contains("deep move 7g7f, safe from 1000 nodes"),
        "{report}"
    );
    assert!(report.contains("| 2/2 |"), "{report}");

    let estimate = probe(&[
        "estimate",
        text(&one),
        text(&out),
        "--opponent",
        text(&out),
        "--trials",
        "5",
    ]);
    assert!(estimate.status.success());
    assert!(String::from_utf8_lossy(&estimate.stdout).contains("| 80 | 1.000 | 1.000 |"));

    // Verification can be skipped, and bad arguments are refused.
    let skipped = dir.join("skipped.jsonl");
    let _ = std::fs::remove_file(&skipped);
    run[2] = text(&skipped);
    run[12] = "0";
    assert!(probe(&run).status.success());
    for bad in [
        vec!["report"],
        vec!["other", text(&one), text(&out)],
        vec!["report", text(&one), text(&out), "--threshold"],
        vec!["report", text(&one), text(&out), "--unknown", "1"],
        vec!["report", text(&one), text(&out), "--trials", "many"],
        vec!["estimate", text(&one), text(&out)],
        vec!["report", text(&dir), text(&out)],
    ] {
        assert!(!probe(&bad).status.success(), "{bad:?}");
    }
    std::fs::remove_dir_all(&dir).expect("clean up");
}

#[test]
fn a_mated_reply_is_recorded_as_lost() {
    let dir = std::env::temp_dir().join(format!("opponent-probe-mated-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temporary directory");
    // Scores the ladder, but not the position after the chosen move.
    let engine = write(&dir, "engine.sh", &ENGINE.replace("*mated*)", "*moves*)"));
    std::fs::set_permissions(&engine, std::fs::Permissions::from_mode(0o755)).expect("executable");
    let suite = write(
        &dir,
        "suite.jsonl",
        r#"{"id":"a","position":"startpos","source":"test"}"#,
    );
    let out = dir.join("out.jsonl");
    let _ = std::fs::remove_file(&out);
    let run = probe(&[
        "run",
        text(&suite),
        text(&out),
        "--engine",
        text(&engine),
        "--budgets",
        "10",
        "--verify",
        "100",
    ]);
    assert!(run.status.success(), "{run:?}");
    let records = std::fs::read_to_string(&out).expect("records");
    assert!(records.contains(r#""score":{"mate":false}"#), "{records}");
    std::fs::remove_dir_all(&dir).expect("clean up");
}
