//! Re-judges the recorded SPRT of PR #322 (842 pairs, H0 accepted).

use std::path::PathBuf;

use sekirei_stats::verify::verify;
use sekirei_stats::{PairRecords, Sprt, Verdict, Wdl, estimate, estimate_paired};

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/h0-mate3")
}

fn read(name: &str) -> String {
    std::fs::read_to_string(fixture().join(name)).unwrap()
}

fn records() -> PairRecords {
    PairRecords::parse(&read("pairs.jsonl")).unwrap()
}

fn cli(args: &[&str]) -> (Result<bool, String>, String) {
    let args: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
    let mut out = Vec::new();
    let result = sekirei_stats::cli::run(&args, &mut out).map_err(|e| e.to_string());
    (result, String::from_utf8(out).unwrap())
}

#[test]
fn recorded_run_is_reproduced() {
    let report = verify(&read("summary.json"), &records()).unwrap();
    assert_eq!(report.mismatches, Vec::<String>::new());
    assert_eq!(report.pairs.total(), 842);
    assert_eq!(report.sprt.unwrap().verdict, Verdict::AcceptH0);
}

#[test]
fn every_tampered_field_is_reported() {
    let mut summary: serde_json::Value = serde_json::from_str(&read("summary.json")).unwrap();
    summary["pair_counts"]["win"] = 101.into();
    summary["game_counts"]["draws"] = 5.into();
    summary["pair_elo"] = 1.0.into();
    summary["sprt"]["llr"] = 3.0.into();
    summary["verdict"] = "H1_accepted".into();
    let report = verify(&summary.to_string(), &records()).unwrap();
    assert_eq!(report.mismatches.len(), 5, "{:?}", report.mismatches);
}

#[test]
fn fixed_game_runs_have_no_sprt() {
    let mut summary: serde_json::Value = serde_json::from_str(&read("summary.json")).unwrap();
    summary["sprt"] = serde_json::Value::Null;
    let report = verify(&summary.to_string(), &records()).unwrap();
    assert!(report.sprt.is_none());
    assert!(report.mismatches.is_empty());
}

#[test]
fn incomplete_summaries_are_errors() {
    assert!(verify("{", &records()).is_err());
    assert!(verify("{}", &records()).is_err());
    let mut summary: serde_json::Value = serde_json::from_str(&read("summary.json")).unwrap();
    summary["sprt"] = serde_json::json!({});
    assert!(verify(&summary.to_string(), &records()).is_err());
}

#[test]
fn undecided_and_h1_verdicts() {
    let test = Sprt::default();
    let h1 = Wdl {
        wins: 700,
        draws: 300,
        losses: 500,
    };
    assert_eq!(test.judge(h1).unwrap().verdict, Verdict::AcceptH1);
    let empty = test.judge(Wdl::default()).unwrap();
    assert_eq!(empty.verdict, Verdict::Undecided);
    assert_eq!(empty.llr, 0.0);
    assert!(estimate(Wdl::default()).margin.is_infinite());
    for bad in [
        Sprt {
            elo0: 5.0,
            elo1: 0.0,
            ..test
        },
        Sprt {
            elo1: f64::NAN,
            ..test
        },
        Sprt { alpha: 0.0, ..test },
        Sprt {
            alpha: 0.6,
            beta: 0.6,
            ..test
        },
    ] {
        assert!(
            bad.judge(h1)
                .unwrap_err()
                .to_string()
                .starts_with("SPRT needs")
        );
    }
}

#[test]
fn record_parsing_rejects_bad_lines() {
    let good = r#"{"pair":0,"position_index":0,"outcome":"loss","engine1_wins":0,"draws":0,"engine2_wins":2}"#;
    let parsed =
        PairRecords::parse(&format!("\n{good}\n{{\"pair\":1,\"error\":\"x\"}}\n")).unwrap();
    assert_eq!((parsed.pairs.len(), parsed.failed), (1, 1));
    assert_eq!(parsed.pair_counts().losses, 1);
    for bad in [
        "not json".to_owned(),
        good.replace("loss", "lost"),
        good.replace("\"pair\":0", "\"pair\":\"0\""),
        format!("{good}\n{good}"),
    ] {
        assert!(PairRecords::parse(&bad).is_err(), "{bad}");
    }
}

#[test]
fn commands() {
    let dir = fixture();
    let dir = dir.to_str().unwrap();
    let (result, out) = cli(&["verify", dir]);
    assert_eq!(result, Ok(true), "{out}");
    assert!(out.contains("pairs 842 W/D/L 100/520/222"), "{out}");
    assert!(out.contains("LLR -2.9623"), "{out}");

    let (result, out) = cli(&["positions", dir, "3"]);
    assert_eq!(result, Ok(true));
    assert_eq!(out.lines().count(), 4, "{out}");
    let (_, out) = cli(&["positions", dir]);
    assert_eq!(out.lines().count(), 11);

    for bad in [
        vec![],
        vec!["verify"],
        vec!["positions", dir, "x"],
        vec!["verify", "/nonexistent"],
    ] {
        assert!(cli(&bad).0.is_err(), "{bad:?}");
    }
}

#[test]
fn mismatches_are_printed() {
    let dir = std::env::temp_dir().join(format!("sekirei-stats-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("pairs.jsonl"), read("pairs.jsonl")).unwrap();
    let summary = read("summary.json").replace("H0_accepted", "H1_accepted");
    std::fs::write(dir.join("summary.json"), summary).unwrap();
    let (result, out) = cli(&["verify", dir.to_str().unwrap()]);
    std::fs::remove_dir_all(dir).unwrap();
    assert_eq!(result, Ok(false));
    assert!(out.contains("MISMATCH"), "{out}");
}

#[test]
fn binary_exit_codes() {
    let exe = env!("CARGO_BIN_EXE_sekirei-stats");
    let status = |args: &[&str]| {
        std::process::Command::new(exe)
            .args(args)
            .output()
            .unwrap()
            .status
            .code()
    };
    let dir = fixture();
    assert_eq!(status(&["verify", dir.to_str().unwrap()]), Some(0));
    assert_eq!(status(&[]), Some(2));

    let broken = std::env::temp_dir().join(format!("sekirei-stats-{}", std::process::id()));
    std::fs::create_dir_all(&broken).unwrap();
    std::fs::copy(dir.join("pairs.jsonl"), broken.join("pairs.jsonl")).unwrap();
    let summary = read("summary.json").replace("H0_accepted", "H1_accepted");
    std::fs::write(broken.join("summary.json"), summary).unwrap();
    assert_eq!(status(&["verify", broken.to_str().unwrap()]), Some(1));
    std::fs::remove_dir_all(broken).unwrap();
}

#[test]
fn pairs_that_contradict_their_games_are_reported() {
    let text = read("pairs.jsonl").replacen("\"outcome\": \"draw\"", "\"outcome\": \"win\"", 1);
    let report = verify(&read("summary.json"), &PairRecords::parse(&text).unwrap()).unwrap();
    assert!(
        report.mismatches[0].contains("in 1 pair(s)"),
        "{:?}",
        report.mismatches
    );
    for (games, outcome) in [((0, 1, 1), "loss"), ((2, 0, 0), "win"), ((1, 1, 0), "win")] {
        let (wins, draws, losses) = games;
        let line = format!(
            r#"{{"pair":0,"position_index":0,"outcome":"{outcome}","engine1_wins":{wins},"draws":{draws},"engine2_wins":{losses}}}"#
        );
        assert!(
            PairRecords::parse(&line)
                .unwrap()
                .inconsistent_pairs()
                .is_empty()
        );
    }
}

#[test]
fn paired_error_is_narrower_when_colours_cancel() {
    let records = records();
    let paired = estimate_paired(&records);
    let independent = estimate(records.game_counts());
    assert!((paired.elo - independent.elo).abs() < 1e-9);
    assert!(paired.margin < independent.margin);
    assert!(
        estimate_paired(&PairRecords::default())
            .margin
            .is_infinite()
    );
}
