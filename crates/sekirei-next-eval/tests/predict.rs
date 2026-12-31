//! The predictors on synthetic cutoffs with a known cause.

use sekirei_next_eval::input::{Record, parse};
use sekirei_next_eval::predict::*;

#[allow(dead_code)]
#[path = "../examples/predict_rfp.rs"]
mod predict_rfp;

const FIXTURE: &str = include_str!("fixtures/rfp.jsonl");

/// 40 roots with 8 depths. A cutoff is overturned when the raw evaluation is
/// below beta, except in every fifth root.
fn synthetic() -> Vec<Example> {
    (0..320)
        .map(|i| {
            let (root, depth) = (i / 8, i % 8 + 1);
            let below = (root * 7 + depth * 3) % 11 < 2;
            Example {
                root: format!("r{root}"),
                depth,
                slack: i64::from(i * 37 % 500),
                improving: i % 3 == 0,
                raw_over_beta: if below { -80 } else { 120 },
                weight: 1.0,
                overturned: below && root % 5 != 0,
            }
        })
        .collect()
}

#[test]
fn a_root_stays_in_one_fold_and_folds_are_balanced() {
    let data = synthetic();
    let fold = folds(&data, 3);
    for (e, f) in data.iter().zip(&fold) {
        let first = data.iter().position(|x| x.root == e.root).unwrap();
        assert_eq!(fold[first], *f);
    }
    for f in 0..FOLDS {
        assert_eq!(fold.iter().filter(|&&x| x == f).count(), 64);
    }
    assert_eq!(fold, folds(&data, 3));
    assert_ne!(fold, folds(&data, 4));
}

#[test]
fn models_that_see_the_raw_evaluation_find_its_effect() {
    let data = synthetic();
    let score = |m| brier(&data, &cross_validate(m, &data, 1), false);
    let depth = score(Model::Depth);
    for m in [Model::RawTable, Model::LogisticRaw] {
        assert!(score(m) < 0.5 * depth, "{} {}", m.name(), score(m));
        let p = cross_validate(m, &data, 1);
        let base = cross_validate(Model::Depth, &data, 1);
        assert!(brier_gain_interval(&data, &base, &p, 1).1 < 0.0);
        assert!(found(&data, &p, 0.2, true).0 > 0.99);
    }
    for m in [Model::SlackTable, Model::Logistic] {
        assert!(score(m) > 0.8 * depth, "{} {}", m.name(), score(m));
    }
}

#[test]
fn tied_predictions_share_the_budget() {
    let data = synthetic();
    let flat = vec![0.1; data.len()];
    let (share, per_thousand) = found(&data, &flat, 0.25, false);
    assert!((share - 0.25).abs() < 1e-12);
    let rate = data.iter().filter(|e| e.overturned).count() as f64 / data.len() as f64;
    assert!((per_thousand - 1000.0 * rate).abs() < 1e-9);
}

#[test]
fn a_cell_never_seen_gets_the_overall_rate() {
    let data = synthetic();
    let shallow: Vec<&Example> = data.iter().filter(|e| e.depth == 1).collect();
    let rate = shallow.iter().filter(|e| e.overturned).count() as f64 / shallow.len() as f64;
    assert_eq!(Model::Depth.fit(&shallow).predict(&data[4]), rate);
}

#[test]
fn examples_keep_decided_records_with_every_feature() {
    let records: Vec<Record> = parse(FIXTURE).unwrap();
    let data = examples(&records, 2);
    assert_eq!(data.len(), 4);
    assert_eq!(data[0].raw_over_beta, -10);
    assert_eq!(data[0].weight, 7.5);
    assert!(data[0].overturned && !data[1].overturned);
    assert!(examples(&records, 0).is_empty());
    let mut bare = records.clone();
    bare[0].raw_eval = None;
    assert_eq!(examples(&bare, 2).len(), 3);
}

#[test]
fn the_command_reports_or_says_why_not() {
    let run =
        |args: &[&str]| predict_rfp::run(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>());
    let fixture = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/rfp.jsonl");
    assert!(run(&["2"]).unwrap_err().starts_with("usage"));
    assert!(run(&["x", fixture]).is_err());
    assert!(run(&["2", "missing.jsonl"]).is_err());
    assert!(run(&["2", concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")]).is_err());
    assert!(
        run(&["2", fixture])
            .unwrap_err()
            .contains("2 of 4 overturned, 1 roots")
    );
    // Ten copies of the fixture under different roots.
    let text: String = (0..10)
        .map(|i| {
            FIXTURE
                .replace("synthetic", &format!("run{i}"))
                .replace("\"r1\"", &format!("\"root{i}\""))
        })
        .collect();
    let report = report(&parse(&text).unwrap(), 2).unwrap();
    assert!(report.contains("40 cutoffs, 20 overturned, 10 roots"));
    assert!(report.contains("| logistic: + raw - beta |"));
    assert!(report.contains("Calibration"));
}
