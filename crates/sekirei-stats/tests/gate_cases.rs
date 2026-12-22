//! `fixtures/gate_cases.json` holds what `veridict` 0.19.7, the library the
//! match runner used before, returned for the same games.

use sekirei_stats::gate::{Model, Verdict, elo_gate, parse_games, sprt_gate, tally};
use sekirei_stats::{Sprt, Wdl};
use serde_json::Value;

const TEST: Sprt = Sprt {
    elo0: 0.0,
    elo1: 20.0,
    alpha: 0.05,
    beta: 0.05,
};

fn close(actual: f64, expected: &Value) {
    let expected = expected.as_f64().unwrap();
    assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
}

#[test]
fn recorded_outputs_are_reproduced() {
    let cases: Value = serde_json::from_str(include_str!("fixtures/gate_cases.json")).unwrap();
    for case in cases.as_array().unwrap() {
        let text: Vec<&str> = case["games"]
            .as_array()
            .unwrap()
            .iter()
            .map(|line| line.as_str().unwrap())
            .collect();
        let games = parse_games(&text.join("\n")).unwrap();

        let ci = &case["ci"];
        let report = elo_gate(&games, 20.0, -10.0).unwrap();
        close(report.effect, &ci["effect"]);
        close(report.ci_low, &ci["low"]);
        close(report.ci_high, &ci["high"]);
        assert_eq!(
            report.reason,
            ci["reason"].as_str().unwrap(),
            "{}",
            case["name"]
        );
        assert_eq!(
            serde_json::json!(report.warnings),
            ci["warnings"],
            "{}",
            case["name"]
        );

        for expected in case["sprt"].as_array().unwrap() {
            let model = match expected["model"].as_str().unwrap() {
                "wald" => Model::Wald,
                _ => Model::Trinomial,
            };
            let paired = expected["paired"].as_bool().unwrap();
            let report = sprt_gate(&games, &TEST, model, paired).unwrap();
            assert_eq!(
                report.reason,
                expected["reason"].as_str().unwrap(),
                "{}",
                case["name"]
            );
            close(report.llr, &expected["llr"]);
            close(report.decision_llr, &expected["decision_llr"]);
            assert_eq!(report.analyzed, expected["analyzed"].as_u64().unwrap());
            assert_eq!(report.available, expected["available"].as_u64().unwrap());
        }
    }
}

#[test]
fn verdicts_and_statuses() {
    let line = r#"{"result":"candidate_win"}"#;
    let strong = parse_games(&format!("{line}\n").repeat(400)).unwrap();
    assert_eq!(
        elo_gate(&strong, 20.0, -10.0).unwrap().verdict,
        Verdict::Pass
    );
    let losses = strong_as(&strong, "baseline_win");
    assert_eq!(
        elo_gate(&losses, 20.0, -10.0).unwrap().verdict,
        Verdict::Fail
    );
    let fail = sprt_gate(&losses, &TEST, Model::Wald, false).unwrap();
    assert_eq!(fail.verdict, Verdict::Fail);

    let crashed = parse_games(r#"{"candidate_status":"crash","baseline_status":"ok"}"#).unwrap();
    assert_eq!(tally(&crashed), Wdl::default());
    let report = elo_gate(&crashed, 20.0, -10.0).unwrap();
    assert_eq!(report.verdict, Verdict::Inconclusive);
    assert_eq!(report.warnings.len(), 2, "{:?}", report.warnings);

    assert!(sprt_gate(&[], &TEST, Model::Wald, false).is_err());
    assert!(elo_gate(&strong, 0.0, 1.0).is_err());
    let three = parse_games(&format!("{}\n", r#"{"id":"a","result":"draw"}"#).repeat(3)).unwrap();
    assert!(sprt_gate(&three, &TEST, Model::Trinomial, true).is_err());
}

fn strong_as(games: &[sekirei_stats::gate::Game], result: &str) -> Vec<sekirei_stats::gate::Game> {
    let line = format!("{{\"result\":\"{result}\"}}\n");
    parse_games(&line.repeat(games.len())).unwrap()
}

#[test]
fn bad_records_are_rejected() {
    for bad in [
        "x",
        "[]",
        "{}",
        r#"{"result":"win"}"#,
        r#"{"result":1}"#,
        r#"{"candidate_status":"late"}"#,
    ] {
        assert!(parse_games(bad).is_err(), "{bad}");
    }
}
