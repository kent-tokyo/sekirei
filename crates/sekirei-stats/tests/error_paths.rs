//! Failure verdicts and rejected inputs that the unit tests do not reach.

use sekirei_stats::gate::{Model, Verdict, elo_gate, parse_games, sprt_gate};
use sekirei_stats::{Sprt, cli};

fn test(alpha: f64) -> Sprt {
    Sprt {
        elo0: 0.0,
        elo1: 50.0,
        alpha,
        beta: 0.05,
    }
}

#[test]
fn gate_reports_reaching_the_lower_bound() {
    let text = "{\"result\":\"baseline_win\"}\n".repeat(200);
    let games = parse_games(&text).unwrap();
    for model in [Model::Wald, Model::Trinomial] {
        let report = sprt_gate(&games, &test(0.05), model, false).unwrap();
        assert!(matches!(report.verdict, Verdict::Fail));
        assert!(report.reason.contains("lower bound"), "{}", report.reason);
    }
}

#[test]
fn gate_reports_reaching_the_upper_bound() {
    let text = "{\"result\":\"candidate_win\"}\n".repeat(200);
    let games = parse_games(&text).unwrap();
    let report = sprt_gate(&games, &test(0.05), Model::Wald, false).unwrap();
    assert!(matches!(report.verdict, Verdict::Pass));
    assert!(report.reason.contains("upper bound"), "{}", report.reason);
}

#[test]
fn blank_lines_are_skipped_and_many_draws_are_flagged() {
    let text = "\n{\"result\":\"draw\"}\n\n".repeat(10);
    let games = parse_games(&text).unwrap();
    assert_eq!(games.len(), 10);
    let report = elo_gate(&games, 10.0, -10.0).unwrap();
    assert!(report.warnings.iter().any(|w| w.contains("draws")));
}

#[test]
fn bounds_must_be_finite() {
    let error = test(f64::from_bits(1)).bounds().unwrap_err();
    assert!(error.to_string().contains("not finite"));
}

#[test]
fn positions_rejects_a_count_that_is_not_a_number() {
    let args = ["positions", "unused", "many"].map(String::from);
    let error = cli::run(&args, &mut Vec::new()).unwrap_err();
    assert!(error.to_string().contains("count must be a number"));
}

#[test]
fn rank_prints_a_table_and_the_next_candidate() {
    let path = std::env::temp_dir().join(format!("sekirei-rank-{}.txt", std::process::id()));
    let args = ["rank".to_string(), path.to_str().unwrap().to_string()];
    for (text, last) in [
        ("a 5 0 5\nb 5 0 5\n", "play more games with: "),
        ("a 90 0 10\nb 10 0 90\n", "the leader is at least 95%"),
    ] {
        std::fs::write(&path, text).unwrap();
        let mut out = Vec::new();
        assert!(cli::run(&args, &mut out).unwrap());
        let out = String::from_utf8(out).unwrap();
        assert!(out.contains("P(best)") && out.contains(last), "{out}");
    }
    let _ = std::fs::remove_file(&path);
}
