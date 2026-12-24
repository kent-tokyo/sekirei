//! Checks a runner's `summary.json` against its own pair records.

use serde_json::Value;

use crate::Error;
use crate::elo::estimate;
use crate::records::{PairRecords, Wdl};
use crate::sprt::{Sprt, SprtResult, Verdict};

/// What was recomputed, and every field of the summary that disagrees.
#[derive(Debug, Clone)]
pub struct Verification {
    /// Pair counts recomputed from the records.
    pub pairs: Wdl,
    /// SPRT recomputed with the summary's hypotheses, if the run used SPRT.
    pub sprt: Option<SprtResult>,
    /// Human-readable disagreements; empty when the summary is reproduced.
    pub mismatches: Vec<String>,
}

fn counts(summary: &Value, key: &str, names: [&str; 3]) -> Result<Wdl, Error> {
    let get = |name: &str| {
        summary[key][name]
            .as_u64()
            .ok_or_else(|| Error::new(format!("summary is missing {key}.{name}")))
    };
    Ok(Wdl {
        wins: get(names[0])?,
        draws: get(names[1])?,
        losses: get(names[2])?,
    })
}

/// Recomputes a run's counts, Elo and SPRT and compares them with `summary`.
pub fn verify(summary: &str, records: &PairRecords) -> Result<Verification, Error> {
    let summary: Value =
        serde_json::from_str(summary).map_err(|_| Error::new("summary is not valid JSON"))?;
    let pairs = records.pair_counts();
    let games = records.game_counts();
    let mut mismatches = Vec::new();

    let inconsistent = records.inconsistent_pairs();
    if let Some(first) = inconsistent.first() {
        mismatches.push(format!(
            "pairs.jsonl: games do not give the recorded outcome in {} pair(s), first is pair {first}",
            inconsistent.len()
        ));
    }

    let stated_pairs = counts(&summary, "pair_counts", ["win", "draw", "loss"])?;
    if stated_pairs != pairs {
        mismatches.push(format!(
            "pair_counts: summary {stated_pairs:?}, records {pairs:?}"
        ));
    }
    let stated_games = counts(
        &summary,
        "game_counts",
        ["engine1_wins", "draws", "engine2_wins"],
    )?;
    if stated_games != games {
        mismatches.push(format!(
            "game_counts: summary {stated_games:?}, records {games:?}"
        ));
    }

    // The runner rounds Elo to 2 decimals and the LLR to 4.
    let mut close = |name: &str, stated: Option<f64>, actual: f64, tolerance: f64| {
        if let Some(stated) = stated
            && (stated - actual).abs() > tolerance
        {
            mismatches.push(format!("{name}: summary {stated}, records {actual:.4}"));
        }
    };
    let pair_elo = estimate(pairs);
    let game_elo = estimate(games);
    close(
        "pair_elo",
        summary["pair_elo"].as_f64(),
        pair_elo.elo,
        0.006,
    );
    close(
        "pair_elo_ci95",
        summary["pair_elo_ci95"].as_f64(),
        pair_elo.margin,
        0.006,
    );
    close(
        "game_elo",
        summary["game_elo"].as_f64(),
        game_elo.elo,
        0.006,
    );
    close(
        "game_elo_ci95",
        summary["game_elo_ci95"].as_f64(),
        game_elo.margin,
        0.006,
    );

    let stated = &summary["sprt"];
    let sprt = if stated.is_null() {
        None
    } else {
        let number = |name: &str| {
            stated[name]
                .as_f64()
                .ok_or_else(|| Error::new(format!("summary is missing sprt.{name}")))
        };
        let test = Sprt {
            elo0: number("elo0")?,
            elo1: number("elo1")?,
            alpha: number("alpha")?,
            beta: number("beta")?,
        };
        let result = test.judge(pairs)?;
        close("sprt.llr", stated["llr"].as_f64(), result.llr, 0.00006);
        let verdict = summary["verdict"].as_str().unwrap_or("");
        let agrees = match result.verdict {
            Verdict::AcceptH1 => verdict == "H1_accepted",
            Verdict::AcceptH0 => verdict == "H0_accepted",
            Verdict::Undecided => !matches!(verdict, "H1_accepted" | "H0_accepted"),
        };
        if !agrees {
            mismatches.push(format!(
                "verdict: summary {verdict:?}, records {:?}",
                result.verdict
            ));
        }
        Some(result)
    };

    Ok(Verification {
        pairs,
        sprt,
        mismatches,
    })
}
