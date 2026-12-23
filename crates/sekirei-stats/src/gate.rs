//! The match runner's pass/fail gate over per-game records.
//!
//! Two decisions are offered: a confidence interval on Elo against thresholds,
//! and a sequential probability ratio test that stops at the first game (or
//! pair) crossing a bound. Both reproduce the outputs the runner printed when
//! it used an external library; `tests/gate_cases.rs` holds those outputs.

use std::collections::HashMap;

use serde_json::Value;

use crate::Error;
use crate::records::{Outcome, Wdl};
use crate::sprt::{Sprt, log_likelihood_ratio};

/// Normal quantile of a two-sided 95% interval.
const Z_95: f64 = 1.959963986120195;
/// Keeps a shutout from producing an infinite Elo.
const SCORE_EPSILON: f64 = 1e-4;

/// One line of a per-game `.jsonl` file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Game {
    /// One based line number.
    pub line: usize,
    /// Games sharing an id are a colour-reversed pair.
    pub id: Option<String>,
    /// Result for engine1, absent when the game produced none.
    pub outcome: Option<Outcome>,
    /// Number of sides reporting a timeout, crash or invalid status.
    pub failures: u64,
}

/// Parses per-game records. Every line needs a `result` of `candidate_win`,
/// `baseline_win` or `draw`, or a `baseline_status`/`candidate_status`.
pub fn parse_games(text: &str) -> Result<Vec<Game>, Error> {
    let mut games = Vec::new();
    for (index, raw) in text.lines().enumerate() {
        if raw.trim().is_empty() {
            continue;
        }
        let line = index + 1;
        let fail = |what: String| Error::new(format!("line {line}: {what}"));
        let value: Value =
            serde_json::from_str(raw).map_err(|e| fail(format!("invalid JSON ({e})")))?;
        if !value.is_object() {
            return Err(fail("expected an object".to_owned()));
        }
        let string = |key: &str| match value.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(text)) => Ok(Some(text.as_str())),
            Some(_) => Err(fail(format!("`{key}` must be a string"))),
        };
        let mut failures = 0;
        let mut has_status = false;
        for key in ["baseline_status", "candidate_status"] {
            match string(key)? {
                None => continue,
                Some("ok") => {}
                Some("timeout" | "crash" | "invalid") => failures += 1,
                Some(other) => return Err(fail(format!("unrecognized {key} {other:?}"))),
            }
            has_status = true;
        }
        let outcome = match string("result")? {
            None => None,
            Some("candidate_win") => Some(Outcome::Win),
            Some("baseline_win") => Some(Outcome::Loss),
            Some("draw") => Some(Outcome::Draw),
            Some(other) => return Err(fail(format!("unrecognized result {other:?}"))),
        };
        if outcome.is_none() && !has_status {
            return Err(fail("record has no result and no status".to_owned()));
        }
        games.push(Game {
            line,
            id: string("id")?.map(str::to_owned),
            outcome,
            failures,
        });
    }
    Ok(games)
}

/// Counts the results of individual games.
pub fn tally(games: &[Game]) -> Wdl {
    let mut counts = Wdl::default();
    for outcome in games.iter().filter_map(|game| game.outcome) {
        counts.add(outcome);
    }
    counts
}

/// Outcome of a gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// The change passes.
    Pass,
    /// The change fails.
    Fail,
    /// Not enough evidence either way.
    Inconclusive,
}

/// Result of [`elo_gate`].
#[derive(Debug, Clone, PartialEq)]
pub struct EloReport {
    /// Elo difference of engine1.
    pub effect: f64,
    /// Lower end of the 95% interval.
    pub ci_low: f64,
    /// Upper end of the 95% interval.
    pub ci_high: f64,
    /// Decision.
    pub verdict: Verdict,
    /// Why.
    pub reason: String,
    /// Advisory notes that do not change the decision.
    pub warnings: Vec<String>,
}

fn elo_from_score(score: f64) -> f64 {
    let score = score.clamp(SCORE_EPSILON, 1.0 - SCORE_EPSILON);
    -400.0 * (1.0 / score - 1.0).log10()
}

/// Wilson interval, treating every game as one Bernoulli trial. This is wider
/// than the true trinomial interval, so it errs towards inconclusive.
fn wilson(score: f64, n: f64) -> (f64, f64) {
    let z = Z_95;
    let denom = 1.0 + z * z / n;
    let center = (score + z * z / (2.0 * n)) / denom;
    let margin = (z / denom) * (score * (1.0 - score) / n + z * z / (4.0 * n * n)).sqrt();
    (
        (center - margin).clamp(0.0, 1.0),
        (center + margin).clamp(0.0, 1.0),
    )
}

fn repeated_id_warning(games: &[Game]) -> Option<String> {
    let mut counts: HashMap<&str, u64> = HashMap::new();
    for id in games.iter().filter_map(|game| game.id.as_deref()) {
        *counts.entry(id).or_insert(0) += 1;
    }
    let tagged: u64 = counts.values().sum();
    let most = counts.values().copied().max().unwrap_or(0);
    (tagged >= 10 && most >= 3).then(|| {
        format!(
            "low id diversity: one id repeated {most} times among {tagged} id-tagged trial(s) - \
             looks like the same test case was logged multiple times, not independent samples"
        )
    })
}

/// Passes only if the lower end of the Elo interval reaches `pass_above`, and
/// fails only if the upper end is at or below `fail_below`.
pub fn elo_gate(games: &[Game], pass_above: f64, fail_below: f64) -> Result<EloReport, Error> {
    if !(pass_above.is_finite() && fail_below.is_finite() && fail_below <= pass_above) {
        return Err(Error::new("gate needs finite fail_below <= pass_above"));
    }
    let counts = tally(games);
    let n = counts.total();
    let (effect, ci_low, ci_high) = if n == 0 {
        (0.0, 0.0, 0.0)
    } else {
        let score = (counts.wins as f64 + 0.5 * counts.draws as f64) / n as f64;
        let (low, high) = wilson(score, n as f64);
        (
            elo_from_score(score),
            elo_from_score(low),
            elo_from_score(high),
        )
    };
    let (verdict, reason) = if n == 0 {
        (
            Verdict::Inconclusive,
            "no trials to compute an Elo difference".to_owned(),
        )
    } else if n < 2 {
        (
            Verdict::Inconclusive,
            format!(
                "Only {n} independent trial(s) were available; at least 2 are required for a \
                 decisive fixed-sample verdict."
            ),
        )
    } else if ci_low >= pass_above {
        (
            Verdict::Pass,
            format!("CI lower bound {ci_low:.4} meets the pass threshold {pass_above:.4}"),
        )
    } else if ci_high <= fail_below {
        (
            Verdict::Fail,
            format!(
                "CI upper bound {ci_high:.4} is at or below the fail threshold {fail_below:.4}"
            ),
        )
    } else {
        (
            Verdict::Inconclusive,
            format!(
                "CI [{ci_low:.4}, {ci_high:.4}] does not clearly cross the pass \
                 ({pass_above:.4}) or fail ({fail_below:.4}) threshold"
            ),
        )
    };

    let mut warnings = Vec::new();
    let tiny = n < 30;
    if tiny {
        warnings.push(format!(
            "small sample: {n} paired trial(s), below the conventional 30-trial threshold for \
             confidence-interval methods to be reliable"
        ));
    }
    let failures: u64 = games.iter().map(|game| game.failures).sum();
    if n + failures > 0 {
        let rate = failures as f64 / (n + failures) as f64;
        if rate > 0.2 {
            warnings.push(format!(
                "{:.0}% of trials failed to execute (timeout/crash/invalid) rather than \
                 producing a usable result",
                rate * 100.0
            ));
        }
    }
    if n > 0 {
        let rate = counts.draws as f64 / n as f64;
        if rate > 0.5 {
            warnings.push(format!(
                "{:.0}% of trials were draws, leaving few decisive outcomes to estimate Elo from",
                rate * 100.0
            ));
        }
    }
    if !tiny && effect.abs() < (ci_high - ci_low) / 2.0 {
        warnings.push(
            "the measured effect is smaller than the CI's own half-width: it could plausibly be \
             noise around zero, even though the sample isn't tiny"
                .to_owned(),
        );
    }
    warnings.extend(repeated_id_warning(games));

    Ok(EloReport {
        effect,
        ci_low,
        ci_high,
        verdict,
        reason,
        warnings,
    })
}

/// Likelihood model of [`sprt_gate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Model {
    /// Two outcomes, draws ignored, logistic Elo.
    Wald,
    /// Win/draw/loss, BayesElo.
    Trinomial,
}

/// Result of [`sprt_gate`].
#[derive(Debug, Clone, PartialEq)]
pub struct SprtGateReport {
    /// Decision at the first bound crossed.
    pub verdict: Verdict,
    /// Why.
    pub reason: String,
    /// Log-likelihood ratio where the test stopped.
    pub decision_llr: f64,
    /// Log-likelihood ratio of every observation, including any after the stop.
    pub llr: f64,
    /// Lower bound.
    pub lower: f64,
    /// Upper bound.
    pub upper: f64,
    /// Observations used to decide (games, or pairs when paired).
    pub analyzed: u64,
    /// Observations in the input.
    pub available: u64,
    /// Wins, draws and losses of every observation.
    pub counts: Wdl,
}

/// Reduces games to observations in the order they completed. With `paired`,
/// two games sharing an id count once, when the second arrives; a lone game
/// counts by itself at its own line.
fn observations(games: &[Game], paired: bool) -> Result<Vec<Outcome>, Error> {
    let with_result = games
        .iter()
        .filter_map(|game| game.outcome.map(|outcome| (game, outcome)));
    if !paired {
        return Ok(with_result.map(|(_, outcome)| outcome).collect());
    }
    let mut groups: HashMap<&str, Vec<(usize, Outcome)>> = HashMap::new();
    let mut ordered = Vec::new();
    for (game, outcome) in with_result {
        let Some(id) = game.id.as_deref() else {
            ordered.push((game.line, outcome));
            continue;
        };
        let group = groups.entry(id).or_default();
        group.push((game.line, outcome));
        match group.len() {
            1 => {}
            2 => ordered.push((game.line, net(group[0].1, outcome))),
            count => {
                return Err(Error::new(format!(
                    "line {}: id '{id}' appears {count} times; a pair has two games",
                    game.line
                )));
            }
        }
    }
    ordered.extend(
        groups
            .values()
            .filter(|group| group.len() == 1)
            .map(|group| group[0]),
    );
    ordered.sort_by_key(|&(line, _)| line);
    Ok(ordered.into_iter().map(|(_, outcome)| outcome).collect())
}

fn net(first: Outcome, second: Outcome) -> Outcome {
    let half_points = |outcome| match outcome {
        Outcome::Win => 2,
        Outcome::Draw => 1,
        Outcome::Loss => 0,
    };
    match half_points(first) + half_points(second) {
        0 | 1 => Outcome::Loss,
        2 => Outcome::Draw,
        _ => Outcome::Win,
    }
}

/// Runs the test over `games` in order and reports the first bound crossed.
pub fn sprt_gate(
    games: &[Game],
    test: &Sprt,
    model: Model,
    paired: bool,
) -> Result<SprtGateReport, Error> {
    let (lower, upper) = test.bounds()?;
    if games.is_empty() {
        return Err(Error::new("no games to test"));
    }
    let ratio = |counts: Wdl| match model {
        Model::Trinomial => log_likelihood_ratio(counts, test.elo0, test.elo1),
        Model::Wald => {
            let score = |elo: f64| 1.0 / (1.0 + 10f64.powf(-elo / 400.0));
            let (p0, p1) = (score(test.elo0), score(test.elo1));
            counts.wins as f64 * (p1 / p0).ln()
                + counts.losses as f64 * ((1.0 - p1) / (1.0 - p0)).ln()
        }
    };
    let observations = observations(games, paired)?;
    let mut counts = Wdl::default();
    let mut stopped = None;
    for (index, &outcome) in observations.iter().enumerate() {
        counts.add(outcome);
        if stopped.is_none() {
            let llr = ratio(counts);
            if llr >= upper || llr <= lower {
                stopped = Some((llr, index as u64 + 1));
            }
        }
    }
    let llr = ratio(counts);
    let available = observations.len() as u64;
    let (decision_llr, analyzed) = stopped.unwrap_or((llr, available));
    let unit = match model {
        Model::Trinomial => "belo",
        Model::Wald => "elo",
    };
    let (elo0, elo1) = (test.elo0, test.elo1);
    let (verdict, reason) = if stopped.is_none() {
        (
            Verdict::Inconclusive,
            format!("LLR {decision_llr:.3} is within ({lower:.3}, {upper:.3}): keep testing"),
        )
    } else if decision_llr >= upper {
        (
            Verdict::Pass,
            format!(
                "LLR {decision_llr:.3} reached the upper bound {upper:.3}: reject H0 ({unit} <= \
                 {elo0:+.1}), accept H1 ({unit} >= {elo1:+.1})"
            ),
        )
    } else {
        (
            Verdict::Fail,
            format!(
                "LLR {decision_llr:.3} reached the lower bound {lower:.3}: reject H1 ({unit} >= \
                 {elo1:+.1}), accept H0 ({unit} <= {elo0:+.1})"
            ),
        )
    };
    Ok(SprtGateReport {
        verdict,
        reason,
        decision_llr,
        llr,
        lower,
        upper,
        analyzed,
        available,
        counts,
    })
}
