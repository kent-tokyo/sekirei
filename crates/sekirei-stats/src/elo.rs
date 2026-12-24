//! Logistic Elo difference with a 95% confidence half-width.

use crate::records::{PairRecords, Wdl};

/// Expected score of a player `elo` points stronger (logistic model).
pub(crate) fn score_from_elo(elo: f64) -> f64 {
    1.0 / (1.0 + 10f64.powf(-elo / 400.0))
}

/// Inverse of [`score_from_elo`], keeping `score` at least `margin` away from
/// 0 and 1 so that a shutout stays finite.
pub(crate) fn elo_from_score(score: f64, margin: f64) -> f64 {
    let score = score.clamp(margin, 1.0 - margin);
    -400.0 * (1.0 / score - 1.0).log10()
}

const EPSILON: f64 = 1e-6;

/// Point estimate and 95% half-width from a mean score and the variance of
/// that mean.
fn from_mean(score: f64, mean_variance: f64) -> Elo {
    let margin = 1.96 * mean_variance.sqrt();
    let to_elo = |p| elo_from_score(p, EPSILON);
    Elo {
        elo: to_elo(score),
        margin: (to_elo(score + margin) - to_elo(score - margin)) / 2.0,
    }
}

const NOTHING_PLAYED: Elo = Elo {
    elo: 0.0,
    margin: f64::INFINITY,
};

/// Elo per game, with the error taken from the spread of pair scores. The two
/// games of a pair share an opening, so treating them as independent (as
/// [`estimate`] does on game counts) overstates the error.
pub fn estimate_paired(records: &PairRecords) -> Elo {
    let scores = || {
        records.pairs.iter().filter_map(|record| {
            let games = record.games.total();
            (games > 0).then_some({
                (record.games.wins as f64 + 0.5 * record.games.draws as f64) / games as f64
            })
        })
    };
    let n = scores().count() as f64;
    if n == 0.0 {
        return NOTHING_PLAYED;
    }
    let mean = scores().sum::<f64>() / n;
    let variance = scores().map(|s| (s - mean).powi(2)).sum::<f64>() / n;
    from_mean(mean, variance / n)
}

/// An Elo difference estimate, positive when the engine under test is stronger.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Elo {
    /// Point estimate.
    pub elo: f64,
    /// Half-width of the 95% interval; infinite when nothing was played.
    pub margin: f64,
}

/// Estimates Elo from win/draw/loss counts. Matches `elo()` in
/// `scripts/run_ab_match.py`.
pub fn estimate(counts: Wdl) -> Elo {
    let games = counts.total();
    if games == 0 {
        return NOTHING_PLAYED;
    }
    let n = games as f64;
    let (wins, draws, losses) = (
        counts.wins as f64,
        counts.draws as f64,
        counts.losses as f64,
    );
    let score = (wins + 0.5 * draws) / n;
    let variance =
        (wins * (1.0 - score).powi(2) + losses * score.powi(2) + draws * (0.5 - score).powi(2)) / n;
    from_mean(score, variance / n)
}
