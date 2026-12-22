//! Logistic Elo difference with a 95% confidence half-width.

use crate::records::Wdl;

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
        return Elo {
            elo: 0.0,
            margin: f64::INFINITY,
        };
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
    let margin = 1.96 * (variance / n).sqrt();
    let to_elo = |p: f64| {
        let p = p.clamp(1e-6, 1.0 - 1e-6);
        -400.0 * (1.0 / p - 1.0).log10()
    };
    Elo {
        elo: to_elo(score),
        margin: (to_elo(score + margin) - to_elo(score - margin)) / 2.0,
    }
}
