//! Trinomial SPRT over pair outcomes, in the BayesElo parameterization used by
//! the standard strength test. The same calculation as `sprt_llr` in
//! `scripts/run_ab_match.py`.

use crate::Error;
use crate::records::Wdl;

/// Keeps an all-win or all-loss sample away from `log10(0)`.
const P_EPSILON: f64 = 1e-4;

/// Hypotheses (BayesElo) and error rates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sprt {
    /// H0 Elo.
    pub elo0: f64,
    /// H1 Elo.
    pub elo1: f64,
    /// False accept rate of H1.
    pub alpha: f64,
    /// False accept rate of H0.
    pub beta: f64,
}

impl Default for Sprt {
    /// The standard strength test: elo0=0, elo1=5, alpha=beta=0.05.
    fn default() -> Self {
        Self {
            elo0: 0.0,
            elo1: 5.0,
            alpha: 0.05,
            beta: 0.05,
        }
    }
}

/// Where the log-likelihood ratio stands against the bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// The upper bound was reached.
    AcceptH1,
    /// The lower bound was reached.
    AcceptH0,
    /// Between the bounds.
    Undecided,
}

/// Result of judging a set of counts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SprtResult {
    /// Log-likelihood ratio of all counted pairs.
    pub llr: f64,
    /// Lower bound.
    pub lower: f64,
    /// Upper bound.
    pub upper: f64,
    /// Comparison of `llr` with the bounds.
    pub verdict: Verdict,
}

impl Sprt {
    /// The lower and upper LLR bounds, after checking the parameters.
    pub fn bounds(&self) -> Result<(f64, f64), Error> {
        let inside = |p: f64| p > 0.0 && p < 1.0;
        let score = |elo: f64| 1.0 / (1.0 + 10f64.powf(-elo / 400.0));
        if !(self.elo0 < self.elo1 && inside(score(self.elo0)) && inside(score(self.elo1))) {
            return Err(Error::new("SPRT needs finite elo0 < elo1"));
        }
        if !(inside(self.alpha) && inside(self.beta) && self.alpha + self.beta < 1.0) {
            return Err(Error::new(
                "SPRT needs alpha, beta > 0 with alpha + beta < 1",
            ));
        }
        let lower = (self.beta / (1.0 - self.alpha)).ln();
        let upper = ((1.0 - self.beta) / self.alpha).ln();
        if !(lower.is_finite() && upper.is_finite()) {
            return Err(Error::new(
                "SPRT bounds are not finite for this alpha and beta",
            ));
        }
        Ok((lower, upper))
    }

    /// Judges aggregate pair counts. The order of the pairs is not used, so
    /// this is the judgement of the whole sample, as in the runner's summary.
    pub fn judge(&self, counts: Wdl) -> Result<SprtResult, Error> {
        let (lower, upper) = self.bounds()?;
        let llr = log_likelihood_ratio(counts, self.elo0, self.elo1);
        let verdict = if llr >= upper {
            Verdict::AcceptH1
        } else if llr <= lower {
            Verdict::AcceptH0
        } else {
            Verdict::Undecided
        };
        Ok(SprtResult {
            llr,
            lower,
            upper,
            verdict,
        })
    }
}

pub(crate) fn log_likelihood_ratio(counts: Wdl, elo0: f64, elo1: f64) -> f64 {
    let games = counts.total();
    if games == 0 {
        return 0.0;
    }
    let share = |n: u64| (n as f64 / games as f64).clamp(P_EPSILON, 1.0 - P_EPSILON);
    let (p_win, p_loss) = (share(counts.wins), share(counts.losses));
    // The draw rate is a nuisance parameter estimated from the same sample.
    let draw_elo = 200.0 * (((1.0 - p_loss) / p_loss) * ((1.0 - p_win) / p_win)).log10();
    let probabilities = |elo: f64| {
        let win = 1.0 / (1.0 + 10f64.powf((draw_elo - elo) / 400.0));
        let loss = 1.0 / (1.0 + 10f64.powf((draw_elo + elo) / 400.0));
        [win, 1.0 - win - loss, loss]
    };
    let (p0, p1) = (probabilities(elo0), probabilities(elo1));
    [counts.wins, counts.draws, counts.losses]
        .into_iter()
        .enumerate()
        // A zero count contributes nothing; its probability can be zero.
        .filter(|&(_, n)| n > 0)
        .map(|(i, n)| n as f64 * (p1[i] / p0[i]).ln())
        .sum()
}
