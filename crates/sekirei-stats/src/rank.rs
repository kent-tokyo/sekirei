//! Ranking several openings (or engines, or settings) by their score.
//!
//! The one with the highest score so far is often not the best: with ten close
//! candidates even a few hundred games each leave the choice uncertain. This
//! module reports how uncertain it is. Games are taken as independent; score
//! colour-reversed pairs as one result each if the two games share an opening.

use crate::Error;
use crate::records::Wdl;

/// One candidate and its results.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Arm {
    /// Unique label.
    pub name: String,
    /// Results from the candidate's point of view.
    pub counts: Wdl,
}

/// A candidate's place in the ranking.
#[derive(Debug, Clone, PartialEq)]
pub struct Standing {
    /// [`Arm::name`].
    pub name: String,
    /// Results counted.
    pub games: u64,
    /// Mean score, a draw counting half.
    pub score: f64,
    /// Lower end of the 95% interval that holds for all candidates at once.
    pub low: f64,
    /// Upper end of that interval.
    pub high: f64,
    /// Probability that this candidate has the highest true score.
    pub best: f64,
}

/// Reads lines of `name wins draws losses`; blank lines and `#` comments are
/// skipped.
pub fn parse_arms(text: &str) -> Result<Vec<Arm>, Error> {
    let mut arms: Vec<Arm> = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fail = |what: &str| Error::new(format!("line {}: {what}", index + 1));
        let mut fields = line.split_whitespace();
        let name = fields.next().unwrap_or_default().to_string();
        let mut count = || {
            fields
                .next()
                .and_then(|f| f.parse::<u64>().ok())
                .ok_or_else(|| fail("expected name wins draws losses"))
        };
        let counts = Wdl {
            wins: count()?,
            draws: count()?,
            losses: count()?,
        };
        if fields.next().is_some() {
            return Err(fail("expected name wins draws losses"));
        }
        if arms.iter().any(|a| a.name == name) {
            return Err(fail("duplicate name"));
        }
        arms.push(Arm { name, counts });
    }
    if arms.len() < 2 {
        return Err(Error::new("ranking needs at least two candidates"));
    }
    Ok(arms)
}

/// Mean score and the variance of that mean. Half a result of each kind is
/// added, so that a candidate with few games is not taken as certain.
fn posterior(counts: Wdl) -> (f64, f64) {
    let (w, d, l) = (
        counts.wins as f64 + 0.5,
        counts.draws as f64 + 0.5,
        counts.losses as f64 + 0.5,
    );
    let n = w + d + l;
    let mean = (w + 0.5 * d) / n;
    let square = (w + 0.25 * d) / n;
    (mean, (square - mean * mean) / (n + 1.0))
}

/// xorshift64*, so that a report is reproducible.
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        // In (0, 1], so that the logarithm below is finite.
        (bits + 1) as f64 / (1u64 << 53) as f64
    }

    /// Box-Muller.
    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * self.uniform().ln()).sqrt();
        radius * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

/// Standard normal quantile by bisection of the tail probability.
fn quantile(p: f64) -> f64 {
    let (mut low, mut high) = (0.0f64, 10.0f64);
    for _ in 0..60 {
        let mid = (low + high) / 2.0;
        // Upper tail by integrating the density with Simpson's rule.
        let steps = 200;
        let h = mid / f64::from(steps);
        let density = |x: f64| (-x * x / 2.0).exp() / std::f64::consts::TAU.sqrt();
        let mut sum = density(0.0) + density(mid);
        for i in 1..steps {
            sum += density(f64::from(i) * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
        }
        if 0.5 - sum * h / 3.0 > p {
            low = mid;
        } else {
            high = mid;
        }
    }
    low
}

const DRAWS: u32 = 100_000;

/// Ranks the candidates, highest score first.
pub fn rank(arms: &[Arm]) -> Vec<Standing> {
    let posteriors: Vec<(f64, f64)> = arms.iter().map(|a| posterior(a.counts)).collect();
    let mut wins = vec![0u32; arms.len()];
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for _ in 0..DRAWS {
        let mut top = (0, f64::NEG_INFINITY);
        for (i, &(mean, variance)) in posteriors.iter().enumerate() {
            let sample = mean + variance.sqrt() * rng.normal();
            if sample > top.1 {
                top = (i, sample);
            }
        }
        wins[top.0] += 1;
    }
    // Bonferroni: 95% for all intervals together.
    let z = quantile(0.025 / arms.len().max(1) as f64);
    let mut standings: Vec<Standing> = arms
        .iter()
        .zip(posteriors)
        .zip(wins)
        .map(|((arm, (mean, variance)), best)| {
            let games = arm.counts.total();
            Standing {
                name: arm.name.clone(),
                games,
                score: if games == 0 {
                    0.5
                } else {
                    (arm.counts.wins as f64 + 0.5 * arm.counts.draws as f64) / games as f64
                },
                low: (mean - z * variance.sqrt()).max(0.0),
                high: (mean + z * variance.sqrt()).min(1.0),
                best: f64::from(best) / f64::from(DRAWS),
            }
        })
        .collect();
    standings.sort_by(|a, b| b.best.total_cmp(&a.best).then(a.name.cmp(&b.name)));
    standings
}

/// The candidate to play more games with: of the two most likely to be the
/// best, the one with fewer games. `None` once one of them is at least 95%
/// likely to be the best.
pub fn next_to_play(standings: &[Standing]) -> Option<&str> {
    match standings {
        [first, second, ..] if first.best < 0.95 => Some(if second.games < first.games {
            &second.name
        } else {
            &first.name
        }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arm(name: &str, wins: u64, draws: u64, losses: u64) -> Arm {
        Arm {
            name: name.into(),
            counts: Wdl {
                wins,
                draws,
                losses,
            },
        }
    }

    #[test]
    fn a_clear_leader_is_nearly_certain() {
        let table = rank(&[arm("weak", 30, 0, 70), arm("strong", 70, 0, 30)]);
        assert_eq!(table[0].name, "strong");
        assert!(table[0].best > 0.999);
        assert!(table[0].low < table[0].score && table[0].score < table[0].high);
        assert_eq!(next_to_play(&table), None);
    }

    #[test]
    fn equal_candidates_share_the_probability_and_the_less_played_goes_next() {
        let table = rank(&[arm("a", 100, 0, 100), arm("b", 10, 0, 10)]);
        assert!((table[0].best - 0.5).abs() < 0.05);
        assert_eq!(next_to_play(&table), Some("b"));
        let untouched = rank(&[arm("a", 0, 0, 0), arm("b", 0, 0, 0)]);
        assert_eq!(untouched[0].score, 0.5);
    }

    #[test]
    fn intervals_widen_with_the_number_of_candidates() {
        assert!((quantile(0.025) - 1.96).abs() < 1e-3);
        assert!((quantile(0.0025) - 2.807).abs() < 1e-3);
        let two = rank(&[arm("a", 50, 0, 50), arm("b", 50, 0, 50)]);
        let many: Vec<Arm> = (0..10).map(|i| arm(&i.to_string(), 50, 0, 50)).collect();
        assert!(rank(&many)[0].high > two[0].high);
    }

    #[test]
    fn damaged_input_names_its_line() {
        let parsed = parse_arms("# c\n\na 1 2 3\nb 0 0 0\n").unwrap();
        assert_eq!(parsed[0], arm("a", 1, 2, 3));
        for bad in ["a 1 2", "a 1 2 3 4", "a 1 2 x"] {
            let error = parse_arms(bad).unwrap_err();
            assert!(error.to_string().starts_with("line 1:"), "{bad}");
        }
        assert!(parse_arms("a 1 1 1\na 1 1 1").is_err());
        assert!(parse_arms("a 1 1 1").is_err());
    }
}
