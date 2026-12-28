use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::{Action, position_key, rank};

/// Weighted count at which the confidence reaches one half.
const CONFIDENCE_K: f64 = 20.0;

/// How a played move turned out for the side that made it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// The mover won.
    Success,
    /// The mover lost.
    Failure,
    /// Drawn.
    Draw,
    /// No result.
    Unknown,
}

/// One move played from one position.
#[derive(Debug, Clone)]
pub struct Record {
    /// The position.
    pub state: String,
    /// The move played.
    pub action: String,
    /// Result for the mover.
    pub outcome: Outcome,
    /// Score of the play, if it has one.
    pub score: Option<f64>,
}

/// Build settings, written into the book header.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildConfig {
    /// Fewest plays for a move to be kept.
    pub min_count: u64,
    /// Most moves kept per position.
    pub max_actions_per_state: usize,
    /// Pseudo-observations pulling rare moves toward the overall mean.
    pub smoothing_alpha: f64,
}

#[derive(Default)]
struct Totals {
    count: u64,
    successes: f64,
    trials: f64,
    score_sum: f64,
    scores: f64,
    by_matchup: BTreeMap<usize, OutcomeTotals>,
}

#[derive(Default)]
struct OutcomeTotals {
    credit: f64,
    games: u64,
}

impl Totals {
    fn add(&mut self, outcome: Outcome, score: Option<f64>, matchup: Option<usize>) {
        self.count += 1;
        let credit = match outcome {
            Outcome::Success => Some(1.0),
            Outcome::Draw => Some(0.5),
            Outcome::Failure => Some(0.0),
            Outcome::Unknown => None,
        };
        if let Some(credit) = credit {
            self.successes += credit;
            self.trials += 1.0;
            if let Some(matchup) = matchup {
                let totals = self.by_matchup.entry(matchup).or_default();
                totals.credit += credit;
                totals.games += 1;
            }
        }
        if let Some(score) = score {
            self.score_sum += score;
            self.scores += 1.0;
        }
    }
}

fn ratio(numerator: f64, denominator: f64) -> Option<f64> {
    (denominator > 0.0).then_some(numerator / denominator)
}

/// Aggregates plays one at a time, so a corpus need not be held in memory.
#[derive(Default)]
pub struct Builder {
    states: HashMap<String, HashMap<String, Totals>>,
    all: Totals,
    seen: usize,
}

impl Builder {
    /// Counts one play of `action` from `state`, an SFEN. The move number is
    /// ignored; see [`position_key`].
    pub fn add(&mut self, state: &str, action: &str, outcome: Outcome, score: Option<f64>) {
        self.add_play(state, action, outcome, score, None);
    }

    /// Count a play with the ID of its ordered Black and White player pair.
    /// The same ID must always identify the same matchup in this builder.
    pub fn add_with_matchup(
        &mut self,
        state: &str,
        action: &str,
        outcome: Outcome,
        score: Option<f64>,
        matchup: usize,
    ) {
        self.add_play(state, action, outcome, score, Some(matchup));
    }

    fn add_play(
        &mut self,
        state: &str,
        action: &str,
        outcome: Outcome,
        score: Option<f64>,
        matchup: Option<usize>,
    ) {
        self.seen += 1;
        self.all.add(outcome, score, None);
        let key = position_key(state);
        // Look up before inserting so a repeated play allocates nothing.
        if !self.states.contains_key(key) {
            self.states.insert(key.to_string(), HashMap::new());
        }
        let moves = self.states.get_mut(key).expect("inserted above");
        if !moves.contains_key(action) {
            moves.insert(action.to_string(), Totals::default());
        }
        moves
            .get_mut(action)
            .expect("inserted above")
            .add(outcome, score, matchup);
    }

    /// Plays counted so far.
    pub fn observations(&self) -> usize {
        self.seen
    }

    /// The positions and their ranked candidate moves. Positions with no move
    /// played often enough are left out.
    pub fn finish(self, config: &BuildConfig) -> BTreeMap<String, Vec<Action>> {
        self.finish_ranked(config, None).0
    }

    /// Rank the book after screening actions against alternatives played by the
    /// same pair of players, with the same colors, at the same position.
    ///
    /// For every matchup where an action has known results, its upper score
    /// bound must be below an alternative's lower bound. Each bound requires at
    /// least `min_results` known games. Draws score half. An action with any
    /// known result from an unidentified matchup remains eligible for ranking.
    ///
    /// Uses simultaneous Hoeffding bounds (nominal 95% under independent
    /// outcomes). Rank the remaining actions by frequency and their
    /// smoothed score difference against eligible alternatives in the same
    /// matchup. Returns the book and the number of actions rejected.
    pub fn finish_with_outcome_filter(
        self,
        config: &BuildConfig,
        min_results: u64,
    ) -> (BTreeMap<String, Vec<Action>>, usize) {
        self.finish_ranked(config, Some(min_results))
    }

    fn finish_ranked(
        self,
        config: &BuildConfig,
        min_results: Option<u64>,
    ) -> (BTreeMap<String, Vec<Action>>, usize) {
        let Self { states, all, .. } = self;
        let global_success = ratio(all.successes, all.trials);
        let global_score = ratio(all.score_sum, all.scores);
        let alpha = config.smoothing_alpha;
        let min_results = min_results.map(|min| min.max(1));
        let shrink = |sum: f64, weight: f64, mean: f64| (sum + alpha * mean) / (weight + alpha);

        let mut rejected = 0;
        let book = states
            .into_iter()
            .filter_map(|(state, moves)| {
                let mut kept: Vec<(String, Totals)> = moves
                    .into_iter()
                    .filter(|(_, totals)| totals.count >= config.min_count)
                    .collect();
                if let Some(min_results) = min_results {
                    rejected += exclude_inferior_actions(&mut kept, min_results);
                }
                // By move, so that the float sums below do not depend on hashing.
                kept.sort_by(|a, b| a.0.cmp(&b.0));
                let matched = min_results.map(|min| (min, matchup_totals(&kept, min)));
                let raw: Vec<f64> = kept
                    .iter()
                    .map(|(_, t)| {
                        let mut score = (1.0 + t.count as f64).ln();
                        if let Some((min, totals)) = &matched {
                            return score + 1.0 + matched_score_difference(t, totals, *min, alpha);
                        }
                        if let Some(mean) = global_success {
                            score += shrink(t.successes, t.trials, mean);
                        }
                        if let Some(mean) = global_score {
                            score += shrink(t.score_sum, t.scores, mean);
                        }
                        score
                    })
                    .collect();
                let mut actions: Vec<Action> = kept
                    .into_iter()
                    .zip(normalize(&raw))
                    .map(|((action, t), prior)| Action {
                        action,
                        count: t.count,
                        weighted_count: t.count as f64,
                        success_rate: ratio(t.successes, t.trials),
                        mean_score: ratio(t.score_sum, t.scores),
                        prior,
                        confidence: t.count as f64 / (t.count as f64 + CONFIDENCE_K),
                    })
                    .collect();
                actions.sort_by(rank);
                actions.truncate(config.max_actions_per_state);
                (!actions.is_empty()).then_some((state, actions))
            })
            .collect();
        (book, rejected)
    }
}

fn matchup_totals(moves: &[(String, Totals)], min_results: u64) -> BTreeMap<usize, OutcomeTotals> {
    let mut totals = BTreeMap::<usize, OutcomeTotals>::new();
    for (_, action) in moves {
        for (&matchup, result) in &action.by_matchup {
            if result.games >= min_results {
                let total = totals.entry(matchup).or_default();
                total.games += result.games;
                total.credit += result.credit;
            }
        }
    }
    totals
}

fn matched_score_difference(
    action: &Totals,
    totals: &BTreeMap<usize, OutcomeTotals>,
    min_results: u64,
    alpha: f64,
) -> f64 {
    let mut difference = 0.0;
    let mut support = 0.0;
    for (&matchup, result) in &action.by_matchup {
        if result.games < min_results {
            continue;
        }
        let total = &totals[&matchup];
        let other_games = total.games - result.games;
        if other_games == 0 {
            continue;
        }
        let action_mean = result.credit / result.games as f64;
        let other_mean = (total.credit - result.credit) / other_games as f64;
        // The smaller sample limits the support for this comparison,
        // even if the other move was played very frequently.
        let weight = result.games.min(other_games) as f64;
        difference += weight * (action_mean - other_mean);
        support += weight;
    }
    ratio(difference, support + alpha).unwrap_or(0.0)
}

fn exclude_inferior_actions(moves: &mut Vec<(String, Totals)>, min_results: u64) -> usize {
    let eligible = moves
        .iter()
        .flat_map(|(_, stats)| stats.by_matchup.values())
        .filter(|stats| stats.games >= min_results)
        .count();
    if eligible < 2 {
        return 0;
    }
    // Allocate the per-position error across both tails of every tested
    // (action, matchup) pair.
    let log_term = (2.0 * eligible as f64 / 0.05).ln();
    let bounds = |stats: &OutcomeTotals| {
        let games = stats.games as f64;
        let mean = stats.credit / games;
        let margin = (log_term / (2.0 * games)).sqrt();
        (mean - margin, mean + margin)
    };
    let mut best_lower = HashMap::new();
    for (_, stats) in moves.iter() {
        for (&matchup, outcomes) in &stats.by_matchup {
            if outcomes.games >= min_results {
                let (lower, _) = bounds(outcomes);
                let best = best_lower.entry(matchup).or_insert(lower);
                *best = best.max(lower);
            }
        }
    }
    let before = moves.len();
    moves.retain(|(_, stats)| {
        let grouped: u64 = stats.by_matchup.values().map(|record| record.games).sum();
        grouped == 0
            || grouped as f64 != stats.trials
            || stats.by_matchup.iter().any(|(matchup, outcomes)| {
                outcomes.games < min_results || bounds(outcomes).1 >= best_lower[matchup]
            })
    });
    before - moves.len()
}

/// Aggregate records into positions and their ranked candidate moves; the
/// same as feeding them to a [`Builder`].
pub fn build(records: &[Record], config: &BuildConfig) -> BTreeMap<String, Vec<Action>> {
    let mut builder = Builder::default();
    for r in records {
        builder.add(&r.state, &r.action, r.outcome, r.score);
    }
    builder.finish(config)
}

/// Scale non-negative raw scores to sum to one (uniform if all are zero).
fn normalize(raw: &[f64]) -> Vec<f64> {
    let max = raw.iter().copied().fold(0.0, f64::max);
    if max <= 0.0 {
        return vec![1.0 / raw.len() as f64; raw.len()];
    }
    let scaled: Vec<f64> = raw.iter().map(|score| score / max).collect();
    let sum: f64 = scaled.iter().sum();
    scaled.into_iter().map(|score| score / sum).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(action: &str, outcome: Outcome, score: Option<f64>) -> Record {
        Record {
            state: "s".to_string(),
            action: action.to_string(),
            outcome,
            score,
        }
    }

    const CONFIG: BuildConfig = BuildConfig {
        min_count: 2,
        max_actions_per_state: 1,
        smoothing_alpha: 5.0,
    };

    #[test]
    fn filters_ranks_and_truncates() {
        let records = [
            record("a", Outcome::Failure, Some(0.0)),
            record("a", Outcome::Failure, Some(0.0)),
            record("b", Outcome::Success, Some(1.0)),
            record("b", Outcome::Draw, Some(0.5)),
            record("c", Outcome::Success, Some(1.0)),
        ];
        let book = build(&records, &CONFIG);
        let actions = &book["s"];
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0].action, "b");
        assert_eq!(actions[0].success_rate, Some(0.75));
        assert_eq!(actions[0].confidence, 2.0 / 22.0);
    }

    #[test]
    fn outcome_filter_removes_only_moves_with_separated_bounds() {
        let mut builder = Builder::default();
        for n in 0..100 {
            builder.add_with_matchup("s", "strong", Outcome::Success, None, 0);
            builder.add_with_matchup("s", "weak", Outcome::Failure, None, 0);
            builder.add_with_matchup("s", "other_matchup", Outcome::Failure, None, 1);
            builder.add_with_matchup("s", "mixed", Outcome::Failure, None, 0);
            builder.add_with_matchup(
                "s",
                "similar",
                if n < 96 {
                    Outcome::Success
                } else {
                    Outcome::Draw
                },
                None,
                0,
            );
            builder.add("s", "unknown", Outcome::Unknown, None);
        }
        builder.add("s", "unknown", Outcome::Failure, None);
        builder.add("s", "mixed", Outcome::Failure, None);
        let full_config = BuildConfig {
            max_actions_per_state: 6,
            ..CONFIG
        };
        let (book, rejected) = builder.finish_with_outcome_filter(&full_config, 20);
        assert_eq!(rejected, 1);
        let actions: Vec<_> = book["s"]
            .iter()
            .map(|action| action.action.as_str())
            .collect();
        assert!(actions.contains(&"strong"));
        assert!(actions.contains(&"similar"));
        assert!(actions.contains(&"unknown"));
        assert!(actions.contains(&"mixed"));
        assert!(actions.contains(&"other_matchup"));
        assert!(!actions.contains(&"weak"));
        assert!((book["s"].iter().map(|action| action.prior).sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn matched_ranking_ignores_wins_from_unshared_matchups() {
        let mut builder = Builder::default();
        for game in 0..20 {
            let outcome = |wins| {
                if game < wins {
                    Outcome::Success
                } else {
                    Outcome::Failure
                }
            };
            builder.add_with_matchup("s", "a", outcome(12), None, 0);
            builder.add_with_matchup("s", "b", outcome(14), None, 0);
            builder.add_with_matchup("s", "a", Outcome::Success, None, 1);
            builder.add_with_matchup("s", "b", Outcome::Failure, None, 2);
        }
        let config = BuildConfig {
            max_actions_per_state: 2,
            ..CONFIG
        };
        let (book, rejected) = builder.finish_with_outcome_filter(&config, 20);
        let ranked = &book["s"];
        assert_eq!(rejected, 0);
        assert_eq!(
            (ranked[0].action.as_str(), ranked[0].success_rate),
            ("b", Some(0.35))
        );
        assert_eq!(
            (ranked[1].action.as_str(), ranked[1].success_rate),
            ("a", Some(0.8))
        );
    }

    #[test]
    fn insufficient_matchup_samples_leave_ranking_to_frequency() {
        let mut builder = Builder::default();
        for game in 0..22 {
            builder.add_with_matchup("s", "common", Outcome::Failure, None, 0);
            if game < 19 {
                builder.add_with_matchup("s", "rare", Outcome::Success, None, 0);
            }
            if game < 2 {
                builder.add("s", "rare", Outcome::Success, None);
            }
        }
        let (book, rejected) = builder.finish_with_outcome_filter(&CONFIG, 20);
        assert_eq!(rejected, 0);
        assert_eq!(book["s"][0].action, "common");
        assert_eq!(book["s"][0].count, 22);
    }

    #[test]
    fn transpositions_share_one_position() {
        let mut builder = Builder::default();
        builder.add("9/9 b - 7", "a", Outcome::Success, None);
        builder.add("9/9 b - 9", "a", Outcome::Failure, None);
        assert_eq!(builder.observations(), 2);
        let book = builder.finish(&CONFIG);
        assert_eq!(book["9/9 b -"][0].count, 2);
        assert_eq!(position_key("9/9 b - x"), "9/9 b - x");
        assert_eq!(position_key("s 1"), "s 1");
    }

    #[test]
    fn works_without_results_and_drops_rare_positions() {
        let unknown = record("a", Outcome::Unknown, None);
        let book = build(&[unknown.clone(), unknown.clone()], &CONFIG);
        assert_eq!(book["s"][0].success_rate, None);
        assert_eq!(book["s"][0].prior, 1.0);
        assert!(build(&[unknown], &CONFIG).is_empty());
        assert_eq!(normalize(&[0.0, 0.0]), [0.5, 0.5]);
    }
}
