//! How far a hidden opponent reads, judged from its moves alone.
//!
//! The model is a table: for each position, the moves each node budget chose.
//! An observed move raises the probability of the budgets that choose it.

use std::collections::{BTreeMap, HashMap};

use crate::record::{Record, Role};

/// Chance that an opponent plays a move its budget's rung did not predict.
pub const NOISE: f64 = 0.1;
/// Nominal number of moves that noise is spread over.
const CHOICES: f64 = 30.0;

/// Ladder moves by position and budget.
#[derive(Debug, Default)]
pub struct Model {
    budgets: Vec<u64>,
    moves: HashMap<String, BTreeMap<u64, Vec<String>>>,
}

/// The rung of `budgets` closest to `nodes` on a log scale.
pub fn nearest(budgets: &[u64], nodes: u64) -> usize {
    let distance = |b: u64| (b as f64 / nodes as f64).ln().abs();
    (0..budgets.len())
        .min_by(|&a, &b| distance(budgets[a]).total_cmp(&distance(budgets[b])))
        .unwrap_or(0)
}

impl Model {
    /// Build from ladder records.
    pub fn new(records: &[Record]) -> Self {
        let mut model = Self::default();
        for r in records.iter().filter(|r| r.role == Role::Ladder) {
            model
                .moves
                .entry(r.position_id.clone())
                .or_default()
                .entry(r.budget)
                .or_default()
                .push(r.mv.clone());
            if !model.budgets.contains(&r.budget) {
                model.budgets.push(r.budget);
            }
        }
        model.budgets.sort_unstable();
        model
    }

    /// The budgets, smallest first.
    pub fn budgets(&self) -> &[u64] {
        &self.budgets
    }

    /// Probability of `mv` in `position` for each budget; `None` if unknown.
    pub fn likelihood(&self, position: &str, mv: &str) -> Option<Vec<f64>> {
        let rungs = self.moves.get(position)?;
        self.budgets
            .iter()
            .map(|b| {
                let moves = rungs.get(b)?;
                let hits = moves.iter().filter(|m| *m == mv).count();
                Some((1.0 - NOISE) * hits as f64 / moves.len() as f64 + NOISE / CHOICES)
            })
            .collect()
    }

    /// Posterior over budgets after `observed` (position, move) pairs, from a
    /// uniform prior.
    pub fn posterior<'a>(
        &self,
        observed: impl IntoIterator<Item = (&'a str, &'a str)>,
    ) -> Vec<f64> {
        let mut log = vec![0.0; self.budgets.len()];
        for (position, mv) in observed {
            if let Some(l) = self.likelihood(position, mv) {
                log.iter_mut().zip(l).for_each(|(a, p)| *a += p.ln());
            }
        }
        let top = log.iter().copied().fold(f64::MIN, f64::max);
        let weights: Vec<f64> = log.iter().map(|l| (l - top).exp()).collect();
        let sum: f64 = weights.iter().sum();
        weights.iter().map(|w| w / sum).collect()
    }
}

/// Accuracy after a number of observed moves.
#[derive(Clone, Copy, Debug)]
pub struct Accuracy {
    /// Moves observed per trial.
    pub moves: usize,
    /// Share of trials whose most probable budget was the true one.
    pub exact: f64,
    /// Share within one rung of it.
    pub near: f64,
}

/// Deterministic draw of positions (SplitMix64).
fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Play `trials` games of `moves` observed moves against each opponent budget.
///
/// `opponent` holds ladder records of the opponent's moves; each budget is
/// matched to the model's nearest rung.
pub fn accuracy(model: &Model, opponent: &[Record], moves: usize, trials: usize) -> Accuracy {
    let mut by_rung: BTreeMap<usize, Vec<(&str, &str)>> = BTreeMap::new();
    for r in opponent.iter().filter(|r| r.role == Role::Ladder) {
        if model.moves.contains_key(&r.position_id) {
            by_rung
                .entry(nearest(&model.budgets, r.budget))
                .or_default()
                .push((&r.position_id, &r.mv));
        }
    }
    let (mut exact, mut near, mut total) = (0, 0, 0);
    let mut state = 1;
    for (&truth, pool) in &by_rung {
        for _ in 0..trials {
            let observed: Vec<_> = (0..moves)
                .map(|_| pool[(next(&mut state) % pool.len() as u64) as usize])
                .collect();
            let p = model.posterior(observed);
            let guess = (0..p.len())
                .max_by(|&a, &b| p[a].total_cmp(&p[b]))
                .unwrap_or(0);
            exact += usize::from(guess == truth);
            near += usize::from(guess.abs_diff(truth) <= 1);
            total += 1;
        }
    }
    let share = |n: usize| n as f64 / total.max(1) as f64;
    Accuracy {
        moves,
        exact: share(exact),
        near: share(near),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::{SCHEMA_VERSION, Score};

    fn ladder(position: &str, budget: u64, mv: &str) -> Record {
        Record {
            schema_version: SCHEMA_VERSION,
            position_id: position.into(),
            role: Role::Ladder,
            budget,
            nodes: budget,
            mv: mv.into(),
            score: Score::Cp(0),
            depth: 1,
        }
    }

    #[test]
    fn moves_that_only_one_budget_plays_identify_it() {
        let records = [ladder("p", 10, "a"), ladder("p", 100, "b")];
        let model = Model::new(&records);
        let p = model.posterior([("p", "b")]);
        assert!(p[1] > 0.95);
        assert_eq!(model.posterior([("unknown", "b")]), [0.5, 0.5]);
        let seen = accuracy(&model, &[ladder("p", 11, "a")], 3, 20);
        assert_eq!((seen.exact, seen.near), (1.0, 1.0));
    }

    #[test]
    fn budgets_are_matched_on_a_log_scale() {
        assert_eq!(nearest(&[10, 1000], 90), 0);
        assert_eq!(nearest(&[10, 1000], 110), 1);
    }
}
