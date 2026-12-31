//! A guess of one of several classes with one hidden layer.
//!
//! [`crate::plan::Softmax`] can only add up what each feature says. This one
//! can also use that two features come together.

use crate::plan::softmax;
use crate::split::order;

/// Slope of a unit that is off, so that none stays off for good.
const LEAK: f32 = 0.1;

/// Number of a feature and its value.
pub type Input = (u32, f32);

/// Weights with the sums that shrink their steps (AdaGrad).
#[derive(Clone, Debug, PartialEq)]
struct Table {
    weights: Vec<f32>,
    sums: Vec<f32>,
}

impl Table {
    fn new(size: usize, spread: f32, seed: u64) -> Self {
        let chance = |i: usize| order(seed, &i.to_string()) as f64 / u64::MAX as f64;
        Self {
            weights: (0..size)
                .map(|i| (chance(i) as f32 * 2.0 - 1.0) * spread)
                .collect(),
            sums: vec![1.0; size],
        }
    }

    fn step(&mut self, at: usize, slope: f32, rate: f32) {
        self.sums[at] += slope * slope;
        self.weights[at] -= rate * slope / self.sums[at].sqrt();
    }
}

/// A linear guess plus the guess of one hidden layer.
#[derive(Clone, Debug, PartialEq)]
pub struct Network {
    hidden: usize,
    classes: usize,
    /// From every feature to the hidden layer.
    first: Table,
    /// From the hidden layer to the classes.
    second: Table,
    /// From every feature straight to the classes.
    direct: Table,
}

impl Network {
    /// Untrained, for features below `size`. `hidden` may be 0.
    pub fn new(size: usize, hidden: usize, classes: usize, seed: u64) -> Self {
        Self {
            hidden,
            classes,
            first: Table::new(size * hidden, 0.1, seed),
            // The layer says nothing until it has learned something.
            second: Table::new(hidden * classes, 0.0, seed),
            direct: Table::new(size * classes, 0.0, seed),
        }
    }

    fn layer(&self, inputs: &[Input]) -> Vec<f32> {
        let mut layer = vec![0.0; self.hidden];
        for &(f, value) in inputs {
            let row = &self.first.weights[f as usize * self.hidden..][..self.hidden];
            layer.iter_mut().zip(row).for_each(|(u, w)| *u += w * value);
        }
        layer
    }

    fn guess(&self, inputs: &[Input], layer: &[f32]) -> Vec<f64> {
        let mut scores = vec![0.0f32; self.classes];
        let mut add = |table: &Table, from: usize, value: f32| {
            let row = &table.weights[from * self.classes..][..self.classes];
            scores
                .iter_mut()
                .zip(row)
                .for_each(|(s, w)| *s += w * value);
        };
        for (unit, &sum) in layer.iter().enumerate() {
            add(&self.second, unit, sum.max(LEAK * sum));
        }
        for &(f, value) in inputs {
            add(&self.direct, f as usize, value);
        }
        let mut chances: Vec<f64> = scores.into_iter().map(f64::from).collect();
        softmax(&mut chances);
        chances
    }

    /// The chance of every class.
    pub fn chances(&self, inputs: &[Input]) -> Vec<f64> {
        self.guess(inputs, &self.layer(inputs))
    }

    /// Learn that `inputs` came with `class`.
    pub fn learn(&mut self, inputs: &[Input], class: usize, rate: f32) {
        let layer = self.layer(inputs);
        let mut off: Vec<f32> = self
            .guess(inputs, &layer)
            .into_iter()
            .map(|chance| chance as f32)
            .collect();
        off[class] -= 1.0;
        let mut back = vec![0.0; self.hidden];
        for (unit, &sum) in layer.iter().enumerate() {
            let slope = if sum > 0.0 { 1.0 } else { LEAK };
            for (c, off) in off.iter().enumerate() {
                let at = unit * self.classes + c;
                back[unit] += off * self.second.weights[at] * slope;
                self.second.step(at, off * sum * slope, rate);
            }
        }
        for &(f, value) in inputs {
            for (c, off) in off.iter().enumerate() {
                let at = f as usize * self.classes + c;
                self.direct.step(at, off * value, rate);
            }
            for (unit, back) in back.iter().enumerate() {
                let at = f as usize * self.hidden + unit;
                self.first.step(at, back * value, rate);
            }
        }
    }
}

/// How good guesses are.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Score {
    /// Mean of minus the logarithm of the chance of what happened.
    pub loss: f64,
    /// Share of guesses whose likeliest class happened.
    pub first: f64,
    /// Share of guesses with what happened among the three likeliest.
    pub three: f64,
}

/// Loss of one guess: minus the logarithm of the chance of `class`.
pub fn loss(chances: &[f64], class: usize) -> f64 {
    -chances[class].max(1e-9).ln()
}

/// Judge guesses, each with the class that happened.
pub fn score<'a>(guesses: impl IntoIterator<Item = (&'a [f64], usize)>) -> Score {
    let mut score = Score::default();
    let mut n = 0.0;
    for (chances, class) in guesses {
        // Of equal chances the class with the lower number comes first.
        let before =
            |&(c, p): &(usize, &f64)| *p > chances[class] || (*p == chances[class] && c < class);
        let place = chances.iter().enumerate().filter(before).count();
        score.loss += loss(chances, class);
        score.first += f64::from(u8::from(place == 0));
        score.three += f64::from(u8::from(place < 3));
        n += 1.0;
    }
    if n > 0.0 {
        score.loss /= n;
        score.first /= n;
        score.three /= n;
    }
    score
}

/// A decision to be predicted.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Choice {
    /// Of every legal move: the score of a policy, its class, and how much a
    /// look ahead speaks for it.
    pub moves: Vec<(f64, usize, f64)>,
    /// Index of the move played.
    pub played: usize,
}

/// Corrects a policy for every plan, and mixes the plans by their chances.
#[derive(Clone, Debug, PartialEq)]
pub struct Mixture {
    classes: usize,
    /// Weights of the policy and of the look ahead, a correction of every
    /// class, and one of every class within every plan.
    weights: Vec<f64>,
    sums: Vec<f64>,
}

/// Plans less likely than this are left out.
const UNLIKELY: f64 = 0.01;

impl Mixture {
    /// The policy as it is, for `plans` plans.
    pub fn new(classes: usize, plans: usize) -> Self {
        let mut weights = vec![0.0; 2 + classes * (1 + plans)];
        weights[0] = 1.0;
        Self {
            classes,
            sums: vec![1.0; weights.len()],
            weights,
        }
    }

    /// Chance of every move under one plan.
    fn under(&self, choice: &Choice, plan: usize) -> Vec<f64> {
        let shared = &self.weights[2..][..self.classes];
        let own = &self.weights[2 + self.classes * (1 + plan)..][..self.classes];
        let score = |&(policy, class, hint): &(f64, usize, f64)| {
            self.weights[0] * policy + self.weights[1] * hint + shared[class] + own[class]
        };
        let mut scores: Vec<f64> = choice.moves.iter().map(score).collect();
        softmax(&mut scores);
        scores
    }

    /// Every likely plan with its chance and the chances of the moves under it.
    fn likely(&self, choice: &Choice, plans: &[f64]) -> Vec<(usize, f64, Vec<f64>)> {
        let sum: f64 = plans.iter().filter(|p| **p >= UNLIKELY).sum();
        let likely = plans.iter().enumerate().filter(|(_, p)| **p >= UNLIKELY);
        likely
            .map(|(plan, p)| (plan, p / sum, self.under(choice, plan)))
            .collect()
    }

    /// Chance of the move played, when the plans have the chances `plans`.
    pub fn chance(&self, choice: &Choice, plans: &[f64]) -> f64 {
        let likely = self.likely(choice, plans);
        likely.iter().map(|(_, p, m)| p * m[choice.played]).sum()
    }

    /// Learn from a decision. The look ahead counts only if `hints` is set.
    pub fn learn(&mut self, choice: &Choice, plans: &[f64], hints: bool, rate: f64) {
        let likely = self.likely(choice, plans);
        let sum: f64 = likely.iter().map(|(_, p, m)| p * m[choice.played]).sum();
        let mut slopes = std::collections::BTreeMap::new();
        for (plan, p, chances) in likely {
            // How much this plan answers for the move.
            let share = p * chances[choice.played] / sum.max(1e-12);
            for (i, (&(policy, class, hint), chance)) in
                choice.moves.iter().zip(&chances).enumerate()
            {
                let off = share * (chance - f64::from(u8::from(i == choice.played)));
                let mut add = |at: usize, slope: f64| *slopes.entry(at).or_insert(0.0) += slope;
                add(0, off * policy);
                add(1, if hints { off * hint } else { 0.0 });
                add(2 + class, off);
                add(2 + self.classes * (1 + plan) + class, off);
            }
        }
        for (at, slope) in slopes {
            self.sums[at] += slope * slope;
            self.weights[at] -= rate * slope / self.sums[at].sqrt();
        }
    }
}
