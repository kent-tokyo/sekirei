//! What one side is up to over several moves, whatever their order.
//!
//! A plan is a kind of change of the own setup. The change between two
//! positions names it, so the order of the moves in between cannot matter.
//! That name is a lesson: during a game only [`Softmax`] may guess it, from the
//! present position and the past.

use crate::features::{Board, Mv, PLACES, STAND};
use crate::split::order;

/// Numbers that describe a change.
pub const SIZE: usize = STAND.len();
/// Change of every number of [`STAND`].
pub type Change = [f64; SIZE];
/// Features of [`clues`].
pub const CLUES: usize = PLACES + 3 * SIZE + 4;

/// How the side to move of both positions changed its setup.
pub fn change(from: &Board, to: &Board) -> Change {
    let (from, to) = (from.stand(), to.stand());
    std::array::from_fn(|i| to[i] - from[i])
}

/// What may be known when a plan has to be guessed: the position, the own
/// change up to now, and the move number.
pub fn clues(now: &Board, past: Option<&Change>, ply: u32) -> Vec<u32> {
    let mut clues = Vec::new();
    now.placement(&mut clues);
    for (i, step) in past.into_iter().flatten().enumerate() {
        let way = if *step > 0.0 {
            2
        } else {
            u32::from(*step == 0.0)
        };
        clues.push((PLACES + 3 * i) as u32 + way);
    }
    clues.push((PLACES + 3 * SIZE) as u32 + (ply / 8).min(3));
    clues
}

/// Groups of similar changes.
#[derive(Clone, Debug, PartialEq)]
pub struct Groups {
    scale: Change,
    /// Centre of each group, divided by the scale.
    centres: Vec<Change>,
}

fn apart(a: &Change, b: &Change) -> f64 {
    a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum()
}

impl Groups {
    /// At most `count` groups by k-means, from starts chosen by `seed`.
    pub fn fit(changes: &[Change], count: usize, seed: u64) -> Self {
        let n = changes.len().max(1) as f64;
        let scale = std::array::from_fn(|i| {
            let mean = changes.iter().map(|c| c[i]).sum::<f64>() / n;
            let spread = changes.iter().map(|c| (c[i] - mean).powi(2)).sum::<f64>() / n;
            if spread > 0.0 { spread.sqrt() } else { 1.0 }
        });
        let mut groups = Self {
            scale,
            centres: Vec::new(),
        };
        let points: Vec<Change> = changes.iter().map(|c| groups.scaled(c)).collect();
        // Each new centre is a point, more likely the farther it is from all.
        while groups.centres.len() < count.min(points.len()) {
            let far = |p: &Change| {
                let all = groups.centres.iter().map(|c| apart(c, p));
                all.fold(f64::INFINITY, f64::min).min(1e9)
            };
            let far: Vec<f64> = points.iter().map(far).collect();
            let name = format!("centre{}", groups.centres.len());
            let mut left = order(seed, &name) as f64 / u64::MAX as f64 * far.iter().sum::<f64>();
            let chosen = far.iter().position(|d| {
                left -= d;
                left < 0.0
            });
            groups.centres.push(points[chosen.unwrap_or(0)]);
        }
        for _ in 0..50 {
            let mut sums = vec![([0.0; SIZE], 0.0); groups.centres.len()];
            for point in &points {
                let sum = &mut sums[groups.nearest(point)];
                sum.0.iter_mut().zip(point).for_each(|(s, p)| *s += p);
                sum.1 += 1.0;
            }
            let old = groups.centres.clone();
            for (centre, (sum, n)) in groups.centres.iter_mut().zip(sums) {
                if n > 0.0 {
                    *centre = sum.map(|s| s / n);
                }
            }
            if old == groups.centres {
                break;
            }
        }
        groups
    }

    /// No groups, and every number of [`STAND`] weighs the same.
    pub fn plain() -> Self {
        Self {
            scale: [1.0; SIZE],
            centres: Vec::new(),
        }
    }

    /// Standard deviation of every number of [`STAND`].
    pub fn spread(&self) -> &Change {
        &self.scale
    }

    fn scaled(&self, change: &Change) -> Change {
        std::array::from_fn(|i| change[i] / self.scale[i])
    }

    fn nearest(&self, point: &Change) -> usize {
        let far = |c: &usize| apart(&self.centres[*c], point);
        let all = 0..self.centres.len();
        all.min_by(|a, b| far(a).total_cmp(&far(b))).unwrap_or(0)
    }

    /// The group of a change.
    pub fn of(&self, change: &Change) -> usize {
        self.nearest(&self.scaled(change))
    }

    /// How far a change is from the centre of its group.
    pub fn oddness(&self, change: &Change) -> f64 {
        let point = self.scaled(change);
        apart(&self.centres[self.nearest(&point)], &point).sqrt()
    }

    /// The mean change of every group, in the units of [`STAND`].
    pub fn goals(&self) -> Vec<Change> {
        let goal = |c: &Change| std::array::from_fn(|i| c[i] * self.scale[i]);
        self.centres.iter().map(goal).collect()
    }
}

/// Agreement of two groupings of the same things: 1 for the same groups under
/// any numbering, about 0 for unrelated ones (adjusted Rand index).
pub fn agreement(a: &[usize], b: &[usize]) -> f64 {
    let pairs = |n: f64| n * (n - 1.0) / 2.0;
    let size = |x: &[usize]| x.iter().max().map_or(0, |m| m + 1);
    let mut both = vec![vec![0.0; size(b)]; size(a)];
    for (&a, &b) in a.iter().zip(b) {
        both[a][b] += 1.0;
    }
    let same: f64 = both.iter().flatten().map(|&n| pairs(n)).sum();
    let rows: f64 = both.iter().map(|r| pairs(r.iter().sum())).sum();
    let columns = (0..size(b)).map(|j| pairs(both.iter().map(|r| r[j]).sum()));
    let columns: f64 = columns.sum();
    let chance = rows * columns / pairs(a.len() as f64).max(1.0);
    let most = (rows + columns) / 2.0;
    if most == chance {
        1.0
    } else {
        (same - chance) / (most - chance)
    }
}

/// Share of the uncertainty about `b` that knowing `a` removes.
pub fn explained(a: &[usize], b: &[usize]) -> f64 {
    let n = a.len().max(1) as f64;
    let entropy = |keys: Vec<(usize, usize)>| {
        let mut counts = std::collections::BTreeMap::new();
        for key in keys {
            *counts.entry(key).or_insert(0.0) += 1.0;
        }
        -counts
            .values()
            .map(|c: &f64| c / n * (c / n).ln())
            .sum::<f64>()
    };
    let alone = |x: &[usize]| entropy(x.iter().map(|&x| (x, 0)).collect());
    let both = entropy(a.iter().copied().zip(b.iter().copied()).collect());
    let whole = alone(b);
    if whole == 0.0 {
        0.0
    } else {
        (alone(a) + whole - both) / whole
    }
}

/// Turn scores into probabilities.
pub fn softmax(scores: &mut [f64]) {
    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    scores.iter_mut().for_each(|s| *s = (*s - top).exp());
    let sum: f64 = scores.iter().sum();
    scores.iter_mut().for_each(|s| *s /= sum);
}

/// A linear guess of one of several classes from sparse features.
#[derive(Clone, Debug, PartialEq)]
pub struct Softmax {
    classes: usize,
    weights: Vec<f64>,
    sums: Vec<f64>,
}

impl Softmax {
    /// Equal chances for `classes` classes of `size` features.
    pub fn new(classes: usize, size: usize) -> Self {
        Self {
            classes,
            weights: vec![0.0; classes * size],
            sums: vec![1.0; classes * size],
        }
    }

    /// The chance of every class.
    pub fn chances(&self, features: &[u32]) -> Vec<f64> {
        let mut scores = vec![0.0; self.classes];
        for &f in features {
            let row = &self.weights[f as usize * self.classes..][..self.classes];
            scores.iter_mut().zip(row).for_each(|(s, w)| *s += w);
        }
        softmax(&mut scores);
        scores
    }

    /// Learn that `features` came with `class`.
    pub fn learn(&mut self, features: &[u32], class: usize, rate: f64) {
        let chances = self.chances(features);
        for &f in features {
            for (c, chance) in chances.iter().enumerate() {
                let at = f as usize * self.classes + c;
                let slope = chance - f64::from(u8::from(c == class));
                self.sums[at] += slope * slope;
                self.weights[at] -= rate * slope / self.sums[at].sqrt();
            }
        }
    }
}

/// Why a plan is given up.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Stop {
    /// The own king is in check.
    Check,
    /// The score fell too far.
    Loss,
    /// The setup moved away from the goal.
    Away,
    /// The plan took too long.
    Late,
}

/// Where a plan stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum State {
    /// Share of the way done.
    Going(f64),
    /// The goal is reached.
    Reached,
    /// Play on without it.
    Stopped(Stop),
}

/// A plan a side can follow: conditions to start, a goal, and when to stop.
#[derive(Clone, Debug, PartialEq)]
pub struct StrategySpec {
    /// Number of the group.
    pub id: usize,
    /// Least chance at which it may start.
    pub chance: f64,
    /// Change aimed at.
    pub goal: Change,
    /// Plies after which it ends.
    pub plies: u32,
    /// Fall of the score, in centipawns, that ends it.
    pub loss: i32,
}

/// What a plan is judged by after some moves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seen {
    /// Change since the start of the plan.
    pub change: Change,
    /// Plies since then.
    pub plies: u32,
    /// Whether the own king is in check.
    pub check: bool,
    /// Own score now minus own score at the start.
    pub gain: i32,
}

impl StrategySpec {
    /// The likeliest plan, if it is likely enough to start.
    pub fn choose<'a>(plans: &'a [Self], chances: &[f64]) -> Option<&'a Self> {
        let likely = |plan: &&Self| chances.get(plan.id).copied().unwrap_or(0.0);
        let best = plans
            .iter()
            .max_by(|a, b| likely(a).total_cmp(&likely(b)))?;
        (likely(&best) >= best.chance).then_some(best)
    }

    /// Share of the way to the goal. `groups` weighs the numbers.
    pub fn progress(&self, change: &Change, groups: &Groups) -> f64 {
        let (goal, now) = (groups.scaled(&self.goal), groups.scaled(change));
        let along: f64 = goal.iter().zip(&now).map(|(g, n)| g * n).sum();
        along / goal.iter().map(|g| g * g).sum::<f64>().max(1e-9)
    }

    /// Whether to go on.
    pub fn follow(&self, seen: &Seen, groups: &Groups) -> State {
        let progress = self.progress(&seen.change, groups);
        if seen.check {
            State::Stopped(Stop::Check)
        } else if seen.gain <= -self.loss {
            State::Stopped(Stop::Loss)
        } else if progress >= 0.8 {
            State::Reached
        } else if progress <= -0.3 {
            State::Stopped(Stop::Away)
        } else if seen.plies >= self.plies {
            State::Stopped(Stop::Late)
        } else {
            State::Going(progress)
        }
    }
}

/// A plan written by hand, for trying out a search that reads plans.
#[derive(Clone, Debug, PartialEq)]
pub struct Handmade {
    /// What a player would call it.
    pub name: &'static str,
    /// Goal and limits; the chance is not used.
    pub spec: StrategySpec,
    /// Least and greatest value of numbers of [`STAND`] at which it may start.
    start: &'static [(usize, f64, f64)],
}

/// Name, conditions to start, goal.
type Draft = (
    &'static str,
    &'static [(usize, f64, f64)],
    &'static [(usize, f64)],
);

const DRAFTS: [Draft; 8] = [
    // King away from a rook that stays at home, or the other way round.
    (
        "castle left",
        &[(0, 4.0, 6.0), (6, 0.0, 3.0)],
        &[(0, 2.0), (1, 1.0), (2, 1.0)],
    ),
    (
        "castle right",
        &[(0, 2.0, 4.0), (6, 4.0, 8.0)],
        &[(0, -2.0), (1, 1.0), (2, 1.0)],
    ),
    ("rook pawn", &[(3, 0.0, 3.0), (6, 0.0, 2.0)], &[(3, 2.0)]),
    ("silvers forward", &[(12, 0.0, 8.0)], &[(12, 3.0)]),
    (
        "bishop exchange",
        &[(8, 6.0, 16.0), (9, 0.0, 0.0)],
        &[(9, 1.0)],
    ),
    (
        "ranging rook",
        &[(6, 1.0, 1.0), (7, 1.0, 1.0), (0, 4.0, 4.0)],
        &[(6, 4.0)],
    ),
    ("edge pawn", &[(15, 0.0, 2.0)], &[(15, 1.0)]),
    ("centre", &[(4, 0.0, 3.0)], &[(4, 2.0)]),
];

/// The plans written by hand.
pub fn handmade() -> Vec<Handmade> {
    let plan = |(id, &(name, start, goal)): (usize, &Draft)| {
        let mut aim = [0.0; SIZE];
        goal.iter().for_each(|&(i, by)| aim[i] = by);
        let spec = StrategySpec {
            id,
            chance: 0.0,
            goal: aim,
            plies: 12,
            loss: 200,
        };
        Handmade { name, spec, start }
    };
    DRAFTS.iter().enumerate().map(plan).collect()
}

impl Handmade {
    /// Whether the plan makes sense here.
    pub fn fits(&self, now: &Board) -> bool {
        let stand = now.stand();
        let holds = |&(i, least, most): &(usize, f64, f64)| (least..=most).contains(&stand[i]);
        self.start.iter().all(holds)
    }

    /// Indexes of the moves that lead toward the goal.
    pub fn moves(&self, now: &Board, moves: &[Mv]) -> Vec<usize> {
        let (stand, plain) = (now.stand(), Groups::plain());
        let toward = |mv: Mv| {
            let after = now.stand_after(mv);
            let change = std::array::from_fn(|i| after[i] - stand[i]);
            self.spec.progress(&change, &plain) > 0.1
        };
        (0..moves.len()).filter(|&i| toward(moves[i])).collect()
    }
}
