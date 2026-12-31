//! Fitting a [`Model`] to the scored moves of [`Lesson`]s.

use crate::bench::{Lesson, cp};
use crate::features::{Board, Context, Mv};
use crate::model::Model;
use crate::split::order;

/// What a lesson asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Goal {
    /// The best scored move alone.
    Best,
    /// All scored moves, weighted by `exp(-loss / cp)`.
    Soft(f32),
}

/// How to train.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Passes over the lessons.
    pub epochs: usize,
    /// Step size of AdaGrad.
    pub rate: f32,
    /// Pull towards 0 on every step.
    pub decay: f32,
    /// Seed of the order of the lessons.
    pub seed: u64,
}

/// A lesson turned into features.
#[derive(Clone, Debug)]
pub struct Sample {
    features: Vec<u32>,
    /// End of each move in `features`.
    ends: Vec<usize>,
    target: Vec<f32>,
}

/// Prepare a lesson. `None` when it cannot be read, offers no choice, or has
/// no exact score for a move of its order.
pub fn sample(lesson: &Lesson, groups: u8, goal: Goal) -> Option<Sample> {
    let board = Board::new(&lesson.key, lesson.last_move.as_deref(), lesson.ply)?;
    let moves: Option<Vec<Mv>> = lesson.order.iter().map(|usi| board.parse(usi)).collect();
    let moves = moves.filter(|moves| moves.len() > 1)?;
    let scored: Vec<(usize, i32)> = lesson
        .lines
        .iter()
        .filter_map(|line| {
            let at = lesson.order.iter().position(|mv| *mv == line.mv)?;
            Some((at, cp(line.score)?))
        })
        .collect();
    let top = scored.iter().map(|&(_, score)| score).max()?;
    let mut target = vec![0.0; moves.len()];
    for (at, score) in scored {
        target[at] = match goal {
            Goal::Best => f32::from(u8::from(score == top)),
            Goal::Soft(scale) => (-((top - score) as f32) / scale).exp(),
        };
    }
    let sum: f32 = target.iter().sum();
    target.iter_mut().for_each(|t| *t /= sum);
    let context = Context::new(&board, groups);
    let mut features = Vec::new();
    let ends = moves
        .iter()
        .enumerate()
        .map(|(place, &mv)| {
            context.extract(mv, place, &mut features);
            features.len()
        })
        .collect();
    Some(Sample {
        features,
        ends,
        target,
    })
}

/// One AdaGrad step on one weight.
fn step(weight: &mut f32, sum: &mut f32, gradient: f32, settings: &Settings) {
    let gradient = gradient + settings.decay * *weight;
    *sum += gradient * gradient;
    *weight -= settings.rate * gradient / (sum.sqrt() + 1e-6);
}

/// Train `model` with softmax cross-entropy and call `after` with the model and
/// the mean loss of every pass, until it returns `false`.
pub fn train(
    model: &mut Model,
    samples: &[Sample],
    settings: &Settings,
    mut after: impl FnMut(&Model, usize, f32) -> bool,
) {
    let hidden = model.hidden;
    let mut linear_sums = vec![0.0f32; model.linear.len()];
    let mut embed_sums = vec![0.0f32; model.embed.len()];
    let mut out_sums = vec![0.0f32; hidden];
    let mut turns: Vec<usize> = (0..samples.len()).collect();
    for epoch in 1..=settings.epochs {
        turns.sort_by_key(|i| order(settings.seed + epoch as u64, &i.to_string()));
        let mut total = 0.0f64;
        for &i in &turns {
            let sample = &samples[i];
            let starts = std::iter::once(0).chain(sample.ends.iter().copied());
            let rows: Vec<&[u32]> = starts
                .zip(&sample.ends)
                .map(|(start, &end)| &sample.features[start..end])
                .collect();
            let units: Vec<Vec<f32>> = rows
                .iter()
                .map(|row| {
                    let mut units = Vec::new();
                    model.units(row, &mut units);
                    units
                })
                .collect();
            let scores: Vec<f32> = rows
                .iter()
                .zip(&units)
                .map(|(row, units)| model.output(row, units))
                .collect();
            let top = scores.iter().copied().fold(f32::MIN, f32::max);
            let exp: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
            let sum: f32 = exp.iter().sum();
            let out = model.out.clone();
            for (((row, units), &e), &target) in
                rows.iter().zip(&units).zip(&exp).zip(&sample.target)
            {
                let share = e / sum;
                if target > 0.0 {
                    total -= f64::from(target * share.max(1e-12).ln());
                }
                let error = share - target;
                if error.abs() < 1e-5 {
                    continue;
                }
                for &f in *row {
                    let f = f as usize;
                    step(&mut model.linear[f], &mut linear_sums[f], error, settings);
                    for h in (0..hidden).filter(|&h| units[h] > 0.0) {
                        let at = f * hidden + h;
                        let gradient = error * out[h];
                        step(
                            &mut model.embed[at],
                            &mut embed_sums[at],
                            gradient,
                            settings,
                        );
                    }
                }
                for h in (0..hidden).filter(|&h| units[h] > 0.0) {
                    let gradient = error * units[h];
                    step(&mut model.out[h], &mut out_sums[h], gradient, settings);
                }
            }
        }
        if !after(model, epoch, (total / samples.len().max(1) as f64) as f32) {
            break;
        }
    }
}
