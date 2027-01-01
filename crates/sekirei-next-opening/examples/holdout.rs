//! How well the move model handles an opening type it never saw.
//!
//! ```text
//! holdout LESSONS POSITIONS MEASUREMENTS
//! ```
//!
//! For each opening type, one model is trained without it and one on as many
//! lessons of all types. Both rank the benchmark positions of that type, and
//! the share with the reference move in the first three is reported. The
//! sealed split is not read.

#![forbid(unsafe_code)]

use std::process::ExitCode;

use sekirei_next_opening::bench::{
    LESSON_SCHEMA, Lesson, MEASUREMENT_SCHEMA, Measurement, POSITION_SCHEMA, Position, read,
};
use sekirei_next_opening::features::group;
use sekirei_next_opening::model::Model;
use sekirei_next_opening::rank::reorder;
use sekirei_next_opening::split::{Split, order};
use sekirei_next_opening::strategy::{Opening, opening};
use sekirei_next_opening::train::{Goal, Sample, Settings, sample, train};

fn load<T: serde::de::DeserializeOwned>(path: &str, schema: &str) -> Result<Vec<T>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    read(&text, schema).map_err(|e| format!("{path}: {e}"))
}

fn fit(samples: &[Sample]) -> Model {
    let settings = Settings {
        epochs: 8,
        rate: 0.05,
        decay: 0.0,
        seed: 1,
    };
    let mut model = Model::new(group::ALL & 63, 0, settings.seed);
    train(&mut model, samples, &settings, |_, _, _| true);
    model
}

/// Whether the model has the reference move in its first three, per position.
fn hits(model: &Model, cases: &[(&Position, &Measurement)]) -> Vec<bool> {
    cases
        .iter()
        .filter_map(|(p, m)| {
            let best = m.reference.bestmove.as_ref()?;
            let mut moves = m.warm.initial_order.clone();
            // A list the model cannot rank keeps its order.
            let _ = reorder(
                model,
                &p.key,
                p.moves_usi.split_whitespace().last(),
                p.ply,
                &mut moves,
            );
            Some(moves.iter().take(3).any(|mv| mv == best))
        })
        .collect()
}

fn run(args: &[String]) -> Result<(), String> {
    let [lessons, positions, measurements] = args else {
        return Err("usage: holdout LESSONS POSITIONS MEASUREMENTS".into());
    };
    let lessons: Vec<Lesson> = load(lessons, LESSON_SCHEMA)?;
    let positions: Vec<Position> = load(positions, POSITION_SCHEMA)?;
    let measurements: Vec<Measurement> = load(measurements, MEASUREMENT_SCHEMA)?;
    let typed: Vec<(Opening, Sample)> = lessons
        .iter()
        .filter_map(|l| {
            let goal = Goal::Soft(100.0);
            Some((opening([l.key.as_str()]), sample(l, group::ALL & 63, goal)?))
        })
        .collect();
    println!("| type | lessons | positions | without | with | difference (95%) |");
    println!("|---|---:|---:|---:|---:|---|");
    for held in [Opening::BothStatic, Opening::BothRanging, Opening::Opposed] {
        let without: Vec<Sample> = typed
            .iter()
            .filter(|(o, _)| *o != held)
            .map(|(_, s)| s.clone())
            .collect();
        // As many lessons of every type, so that only the type differs.
        let mut picked: Vec<usize> = (0..typed.len()).collect();
        picked.sort_by_key(|i| order(7, &i.to_string()));
        let with: Vec<Sample> = picked[..without.len()]
            .iter()
            .map(|&i| typed[i].1.clone())
            .collect();
        let cases: Vec<(&Position, &Measurement)> = positions
            .iter()
            .filter(|p| p.split != Split::Sealed && opening([p.key.as_str()]) == held)
            .filter_map(|p| {
                let m = measurements
                    .iter()
                    .find(|m| m.position_id == p.position_id)?;
                Some((p, m))
            })
            .collect();
        let (a, b) = (hits(&fit(&without), &cases), hits(&fit(&with), &cases));
        let n = a.len();
        // Paired difference, normal interval.
        let diff: Vec<f64> = a
            .iter()
            .zip(&b)
            .map(|(&a, &b)| f64::from(u8::from(a)) - f64::from(u8::from(b)))
            .collect();
        let mean = diff.iter().sum::<f64>() / n as f64;
        let var = diff.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / n as f64;
        let share = |v: &[bool]| 100.0 * v.iter().filter(|&&h| h).count() as f64 / n as f64;
        println!(
            "| {held:?} | {} | {n} | {:.1}% | {:.1}% | {:+.1} ± {:.1} |",
            without.len(),
            share(&a),
            share(&b),
            100.0 * mean,
            196.0 * (var / n as f64).sqrt()
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
