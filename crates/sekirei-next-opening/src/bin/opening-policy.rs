//! Train, compare and time the move-ranking model.

use std::process::ExitCode;
use std::time::Instant;

use sekirei_next_opening::bench::{
    LESSON_SCHEMA, Lesson, MEASUREMENT_SCHEMA, Measurement, Order, POSITION_SCHEMA, Position,
    compare_orders, read,
};
use sekirei_next_opening::features::{Board, Mv, group};
use sekirei_next_opening::model::Model;
use sekirei_next_opening::rank::{order, reorder};
use sekirei_next_opening::split::Split;
use sekirei_next_opening::train::{Goal, Settings, sample, train};

const USAGE: &str = "\
usage: opening-policy train LESSONS POSITIONS MEASUREMENTS OUT.bin [--groups 63] [--hidden 0]
         [--soft 40] [--epochs 10] [--rate 0.05] [--decay 0] [--seed 1] [--limit N]
       opening-policy report POSITIONS MEASUREMENTS train|tune NAME=MODEL.bin...
       opening-policy time POSITIONS MEASUREMENTS MODEL.bin
--groups is a sum of 1 move, 2 kings, 4 local, 8 tactics, 16 plan, 32 reply, 64 order.
--soft 0 teaches the best move alone. train keeps the pass that has the reference
move of the training positions of the benchmark in its first three most often.";

fn load<T: serde::de::DeserializeOwned>(path: &str, schema: &str) -> Result<Vec<T>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    read(&text, schema).map_err(|e| format!("{path}: {e}"))
}

fn model(path: &str) -> Result<Model, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    Model::from_bytes(&bytes).map_err(|e| format!("{path}: {e}"))
}

fn option(args: &[&str], name: &str, default: f64) -> Result<f64, String> {
    let Some(i) = args.iter().position(|a| *a == name) else {
        return Ok(default);
    };
    let value = args.get(i + 1).and_then(|v| v.parse().ok());
    value.ok_or(format!("{name} needs a number"))
}

fn last_move(position: &Position) -> Option<&str> {
    position.moves_usi.split_whitespace().last()
}

/// The root moves of the short search, as the model orders them.
fn ranked(model: &Model, p: &Position, m: &Measurement) -> Vec<String> {
    let mut moves = m.warm.initial_order.clone();
    // A list the model cannot rank keeps its order.
    let _ = reorder(model, &p.key, last_move(p), p.ply, &mut moves);
    moves
}

/// Share of the training positions with the reference move in the first three.
fn capture(model: &Model, positions: &[Position], measurements: &[Measurement]) -> f64 {
    let rows: Vec<bool> = positions
        .iter()
        .filter(|p| p.split == Split::Train)
        .filter_map(|p| {
            let m = measurements
                .iter()
                .find(|m| m.position_id == p.position_id)?;
            let best = m.reference.bestmove.as_ref()?;
            Some(ranked(model, p, m).iter().take(3).any(|mv| mv == best))
        })
        .collect();
    rows.iter().filter(|&&hit| hit).count() as f64 / rows.len().max(1) as f64
}

fn fit(args: &[&str]) -> Result<String, String> {
    let lessons: Vec<Lesson> = load(args[0], LESSON_SCHEMA)?;
    let positions: Vec<Position> = load(args[1], POSITION_SCHEMA)?;
    let measurements: Vec<Measurement> = load(args[2], MEASUREMENT_SCHEMA)?;
    let groups = option(args, "--groups", 63.0)? as u8 & group::ALL;
    let soft = option(args, "--soft", 40.0)? as f32;
    let goal = if soft > 0.0 {
        Goal::Soft(soft)
    } else {
        Goal::Best
    };
    let settings = Settings {
        epochs: option(args, "--epochs", 10.0)? as usize,
        rate: option(args, "--rate", 0.05)? as f32,
        decay: option(args, "--decay", 0.0)? as f32,
        seed: option(args, "--seed", 1.0)? as u64,
    };
    let limit = option(args, "--limit", 1e9)? as usize;
    let samples: Vec<_> = lessons
        .iter()
        .take(limit)
        .filter_map(|lesson| sample(lesson, groups, goal))
        .collect();
    let mut fitted = Model::new(
        groups,
        option(args, "--hidden", 0.0)? as usize,
        settings.seed,
    );
    let mut best = (0.0, 0, fitted.clone());
    let mut log = String::new();
    train(&mut fitted, &samples, &settings, |model, epoch, loss| {
        let hit = capture(model, &positions, &measurements);
        log.push_str(&format!("{epoch}\t{loss:.4}\t{:.1}\n", 100.0 * hit));
        if hit > best.0 {
            best = (hit, epoch, model.clone());
        }
        true
    });
    std::fs::write(args[3], best.2.to_bytes()).map_err(|e| format!("{}: {e}", args[3]))?;
    Ok(format!(
        "epoch\tloss\ttop-3 %\n{log}lessons {}, unusable {}, kept pass {} with {:.1}%",
        samples.len(),
        lessons.len().min(limit) - samples.len(),
        best.1,
        100.0 * best.0
    ))
}

fn report(args: &[&str]) -> Result<String, String> {
    let positions: Vec<Position> = load(args[0], POSITION_SCHEMA)?;
    let measurements: Vec<Measurement> = load(args[1], MEASUREMENT_SCHEMA)?;
    let split = match args[2] {
        "train" => Split::Train,
        "tune" => Split::Tune,
        _ => return Err(USAGE.into()),
    };
    let models: Vec<(&str, Model)> = args[3..]
        .iter()
        .map(|arg| {
            let (name, path) = arg.split_once('=').ok_or(USAGE)?;
            Ok((name, model(path)?))
        })
        .collect::<Result<_, String>>()?;
    type Ranking<'a> = Box<dyn Fn(&Position, &Measurement) -> Vec<String> + 'a>;
    let mut rankings: Vec<(&str, Ranking)> = vec![
        (
            "A 初期順（履歴あり）",
            Box::new(|_, m| m.warm.initial_order.clone()),
        ),
        (
            "A' 初期順（履歴なし）",
            Box::new(|_, m| m.cold.initial_order.clone()),
        ),
        ("B 静的policy", Box::new(|_, m| m.static_order.clone())),
    ];
    for (name, model) in &models {
        rankings.push((name, Box::new(move |p, m| ranked(model, p, m))));
    }
    let orders: Vec<Order> = rankings
        .iter()
        .map(|(name, of)| Order { name, of })
        .collect();
    Ok(compare_orders(&positions, &measurements, split, &orders))
}

/// Time of reading a position, and of ranking its moves, on one thread.
fn time(args: &[&str]) -> Result<String, String> {
    let positions: Vec<Position> = load(args[0], POSITION_SCHEMA)?;
    let measurements: Vec<Measurement> = load(args[1], MEASUREMENT_SCHEMA)?;
    let model = model(args[2])?;
    let ready: Vec<(&Position, &Measurement, Board, Vec<Mv>)> = positions
        .iter()
        .filter_map(|p| {
            let m = measurements
                .iter()
                .find(|m| m.position_id == p.position_id)?;
            let board = Board::new(&p.key, last_move(p), p.ply)?;
            let moves: Option<Vec<Mv>> = m
                .warm
                .initial_order
                .iter()
                .map(|usi| board.parse(usi))
                .collect();
            Some((p, m, board, moves?))
        })
        .collect();
    let (mut reading, mut ranking) = (Vec::new(), Vec::new());
    for round in 0..20 {
        for (p, m, board, moves) in &ready {
            let start = Instant::now();
            let read = Board::new(&p.key, last_move(p), p.ply).map(|board| {
                let order = &m.warm.initial_order;
                order.iter().filter_map(|usi| board.parse(usi)).count()
            });
            let parsed = start.elapsed();
            std::hint::black_box(read);
            let start = Instant::now();
            let _ = std::hint::black_box(order(&model, board, moves));
            // The first rounds only warm the caches.
            if round >= 5 {
                reading.push(parsed.as_nanos());
                ranking.push(start.elapsed().as_nanos());
            }
        }
    }
    let show = |times: &mut Vec<u128>| {
        times.sort_unstable();
        let at = |q: usize| times.get(times.len() * q / 100).copied().unwrap_or(0) as f64 / 1e3;
        format!("p50 {:.1} µs, p95 {:.1} µs", at(50), at(95))
    };
    let count: usize = ready.iter().map(|r| r.3.len()).sum();
    Ok(format!(
        "{} positions, {:.1} moves each, model {} bytes\nreading: {}\nranking: {}",
        ready.len(),
        count as f64 / ready.len().max(1) as f64,
        model.to_bytes().len(),
        show(&mut reading),
        show(&mut ranking),
    ))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match args.split_first() {
        Some((&"train", rest)) if rest.len() >= 4 => fit(rest),
        Some((&"report", rest)) if rest.len() >= 3 => report(rest),
        Some((&"time", rest)) if rest.len() == 3 => time(rest),
        _ => Err(USAGE.into()),
    };
    match result {
        Ok(text) => {
            println!("{text}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
