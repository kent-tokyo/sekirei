//! Phase 3: the root move order of the model inside real searches.
//!
//! `observe` searches benchmark positions with and without it; `match` plays
//! paired games between the two at a fixed number of nodes per move.
//! See docs/next-opening/phase-3.md.

#![forbid(unsafe_code)]

#[path = "support/games.rs"]
#[allow(dead_code)]
mod games;
mod support;

use std::cell::Cell;
use std::collections::HashSet;
use std::io::Write;
use std::rc::Rc;
use std::time::Instant;

use games::{read_games, yardstick_keys};
use sekirei_book::position_key;
use sekirei_core::board::Board;
use sekirei_core::color::Color;
use sekirei_core::movegen::is_in_check;
use sekirei_core::mv::Move;
use sekirei_core::search::{
    MATE_SCORE, SearchConfig, SearchInfo, SearchIteration, Searcher, set_root_order_study,
    set_soft_stop_study,
};
use sekirei_core::sfen::{PositionHistory, RepetitionOutcome, board_to_sfen, move_to_usi};
use sekirei_core::tt::Tt;
use sekirei_next_opening::bench::{POSITION_SCHEMA, Position, read};
use sekirei_next_opening::features::{Board as Features, Mv};
use sekirei_next_opening::model::Model;
use sekirei_next_opening::rank::order;
use sekirei_stats::{Sprt, Verdict, Wdl};
use support::{load_weights, manifest, option, parallel, position, sha256};

const USAGE: &str = "\
usage: opening_match observe WEIGHTS.bin COLD.bin WARM.bin POSITIONS.jsonl OUT.jsonl
         [--nodes 20000] [--split 0] [--limit N] [--jobs 1]
       opening_match match WEIGHTS.bin COLD.bin WARM.bin OPENINGS_DIR OUT.tsv
         [--nodes 10000] [--pairs 10000] [--skip 0] [--jobs 1] [--minutes 0]
         [--change CHANGE.json]
COLD ranks moves at the first search of a side, WARM at the later ones.
--split: 0 train, 1 tune.
--change plays with a clock counted in nodes instead of a fixed number, and
gives the first side the extra time of Budget instead of the order.
match appends to OUT.tsv, goes on after its last pair, and stops at the SPRT bound.";
const HASH_MB: usize = 16;
const MAX_DEPTH: u32 = 32;
/// The order is given to searches of positions up to this ply.
const OPENING_PLIES: usize = 40;
const MAX_PLIES: usize = 320;
/// The game ends when both sides see at least this score for the same side.
const WIN_CP: i32 = 2_000;

/// The clock of `--change`, in nodes: main time and increment.
const MAIN: u64 = 150_000;
const INCREMENT: u64 = 6_500;
/// Budget waits this much longer when the best move is this likely to change.
const EXTRA_PERCENT: u64 = 110;
const LIKELY: f64 = 0.25;

/// Probability of each root move.
type Beliefs = Vec<(String, f32)>;

struct Models {
    cold: Model,
    warm: Model,
    /// Logistic regression of a change of the best move at the next iteration:
    /// intercept, unchanged iterations, just changed, drop of the score, and
    /// the logarithms of the model's probability of the best move and its top.
    change: Option<[f64; 6]>,
}

/// Hard and soft limit of a move, as `time_budget::clock_limits` sets them for
/// a clock with an increment.
fn clock_limits(bank: u64) -> (u64, u64) {
    let base = bank / 30 + INCREMENT * 3 / 4;
    ((base * 3 / 2).min(bank + INCREMENT), base * 4 / 5)
}

/// The engine's rule for its soft limit (`TM_MODE` 1), with nodes for time.
fn scaled(soft: u64, stable: u64, drop: i32) -> u64 {
    let stability = 130u64.saturating_sub(10 * stable).max(60);
    let fall = 100 + (drop.max(0) as u64 * 100 / 200).min(50);
    soft * stability / 100 * fall / 100
}

/// Chance that the next iteration changes the best move.
fn change(weights: &[f64; 6], stable: u64, drop: i32, best: f32, top: f32) -> f64 {
    let ln = |p: f32| (f64::from(p) + 1e-3).ln();
    let inputs = [
        1.0,
        stable.min(8) as f64,
        f64::from(u8::from(stable == 0)),
        f64::from(drop.clamp(0, 200)) / 100.0,
        ln(best),
        ln(top),
    ];
    let sum: f64 = weights.iter().zip(inputs).map(|(w, x)| w * x).sum();
    1.0 / (1.0 + (-sum).exp())
}

/// Search with the clock; `belief` is given to the side that may wait longer.
fn timed(
    bank: &mut u64,
    belief: Option<([f64; 6], Beliefs)>,
    used: &Rc<Cell<u32>>,
    search: impl FnOnce(SearchConfig) -> SearchInfo,
) -> SearchInfo {
    let (hard, soft) = clock_limits(*bank);
    let last: Cell<(Option<Move>, i32, u64)> = Cell::new((None, 0, 0));
    let used = used.clone();
    set_soft_stop_study(Some(Rc::new(move |depth, nodes, best, score| {
        let (before, previous, stable) = last.get();
        let stable = if best == before { stable + 1 } else { 0 };
        let drop = if before.is_some() {
            previous - score
        } else {
            0
        };
        last.set((best, score, stable));
        let limit = scaled(soft, stable, drop);
        if depth < 4 || nodes < limit {
            return false;
        }
        if nodes < limit * EXTRA_PERCENT / 100
            && let Some((weights, belief)) = &belief
            && let Some(best) = best.map(move_to_usi)
        {
            let top = belief.iter().map(|&(_, p)| p).fold(0.0, f32::max);
            let share = belief.iter().find(|(m, _)| *m == best);
            let share = share.map_or(0.0, |&(_, p)| p);
            if change(weights, stable, drop, share, top) >= LIKELY {
                used.set(used.get() + 1);
                return false;
            }
        }
        true
    })));
    let info = search(limits(hard));
    set_soft_stop_study(None);
    *bank = (*bank + INCREMENT).saturating_sub(info.nodes);
    info
}

impl Models {
    fn load(cold: &str, warm: &str, change: Option<&str>) -> Self {
        let read = |path: &str| {
            Model::from_bytes(&std::fs::read(path).expect("read model")).expect("a model")
        };
        Self {
            cold: read(cold),
            warm: read(warm),
            change: change.map(|path| {
                let text = std::fs::read_to_string(path).expect("read CHANGE");
                serde_json::from_str(&text).expect("six numbers")
            }),
        }
    }

    fn at(&self, warm: bool) -> &Model {
        if warm { &self.warm } else { &self.cold }
    }
}

fn readable(board: &Board, last: Option<&str>, ply: usize) -> Option<Features> {
    Features::new(&board_to_sfen(board), last, ply as u32)
}

fn parsed(features: &Features, moves: &[Move]) -> Option<Vec<Mv>> {
    let parse = |&m: &Move| features.parse(&move_to_usi(m));
    moves.iter().map(parse).collect()
}

/// Run one search with the model's order at its first iteration.
fn with_order<T>(
    models: &Rc<Models>,
    warm: bool,
    last: Option<String>,
    ply: usize,
    used: &Rc<Cell<u32>>,
    search: impl FnOnce() -> T,
) -> T {
    let (models, used) = (models.clone(), used.clone());
    set_root_order_study(Some(Rc::new(move |board: &Board, moves: &[Move]| {
        let features = readable(board, last.as_deref(), ply)?;
        let ranks = order(models.at(warm), &features, &parsed(&features, moves)?).ok()?;
        used.set(used.get() + 1);
        Some(ranks.into_iter().map(|i| moves[i]).collect())
    })));
    let result = search();
    set_root_order_study(None);
    result
}

fn limits(nodes: u64) -> SearchConfig {
    SearchConfig {
        max_depth: MAX_DEPTH,
        node_limit: Some(nodes),
        ..SearchConfig::default()
    }
}

fn new_searcher() -> Searcher {
    let mut searcher = Searcher::new(Tt::new(HASH_MB));
    searcher.set_ybw_split(false);
    searcher
}

/// Probability the model gives to each root move, in generation order.
fn beliefs(model: &Model, board: &Board, last: Option<&str>, ply: usize) -> Beliefs {
    let moves = sekirei_core::movegen::generate_legal_moves(&mut board.clone());
    let Some(features) = readable(board, last, ply) else {
        return Vec::new();
    };
    let Some(list) = parsed(&features, &moves) else {
        return Vec::new();
    };
    let scores = model.scores(&features, &list);
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total: f32 = scores.iter().map(|s| (s - top).exp()).sum();
    let share = |s: &f32| (s - top).exp() / total;
    moves
        .iter()
        .map(|&m| move_to_usi(m))
        .zip(scores.iter().map(share))
        .collect()
}

fn observe_one(models: &Rc<Models>, target: &Position, nodes: u64) -> String {
    let moves: Vec<String> = target
        .moves_usi
        .split_whitespace()
        .map(str::to_string)
        .collect();
    let (board, history) = position(&moves);
    let (last, ply) = (moves.last().cloned(), moves.len());
    let used = Rc::new(Cell::new(0));
    let mut runs = Vec::new();
    for (warm, study) in [(false, false), (false, true), (true, false), (true, true)] {
        let searcher = new_searcher();
        if warm {
            for past in (ply % 2..ply).step_by(2) {
                let (mut board, history) = position(&moves[..past]);
                searcher.new_search();
                searcher.search_with_history(&mut board, limits(nodes), &history);
            }
            searcher.new_search();
        }
        let search =
            || searcher.search_with_history_trace(&mut board.clone(), limits(nodes), &history);
        let (info, trace): (SearchInfo, Vec<SearchIteration>) = if study {
            with_order(models, warm, last.clone(), ply, &used, search)
        } else {
            search()
        };
        let iterations: Vec<_> = trace
            .iter()
            .map(|i| (i.depth, i.nodes, i.best_move.map(move_to_usi), i.score))
            .collect();
        runs.push(serde_json::json!({
            "warm": warm,
            "study": study,
            "best": info.best_move.map(move_to_usi),
            "depth": info.depth,
            "elapsed_us": info.elapsed.as_micros() as u64,
            "iterations": iterations,
        }));
    }
    serde_json::json!({
        "id": target.position_id,
        "game": target.game_id,
        "used": used.get(),
        "beliefs": beliefs(&models.cold, &board, last.as_deref(), ply),
        "runs": runs,
    })
    .to_string()
}

fn observe(args: &[String]) {
    let nodes = option(args, "--nodes", 20_000);
    let split = ["train", "tune"][option(args, "--split", 0) as usize];
    let limit = option(args, "--limit", u64::MAX) as usize;
    let jobs = option(args, "--jobs", 1) as usize;
    load_weights(&args[0]);
    let text = std::fs::read_to_string(&args[3]).expect("read positions");
    let positions: Vec<Position> = read(&text, POSITION_SCHEMA).expect("positions");
    let chosen: Vec<&Position> = positions
        .iter()
        .filter(|p| serde_json::to_value(p.split).unwrap() == split)
        .take(limit)
        .collect();
    let lines = parallel(chosen.len(), jobs, |i| {
        let models = Rc::new(Models::load(&args[1], &args[2], None));
        observe_one(&models, chosen[i], nodes)
    });
    std::fs::write(&args[4], lines.join("\n") + "\n").expect("write");
    println!("{} positions", lines.len());
}

struct Played {
    /// 1, 0 or -1 for the side with the model.
    result: i32,
    plies: usize,
    used: u32,
}

fn play(models: &Rc<Models>, opening: &[String], studied: Color, nodes: u64) -> Played {
    let (mut board, mut history): (Board, PositionHistory) = position(opening);
    let searchers = [new_searcher(), new_searcher()];
    let used = Rc::new(Cell::new(0));
    let mut banks = [MAIN; 2];
    let mut turns = [0; 2];
    let mut last = opening.last().cloned();
    let mut ply = opening.len();
    // What the previous mover saw, for Black.
    let mut seen = 0i32;
    let points = |winner: Color| if winner == studied { 1 } else { -1 };
    let result = loop {
        let side = board.side_to_move;
        match history.outcome_at_current_position() {
            Some(RepetitionOutcome::Draw) => break 0,
            Some(RepetitionOutcome::PerpetualCheck(loser)) => break points(loser.flip()),
            None => {}
        }
        if ply >= MAX_PLIES {
            break 0;
        }
        let searcher = &searchers[side as usize];
        searcher.new_search();
        let search = |config| searcher.search_with_history(&mut board.clone(), config, &history);
        let treated = side == studied && ply < OPENING_PLIES;
        let info = if let Some(weights) = models.change {
            let belief =
                treated.then(|| (weights, beliefs(&models.cold, &board, last.as_deref(), ply)));
            timed(&mut banks[side as usize], belief, &used, search)
        } else if treated {
            let warm = turns[side as usize] > 0;
            with_order(models, warm, last.clone(), ply, &used, || {
                search(limits(nodes))
            })
        } else {
            search(limits(nodes))
        };
        turns[side as usize] += 1;
        let Some(mv) = info.best_move else {
            break points(side.flip());
        };
        let for_black = if side == Color::Black {
            info.score
        } else {
            -info.score
        };
        let agreed =
            for_black.signum() == seen.signum() && for_black.abs().min(seen.abs()) >= WIN_CP;
        if agreed || info.score.abs() >= MATE_SCORE - 1000 {
            break points(if for_black > 0 {
                Color::Black
            } else {
                Color::White
            });
        }
        seen = for_black;
        board.do_move(mv);
        history.push_after_move(board.hash(), side, is_in_check(&board, board.side_to_move));
        last = Some(move_to_usi(mv));
        ply += 1;
    };
    Played {
        result,
        plies: ply,
        used: used.get(),
    }
}

fn pair_counts(text: &str) -> Wdl {
    let mut counts = Wdl::default();
    for line in text.lines() {
        let fields: Vec<&str> = line.split('\t').collect();
        let sum = |i: usize| fields[i].parse::<i32>().expect("a result");
        match (sum(1) + sum(2)).signum() {
            1 => counts.wins += 1,
            0 => counts.draws += 1,
            _ => counts.losses += 1,
        }
    }
    counts
}

/// Different start positions that are not in the official sets.
fn openings(dir: &str) -> Vec<Vec<String>> {
    let mut seen = yardstick_keys();
    let mut kept = HashSet::new();
    read_games(&std::path::Path::new(dir).join("games.tsv"))
        .into_iter()
        .filter(|game| {
            let (board, _) = position(&game.moves);
            let key = position_key(&board_to_sfen(&board)).to_string();
            seen.insert(key.clone()) && kept.insert(key)
        })
        .map(|game| game.moves)
        .collect()
}

fn run_match(args: &[String]) {
    let nodes = option(args, "--nodes", 10_000);
    let jobs = option(args, "--jobs", 1) as usize;
    let skip = option(args, "--skip", 0) as usize;
    let minutes = option(args, "--minutes", 0);
    let change = args.iter().position(|a| a == "--change");
    let change = change.map(|i| args[i + 1].as_str());
    load_weights(&args[0]);
    let openings = openings(&args[3]);
    let last = openings
        .len()
        .min(skip + option(args, "--pairs", 10_000) as usize);
    let sprt = Sprt::default();
    let started = Instant::now();
    let mut text = std::fs::read_to_string(&args[4]).unwrap_or_default();
    let mut verdict = Verdict::Undecided;
    // Whole batches are judged, so that short games do not count first.
    while verdict == Verdict::Undecided
        && (minutes == 0 || started.elapsed().as_secs() < minutes * 60)
    {
        let from = skip + text.lines().count();
        let batch = last.saturating_sub(from).min(jobs * 25);
        if batch == 0 {
            break;
        }
        let lines = parallel(batch, jobs, |i| {
            let models = Rc::new(Models::load(&args[1], &args[2], change));
            let id = from + i;
            let games = [Color::Black, Color::White]
                .map(|studied| play(&models, &openings[id], studied, nodes));
            let [a, b] = &games;
            format!(
                "{id}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                a.result, b.result, a.plies, b.plies, a.used, b.used
            )
        });
        let lines = lines.concat();
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&args[4])
            .expect("open OUT.tsv");
        file.write_all(lines.as_bytes()).expect("write OUT.tsv");
        text.push_str(&lines);
        verdict = sprt.judge(pair_counts(&text)).expect("SPRT").verdict;
    }
    let counts = pair_counts(&text);
    let judged = sprt.judge(counts).expect("SPRT");
    let run = manifest(serde_json::json!({
        "weights_sha256": sha256(&args[0]),
        "cold_sha256": sha256(&args[1]),
        "warm_sha256": sha256(&args[2]),
        "change_sha256": change.and_then(sha256),
        "openings": openings.len(),
        "nodes": nodes,
        "jobs": jobs,
        "pairs_won_drawn_lost": [counts.wins, counts.draws, counts.losses],
        "llr": judged.llr,
        "verdict": format!("{:?}", judged.verdict),
        "seconds": started.elapsed().as_secs(),
    }));
    println!("{}", serde_json::to_string_pretty(&run).unwrap());
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(args.len() >= 6, "{USAGE}");
    match args[0].as_str() {
        "observe" => observe(&args[1..]),
        "match" => run_match(&args[1..]),
        _ => panic!("{USAGE}"),
    }
}
