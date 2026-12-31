//! Phase 8: look for moves no known game played, and try to refute them.
//! Every candidate stays in the ledger. See docs/next-opening/phase-8.md.

#![forbid(unsafe_code)]

#[path = "support/arena.rs"]
#[allow(dead_code)]
mod arena;
#[path = "support/games.rs"]
#[allow(dead_code)]
mod games;
#[path = "support/root.rs"]
mod root;
mod support;

use std::collections::BTreeMap;
use std::path::Path;

use arena::{limits, new_searcher};
use games::yardstick_keys;
use root::Root;
use sekirei_book::position_key;
use sekirei_core::board::Board;
use sekirei_core::color::Color;
use sekirei_core::movegen::generate_legal_moves;
use sekirei_core::mv::Move;
use sekirei_core::sfen::{board_to_sfen, move_from_usi, move_to_usi};
use sekirei_next_opening::bench::read;
use sekirei_next_opening::features::Board as Features;
use sekirei_next_opening::horizon::{ROW_SCHEMA, Row, splits};
use sekirei_next_opening::ledger::{
    Candidate, Check, Kind, Known, LEDGER_SCHEMA, Played, check, limit, tally,
};
use sekirei_next_opening::metrics::{quantile, resampled_interval};
use sekirei_next_opening::model::Model;
use sekirei_next_opening::plan::{Change, Groups, change, softmax};
use sekirei_next_opening::split::{Split, order};
use support::{load_weights, manifest, option, parallel, position, sha256};

const USAGE: &str = "\
usage: opening_discover find OUT.jsonl WEIGHTS.bin NAME POLICY.bin STARTS_DIR HORIZON_DIR
         GAMES_DIR... [--positions 400] [--jobs 1]
       opening_discover check IN.jsonl OUT.jsonl WEIGHTS.bin NAME STAGE NODES
         [--keep N] [--replies 0] [--jobs 1]
       opening_discover play IN.jsonl OUT.jsonl WEIGHTS.bin NAME STAGE SEED GAMES [--jobs 1]
       opening_discover report IN.jsonl
STARTS_DIR, HORIZON_DIR and GAMES_DIR hold the known games. NAME is the name of
the weights in the ledger.";
const FIND_SEED: u64 = 801;
const DRAWS: usize = 8;
const TEMPERATURE: f64 = 2.0;
const LINE: usize = 8;
const LINE_NODES: u64 = 10_000;
const KNOWN_PLIES: usize = 60;
const GROUPS: usize = 32;

fn key(board: &Board) -> String {
    position_key(&board_to_sfen(board)).to_string()
}

fn words(text: &str) -> Vec<String> {
    text.split_whitespace().map(String::from).collect()
}

/// A number from 0 to 1 that only depends on the seed and the name.
fn random(seed: u64, name: &str) -> f64 {
    order(seed, name) as f64 / u64::MAX as f64
}

fn horizon_games(dir: &str) -> Vec<(String, Vec<String>)> {
    let text = std::fs::read_to_string(Path::new(dir).join("games.jsonl")).expect("read games");
    let read = |line: &str| {
        let game: serde_json::Value = serde_json::from_str(line).expect("a game");
        let part = |name: &str| words(game[name].as_str().expect("moves"));
        let id = game["game"].as_str().expect("a name").to_string();
        (id, [part("start"), part("moves")].concat())
    };
    text.lines().map(read).collect()
}

fn listed_games(dir: &str) -> Vec<Vec<String>> {
    let text = std::fs::read_to_string(Path::new(dir).join("games.tsv")).expect("read games");
    let moves = |line: &str| words(line.split('\t').nth(3).expect("moves"));
    text.lines().map(moves).collect()
}

fn known_games<'a>(games: impl Iterator<Item = &'a Vec<String>>) -> Known {
    let mut known = Known::new("next-opening-v1");
    for moves in games {
        let mut board = position(&[]).0;
        for usi in moves.iter().take(KNOWN_PLIES) {
            known.add(&key(&board), Some(usi));
            board.do_move(move_from_usi(usi, &board).expect("legal game"));
        }
        known.add(&key(&board), None);
    }
    known
}

fn features(moves: &[String]) -> Features {
    let sfen = board_to_sfen(&position(moves).0);
    Features::new(&sfen, None, moves.len() as u32).expect("a position")
}

/// Groups of changes over a stretch as in Phase 6, and how odd a known change
/// may be.
fn known_plans(dir: &str, games: &[(String, Vec<String>)]) -> (Groups, f64) {
    let text = std::fs::read_to_string(Path::new(dir).join("rows.jsonl")).expect("read rows");
    let rows: Vec<Row> = read(&text, ROW_SCHEMA).expect("rows");
    let split: BTreeMap<&str, Split> = rows
        .iter()
        .map(|r| r.game.as_str())
        .zip(splits(&rows, 1))
        .collect();
    let changes = |wanted: Split| -> Vec<Change> {
        let games = games
            .iter()
            .filter(|g| split.get(g.0.as_str()) == Some(&wanted));
        games
            .flat_map(|(_, moves)| {
                let starts = [8, 13, 18, 23]
                    .into_iter()
                    .filter(|at| at + LINE <= moves.len());
                starts.map(|at| change(&features(&moves[..at]), &features(&moves[..at + LINE])))
            })
            .collect()
    };
    let groups = Groups::fit(&changes(Split::Train), GROUPS, 1);
    let mut odd: Vec<f64> = changes(Split::Tune)
        .iter()
        .map(|c| groups.oddness(c))
        .collect();
    odd.sort_by(f64::total_cmp);
    (groups, quantile(&odd, 0.95).expect("known changes"))
}

/// Moves drawn without repetition from the flattened policy.
fn draw(policy: &Model, moves: &[String], board: &Board) -> Vec<Move> {
    let last = moves.last().map(String::as_str);
    let here = Features::new(&board_to_sfen(board), last, moves.len() as u32).expect("a position");
    let legal = generate_legal_moves(&mut board.clone());
    let parse = |&m: &Move| here.parse(&move_to_usi(m)).expect("a move");
    let parsed: Vec<_> = legal.iter().map(parse).collect();
    let scores = policy.scores(&here, &parsed);
    let mut chances: Vec<f64> = scores.iter().map(|&s| f64::from(s) / TEMPERATURE).collect();
    softmax(&mut chances);
    let mut drawn = Vec::new();
    for turn in 0..DRAWS.min(legal.len()) {
        let sum: f64 = chances.iter().sum();
        let mut left = random(FIND_SEED, &format!("{} {turn}", moves.join(" "))) * sum;
        let hit = chances.iter().position(|p| {
            left -= p;
            left < 0.0
        });
        let hit = hit.unwrap_or(0);
        chances[hit] = 0.0;
        drawn.push(legal[hit]);
    }
    drawn
}

fn find(args: &[String]) {
    load_weights(&args[1]);
    let policy = Model::from_bytes(&std::fs::read(&args[3]).expect("policy")).expect("a policy");
    let starts = listed_games(&args[4]);
    let horizon = horizon_games(&args[5]);
    let dirs = args[6..].iter().take_while(|a| !a.starts_with("--"));
    let older: Vec<Vec<String>> = dirs.flat_map(|dir| listed_games(dir)).collect();
    let known = known_games(
        starts
            .iter()
            .chain(horizon.iter().map(|g| &g.1))
            .chain(&older),
    );
    let (groups, odd) = known_plans(&args[5], &horizon);
    let games = starts.len() + horizon.len() + older.len();
    println!(
        "{games} known games, {} positions, plans within {odd:.2}",
        known.len()
    );

    let mut seen = yardstick_keys();
    let mut names: Vec<usize> = (0..starts.len()).collect();
    names.sort_by_key(|i| order(FIND_SEED, &i.to_string()));
    let roots: Vec<Vec<String>> = names
        .iter()
        .map(|&i| starts[i][..(8 + i % 5).min(starts[i].len())].to_vec())
        .filter(|moves| seen.insert(key(&position(moves).0)))
        .take(option(args, "--positions", 400) as usize)
        .collect();
    let found = parallel(roots.len(), option(args, "--jobs", 1) as usize, |i| {
        let moves = &roots[i];
        let board = position(moves).0;
        let here = key(&board);
        let mut found = Vec::new();
        for mv in draw(&policy, moves, &board) {
            let usi = move_to_usi(mv);
            if known.has_move(&here, &usi) {
                continue;
            }
            let mut candidate = Candidate::new(&known, &here, &moves.join(" "), &usi);
            let mut line = [moves.clone(), vec![usi]].concat();
            let joins = known.has_position(&key(&position(&line).0));
            let searcher = new_searcher();
            while line.len() < moves.len() + LINE {
                let (mut board, history) = position(&line);
                searcher.new_search();
                let info = searcher.search_with_history(&mut board, limits(LINE_NODES), &history);
                let Some(mv) = info.best_move else { break };
                line.push(move_to_usi(mv));
            }
            candidate.line = line[moves.len() + 1..].to_vec();
            let whole = line.len() == moves.len() + LINE;
            let change = change(&features(moves), &features(&line));
            candidate.plan = groups.of(&change);
            candidate.kind = if joins {
                Kind::Transposition
            } else if whole && groups.oddness(&change) <= odd {
                Kind::KnownPlan
            } else {
                Kind::Unsorted
            };
            if joins {
                candidate.reject("only another order");
            }
            found.push(candidate);
        }
        found
    });
    save(args, &args[0], &args[1], &found.concat());
}

fn load(path: &str) -> Vec<Candidate> {
    let text = std::fs::read_to_string(path).expect("read the ledger");
    let all: Vec<Candidate> = read(&text, LEDGER_SCHEMA).expect("a ledger");
    let problems = check(&all);
    assert!(problems.is_empty(), "{problems:?}");
    all
}

/// Write the ledger, and next to it how this step was made.
fn save(args: &[String], path: &str, weights: &str, all: &[Candidate]) {
    assert!(!Path::new(path).exists(), "{path} exists");
    let problems = check(all);
    assert!(problems.is_empty(), "{problems:?}");
    let lines: Vec<String> = all
        .iter()
        .map(|c| serde_json::to_string(c).unwrap())
        .collect();
    std::fs::write(path, lines.join("\n") + "\n").expect("write the ledger");
    let run = manifest(serde_json::json!({
        "arguments": args,
        "weights_sha256": sha256(weights),
        "candidates": all.len(),
    }));
    let text = serde_json::to_string_pretty(&run).unwrap();
    std::fs::write(format!("{path}.manifest.json"), text).expect("write the manifest");
    report(all);
}

fn report(all: &[Candidate]) {
    println!("{} candidates", all.len());
    for ((kind, place), n) in tally(all) {
        println!("{kind:?}\t{place}\t{n}");
    }
}

/// The best move that is not `own`.
fn rival(root: &Root, own: Move, nodes: u64) -> Option<Move> {
    let mut config = limits(nodes);
    let search = |config| {
        let mut board = root.board.clone();
        new_searcher().search_multi_pv_with_history_trace(&mut board, config, &root.history)
    };
    let best = search(config).0.best_move?;
    if best != own {
        return Some(best);
    }
    config.multi_pv = 2;
    let lines = search(config).1;
    let mut moves = lines.last()?.candidates.iter().map(|c| c.root_move);
    moves.find(|&mv| mv != own)
}

fn run_check(args: &[String]) {
    let mut all = load(&args[0]);
    load_weights(&args[2]);
    let (name, stage) = (&args[3], &args[4]);
    let nodes: u64 = args[5].parse().expect("NODES");
    let replies = option(args, "--replies", 0) as u32;
    let open: Vec<usize> = (0..all.len()).filter(|&i| all[i].open()).collect();
    let checks = parallel(open.len(), option(args, "--jobs", 1) as usize, |i| {
        let candidate = &all[open[i]];
        let moves = words(&candidate.moves_usi);
        let (board, history) = position(&moves);
        let own = move_from_usi(&candidate.mv, &board).expect("a legal candidate");
        let root = Root {
            moves: &moves,
            board,
            history,
        };
        let before = candidate.checks.last().and_then(|c| c.against.clone());
        let (against, gap) = if replies > 0 {
            // The same rival as in the check before.
            let other = before.map(|m| move_from_usi(&m, &root.board).expect("a move"));
            let value = |mv: Move| root.after_replies(mv, replies, nodes);
            let gap = other.and_then(|other| Some(value(own)? - value(other)?));
            (other, gap)
        } else {
            let other = rival(&root, own, nodes);
            (other, other.and_then(|other| root.gap(other, own, nodes)))
        };
        Check {
            stage: stage.clone(),
            evaluator: name.clone(),
            nodes,
            against: against.map(move_to_usi),
            gap,
        }
    });
    for (i, check) in open.into_iter().zip(checks) {
        all[i].check(check);
    }
    limit(
        &mut all,
        option(args, "--keep", u64::MAX) as usize,
        "budget",
    );
    save(args, &args[1], &args[2], &all);
}

/// Points of the side to move at `start` after it plays `mv`.
fn points(start: &[String], mv: &str, nodes: u64) -> f64 {
    let mover = position(start).0.side_to_move;
    let start = [start, &[mv.to_string()]].concat();
    let searchers = [new_searcher(), new_searcher()];
    let (black, _, _) = arena::play(&start, |turn| {
        let searcher = &searchers[turn.side as usize];
        searcher.new_search();
        let mut board = turn.board.clone();
        let info = searcher.search_with_history(&mut board, limits(nodes), turn.history);
        (info.best_move, Some(info.score))
    });
    f64::from(if mover == Color::Black {
        black + 1
    } else {
        1 - black
    }) / 2.0
}

fn play(args: &[String]) {
    let mut all = load(&args[0]);
    load_weights(&args[2]);
    let seed: u64 = args[5].parse().expect("SEED");
    let games: usize = args[6].parse().expect("GAMES");
    let used = |c: &Candidate| c.played.iter().any(|p| p.seed == seed);
    assert!(
        seed != FIND_SEED && !all.iter().any(used),
        "the seed was used"
    );
    let open: Vec<usize> = (0..all.len()).filter(|&i| all[i].open()).collect();
    // The best other move by the first evaluator that searched deep.
    let rivals: Vec<String> = open
        .iter()
        .map(|&i| {
            let mut checks = all[i].checks.iter().rev();
            checks
                .find(|c| c.evaluator == args[3])
                .and_then(|c| c.against.clone())
                .expect("a rival")
        })
        .collect();
    let jobs = option(args, "--jobs", 1) as usize;
    let results = parallel(open.len() * games, jobs, |i| {
        let (nth, game) = (i / games, i % games);
        let candidate = &all[open[nth]];
        let name = format!("{} {game}", candidate.candidate_id);
        let nodes = 9_000 + (random(seed, &name) * 2_000.0) as u64;
        let start = words(&candidate.moves_usi);
        [&candidate.mv, &rivals[nth]].map(|mv| points(&start, mv, nodes))
    });
    let saved: Vec<(String, f64)> = results
        .iter()
        .enumerate()
        .map(|(i, r)| (all[open[i / games]].candidate_id.clone(), r[0] - r[1]))
        .collect();
    for (nth, &i) in open.iter().enumerate() {
        let own = &results[nth * games..][..games];
        all[i].play(Played {
            stage: args[4].clone(),
            evaluator: args[3].clone(),
            seed,
            games: games as u32,
            points: own.iter().map(|r| r[0]).sum(),
            other: own.iter().map(|r| r[1]).sum(),
        });
    }
    let n = results.len().max(1) as f64;
    let share = |k: usize| 100.0 * results.iter().map(|r| r[k]).sum::<f64>() / n;
    println!(
        "{} games each: {:.1}% against {:.1}%",
        results.len(),
        share(0),
        share(1)
    );
    println!(
        "{:?}",
        resampled_interval(saved.iter().map(|s| (s.0.as_str(), s.1)))
    );
    save(args, &args[1], &args[2], &all);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let command = args.first().map(String::as_str);
    match command {
        Some("find") if args.len() >= 8 => find(&args[1..]),
        Some("check") if args.len() >= 7 => run_check(&args[1..]),
        Some("play") if args.len() >= 8 => play(&args[1..]),
        Some("report") if args.len() == 2 => report(&load(&args[1])),
        _ => panic!("{USAGE}"),
    }
}
