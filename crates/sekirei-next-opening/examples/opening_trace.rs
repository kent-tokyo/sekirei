//! Search the positions where held-out games leave the book, with a short and
//! a long node budget, and write the trace `opening-report` reads.
//!
//! See crates/sekirei-next-opening/README.md.

#![forbid(unsafe_code)]

mod support;

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use sekirei_book::position_key;
use sekirei_core::board::Board;
use sekirei_core::color::Color;
use sekirei_core::movegen::generate_legal_moves;
use sekirei_core::mv::Move;
use sekirei_core::search::{
    MATE_SCORE, RootPass, SearchBound, SearchConfig, SearchDiagnostics, SearchInfo,
    SearchIteration, Searcher,
};
use sekirei_core::sfen::{
    PositionHistory, board_to_sfen, move_from_usi, move_to_usi, parse_position_cmd_with_history,
};
use sekirei_core::tt::Tt;
use sekirei_next_opening::book::{BookPath, BookState, parse_decision};
use sekirei_next_opening::trace::{
    Iteration, Position, Record, Replay, Role, SCHEMA, Score, ScoreBound, ScoreKind, Search, Side,
    StopReason,
};
use support::{load_weights, manifest, option, parallel, position, sha256};

const USAGE: &str = "usage: opening_trace WEIGHTS.bin GAMES_DIR OUT_DIR [--nodes 10000] \
[--games 40] [--skip-games 0] [--jobs 1]";
const OFFSETS: [usize; 5] = [0, 1, 2, 4, 8];
/// Reference budget over the short one, and confirming budget over that.
const REFERENCE: u64 = 8;
const CONFIRM: u64 = 8;
const HASH_MB: usize = 64;
const MAX_DEPTH: u32 = 64;

type Outcome = (SearchInfo, Vec<SearchIteration>, Vec<RootPass>);

struct Root<'a> {
    board: &'a Board,
    history: &'a PositionHistory,
    run_id: &'a str,
    id: &'a str,
}

fn bound(bound: SearchBound) -> Option<ScoreBound> {
    match bound {
        SearchBound::Exact => Some(ScoreBound::Exact),
        SearchBound::Lower => Some(ScoreBound::Lower),
        SearchBound::Upper => Some(ScoreBound::Upper),
        SearchBound::Unknown => None,
    }
}

fn score(value: i32, proof: SearchBound) -> Option<Score> {
    let bound = bound(proof)?;
    Some(if value.abs() >= MATE_SCORE - 1000 {
        Score {
            kind: ScoreKind::Mate,
            bound,
            value: value.signum() * (MATE_SCORE - value.abs()),
        }
    } else {
        Score {
            kind: ScoreKind::Cp,
            bound,
            value,
        }
    })
}

impl Root<'_> {
    /// A search from a fresh table and fresh histories.
    fn run(&self, max_depth: u32, nodes: u64, only: Option<Move>) -> Outcome {
        let config = SearchConfig {
            max_depth,
            node_limit: Some(nodes),
            ..SearchConfig::default()
        };
        let observer = Arc::new(SearchDiagnostics::counters_only().with_root_passes());
        let searcher = Searcher::with_diagnostics(Tt::new(HASH_MB), observer.clone());
        let board = &mut self.board.clone();
        let (info, trace) = match only {
            Some(mv) => (
                searcher.search_root_move_with_history(board, config, mv, self.history),
                Vec::new(),
            ),
            None => searcher.search_with_history_trace(board, config, self.history),
        };
        (info, trace, observer.root_passes())
    }

    /// The same search without any observer must give the same answer.
    fn check_unobserved(&self, nodes: u64, observed: &SearchInfo) {
        let plain = Searcher::new(Tt::new(HASH_MB)).search_with_history(
            &mut self.board.clone(),
            SearchConfig {
                max_depth: MAX_DEPTH,
                node_limit: Some(nodes),
                ..SearchConfig::default()
            },
            self.history,
        );
        let signature = |i: &SearchInfo| (i.best_move, i.score, i.depth, i.nodes, i.pv.clone());
        assert_eq!(
            signature(&plain),
            signature(observed),
            "observation changed the search of {}",
            self.id
        );
    }

    fn record(&self, role: Role, nodes: u64, only: Option<Move>, outcome: &Outcome) -> Record {
        let (info, trace, passes) = outcome;
        let elapsed = |depth| {
            let last = passes.iter().rfind(|p| p.depth == depth);
            last.map_or(info.elapsed, |p| p.elapsed).as_micros() as u64
        };
        let mut iterations: Vec<Iteration> = trace
            .iter()
            .map(|it| Iteration {
                depth: it.depth,
                completed: true,
                bestmove: it.best_move.map(move_to_usi),
                score: score(it.score, it.bound),
                nodes: it.nodes,
                elapsed_us: elapsed(it.depth),
            })
            .collect();
        if only.is_some() && info.depth > 0 {
            // A single root move is searched without a trace.
            iterations.push(Iteration {
                depth: info.depth,
                completed: true,
                bestmove: info.best_move.map(move_to_usi),
                score: score(info.score, info.completed_bound),
                nodes: info.nodes,
                elapsed_us: elapsed(info.depth),
            });
        }
        let mut interrupted_moves = Vec::new();
        if let Some(cut) = passes.last().filter(|p| p.aborted) {
            iterations.push(Iteration {
                depth: cut.depth,
                completed: false,
                bestmove: cut.best_move.map(move_to_usi),
                score: None,
                nodes: cut.nodes,
                elapsed_us: elapsed(cut.depth),
            });
            for pass in passes.iter().filter(|p| p.depth == cut.depth) {
                for &mv in &pass.order[..pass.searched] {
                    let usi = move_to_usi(mv);
                    if !interrupted_moves.contains(&usi) {
                        interrupted_moves.push(usi);
                    }
                }
            }
        }
        let stop_reason = match info.abort_reason {
            "budget" => StopReason::NodeLimit,
            "external_stop" => StopReason::External,
            _ if info.score.abs() >= MATE_SCORE - 1000 => StopReason::Mate,
            _ => StopReason::MaxDepth,
        };
        Record::Search(Search {
            schema: SCHEMA.into(),
            run_id: self.run_id.into(),
            position_id: self.id.into(),
            role,
            node_limit: nodes,
            root_move: only.map(move_to_usi),
            initial_order: passes
                .first()
                .filter(|_| only.is_none())
                .map(|p| p.order.iter().map(|&m| move_to_usi(m)).collect())
                .unwrap_or_default(),
            iterations,
            interrupted_moves,
            bestmove: info.best_move.map(move_to_usi),
            score: score(info.score, info.completed_bound).filter(|_| info.depth > 0),
            depth: info.depth,
            nodes: info.nodes,
            elapsed_us: info.elapsed.as_micros() as u64,
            stop_reason,
        })
    }

    /// Search both moves alone within the budget, then again at the depth
    /// that both completed. A mate ends its search early and stays as found.
    fn loss(&self, nodes: u64, moves: [Move; 2]) -> [Outcome; 2] {
        let first = moves.map(|mv| self.run(MAX_DEPTH, nodes, Some(mv)));
        let mate = |o: &Outcome| o.0.score.abs() >= MATE_SCORE - 1000;
        let common = first[0].0.depth.min(first[1].0.depth);
        if common == 0 || first.iter().any(mate) {
            return first;
        }
        moves.map(|mv| self.run(common, nodes, Some(mv)))
    }

    fn study(&self, nodes: u64) -> Vec<Record> {
        let long = nodes * REFERENCE;
        let short = self.run(MAX_DEPTH, nodes, None);
        let reference = self.run(MAX_DEPTH, long, None);
        self.check_unobserved(nodes, &short.0);
        self.check_unobserved(long, &reference.0);
        let mut records = vec![
            self.record(Role::Short, nodes, None, &short),
            self.record(Role::Reference, long, None, &reference),
        ];
        let (Some(a), Some(b)) = (short.0.best_move, reference.0.best_move) else {
            return records;
        };
        if a == b {
            return records;
        }
        let confirm = self.run(MAX_DEPTH, long * CONFIRM, None);
        records.push(self.record(Role::Confirm, long * CONFIRM, None, &confirm));
        let pair = [b, a];
        for (mv, outcome) in pair.into_iter().zip(self.loss(long, pair)) {
            records.push(self.record(Role::Loss, long, Some(mv), &outcome));
        }
        if short.0.depth > 0 {
            for mv in pair {
                let outcome = self.run(short.0.depth, long, Some(mv));
                records.push(self.record(Role::SameDepth, long, Some(mv), &outcome));
            }
        }
        records
    }
}

/// Start positions of the official sets, only to keep them out of the sample.
fn yardstick_keys() -> HashSet<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/yardstick");
    ["sprt.sfen", "gauge.sfen"]
        .iter()
        .flat_map(|name| {
            let text = std::fs::read_to_string(root.join(name)).expect("yardstick set");
            text.lines()
                .filter(|line| !line.trim().is_empty())
                .map(|line| {
                    let (board, _) = parse_position_cmd_with_history(line).expect("yardstick");
                    position_key(&board_to_sfen(&board)).to_string()
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

struct Game {
    id: String,
    moves: Vec<String>,
}

/// The held-out games of `games.tsv`, in order.
fn read_games(path: &Path) -> Vec<Game> {
    let text = std::fs::read_to_string(path).expect("read games");
    text.lines()
        .filter_map(|line| {
            let fields: Vec<&str> = line.split('\t').collect();
            let [id, split, _, moves] = fields[..] else {
                panic!("broken game line: {line}");
            };
            (split == "held_out").then(|| Game {
                id: id.into(),
                moves: moves.split_whitespace().map(str::to_string).collect(),
            })
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(args.len() >= 3, "{USAGE}");
    let nodes = option(&args, "--nodes", 10_000);
    let wanted = option(&args, "--games", 40) as usize;
    let skip = option(&args, "--skip-games", 0) as usize;
    let jobs = option(&args, "--jobs", 1) as usize;
    let input = Path::new(&args[1]);
    let out = Path::new(&args[2]);
    std::fs::create_dir_all(out).expect("create OUT_DIR");
    let started = Instant::now();
    load_weights(&args[0]);
    let weights = sha256(&args[0]);
    let run_id = format!(
        "phase0-{}-n{nodes}-s{skip}",
        weights.as_deref().map_or("unknown", |w| &w[..8])
    );

    let games = read_games(&input.join("games.tsv"));
    let mut states: BTreeMap<String, Vec<BookState>> = BTreeMap::new();
    let log = std::fs::read_to_string(input.join("decisions.jsonl")).expect("read decisions");
    for line in log.lines() {
        // Every replay starts from the initial position.
        let decision = parse_decision(line, true).expect("book decision");
        let game = states.entry(decision.game_id).or_default();
        assert_eq!(game.len(), decision.ply as usize, "a gap in the log");
        game.push(decision.state);
    }
    assert_eq!(states.len(), games.len(), "games in the log");

    let official = yardstick_keys();
    let mut exits = HashSet::new();
    let mut records = Vec::new();
    let mut positions = Vec::new();
    let (mut same_exit, mut in_yardstick, mut too_short, mut terminal) = (0, 0, 0, 0);
    let (mut used, mut eligible) = (0, 0);
    // The engine numbers its games in the order they were sent.
    for (game, states) in games.iter().zip(states.values()) {
        records.push(Record::Replay(Replay {
            schema: SCHEMA.into(),
            run_id: run_id.clone(),
            game_id: game.id.clone(),
            states: states.clone(),
        }));
        let Some(exit) = BookPath::new(states).exit else {
            continue;
        };
        let (board, _) = position(&game.moves[..exit]);
        if !exits.insert(position_key(&board_to_sfen(&board)).to_string()) {
            same_exit += 1;
            continue;
        }
        eligible += 1;
        if eligible <= skip || used == wanted {
            continue;
        }
        used += 1;
        for offset in OFFSETS {
            let ply = exit + offset;
            if ply >= game.moves.len() || ply >= states.len() {
                too_short += 1;
                continue;
            }
            let (mut board, history) = position(&game.moves[..ply]);
            if official.contains(position_key(&board_to_sfen(&board))) {
                in_yardstick += 1;
                continue;
            }
            if history.outcome_at_current_position().is_some()
                || generate_legal_moves(&mut board).is_empty()
            {
                terminal += 1;
                continue;
            }
            // The game's own next move must be legal here.
            move_from_usi(&game.moves[ply], &board).expect("legal game");
            positions.push((
                Position {
                    schema: SCHEMA.into(),
                    run_id: run_id.clone(),
                    game_id: game.id.clone(),
                    position_id: format!("{}+{offset}", game.id),
                    start_sfen: "startpos".into(),
                    moves_usi: game.moves[..ply].join(" "),
                    ply: ply as u32,
                    side: match board.side_to_move {
                        Color::Black => Side::Black,
                        Color::White => Side::White,
                    },
                    history_known: true,
                    book_state: states[ply],
                    exit_offset: offset as u32,
                },
                board,
                history,
            ));
        }
    }
    let studied = parallel(positions.len(), jobs, |i| {
        let (position, board, history) = &positions[i];
        Root {
            board,
            history,
            run_id: &run_id,
            id: &position.position_id,
        }
        .study(nodes)
    });
    let count = positions.len();
    for ((position, _, _), searches) in positions.into_iter().zip(studied) {
        records.push(Record::Position(position));
        records.extend(searches);
    }
    let text: String = records
        .iter()
        .map(|r| serde_json::to_string(r).unwrap() + "\n")
        .collect();
    std::fs::write(out.join("trace.jsonl"), text).expect("write trace");
    let run = manifest(serde_json::json!({
        "run_id": run_id,
        "weights_sha256": weights,
        "games_sha256": sha256(&input.join("games.tsv").display().to_string()),
        "decisions_sha256": sha256(&input.join("decisions.jsonl").display().to_string()),
        "hash_mb": HASH_MB,
        "jobs": jobs,
        "node_limits": [nodes, nodes * REFERENCE, nodes * REFERENCE * CONFIRM],
        "offsets": OFFSETS,
        "held_out_games": games.len(),
        "games_with_a_repeated_exit": same_exit,
        "distinct_exits": eligible,
        "games_sampled": used,
        "positions": count,
        "excluded_yardstick": in_yardstick,
        "excluded_past_the_game": too_short,
        "excluded_terminal": terminal,
        "observation_changed_search": false,
        "seconds": started.elapsed().as_secs(),
    }));
    let text = serde_json::to_string_pretty(&run).unwrap();
    std::fs::write(out.join("manifest.json"), &text).expect("write manifest");
    println!("{text}");
}
