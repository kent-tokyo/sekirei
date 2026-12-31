//! The opening benchmark. `select` picks and splits positions of self-played
//! games; `search` measures them.
//!
//! See bench/next-opening/README.md.

#![forbid(unsafe_code)]

#[path = "support/games.rs"]
mod games;
mod support;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use games::{Game, read_decisions, read_games, score, yardstick_keys};
use sekirei_book::position_key;
use sekirei_core::board::Board;
use sekirei_core::movegen::{generate_legal_moves, is_in_check};
use sekirei_core::mv::Move;
use sekirei_core::policy;
use sekirei_core::search::{MATE_SCORE, SearchConfig, SearchDiagnostics, SearchInfo, Searcher};
use sekirei_core::sfen::{PositionHistory, board_to_sfen, move_from_usi, move_to_usi};
use sekirei_core::tt::Tt;
use sekirei_next_opening::bench::{
    Answer, LESSON_SCHEMA, Lesson, Line, MEASUREMENT_SCHEMA, Measurement, POSITION_SCHEMA, Phase,
    Position, check, read,
};
use sekirei_next_opening::book::{BookPath, BookState, Decision};
use sekirei_next_opening::split::{self, Candidate, Rules, Split, choose};
use sekirei_next_opening::strategy::opening;
use support::{load_weights, manifest, option, parallel, position, sha256};

const USAGE: &str = "usage: opening_bench select OUT_DIR GAMES_DIR... [--count 1000] [--seed 1]\n\
       opening_bench search WEIGHTS.bin POSITIONS.jsonl OUT_DIR --split train|tune \
[--nodes 10000] [--skip 0] [--limit 1000000] [--jobs 1]\n\
       opening_bench teach WEIGHTS.bin OUT_DIR GAMES_DIR... --avoid GAMES_DIR... \
[--nodes 10000] [--skip 0] [--limit 1000000] [--jobs 1]";
/// Positions after the last of these plies are no opening here.
const LAST_PLY: usize = 40;
const COMMON: usize = 4;
const PER_GAME: usize = 3;
const SPACING: usize = 4;
/// Reference and loss budgets over the short one.
const REFERENCE: u64 = 64;
const LOSS: u64 = 16;
const LINES: u32 = 5;
/// Each ranked move gets about as many nodes as the reference.
const RANKING: u64 = REFERENCE * LINES as u64;
const HASH_MB: usize = 64;
const MAX_DEPTH: u32 = 64;

struct Source {
    name: String,
    game: Game,
    decisions: Vec<Decision>,
    boards: Vec<String>,
}

fn load(dir: &str) -> Vec<Source> {
    let dir = Path::new(dir);
    let name = dir.file_name().expect("a directory").to_string_lossy();
    let games = read_games(&dir.join("games.tsv"));
    let decisions = read_decisions(&dir.join("decisions.jsonl"), games.len());
    games
        .into_iter()
        .zip(decisions)
        .map(|(game, decisions)| {
            let (mut board, _) = position(&[]);
            let mut boards = vec![position_key(&board_to_sfen(&board)).to_string()];
            for usi in game.moves.iter().take(LAST_PLY) {
                board.do_move(move_from_usi(usi, &board).expect("legal game"));
                boards.push(position_key(&board_to_sfen(&board)).to_string());
            }
            Source {
                name: name.to_string(),
                game,
                decisions,
                boards,
            }
        })
        .collect()
}

impl Source {
    fn phase(&self, ply: usize) -> Phase {
        let states: Vec<BookState> = self.decisions.iter().map(|d| d.state).collect();
        if BookPath::new(&states).exit.is_none_or(|exit| ply < exit) {
            Phase::InBook
        } else if states[ply] == BookState::Hit {
            Phase::Rejoined
        } else {
            Phase::Left
        }
    }

    fn position(&self, ply: usize) -> Position {
        let states: Vec<BookState> = self.decisions.iter().map(|d| d.state).collect();
        let (board, _) = position(&self.game.moves[..ply]);
        let phase = self.phase(ply);
        Position {
            schema: POSITION_SCHEMA.into(),
            position_id: format!("{}-{}+{ply}", self.name, self.game.id),
            game_id: format!("{}-{}", self.name, self.game.id),
            group_id: String::new(),
            source: self.name.clone(),
            split: Split::Train,
            key: self.boards[ply].clone(),
            moves_usi: self.game.moves[..ply].join(" "),
            ply: ply as u32,
            opening: opening(self.boards.iter().map(String::as_str)),
            in_check: is_in_check(&board, board.side_to_move),
            book_state: states[ply],
            phase,
            exit_offset: BookPath::new(&states)
                .exit
                .filter(|_| phase != Phase::InBook)
                .map(|exit| (ply - exit) as u32),
            book_move: self.decisions[ply].selected.clone(),
        }
    }

    /// Whether the game goes on from here.
    fn playable(&self, ply: usize) -> bool {
        let (mut board, history) = position(&self.game.moves[..ply]);
        history.outcome_at_current_position().is_none()
            && !generate_legal_moves(&mut board).is_empty()
    }
}

fn counted<T: Ord>(values: impl IntoIterator<Item = T>) -> BTreeMap<T, usize> {
    let mut counts = BTreeMap::new();
    for value in values {
        *counts.entry(value).or_default() += 1;
    }
    counts
}

fn name(value: &impl serde::Serialize) -> String {
    let value = serde_json::to_value(value).unwrap();
    value.as_str().expect("a plain enum").to_string()
}

fn select(args: &[String]) {
    let out = Path::new(&args[0]);
    std::fs::create_dir_all(out).expect("create OUT_DIR");
    let rules = Rules {
        count: option(args, "--count", 1000) as usize,
        common: COMMON,
        per_game: PER_GAME,
        spacing: SPACING,
        seed: option(args, "--seed", 1),
    };
    let dirs: Vec<&String> = args[1..]
        .iter()
        .take_while(|a| !a.starts_with("--"))
        .collect();
    let sources: Vec<Source> = dirs.iter().flat_map(|dir| load(dir)).collect();
    let official = yardstick_keys();
    let mut in_yardstick = 0;
    let games: Vec<split::Game> = sources
        .iter()
        .map(|s| {
            let last = (s.game.moves.len())
                .min(s.boards.len())
                .min(s.decisions.len());
            let candidates = (1..last)
                .filter(|&ply| {
                    let used = official.contains(&s.boards[ply]);
                    in_yardstick += usize::from(used);
                    !used && s.playable(ply)
                })
                .map(|ply| {
                    let p = s.position(ply);
                    Candidate {
                        ply,
                        stratum: format!("{}/{}/{}", name(&p.opening), p.band(), name(&p.phase)),
                    }
                })
                .collect();
            split::Game {
                id: format!("{}-{}", s.name, s.game.id),
                class: name(&opening(s.boards.iter().map(String::as_str))),
                keys: s.boards.clone(),
                candidates,
            }
        })
        .collect();
    let positions: Vec<Position> = choose(&games, rules)
        .iter()
        .map(|pick| Position {
            group_id: games[pick.group].id.clone(),
            split: pick.split,
            ..sources[pick.game].position(pick.ply)
        })
        .collect();
    assert_eq!(check(&positions), Vec::<String>::new());
    let text: String = positions
        .iter()
        .map(|p| serde_json::to_string(p).unwrap() + "\n")
        .collect();
    let file = out.join("positions.jsonl");
    std::fs::write(&file, text).expect("write positions");
    let sizes = counted(split::groups(&games, COMMON));
    let run = manifest(serde_json::json!({
        "sources": dirs.iter().map(|dir| serde_json::json!({
            "dir": dir,
            "games_sha256": sha256(&format!("{dir}/games.tsv")),
            "decisions_sha256": sha256(&format!("{dir}/decisions.jsonl")),
        })).collect::<Vec<_>>(),
        "seed": rules.seed,
        "last_ply": LAST_PLY,
        "common_from_games": COMMON,
        "per_game": PER_GAME,
        "spacing": SPACING,
        "games": games.len(),
        "games_by_opening": counted(sources.iter()
            .map(|s| name(&opening(s.boards.iter().map(String::as_str))))),
        "groups": sizes.len(),
        "largest_group": sizes.values().max(),
        "candidates": games.iter().map(|g| g.candidates.len()).sum::<usize>(),
        "excluded_yardstick": in_yardstick,
        "positions": positions.len(),
        "positions_sha256": sha256(&file.display().to_string()),
        "by_split": counted(positions.iter().map(|p| name(&p.split))),
        "by_split_opening": counted(positions.iter()
            .map(|p| format!("{}/{}", name(&p.split), name(&p.opening)))),
        "by_split_band": counted(positions.iter()
            .map(|p| format!("{}/{}", name(&p.split), p.band()))),
        "by_split_phase": counted(positions.iter()
            .map(|p| format!("{}/{}", name(&p.split), name(&p.phase)))),
    }));
    let text = serde_json::to_string_pretty(&run).unwrap();
    std::fs::write(out.join("manifest.json"), &text).expect("write manifest");
    println!("{text}");
}

fn limits(max_depth: u32, nodes: u64) -> SearchConfig {
    SearchConfig {
        max_depth,
        node_limit: Some(nodes),
        ..SearchConfig::default()
    }
}

struct Root<'a> {
    moves: &'a [String],
    board: Board,
    history: PositionHistory,
}

impl Root<'_> {
    /// Search with an empty table, or after the same side has searched each of
    /// its earlier turns with the same budget, as in a game.
    fn answer(&self, nodes: u64, warm: bool) -> Answer {
        let observer = Arc::new(SearchDiagnostics::counters_only().with_root_passes());
        let searcher = Searcher::with_diagnostics(Tt::new(HASH_MB), observer.clone());
        if warm {
            for ply in (self.moves.len() % 2..self.moves.len()).step_by(2) {
                let (mut board, history) = position(&self.moves[..ply]);
                searcher.new_search();
                searcher.search_with_history(&mut board, limits(MAX_DEPTH, nodes), &history);
            }
            searcher.new_search();
        }
        let before = observer.root_passes().len();
        let info = searcher.search_with_history(
            &mut self.board.clone(),
            limits(MAX_DEPTH, nodes),
            &self.history,
        );
        Answer {
            initial_order: observer
                .root_passes()
                .get(before)
                .map(|p| p.order.iter().map(|&m| move_to_usi(m)).collect())
                .unwrap_or_default(),
            bestmove: info.best_move.map(move_to_usi),
            depth: info.depth,
            nodes: info.nodes,
            elapsed_us: info.elapsed.as_micros() as u64,
        }
    }

    fn lines(&self, nodes: u64) -> Vec<Line> {
        let config = SearchConfig {
            multi_pv: LINES,
            ..limits(MAX_DEPTH, nodes)
        };
        let (_, lines) = Searcher::new(Tt::new(HASH_MB)).search_multi_pv_with_history_trace(
            &mut self.board.clone(),
            config,
            &self.history,
        );
        lines
            .last()
            .map(|line| {
                let candidates = line.candidates.iter();
                candidates
                    .map(|c| Line {
                        mv: move_to_usi(c.root_move),
                        score: score(c.score, c.bound),
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    fn alone(&self, mv: Move, max_depth: u32, nodes: u64) -> SearchInfo {
        Searcher::new(Tt::new(HASH_MB)).search_root_move_with_history(
            &mut self.board.clone(),
            limits(max_depth, nodes),
            mv,
            &self.history,
        )
    }

    /// Score of the reference minus that of each move, at the depth both reach.
    /// Mates and unfinished searches give no number.
    fn losses(
        &self,
        reference: &str,
        moves: Vec<&String>,
        nodes: u64,
    ) -> BTreeMap<String, Option<i32>> {
        let parse = |usi: &str| move_from_usi(usi, &self.board).expect("legal move");
        let best = parse(reference);
        let base = (!moves.is_empty()).then(|| self.alone(best, MAX_DEPTH, nodes));
        let cp = |mv: Move, found: &SearchInfo, depth: u32| {
            let again = (found.depth != depth).then(|| self.alone(mv, depth, nodes));
            let score = again.as_ref().map_or(found.score, |info| info.score);
            (score.abs() < MATE_SCORE - 1000).then_some(score)
        };
        moves
            .into_iter()
            .map(|usi| {
                let mv = parse(usi);
                let base = base.as_ref().expect("searched");
                let other = self.alone(mv, MAX_DEPTH, nodes);
                let depth = base.depth.min(other.depth);
                let loss = (depth > 0)
                    .then(|| Some(cp(best, base, depth)? - cp(mv, &other, depth)?))
                    .flatten();
                (usi.clone(), loss)
            })
            .collect()
    }

    fn static_order(&self) -> Vec<String> {
        let legal = generate_legal_moves(&mut self.board.clone());
        policy::top_n(&self.board, &Tt::new(1), usize::MAX)
            .into_iter()
            .filter(|mv| legal.contains(mv))
            .map(move_to_usi)
            .collect()
    }
}

fn measure(target: &Position, run_id: &str, nodes: u64) -> Measurement {
    let moves: Vec<String> = target
        .moves_usi
        .split_whitespace()
        .map(str::to_string)
        .collect();
    let (board, history) = position(&moves);
    let root = Root {
        moves: &moves,
        board,
        history,
    };
    let cold = root.answer(nodes, false);
    let warm = root.answer(nodes, true);
    let reference = root.answer(nodes * REFERENCE, false);
    let losses = reference.bestmove.as_deref().map(|best| {
        let mut others: Vec<&String> = [&cold.bestmove, &warm.bestmove, &target.book_move]
            .into_iter()
            .flatten()
            .filter(|mv| *mv != best)
            .collect();
        others.sort();
        others.dedup();
        root.losses(best, others, nodes * LOSS)
    });
    Measurement {
        schema: MEASUREMENT_SCHEMA.into(),
        run_id: run_id.into(),
        position_id: target.position_id.clone(),
        static_order: root.static_order(),
        lines: root.lines(nodes * RANKING),
        cold,
        warm,
        reference,
        losses: losses.unwrap_or_default(),
    }
}

fn search(args: &[String]) {
    assert!(args.len() >= 3, "{USAGE}");
    let nodes = option(args, "--nodes", 10_000);
    let skip = option(args, "--skip", 0) as usize;
    let limit = option(args, "--limit", 1_000_000) as usize;
    let jobs = option(args, "--jobs", 1) as usize;
    // The sealed split stays closed until a later phase needs its final test.
    let wanted = match args
        .iter()
        .position(|a| a == "--split")
        .map(|i| &*args[i + 1])
    {
        Some("train") => Split::Train,
        Some("tune") => Split::Tune,
        _ => panic!("--split must be train or tune\n{USAGE}"),
    };
    let out = Path::new(&args[2]);
    std::fs::create_dir_all(out).expect("create OUT_DIR");
    let started = Instant::now();
    load_weights(&args[0]);
    let weights = sha256(&args[0]);
    let run_id = format!(
        "phase1-{}-n{nodes}-{}",
        weights.as_deref().map_or("unknown", |w| &w[..8]),
        name(&wanted)
    );
    let text = std::fs::read_to_string(&args[1]).expect("read positions");
    let positions: Vec<Position> = read(&text, POSITION_SCHEMA).expect("positions");
    assert_eq!(check(&positions), Vec::<String>::new());
    let positions: Vec<&Position> = positions
        .iter()
        .filter(|p| p.split == wanted)
        .skip(skip)
        .take(limit)
        .collect();
    let measured = parallel(positions.len(), jobs, |i| {
        measure(positions[i], &run_id, nodes)
    });
    let text: String = measured
        .iter()
        .map(|m| serde_json::to_string(m).unwrap() + "\n")
        .collect();
    std::fs::write(out.join("measurements.jsonl"), text).expect("write measurements");
    let run = manifest(serde_json::json!({
        "run_id": run_id,
        "weights_sha256": weights,
        "positions_sha256": sha256(&args[1]),
        "split": wanted,
        "skip": skip,
        "positions": measured.len(),
        "hash_mb": HASH_MB,
        "jobs": jobs,
        "nodes": {"short": nodes, "reference": nodes * REFERENCE,
            "lines": nodes * RANKING, "loss": nodes * LOSS},
        "multi_pv": LINES,
        "seconds": started.elapsed().as_secs(),
    }));
    let text = serde_json::to_string_pretty(&run).unwrap();
    std::fs::write(out.join("manifest.json"), &text).expect("write manifest");
    println!("{text}");
}

/// Positions of one game to learn from, and how far apart they are.
const LESSONS_PER_GAME: usize = 6;
const LESSON_SPACING: usize = 3;
/// Budget of the scored moves over the short search.
const TEACHER: u64 = 16;

/// Search positions of other games for training. A position that any game to
/// avoid reaches is left out, so nothing of the benchmark is learned by heart.
fn teach(args: &[String]) {
    let nodes = option(args, "--nodes", 10_000);
    let skip = option(args, "--skip", 0) as usize;
    let limit = option(args, "--limit", 1_000_000) as usize;
    let jobs = option(args, "--jobs", 1) as usize;
    let dirs = |args: &[String]| -> Vec<String> {
        let named = args.iter().take_while(|a| !a.starts_with("--"));
        named.cloned().collect()
    };
    let games = dirs(&args[2..]);
    let avoid = args.iter().position(|a| a == "--avoid").expect(USAGE);
    let avoid = dirs(&args[avoid + 1..]);
    let out = Path::new(&args[1]);
    std::fs::create_dir_all(out).expect("create OUT_DIR");
    let started = Instant::now();
    load_weights(&args[0]);

    let mut seen = yardstick_keys();
    seen.extend(
        avoid
            .iter()
            .flat_map(|dir| load(dir))
            .flat_map(|s| s.boards),
    );
    let mut wanted: Vec<(u64, String, Vec<String>, String)> = Vec::new();
    let mut avoided = 0;
    for source in games.iter().flat_map(|dir| load(dir)) {
        let id = |ply: usize| format!("{}-{}+{ply}", source.name, source.game.id);
        let last = source.game.moves.len().min(source.boards.len());
        let mut plies: Vec<usize> = (1..last).collect();
        plies.sort_by_key(|&ply| split::order(1, &id(ply)));
        let mut taken: Vec<usize> = Vec::new();
        for ply in plies {
            if taken.len() == LESSONS_PER_GAME {
                break;
            }
            if taken.iter().any(|p| p.abs_diff(ply) < LESSON_SPACING) || !source.playable(ply) {
                continue;
            }
            if !seen.insert(source.boards[ply].clone()) {
                avoided += 1;
                continue;
            }
            taken.push(ply);
            let moves = source.game.moves[..ply].to_vec();
            let rank = split::order(2, &id(ply));
            wanted.push((rank, id(ply), moves, source.boards[ply].clone()));
        }
    }
    wanted.sort();
    let found = wanted.len();
    let wanted: Vec<_> = wanted.into_iter().skip(skip).take(limit).collect();
    let lessons = parallel(wanted.len(), jobs, |i| {
        let (_, id, moves, key) = &wanted[i];
        let (board, history) = position(moves);
        let root = Root {
            moves,
            board,
            history,
        };
        Lesson {
            schema: LESSON_SCHEMA.into(),
            position_id: id.clone(),
            key: key.clone(),
            last_move: moves.last().cloned(),
            ply: moves.len() as u32,
            order: root.answer(nodes, true).initial_order,
            lines: root.lines(nodes * TEACHER),
        }
    });
    let text: String = lessons
        .iter()
        .map(|l| serde_json::to_string(l).unwrap() + "\n")
        .collect();
    std::fs::write(out.join("lessons.jsonl"), text).expect("write lessons");
    let hashes = |dirs: &[String]| -> BTreeMap<String, Option<String>> {
        let hash = |dir: &String| (dir.clone(), sha256(&format!("{dir}/games.tsv")));
        dirs.iter().map(hash).collect()
    };
    let run = manifest(serde_json::json!({
        "weights_sha256": sha256(&args[0]),
        "games_sha256": hashes(&games),
        "avoided_games_sha256": hashes(&avoid),
        "avoided_positions": avoided,
        "positions_found": found,
        "skip": skip,
        "positions": lessons.len(),
        "hash_mb": HASH_MB,
        "jobs": jobs,
        "nodes": {"order": nodes, "lines": nodes * TEACHER},
        "multi_pv": LINES,
        "seconds": started.elapsed().as_secs(),
    }));
    let text = serde_json::to_string_pretty(&run).unwrap();
    std::fs::write(out.join("manifest.json"), &text).expect("write manifest");
    println!("{text}");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.split_first() {
        Some((mode, rest)) if mode == "select" && rest.len() >= 2 => select(rest),
        Some((mode, rest)) if mode == "search" => search(rest),
        Some((mode, rest)) if mode == "teach" && rest.len() >= 3 => teach(rest),
        _ => panic!("{USAGE}"),
    }
}
