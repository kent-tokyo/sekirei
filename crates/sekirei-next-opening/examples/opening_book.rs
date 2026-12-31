//! Phase 4: build a development book, review its moves with searches, write a
//! candidate without the refuted ones, and play books against each other.
//! No book in use is changed. See docs/next-opening/phase-4.md.

#![forbid(unsafe_code)]

#[path = "support/arena.rs"]
#[allow(dead_code)]
mod arena;
#[path = "support/games.rs"]
#[allow(dead_code)]
mod games;
mod support;

use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use arena::{Turn, limits, new_searcher};
use games::{read_games, yardstick_keys};
use sekirei_book::{Book, BuildConfig, Builder, Outcome, position_key};
use sekirei_core::board::Board;
use sekirei_core::color::Color;
use sekirei_core::movegen::{generate_legal_moves, is_in_check};
use sekirei_core::mv::Move;
use sekirei_core::search::{MATE_SCORE, SearchInfo};
use sekirei_core::sfen::{
    PositionHistory, RepetitionOutcome, board_to_sfen, move_from_usi, move_to_usi,
};
use sekirei_next_opening::book::parse_decision;
use sekirei_next_opening::features::Board as Features;
use sekirei_next_opening::model::Model;
use sekirei_next_opening::rank::order;
use sekirei_next_opening::review::{Challenge, REVIEW_SCHEMA, Review, Verdict, prune};
use support::{load_weights, manifest, option, parallel, position, sha256};

const USAGE: &str = "\
usage: opening_book build OUT.jsonl GAMES_DIR...
       opening_book review WEIGHTS.bin MODEL.bin BOOK.jsonl OUT.jsonl GAMES_DIR...
         [--jobs 1] [--rare 100]
       opening_book prune BOOK.jsonl REVIEWS.jsonl OUT.jsonl [--margin 30]
       opening_book check SEKIREI_BIN BOOK.jsonl REVIEWS.jsonl LOG.jsonl
       opening_book match WEIGHTS.bin BOOK1.jsonl|none BOOK2.jsonl|none STARTS_DIR OUT.tsv
         [--nodes 10000] [--pairs 10000] [--skip 0] [--jobs 1] [--minutes 0]
       opening_book local WEIGHTS.bin OLD.jsonl NEW.jsonl REVIEWS.jsonl OUT.tsv [--jobs 1]
review: --rare is how many positions with too few games are examined as well.
match: the results are those of BOOK1.
local: from every position where NEW lacks the first move of OLD, the side to
move plays with NEW and with OLD against OLD, at eight node limits.";
const BOOK_PLIES: usize = 30;
/// The default `BookMinConfidence` of the engine.
const MIN_CONFIDENCE: f64 = 0.20;
const PROPOSE_NODES: u64 = 80_000;
const FIRST_NODES: u64 = 160_000;
const DEEPER_NODES: u64 = 640_000;
const REPLY_NODES: u64 = 480_000;
const REPLIES: u32 = 3;
const MARGIN_CP: i32 = 30;

struct Game {
    black: Option<i32>,
    moves: Vec<String>,
}

fn results(dirs: &[String]) -> Vec<Game> {
    let mut seen = HashSet::new();
    let mut games = Vec::new();
    for dir in dirs {
        let text = std::fs::read_to_string(Path::new(dir).join("games.tsv")).expect("read games");
        for line in text.lines() {
            let fields: Vec<&str> = line.split('\t').collect();
            if seen.insert(fields[3].to_string()) {
                games.push(Game {
                    black: match fields[2] {
                        "1" => Some(1),
                        "0" => Some(-1),
                        "0.5" => Some(0),
                        _ => None,
                    },
                    moves: fields[3].split_whitespace().map(str::to_string).collect(),
                });
            }
        }
    }
    games
}

fn directories(args: &[String]) -> Vec<String> {
    let dirs = args.iter().take_while(|a| !a.starts_with("--"));
    dirs.cloned().collect()
}

fn build(args: &[String]) {
    let games = results(&directories(&args[1..]));
    let mut builder = Builder::default();
    for game in &games {
        let (mut board, _) = position(&[]);
        for usi in game.moves.iter().take(BOOK_PLIES) {
            let own = if board.side_to_move == Color::Black {
                1
            } else {
                -1
            };
            let outcome = match game.black.map(|black| black * own) {
                Some(1) => Outcome::Success,
                Some(0) => Outcome::Draw,
                Some(_) => Outcome::Failure,
                None => Outcome::Unknown,
            };
            builder.add(&board_to_sfen(&board), usi, outcome, None);
            board.do_move(move_from_usi(usi, &board).expect("legal game"));
        }
    }
    let config = BuildConfig {
        min_count: 2,
        max_actions_per_state: 6,
        smoothing_alpha: 5.0,
    };
    let book = builder.finish(&config);
    let file = std::fs::File::create(&args[0]).expect("create book");
    sekirei_book::save(&book, &config, std::io::BufWriter::new(file)).expect("write book");
    println!("{} games, {} positions", games.len(), book.len());
}

fn load_book(path: &str) -> Option<Book> {
    let open = || BufReader::new(std::fs::File::open(path).expect("open book"));
    (path != "none").then(|| sekirei_book::load(open()).expect("a book"))
}

/// The book's move, chosen as `Book::decision` of the engine does; `check`
/// compares the two.
fn book_move(book: &Book, board: &Board, history: &PositionHistory) -> Option<Move> {
    if history.outcome_at_current_position().is_some() {
        return None;
    }
    let legal = generate_legal_moves(&mut board.clone());
    book.actions(&board_to_sfen(board))
        .iter()
        .filter(|a| a.confidence >= MIN_CONFIDENCE)
        .filter_map(|a| move_from_usi(&a.action, board).ok())
        .filter(|mv| legal.contains(mv))
        .find(|&mv| {
            let (mut board, mut history) = (board.clone(), history.clone());
            let side = board.side_to_move;
            board.do_move(mv);
            history.push_after_move(board.hash(), side, is_in_check(&board, board.side_to_move));
            history.outcome_at_current_position() != Some(RepetitionOutcome::PerpetualCheck(side))
        })
}

fn cp(info: &SearchInfo) -> Option<i32> {
    (info.depth > 0 && info.score.abs() < MATE_SCORE - 1000).then_some(info.score)
}

struct Root<'a> {
    moves: &'a [String],
    board: Board,
    history: PositionHistory,
}

impl Root<'_> {
    fn alone(&self, mv: Move, max_depth: u32, nodes: u64) -> SearchInfo {
        let mut config = limits(nodes);
        config.max_depth = max_depth.min(config.max_depth);
        new_searcher().search_root_move_with_history(
            &mut self.board.clone(),
            config,
            mv,
            &self.history,
        )
    }

    /// Value of `other` minus that of `mv` at the depth both reach.
    fn gap(&self, mv: Move, other: Move, nodes: u64) -> Option<i32> {
        let found = [other, mv].map(|m| (m, self.alone(m, u32::MAX, nodes)));
        let depth = found[0].1.depth.min(found[1].1.depth);
        let [other, own] = found.map(|(m, info)| {
            if info.depth == depth {
                cp(&info)
            } else {
                cp(&self.alone(m, depth, nodes))
            }
        });
        Some(other? - own?)
    }

    /// Value of `mv` after the best of the opponent's replies.
    fn after_replies(&self, mv: Move) -> Option<i32> {
        let mut moves = self.moves.to_vec();
        moves.push(move_to_usi(mv));
        let (mut board, history) = position(&moves);
        let mut config = limits(REPLY_NODES);
        config.multi_pv = REPLIES;
        let (_, lines) =
            new_searcher().search_multi_pv_with_history_trace(&mut board, config, &history);
        let best = lines.last()?.candidates.iter().map(|c| c.score).max()?;
        (best.abs() < MATE_SCORE - 1000).then_some(-best)
    }
}

/// The model's favourite move.
fn favourite(model: &Model, board: &Board, moves: &[String]) -> Option<Move> {
    let last = moves.last().map(String::as_str);
    let features = Features::new(&board_to_sfen(board), last, moves.len() as u32)?;
    let legal = generate_legal_moves(&mut board.clone());
    let parsed: Option<Vec<_>> = legal
        .iter()
        .map(|&m| features.parse(&move_to_usi(m)))
        .collect();
    let ranks = order(model, &features, &parsed?).ok()?;
    Some(legal[ranks[0]])
}

fn review_one(book: &Book, model: &Model, moves: &[String], used: bool) -> Review {
    let (board, history) = position(moves);
    let root = Root {
        moves,
        board: board.clone(),
        history: history.clone(),
    };
    let sfen = board_to_sfen(&board);
    let actions: Vec<_> = book
        .actions(&sfen)
        .iter()
        .filter(|a| !used || a.confidence >= MIN_CONFIDENCE)
        .collect();
    let read = |usi: &str| move_from_usi(usi, &board).expect("a legal book move");
    let mut proposals: Vec<(Move, String)> = Vec::new();
    let found =
        new_searcher().search_with_history(&mut board.clone(), limits(PROPOSE_NODES), &history);
    proposals.extend(found.best_move.map(|m| (m, "search".to_string())));
    proposals.extend(favourite(model, &board, moves).map(|m| (m, "model".to_string())));
    proposals.extend(
        actions
            .iter()
            .map(|a| (read(&a.action), "book".to_string())),
    );
    let mut challenges = Vec::new();
    for action in &actions {
        let own = read(&action.action);
        let mut others: Vec<Move> = Vec::new();
        for (m, _) in &proposals {
            if *m != own && !others.contains(m) {
                others.push(*m);
            }
        }
        let gaps = others
            .iter()
            .map(|&m| (root.gap(own, m, FIRST_NODES), m))
            .filter(|(gap, _)| gap.is_some())
            .max_by_key(|&(gap, m)| (gap, std::cmp::Reverse(move_to_usi(m))));
        let mut challenge = Challenge {
            book_move: action.action.clone(),
            count: action.count,
            ..Challenge::default()
        };
        if let Some((first, other)) = gaps {
            let by = proposals.iter().filter(|(m, _)| *m == other);
            challenge.alternative = Some(move_to_usi(other));
            challenge.proposed_by = by.map(|(_, name)| name.clone()).collect();
            challenge.first = first;
            if used && first >= Some(MARGIN_CP) {
                challenge.deeper = root.gap(own, other, DEEPER_NODES);
                if challenge.deeper >= Some(MARGIN_CP) {
                    challenge.replies = root
                        .after_replies(other)
                        .zip(root.after_replies(own))
                        .map(|(other, own)| other - own);
                }
            }
        } else if !others.is_empty() {
            // Every search ended in a mate score or before its first iteration.
            challenge.alternative = Some(move_to_usi(others[0]));
        }
        let refuted = challenge.verdict(MARGIN_CP) == Verdict::Refuted;
        challenges.push(challenge);
        // The engine takes the first move that is left.
        if !refuted {
            break;
        }
    }
    Review {
        schema: REVIEW_SCHEMA.into(),
        key: position_key(&sfen).into(),
        moves_usi: moves.join(" "),
        used,
        challenges,
    }
}

fn review(args: &[String]) {
    let jobs = option(args, "--jobs", 1) as usize;
    let rare = option(args, "--rare", 100) as usize;
    load_weights(&args[0]);
    let model = Model::from_bytes(&std::fs::read(&args[1]).expect("read model")).expect("a model");
    let book = load_book(&args[2]).expect("a book to review");
    let mut seen = yardstick_keys();
    let mut targets: Vec<(Vec<String>, bool)> = Vec::new();
    for game in results(&directories(&args[4..])) {
        let (mut board, _) = position(&[]);
        for ply in 0..game.moves.len().min(BOOK_PLIES) {
            let sfen = board_to_sfen(&board);
            if !book.actions(&sfen).is_empty() && seen.insert(position_key(&sfen).to_string()) {
                let (_, history) = position(&game.moves[..ply]);
                let used = book_move(&book, &board, &history).is_some();
                targets.push((game.moves[..ply].to_vec(), used));
            }
            board.do_move(move_from_usi(&game.moves[ply], &board).expect("legal game"));
        }
    }
    let (used, mut unused): (Vec<_>, Vec<_>) = targets.into_iter().partition(|t| t.1);
    println!(
        "{} positions used, {} with too few games",
        used.len(),
        unused.len()
    );
    // Spread over the whole list, which follows the games.
    let step = (unused.len() / rare.max(1)).max(1);
    unused = unused.into_iter().step_by(step).take(rare).collect();
    let targets: Vec<_> = used.into_iter().chain(unused).collect();
    let lines = parallel(targets.len(), jobs, |i| {
        let (moves, used) = &targets[i];
        serde_json::to_string(&review_one(&book, &model, moves, *used)).unwrap()
    });
    std::fs::write(&args[3], lines.join("\n") + "\n").expect("write reviews");
    println!("{} reviewed", lines.len());
}

fn read_reviews(path: &str) -> Vec<Review> {
    let text = std::fs::read_to_string(path).expect("read reviews");
    text.lines()
        .map(|line| {
            let review: Review = serde_json::from_str(line).expect("a review");
            assert_eq!(review.schema, REVIEW_SCHEMA);
            review
        })
        .collect()
}

fn run_prune(args: &[String]) {
    let margin = option(args, "--margin", MARGIN_CP as u64) as i32;
    let text = std::fs::read_to_string(&args[0]).expect("read book");
    let reviews = read_reviews(&args[1]);
    let mut removed: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut verdicts: BTreeMap<(bool, Verdict), usize> = BTreeMap::new();
    for review in &reviews {
        for challenge in &review.challenges {
            *verdicts
                .entry((review.used, challenge.verdict(margin)))
                .or_default() += 1;
        }
        let moves: Vec<String> = review.removed(margin).map(str::to_string).collect();
        if review.used && !moves.is_empty() {
            removed.insert(review.key.clone(), moves);
        }
    }
    let (new, count) = prune(&text, &removed).expect("prune");
    sekirei_book::load(new.as_bytes()).expect("the candidate loads");
    assert!(!Path::new(&args[2]).exists(), "{} exists", args[2]);
    std::fs::write(&args[2], new).expect("write the candidate");
    println!(
        "{verdicts:?}\n{count} moves left out at {} positions",
        removed.len()
    );
}

/// Ask the engine for its book moves at the reviewed positions.
fn check(args: &[String]) {
    let book = load_book(&args[1]).expect("a book");
    let reviews = read_reviews(&args[2]);
    assert!(!Path::new(&args[3]).exists(), "{} exists", args[3]);
    let mut child = Command::new(&args[0])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("start the engine");
    let mut input = child.stdin.take().unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut wait = |token: &str| {
        let mut lines = output.by_ref().map(|line| line.expect("engine output"));
        assert!(lines.any(|line| line.starts_with(token)), "no {token}");
    };
    writeln!(
        input,
        "usi\nsetoption name EvalFile value none\nsetoption name Threads value 1\n\
setoption name UseBook value true\nsetoption name BookFile value {}\n\
setoption name BookExperimentId value phase4\nsetoption name BookDecisionLog value {}\nisready",
        args[1], args[3]
    )
    .unwrap();
    wait("readyok");
    for review in &reviews {
        let position = format!("position startpos moves {}", review.moves_usi);
        writeln!(input, "usinewgame\n{position}\ngo nodes 1").unwrap();
        wait("bestmove");
    }
    writeln!(input, "quit").unwrap();
    child.wait().expect("engine exit");
    let log = std::fs::read_to_string(&args[3]).expect("read the log");
    let mut hits = 0;
    assert_eq!(log.lines().count(), reviews.len());
    for (line, review) in log.lines().zip(&reviews) {
        let engine = parse_decision(line, true).expect("a decision").selected;
        let moves: Vec<_> = review
            .moves_usi
            .split_whitespace()
            .map(str::to_string)
            .collect();
        let (board, history) = position(&moves);
        let own = book_move(&book, &board, &history).map(move_to_usi);
        assert_eq!(engine, own, "at {}", review.key);
        hits += usize::from(engine.is_some());
    }
    println!("{} positions agree, {hits} with a book move", reviews.len());
}

/// Early positions of independent games, each once, not in the official sets.
fn starts(dir: &str) -> Vec<Vec<String>> {
    let mut seen = yardstick_keys();
    let mut kept = Vec::new();
    for (i, game) in read_games(&Path::new(dir).join("games.tsv"))
        .iter()
        .enumerate()
    {
        let moves = &game.moves[..(2 + i % 7).min(game.moves.len())];
        let (board, _) = position(moves);
        if seen.insert(position_key(&board_to_sfen(&board)).to_string()) {
            kept.push(moves.to_vec());
        }
    }
    kept
}

/// One game: result for Black, last ply, book moves of each side, all moves.
fn game(
    start: &[String],
    books: [Option<&Book>; 2],
    nodes: u64,
) -> (i32, usize, [usize; 2], Vec<String>) {
    let searchers = [new_searcher(), new_searcher()];
    let mut hits = [0; 2];
    let mut line = Vec::new();
    let (black, plies, _) = arena::play(start, |turn: &Turn| {
        let side = turn.side as usize;
        let book = books[side].filter(|_| turn.ply < BOOK_PLIES);
        if let Some(mv) = book.and_then(|b| book_move(b, turn.board, turn.history)) {
            hits[side] += 1;
            line.push(move_to_usi(mv));
            return (Some(mv), None);
        }
        searchers[side].new_search();
        let mut board = turn.board.clone();
        let info = searchers[side].search_with_history(&mut board, limits(nodes), turn.history);
        line.extend(info.best_move.map(move_to_usi));
        (info.best_move, Some(info.score))
    });
    (black, plies, hits, line)
}

fn local(args: &[String]) {
    let jobs = option(args, "--jobs", 1) as usize;
    load_weights(&args[0]);
    let [old, new] = [&args[1], &args[2]].map(|path| load_book(path).expect("a book"));
    let changed: Vec<Vec<String>> = read_reviews(&args[3])
        .iter()
        .filter(|r| r.used && r.removed(MARGIN_CP).next().is_some())
        .map(|r| r.moves_usi.split_whitespace().map(Into::into).collect())
        .collect();
    let limits: Vec<u64> = (8..16).map(|n| n * 1_000).collect();
    let lines = parallel(changed.len() * limits.len(), jobs, |i| {
        let start = &changed[i / limits.len()];
        let nodes = limits[i % limits.len()];
        let mover = start.len() % 2;
        let mut books = [Some(&old), Some(&old)];
        let before = game(start, books, nodes).0;
        books[mover] = Some(&new);
        let after = game(start, books, nodes).0;
        let own = if mover == 0 { 1 } else { -1 };
        let id = i / limits.len();
        format!("{id}\t{nodes}\t{}\t{}\n", own * after, own * before)
    });
    std::fs::write(&args[4], lines.concat()).expect("write");
    println!("{} positions", changed.len());
}

fn run_match(args: &[String]) {
    let nodes = option(args, "--nodes", 10_000);
    load_weights(&args[0]);
    let starts = starts(&args[3]);
    let books = [&args[1], &args[2]];
    let mut run = arena::run(args, &args[4], starts.len(), |id| {
        let [one, two] = books.map(|path| load_book(path));
        let (one, two) = (one.as_ref(), two.as_ref());
        let a = game(&starts[id], [one, two], nodes);
        let b = game(&starts[id], [two, one], nodes);
        format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}",
            a.0,
            -b.0,
            a.1,
            b.1,
            a.2[0] + b.2[1],
            a.2[1] + b.2[0],
            u8::from(a.3 == b.3)
        )
    });
    let inputs = serde_json::json!({
        "weights_sha256": sha256(&args[0]),
        "book1_sha256": sha256(&args[1]),
        "book2_sha256": sha256(&args[2]),
        "nodes": nodes,
    });
    let fields = inputs.as_object().unwrap().clone();
    run.as_object_mut().unwrap().extend(fields);
    println!("{}", serde_json::to_string_pretty(&manifest(run)).unwrap());
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rest = args.get(1..).unwrap_or_default();
    match (args.first().map(String::as_str), rest.len()) {
        (Some("build"), 2..) => build(rest),
        (Some("review"), 5..) => review(rest),
        (Some("prune"), 3..) => run_prune(rest),
        (Some("check"), 4..) => check(rest),
        (Some("match"), 5..) => run_match(rest),
        (Some("local"), 5..) => local(rest),
        _ => panic!("{USAGE}"),
    }
}
