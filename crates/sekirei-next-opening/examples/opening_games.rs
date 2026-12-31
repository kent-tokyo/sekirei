//! Self-play from the initial position, a development book from most of the
//! games, and the engine's book decision at every position of the others.
//!
//! See crates/sekirei-next-opening/README.md.

#![forbid(unsafe_code)]

mod support;

use std::collections::HashSet;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use sekirei_book::{BuildConfig, Builder, Outcome};
use sekirei_core::board::Board;
use sekirei_core::color::Color;
use sekirei_core::movegen::{generate_legal_moves, is_in_check};
use sekirei_core::mv::Move;
use sekirei_core::piece::PieceKind;
use sekirei_core::search::{MATE_SCORE, SearchConfig, Searcher};
use sekirei_core::sfen::{
    PositionHistory, RepetitionOutcome, board_to_sfen, move_from_usi, move_to_usi,
};
use sekirei_core::tt::Tt;
use support::{command, load_weights, manifest, option, parallel, position, sha256};

const USAGE: &str = "usage: opening_games WEIGHTS.bin SEKIREI_BIN OUT_DIR [--games 600] \
[--held-out 100] [--seed 1] [--jobs 1] [--ranging 0] [--book BOOK.jsonl] [--plies 256]\n\
--ranging: chance in percent that a side is made to swing its rook.\n\
--book: replay every game against this book instead of building one.\n\
--plies: stop every game here, for start positions.";
/// Until this ply, a close second-best move is sometimes played.
const VARIED_PLIES: usize = 24;
const VARIED_NODES: u64 = 8_000;
const PLAIN_NODES: u64 = 2_000;
/// Chance in percent of the best move at a varied ply.
const BEST_PERCENT: u64 = 75;
/// How far below the best move an alternative may be.
const MARGIN_CP: i32 = 50;
const MAX_PLIES: usize = 256;
/// A forced ranging rook must swing before this ply, and not cost more.
const SWING_PLIES: usize = 20;
const SWING_FLOOR_CP: i32 = -300;
/// A side this far ahead is taken to have won.
const WIN_CP: i32 = 2_000;
/// Positions of a held-out game shown to the book.
const REPLAY_PLIES: usize = 40;
const BOOK_PLIES: usize = 30;

struct Game {
    id: String,
    split: String,
    /// `1`, `0.5` or `0` for Black.
    result: String,
    moves: Vec<String>,
}

/// SplitMix64.
fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn for_black(side: Color, side_wins: bool) -> &'static str {
    if (side == Color::Black) == side_wins {
        "1"
    } else {
        "0"
    }
}

/// The rook of `side` moving along its back rank to `file`, counted from the
/// right as that side sees the board, if that is legal and not too costly.
fn swing(board: &Board, history: &PositionHistory, file: u8) -> Option<Move> {
    let usi = match board.side_to_move {
        Color::Black => format!("2h{file}h"),
        Color::White => format!("8b{}b", 10 - file),
    };
    let mv = move_from_usi(&usi, board).ok()?;
    if mv.piece_kind != PieceKind::Hisha || !generate_legal_moves(&mut board.clone()).contains(&mv)
    {
        return None;
    }
    let config = SearchConfig {
        max_depth: 32,
        node_limit: Some(VARIED_NODES),
        ..SearchConfig::default()
    };
    let info = Searcher::new(Tt::new(16)).search_root_move_with_history(
        &mut board.clone(),
        config,
        mv,
        history,
    );
    (info.score >= SWING_FLOOR_CP).then_some(mv)
}

fn play(id: usize, seed: u64, ranging: u64, plies: usize) -> Game {
    let mut rng = seed.wrapping_mul(0x1_0000_0001).wrapping_add(id as u64);
    // The file each side still has to swing its rook to.
    let mut targets = [Color::Black, Color::White].map(|_| {
        (ranging > 0 && random(&mut rng) % 100 < ranging).then(|| 5 + (random(&mut rng) % 4) as u8)
    });
    let searcher = Searcher::new(Tt::new(16));
    let (mut board, mut history) = position(&[]);
    let mut moves = Vec::new();
    let mut result = "0.5";
    while moves.len() < plies {
        let side = board.side_to_move;
        match history.outcome_at_current_position() {
            Some(RepetitionOutcome::Draw) => break,
            Some(RepetitionOutcome::PerpetualCheck(loser)) => {
                result = for_black(loser, false);
                break;
            }
            None => {}
        }
        searcher.new_search();
        let varied = moves.len() < VARIED_PLIES;
        let config = SearchConfig {
            max_depth: 32,
            node_limit: Some(if varied { VARIED_NODES } else { PLAIN_NODES }),
            multi_pv: if varied { 4 } else { 1 },
            ..SearchConfig::default()
        };
        let (info, lines) =
            searcher.search_multi_pv_with_history_trace(&mut board.clone(), config, &history);
        let Some(mut best) = info.best_move else {
            result = for_black(side, false);
            break;
        };
        if info.score.abs() >= WIN_CP.min(MATE_SCORE - 1000) {
            result = for_black(side, info.score > 0);
            break;
        }
        if varied && let Some(line) = lines.last() {
            let close: Vec<_> = line
                .candidates
                .iter()
                .filter(|c| c.root_move != best && info.score - c.score <= MARGIN_CP)
                .collect();
            if !close.is_empty() && random(&mut rng) % 100 >= BEST_PERCENT {
                best = close[(random(&mut rng) % close.len() as u64) as usize].root_move;
            }
        }
        let target = &mut targets[side as usize];
        if let Some(file) = target.filter(|_| moves.len() < SWING_PLIES)
            && let Some(mv) = swing(&board, &history, file)
        {
            best = mv;
            *target = None;
        }
        board.do_move(best);
        let check = is_in_check(&board, board.side_to_move);
        history.push_after_move(board.hash(), side, check);
        moves.push(move_to_usi(best));
    }
    Game {
        id: format!("g{id:04}"),
        split: String::new(),
        result: result.into(),
        moves,
    }
}

fn build_book(games: &[Game], out: &Path) -> usize {
    let mut builder = Builder::default();
    for game in games.iter().filter(|g| g.split == "book") {
        let (mut board, _) = position(&[]);
        for usi in game.moves.iter().take(BOOK_PLIES) {
            let outcome = match (game.result.as_str(), board.side_to_move) {
                ("0.5", _) => Outcome::Draw,
                ("1", Color::Black) | ("0", Color::White) => Outcome::Success,
                _ => Outcome::Failure,
            };
            builder.add(&board_to_sfen(&board), usi, outcome, None);
            let mv = move_from_usi(usi, &board).expect("legal game");
            board.do_move(mv);
        }
    }
    let config = BuildConfig {
        min_count: 2,
        max_actions_per_state: 6,
        smoothing_alpha: 5.0,
    };
    let book = builder.finish(&config);
    let file = std::fs::File::create(out).expect("create book");
    sekirei_book::save(&book, &config, std::io::BufWriter::new(file)).expect("write book");
    book.len()
}

/// Ask the engine itself, so that the book rules are not copied here.
fn decide(engine: &str, book: &Path, log: &Path, games: &[Game]) {
    let mut child = Command::new(engine)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("start the engine");
    let mut input = child.stdin.take().unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut wait = |token: &str| {
        output
            .by_ref()
            .map(|line| line.expect("engine output"))
            .find(|line| line.starts_with(token))
            .unwrap_or_else(|| panic!("the engine ended before {token}"))
    };
    writeln!(
        input,
        "usi\nsetoption name EvalFile value none\nsetoption name Threads value 1\n\
setoption name UseBook value true\nsetoption name BookFile value {}\n\
setoption name BookExperimentId value phase0\nsetoption name BookDecisionLog value {}\nisready",
        book.display(),
        log.display()
    )
    .unwrap();
    wait("readyok");
    for game in games.iter().filter(|g| g.split == "held_out") {
        writeln!(input, "usinewgame").unwrap();
        for ply in 0..=game.moves.len().min(REPLAY_PLIES) {
            writeln!(
                input,
                "position startpos moves {}\ngo nodes 1",
                game.moves[..ply].join(" ")
            )
            .unwrap();
            wait("bestmove");
        }
    }
    writeln!(input, "quit").unwrap();
    child.wait().expect("engine exit");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(args.len() >= 3, "{USAGE}");
    let count = option(&args, "--games", 600) as usize;
    let held_out = option(&args, "--held-out", 100) as usize;
    let seed = option(&args, "--seed", 1);
    let jobs = option(&args, "--jobs", 1) as usize;
    let out = Path::new(&args[2]);
    std::fs::create_dir_all(out).expect("create OUT_DIR");
    let ranging = option(&args, "--ranging", 0);
    let plies = option(&args, "--plies", MAX_PLIES as u64) as usize;
    let given_book = args.iter().position(|a| a == "--book").map(|i| {
        let path = args.get(i + 1).expect("--book needs a file");
        std::path::absolute(path).unwrap()
    });
    let for_book = if given_book.is_some() {
        0
    } else {
        count - held_out
    };
    let started = Instant::now();
    load_weights(&args[0]);

    let mut games = parallel(count, jobs, |i| play(i, seed, ranging, plies));
    let mut seen = HashSet::new();
    let mut repeated = 0;
    for (i, game) in games.iter_mut().enumerate() {
        // Games that repeat an earlier one are no independent test.
        game.split = if i < for_book {
            seen.insert(game.moves.clone());
            "book"
        } else if seen.insert(game.moves.clone()) {
            "held_out"
        } else {
            repeated += 1;
            "repeated"
        }
        .into();
    }
    let lines: String = games
        .iter()
        .map(|g| {
            format!(
                "{}\t{}\t{}\t{}\n",
                g.id,
                g.split,
                g.result,
                g.moves.join(" ")
            )
        })
        .collect();
    std::fs::write(out.join("games.tsv"), lines).expect("write games");
    let (book, positions) = match given_book {
        Some(book) => (book, None),
        None => {
            let book = std::path::absolute(out.join("book.jsonl")).unwrap();
            let positions = build_book(&games, &book);
            (book, Some(positions))
        }
    };
    let log = std::path::absolute(out.join("decisions.jsonl")).unwrap();
    assert!(!log.exists(), "{} already exists", log.display());
    decide(&args[1], &book, &log, &games);

    let results = ["1", "0", "0.5"].map(|r| games.iter().filter(|g| g.result == r).count());
    let run = manifest(serde_json::json!({
        "weights_sha256": sha256(&args[0]),
        "engine_sha256": sha256(&args[1]),
        "engine_version": command("git", &["describe", "--tags", "--always"]),
        "games": count,
        "held_out": count - for_book,
        "ranging_percent": ranging,
        "swing_plies": SWING_PLIES,
        "swing_floor_cp": SWING_FLOOR_CP,
        "held_out_repeated": repeated,
        "black_wins_white_wins_draws": results,
        "seed": seed,
        "max_plies": plies,
        "jobs": jobs,
        "varied_plies": VARIED_PLIES,
        "varied_nodes": VARIED_NODES,
        "plain_nodes": PLAIN_NODES,
        "best_percent": BEST_PERCENT,
        "margin_cp": MARGIN_CP,
        "book_positions": positions,
        "book_plies": BOOK_PLIES,
        "book_sha256": sha256(&book.display().to_string()),
        "seconds": started.elapsed().as_secs(),
    }));
    let text = serde_json::to_string_pretty(&run).unwrap();
    std::fs::write(out.join("manifest.json"), &text).expect("write manifest");
    println!("{text}");
}
