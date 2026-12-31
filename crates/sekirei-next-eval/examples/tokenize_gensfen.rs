//! Turn a train/validation split of `gensfen` lines into teacher records.
//!
//! ```text
//! tokenize_gensfen TRAIN.txt VALIDATION.txt OUT_DIR
//! ```
//!
//! Writes `train.bin`, `validation.bin` (see `dataset`) and `report.json` with
//! every count, the reasons for dropped lines and the game IDs. The two inputs
//! come from `scripts/split_gensfen_by_game.py`; a game in both is an error.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::process::ExitCode;

use sekirei_core::board::Board;
use sekirei_core::movegen::is_in_check;
use sekirei_core::sfen::move_from_usi;
use sekirei_next_eval::dataset::{MAGIC, Record, SHARED, move_code, position_key};
use sekirei_next_eval::tokenizer::{HAND_KINDS, Position, Tokens};
use sekirei_types::color::Color;
use sekirei_types::piece::PieceKind;
use sekirei_types::square::Square;
use serde_json::{Value, json};

/// Scores from here on end a `gensfen` game and are not ordinary evaluations.
const DECISIVE: i32 = 3000;

fn position(board: &Board) -> Position {
    Position {
        side: board.side_to_move,
        board: std::array::from_fn(|i| board.piece_at(Square::from_index(i as u8))),
        hands: [Color::Black, Color::White].map(|c| HAND_KINDS.map(|kind| board.hand(c).get(kind))),
    }
}

/// The record of one line without its game number, and the game ID; or the
/// reason for leaving the line out.
pub fn convert(line: &str) -> Result<(Record, &str), &'static str> {
    let columns: Vec<&str> = line.split('\t').collect();
    let [sfen, score, result, ply, best, game] = columns[..] else {
        return Err("columns");
    };
    let board = Board::from_sfen(sfen).map_err(|_| "sfen")?;
    if board.king_square(Color::Black).is_none() || board.king_square(Color::White).is_none() {
        return Err("no king");
    }
    let score: i32 = score.parse().map_err(|_| "score")?;
    if score.abs() >= DECISIVE {
        return Err("decisive score");
    }
    let result = match result {
        "1" => 1,
        "0" => 0,
        "-1" => -1,
        _ => return Err("result"),
    };
    let ply = ply.parse().map_err(|_| "ply")?;
    let side = board.side_to_move;
    if is_in_check(&board, side) {
        return Err("in check");
    }
    // Also refuses illegal moves.
    let best = move_from_usi(best, &board).map_err(|_| "move")?;
    let record = Record {
        tokens: Tokens::encode(&position(&board)).map_err(|_| "hand")?,
        side,
        result,
        flags: 0,
        score: score as i16,
        ply,
        best: move_code(best, side),
        game: 0,
    };
    Ok((record, game))
}

/// The records of one side of the split.
struct Arm {
    records: Vec<Record>,
    games: Vec<String>,
    lines: usize,
    dropped: BTreeMap<&'static str, usize>,
}

fn read(text: &str) -> Arm {
    let mut arm = Arm {
        records: vec![],
        games: vec![],
        lines: 0,
        dropped: BTreeMap::new(),
    };
    let mut numbers = HashMap::new();
    for line in text.lines() {
        arm.lines += 1;
        match convert(line) {
            Ok((mut record, game)) => {
                record.game = *numbers.entry(game.to_owned()).or_insert_with(|| {
                    arm.games.push(game.to_owned());
                    arm.games.len() as u32 - 1
                });
                arm.records.push(record);
            }
            Err(reason) => *arm.dropped.entry(reason).or_default() += 1,
        }
    }
    arm
}

/// Counts by a label, so that rare kinds of positions stay visible.
fn count<K: Ord + ToString>(records: &[Record], label: impl Fn(&Record) -> K) -> Value {
    let mut counts = BTreeMap::new();
    for record in records {
        *counts.entry(label(record)).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .map(|(k, n): (K, usize)| (k.to_string(), json!(n)))
        .collect::<serde_json::Map<_, _>>()
        .into()
}

/// Whether a king stands in the three farthest ranks, seen by its owner.
fn entering_king(record: &Record) -> bool {
    let p = record.tokens.decode(Color::Black);
    (0..81).any(|i| {
        let rank = Square::from_index(i).rank();
        p.board[usize::from(i)].is_some_and(|x| {
            x.kind == PieceKind::Ou
                && match x.color {
                    Color::Black => rank <= 3,
                    Color::White => rank >= 7,
                }
        })
    })
}

fn summary(arm: &Arm) -> Value {
    let records = &arm.records;
    let keys: HashSet<u64> = records.iter().map(|r| position_key(&r.tokens)).collect();
    json!({
        "lines": arm.lines,
        "records": records.len(),
        "dropped": arm.dropped,
        "distinct_positions": keys.len(),
        "shared_with_training": records.iter().filter(|r| r.flags == SHARED).count(),
        "by_side": count(records, |r| r.side.index()),
        "by_result": count(records, |r| r.result),
        "by_ply_40": count(records, |r| r.ply / 40 * 40),
        "by_hand_pieces_5": count(records, |r| {
            r.tokens.as_array()[81..].iter().map(|&n| usize::from(n)).sum::<usize>() / 5 * 5
        }),
        "entering_king": records.iter().filter(|r| entering_king(r)).count(),
        "game_ids": arm.games,
    })
}

/// `train.bin`, `validation.bin` and the report.
pub fn tokenize(train: &str, validation: &str) -> Result<(Vec<u8>, Vec<u8>, Value), String> {
    let (train, mut validation) = (read(train), read(validation));
    let games: HashSet<&String> = train.games.iter().collect();
    if let Some(game) = validation.games.iter().find(|g| games.contains(g)) {
        return Err(format!("game {game} is in both parts"));
    }
    let keys: HashSet<u64> = train
        .records
        .iter()
        .map(|r| position_key(&r.tokens))
        .collect();
    for record in &mut validation.records {
        if keys.contains(&position_key(&record.tokens)) {
            record.flags = SHARED;
        }
    }
    let bytes = |arm: &Arm| {
        let mut out = MAGIC.to_vec();
        arm.records
            .iter()
            .for_each(|r| out.extend_from_slice(&r.to_bytes()));
        out
    };
    let report = json!({
        "schema": sekirei_next_eval::tokenizer::SCHEMA,
        "record_version": 1,
        "score": "gensfen root search score, side to move, centipawns",
        "result": "game result, side to move",
        "best": "gensfen root search best move",
        "train": summary(&train),
        "validation": summary(&validation),
    });
    Ok((bytes(&train), bytes(&validation), report))
}

fn run(args: &[String]) -> Result<(), String> {
    let [train, validation, out] = args else {
        return Err("usage: tokenize_gensfen TRAIN.txt VALIDATION.txt OUT_DIR".into());
    };
    let text = |p: &String| std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"));
    let (train, validation, mut report) = tokenize(&text(train)?, &text(validation)?)?;
    let out = Path::new(out);
    let write = |name: &str, bytes: &[u8]| {
        std::fs::write(out.join(name), bytes).map_err(|e| format!("{name}: {e}"))
    };
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    write("train.bin", &train)?;
    write("validation.bin", &validation)?;
    write("report.json", format!("{report:#}\n").as_bytes())?;
    for part in ["train", "validation"] {
        report[part]
            .as_object_mut()
            .and_then(|o| o.remove("game_ids"));
    }
    println!("{report:#}");
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(reason) => {
            eprintln!("{reason}");
            ExitCode::FAILURE
        }
    }
}
