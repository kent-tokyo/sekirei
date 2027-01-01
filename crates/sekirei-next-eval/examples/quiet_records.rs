//! Turn the samples of `quiet_study` into tokens and move numbers.
//!
//! ```text
//! quiet_records SAMPLES.jsonl > OUT.jsonl
//! ```
//!
//! Each output line keeps the input's fields and adds `tokens` (95 numbers),
//! `numbers` (one for each move of `quiets`) and `best_number`; see `policy`.

#![forbid(unsafe_code)]

use std::io::{BufWriter, Write as _};
use std::process::ExitCode;

use sekirei_core::board::Board;
use sekirei_core::sfen::move_from_usi;
use sekirei_next_eval::dataset::move_code;
use sekirei_next_eval::policy::move_number;
use sekirei_next_eval::tokenizer::{HAND_KINDS, Position, Tokens};
use sekirei_types::color::Color;
use sekirei_types::square::Square;
use serde_json::{Value, json};

/// The output of one line, or why it cannot be made.
pub fn convert(line: &str) -> Result<Value, String> {
    let mut value: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let sfen = value["sfen"].as_str().ok_or("no sfen")?;
    let board = Board::from_sfen(sfen)?;
    let side = board.side_to_move;
    let tokens = Tokens::encode(&Position {
        side,
        board: std::array::from_fn(|i| board.piece_at(Square::from_index(i as u8))),
        hands: [Color::Black, Color::White].map(|c| HAND_KINDS.map(|k| board.hand(c).get(k))),
    })
    .map_err(|e| e.to_string())?;
    let number = |usi: &Value| -> Result<u16, String> {
        let m = move_from_usi(usi.as_str().ok_or("not a move")?, &board)?;
        move_number(move_code(m, side)).ok_or_else(|| format!("{usi} has no number"))
    };
    let quiets = value["quiets"].as_array().ok_or("no quiets")?;
    let numbers = quiets.iter().map(number).collect::<Result<Vec<_>, _>>()?;
    let best = match &value["best"] {
        Value::Null => None,
        usi => Some(number(usi)?),
    };
    value["tokens"] = json!(tokens.as_array().as_slice());
    value["numbers"] = json!(numbers);
    value["best_number"] = json!(best);
    Ok(value)
}

fn run(args: &[String]) -> Result<(), String> {
    let [input] = args else {
        return Err("usage: quiet_records SAMPLES.jsonl > OUT.jsonl".into());
    };
    let text = std::fs::read_to_string(input).map_err(|e| format!("{input}: {e}"))?;
    let mut out = BufWriter::new(std::io::stdout().lock());
    for (i, line) in text.lines().enumerate() {
        let value = convert(line).map_err(|e| format!("line {}: {e}", i + 1))?;
        writeln!(out, "{value}").map_err(|e| e.to_string())?;
    }
    out.flush().map_err(|e| e.to_string())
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
