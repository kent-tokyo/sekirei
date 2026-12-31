//! List the legal moves of teacher records, for a move predictor.
//!
//! ```text
//! list_legal_moves RECORDS.bin OUT.bin
//! ```
//!
//! Writes 190 bytes per record in the same order: the number of the searched
//! best move (`u16`, see `policy`), the number of legal moves (`u8`, 255 if
//! more), then a bit for each move number, lowest bit first.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::process::ExitCode;

use sekirei_core::board::Board;
use sekirei_core::movegen::generate_legal_moves;
use sekirei_next_eval::dataset::{MAGIC, RECORD_BYTES, Record, move_code};
use sekirei_next_eval::policy::{MOVES, move_number};
use sekirei_next_eval::tokenizer::{HAND_KINDS, Position};
use sekirei_types::color::Color;
use sekirei_types::piece::{Piece, PieceKind};
use sekirei_types::square::Square;

const BITS: usize = MOVES.div_ceil(8);
const ROW: usize = 3 + BITS;

fn letter(piece: Piece) -> String {
    let text = match piece.kind {
        PieceKind::Fu => "P",
        PieceKind::Kyou => "L",
        PieceKind::Kei => "N",
        PieceKind::Gin => "S",
        PieceKind::Kin => "G",
        PieceKind::Kaku => "B",
        PieceKind::Hisha => "R",
        PieceKind::Ou => "K",
        PieceKind::Tokin => "+P",
        PieceKind::Narikyo => "+L",
        PieceKind::Narikei => "+N",
        PieceKind::Narigin => "+S",
        PieceKind::Uma => "+B",
        PieceKind::Ryu => "+R",
    };
    match piece.color {
        Color::Black => text.to_owned(),
        Color::White => text.to_lowercase(),
    }
}

/// The SFEN of a decoded position, with move number 1.
pub fn sfen(position: &Position) -> String {
    let mut out = String::new();
    for rank in 1..=9 {
        let mut empty = 0;
        for file in (1..=9).rev() {
            let square = Square::from_shogi(file, rank);
            match position.board[usize::from(square.index())] {
                None => empty += 1,
                Some(piece) => {
                    if empty > 0 {
                        write!(out, "{empty}").unwrap();
                        empty = 0;
                    }
                    out += &letter(piece);
                }
            }
        }
        if empty > 0 {
            write!(out, "{empty}").unwrap();
        }
        if rank < 9 {
            out.push('/');
        }
    }
    out += if position.side == Color::Black {
        " b "
    } else {
        " w "
    };
    let start = out.len();
    for color in [Color::Black, Color::White] {
        for (i, &kind) in HAND_KINDS.iter().enumerate().rev() {
            match position.hands[color.index()][i] {
                0 => {}
                1 => out += &letter(Piece::new(color, kind)),
                n => write!(out, "{n}{}", letter(Piece::new(color, kind))).unwrap(),
            }
        }
    }
    if out.len() == start {
        out.push('-');
    }
    out + " 1"
}

/// The output row of one record.
pub fn row(record: &Record) -> Result<[u8; ROW], String> {
    let mut board = Board::from_sfen(&sfen(&record.tokens.decode(record.side)))?;
    let mut out = [0; ROW];
    let moves = generate_legal_moves(&mut board);
    for &m in &moves {
        let number = usize::from(move_number(move_code(m, record.side)).ok_or("unnumbered move")?);
        let bit = 1 << (number % 8);
        if out[3 + number / 8] & bit != 0 {
            return Err("two moves with one number".into());
        }
        out[3 + number / 8] |= bit;
    }
    let best = move_number(record.best).ok_or("best move has no number")?;
    if out[3 + usize::from(best) / 8] & (1 << (best % 8)) == 0 {
        return Err("best move is not legal".into());
    }
    out[..2].copy_from_slice(&best.to_le_bytes());
    // Up to 593 legal moves exist, but only the bits are exact beyond 255.
    out[2] = u8::try_from(moves.len()).unwrap_or(u8::MAX);
    Ok(out)
}

fn run(args: &[String]) -> Result<(), String> {
    let [input, output] = args else {
        return Err("usage: list_legal_moves RECORDS.bin OUT.bin".into());
    };
    let bytes = std::fs::read(input).map_err(|e| format!("{input}: {e}"))?;
    let records = bytes.strip_prefix(MAGIC).ok_or("not a record file")?;
    let (records, rest) = records.as_chunks::<RECORD_BYTES>();
    if !rest.is_empty() {
        return Err("truncated record".into());
    }
    let mut out = Vec::with_capacity(records.len() * ROW);
    for (i, bytes) in records.iter().enumerate() {
        let record = Record::from_bytes(bytes).map_err(|e| format!("record {i}: {e}"))?;
        out.extend(row(&record).map_err(|e| format!("record {i}: {e}"))?);
    }
    std::fs::write(output, out).map_err(|e| format!("{output}: {e}"))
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
