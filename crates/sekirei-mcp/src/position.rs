//! Position input for the MCP tools.
//!
//! Every tool takes a `position` string and an optional `moves` list. The
//! position is checked with `sekirei-core` before anything reaches the
//! engine, so a malformed SFEN or an illegal move never becomes a USI line.

use sekirei_core::board::Board;
use sekirei_core::color::Color;
use sekirei_core::movegen::{generate_legal_moves, is_in_check};
use sekirei_core::sfen::{board_to_sfen, move_to_usi, parse_position_cmd};
use serde_json::{Value, json};

/// A position that `sekirei-core` accepted.
pub struct CheckedPosition {
    /// Body of the USI `position` command (without the `position ` prefix).
    pub usi_body: String,
    /// The board after all moves.
    pub board: Board,
}

/// Build and check a position from tool arguments.
///
/// `position` is `startpos`, `sfen <fields>` or the bare SFEN fields.
/// `moves` is a list of USI moves played from that position.
pub fn from_args(args: &Value) -> Result<CheckedPosition, String> {
    let position = match args.get("position") {
        None | Some(Value::Null) => "startpos",
        Some(Value::String(s)) => s.as_str(),
        Some(_) => return Err("`position` must be a string".into()),
    };
    let moves: Vec<&str> = match args.get("moves") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => items
            .iter()
            .map(|m| m.as_str().ok_or("`moves` must be an array of strings"))
            .collect::<Result<_, _>>()?,
        Some(Value::String(s)) => s.split_whitespace().collect(),
        Some(_) => return Err("`moves` must be an array of USI move strings".into()),
    };
    build(position, &moves)
}

fn build(position: &str, moves: &[&str]) -> Result<CheckedPosition, String> {
    // A line break would let a caller append its own USI command.
    if position.contains(['\n', '\r']) || moves.iter().any(|m| m.contains(['\n', '\r'])) {
        return Err("position and moves must not contain line breaks".into());
    }
    for m in moves {
        if m.split_whitespace().count() != 1 {
            return Err(format!("invalid move {m:?}: one USI move per entry"));
        }
    }
    let position = position.trim();
    let mut body = if position.is_empty() || position == "startpos" {
        "startpos".to_string()
    } else if position.starts_with("startpos ") {
        // Accept "startpos moves ..." as well.
        position.to_string()
    } else if position.starts_with("sfen ") {
        position.to_string()
    } else {
        format!("sfen {position}")
    };
    if !moves.is_empty() {
        if body.split_whitespace().any(|t| t == "moves") {
            body.push(' ');
        } else {
            body.push_str(" moves ");
        }
        body.push_str(&moves.join(" "));
    }
    let board = parse_position_cmd(&body)?;
    Ok(CheckedPosition {
        usi_body: body,
        board,
    })
}

/// Name of the side to move, as shown to MCP clients.
pub fn side_name(color: Color) -> &'static str {
    match color {
        Color::Black => "sente",
        Color::White => "gote",
    }
}

/// JSON summary of a position: its SFEN, side to move, check state and
/// every legal move.
pub fn legal_moves_json(position: &mut CheckedPosition) -> Value {
    let side = position.board.side_to_move;
    let in_check = is_in_check(&position.board, side);
    let sfen = board_to_sfen(&position.board);
    let moves: Vec<String> = generate_legal_moves(&mut position.board)
        .into_iter()
        .map(move_to_usi)
        .collect();
    json!({
        "sfen": sfen,
        "side_to_move": side_name(side),
        "in_check": in_check,
        "legal_move_count": moves.len(),
        "legal_moves": moves,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startpos_has_thirty_legal_moves() {
        let mut pos = from_args(&json!({})).unwrap();
        assert_eq!(pos.usi_body, "startpos");
        let out = legal_moves_json(&mut pos);
        assert_eq!(out["legal_move_count"], 30);
        assert_eq!(out["side_to_move"], "sente");
    }

    #[test]
    fn moves_are_applied_and_checked() {
        let pos = from_args(&json!({"moves": ["7g7f", "3c3d"]})).unwrap();
        assert_eq!(pos.usi_body, "startpos moves 7g7f 3c3d");
        assert_eq!(pos.board.side_to_move, Color::Black);
        assert!(from_args(&json!({"moves": ["7g7e"]})).is_err());
    }

    #[test]
    fn bare_sfen_is_accepted() {
        let sfen = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1";
        let pos = from_args(&json!({"position": sfen})).unwrap();
        assert_eq!(pos.usi_body, format!("sfen {sfen}"));
        assert_eq!(pos.board.side_to_move, Color::White);
        let pos = from_args(&json!({"position": format!("sfen {sfen}"), "moves": "3c3d"})).unwrap();
        assert_eq!(pos.usi_body, format!("sfen {sfen} moves 3c3d"));
    }

    #[test]
    fn line_breaks_and_bad_input_are_rejected() {
        assert!(from_args(&json!({"position": "startpos\nquit"})).is_err());
        assert!(from_args(&json!({"moves": ["7g7f\nquit"]})).is_err());
        assert!(from_args(&json!({"moves": ["7g7f 3c3d"]})).is_err());
        assert!(from_args(&json!({"position": "not a position"})).is_err());
        assert!(from_args(&json!({"position": 3})).is_err());
    }
}
