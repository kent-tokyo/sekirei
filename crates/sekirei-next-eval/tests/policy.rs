//! Move numbers and the list of legal moves.

use std::collections::HashSet;

use sekirei_core::board::Board;
use sekirei_core::movegen::generate_legal_moves;
use sekirei_core::sfen::move_from_usi;
use sekirei_next_eval::dataset::{Record, move_code};
use sekirei_next_eval::policy::{MOVES, move_number};
use sekirei_next_eval::tokenizer::{HAND_KINDS, Position, Tokens};
use sekirei_types::color::Color;
use sekirei_types::square::Square;

#[path = "../examples/list_legal_moves.rs"]
#[allow(dead_code)]
mod list_legal_moves;
use list_legal_moves::{row, sfen};
#[path = "../examples/quiet_records.rs"]
#[allow(dead_code)]
mod quiet_records;

fn record(board: &Board, best: u16) -> Record {
    let position = Position {
        side: board.side_to_move,
        board: std::array::from_fn(|i| board.piece_at(Square::from_index(i as u8))),
        hands: [Color::Black, Color::White].map(|c| HAND_KINDS.map(|k| board.hand(c).get(k))),
    };
    Record {
        tokens: Tokens::encode(&position).unwrap(),
        side: board.side_to_move,
        result: 0,
        flags: 0,
        score: 0,
        ply: 0,
        best,
        game: 0,
    }
}

fn number(sfen: &str, usi: &str) -> Option<u16> {
    let board = Board::from_sfen(sfen).unwrap();
    let m = move_from_usi(usi, &board).unwrap();
    move_number(move_code(m, board.side_to_move))
}

#[test]
fn every_number_is_used() {
    let numbers: HashSet<u16> = (0..88 * 81 * 2).filter_map(move_number).collect();
    assert_eq!(numbers.len(), MOVES);
    assert_eq!(usize::from(*numbers.iter().max().unwrap()), MOVES - 1);
    // scripts/test_train_next_eval_policy.py asserts the labels of the same numbers.
    let some = [162, 5264, 14254].map(|code| move_number(code).unwrap());
    assert_eq!(some, [0, 748, 1495]);
}

#[test]
fn shapes_that_no_piece_has_get_no_number() {
    let code = |from: u16, to: u16, promotes: u16| (from * 81 + to) * 2 + promotes;
    assert_eq!(move_number(code(0, 0, 0)), None); // stays
    assert_eq!(move_number(code(8, 9 + 5, 0)), None); // neither line nor jump
    assert_eq!(move_number(code(4, 5, 1)), None); // promotes outside the zone
    assert_eq!(move_number(code(9 + 3, 1, 0)), None); // stranded knight
    assert_eq!(move_number(code(81, 0, 0)), None); // pawn on the last rank
    assert_eq!(move_number(code(81, 1, 1)), None); // promoted drop
}

#[test]
fn both_sides_number_the_same_move_alike() {
    let start = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL";
    assert_eq!(
        number(&format!("{start} b - 1"), "7g7f"),
        number(&format!("{start} w - 1"), "3c3d")
    );
    assert_ne!(
        number(&format!("{start} b - 1"), "7g7f"),
        number(&format!("{start} b - 1"), "6g6f")
    );
}

#[test]
fn legal_moves_survive_the_trip_through_a_record() {
    for text in [
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w GR5pnsg 1",
        "ln1g5/1r2S1k2/p2pppn2/2ps2p2/1p7/2P6/PPSPPPPLP/2G2K1pr/LN4G1b w BG3Pnsl 1",
        "4k4/9/9/9/9/9/9/9/4K4 b 2R2B4G4S4N4L18P 1",
    ] {
        let mut board = Board::from_sfen(text).unwrap();
        let moves = generate_legal_moves(&mut board);
        let best = move_code(moves[0], board.side_to_move);
        let record = record(&board, best);
        // Hands may be written in another order, so compare what is read back.
        let again = Board::from_sfen(&sfen(&record.tokens.decode(record.side))).unwrap();
        assert_eq!(self::record(&again, best), record);
        let row = row(&record).unwrap();
        let listed: u32 = row[3..].iter().map(|b| b.count_ones()).sum();
        assert_eq!(listed as usize, moves.len());
        assert_eq!(usize::from(row[2]), moves.len().min(255));
        assert_eq!([row[0], row[1]], move_number(best).unwrap().to_le_bytes());
    }
}

#[test]
fn an_illegal_best_move_is_refused() {
    let board = Board::from_sfen("4k4/9/9/9/9/9/9/9/4K4 b - 1").unwrap();
    assert!(row(&record(&board, (81 * 81 + 40) * 2)).is_err());
}

#[test]
fn quiet_samples_get_tokens_and_numbers() {
    let line = r#"{"sfen":"lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1","quiets":["3c3d","8c8d"],"best":"8c8d"}"#;
    let out = quiet_records::convert(line).unwrap();
    let black = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";
    let expected = ["7g7f", "2g2f"].map(|usi| number(black, usi));
    assert_eq!(out["numbers"], serde_json::json!(expected));
    assert_eq!(out["best_number"], serde_json::json!(expected[1]));
    assert_eq!(out["tokens"].as_array().unwrap().len(), 95);
    assert!(quiet_records::convert(&line.replace("8c8d", "8c8b")).is_err());
}
