//! `s95-v1` against hand-made cases, against `sekirei-core` along random legal
//! games, and against broken input.

use sekirei_core::board::Board;
use sekirei_core::movegen::generate_legal_moves;
use sekirei_core::sfen::move_from_usi;
use sekirei_next_eval::tokenizer::{HAND_KINDS, LEN, Position, SCHEMA, TokenError, Tokens};
use sekirei_types::color::Color;
use sekirei_types::piece::Piece;
use sekirei_types::square::Square;

#[allow(dead_code)]
#[path = "../examples/inspect_tokens.rs"]
mod inspect_tokens;

const STARTPOS: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";

fn position(board: &Board) -> Position {
    Position {
        side: board.side_to_move,
        board: std::array::from_fn(|i| board.piece_at(Square::from_index(i as u8))),
        hands: [Color::Black, Color::White].map(|c| HAND_KINDS.map(|kind| board.hand(c).get(kind))),
    }
}

fn after(sfen: &str, moves: &[&str]) -> Position {
    let mut board = Board::from_sfen(sfen).unwrap();
    for usi in moves {
        let legal = generate_legal_moves(&mut board);
        let m = move_from_usi(usi, &board).unwrap();
        assert!(legal.contains(&m), "{usi} is illegal in {sfen}");
        board.do_move(m);
    }
    position(&board)
}

/// Token index of a square given in shogi coordinates.
fn at(file: usize, rank: usize) -> usize {
    (file - 1) * 9 + rank - 1
}

/// The same game from the other seat: rotated, with the colours swapped.
fn reversed(p: &Position) -> Position {
    Position {
        side: p.side.flip(),
        board: std::array::from_fn(|i| p.board[80 - i].map(|x| Piece::new(x.color.flip(), x.kind))),
        hands: [p.hands[1], p.hands[0]],
    }
}

fn check(p: &Position) -> Tokens {
    let tokens = Tokens::encode(p).unwrap();
    assert_eq!(tokens.decode(p.side), *p);
    assert_eq!(Tokens::from_slice(SCHEMA, tokens.as_array()), Ok(tokens));
    assert_eq!(Tokens::encode(&reversed(p)), Ok(tokens));
    assert_eq!(tokens.mirrored().mirrored(), tokens);
    tokens
}

#[test]
fn the_start_position_matches_values_worked_out_by_hand() {
    let start = check(&after(STARTPOS, &[]));
    let t = start.as_array();
    assert_eq!((t[at(1, 1)], t[at(2, 2)]), (16, 20)); // the opponent's lance and bishop
    assert_eq!((t[at(5, 9)], t[at(2, 8)]), (8, 7)); // own king and rook
    assert_eq!(t[81..], [0; 14]);

    // Black's 7g7f, seen by White.
    let next = check(&after(STARTPOS, &["7g7f"]));
    let t = next.as_array();
    assert_eq!((t[at(3, 4)], t[at(3, 3)]), (15, 0));
    let back = next.decode(Color::White);
    let black_pawn = Some(Piece::new(Color::Black, HAND_KINDS[0]));
    assert_eq!(
        back.board[usize::from(Square::from_shogi(7, 6).index())],
        black_pawn
    );
    assert_eq!(
        back.board[usize::from(Square::from_shogi(7, 7).index())],
        None
    );
}

#[test]
fn golden_positions_match() {
    let golden: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/s95-v1.json")).unwrap();
    let schema = golden["schema"].as_str().unwrap();
    let positions = golden["positions"].as_array().unwrap();
    assert_eq!(positions.len(), 10);
    for case in positions {
        let name = &case["name"];
        let moves: Vec<&str> = case["moves"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m.as_str().unwrap())
            .collect();
        let expected: Vec<u8> = serde_json::from_value(case["tokens"].clone()).unwrap();
        let p = after(case["sfen"].as_str().unwrap(), &moves);
        let side = if case["side"] == "b" {
            Color::Black
        } else {
            Color::White
        };
        assert_eq!(p.side, side, "{name}");
        assert_eq!(
            check(&p),
            Tokens::from_slice(schema, &expected).unwrap(),
            "{name}"
        );
    }
}

#[test]
fn a_captured_promoted_piece_is_held_unpromoted() {
    // 8h2b+ takes a bishop; 3a2b takes the horse back.
    let p = after(STARTPOS, &["7g7f", "3c3d", "8h2b+", "3a2b"]);
    let t = *check(&p).as_array();
    assert_eq!(t[81..88], [0, 0, 0, 0, 0, 1, 0]);
    assert_eq!(t[88..95], [0, 0, 0, 0, 0, 1, 0]);
    assert!(!t[..81].iter().any(|&x| x == 13 || x == 27)); // no horse is left
}

#[test]
fn hands_alone_change_only_the_hand_tokens() {
    let bare = after("4k4/9/9/9/9/9/9/9/4K4 b - 1", &[]);
    let held = after("4k4/9/9/9/9/9/9/9/4K4 b 3PRg 1", &[]);
    let (a, b) = (check(&bare), check(&held));
    assert_eq!(a.as_array()[..81], b.as_array()[..81]);
    assert_eq!(b.as_array()[81..88], [3, 0, 0, 0, 0, 0, 1]);
    assert_eq!(b.as_array()[88..95], [0, 0, 0, 0, 1, 0, 0]);
}

#[test]
fn mirroring_moves_files_and_keeps_ranks_and_hands() {
    let tokens = check(&after("4k4/9/9/9/9/9/9/7R1/K8 b G 1", &[]));
    let (t, m) = (tokens.as_array(), tokens.mirrored());
    let m = m.as_array();
    assert_eq!((t[at(9, 9)], m[at(1, 9)], m[at(9, 9)]), (8, 8, 0));
    assert_eq!((t[at(2, 8)], m[at(8, 8)]), (7, 7));
    assert_eq!(m[at(5, 1)], 22);
    assert_eq!(t[81..], m[81..]);
}

#[test]
fn random_legal_games_round_trip_and_unwind() {
    let mut seed = 95_u64;
    let mut next = |n: usize| {
        seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    };
    let (mut moves, mut drops, mut promotions, mut captures) = (0, 0, 0, 0);
    for _ in 0..12 {
        let mut board = Board::from_sfen(STARTPOS).unwrap();
        let mut played = Vec::new();
        for _ in 0..200 {
            let legal = generate_legal_moves(&mut board);
            if legal.is_empty() {
                break;
            }
            let m = legal[next(legal.len())];
            let before = position(&board);
            let tokens = check(&before);
            let token = board.do_move(m);
            let now = position(&board);
            check(&now);

            // Seen by the same side, a move changes its two squares, and the
            // mover's hand if it was a drop or a capture.
            let same_side = Position {
                side: before.side,
                ..now.clone()
            };
            let changed: Vec<usize> = (0..LEN)
                .filter(|&i| {
                    tokens.as_array()[i] != Tokens::encode(&same_side).unwrap().as_array()[i]
                })
                .collect();
            let capture = before.board[usize::from(m.to.index())].is_some();
            assert_eq!(changed.len(), 2 + usize::from(capture), "{changed:?}");
            assert_eq!(
                changed.iter().filter(|&&i| (81..88).contains(&i)).count(),
                usize::from(capture || m.is_drop())
            );
            moves += 1;
            drops += usize::from(m.is_drop());
            promotions += usize::from(m.promote);
            captures += usize::from(capture);
            played.push((token, tokens));
        }
        while let Some((token, tokens)) = played.pop() {
            board.undo_move(token);
            assert_eq!(Tokens::encode(&position(&board)), Ok(tokens));
        }
    }
    assert!(moves >= 1000, "{moves} moves");
    assert!(drops >= 50 && promotions >= 50 && captures >= 50);
}

#[test]
fn broken_input_is_refused() {
    let good = *check(&after(STARTPOS, &[])).as_array();
    let with = |index: usize, value: u8| {
        let mut t = good;
        t[index] = value;
        Tokens::from_slice(SCHEMA, &t)
    };
    let refused = [
        (
            Tokens::from_slice("s95-v2", &good),
            TokenError::Schema("s95-v2".into()),
            "unknown token schema \"s95-v2\", expected \"s95-v1\"",
        ),
        (
            Tokens::from_slice(SCHEMA, &good[..94]),
            TokenError::Length(94),
            "94 tokens, expected 95",
        ),
        (
            Tokens::from_slice(SCHEMA, &[0; 96]),
            TokenError::Length(96),
            "96 tokens, expected 95",
        ),
        (
            with(0, 29),
            TokenError::Piece {
                index: 0,
                token: 29,
            },
            "token 0: no piece has ID 29",
        ),
        (
            with(81, 19),
            TokenError::Hand {
                index: 81,
                count: 19,
            },
            "token 81: 19 pieces in hand",
        ),
        (
            with(94, 3),
            TokenError::Hand {
                index: 94,
                count: 3,
            },
            "token 94: 3 pieces in hand",
        ),
    ];
    for (result, error, message) in refused {
        assert_eq!(error.to_string(), message);
        assert_eq!(result, Err(error));
    }
    assert!(with(80, 28).is_ok() && with(88, 18).is_ok());

    let mut p = after(STARTPOS, &[]);
    p.hands[1][6] = 3;
    assert_eq!(
        Tokens::encode(&p),
        Err(TokenError::Hand {
            index: 94,
            count: 3
        })
    );
}

#[test]
fn inspect_tokens_counts_what_it_could_not_encode() {
    let text = format!("# comment\n\nsfen {STARTPOS}\nbroken\n9/9/9/9/9/9/9/9/4K4 b - 1\n");
    let report = inspect_tokens::inspect(&text, true, 10).unwrap();
    assert!(report.contains("line 4: refused: SFEN needs 3 or 4 fields"));
    assert!(report.contains("s95-v1: 2 encoded, 1 refused, 0 round-trip mismatches, 1 without"));
    assert!(report.contains("[16, 0, 15, "));
    assert!(inspect_tokens::inspect("broken", false, 10).is_err());
}
